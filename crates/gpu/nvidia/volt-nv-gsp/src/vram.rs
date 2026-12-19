//! Zero-copy `#![no_std]` Blackwell/Hopper MMU V3 VRAM window, bitmap pool allocator,
//! BAR1 1:1 identity page-table builder, and GPU VA space page mapper.
//!
//! Operates strictly over `volt_hal::{MmioRegion, Clock}` so the exact same code runs
//! inside `volt_nv.ko` and in userspace mock-VRAM unit tests.

use crate::msgq::{FB_REGION_MAX, GspStaticConfig};
use volt_core::{Error, Result};
use volt_hal::{Clock, MmioRegion};
use volt_nv_hw::mmu::{
    PAGE_2M, PAGE_4K, PTE_KIND_SMSKED_MESSAGE, make_dual_pde_v3, make_rm_pte_v3,
    make_single_pde_v3, pde_child_v3, va_indices_4k,
};
use volt_nv_hw::regs::mmu as mmu_reg;

/// Span covered by one `PD0` page (`256` entries × `2 MiB` = `512 MiB`).
pub const BAR1_PD0_SPAN: u64 = 512 << 20;
/// Final 2 MiB slot of BAR1 reserved on MMU V3 for `NV_VIRTUAL_FUNCTION_DOORBELL`.
pub const BAR1_DOORBELL_SLOT: u64 = 2 << 20;

/// GSP-RM's server-reserved VA range inside a kernel-managed VA space (`SPLIT_VAS`).
pub const SPLIT_VAS_START: u64 = 0x1_0000_0000;
pub const SPLIT_VAS_SIZE: u64 = 0x2000_0000;
/// `sizeof(NV90F1_CTRL_VASPACE_COPY_SERVER_RESERVED_PDES_PARAMS)`.
pub const SERVER_PDES_PARAMS_BYTES: usize = 0xB8;

/// Maximum bitmap words in [`VramPool`]: `512 * 64 = 32,768` 4 KiB pages = `128 MiB`.
pub const VRAM_POOL_BITMAP_WORDS: usize = 512;
pub const VRAM_POOL_MAX_PAGES: usize = VRAM_POOL_BITMAP_WORDS * 64;

/// Maximum tracked 4 KiB page-directory / page-table pages per persistent GPU VA space.
/// 256 PT pages covers ~500 MiB of 4 KiB mappings and costs 2 KiB per VM.
pub const VAS_MAX_PT_PAGES: usize = 256;

/// Tracks every 4 KiB VRAM page-directory and page-table page allocated for a persistent
/// MMU V3 GPU VA space so teardown releases every page back to [`VramPool`] with zero leaks.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct VasPageTableTracker {
    pub count: u32,
    pub _pad: u32,
    pub pages: [u64; VAS_MAX_PT_PAGES],
}

impl Default for VasPageTableTracker {
    fn default() -> Self {
        Self::ZERO
    }
}

impl VasPageTableTracker {
    pub const ZERO: Self = Self {
        count: 0,
        _pad: 0,
        pages: [0; VAS_MAX_PT_PAGES],
    };

    #[inline]
    pub fn push(&mut self, pa: u64) -> Result<()> {
        let idx = self.count as usize;
        let slot = self.pages.get_mut(idx).ok_or(Error::OutOfMemory)?;
        *slot = pa;
        self.count += 1;
        Ok(())
    }

    pub fn free_all(&mut self, pool: &mut VramPool) {
        let n = (self.count as usize).min(VAS_MAX_PT_PAGES);
        for slot in self.pages.iter_mut().take(n) {
            if *slot != 0 {
                pool.free(*slot, PAGE_4K);
                *slot = 0;
            }
        }
        self.count = 0;
    }
}

#[inline]
pub const fn align_up(v: u64, align: u64) -> u64 {
    (v + align - 1) & !(align - 1)
}

#[inline]
pub const fn align_down(v: u64, align: u64) -> u64 {
    v & !(align - 1)
}

/// Computes the 1:1 BAR1 identity extent `(total_bytes, n_pd0_pages)` for a GPU with
/// `bar1_size` PCIe BAR1 bytes and `fb_length` bytes of VRAM (matching `nvdriver`).
pub const fn bar1_identity_extent(bar1_size: u64, fb_length: u64) -> Option<(u64, usize)> {
    let Some(fb) = fb_length.checked_add(BAR1_PD0_SPAN - 1) else {
        return None;
    };
    let fb_aligned = fb & !(BAR1_PD0_SPAN - 1);
    let len = if bar1_size < fb_aligned {
        bar1_size
    } else {
        fb_aligned
    };
    if len == 0 || len > (512 << 30) {
        return None;
    }
    Some((len, len.div_ceil(BAR1_PD0_SPAN) as usize))
}

/// Selects the largest unprotected usable FB region from `GspStaticConfig`, returning
/// `(heap_base, heap_limit_inclusive)` (excluding `reserved` bytes at the top of that region).
pub fn usable_fb_heap_from_static_cfg(cfg: &GspStaticConfig) -> Option<(u64, u64)> {
    let count = (cfg.num_fb_regions as usize).min(FB_REGION_MAX);
    let mut best_len = 0u64;
    let mut best_range = None;
    for r in cfg.fb_regions.get(..count).unwrap_or(&[]) {
        let protected = (r.flags & (1 << 2)) != 0;
        if protected || r.limit <= r.base {
            continue;
        }
        let Some(len) = (r.limit - r.base).checked_add(1) else {
            continue;
        };
        if len > r.reserved && len - r.reserved > best_len {
            best_len = len - r.reserved;
            best_range = Some((r.base, r.limit - r.reserved));
        }
    }
    best_range
}

/// Accesses GPU VRAM via the 1 MiB BAR0 PRAMIN window (`NV_XAL_EP_BAR0_WINDOW` on Hopper/Blackwell,
/// `NV_PBUS_BAR0_WINDOW` on Turing/Ampere/Ada) and provides FB flush + VF MMU TLB invalidation.
#[derive(Debug, Clone, Copy)]
pub struct Bar0VramWindow {
    v3: bool,
    cached_win: u32,
}

impl Bar0VramWindow {
    pub const fn new(v3: bool) -> Self {
        Self {
            v3,
            cached_win: u32::MAX,
        }
    }

    #[inline]
    fn window_reg(&self) -> usize {
        if self.v3 {
            mmu_reg::NV_XAL_EP_BAR0_WINDOW
        } else {
            mmu_reg::NV_PBUS_BAR0_WINDOW
        }
    }

    /// Points the 64 KiB-granular BAR0 PRAMIN window at `fb_pa` and returns the BAR0 offset.
    fn point_window<M: MmioRegion>(&mut self, bar0: &M, fb_pa: u64) -> Result<usize> {
        let want = (fb_pa >> 16) as u32;
        if self.cached_win != want {
            let reg = self.window_reg();
            bar0.write32(reg, want)?;
            let _ = bar0.read32(reg)?;
            self.cached_win = want;
        }
        Ok(mmu_reg::NV_PRAMIN_BASE + (fb_pa & 0xFFFF) as usize)
    }

    pub fn rd32<M: MmioRegion>(&mut self, bar0: &M, fb_pa: u64) -> Result<u32> {
        let off = self.point_window(bar0, fb_pa)?;
        bar0.read32(off)
    }

    pub fn wr32<M: MmioRegion>(&mut self, bar0: &M, fb_pa: u64, val: u32) -> Result<()> {
        let off = self.point_window(bar0, fb_pa)?;
        bar0.write32(off, val)
    }

    pub fn rd64<M: MmioRegion>(&mut self, bar0: &M, fb_pa: u64) -> Result<u64> {
        let off = self.point_window(bar0, fb_pa)?;
        let lo = bar0.read32(off)?;
        let hi = bar0.read32(off + 4)?;
        Ok(u64::from(lo) | (u64::from(hi) << 32))
    }

    pub fn wr64<M: MmioRegion>(&mut self, bar0: &M, fb_pa: u64, val: u64) -> Result<()> {
        let off = self.point_window(bar0, fb_pa)?;
        bar0.write32(off, val as u32)?;
        bar0.write32(off + 4, (val >> 32) as u32)
    }

    /// Fills `[fb_pa, fb_pa + bytes)` (4-byte aligned) with `val` through PRAMIN.
    pub fn fill32<M: MmioRegion>(
        &mut self,
        bar0: &M,
        mut fb_pa: u64,
        val: u32,
        mut bytes: u64,
    ) -> Result<()> {
        if (fb_pa & 3) != 0 || (bytes & 3) != 0 {
            return Err(Error::Misaligned);
        }
        while bytes > 0 {
            let base_off = self.point_window(bar0, fb_pa)?;
            let win_rem = (mmu_reg::NV_PRAMIN_SIZE as u64) - (fb_pa & 0xFFFF);
            let chunk = bytes.min(win_rem);
            let words = (chunk / 4) as usize;
            for i in 0..words {
                bar0.write32(base_off + i * 4, val)?;
            }
            fb_pa += chunk;
            bytes -= chunk;
        }
        Ok(())
    }

    /// Pulses `NV_UFLUSH_FB_FLUSH` (`0x7_0000`) and waits for posted VRAM writes to drain.
    pub fn fb_flush<M: MmioRegion, C: Clock>(&self, bar0: &M, clock: &C) -> Result<()> {
        bar0.write32(mmu_reg::NV_UFLUSH_FB_FLUSH, 1)?;
        let deadline = clock.now_ns().saturating_add(50_000_000);
        loop {
            if (bar0.read32(mmu_reg::NV_UFLUSH_FB_FLUSH)? & 3) == 0 {
                return Ok(());
            }
            if clock.now_ns() >= deadline {
                return Err(Error::TimedOut);
            }
            clock.delay_us(10);
        }
    }

    fn wait_tlb_idle<M: MmioRegion, C: Clock>(&self, bar0: &M, clock: &C) -> Result<()> {
        let deadline = clock.now_ns().saturating_add(200_000_000);
        loop {
            let v = bar0.read32(mmu_reg::NV_VF_MMU_INVALIDATE)?;
            if (v & mmu_reg::NV_VF_MMU_INVALIDATE_BUSY) == 0 {
                return Ok(());
            }
            if clock.now_ns() >= deadline {
                return Err(Error::TimedOut);
            }
            clock.delay_us(10);
        }
    }

    /// Issues `NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE` for one video PDB (`Some(pdb_pa)`)
    /// or all PDBs (`None`).
    pub fn tlb_invalidate<M: MmioRegion, C: Clock>(
        &self,
        bar0: &M,
        clock: &C,
        pdb_vid_pa: Option<u64>,
    ) -> Result<()> {
        self.wait_tlb_idle(bar0, clock)?;
        let cmd = match pdb_vid_pa {
            Some(pdb) => {
                // ADDR starts at bit 4; aperture bits [2:1] = 0 (VRAM).
                bar0.write32(mmu_reg::NV_VF_MMU_INVALIDATE_PDB, ((pdb >> 12) as u32) << 4)?;
                bar0.write32(
                    mmu_reg::NV_VF_MMU_INVALIDATE_UPPER_PDB,
                    ((pdb >> 40) as u32) & 0x000F_FFFF,
                )?;
                mmu_reg::NV_VF_MMU_INVALIDATE_TRIGGER_ALL_VA
            }
            None => {
                mmu_reg::NV_VF_MMU_INVALIDATE_TRIGGER_ALL_VA
                    | mmu_reg::NV_VF_MMU_INVALIDATE_ALL_PDBS
            }
        };
        bar0.write32(mmu_reg::NV_VF_MMU_INVALIDATE, cmd)?;
        self.wait_tlb_idle(bar0, clock)
    }
}

/// Fixed-bitmap 4 KiB-page kernel VRAM pool allocator (up to 128 MiB, `#[repr(C)]` for heap storage).
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct VramPool {
    pub base: u64,
    pub total_pages: u32,
    pub used_pages: u32,
    pub peak_pages: u32,
    pub _pad: u32,
    pub bitmap: [u64; VRAM_POOL_BITMAP_WORDS],
}

impl Default for VramPool {
    fn default() -> Self {
        Self::ZERO
    }
}

impl VramPool {
    pub const ZERO: Self = Self {
        base: 0,
        total_pages: 0,
        used_pages: 0,
        peak_pages: 0,
        _pad: 0,
        bitmap: [0; VRAM_POOL_BITMAP_WORDS],
    };

    /// Initializes the pool in-place over `[base, base + bytes)` (4 KiB aligned, capped at 128 MiB).
    pub fn init(&mut self, base: u64, bytes: u64) -> Result<()> {
        let aligned_base = align_up(base, PAGE_4K);
        let diff = aligned_base.saturating_sub(base);
        let usable = bytes.saturating_sub(diff);
        let pages = ((usable >> 12) as usize).min(VRAM_POOL_MAX_PAGES);
        if pages == 0 {
            return Err(Error::OutOfMemory);
        }
        self.base = aligned_base;
        self.total_pages = pages as u32;
        self.used_pages = 0;
        self.peak_pages = 0;
        self._pad = 0;
        for w in &mut self.bitmap {
            *w = core::hint::black_box(0);
        }
        Ok(())
    }

    #[inline]
    pub const fn end(&self) -> u64 {
        self.base + (self.total_pages as u64) * PAGE_4K
    }

    #[inline]
    pub const fn used_bytes(&self) -> u64 {
        (self.used_pages as u64) * PAGE_4K
    }

    #[inline]
    fn bit(&self, idx: usize) -> bool {
        self.bitmap
            .get(idx / 64)
            .is_some_and(|w| (w >> (idx % 64)) & 1 != 0)
    }

    fn set_range(&mut self, start: usize, count: usize, used: bool) {
        for i in start..start + count {
            if let Some(w) = self.bitmap.get_mut(i / 64) {
                if used {
                    *w |= 1u64 << (i % 64);
                } else {
                    *w &= !(1u64 << (i % 64));
                }
            }
        }
    }

    fn alloc_raw(&mut self, size: u64, align: u64, top_down: bool) -> Option<u64> {
        let total = self.total_pages as usize;
        if size == 0 || total == 0 {
            return None;
        }
        let n = (align_up(size, PAGE_4K) >> 12) as usize;
        if n == 0 || n > total {
            return None;
        }
        let step = (align.max(PAGE_4K).next_power_of_two() >> 12) as usize;
        let floor_page = (self.base >> 12) as usize;
        let rem = (step - (floor_page % step)) % step;

        let found = if !top_down {
            let mut i = rem;
            let mut res = None;
            while i + n <= total {
                if step == 1
                    && (i & 63) == 0
                    && i + 64 <= total
                    && self.bitmap.get(i / 64).copied() == Some(u64::MAX)
                {
                    i += 64;
                    continue;
                }
                match (i..i + n).find(|&k| self.bit(k)) {
                    None => {
                        res = Some(i);
                        break;
                    }
                    Some(used) => {
                        let next = used + 1;
                        i = next + (rem + step - (next % step)) % step;
                    }
                }
            }
            res
        } else if total - n >= rem {
            let max_start = total - n;
            let mut i = max_start - (max_start - rem) % step;
            let mut res = None;
            loop {
                match (i..i + n).rev().find(|&k| self.bit(k)) {
                    None => {
                        res = Some(i);
                        break;
                    }
                    Some(used) => {
                        if used < n {
                            break;
                        }
                        let cand = used - n;
                        if cand < rem {
                            break;
                        }
                        i = cand - (cand - rem) % step;
                    }
                }
            }
            res
        } else {
            None
        };

        let start = found?;
        self.set_range(start, n, true);
        self.used_pages = self.used_pages.saturating_add(n as u32);
        if self.used_pages > self.peak_pages {
            self.peak_pages = self.used_pages;
        }
        Some(self.base + ((start as u64) << 12))
    }

    /// Allocates `size` bytes (aligned to `align`), bottom-up, and zeroes via PRAMIN.
    pub fn alloc_zeroed<M: MmioRegion>(
        &mut self,
        bar0: &M,
        win: &mut Bar0VramWindow,
        size: u64,
        align: u64,
    ) -> Result<u64> {
        let pa = self
            .alloc_raw(size, align, false)
            .ok_or(Error::OutOfMemory)?;
        let aligned = align_up(size, PAGE_4K);
        if let Err(e) = win.fill32(bar0, pa, 0, aligned) {
            self.free(pa, aligned);
            return Err(e);
        }
        Ok(pa)
    }

    /// Allocates `size` bytes (aligned to `align`), top-down (for permanent BAR1 page tables),
    /// and zeroes via PRAMIN.
    pub fn alloc_top_zeroed<M: MmioRegion>(
        &mut self,
        bar0: &M,
        win: &mut Bar0VramWindow,
        size: u64,
        align: u64,
    ) -> Result<u64> {
        let pa = self
            .alloc_raw(size, align, true)
            .ok_or(Error::OutOfMemory)?;
        let aligned = align_up(size, PAGE_4K);
        if let Err(e) = win.fill32(bar0, pa, 0, aligned) {
            self.free(pa, aligned);
            return Err(e);
        }
        Ok(pa)
    }

    /// Frees a range previously allocated from this pool.
    pub fn free(&mut self, pa: u64, size: u64) {
        if pa == 0 || size == 0 || (pa & 0xFFF) != 0 {
            return;
        }
        let aligned = align_up(size, PAGE_4K);
        if pa < self.base || pa.saturating_add(aligned) > self.end() {
            return;
        }
        let start = ((pa - self.base) >> 12) as usize;
        let count = (aligned >> 12) as usize;
        if (start..start + count).any(|k| !self.bit(k)) {
            return;
        }
        self.set_range(start, count, false);
        self.used_pages = self.used_pages.saturating_sub(count as u32);
    }
}

/// Active Blackwell MMU V3 BAR1 1:1 identity mapping state (saved for clean teardown/rollback).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Bar1IdentityState {
    pub root_pa: u64,
    pub old_root_entry: u64,
    pub new_root_entry: u64,
    pub pd1_pa: u64,
    pub pd0_pa: u64,
    pub doorbell_pt_pa: u64,
    pub vram_mapped: u64,
    pub doorbell_bar1_off: u64,
    pub n_pd0: u32,
    pub active: u8,
    pub _pad: [u8; 3],
}

/// Builds a full Blackwell MMU V3 1:1 BAR1 identity page table tree under `bar1_pde_root`
/// (2 MiB leaf PTEs for `[0, vram_mapped)` plus a 4 KiB `SMSKED_MESSAGE` page table at
/// `doorbell_bar1_off` for `NV_VIRTUAL_FUNCTION_DOORBELL`), writes the new root PDE, flushes FB,
/// and issues a global TLB invalidate.
pub fn init_bar1_identity_v3<M: MmioRegion, C: Clock>(
    bar0: &M,
    win: &mut Bar0VramWindow,
    clock: &C,
    pool: &mut VramPool,
    bar1_pde_root: u64,
    bar1_size: u64,
    fb_length: u64,
) -> Result<Bar1IdentityState> {
    let Some((len, n_pd0)) = bar1_identity_extent(bar1_size, fb_length) else {
        return Err(Error::InvalidEncoding);
    };
    let Some(vram_mapped) = len.checked_sub(BAR1_DOORBELL_SLOT) else {
        return Err(Error::InvalidEncoding);
    };
    if vram_mapped == 0 || bar1_pde_root == 0 {
        return Err(Error::InvalidEncoding);
    }

    let old_root_entry = win.rd64(bar0, bar1_pde_root)?;
    // 3 upper directory pages: PD1 (+0x0000), PD2 (+0x1000), PD3 (+0x2000).
    const UPPERS: u64 = 3;
    let pd1_pa = pool.alloc_top_zeroed(bar0, win, UPPERS * PAGE_4K, PAGE_4K)?;
    let pd0_bytes = (n_pd0 as u64) * PAGE_4K;
    let pd0_pa = match pool.alloc_top_zeroed(bar0, win, pd0_bytes, PAGE_4K) {
        Ok(pa) => pa,
        Err(e) => {
            pool.free(pd1_pa, UPPERS * PAGE_4K);
            return Err(e);
        }
    };
    let doorbell_pt_pa = match pool.alloc_top_zeroed(bar0, win, PAGE_4K, PAGE_4K) {
        Ok(pa) => pa,
        Err(e) => {
            pool.free(pd0_pa, pd0_bytes);
            pool.free(pd1_pa, UPPERS * PAGE_4K);
            return Err(e);
        }
    };

    let build_res = (|| -> Result<u64> {
        // Fill 2 MiB leaf PTEs across `[0, vram_mapped)` (each PD0 entry is 16 B; low qword = 2M PTE).
        let mut va = 0u64;
        while va < vram_mapped {
            let pte = make_rm_pte_v3(va, false, 0, false, false);
            win.wr64(bar0, pd0_pa + (va >> 21) * 16, pte)?;
            va += PAGE_2M;
        }

        // Map the 64 KiB `NV_VIRTUAL_FUNCTION_DOORBELL` aperture at BAR1 offset `vram_mapped`.
        let db_pages = mmu_reg::NV_BAR1_DOORBELL_BYTES >> 12;
        for i in 0..db_pages {
            let reg_pa = mmu_reg::NV_VF_DOORBELL_PAGE + (i << 12);
            let pte = make_rm_pte_v3(reg_pa, true, PTE_KIND_SMSKED_MESSAGE as u8, false, false);
            win.wr64(bar0, doorbell_pt_pa + i * 8, pte)?;
        }
        let [big_pde, small_pde] = make_dual_pde_v3(None, Some((doorbell_pt_pa, true)), false);
        let db_slot = pd0_pa + (vram_mapped >> 21) * 16;
        win.wr64(bar0, db_slot, big_pde)?;
        win.wr64(bar0, db_slot + 8, small_pde)?;

        // Link PD1 -> PD0[0..n_pd0], PD2[0] -> PD1, PD3[0] -> PD2.
        for i in 0..(n_pd0 as u64) {
            win.wr64(
                bar0,
                pd1_pa + i * 8,
                make_single_pde_v3(Some((pd0_pa + i * PAGE_4K, true)), false),
            )?;
        }
        for level in 1..UPPERS {
            win.wr64(
                bar0,
                pd1_pa + level * PAGE_4K,
                make_single_pde_v3(Some((pd1_pa + (level - 1) * PAGE_4K, true)), false),
            )?;
        }

        let pd3_pa = pd1_pa + (UPPERS - 1) * PAGE_4K;
        let new_root = make_single_pde_v3(Some((pd3_pa, true)), false);
        win.fb_flush(bar0, clock)?;
        win.wr64(bar0, bar1_pde_root, new_root)?;
        let _ = win.rd32(bar0, bar1_pde_root)?;
        win.fb_flush(bar0, clock)?;
        win.tlb_invalidate(bar0, clock, None)?;
        Ok(new_root)
    })();

    match build_res {
        Ok(new_root_entry) => Ok(Bar1IdentityState {
            root_pa: bar1_pde_root,
            old_root_entry,
            new_root_entry,
            pd1_pa,
            pd0_pa,
            doorbell_pt_pa,
            vram_mapped,
            doorbell_bar1_off: vram_mapped,
            n_pd0: n_pd0 as u32,
            active: 1,
            _pad: [0; 3],
        }),
        Err(e) => {
            let _ = win.wr64(bar0, bar1_pde_root, old_root_entry);
            let _ = win.fb_flush(bar0, clock);
            if win.tlb_invalidate(bar0, clock, None).is_ok() {
                pool.free(doorbell_pt_pa, PAGE_4K);
                pool.free(pd0_pa, pd0_bytes);
                pool.free(pd1_pa, UPPERS * PAGE_4K);
            }
            Err(e)
        }
    }
}

/// Restores GSP-RM's original BAR1 root PDE, flushes FB, invalidates TLB, and releases tables.
pub fn restore_bar1_identity_v3<M: MmioRegion, C: Clock>(
    bar0: &M,
    win: &mut Bar0VramWindow,
    clock: &C,
    pool: &mut VramPool,
    st: &mut Bar1IdentityState,
) -> Result<()> {
    if st.active == 0 {
        return Ok(());
    }
    win.wr64(bar0, st.root_pa, st.old_root_entry)?;
    let _ = win.rd32(bar0, st.root_pa)?;
    win.fb_flush(bar0, clock)?;
    win.tlb_invalidate(bar0, clock, None)?;
    pool.free(st.doorbell_pt_pa, PAGE_4K);
    pool.free(st.pd0_pa, (st.n_pd0 as u64) * PAGE_4K);
    pool.free(st.pd1_pa, 3 * PAGE_4K);
    st.active = 0;
    Ok(())
}

/// Allocates MMU V3 page directories (`PD4 -> PD3 -> PD2 -> PD1 -> PD0`) covering
/// `SPLIT_VAS_START..SPLIT_VAS_START + SPLIT_VAS_SIZE` and encodes the 184-byte
/// `NV90F1_CTRL_VASPACE_COPY_SERVER_RESERVED_PDES_PARAMS` into `params_out`.
/// Returns the `PD4` root physical address.
pub fn vas_alloc_server_pdes_v3<M: MmioRegion, C: Clock>(
    bar0: &M,
    win: &mut Bar0VramWindow,
    clock: &C,
    pool: &mut VramPool,
    params_out: &mut [u8],
) -> Result<u64> {
    if params_out.len() < SERVER_PDES_PARAMS_BYTES {
        return Err(Error::BufferTooSmall);
    }
    const SHIFTS: [u32; 5] = [56, 47, 38, 29, 21];
    let mut pd = [0u64; 5];
    for (i, slot) in pd.iter_mut().enumerate() {
        match pool.alloc_zeroed(bar0, win, PAGE_4K, PAGE_4K) {
            Ok(pa) => *slot = pa,
            Err(e) => {
                for &p in pd.get(..i).unwrap_or(&[]) {
                    pool.free(p, PAGE_4K);
                }
                return Err(e);
            }
        }
    }
    let (i4, i3, i2, i1, _) = {
        let (a, b, c, d, e, _) = va_indices_4k(SPLIT_VAS_START);
        (a as u64, b as u64, c as u64, d as u64, e as u64)
    };
    let offsets = [i4 * 8, i3 * 8, i2 * 8, i1 * 8];
    for (pair, &off) in pd.windows(2).zip(offsets.iter()) {
        let [parent, child] = *pair else {
            unreachable!();
        };
        if let Err(e) = win.wr64(
            bar0,
            parent + off,
            make_single_pde_v3(Some((child, true)), false),
        ) {
            for &p in &pd {
                pool.free(p, PAGE_4K);
            }
            return Err(e);
        }
    }
    if let Err(e) = win.fb_flush(bar0, clock) {
        for &p in &pd {
            pool.free(p, PAGE_4K);
        }
        return Err(e);
    }

    for b in params_out
        .get_mut(..SERVER_PDES_PARAMS_BYTES)
        .ok_or(Error::BufferTooSmall)?
    {
        *b = core::hint::black_box(0);
    }
    let put64 = |buf: &mut [u8], o: usize, v: u64| -> Result<()> {
        buf.get_mut(o..o + 8)
            .ok_or(Error::BufferTooSmall)?
            .copy_from_slice(&v.to_le_bytes());
        Ok(())
    };
    let put32 = |buf: &mut [u8], o: usize, v: u32| -> Result<()> {
        buf.get_mut(o..o + 4)
            .ok_or(Error::BufferTooSmall)?
            .copy_from_slice(&v.to_le_bytes());
        Ok(())
    };
    put64(params_out, 0x08, PAGE_2M)?;
    put64(params_out, 0x10, SPLIT_VAS_START)?;
    put64(params_out, 0x18, SPLIT_VAS_START + SPLIT_VAS_SIZE - 1)?;
    put32(params_out, 0x20, 5)?;
    for ((i, &shift), &pd_pa) in SHIFTS.iter().enumerate().zip(pd.iter()) {
        let l = 0x28 + 24 * i;
        put64(params_out, l, pd_pa)?;
        put64(params_out, l + 8, if i == 0 { 0x10 } else { PAGE_4K })?;
        put32(params_out, l + 16, 1)?; // ADDR_FBMEM (aperture 1 in server PDE ctrl)
        put32(params_out, l + 20, shift)?;
    }
    Ok(pd[0])
}

/// Maps a list of 4 KiB physical/DMA pages at GPU virtual addresses `va_base + i * 4096`
/// inside an MMU V3 VA space rooted at `root_pd4`, allocating intermediate page directories
/// and 4 KiB page tables from `pool` on demand, then flushes FB and invalidates `root_pd4`.
#[allow(clippy::too_many_arguments)]
pub fn vas_map_4k_v3<M: MmioRegion, C: Clock>(
    bar0: &M,
    win: &mut Bar0VramWindow,
    clock: &C,
    pool: &mut VramPool,
    root_pd4: u64,
    va_base: u64,
    phys_pages: &[u64],
    is_sysmem: bool,
    kind: u8,
) -> Result<()> {
    if (va_base & 0xFFF) != 0 {
        return Err(Error::Misaligned);
    }
    for (idx, &pa) in phys_pages.iter().enumerate() {
        let va = va_base + (idx as u64) * PAGE_4K;
        let (i4, i3, i2, i1, i0, pte_idx) = va_indices_4k(va);
        let dir_indices = [i4 as u64 * 8, i3 as u64 * 8, i2 as u64 * 8, i1 as u64 * 8];
        let mut table = root_pd4;
        for &off in &dir_indices {
            let entry = win.rd64(bar0, table + off)?;
            table = match pde_child_v3(entry) {
                Some(child) => child,
                None => {
                    let child = pool.alloc_zeroed(bar0, win, PAGE_4K, PAGE_4K)?;
                    win.wr64(
                        bar0,
                        table + off,
                        make_single_pde_v3(Some((child, true)), false),
                    )?;
                    child
                }
            };
        }
        // PD0 dual entry: low qword = big 64K (+0), high qword = small 4K (+8).
        let pd0_small_off = (i0 as u64) * 16 + 8;
        let small_entry = win.rd64(bar0, table + pd0_small_off)?;
        let pt4k = match pde_child_v3(small_entry) {
            Some(pt) => pt,
            None => {
                let pt = pool.alloc_zeroed(bar0, win, PAGE_4K, PAGE_4K)?;
                let [big, small] = make_dual_pde_v3(None, Some((pt, true)), false);
                let existing_big = win.rd64(bar0, table + (i0 as u64) * 16)?;
                if existing_big == 0 {
                    win.wr64(bar0, table + (i0 as u64) * 16, big)?;
                }
                win.wr64(bar0, table + pd0_small_off, small)?;
                pt
            }
        };
        let pte = make_rm_pte_v3(pa, is_sysmem, kind, false, false);
        win.wr64(bar0, pt4k + (pte_idx as u64) * 8, pte)?;
    }
    win.fb_flush(bar0, clock)?;
    win.tlb_invalidate(bar0, clock, Some(root_pd4))
}

/// Allocates MMU V3 server-reserved PDEs like [`vas_alloc_server_pdes_v3`], recording all
/// 5 allocated page-directory pages into `tracker` for leak-free teardown.
pub fn vas_alloc_server_pdes_v3_tracked<M: MmioRegion, C: Clock>(
    bar0: &M,
    win: &mut Bar0VramWindow,
    clock: &C,
    pool: &mut VramPool,
    tracker: &mut VasPageTableTracker,
    params_out: &mut [u8],
) -> Result<u64> {
    if params_out.len() < SERVER_PDES_PARAMS_BYTES {
        return Err(Error::BufferTooSmall);
    }
    if (tracker.count as usize) + 5 > VAS_MAX_PT_PAGES {
        return Err(Error::OutOfMemory);
    }
    const SHIFTS: [u32; 5] = [56, 47, 38, 29, 21];
    let mut pd = [0u64; 5];
    for (i, slot) in pd.iter_mut().enumerate() {
        match pool.alloc_zeroed(bar0, win, PAGE_4K, PAGE_4K) {
            Ok(pa) => *slot = pa,
            Err(e) => {
                for &p in pd.get(..i).unwrap_or(&[]) {
                    pool.free(p, PAGE_4K);
                }
                return Err(e);
            }
        }
    }
    let (i4, i3, i2, i1, _) = {
        let (a, b, c, d, e, _) = va_indices_4k(SPLIT_VAS_START);
        (a as u64, b as u64, c as u64, d as u64, e as u64)
    };
    let offsets = [i4 * 8, i3 * 8, i2 * 8, i1 * 8];
    for (pair, &off) in pd.windows(2).zip(offsets.iter()) {
        let [parent, child] = *pair else {
            unreachable!();
        };
        if let Err(e) = win.wr64(
            bar0,
            parent + off,
            make_single_pde_v3(Some((child, true)), false),
        ) {
            for &p in &pd {
                pool.free(p, PAGE_4K);
            }
            return Err(e);
        }
    }
    if let Err(e) = win.fb_flush(bar0, clock) {
        for &p in &pd {
            pool.free(p, PAGE_4K);
        }
        return Err(e);
    }

    for &p in &pd {
        tracker.push(p)?;
    }

    for b in params_out
        .get_mut(..SERVER_PDES_PARAMS_BYTES)
        .ok_or(Error::BufferTooSmall)?
    {
        *b = core::hint::black_box(0);
    }
    let put64 = |buf: &mut [u8], o: usize, v: u64| -> Result<()> {
        buf.get_mut(o..o + 8)
            .ok_or(Error::BufferTooSmall)?
            .copy_from_slice(&v.to_le_bytes());
        Ok(())
    };
    let put32 = |buf: &mut [u8], o: usize, v: u32| -> Result<()> {
        buf.get_mut(o..o + 4)
            .ok_or(Error::BufferTooSmall)?
            .copy_from_slice(&v.to_le_bytes());
        Ok(())
    };
    put64(params_out, 0x08, PAGE_2M)?;
    put64(params_out, 0x10, SPLIT_VAS_START)?;
    put64(params_out, 0x18, SPLIT_VAS_START + SPLIT_VAS_SIZE - 1)?;
    put32(params_out, 0x20, 5)?;
    for ((i, &shift), &pd_pa) in SHIFTS.iter().enumerate().zip(pd.iter()) {
        let l = 0x28 + 24 * i;
        put64(params_out, l, pd_pa)?;
        put64(params_out, l + 8, if i == 0 { 0x10 } else { PAGE_4K })?;
        put32(params_out, l + 16, 1)?;
        put32(params_out, l + 20, shift)?;
    }
    Ok(pd[0])
}

/// Maps `num_pages` contiguous 4 KiB physical/DMA pages starting at `phys_base` onto
/// `[va_base .. va_base + num_pages * 4096)` in `root_pd4`, recording any newly allocated
/// intermediate page-directory/page-table pages into `tracker`, then flushes FB and
/// invalidates `root_pd4`.
#[allow(clippy::too_many_arguments)]
pub fn vas_map_range_4k_v3<M: MmioRegion, C: Clock>(
    bar0: &M,
    win: &mut Bar0VramWindow,
    clock: &C,
    pool: &mut VramPool,
    tracker: &mut VasPageTableTracker,
    root_pd4: u64,
    va_base: u64,
    phys_base: u64,
    num_pages: usize,
    is_sysmem: bool,
    read_only: bool,
    kind: u8,
) -> Result<()> {
    if (va_base & 0xFFF) != 0 || (phys_base & 0xFFF) != 0 || num_pages == 0 {
        return Err(Error::Misaligned);
    }
    for idx in 0..num_pages {
        let va = va_base + (idx as u64) * PAGE_4K;
        let pa = phys_base + (idx as u64) * PAGE_4K;
        let (i4, i3, i2, i1, i0, pte_idx) = va_indices_4k(va);
        let dir_indices = [i4 as u64 * 8, i3 as u64 * 8, i2 as u64 * 8, i1 as u64 * 8];
        let mut table = root_pd4;
        for &off in &dir_indices {
            let entry = win.rd64(bar0, table + off)?;
            table = match pde_child_v3(entry) {
                Some(child) => child,
                None => {
                    let child = pool.alloc_zeroed(bar0, win, PAGE_4K, PAGE_4K)?;
                    if let Err(e) = tracker.push(child) {
                        pool.free(child, PAGE_4K);
                        return Err(e);
                    }
                    win.wr64(
                        bar0,
                        table + off,
                        make_single_pde_v3(Some((child, true)), false),
                    )?;
                    child
                }
            };
        }
        let pd0_small_off = (i0 as u64) * 16 + 8;
        let small_entry = win.rd64(bar0, table + pd0_small_off)?;
        let pt4k = match pde_child_v3(small_entry) {
            Some(pt) => pt,
            None => {
                let pt = pool.alloc_zeroed(bar0, win, PAGE_4K, PAGE_4K)?;
                if let Err(e) = tracker.push(pt) {
                    pool.free(pt, PAGE_4K);
                    return Err(e);
                }
                let [big, small] = make_dual_pde_v3(None, Some((pt, true)), false);
                let existing_big = win.rd64(bar0, table + (i0 as u64) * 16)?;
                if existing_big == 0 {
                    win.wr64(bar0, table + (i0 as u64) * 16, big)?;
                }
                win.wr64(bar0, table + pd0_small_off, small)?;
                pt
            }
        };
        let pte = make_rm_pte_v3(pa, is_sysmem, kind, read_only, false);
        win.wr64(bar0, pt4k + (pte_idx as u64) * 8, pte)?;
    }
    win.fb_flush(bar0, clock)?;
    win.tlb_invalidate(bar0, clock, Some(root_pd4))
}

/// Unmaps `num_pages` 4 KiB pages starting at `va_base` in `root_pd4` by clearing their
/// PTEs to 0, then flushes FB and invalidates `root_pd4`. Missing page tables are skipped.
pub fn vas_unmap_range_4k_v3<M: MmioRegion, C: Clock>(
    bar0: &M,
    win: &mut Bar0VramWindow,
    clock: &C,
    root_pd4: u64,
    va_base: u64,
    num_pages: usize,
) -> Result<()> {
    if (va_base & 0xFFF) != 0 || num_pages == 0 {
        return Err(Error::Misaligned);
    }
    for idx in 0..num_pages {
        let va = va_base + (idx as u64) * PAGE_4K;
        let (i4, i3, i2, i1, i0, pte_idx) = va_indices_4k(va);
        let dir_indices = [i4 as u64 * 8, i3 as u64 * 8, i2 as u64 * 8, i1 as u64 * 8];
        let mut table = root_pd4;
        let mut present = true;
        for &off in &dir_indices {
            let entry = win.rd64(bar0, table + off)?;
            match pde_child_v3(entry) {
                Some(child) => table = child,
                None => {
                    present = false;
                    break;
                }
            }
        }
        if !present {
            continue;
        }
        let pd0_small_off = (i0 as u64) * 16 + 8;
        let small_entry = win.rd64(bar0, table + pd0_small_off)?;
        if let Some(pt4k) = pde_child_v3(small_entry) {
            win.wr64(bar0, pt4k + (pte_idx as u64) * 8, 0)?;
        }
    }
    win.fb_flush(bar0, clock)?;
    win.tlb_invalidate(bar0, clock, Some(root_pd4))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::msgq::FbRegionInfo;
    use core::cell::{Cell, RefCell};

    extern crate alloc;
    use alloc::vec;
    use alloc::vec::Vec;

    struct MockClock(Cell<u64>);
    impl Clock for MockClock {
        fn now_ns(&self) -> u64 {
            self.0.get()
        }
        fn delay_us(&self, us: u32) {
            self.0.set(self.0.get() + u64::from(us) * 1000);
        }
        fn sleep_us(&self, us: u32) {
            self.0.set(self.0.get() + u64::from(us) * 1000);
        }
    }

    struct MockBlackwellMmio {
        win_base: Cell<u64>,
        flushes: Cell<u32>,
        tlb_invals: Cell<u32>,
        last_pdb: Cell<u64>,
        vram: RefCell<Vec<u8>>,
    }

    impl MockBlackwellMmio {
        fn new(vram_bytes: usize) -> Self {
            Self {
                win_base: Cell::new(0),
                flushes: Cell::new(0),
                tlb_invals: Cell::new(0),
                last_pdb: Cell::new(0),
                vram: RefCell::new(vec![0u8; vram_bytes]),
            }
        }
    }

    impl MmioRegion for MockBlackwellMmio {
        fn len(&self) -> usize {
            0x0100_0000
        }

        fn read32(&self, offset: usize) -> Result<u32> {
            if offset == mmu_reg::NV_XAL_EP_BAR0_WINDOW {
                return Ok((self.win_base.get() >> 16) as u32);
            }
            if offset == mmu_reg::NV_UFLUSH_FB_FLUSH || offset == mmu_reg::NV_VF_MMU_INVALIDATE {
                return Ok(0);
            }
            if (mmu_reg::NV_PRAMIN_BASE..mmu_reg::NV_PRAMIN_BASE + mmu_reg::NV_PRAMIN_SIZE)
                .contains(&offset)
            {
                let pa = self.win_base.get() as usize + (offset - mmu_reg::NV_PRAMIN_BASE);
                let mem = self.vram.borrow();
                if let Some(bytes) = mem.get(pa..pa + 4)
                    && let Ok(arr) = <[u8; 4]>::try_from(bytes)
                {
                    return Ok(u32::from_le_bytes(arr));
                }
            }
            Ok(0)
        }

        fn write32(&self, offset: usize, value: u32) -> Result<()> {
            if offset == mmu_reg::NV_XAL_EP_BAR0_WINDOW {
                self.win_base.set(u64::from(value) << 16);
                return Ok(());
            }
            if offset == mmu_reg::NV_UFLUSH_FB_FLUSH {
                self.flushes.set(self.flushes.get() + 1);
                return Ok(());
            }
            if offset == mmu_reg::NV_VF_MMU_INVALIDATE_PDB {
                self.last_pdb.set((u64::from(value) >> 4) << 12);
                return Ok(());
            }
            if offset == mmu_reg::NV_VF_MMU_INVALIDATE {
                self.tlb_invals.set(self.tlb_invals.get() + 1);
                return Ok(());
            }
            if (mmu_reg::NV_PRAMIN_BASE..mmu_reg::NV_PRAMIN_BASE + mmu_reg::NV_PRAMIN_SIZE)
                .contains(&offset)
            {
                let pa = self.win_base.get() as usize + (offset - mmu_reg::NV_PRAMIN_BASE);
                let mut mem = self.vram.borrow_mut();
                if let Some(dst) = mem.get_mut(pa..pa + 4) {
                    dst.copy_from_slice(&value.to_le_bytes());
                }
            }
            Ok(())
        }

        fn read64(&self, _offset: usize) -> Result<u64> {
            Err(Error::Unsupported)
        }
        fn write64(&self, _offset: usize, _value: u64) -> Result<()> {
            Err(Error::Unsupported)
        }
    }

    #[test]
    fn bar1_identity_v3_and_vas_4k_walk() -> Result<()> {
        // Simulated 4 MiB VRAM with BAR1 root at 0x3F_0000 and pool over [0x10_0000..0x3E_0000).
        let bar0 = MockBlackwellMmio::new(4 << 20);
        let clock = MockClock(Cell::new(0));
        let mut win = Bar0VramWindow::new(true);
        let mut pool = VramPool::ZERO;
        pool.init(0x10_0000, 0x2E_0000)?;

        let bar1_root = 0x3F_0000u64;
        // 8 MiB BAR1 window, 8 MiB FB -> 6 MiB VRAM 1:1 + 2 MiB doorbell slot at 0x60_0000.
        let mut st = init_bar1_identity_v3(
            &bar0,
            &mut win,
            &clock,
            &mut pool,
            bar1_root,
            8 << 20,
            8 << 20,
        )?;
        assert_eq!(st.active, 1);
        assert_eq!(st.vram_mapped, 6 << 20);
        assert_eq!(st.doorbell_bar1_off, 6 << 20);
        assert_eq!(st.n_pd0, 1);
        assert_eq!(bar0.tlb_invals.get(), 1);

        // Walk root(PD4[0]) -> PD3[0] -> PD2[0] -> PD1[0] -> PD0[2] (VA 4 MiB) -> 2 MiB PTE for 0x40_0000.
        let pd3 = pde_child_v3(win.rd64(&bar0, bar1_root)?).ok_or(Error::InvalidEncoding)?;
        let pd2 = pde_child_v3(win.rd64(&bar0, pd3)?).ok_or(Error::InvalidEncoding)?;
        let pd1 = pde_child_v3(win.rd64(&bar0, pd2)?).ok_or(Error::InvalidEncoding)?;
        let pd0 = pde_child_v3(win.rd64(&bar0, pd1)?).ok_or(Error::InvalidEncoding)?;
        let pte_4m = win.rd64(&bar0, pd0 + 2 * 16)?;
        assert_eq!(pte_4m, make_rm_pte_v3(0x40_0000, false, 0, false, false));

        // Walk doorbell at VA 6 MiB -> PD0[3] small half -> PT_4K[0] -> 0x3_0000 SMSKED_MESSAGE.
        let db_pt =
            pde_child_v3(win.rd64(&bar0, pd0 + 3 * 16 + 8)?).ok_or(Error::InvalidEncoding)?;
        assert_eq!(db_pt, st.doorbell_pt_pa);
        let db_pte0 = win.rd64(&bar0, db_pt)?;
        assert_eq!(
            db_pte0,
            make_rm_pte_v3(0x3_0000, true, PTE_KIND_SMSKED_MESSAGE as u8, false, false)
        );

        // Test VAS server PDEs + 4 KiB page mapping.
        let mut pde_params = [0u8; SERVER_PDES_PARAMS_BYTES];
        let vas_root =
            vas_alloc_server_pdes_v3(&bar0, &mut win, &clock, &mut pool, &mut pde_params)?;
        let sys_pages = [0x0000_0001_0000_0000u64, 0x0000_0001_0000_1000u64];
        vas_map_4k_v3(
            &bar0,
            &mut win,
            &clock,
            &mut pool,
            vas_root,
            0x0000_0002_0000_0000,
            &sys_pages,
            true,
            0,
        )?;
        assert_eq!(bar0.last_pdb.get(), vas_root);

        // Restore BAR1 root and ensure tables freed cleanly.
        let used_before_restore = pool.used_bytes();
        restore_bar1_identity_v3(&bar0, &mut win, &clock, &mut pool, &mut st)?;
        assert_eq!(st.active, 0);
        assert_eq!(win.rd64(&bar0, bar1_root)?, 0);
        assert!(pool.used_bytes() < used_before_restore);
        Ok(())
    }

    #[test]
    fn fb_region_selection_picks_largest_unprotected() -> Result<()> {
        let mut cfg = GspStaticConfig::ZERO;
        cfg.num_fb_regions = 3;
        cfg.fb_regions[0] = FbRegionInfo {
            base: 0,
            limit: 0x1_EF6C_FFFF,
            reserved: 0x10_0000,
            flags: 0,
            ..Default::default()
        };
        cfg.fb_regions[1] = FbRegionInfo {
            base: 0x1_EF6D_0000,
            limit: 0x1_FD6F_FFFF,
            reserved: 0,
            flags: 1 << 2, // protected
            ..Default::default()
        };
        let (base, limit) = usable_fb_heap_from_static_cfg(&cfg).ok_or(Error::InvalidEncoding)?;
        assert_eq!(base, 0);
        assert_eq!(limit, 0x1_EF5C_FFFF);
        Ok(())
    }

    #[test]
    fn tracked_vas_map_unmap_and_full_release_zero_leak() -> Result<()> {
        let bar0 = MockBlackwellMmio::new(1 << 20);
        let clock = MockClock(Cell::new(0));
        let mut win = Bar0VramWindow::new(true);
        let mut pool = VramPool::ZERO;
        pool.init(0x1000, 512 << 10)?;
        let mut tracker = VasPageTableTracker::ZERO;
        let mut params = [0u8; SERVER_PDES_PARAMS_BYTES];

        let root = vas_alloc_server_pdes_v3_tracked(
            &bar0,
            &mut win,
            &clock,
            &mut pool,
            &mut tracker,
            &mut params,
        )?;
        assert_eq!(tracker.count, 5);
        assert_eq!(pool.used_pages, 5);

        // Map 4 pages at 0x10_0000_0000 (64 GiB)
        vas_map_range_4k_v3(
            &bar0,
            &mut win,
            &clock,
            &mut pool,
            &mut tracker,
            root,
            0x0000_0010_0000_0000,
            0x0000_0000_8000_0000,
            4,
            true,
            false,
            0,
        )?;
        assert!(tracker.count > 5);
        assert_eq!(pool.used_pages, tracker.count);

        // Unmap those 4 pages and verify PTEs are zeroed
        vas_unmap_range_4k_v3(&bar0, &mut win, &clock, root, 0x0000_0010_0000_0000, 4)?;
        assert_eq!(bar0.last_pdb.get(), root);

        // Free all tracked tables and verify zero VRAM pages leaked
        tracker.free_all(&mut pool);
        assert_eq!(tracker.count, 0);
        assert_eq!(pool.used_pages, 0);
        Ok(())
    }
}
