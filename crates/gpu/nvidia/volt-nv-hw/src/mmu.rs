//! Exact Hopper (`GH100`) & Blackwell (`GB10x`/`GB20x`) 6-level 57-bit MMU V3
//! page-table entry encoders and page-tree geometry (`#![no_std]`, zero deps).
//!
//! Matches NVIDIA `uvm_hopper_mmu.c`, `uvm_blackwell_mmu.c`, and `dev_mmu.h`
//! (ported from `nvdriver`'s `uvm/mmu_v3.rs`):
//! - Depth 0: PDE4 (`56:56`, 1 bit, 2 entries × 8 B)
//! - Depth 1: PDE3 (`55:47`, 9 bits, 512 entries × 8 B)
//! - Depth 2: PDE2 (`46:38`, 9 bits, or 256 GiB leaf PTE on Blackwell discrete)
//! - Depth 3: PDE1 (`37:29`, 9 bits, or 512 MiB leaf PTE)
//! - Depth 4: PDE0 (`28:21`, 8 bits, 256 dual entries × 16 B: low = BIG 64K / 2M PTE, high = SMALL 4K)
//! - Depth 5: PTE_64K (`20:16`, 5 bits, 256 B) / PTE_4K (`20:12`, 9 bits, 4 KiB)

pub const PAGE_4K: u64 = 1 << 12;
pub const PAGE_64K: u64 = 1 << 16;
pub const PAGE_2M: u64 = 1 << 21;
pub const PAGE_512M: u64 = 1 << 29;
pub const PAGE_256G: u64 = 1 << 38;

pub const NUM_VA_BITS: u32 = 57;

/// `NV_MMU_VER3_PTE_APERTURE_*` (bits `2:1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MmuV3Aperture {
    Video,
    Peer(u8),
    SystemCoherent,
    SystemNonCoherent,
}

/// GPU page access protection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MmuV3Protection {
    ReadOnly,
    ReadWrite,
    ReadWriteAtomic,
}

/// `NV_MMU_VER3_PDE_APERTURE_*` (bits `2:1`).
pub const PDE_APERTURE_INVALID: u64 = 0 << 1;
pub const PDE_APERTURE_VIDEO_MEMORY: u64 = 1 << 1;
pub const PDE_APERTURE_SYSTEM_COHERENT_MEMORY: u64 = 2 << 1;
pub const PDE_APERTURE_SYSTEM_NON_COHERENT_MEMORY: u64 = 3 << 1;

/// `NV_MMU_VER3_PDE_PCF_*` (bits `5:3`).
pub const PDE_PCF_VALID_CACHED_ATS_ALLOWED: u64 = 0x0;
pub const PDE_PCF_VALID_UNCACHED_ATS_ALLOWED: u64 = 0x1;
pub const PDE_PCF_VALID_CACHED_ATS_NOT_ALLOWED: u64 = 0x2;
pub const PDE_PCF_VALID_UNCACHED_ATS_NOT_ALLOWED: u64 = 0x3;
pub const PDE_PCF_INVALID_ATS_ALLOWED: u64 = 0x0;
pub const PDE_PCF_SPARSE_ATS_ALLOWED: u64 = 0x1;
pub const PDE_PCF_INVALID_ATS_NOT_ALLOWED: u64 = 0x2;
pub const PDE_PCF_SPARSE_ATS_NOT_ALLOWED: u64 = 0x3;

/// `NV_MMU_VER3_PTE_VALID_TRUE` (bit `0`).
pub const PTE_VALID_TRUE: u64 = 1 << 0;

/// `NV_MMU_VER3_PTE_PCF_*` invalid-entry encodings (bits `7:3`, `VALID=0`).
pub const PTE_PCF_INVALID: u64 = 0x00;
pub const PTE_PCF_SPARSE: u64 = 0x01;
pub const PTE_PCF_MAPPING_NOWHERE: u64 = 0x02;
pub const PTE_PCF_NO_VALID_4KB_PAGE: u64 = 0x03;

/// `NV_MMU_VER3_PTE_PCF_*` valid-entry encodings (bits `7:3`, `VALID=1`).
pub const PTE_PCF_REGULAR_RW_ATOMIC_CACHED_ACE: u64 = 0x00;
pub const PTE_PCF_REGULAR_RW_ATOMIC_UNCACHED_ACE: u64 = 0x01;
pub const PTE_PCF_REGULAR_RW_NO_ATOMIC_CACHED_ACE: u64 = 0x08;
pub const PTE_PCF_REGULAR_RW_NO_ATOMIC_UNCACHED_ACE: u64 = 0x09;
pub const PTE_PCF_REGULAR_RO_NO_ATOMIC_CACHED_ACE: u64 = 0x0C;
pub const PTE_PCF_REGULAR_RO_NO_ATOMIC_UNCACHED_ACE: u64 = 0x0D;
pub const PTE_PCF_REGULAR_RW_ATOMIC_CACHED_ACD: u64 = 0x10;
pub const PTE_PCF_REGULAR_RW_ATOMIC_UNCACHED_ACD: u64 = 0x11;
pub const PTE_PCF_REGULAR_RW_NO_ATOMIC_CACHED_ACD: u64 = 0x18;
pub const PTE_PCF_REGULAR_RW_NO_ATOMIC_UNCACHED_ACD: u64 = 0x19;
pub const PTE_PCF_REGULAR_RO_NO_ATOMIC_CACHED_ACD: u64 = 0x1C;
pub const PTE_PCF_REGULAR_RO_NO_ATOMIC_UNCACHED_ACD: u64 = 0x1D;
pub const PTE_PCF_PRIVILEGE_RO_NO_ATOMIC_UNCACHED_ACD: u64 = 0x1F;

/// `NV_MMU_PTE_KIND_*` for Hopper/Blackwell (bits `11:8`).
pub const PTE_KIND_PITCH: u64 = 0x0;
pub const PTE_KIND_GENERIC_MEMORY: u64 = 0x6;
pub const PTE_KIND_SMSKED_MESSAGE: u64 = 0xF;

/// `NV_MMU_VER3_PDE_ADDRESS` / `_PTE_ADDRESS` mask (bits `51:12`).
pub const PDE_ADDRESS_MASK: u64 = 0x000F_FFFF_FFFF_F000;

/// Extracts the 6 Hopper/Blackwell 57-bit VA indices `(pde4, pde3, pde2, pde1, pde0, pte4k)`.
#[inline]
pub const fn va_indices_4k(va: u64) -> (u16, u16, u16, u16, u16, u16) {
    (
        ((va >> 56) & 0x1) as u16,
        ((va >> 47) & 0x1FF) as u16,
        ((va >> 38) & 0x1FF) as u16,
        ((va >> 29) & 0x1FF) as u16,
        ((va >> 21) & 0xFF) as u16,
        ((va >> 12) & 0x1FF) as u16,
    )
}

/// Computes `NV_MMU_VER3_PTE_PCF` for protection, cacheability, and access-counter enable.
#[inline]
pub const fn pte_pcf_v3(prot: MmuV3Protection, cached: bool, access_counters_enabled: bool) -> u64 {
    match (access_counters_enabled, prot, cached) {
        (true, MmuV3Protection::ReadOnly, true) => PTE_PCF_REGULAR_RO_NO_ATOMIC_CACHED_ACE,
        (true, MmuV3Protection::ReadOnly, false) => PTE_PCF_REGULAR_RO_NO_ATOMIC_UNCACHED_ACE,
        (true, MmuV3Protection::ReadWrite, true) => PTE_PCF_REGULAR_RW_NO_ATOMIC_CACHED_ACE,
        (true, MmuV3Protection::ReadWrite, false) => PTE_PCF_REGULAR_RW_NO_ATOMIC_UNCACHED_ACE,
        (true, MmuV3Protection::ReadWriteAtomic, true) => PTE_PCF_REGULAR_RW_ATOMIC_CACHED_ACE,
        (true, MmuV3Protection::ReadWriteAtomic, false) => PTE_PCF_REGULAR_RW_ATOMIC_UNCACHED_ACE,
        (false, MmuV3Protection::ReadOnly, true) => PTE_PCF_REGULAR_RO_NO_ATOMIC_CACHED_ACD,
        (false, MmuV3Protection::ReadOnly, false) => PTE_PCF_REGULAR_RO_NO_ATOMIC_UNCACHED_ACD,
        (false, MmuV3Protection::ReadWrite, true) => PTE_PCF_REGULAR_RW_NO_ATOMIC_CACHED_ACD,
        (false, MmuV3Protection::ReadWrite, false) => PTE_PCF_REGULAR_RW_NO_ATOMIC_UNCACHED_ACD,
        (false, MmuV3Protection::ReadWriteAtomic, true) => PTE_PCF_REGULAR_RW_ATOMIC_CACHED_ACD,
        (false, MmuV3Protection::ReadWriteAtomic, false) => PTE_PCF_REGULAR_RW_ATOMIC_UNCACHED_ACD,
    }
}

/// Encodes a Hopper/Blackwell MMU V3 leaf PTE (`make_pte_hopper`).
#[inline]
pub const fn make_pte_v3(
    aperture: MmuV3Aperture,
    phys: u64,
    prot: MmuV3Protection,
    cached: bool,
    access_counters_enabled: bool,
) -> u64 {
    let ap_bits: u64 = match aperture {
        MmuV3Aperture::Video => 0,
        MmuV3Aperture::Peer(_) => 1,
        MmuV3Aperture::SystemCoherent => 2,
        MmuV3Aperture::SystemNonCoherent => 3,
    };
    let pcf = pte_pcf_v3(prot, cached, access_counters_enabled);
    let shifted = phys >> 12;
    let addr_bits = match aperture {
        MmuV3Aperture::Video => (shifted & 0x0FFF_FFFF) << 12,
        MmuV3Aperture::Peer(_)
        | MmuV3Aperture::SystemCoherent
        | MmuV3Aperture::SystemNonCoherent => (shifted & 0x00FF_FFFF_FFFF) << 12,
    };
    let peer_bits = match aperture {
        MmuV3Aperture::Peer(id) => ((id as u64) & 0x7) << 61,
        _ => 0,
    };
    PTE_VALID_TRUE
        | (ap_bits << 1)
        | (pcf << 3)
        | (PTE_KIND_GENERIC_MEMORY << 8)
        | addr_bits
        | peer_bits
}

/// Encodes a kernel-RM MMU V3 leaf PTE (`kgmmuTranslatePtePcfFromSw_GH100`):
/// access counters disabled (`0x10`), sysmem coherent uncached, VRAM cached, arbitrary 4-bit `kind`.
#[inline]
pub const fn make_rm_pte_v3(
    phys: u64,
    sysmem: bool,
    kind: u8,
    privileged: bool,
    read_only: bool,
) -> u64 {
    let pcf = 0x10
        | if sysmem { 0x1 } else { 0 }
        | if privileged { 0x2 } else { 0 }
        | if read_only { 0xC } else { 0 };
    PTE_VALID_TRUE
        | if sysmem { 2 << 1 } else { 0 }
        | (pcf << 3)
        | (((kind as u64) & 0xF) << 8)
        | (phys & PDE_ADDRESS_MASK)
}

/// Encodes a Hopper/Blackwell single PDE (PDE4, PDE3, PDE2, PDE1; `single_pde_hopper`).
#[inline]
pub const fn make_single_pde_v3(phys: Option<(u64, bool)>, ats_allowed: bool) -> u64 {
    let pcf = match (phys.is_some(), ats_allowed) {
        (true, true) => PDE_PCF_VALID_UNCACHED_ATS_ALLOWED,
        (true, false) => PDE_PCF_VALID_UNCACHED_ATS_NOT_ALLOWED,
        (false, true) => PDE_PCF_INVALID_ATS_ALLOWED,
        (false, false) => PDE_PCF_INVALID_ATS_NOT_ALLOWED,
    };
    let mut bits = pcf << 3;
    if let Some((addr, is_video)) = phys {
        let ap = if is_video {
            PDE_APERTURE_VIDEO_MEMORY
        } else {
            PDE_APERTURE_SYSTEM_COHERENT_MEMORY
        };
        bits |= ap | (((addr >> 12) & 0x00FF_FFFF_FFFF) << 12);
    }
    bits
}

/// Encodes a Hopper/Blackwell dual PDE0 (`make_pde_hopper`): `[big_64k_half, small_4k_half]`.
#[inline]
pub const fn make_dual_pde_v3(
    big: Option<(u64, bool)>,
    small: Option<(u64, bool)>,
    ats_allowed: bool,
) -> [u64; 2] {
    let big_pcf = match (big.is_some(), ats_allowed) {
        (true, true) => PDE_PCF_VALID_UNCACHED_ATS_ALLOWED,
        (true, false) => PDE_PCF_VALID_UNCACHED_ATS_NOT_ALLOWED,
        (false, true) => PDE_PCF_INVALID_ATS_ALLOWED,
        (false, false) => PDE_PCF_INVALID_ATS_NOT_ALLOWED,
    };
    let mut big_bits = big_pcf << 3;
    if let Some((addr, is_video)) = big {
        let ap = if is_video {
            PDE_APERTURE_VIDEO_MEMORY
        } else {
            PDE_APERTURE_SYSTEM_COHERENT_MEMORY
        };
        big_bits |= ap | (((addr >> 8) & 0x0FFF_FFFF_FFFF) << 8);
    }

    let small_pcf = match (small.is_some(), ats_allowed) {
        (true, true) => PDE_PCF_VALID_UNCACHED_ATS_ALLOWED,
        (true, false) => PDE_PCF_VALID_UNCACHED_ATS_NOT_ALLOWED,
        (false, true) => PDE_PCF_INVALID_ATS_ALLOWED,
        (false, false) => PDE_PCF_INVALID_ATS_NOT_ALLOWED,
    };
    let mut small_bits = small_pcf << 3;
    if let Some((addr, is_video)) = small {
        let ap = if is_video {
            PDE_APERTURE_VIDEO_MEMORY
        } else {
            PDE_APERTURE_SYSTEM_COHERENT_MEMORY
        };
        small_bits |= ap | (((addr >> 12) & 0x00FF_FFFF_FFFF) << 12);
    }

    [big_bits, small_bits]
}

/// Extracts child table physical address from a valid non-PTE MMU V3 directory entry.
#[inline]
pub const fn pde_child_v3(entry: u64) -> Option<u64> {
    if (entry & PTE_VALID_TRUE) != 0 || (entry & PDE_APERTURE_SYSTEM_NON_COHERENT_MEMORY) == 0 {
        None
    } else {
        Some(entry & PDE_ADDRESS_MASK)
    }
}

/// Exact `make_sked_reflected_pte_hopper`.
#[inline]
pub const fn make_sked_reflected_pte_v3() -> u64 {
    PTE_VALID_TRUE
        | (3 << 1)
        | (PTE_PCF_REGULAR_RW_ATOMIC_UNCACHED_ACE << 3)
        | (PTE_KIND_SMSKED_MESSAGE << 8)
}

/// Exact `make_sparse_pte_hopper`.
#[inline]
pub const fn make_sparse_pte_v3() -> u64 {
    PTE_PCF_SPARSE << 3
}

/// Exact `unmapped_pte_hopper`.
#[inline]
pub const fn unmapped_pte_v3(page_size: u64) -> u64 {
    if page_size == PAGE_64K {
        PTE_PCF_NO_VALID_4KB_PAGE << 3
    } else {
        0
    }
}

/// Exact `poisoned_pte_hopper`.
#[inline]
pub const fn poisoned_pte_v3() -> u64 {
    const POISON_ADDR: u64 = 0x002B_AD00_0000;
    PTE_VALID_TRUE
        | (PTE_PCF_PRIVILEGE_RO_NO_ATOMIC_UNCACHED_ACD << 3)
        | (PTE_KIND_GENERIC_MEMORY << 8)
        | (((POISON_ADDR >> 12) & 0x0FFF_FFFF) << 12)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blackwell_mmu_v3_bit_exact_vectors() {
        assert_eq!(make_sked_reflected_pte_v3(), 0x0000_0000_0000_0F0F);
        assert_eq!(make_sparse_pte_v3(), 0x0000_0000_0000_0008);
        assert_eq!(unmapped_pte_v3(PAGE_4K), 0);
        assert_eq!(unmapped_pte_v3(PAGE_2M), 0);
        assert_eq!(unmapped_pte_v3(PAGE_64K), 0x18);
        assert_eq!(poisoned_pte_v3(), 0x0000_002B_AD00_06F9);

        let sys_pte = make_pte_v3(
            MmuV3Aperture::SystemCoherent,
            0x1_2345_6000,
            MmuV3Protection::ReadWriteAtomic,
            false,
            true,
        );
        assert_eq!(sys_pte, 0x0000_0001_2345_660D);

        let pde = make_single_pde_v3(Some((0x1_EF46_5000, true)), false);
        assert_eq!(pde_child_v3(pde), Some(0x1_EF46_5000));
        assert_eq!(
            pde & 0x3F,
            PDE_APERTURE_VIDEO_MEMORY | (PDE_PCF_VALID_UNCACHED_ATS_NOT_ALLOWED << 3)
        );

        let [big, small] = make_dual_pde_v3(None, Some((0x1_EE00_0000, true)), false);
        assert_eq!(pde_child_v3(big), None);
        assert_eq!(pde_child_v3(small), Some(0x1_EE00_0000));

        // 2 MiB VRAM RM PTE (cached, ACD, pitch kind=0)
        let rm_vram = make_rm_pte_v3(0x0020_0000, false, 0, false, false);
        assert_eq!(rm_vram, 0x0020_0081);

        // VF doorbell 4 KiB PTE (sysmem coherent, SMSKED_MESSAGE kind=0xf)
        let db_pte = make_rm_pte_v3(0x3_0000, true, PTE_KIND_SMSKED_MESSAGE as u8, false, false);
        assert_eq!(db_pte, 0x0003_0F8D);
    }
}
