//! Linux kernel module adapter (`kbuild`) for `volt-nv-kmd`.
//!
//! Bridges Linux PCI/BAR0/Clock/PM primitives (supplied by `kbuild/volt_nv_shim.c` or
//! future in-tree Rust-for-Linux `kernel` bindings) into `volt_hal::PlatformHal` so
//! `volt-nv-kmd` and `volt-nv-gsp` run unchanged inside `volt_nv.ko`.

#![no_std]

use core::ffi::c_void;
use volt_core::{ByteWriter, Error, PowerProfile, Result};
use volt_hal::{
    Clock, DmaAddr, DmaAllocator, DmaBuffer, MmioRegion, PlatformHal, PowerDomain, PowerState,
};
use volt_nv_gsp::{
    FSP_COT_PACKET_SIZE, FmcBootDmaAddrs, FmcFirmwareSlices, FspCotParams,
    GB20X_FRTS_VIDMEM_OFFSET_R620, GSP_FW_WPR_META_REV_1, GSP_FW_WPR_META_REV_2,
    GspArgumentsCached, GspFirmwareSlices, GspFmcBootParams, GspFwWprMeta, GspMsgQueueInitArgs,
    LibosMemoryRegionInitArgument, LibosRegionKind, LibosRegionLoc, MsgqTxHeaderV2, NvFwBootloader,
    Radix3Layout, build_radix3_contiguous, build_radix3_scatter, encode_fsp_cot_packet,
    init_shared_queue_page_table, program_fmc_boot_regs, reset_gsp_engine, send_fsp_emem_packet,
    start_fmc_and_wait_br, wait_fsp_secure_boot,
};
use volt_nv_hw::chipset::{Architecture, decode_vram_size_bytes};
use volt_nv_hw::regs::{gsp, mmu, pmc};
pub use volt_nv_kmd::NvDevice;

/// Linux module metadata constants.
pub const MODULE_NAME: &str = "volt_nv";
pub const MODULE_DESCRIPTION: &str = "Volt zero-copy GSP-backed NVIDIA GPU kernel driver";

/// C ABI function table provided by `kbuild/volt_nv_shim.c` to implement `volt_hal::PlatformHal`.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct VoltLinuxHalOps {
    pub ctx: *mut c_void,
    pub bar0_len: usize,
    pub bar0_read32: Option<unsafe extern "C" fn(ctx: *mut c_void, offset: usize) -> u32>,
    pub bar0_write32: Option<unsafe extern "C" fn(ctx: *mut c_void, offset: usize, val: u32)>,
    pub now_ns: Option<unsafe extern "C" fn(ctx: *mut c_void) -> u64>,
    pub delay_us: Option<unsafe extern "C" fn(ctx: *mut c_void, us: u32)>,
    pub sleep_us: Option<unsafe extern "C" fn(ctx: *mut c_void, us: u32)>,
    pub dma_alloc_coherent:
        Option<unsafe extern "C" fn(ctx: *mut c_void, size: usize, out_dma: *mut u64) -> *mut u8>,
    pub dma_free_coherent: Option<
        unsafe extern "C" fn(ctx: *mut c_void, size: usize, cpu_ptr: *mut u8, dma_addr: u64),
    >,
}

/// Summary of zero-copy parsed GSP/FMC firmware images and Radix-3 DMA setup.
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct VoltFwPrepSummary {
    pub gsp_fwimage_bytes: u64,
    pub gsp_sig_bytes: u32,
    pub fmc_image_bytes: u32,
    pub fmc_hash_bytes: u32,
    pub fmc_sig_bytes: u32,
    pub radix3_table_pages: u32,
    pub radix3_table_bytes: u32,
    pub radix3_dma_addr: u64,
    pub wpr2_start: u64,
    pub wpr2_end: u64,
}

/// Probe summary returned to `volt_nv_shim.c` for clean `dev_info` logging.
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct VoltProbeSummary {
    pub boot0: u32,
    pub boot42: u32,
    /// Architecture enum code: 1=Turing, 2=Ampere, 3=Ada, 4=Hopper, 5=Blackwell.
    pub arch_kind: u8,
    pub arch_id: u8,
    pub impl_id: u8,
    pub major_rev: u8,
    pub minor_rev: u8,
    pub uses_hopper_gsp_boot: u8,
    pub is_blackwell_gb20x: u8,
    pub _pad: u8,
    pub vram_bytes: u64,
    pub gsp_riscv_cpuctl: u32,
    pub wpr_layout_ok: u32,
    pub wpr2_start: u64,
    pub wpr2_end: u64,
}

/// Linux BAR0 MMIO region backed by `VoltLinuxHalOps`.
#[derive(Debug)]
pub struct LinuxMmio {
    ops: VoltLinuxHalOps,
}

impl MmioRegion for LinuxMmio {
    fn len(&self) -> usize {
        self.ops.bar0_len
    }

    fn read32(&self, offset: usize) -> Result<u32> {
        if offset
            .checked_add(4)
            .is_none_or(|end| end > self.ops.bar0_len)
        {
            return Err(Error::UnexpectedEof);
        }
        let f = self.ops.bar0_read32.ok_or(Error::Unsupported)?;
        // SAFETY: `ctx` and `bar0_read32` are provided by the Linux PCI shim for the mapped BAR0.
        Ok(unsafe { f(self.ops.ctx, offset) })
    }

    fn write32(&self, offset: usize, value: u32) -> Result<()> {
        if offset
            .checked_add(4)
            .is_none_or(|end| end > self.ops.bar0_len)
        {
            return Err(Error::UnexpectedEof);
        }
        let f = self.ops.bar0_write32.ok_or(Error::Unsupported)?;
        // SAFETY: `ctx` and `bar0_write32` are provided by the Linux PCI shim for the mapped BAR0.
        unsafe { f(self.ops.ctx, offset, value) };
        Ok(())
    }

    fn read64(&self, offset: usize) -> Result<u64> {
        let lo = self.read32(offset)?;
        let hi = self.read32(offset.checked_add(4).ok_or(Error::UnexpectedEof)?)?;
        Ok(u64::from(lo) | (u64::from(hi) << 32))
    }

    fn write64(&self, offset: usize, value: u64) -> Result<()> {
        self.write32(offset, value as u32)?;
        self.write32(
            offset.checked_add(4).ok_or(Error::UnexpectedEof)?,
            (value >> 32) as u32,
        )
    }
}

/// Placeholder coherent DMA buffer (expanded when GSP firmware loading is wired in).
#[derive(Debug)]
pub struct LinuxDmaBuf;

impl DmaBuffer for LinuxDmaBuf {
    fn dma_addr(&self) -> DmaAddr {
        DmaAddr(0)
    }
    fn len(&self) -> usize {
        0
    }
    fn as_slice(&self) -> &[u8] {
        &[]
    }
    fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut []
    }
}

/// Linux coherent DMA allocator stub.
#[derive(Debug)]
pub struct LinuxDma;

impl DmaAllocator for LinuxDma {
    type Buffer = LinuxDmaBuf;

    fn alloc_coherent(&self, _size: usize, _align: usize) -> Result<Self::Buffer> {
        Err(Error::Unsupported)
    }
}

/// Linux monotonic clock & energy-efficient sleep backed by `VoltLinuxHalOps`.
#[derive(Debug)]
pub struct LinuxClock {
    ops: VoltLinuxHalOps,
}

impl Clock for LinuxClock {
    fn now_ns(&self) -> u64 {
        match self.ops.now_ns {
            // SAFETY: callback supplied by the Linux PCI shim.
            Some(f) => unsafe { f(self.ops.ctx) },
            None => 0,
        }
    }

    fn delay_us(&self, us: u32) {
        if let Some(f) = self.ops.delay_us {
            // SAFETY: callback supplied by the Linux PCI shim.
            unsafe { f(self.ops.ctx, us) };
        }
    }

    fn sleep_us(&self, us: u32) {
        if let Some(f) = self.ops.sleep_us {
            // SAFETY: callback supplied by the Linux PCI shim.
            unsafe { f(self.ops.ctx, us) };
        }
    }
}

/// Linux runtime PM domain state tracker.
#[derive(Debug)]
pub struct LinuxPower {
    state: PowerState,
    profile: PowerProfile,
}

impl PowerDomain for LinuxPower {
    fn current_state(&self) -> PowerState {
        self.state
    }

    fn request_state(&mut self, target: PowerState) -> Result<()> {
        self.state = target;
        Ok(())
    }

    fn set_power_profile(&mut self, profile: PowerProfile) -> Result<()> {
        self.profile = profile;
        Ok(())
    }
}

/// Concrete `PlatformHal` implementation for the Linux kernel module.
#[derive(Debug)]
pub struct LinuxHal {
    mmio: LinuxMmio,
    dma: LinuxDma,
    clock: LinuxClock,
    power: LinuxPower,
}

impl LinuxHal {
    pub const fn new(ops: VoltLinuxHalOps) -> Self {
        Self {
            mmio: LinuxMmio { ops },
            dma: LinuxDma,
            clock: LinuxClock { ops },
            power: LinuxPower {
                state: PowerState::Active,
                profile: PowerProfile::Balanced,
            },
        }
    }
}

impl PlatformHal for LinuxHal {
    type Mmio = LinuxMmio;
    type Dma = LinuxDma;
    type Clock = LinuxClock;
    type Power = LinuxPower;

    fn bar0(&self) -> &Self::Mmio {
        &self.mmio
    }
    fn dma(&self) -> &Self::Dma {
        &self.dma
    }
    fn clock(&self) -> &Self::Clock {
        &self.clock
    }
    fn power(&mut self) -> &mut Self::Power {
        &mut self.power
    }
}

/// Read-only hardware probe entrypoint invoked from `kbuild/volt_nv_shim.c`.
///
/// Maps no memory and performs no destructive register writes: only reads
/// `NV_PMC_BOOT_0`, `NV_PMC_BOOT_42`, `NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE`, and
/// `NV_PGSP_RISCV_CPUCTL`, then computes the expected WPR2 layout.
///
/// Returns `0` on success, or a negative Linux errno (`-EINVAL`, `-ENODEV`, `-EIO`).
///
/// # Safety
/// `ops` and `out` must be valid, non-null pointers for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn volt_nv_linux_probe(
    ops: *const VoltLinuxHalOps,
    pci_device_id: u16,
    out: *mut VoltProbeSummary,
) -> i32 {
    if ops.is_null() || out.is_null() {
        return -22; // -EINVAL
    }
    // SAFETY: Checked non-null above; caller guarantees valid pointers.
    let ops_val = unsafe { *ops };
    let hal = LinuxHal::new(ops_val);

    let boot0 = match hal.bar0().read32(pmc::NV_PMC_BOOT_0) {
        Ok(v) => v,
        Err(_) => return -5, // -EIO
    };
    let boot42 = match hal.bar0().read32(pmc::NV_PMC_BOOT_42) {
        Ok(v) => v,
        Err(_) => return -5, // -EIO
    };
    // Always populate raw boot registers so the shim can log them even if chipset decode fails.
    unsafe {
        (*out).boot0 = boot0;
        (*out).boot42 = boot42;
    }

    let mut vram_reg_legacy = 0u32;
    let mut vram_reg_bw = 0u32;
    let mut gsp_cpuctl = 0u32;
    // After PCI FLR or D3cold exit, Blackwell FSP/devinit may briefly return 0xBADFxxxx on MMU/GSP PRI.
    for _ in 0..100 {
        vram_reg_legacy = hal
            .bar0()
            .read32(mmu::NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE_LEGACY)
            .unwrap_or(0);
        vram_reg_bw = hal
            .bar0()
            .read32(mmu::NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE_BLACKWELL)
            .unwrap_or(0);
        gsp_cpuctl = hal.bar0().read32(gsp::reg(gsp::RISCV_CPUCTL)).unwrap_or(0);
        if (gsp_cpuctl & 0xFFFF_0000) != 0xBADF_0000
            && (decode_vram_size_bytes(vram_reg_bw) != 0
                || decode_vram_size_bytes(vram_reg_legacy) != 0)
        {
            break;
        }
        hal.clock().sleep_us(5_000);
    }

    let dev = match NvDevice::probe(hal, pci_device_id) {
        Ok(d) => d,
        Err(Error::Unsupported) => return -19, // -ENODEV
        Err(_) => return -5,                   // -EIO
    };

    let chip = dev.chipset();
    let vram_bytes = if chip.uses_hopper_gsp_boot() {
        let bw = decode_vram_size_bytes(vram_reg_bw);
        if bw != 0 {
            bw
        } else {
            decode_vram_size_bytes(vram_reg_legacy)
        }
    } else {
        decode_vram_size_bytes(vram_reg_legacy)
    };
    let rev = if chip.uses_hopper_gsp_boot() {
        GSP_FW_WPR_META_REV_2
    } else {
        GSP_FW_WPR_META_REV_1
    };

    // Estimate standard WPR2 placement (48 MiB ELF + 256 KiB booter placeholder).
    let (wpr_layout_ok, wpr2_start, wpr2_end) =
        match GspFwWprMeta::compute_layout(vram_bytes, 48 * 1024 * 1024, 256 * 1024, rev) {
            Ok(meta) => (1, meta.gsp_fw_wpr_start, meta.gsp_fw_wpr_end),
            Err(_) => (0, 0, 0),
        };

    let arch_kind = match chip.arch {
        Architecture::Turing => 1,
        Architecture::Ampere => 2,
        Architecture::Ada => 3,
        Architecture::Hopper => 4,
        Architecture::Blackwell => 5,
    };

    let summary = VoltProbeSummary {
        boot0,
        boot42,
        arch_kind,
        arch_id: chip.arch_id,
        impl_id: chip.impl_id,
        major_rev: chip.major_rev,
        minor_rev: chip.minor_rev,
        uses_hopper_gsp_boot: u8::from(chip.uses_hopper_gsp_boot()),
        is_blackwell_gb20x: u8::from(chip.is_blackwell_gb20x()),
        _pad: 0,
        vram_bytes,
        gsp_riscv_cpuctl: gsp_cpuctl,
        wpr_layout_ok,
        wpr2_start,
        wpr2_end,
    };

    // SAFETY: `out` checked non-null above.
    unsafe { *out = summary };
    0
}

/// Zero-copy parses `gsp-*.bin` (ELF64) and `fmc-*.bin` (ELF32), computes the exact
/// WPR2 layout and Radix-3 table dimensions, verifies coherent DMA allocation & Radix-3
/// population, and frees the test DMA buffer cleanly before returning.
///
/// # Safety
/// `ops`, `gsp_fw`, `fmc_fw`, and `out` must be valid for their respective lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn volt_nv_linux_prep_gsp_fw(
    ops: *const VoltLinuxHalOps,
    pci_device_id: u16,
    vram_bytes: u64,
    gsp_fw: *const u8,
    gsp_fw_len: usize,
    fmc_fw: *const u8,
    fmc_fw_len: usize,
    out: *mut VoltFwPrepSummary,
) -> i32 {
    if ops.is_null() || gsp_fw.is_null() || fmc_fw.is_null() || out.is_null() {
        return -22; // -EINVAL
    }

    // SAFETY: Non-null checked above; caller guarantees valid slices for call duration.
    let ops_val = unsafe { *ops };
    let gsp_bytes = unsafe { core::slice::from_raw_parts(gsp_fw, gsp_fw_len) };
    let fmc_bytes = unsafe { core::slice::from_raw_parts(fmc_fw, fmc_fw_len) };

    let hal = LinuxHal::new(ops_val);
    let dev = match NvDevice::probe(hal, pci_device_id) {
        Ok(d) => d,
        Err(_) => return -19, // -ENODEV
    };
    let chip = dev.chipset();

    let gsp_slices = match GspFirmwareSlices::parse(gsp_bytes, chip) {
        Ok(s) => s,
        Err(_) => return -22, // -EINVAL
    };
    let fmc_slices = match FmcFirmwareSlices::parse(fmc_bytes) {
        Ok(s) => s,
        Err(_) => return -22, // -EINVAL
    };

    let r3_layout = match Radix3Layout::compute(gsp_slices.fwimage.len()) {
        Ok(l) => l,
        Err(_) => return -12, // -ENOMEM
    };

    let rev = if chip.uses_hopper_gsp_boot() {
        GSP_FW_WPR_META_REV_2
    } else {
        GSP_FW_WPR_META_REV_1
    };
    let wpr_meta = match GspFwWprMeta::compute_layout(
        vram_bytes,
        gsp_slices.fwimage.len() as u64,
        fmc_slices.image.len() as u64,
        rev,
    ) {
        Ok(m) => m,
        Err(_) => return -12, // -ENOMEM
    };

    // Exercise real kernel coherent DMA allocation + zero-copy Radix-3 table build.
    let mut radix3_dma_addr = 0u64;
    if let (Some(alloc_fn), Some(free_fn)) = (ops_val.dma_alloc_coherent, ops_val.dma_free_coherent)
    {
        let table_bytes = r3_layout.table_bytes();
        // SAFETY: Callback provided by Linux PCI shim for coherent DMA allocation.
        let cpu_ptr = unsafe { alloc_fn(ops_val.ctx, table_bytes, &mut radix3_dma_addr) };
        if cpu_ptr.is_null() {
            return -12; // -ENOMEM
        }
        // SAFETY: `cpu_ptr` is a newly allocated coherent DMA buffer of `table_bytes` bytes.
        let table_slice = unsafe { core::slice::from_raw_parts_mut(cpu_ptr, table_bytes) };
        let build_res =
            build_radix3_contiguous(table_slice, radix3_dma_addr, 0, gsp_slices.fwimage.len());
        // SAFETY: Free immediately after verification so there are zero DMA leaks.
        unsafe { free_fn(ops_val.ctx, table_bytes, cpu_ptr, radix3_dma_addr) };
        if build_res.is_err() {
            return -22;
        }
    }

    let summary = VoltFwPrepSummary {
        gsp_fwimage_bytes: gsp_slices.fwimage.len() as u64,
        gsp_sig_bytes: gsp_slices.signature.len() as u32,
        fmc_image_bytes: fmc_slices.image.len() as u32,
        fmc_hash_bytes: fmc_slices.hash.len() as u32,
        fmc_sig_bytes: fmc_slices.signature.len() as u32,
        radix3_table_pages: r3_layout.total_table_pages as u32,
        radix3_table_bytes: r3_layout.table_bytes() as u32,
        radix3_dma_addr,
        wpr2_start: wpr_meta.gsp_fw_wpr_start,
        wpr2_end: wpr_meta.gsp_fw_wpr_end,
    };

    // SAFETY: `out` checked non-null above.
    unsafe { *out = summary };
    0
}

/// Zero-copy parsed bootloader (`bootloader-*.bin`) offsets and data pointer returned to C shim.
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct VoltBootloaderInfo {
    pub desc_version: u32,
    pub manifest_offset: u32,
    pub manifest_size: u32,
    pub monitor_code_offset: u32,
    pub monitor_code_size: u32,
    pub monitor_data_offset: u32,
    pub monitor_data_size: u32,
    pub data_offset: u32,
    pub data_size: u32,
    pub gsp_fwimage_offset: u32,
    pub gsp_fwimage_size: u32,
    pub gsp_sig_offset: u32,
    pub gsp_sig_size: u32,
    pub fmc_image_offset: u32,
    pub fmc_image_size: u32,
}

/// Parses `gsp-*.bin` and `bootloader-*.bin` zero-copy and returns byte offsets/sizes so
/// the C kbuild shim can DMA-map `.fwimage`, `.fwsignature_gb20x`, and bootloader payloads.
///
/// # Safety
/// All pointers must be valid for their respective lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn volt_nv_linux_parse_fw_layout(
    ops: *const VoltLinuxHalOps,
    pci_device_id: u16,
    gsp_fw: *const u8,
    gsp_fw_len: usize,
    bl_fw: *const u8,
    bl_fw_len: usize,
    fmc_fw: *const u8,
    fmc_fw_len: usize,
    out: *mut VoltBootloaderInfo,
) -> i32 {
    if ops.is_null() || gsp_fw.is_null() || bl_fw.is_null() || fmc_fw.is_null() || out.is_null() {
        return -22; // -EINVAL
    }
    // SAFETY: Non-null checked above.
    let ops_val = unsafe { *ops };
    let gsp_bytes = unsafe { core::slice::from_raw_parts(gsp_fw, gsp_fw_len) };
    let bl_bytes = unsafe { core::slice::from_raw_parts(bl_fw, bl_fw_len) };
    let fmc_bytes = unsafe { core::slice::from_raw_parts(fmc_fw, fmc_fw_len) };

    let hal = LinuxHal::new(ops_val);
    let dev = match NvDevice::probe(hal, pci_device_id) {
        Ok(d) => d,
        Err(_) => return -19,
    };
    let gsp_slices = match GspFirmwareSlices::parse(gsp_bytes, dev.chipset()) {
        Ok(s) => s,
        Err(_) => return -22,
    };
    let bl = match NvFwBootloader::parse(bl_bytes) {
        Ok(b) => b,
        Err(_) => return -22,
    };
    let fmc = match FmcFirmwareSlices::parse(fmc_bytes) {
        Ok(f) => f,
        Err(_) => return -22,
    };

    let base_gsp = gsp_bytes.as_ptr() as usize;
    let base_bl = bl_bytes.as_ptr() as usize;
    let base_fmc = fmc_bytes.as_ptr() as usize;
    let info = VoltBootloaderInfo {
        desc_version: bl.desc_version,
        manifest_offset: bl.manifest_offset,
        manifest_size: bl.manifest_size,
        monitor_code_offset: bl.monitor_code_offset,
        monitor_code_size: bl.monitor_code_size,
        monitor_data_offset: bl.monitor_data_offset,
        monitor_data_size: bl.monitor_data_size,
        data_offset: (bl.data.as_ptr() as usize - base_bl) as u32,
        data_size: bl.data.len() as u32,
        gsp_fwimage_offset: (gsp_slices.fwimage.as_ptr() as usize - base_gsp) as u32,
        gsp_fwimage_size: gsp_slices.fwimage.len() as u32,
        gsp_sig_offset: (gsp_slices.signature.as_ptr() as usize - base_gsp) as u32,
        gsp_sig_size: gsp_slices.signature.len() as u32,
        fmc_image_offset: (fmc.image.as_ptr() as usize - base_fmc) as u32,
        fmc_image_size: fmc.image.len() as u32,
    };
    // SAFETY: `out` checked non-null above.
    unsafe { *out = info };
    0
}

/// Result of Blackwell FSP Chain-of-Trust (CoT) handoff.
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct VoltFspCotResult {
    pub fsp_boot_scratch: u32,
    pub task_id: u32,
    pub cmd_nvdm_type: u32,
    pub error_code: u32,
    pub post_gsp_cpuctl: u32,
    pub post_mbox0: u32,
    pub post_mbox1: u32,
    pub fmc_sw_scratch_err: u32,
    pub post_hwcfg2: u32,
    pub post_wpr2_lo: u32,
    pub post_wpr2_hi: u32,
    pub fsp_scratch2: [u32; 4],
    pub gsp_mbx0: u32,
    pub hubmmu_wpr2_lo: u32,
    pub hubmmu_wpr2_hi: u32,
    pub post_br_retcode: u32,
}

/// Sends the Blackwell FSP Chain-of-Trust (CoT v2) NVDM packet over FSP EMEM channel 0.
///
/// # Safety
/// All non-null pointers must be valid for their respective lengths.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn volt_nv_linux_fsp_cot_boot(
    ops: *const VoltLinuxHalOps,
    fmc_fw: *const u8,
    fmc_fw_len: usize,
    fmc_image_dma: u64,
    fmc_params_dma: u64,
    out: *mut VoltFspCotResult,
) -> i32 {
    if ops.is_null() || fmc_fw.is_null() || out.is_null() {
        return -22; // -EINVAL
    }

    // SAFETY: Checked non-null above.
    let ops_val = unsafe { *ops };
    let fmc_bytes = unsafe { core::slice::from_raw_parts(fmc_fw, fmc_fw_len) };
    let hal = LinuxHal::new(ops_val);

    let fmc = match FmcFirmwareSlices::parse(fmc_bytes) {
        Ok(f) => f,
        Err(_) => return -22,
    };

    let mut res = VoltFspCotResult::default();
    let scratch = match wait_fsp_secure_boot(hal.bar0(), hal.clock(), 2_000_000) {
        Ok(v) => v,
        Err(_) => {
            res.fsp_boot_scratch = hal
                .bar0()
                .read32(volt_nv_hw::regs::fsp::NV_THERM_I2CS_SCRATCH)
                .unwrap_or(0);
            unsafe { *out = res };
            return -110; // -ETIMEDOUT
        }
    };
    res.fsp_boot_scratch = scratch;

    // Program Blackwell GB20x sysmem flush buffer (`NV_FBHUB0_PRI_BASE + 0x1d58/0x1d5c`)
    // matching `kmemsysProgramSysmemFlushBuffer_GB10B` before booting GSP-FMC/ACR.
    // Point at the dedicated scratch page (`meta_dma + 0x58000` = `fmc_params_dma + 0x56000`).
    let flush_dma = (fmc_params_dma + 0x56000) & !0xFFu64;
    let _ = hal
        .bar0()
        .write32(0x008A_1D5C, ((flush_dma >> 32) as u32) & 0x000F_FFFF);
    let _ = hal
        .bar0()
        .write32(0x008A_1D58, (flush_dma as u32) & 0xFFFF_FF00);

    let cot_params = FspCotParams {
        version: 2,
        gsp_fmc_sysmem_offset: fmc_image_dma,
        // Layout (R620): ... | FRTS | PMU (0x900000) | VGA workspace (128 KiB) || END
        // `frts_vidmem_offset` is the offset of the END of FRTS from the end of FB (matching
        // `kfspPrepareBootCommands_GH100`): align128K(VGA 0x2_0000 + extraReserved(0 on GB20x)
        // + PMU reserved 0x90_0000) = 0x0092_0000.
        frts_vidmem_offset: GB20X_FRTS_VIDMEM_OFFSET_R620,
        frts_vidmem_size: 0x10_0000,
        hash384: fmc.hash,
        public_key: fmc.publickey,
        signature: fmc.signature,
        gsp_boot_args_sysmem_offset: fmc_params_dma,
    };

    let mut pkt = [0u8; FSP_COT_PACKET_SIZE];
    if encode_fsp_cot_packet(&cot_params, &mut pkt).is_err() {
        return -22;
    }

    let send_res = send_fsp_emem_packet(hal.bar0(), hal.clock(), &pkt, 1_000_000);
    if let Ok(resp) = send_res {
        res.task_id = resp.task_id;
        res.cmd_nvdm_type = resp.command_nvdm_type;
        res.error_code = resp.error_code;
        if resp.error_code == 0 {
            // 1. Wait up to 500 ms for FSP to lift the PRI fence on NV_PGSP.
            for _ in 0..100 {
                let cpuctl = hal.bar0().read32(gsp::reg(gsp::RISCV_CPUCTL)).unwrap_or(0);
                if (cpuctl & 0xFFFF_0000) != 0xBADF_0000 {
                    break;
                }
                hal.clock().sleep_us(5_000);
            }
            // 2. Wait up to 2000 ms for GSP-FMC/ACR to release PRIV_LOCKDOWN (HWCFG2 bit 13 == 0)
            //    or report a fatal error in MAILBOX0 / NV_PBUS_SW_SCRATCH(0x37).
            for _ in 0..400 {
                let hwcfg2 = hal.bar0().read32(gsp::reg(gsp::FALCON_HWCFG2)).unwrap_or(0);
                let mbox0 = hal
                    .bar0()
                    .read32(gsp::reg(gsp::FALCON_MAILBOX0))
                    .unwrap_or(0);
                let sw37 = hal.bar0().read32(0x0000_14DC).unwrap_or(0);
                if ((hwcfg2 & (1 << 13)) == 0 && (hwcfg2 & 0xFFFF_0000) != 0xBADF_0000)
                    || (mbox0 != 0 && mbox0 != (fmc_params_dma as u32))
                    || sw37 != 0
                {
                    break;
                }
                hal.clock().sleep_us(5_000);
            }
            res.post_gsp_cpuctl = hal.bar0().read32(gsp::reg(gsp::RISCV_CPUCTL)).unwrap_or(0);
        }
    }
    if res.post_gsp_cpuctl == 0 {
        res.post_gsp_cpuctl = hal.bar0().read32(gsp::reg(gsp::RISCV_CPUCTL)).unwrap_or(0);
    }
    res.post_mbox0 = hal
        .bar0()
        .read32(gsp::reg(gsp::FALCON_MAILBOX0))
        .unwrap_or(0);
    res.post_mbox1 = hal
        .bar0()
        .read32(gsp::reg(gsp::FALCON_MAILBOX1))
        .unwrap_or(0);
    // NV_PBUS_SW_SCRATCH(0x37) = 0x1400 + 0x37 * 4 = 0x14DC (GSP-FMC error reporting scratch)
    res.fmc_sw_scratch_err = hal.bar0().read32(0x0000_14DC).unwrap_or(0);
    res.post_hwcfg2 = hal.bar0().read32(gsp::reg(gsp::FALCON_HWCFG2)).unwrap_or(0);
    res.post_wpr2_lo = hal.bar0().read32(0x001F_A824).unwrap_or(0);
    res.post_wpr2_hi = hal.bar0().read32(0x001F_A828).unwrap_or(0);
    for (i, slot) in res.fsp_scratch2.iter_mut().enumerate() {
        *slot = hal.bar0().read32(0x008F_0320 + i * 4).unwrap_or(0);
    }
    res.gsp_mbx0 = hal.bar0().read32(0x0011_0804).unwrap_or(0);
    res.hubmmu_wpr2_lo = hal.bar0().read32(0x0088_A824).unwrap_or(0);
    res.hubmmu_wpr2_hi = hal.bar0().read32(0x0088_A828).unwrap_or(0);
    res.post_br_retcode = hal
        .bar0()
        .read32(gsp::reg(gsp::RISCV_BR_RETCODE))
        .unwrap_or(0);
    // SAFETY: `out` checked non-null above.
    unsafe { *out = res };

    match send_res {
        Ok(_) => 0,
        Err(Error::TimedOut) => -110,
        Err(_) => -5,
    }
}

/// Builds a 3-level Radix-3 page table from a scatter-gather array of 4 KiB DMA page addresses.
///
/// # Safety
/// `table_cpu` must be valid for `table_bytes`, and `page_dmas` for `num_pages` entries.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn volt_nv_linux_build_radix3_sg(
    table_cpu: *mut u8,
    table_bytes: usize,
    table_dma: u64,
    page_dmas: *const u64,
    num_pages: usize,
) -> i32 {
    if table_cpu.is_null() || page_dmas.is_null() || num_pages == 0 {
        return -22;
    }
    // SAFETY: Non-null checked above; caller guarantees valid slices.
    let table_slice = unsafe { core::slice::from_raw_parts_mut(table_cpu, table_bytes) };
    let pages = unsafe { core::slice::from_raw_parts(page_dmas, num_pages) };
    match build_radix3_scatter(table_slice, table_dma, pages) {
        Ok(_) => 0,
        Err(_) => -22,
    }
}

/// PCI BAR physical addresses and BDF supplied by `volt_nv_shim.c` for `GMCAPI_CMD_GSP_INIT`.
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct VoltPciInfo {
    pub bar0_phys: u64,
    pub bar1_phys: u64,
    pub bar2_phys: u64,
    pub domain: u32,
    pub bus: u8,
    pub dev: u8,
    pub func: u8,
    pub revision: u8,
    pub vendor_id: u16,
    pub device_id: u16,
    pub sub_vendor_id: u16,
    pub sub_device_id: u16,
    pub link_cap: u32,
    pub devctl2: u32,
    pub flr_supported: u8,
    pub bar0_64b_supported: u8,
    pub gpu_behind_bridge: u8,
    pub is_primary: u8,
}

/// Summary of the post-FSP CoT GSP-RM `msgq` init handshake plus decoded `GspStaticConfig`.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct VoltGspInitSummary {
    pub init_done: u8,
    pub seq_cmds_executed: u8,
    pub static_config_ok: u8,
    pub _pad: u8,
    pub msgs_received: u32,
    pub last_rpc_fn: u32,
    pub gsp_init_status: u32,
    pub gsp_init_resp_bytes: u32,
    pub cmdq_read_ptr: u32,
    pub cmdq_write_ptr: u32,
    pub msgq_read_ptr: u32,
    pub msgq_write_ptr: u32,
    pub rpc_seq: u32,
    pub _pad2: u32,
    pub static_cfg: volt_nv_gsp::msgq::GspStaticConfig,
}

impl Default for VoltGspInitSummary {
    fn default() -> Self {
        Self {
            init_done: 0,
            seq_cmds_executed: 0,
            static_config_ok: 0,
            _pad: 0,
            msgs_received: 0,
            last_rpc_fn: 0,
            gsp_init_status: 0,
            gsp_init_resp_bytes: 0,
            cmdq_read_ptr: 0,
            cmdq_write_ptr: 0,
            msgq_read_ptr: 0,
            msgq_write_ptr: 0,
            rpc_seq: 0,
            _pad2: 0,
            static_cfg: volt_nv_gsp::msgq::GspStaticConfig::ZERO,
        }
    }
}

/// Volatile DMA backing-store adapter for MSGQ v2.0 over the contiguous shared queue buffer.
struct SharedQueueMem<'a> {
    shared_q: &'a mut [u8],
    cmdq_off: usize,
    cmdq_len: usize,
    statq_off: usize,
    statq_len: usize,
}

impl volt_nv_gsp::msgq::MsgqMem for SharedQueueMem<'_> {
    fn read_status(&mut self, offset: u32, dst: &mut [u8]) -> bool {
        let off = offset as usize;
        if off
            .checked_add(dst.len())
            .is_none_or(|e| e > self.statq_len)
        {
            return false;
        }
        core::sync::atomic::fence(core::sync::atomic::Ordering::Acquire);
        // SAFETY: Bounds checked against `statq_len` within `shared_q`.
        unsafe {
            let src = self.shared_q.as_ptr().add(self.statq_off + off);
            for (i, slot) in dst.iter_mut().enumerate() {
                *slot = core::ptr::read_volatile(src.add(i));
            }
        }
        true
    }

    fn write_status_u32(&mut self, offset: u32, value: u32) -> bool {
        let off = offset as usize;
        if (off & 3) != 0 || off.checked_add(4).is_none_or(|e| e > self.statq_len) {
            return false;
        }
        // SAFETY: Aligned 4-byte access bounds checked within `statq_len`.
        unsafe {
            let dst = self
                .shared_q
                .as_mut_ptr()
                .add(self.statq_off + off)
                .cast::<u32>();
            core::ptr::write_volatile(dst, value);
        }
        core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
        true
    }

    fn write_command(&mut self, offset: u32, src: &[u8]) -> bool {
        let off = offset as usize;
        if off.checked_add(src.len()).is_none_or(|e| e > self.cmdq_len) {
            return false;
        }
        // SAFETY: Bounds checked against `cmdq_len` within `shared_q`.
        unsafe {
            let dst = self.shared_q.as_mut_ptr().add(self.cmdq_off + off);
            for (i, &b) in src.iter().enumerate() {
                core::ptr::write_volatile(dst.add(i), b);
            }
        }
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        true
    }
}

/// Prepares the shared command/status queue page table (`129 * 4096` bytes), encodes
/// `GspFwWprMeta`, `GspArgumentsCached`, `LibosMemoryRegionInitArgument["RMARGS"]`, and
/// `GspFmcBootParams` into `meta_cpu` (4 KiB), and pre-populates `cmdq` with
/// `GspSetSystemInfo` and `SetRegistry` prior to FSP CoT boot.
///
/// # Safety
/// All pointers must be valid for their respective buffer sizes.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn volt_nv_linux_prep_gsp_init(
    pci: *const VoltPciInfo,
    vram_bytes: u64,
    bl_info: *const VoltBootloaderInfo,
    radix3_dma: u64,
    bl_dma: u64,
    sig_dma: u64,
    bindata_radix3_dma: u64,
    bindata_size: u64,
    meta_cpu: *mut u8,
    meta_dma: u64,
    shared_q_cpu: *mut u8,
    shared_q_dma: u64,
    shared_q_bytes: usize,
) -> i32 {
    if pci.is_null() || bl_info.is_null() || meta_cpu.is_null() || shared_q_cpu.is_null() {
        return -22; // -EINVAL
    }
    const CMD_PAGES: u32 = 64;
    const STAT_PAGES: u32 = 128;
    const TOTAL_Q_PAGES: usize = 1 + (CMD_PAGES as usize) + (STAT_PAGES as usize); // 193
    if shared_q_bytes < TOTAL_Q_PAGES * 4096 {
        return -22;
    }

    // SAFETY: Checked non-null and length above.
    // `meta_cpu` is 88 * 4096 bytes (352 KiB):
    //   +0x00000: GspFwWprMeta (4 KiB)
    //   +0x01000: GspArgumentsCached (4 KiB)
    //   +0x02000: GspFmcBootParams (4 KiB)
    //   +0x03000: LibosMemoryRegionInitArgument[] (4 KiB)
    //   +0x04000: LOGINIT (64 KiB)
    //   +0x14000: LOGINTR (64 KiB)
    //   +0x24000: LOGRM   (64 KiB)
    //   +0x34000: LOGMNOC (64 KiB)
    //   +0x44000: LOGDBG  (64 KiB)
    //   +0x54000: LOGROOT (4 KiB)
    //   +0x55000: LOGRMON (4 KiB)
    //   +0x56000: CrashCat report queue (4 KiB)
    //   +0x57000: OOMRPT buffer (4 KiB)
    //   +0x58000: Sysmem flush scratch page (4 KiB)
    //   +0x59000: LOGKRNL (64 KiB)
    //   +0x69000: RM state monitor buffer (4 KiB, passed via GspArgumentsCached)
    //   +0x6a000: NotifyOpSharedSurface (4 KiB, passed via NVKV system info)
    let pci_val = unsafe { *pci };
    let bl = unsafe { *bl_info };
    let meta_page = unsafe { core::slice::from_raw_parts_mut(meta_cpu, 107 * 4096) };
    let shared_q = unsafe { core::slice::from_raw_parts_mut(shared_q_cpu, shared_q_bytes) };

    meta_page.fill(0);

    // 1. Initialize shared queue flat page table (page 0) + MSGQ v2.0 TX header in `cmdq` (page 1).
    if init_shared_queue_page_table(shared_q, shared_q_dma, TOTAL_Q_PAGES).is_err() {
        return -22;
    }
    let cmdq_off = 4096usize;
    let statq_off = cmdq_off + (CMD_PAGES as usize) * 4096;
    let Some(q_area) = shared_q.get_mut(cmdq_off..statq_off + (STAT_PAGES as usize) * 4096) else {
        return -22;
    };
    q_area.fill(0);
    let tx_hdr = MsgqTxHeaderV2::new(CMD_PAGES * 4096, 4096, 4096);
    let Some(tx_hdr_slice) = shared_q.get_mut(cmdq_off..cmdq_off + MsgqTxHeaderV2::SIZE) else {
        return -22;
    };
    if tx_hdr.encode(&mut ByteWriter::new(tx_hdr_slice)).is_err() {
        return -22;
    }
    let _ = pci_val;

    // 3. Encode Hopper/Blackwell `GspFwWprMeta` @ meta+0x0000 (Page 0, matching `kgspInitWprMeta_GH100`).
    let _ = vram_bytes;
    let mut wpr_meta = GspFwWprMeta::new_hopper_blackwell(
        u64::from(bl.gsp_fwimage_size),
        u64::from(bl.data_size),
        radix3_dma,
        bl_dma,
        u64::from(bl.monitor_code_offset),
        u64::from(bl.monitor_data_offset),
        u64::from(bl.manifest_offset),
        sig_dma,
        u64::from(bl.gsp_sig_size),
        vram_bytes,
    );
    // CrashCat queue (union over elf_data_offset / elf_code_size / elf_data_size at +0xE0..+0xEC).
    let cc_dma = meta_dma + 0x56000;
    wpr_meta.elf_data_offset = cc_dma as u32;
    wpr_meta.elf_code_size = (cc_dma >> 32) as u32;
    wpr_meta.elf_data_size = 4096;
    let Some(wpr_slice) = meta_page.get_mut(0x000..0x100) else {
        return -22;
    };
    if wpr_meta.encode(&mut ByteWriter::new(wpr_slice)).is_err() {
        return -22;
    }

    // 4. Encode `GspArgumentsCached` @ meta+0x1000 (Page 1).
    let mut gsp_args = GspArgumentsCached::new(GspMsgQueueInitArgs::new_standard(
        shared_q_dma,
        CMD_PAGES,
        STAT_PAGES,
    ));
    gsp_args.bindata_radix3 = bindata_radix3_dma;
    gsp_args.bindata_size = bindata_size;
    // Stock `kgspAllocRmStateMonitorBuffer` always allocates a 4 KiB sysmem
    // buffer; the init task maps it into the RM partition and fails (rc=1)
    // if pa/size are zero.
    gsp_args.rm_state_monitor_pa = meta_dma + 0x69000;
    gsp_args.rm_state_monitor_size = 4096;
    let Some(args_slice) = meta_page.get_mut(0x1000..0x1100) else {
        return -22;
    };
    if gsp_args.encode(&mut ByteWriter::new(args_slice)).is_err() {
        return -22;
    }

    // 5. Encode `LibosMemoryRegionInitArgument[]` @ meta+0x3000 (Page 3):
    //    Matches `kernel_gsp.c` (`_kgspInitLibosLoggingStructures` + `kgspSetupLibosInitArgs_IMPL`).
    //    `LOGINIT` MUST be first for early init logging to work!
    let log_regions: [([u8; 8], usize, usize); 8] = [
        (*b"LOGINIT\0", 0x04000, 64 * 1024),
        (*b"LOGINTR\0", 0x14000, 64 * 1024),
        (*b"LOGRM\0\0\0", 0x24000, 64 * 1024),
        (*b"LOGMNOC\0", 0x34000, 64 * 1024),
        (*b"LOGDBG\0\0", 0x44000, 64 * 1024),
        (*b"LOGROOT\0", 0x54000, 4 * 1024),
        (*b"LOGRMON\0", 0x55000, 4 * 1024),
        (*b"LOGKRNL\0", 0x59000, 64 * 1024),
    ];
    for &(_, off, _) in &log_regions {
        let pa = meta_dma + off as u64;
        // Write GPA into word 1 of each log buffer (after put pointer), matching kernel_gsp.c:4661.
        let Some(dst) = meta_page.get_mut(off + 8..off + 16) else {
            return -22;
        };
        dst.copy_from_slice(&pa.to_le_bytes());
    }
    let Some(libos_slice) = meta_page.get_mut(0x3000..0x3400) else {
        return -22;
    };
    let mut libos_w = ByteWriter::new(libos_slice);
    for (tag, off, size) in log_regions {
        let pa = meta_dma + off as u64;
        let region = LibosMemoryRegionInitArgument::new(
            tag,
            pa,
            size as u64,
            LibosRegionKind::Contiguous,
            LibosRegionLoc::Sysmem,
        );
        if region.encode(&mut libos_w).is_err() {
            return -22;
        }
    }
    let rmargs_region = LibosMemoryRegionInitArgument::new(
        *b"RMARGS\0\0",
        meta_dma + 0x1000,
        4096,
        LibosRegionKind::Contiguous,
        LibosRegionLoc::Sysmem,
    );
    let oomrpt_region = LibosMemoryRegionInitArgument::new(
        *b"OOMRPT\0\0",
        meta_dma + 0x57000,
        4096,
        LibosRegionKind::Contiguous,
        LibosRegionLoc::Sysmem,
    );
    if rmargs_region.encode(&mut libos_w).is_err() || oomrpt_region.encode(&mut libos_w).is_err() {
        return -22;
    }

    // 6. Encode `GspFmcBootParams` @ meta+0x2000 (Page 2) pointing to WPR2 meta (+0x0000) & LibOS args (+0x3000).
    let fmc_params =
        GspFmcBootParams::new_cold_boot(meta_dma, GspFwWprMeta::SIZE as u32, meta_dma + 0x3000);
    let Some(fmc_slice) = meta_page.get_mut(0x2000..0x2100) else {
        return -22;
    };
    if fmc_params.encode(&mut ByteWriter::new(fmc_slice)).is_err() {
        return -22;
    }

    0
}

/// Polls `statq`/`msgq` after FSP CoT boot: links the MSGQ v2.0 status queue,
/// sends `GMCAPI_CMD_GSP_INIT` with stock-exact NVKV-encoded system info over
/// the command queue using `elem_buf` (64 KiB heap scratch), drains multi-element
/// status records (handling wrap-around, incomplete records, and sequencer events),
/// and decodes the returned `GspStaticConfig` directly into `out`.
///
/// # Safety
/// `ops`, `pci`, `shared_q_cpu`, `elem_buf`, and `out` must be valid for their respective sizes.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn volt_nv_linux_poll_gsp_init(
    ops: *const VoltLinuxHalOps,
    pci: *const VoltPciInfo,
    meta_dma: u64,
    shared_q_cpu: *mut u8,
    shared_q_bytes: usize,
    elem_buf: *mut u8,
    elem_buf_bytes: usize,
    timeout_ms: u32,
    out: *mut VoltGspInitSummary,
) -> i32 {
    use volt_nv_gsp::msgq::*;

    if ops.is_null()
        || pci.is_null()
        || shared_q_cpu.is_null()
        || elem_buf.is_null()
        || out.is_null()
    {
        return -22;
    }
    const CMD_PAGES: usize = 64;
    const STAT_PAGES: usize = 128;
    const CMDQ_OFF: usize = 4096;
    const CMDQ_LEN: usize = CMD_PAGES * 4096;
    const STATQ_OFF: usize = CMDQ_OFF + CMDQ_LEN;
    const STATQ_LEN: usize = STAT_PAGES * 4096;
    const STATQ_END: usize = STATQ_OFF + STATQ_LEN;
    if shared_q_bytes < STATQ_END || elem_buf_bytes < ELEMENT_SIZE_MAX as usize {
        return -22;
    }

    // SAFETY: Checked non-null and length above; write directly into `*out` to avoid large stack frames.
    let ops_val = unsafe { *ops };
    let pci_val = unsafe { *pci };
    let hal = LinuxHal::new(ops_val);
    let shared_q = unsafe { core::slice::from_raw_parts_mut(shared_q_cpu, shared_q_bytes) };
    let staging = unsafe { core::slice::from_raw_parts_mut(elem_buf, ELEMENT_SIZE_MAX as usize) };
    let out_ref = unsafe { &mut *out };
    out_ref.init_done = 0;
    out_ref.seq_cmds_executed = 0;
    out_ref.static_config_ok = 0;
    out_ref._pad = 0;
    out_ref.msgs_received = 0;
    out_ref.last_rpc_fn = 0;
    out_ref.gsp_init_status = 0;
    out_ref.gsp_init_resp_bytes = 0;
    out_ref.cmdq_read_ptr = 0;
    out_ref.cmdq_write_ptr = 0;
    out_ref.msgq_read_ptr = 0;
    out_ref.msgq_write_ptr = 0;
    out_ref.rpc_seq = 0;
    out_ref._pad2 = 0;
    out_ref.static_cfg.clear();

    let deadline = hal
        .clock()
        .now_ns()
        .saturating_add(u64::from(timeout_ms).saturating_mul(1_000_000));

    let mut mq = MsgqV2::new();
    let tx_hdr = MsgqTxHeaderV2::new(CMDQ_LEN as u32, ELEMENT_SIZE_MIN, ELEMENT_SIZE_MIN);
    if mq.tx_attach(tx_hdr, gsp_queue_head(0), gsp_queue_tail(0), 0, 0) != 0 {
        return -22;
    }
    let mut regs = MmioMsgqRegs(hal.bar0());
    regs.write(gsp_queue_head(0), 0);

    // 1. Poll until GSP-RM initializes the MSGQ v2.0 status queue header and `rx_link` succeeds.
    loop {
        let mut hdr_bytes = [0u8; MsgqTxHeaderV2::SIZE];
        core::sync::atomic::fence(core::sync::atomic::Ordering::Acquire);
        // SAFETY: `STATQ_OFF + 32 <= shared_q_bytes`.
        unsafe {
            let src = shared_q.as_ptr().add(STATQ_OFF);
            for (i, b) in hdr_bytes.iter_mut().enumerate() {
                *b = core::ptr::read_volatile(src.add(i));
            }
        }
        if let Ok(their) = MsgqTxHeaderV2::decode(&mut volt_core::ByteView::new(&hdr_bytes))
            && mq.rx_link(
                &mut regs,
                &their,
                STATQ_LEN as u32,
                ELEMENT_SIZE_MIN,
                gsp_msgq_head(0),
                gsp_msgq_tail(0),
            ) == 0
        {
            break;
        }
        if hal.clock().now_ns() >= deadline {
            out_ref.last_rpc_fn =
                u32::from_le_bytes([hdr_bytes[0], hdr_bytes[1], hdr_bytes[2], hdr_bytes[3]]);
            out_ref.cmdq_read_ptr = regs.read(gsp_queue_tail(0));
            out_ref.cmdq_write_ptr = regs.read(gsp_queue_head(0));
            out_ref.msgq_read_ptr = regs.read(gsp_msgq_tail(0));
            out_ref.msgq_write_ptr = regs.read(gsp_msgq_head(0));
            return -110;
        }
        hal.clock().sleep_us(2_000);
    }

    // 2. Stage and send GMCAPI_CMD_GSP_INIT in-place inside `staging` (zero stack buffers).
    let kv = SystemInfoKv {
        pci_device_id: (u32::from(pci_val.device_id) << 16) | u32::from(pci_val.vendor_id),
        pci_sub_device_id: (u32::from(pci_val.sub_device_id) << 16)
            | u32::from(pci_val.sub_vendor_id),
        pci_revision_id: u32::from(pci_val.revision),
        gpu_phys_addr: pci_val.bar0_phys,
        gpu_phys_fb_addr: pci_val.bar1_phys,
        gpu_phys_inst_addr: pci_val.bar2_phys,
        gpu_phys_io_addr: 0,
        nv_domain_bus_device_func: (u64::from(pci_val.domain) << 32)
            | (u64::from(pci_val.bus) << 8)
            | u64::from(pci_val.dev),
        host_arch: 1,                    // NVGMC_SI_HOST_ARCH_X86_64
        host_os_type: 1,                 // NVGMC_SI_HOST_OS_TYPE_UNIX
        pci_config_mirror_base: 0x92000, // GB20x: kbifGetPciConfigSpacePriMirror_GH100
        pci_config_mirror_size: 0x1000,
        link_cap: pci_val.link_cap,
        devctl2: pci_val.devctl2,
        pcie_atomics_op_mask: 0,
        console_mem_size: 0,
        max_user_va: 0x0000_7FFF_FFFF_F000, // TASK_SIZE_MAX (page-aligned)
        notify_op_shared_surf_phys_addr: meta_dma + 0x6A000,
        flr_supported: pci_val.flr_supported != 0,
        bar0_64b_supported: pci_val.bar0_64b_supported != 0,
        gpu_behind_bridge: pci_val.gpu_behind_bridge != 0,
        is_primary: pci_val.is_primary != 0,
    };

    const PAYLOAD_OFF: usize = ELEM_HDR_BYTES;
    const GMC_DATA_OFF: usize = PAYLOAD_OFF + GMCAPI_HDR_BYTES;
    let Some(kv_dst) = staging.get_mut(GMC_DATA_OFF..) else {
        return -22;
    };
    let Ok(kv_len) = encode_system_info_kv(kv_dst, &kv) else {
        return -22;
    };
    let req_seq = 1u64;
    let Some(hdr_dst) = staging.get_mut(PAYLOAD_OFF..) else {
        return -22;
    };
    let Ok(payload_len) = write_gmcapi_header_in_place(
        hdr_dst,
        GMCAPI_CMD_GSP_INIT,
        req_seq,
        kv_len as u32,
        GSP_INIT_MAX_RESPONSE,
    ) else {
        return -22;
    };

    let mut mem = SharedQueueMem {
        shared_q,
        cmdq_off: CMDQ_OFF,
        cmdq_len: CMDQ_LEN,
        statq_off: STATQ_OFF,
        statq_len: STATQ_LEN,
    };
    let send_res = send_command(
        &mut mq,
        &mut regs,
        &mut mem,
        staging,
        NVDM_TYPE_GMCAPI,
        payload_len,
        || {
            if hal.clock().now_ns() >= deadline {
                false
            } else {
                hal.clock().sleep_us(100);
                true
            }
        },
    );
    if send_res.is_err() {
        return -5;
    }

    // 3. Drain multi-element statq records until GSP_INIT response arrives.
    let result = loop {
        match receive_status_whole(&mut mq, &mut regs, &mut mem, staging) {
            Ok(ReceivedStatus::Record(nvdm_type)) => {
                out_ref.msgs_received = out_ref.msgs_received.saturating_add(1);
                let Ok(payload) = staged_payload(staging) else {
                    continue;
                };
                if nvdm_type == NVDM_TYPE_GMCAPI {
                    if let Ok(hdr) = GmcapiHeader::decode(payload) {
                        out_ref.last_rpc_fn = hdr.command;
                        if hdr.is_response()
                            && hdr.command_id() == GMCAPI_CMD_GSP_INIT
                            && hdr.sequence == req_seq
                        {
                            out_ref.gsp_init_status = hdr.union_word;
                            out_ref.gsp_init_resp_bytes = hdr.size;
                            if hdr.union_word == 0 {
                                if let Some(kv_resp) =
                                    payload.get(GMCAPI_HDR_BYTES..GMCAPI_HDR_BYTES + hdr.data_len)
                                    && decode_static_config(kv_resp, &mut out_ref.static_cfg)
                                        .is_ok()
                                {
                                    out_ref.static_config_ok = 1;
                                }
                                break 0;
                            } else {
                                out_ref.last_rpc_fn = hdr.union_word;
                                break -5;
                            }
                        }
                    }
                } else if nvdm_type == NVDM_TYPE_RM_RPC
                    && let Some(rpc_hdr_slice) = payload.get(..volt_nv_gsp::rpc::GspRpcHeader::SIZE)
                    && let Ok(rpc) = volt_nv_gsp::rpc::GspRpcHeader::decode(
                        &mut volt_core::ByteView::new(rpc_hdr_slice),
                    )
                {
                    out_ref.last_rpc_fn = rpc.rpc_function;
                    match rpc.rpc_function {
                        0x1002 => {
                            let seq_payload = payload
                                .get(volt_nv_gsp::rpc::GspRpcHeader::SIZE..)
                                .unwrap_or(&[]);
                            if let Ok(h) = volt_nv_gsp::sequencer::execute_cpu_sequencer(
                                seq_payload,
                                hal.bar0(),
                                hal.clock(),
                            ) {
                                out_ref.seq_cmds_executed = out_ref
                                    .seq_cmds_executed
                                    .saturating_add(h.cmd_index.min(0xFF) as u8);
                            }
                        }
                        0x1001 => {
                            out_ref.gsp_init_status = rpc.rpc_result;
                            break if rpc.rpc_result == 0 { 0 } else { -5 };
                        }
                        _ => {}
                    }
                }
            }
            Ok(ReceivedStatus::Empty | ReceivedStatus::Incomplete) => {
                if hal.clock().now_ns() >= deadline {
                    break -110;
                }
                hal.clock().sleep_us(100);
            }
            Err(_) => {
                break -5;
            }
        }
    };

    if result == 0 {
        out_ref.init_done = 1;
    }
    out_ref.cmdq_read_ptr = regs.read(gsp_queue_tail(0));
    out_ref.cmdq_write_ptr = mq.tx_write_ptr();
    out_ref.msgq_read_ptr = mq.rx_read_ptr();
    out_ref.msgq_write_ptr = regs.read(gsp_msgq_head(0));
    out_ref.rpc_seq = (req_seq as u32).wrapping_add(1);
    result
}

/// Sends `GMCAPI_CMD_GSP_SUSPEND` (fire-and-forget, flags=0) and waits for GSP-RM
/// to enter suspend (`FALCON_MAILBOX0 & 0x8000_0000`) while draining status events.
///
/// # Safety
/// `ops`, `shared_q_cpu`, `elem_buf`, and `state` must be valid for their respective sizes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn volt_nv_linux_gsp_suspend(
    ops: *const VoltLinuxHalOps,
    shared_q_cpu: *mut u8,
    shared_q_bytes: usize,
    elem_buf: *mut u8,
    elem_buf_bytes: usize,
    state: *mut VoltGspInitSummary,
    timeout_ms: u32,
) -> i32 {
    use volt_nv_gsp::msgq::*;

    if ops.is_null() || shared_q_cpu.is_null() || elem_buf.is_null() || state.is_null() {
        return -22;
    }
    const CMD_PAGES: usize = 64;
    const STAT_PAGES: usize = 128;
    const CMDQ_OFF: usize = 4096;
    const CMDQ_LEN: usize = CMD_PAGES * 4096;
    const STATQ_OFF: usize = CMDQ_OFF + CMDQ_LEN;
    const STATQ_LEN: usize = STAT_PAGES * 4096;
    if shared_q_bytes < STATQ_OFF + STATQ_LEN || elem_buf_bytes < ELEMENT_SIZE_MAX as usize {
        return -22;
    }

    // SAFETY: Checked non-null and length above.
    let ops_val = unsafe { *ops };
    let hal = LinuxHal::new(ops_val);
    let shared_q = unsafe { core::slice::from_raw_parts_mut(shared_q_cpu, shared_q_bytes) };
    let staging = unsafe { core::slice::from_raw_parts_mut(elem_buf, ELEMENT_SIZE_MAX as usize) };
    let st = unsafe { &mut *state };

    let mut mq = MsgqV2::new();
    let tx_hdr = MsgqTxHeaderV2::new(CMDQ_LEN as u32, ELEMENT_SIZE_MIN, ELEMENT_SIZE_MIN);
    let mut regs = MmioMsgqRegs(hal.bar0());
    let live_tx_tail = regs.read(gsp_queue_tail(0));
    if mq.tx_attach(
        tx_hdr,
        gsp_queue_head(0),
        gsp_queue_tail(0),
        st.cmdq_write_ptr,
        live_tx_tail,
    ) != 0
    {
        return -22;
    }

    let mut hdr_bytes = [0u8; MsgqTxHeaderV2::SIZE];
    unsafe {
        let src = shared_q.as_ptr().add(STATQ_OFF);
        for (i, b) in hdr_bytes.iter_mut().enumerate() {
            *b = core::ptr::read_volatile(src.add(i));
        }
    }
    let Ok(their) = MsgqTxHeaderV2::decode(&mut volt_core::ByteView::new(&hdr_bytes)) else {
        return -5;
    };
    if mq.rx_attach(
        &their,
        STATQ_LEN as u32,
        ELEMENT_SIZE_MIN,
        gsp_msgq_head(0),
        gsp_msgq_tail(0),
        st.msgq_read_ptr,
    ) != 0
    {
        return -5;
    }

    // Stage 8 zero bytes of `GmcApiGspSuspendParams.flags` after GMCAPI_HEADER.
    const PAYLOAD_OFF: usize = ELEM_HDR_BYTES;
    const GMC_DATA_OFF: usize = PAYLOAD_OFF + GMCAPI_HDR_BYTES;
    let Some(flags_slice) = staging.get_mut(GMC_DATA_OFF..GMC_DATA_OFF + 8) else {
        return -22;
    };
    flags_slice.fill(0);
    let seq = u64::from(st.rpc_seq);
    st.rpc_seq = st.rpc_seq.wrapping_add(1);
    let Some(hdr_dst) = staging.get_mut(PAYLOAD_OFF..) else {
        return -22;
    };
    let Ok(payload_len) = write_gmcapi_header_in_place(hdr_dst, GMCAPI_CMD_GSP_SUSPEND, seq, 8, 0)
    else {
        return -22;
    };

    let deadline = hal
        .clock()
        .now_ns()
        .saturating_add(u64::from(timeout_ms).saturating_mul(1_000_000));
    let mut mem = SharedQueueMem {
        shared_q,
        cmdq_off: CMDQ_OFF,
        cmdq_len: CMDQ_LEN,
        statq_off: STATQ_OFF,
        statq_len: STATQ_LEN,
    };
    if send_command(
        &mut mq,
        &mut regs,
        &mut mem,
        staging,
        NVDM_TYPE_GMCAPI,
        payload_len,
        || {
            if hal.clock().now_ns() >= deadline {
                false
            } else {
                hal.clock().sleep_us(100);
                true
            }
        },
    )
    .is_err()
    {
        return -5;
    }

    // Wait for `FALCON_MAILBOX0 & 0x8000_0000` (GSP_SUSPEND complete) with empty status queue.
    let res = loop {
        let mbox0 = hal
            .bar0()
            .read32(gsp::reg(gsp::FALCON_MAILBOX0))
            .unwrap_or(0);
        let suspended = (mbox0 & 0x8000_0000) != 0 && mbox0 != 0xFFFF_FFFF;
        let drained_empty = match receive_status_whole(&mut mq, &mut regs, &mut mem, staging) {
            Ok(ReceivedStatus::Empty) => true,
            Ok(ReceivedStatus::Record(_) | ReceivedStatus::Incomplete) => false,
            Err(_) => break -5,
        };
        if suspended && drained_empty {
            break 0;
        }
        if hal.clock().now_ns() >= deadline {
            break -110;
        }
        hal.clock().sleep_us(500);
    };

    st.cmdq_write_ptr = mq.tx_write_ptr();
    st.msgq_read_ptr = mq.rx_read_ptr();
    res
}

/// Summary of post-`GSP_INIT` R620 subdevice RM control probes (`volt_nv_linux_probe_rm_controls`).
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct VoltRmProbeSummary {
    pub pstate_status: u32,
    pub pstate: u32,
    pub ce_db_status: u32,
    pub stubbed_ce_mask: u32,
    pub disp_status: u32,
    pub gr_buf_status: u32,
    pub fifo_status: u32,
    pub num_engines: u32,
    pub therm_status: u32,
    pub therm_sensors: u32,
    pub temp_millic: i32,
    pub clk_status: u32,
    pub gpc_mhz: u32,
    pub mem_mhz: u32,
    pub pstate_valid: u8,
    pub temp_valid: u8,
    pub clk_valid: u8,
    pub _pad: u8,
    pub disp: volt_nv_gsp::rmapi::DisplayStaticInfo,
    pub gr0: volt_nv_gsp::rmapi::Gr0BufferSizes,
    pub engines: [volt_nv_gsp::rmapi::FifoEngineEntry; volt_nv_gsp::rmapi::MAX_FIFO_ENGINES],
}

/// Executes post-`GSP_INIT` R620 RM subdevice controls (`PERF_GET_CURRENT_PSTATE`,
/// `CE_UPDATE_CLASS_DB`, `INTERNAL_DISPLAY_GET_STATIC_INFO`,
/// `INTERNAL_STATIC_KGR_GET_CONTEXT_BUFFERS_INFO`, `FIFO_GET_DEVICE_INFO_TABLE`,
/// `THERMAL_SYSTEM_EXECUTE_V2` / `THERMAL_CHANNEL_GET_INFO`+`GET_STATUS`, and
/// `CLK_GET_INFO_V2`) over `MsgqV2`, updating `state`'s live queue pointers and `rpc_seq`.
///
/// # Safety
/// All pointers must be valid for their respective sizes (`elem_buf >= 64 KiB`, `rpc_scratch >= 8 KiB`).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn volt_nv_linux_probe_rm_controls(
    ops: *const VoltLinuxHalOps,
    shared_q_cpu: *mut u8,
    shared_q_bytes: usize,
    elem_buf: *mut u8,
    elem_buf_bytes: usize,
    rpc_scratch: *mut u8,
    rpc_scratch_bytes: usize,
    state: *mut VoltGspInitSummary,
    out: *mut VoltRmProbeSummary,
) -> i32 {
    use volt_nv_gsp::msgq::*;
    use volt_nv_gsp::rmapi::*;

    if ops.is_null()
        || shared_q_cpu.is_null()
        || elem_buf.is_null()
        || rpc_scratch.is_null()
        || state.is_null()
        || out.is_null()
    {
        return -22;
    }
    const CMD_PAGES: usize = 64;
    const STAT_PAGES: usize = 128;
    const CMDQ_OFF: usize = 4096;
    const CMDQ_LEN: usize = CMD_PAGES * 4096;
    const STATQ_OFF: usize = CMDQ_OFF + CMDQ_LEN;
    const STATQ_LEN: usize = STAT_PAGES * 4096;
    if shared_q_bytes < STATQ_OFF + STATQ_LEN
        || elem_buf_bytes < ELEMENT_SIZE_MAX as usize
        || rpc_scratch_bytes < 8192
    {
        return -22;
    }

    // SAFETY: Checked non-null and lengths above.
    let ops_val = unsafe { *ops };
    let hal = LinuxHal::new(ops_val);
    let shared_q = unsafe { core::slice::from_raw_parts_mut(shared_q_cpu, shared_q_bytes) };
    let staging = unsafe { core::slice::from_raw_parts_mut(elem_buf, ELEMENT_SIZE_MAX as usize) };
    let scratch = unsafe { core::slice::from_raw_parts_mut(rpc_scratch, 8192) };
    let (rpc_buf, param_buf) = scratch.split_at_mut(4096);
    let st = unsafe { &mut *state };
    let out_ref = unsafe { &mut *out };

    // Zero output fields in place (no large stack struct).
    out_ref.pstate_status = 0xFFFF;
    out_ref.pstate = 0;
    out_ref.ce_db_status = 0xFFFF;
    out_ref.stubbed_ce_mask = 0;
    out_ref.disp_status = 0xFFFF;
    out_ref.gr_buf_status = 0xFFFF;
    out_ref.fifo_status = 0xFFFF;
    out_ref.num_engines = 0;
    out_ref.therm_status = 0xFFFF;
    out_ref.therm_sensors = 0;
    out_ref.temp_millic = 0;
    out_ref.clk_status = 0xFFFF;
    out_ref.gpc_mhz = 0;
    out_ref.mem_mhz = 0;
    out_ref.pstate_valid = 0;
    out_ref.temp_valid = 0;
    out_ref.clk_valid = 0;
    out_ref._pad = 0;
    out_ref.disp = DisplayStaticInfo::default();
    out_ref.gr0 = Gr0BufferSizes::default();
    for e in &mut out_ref.engines {
        *e = FifoEngineEntry::default();
    }

    let mut mq = MsgqV2::new();
    let tx_hdr = MsgqTxHeaderV2::new(CMDQ_LEN as u32, ELEMENT_SIZE_MIN, ELEMENT_SIZE_MIN);
    let mut regs = MmioMsgqRegs(hal.bar0());
    let live_tx_tail = regs.read(gsp_queue_tail(0));
    if mq.tx_attach(
        tx_hdr,
        gsp_queue_head(0),
        gsp_queue_tail(0),
        st.cmdq_write_ptr,
        live_tx_tail,
    ) != 0
    {
        return -22;
    }

    let mut hdr_bytes = [0u8; MsgqTxHeaderV2::SIZE];
    unsafe {
        let src = shared_q.as_ptr().add(STATQ_OFF);
        for (i, b) in hdr_bytes.iter_mut().enumerate() {
            *b = core::ptr::read_volatile(src.add(i));
        }
    }
    let Ok(their) = MsgqTxHeaderV2::decode(&mut volt_core::ByteView::new(&hdr_bytes)) else {
        return -5;
    };
    if mq.rx_attach(
        &their,
        STATQ_LEN as u32,
        ELEMENT_SIZE_MIN,
        gsp_msgq_head(0),
        gsp_msgq_tail(0),
        st.msgq_read_ptr,
    ) != 0
    {
        return -5;
    }

    let mut mem = SharedQueueMem {
        shared_q,
        cmdq_off: CMDQ_OFF,
        cmdq_len: CMDQ_LEN,
        statq_off: STATQ_OFF,
        statq_len: STATQ_LEN,
    };
    let mut client = GspRmClient::new(mq, st.rpc_seq);
    let h_client = st.static_cfg.internal_client;
    let h_subdev = st.static_cfg.internal_subdevice;
    const TIMEOUT_MS: u32 = 2000;

    // 1. NV2080_CTRL_CMD_PERF_GET_CURRENT_PSTATE (0x2080_2068, 4 B)
    if let Some(p) = param_buf.get_mut(..ctrl::LEN_PERF_GET_CURRENT_PSTATE) {
        p.fill(0);
        if let Ok((rm_st, copied)) = client.rm_control(
            &mut regs,
            &mut mem,
            hal.clock(),
            staging,
            rpc_buf,
            h_client,
            h_subdev,
            ctrl::PERF_GET_CURRENT_PSTATE,
            p,
            TIMEOUT_MS,
        ) {
            out_ref.pstate_status = rm_st;
            if rm_st == 0
                && copied >= 4
                && let Ok(mask) = volt_core::ByteView::new(p).read_u32_le()
                && let Some(ps) = decode_current_pstate(mask)
            {
                out_ref.pstate = ps;
                out_ref.pstate_valid = 1;
            }
        }
    }

    // 2. NV2080_CTRL_CMD_CE_UPDATE_CLASS_DB (0x2080_2a06, 4 B)
    if let Some(p) = param_buf.get_mut(..ctrl::LEN_CE_UPDATE_CLASS_DB) {
        p.fill(0);
        if let Ok((rm_st, copied)) = client.rm_control(
            &mut regs,
            &mut mem,
            hal.clock(),
            staging,
            rpc_buf,
            h_client,
            h_subdev,
            ctrl::CE_UPDATE_CLASS_DB,
            p,
            TIMEOUT_MS,
        ) {
            out_ref.ce_db_status = rm_st;
            if rm_st == 0
                && copied >= 4
                && let Ok(mask) = volt_core::ByteView::new(p).read_u32_le()
            {
                out_ref.stubbed_ce_mask = mask;
            }
        }
    }

    // 3. NV2080_CTRL_CMD_INTERNAL_DISPLAY_GET_STATIC_INFO (0x2080_0a01, 32 B)
    if let Some(p) = param_buf.get_mut(..ctrl::LEN_INTERNAL_DISPLAY_GET_STATIC_INFO) {
        p.fill(0);
        if let Ok((rm_st, copied)) = client.rm_control(
            &mut regs,
            &mut mem,
            hal.clock(),
            staging,
            rpc_buf,
            h_client,
            h_subdev,
            ctrl::INTERNAL_DISPLAY_GET_STATIC_INFO,
            p,
            TIMEOUT_MS,
        ) {
            out_ref.disp_status = rm_st;
            if rm_st == 0
                && copied >= ctrl::LEN_INTERNAL_DISPLAY_GET_STATIC_INFO
                && let Ok(d) = decode_display_static_info(p)
            {
                out_ref.disp = d;
            }
        }
    }

    // 4. NV2080_CTRL_CMD_INTERNAL_STATIC_KGR_GET_CONTEXT_BUFFERS_INFO (0x2080_0a32, 0x680 B)
    if let Some(p) = param_buf.get_mut(..ctrl::LEN_INTERNAL_STATIC_KGR_GET_CONTEXT_BUFFERS_INFO) {
        p.fill(0);
        if let Ok((rm_st, copied)) = client.rm_control(
            &mut regs,
            &mut mem,
            hal.clock(),
            staging,
            rpc_buf,
            h_client,
            h_subdev,
            ctrl::INTERNAL_STATIC_KGR_GET_CONTEXT_BUFFERS_INFO,
            p,
            TIMEOUT_MS,
        ) {
            out_ref.gr_buf_status = rm_st;
            if rm_st == 0
                && copied >= 0x1A * 8
                && let Ok(gr0) = decode_gr0_context_buffers(p)
            {
                out_ref.gr0 = gr0;
            }
        }
    }

    // 5. NV2080_CTRL_CMD_FIFO_GET_DEVICE_INFO_TABLE (0x2080_1112, 0xD8C B, paginated)
    {
        let mut base_index = 0u32;
        let mut total_engines = 0usize;
        for _ in 0..4 {
            let Some(p) = param_buf.get_mut(..ctrl::LEN_FIFO_GET_DEVICE_INFO_TABLE) else {
                break;
            };
            p.fill(0);
            if let Some(hdr) = p.get_mut(..4) {
                hdr.copy_from_slice(&base_index.to_le_bytes());
            }
            match client.rm_control(
                &mut regs,
                &mut mem,
                hal.clock(),
                staging,
                rpc_buf,
                h_client,
                h_subdev,
                ctrl::FIFO_GET_DEVICE_INFO_TABLE,
                p,
                TIMEOUT_MS,
            ) {
                Ok((rm_st, copied)) => {
                    out_ref.fifo_status = rm_st;
                    if rm_st != 0 || copied < ctrl::LEN_FIFO_GET_DEVICE_INFO_TABLE {
                        break;
                    }
                    let Ok((n, b_more)) =
                        decode_fifo_device_info_page(p, &mut out_ref.engines, total_engines)
                    else {
                        break;
                    };
                    total_engines += n;
                    if !b_more || n == 0 || total_engines >= MAX_FIFO_ENGINES {
                        break;
                    }
                    base_index += ctrl::FIFO_DEVICE_INFO_MAX_ENTRIES as u32;
                }
                Err(_) => break,
            }
        }
        out_ref.num_engines = total_engines as u32;
    }

    // 6. GPU temperature: try public SDK THERMAL_SYSTEM_EXECUTE_V2 (0x2080_0513),
    //    then fallback to THERMAL_CHANNEL_GET_INFO/GET_STATUS (0x2080_853a / 0x2080_853b).
    {
        if let Some(p) = param_buf.get_mut(..ctrl::LEN_THERMAL_SYSTEM_EXECUTE_V2)
            && encode_thermal_system_read_req(p, 0).is_ok()
            && let Ok((rm_st, copied)) = client.rm_control(
                &mut regs,
                &mut mem,
                hal.clock(),
                staging,
                rpc_buf,
                h_client,
                h_subdev,
                ctrl::THERMAL_SYSTEM_EXECUTE_V2,
                p,
                TIMEOUT_MS,
            )
        {
            out_ref.therm_status = rm_st;
            if rm_st == 0 && copied >= ctrl::LEN_THERMAL_SYSTEM_EXECUTE_V2 {
                let (sensors, temp_opt) = decode_thermal_system_read(p);
                out_ref.therm_sensors = sensors;
                if let Some(mc) = temp_opt {
                    out_ref.temp_millic = mc;
                    out_ref.temp_valid = 1;
                }
            }
        }
        if out_ref.temp_valid == 0
            && let Some(p_info) = param_buf.get_mut(..ctrl::LEN_THERMAL_CHANNEL_GET_INFO)
        {
            p_info.fill(0);
            if let Ok((0, copied)) = client.rm_control(
                &mut regs,
                &mut mem,
                hal.clock(),
                staging,
                rpc_buf,
                h_client,
                h_subdev,
                ctrl::THERMAL_CHANNEL_GET_INFO,
                p_info,
                TIMEOUT_MS,
            ) && copied >= 0x28
                && let Some(ch) = parse_thermal_channel_info(p_info)
                && let Some(p_st) = param_buf.get_mut(..ctrl::LEN_THERMAL_CHANNEL_GET_STATUS)
                && encode_thermal_channel_status_req(p_st, ch).is_ok()
                && let Ok((rm_st, c2)) = client.rm_control(
                    &mut regs,
                    &mut mem,
                    hal.clock(),
                    staging,
                    rpc_buf,
                    h_client,
                    h_subdev,
                    ctrl::THERMAL_CHANNEL_GET_STATUS,
                    p_st,
                    TIMEOUT_MS,
                )
            {
                out_ref.therm_status = rm_st;
                if rm_st == 0
                    && c2 >= ctrl::LEN_THERMAL_CHANNEL_GET_STATUS
                    && let Some(mc) = decode_thermal_channel_status_mc(p_st, ch)
                {
                    out_ref.temp_millic = mc;
                    out_ref.temp_valid = 1;
                }
            }
        }
    }

    // 7. Clocks: CLK_GET_INFO_V2 (0x2080_9004, 1544 B)
    if let Some(p) = param_buf.get_mut(..ctrl::LEN_CLK_GET_INFO_V2)
        && encode_clk_get_info_v2_req(p).is_ok()
        && let Ok((rm_st, copied)) = client.rm_control(
            &mut regs,
            &mut mem,
            hal.clock(),
            staging,
            rpc_buf,
            h_client,
            h_subdev,
            ctrl::CLK_GET_INFO_V2,
            p,
            TIMEOUT_MS,
        )
    {
        out_ref.clk_status = rm_st;
        if rm_st == 0 && copied >= ctrl::LEN_CLK_GET_INFO_V2 {
            let (gpc, mem_clk) = decode_clk_get_info_v2(p);
            if let Some(g) = gpc {
                out_ref.gpc_mhz = g;
                out_ref.clk_valid |= 1;
            }
            if let Some(m) = mem_clk {
                out_ref.mem_mhz = m;
                out_ref.clk_valid |= 2;
            }
        }
    }

    // Sync live queue pointers & RPC sequence back to `state` for subsequent RPCs / GSP_SUSPEND.
    st.cmdq_read_ptr = regs.read(gsp_queue_tail(0));
    st.cmdq_write_ptr = client.mq.tx_write_ptr();
    st.msgq_read_ptr = client.mq.rx_read_ptr();
    st.msgq_write_ptr = regs.read(gsp_msgq_head(0));
    st.rpc_seq = client.next_seq;
    0
}

/// Lightweight live telemetry refresh over GSP-RM: queries only P-state, GPU temperature
/// (`THERMAL_CHANNEL_GET_INFO`/`GET_STATUS`), and clocks (`CLK_GET_INFO_V2`) into `out`,
/// without re-running boot-time engine/display/CE-class probes.
///
/// # Safety
/// All pointers must be valid for their declared sizes.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn volt_nv_linux_query_telemetry(
    ops: *const VoltLinuxHalOps,
    shared_q_cpu: *mut u8,
    shared_q_bytes: usize,
    elem_buf: *mut u8,
    elem_buf_bytes: usize,
    rpc_scratch: *mut u8,
    rpc_scratch_bytes: usize,
    state: *mut VoltGspInitSummary,
    out: *mut VoltRmProbeSummary,
) -> i32 {
    use volt_nv_gsp::msgq::*;
    use volt_nv_gsp::rmapi::*;

    if ops.is_null()
        || shared_q_cpu.is_null()
        || elem_buf.is_null()
        || rpc_scratch.is_null()
        || state.is_null()
        || out.is_null()
    {
        return -22;
    }
    const CMD_PAGES: usize = 64;
    const STAT_PAGES: usize = 128;
    const CMDQ_OFF: usize = 4096;
    const CMDQ_LEN: usize = CMD_PAGES * 4096;
    const STATQ_OFF: usize = CMDQ_OFF + CMDQ_LEN;
    const STATQ_LEN: usize = STAT_PAGES * 4096;
    if shared_q_bytes < STATQ_OFF + STATQ_LEN
        || elem_buf_bytes < ELEMENT_SIZE_MAX as usize
        || rpc_scratch_bytes < 8192
    {
        return -22;
    }

    let ops_val = unsafe { *ops };
    let hal = LinuxHal::new(ops_val);
    let shared_q = unsafe { core::slice::from_raw_parts_mut(shared_q_cpu, shared_q_bytes) };
    let staging = unsafe { core::slice::from_raw_parts_mut(elem_buf, ELEMENT_SIZE_MAX as usize) };
    let scratch = unsafe { core::slice::from_raw_parts_mut(rpc_scratch, 8192) };
    let (rpc_buf, param_buf) = scratch.split_at_mut(4096);
    let st = unsafe { &mut *state };
    let out_ref = unsafe { &mut *out };

    let mut mq = MsgqV2::new();
    let tx_hdr = MsgqTxHeaderV2::new(CMDQ_LEN as u32, ELEMENT_SIZE_MIN, ELEMENT_SIZE_MIN);
    let mut regs = MmioMsgqRegs(hal.bar0());
    let live_tx_tail = regs.read(gsp_queue_tail(0));
    if mq.tx_attach(
        tx_hdr,
        gsp_queue_head(0),
        gsp_queue_tail(0),
        st.cmdq_write_ptr,
        live_tx_tail,
    ) != 0
    {
        return -22;
    }

    let mut hdr_bytes = [0u8; MsgqTxHeaderV2::SIZE];
    unsafe {
        let src = shared_q.as_ptr().add(STATQ_OFF);
        for (i, b) in hdr_bytes.iter_mut().enumerate() {
            *b = core::ptr::read_volatile(src.add(i));
        }
    }
    let Ok(their) = MsgqTxHeaderV2::decode(&mut volt_core::ByteView::new(&hdr_bytes)) else {
        return -5;
    };
    if mq.rx_attach(
        &their,
        STATQ_LEN as u32,
        ELEMENT_SIZE_MIN,
        gsp_msgq_head(0),
        gsp_msgq_tail(0),
        st.msgq_read_ptr,
    ) != 0
    {
        return -5;
    }

    let mut mem = SharedQueueMem {
        shared_q,
        cmdq_off: CMDQ_OFF,
        cmdq_len: CMDQ_LEN,
        statq_off: STATQ_OFF,
        statq_len: STATQ_LEN,
    };
    let mut client = GspRmClient::new(mq, st.rpc_seq);
    let h_client = st.static_cfg.internal_client;
    let h_subdev = st.static_cfg.internal_subdevice;
    const TIMEOUT_MS: u32 = 2000;

    // 1. P-state
    if let Some(p) = param_buf.get_mut(..ctrl::LEN_PERF_GET_CURRENT_PSTATE) {
        p.fill(0);
        if let Ok((rm_st, copied)) = client.rm_control(
            &mut regs,
            &mut mem,
            hal.clock(),
            staging,
            rpc_buf,
            h_client,
            h_subdev,
            ctrl::PERF_GET_CURRENT_PSTATE,
            p,
            TIMEOUT_MS,
        ) {
            out_ref.pstate_status = rm_st;
            if rm_st == 0
                && copied >= 4
                && let Ok(mask) = volt_core::ByteView::new(p).read_u32_le()
                && let Some(ps) = decode_current_pstate(mask)
            {
                out_ref.pstate = ps;
                out_ref.pstate_valid = 1;
            }
        }
    }

    // 2. GPU temperature via thermal channel
    if let Some(p_info) = param_buf.get_mut(..ctrl::LEN_THERMAL_CHANNEL_GET_INFO) {
        p_info.fill(0);
        if let Ok((0, copied)) = client.rm_control(
            &mut regs,
            &mut mem,
            hal.clock(),
            staging,
            rpc_buf,
            h_client,
            h_subdev,
            ctrl::THERMAL_CHANNEL_GET_INFO,
            p_info,
            TIMEOUT_MS,
        ) && copied >= 0x28
            && let Some(ch) = parse_thermal_channel_info(p_info)
            && let Some(p_st) = param_buf.get_mut(..ctrl::LEN_THERMAL_CHANNEL_GET_STATUS)
            && encode_thermal_channel_status_req(p_st, ch).is_ok()
            && let Ok((rm_st, c2)) = client.rm_control(
                &mut regs,
                &mut mem,
                hal.clock(),
                staging,
                rpc_buf,
                h_client,
                h_subdev,
                ctrl::THERMAL_CHANNEL_GET_STATUS,
                p_st,
                TIMEOUT_MS,
            )
        {
            out_ref.therm_status = rm_st;
            if rm_st == 0
                && c2 >= ctrl::LEN_THERMAL_CHANNEL_GET_STATUS
                && let Some(mc) = decode_thermal_channel_status_mc(p_st, ch)
            {
                out_ref.temp_millic = mc;
                out_ref.temp_valid = 1;
            }
        }
    }

    // 3. Clocks
    if let Some(p) = param_buf.get_mut(..ctrl::LEN_CLK_GET_INFO_V2)
        && encode_clk_get_info_v2_req(p).is_ok()
        && let Ok((rm_st, copied)) = client.rm_control(
            &mut regs,
            &mut mem,
            hal.clock(),
            staging,
            rpc_buf,
            h_client,
            h_subdev,
            ctrl::CLK_GET_INFO_V2,
            p,
            TIMEOUT_MS,
        )
    {
        out_ref.clk_status = rm_st;
        if rm_st == 0 && copied >= ctrl::LEN_CLK_GET_INFO_V2 {
            let (gpc, mem_clk) = decode_clk_get_info_v2(p);
            if let Some(g) = gpc {
                out_ref.gpc_mhz = g;
                out_ref.clk_valid |= 1;
            }
            if let Some(m) = mem_clk {
                out_ref.mem_mhz = m;
                out_ref.clk_valid |= 2;
            }
        }
    }

    st.cmdq_read_ptr = regs.read(gsp_queue_tail(0));
    st.cmdq_write_ptr = client.mq.tx_write_ptr();
    st.msgq_read_ptr = client.mq.rx_read_ptr();
    st.msgq_write_ptr = regs.read(gsp_msgq_head(0));
    st.rpc_seq = client.next_seq;
    0
}

/// Initializes the kernel VRAM pool (`64 MiB` carved from the top of the largest usable
/// unprotected FB region below GSP-RM's BAR1/BAR2 PDEs and non-WPR heap) and builds
/// the Blackwell MMU V3 1:1 BAR1 identity page tables (+ VF doorbell page).
///
/// Writes the safe bidirectional BAR1/PRAMIN probe VRAM address into `*probe_va_out`.
///
/// # Safety
/// All pointers must be valid for their respective structs.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn volt_nv_linux_init_mmu_bar1(
    ops: *const VoltLinuxHalOps,
    static_cfg: *const volt_nv_gsp::msgq::GspStaticConfig,
    bar1_size: u64,
    pool_out: *mut volt_nv_gsp::vram::VramPool,
    bar1_out: *mut volt_nv_gsp::vram::Bar1IdentityState,
    heap_base_out: *mut u64,
    heap_limit_out: *mut u64,
    probe_va_out: *mut u64,
) -> i32 {
    use volt_nv_gsp::vram::*;

    if ops.is_null()
        || static_cfg.is_null()
        || pool_out.is_null()
        || bar1_out.is_null()
        || heap_base_out.is_null()
        || heap_limit_out.is_null()
        || probe_va_out.is_null()
    {
        return -22;
    }

    // SAFETY: Checked non-null above.
    let ops_val = unsafe { *ops };
    let hal = LinuxHal::new(ops_val);
    let sc = unsafe { &*static_cfg };
    let pool = unsafe { &mut *pool_out };
    let bar1_st = unsafe { &mut *bar1_out };

    let Some((heap_base, heap_limit)) = usable_fb_heap_from_static_cfg(sc) else {
        return -12; // -ENOMEM
    };
    let mut safe_top = heap_limit.saturating_add(1);
    for guard in [sc.bar1_pde_base, sc.bar2_pde_base, sc.non_wpr_heap_offset] {
        if guard != 0 && guard < safe_top {
            safe_top = guard;
        }
    }
    safe_top = align_down(safe_top, 2 << 20);
    // Reserve 64 MiB for kernel-side page tables, instance blocks, USERD, and GR/CE buffers.
    const KERNEL_POOL_BYTES: u64 = 64 << 20;
    if safe_top <= heap_base + KERNEL_POOL_BYTES + (2 << 20) {
        return -12;
    }
    let pool_base = align_down(safe_top - KERNEL_POOL_BYTES, 2 << 20);
    if pool.init(pool_base, KERNEL_POOL_BYTES).is_err() {
        return -12;
    }

    let mut win = Bar0VramWindow::new(true);
    let st = match init_bar1_identity_v3(
        hal.bar0(),
        &mut win,
        hal.clock(),
        pool,
        sc.bar1_pde_base,
        bar1_size,
        sc.fb_length,
    ) {
        Ok(s) => s,
        Err(Error::TimedOut) => return -110,
        Err(Error::OutOfMemory) => return -12,
        Err(_) => return -5,
    };
    *bar1_st = st;

    // Pick a 4 KiB-aligned probe page in `[heap_base, pool_base)` and `< st.vram_mapped`.
    let candidate = align_up(heap_base.max(0x0010_0000), 4096);
    let probe_va = if candidate + 4096 <= pool_base && candidate + 4096 <= st.vram_mapped {
        candidate
    } else {
        align_up(heap_base, 4096)
    };
    unsafe {
        *heap_base_out = heap_base;
        *heap_limit_out = pool_base.saturating_sub(1);
        *probe_va_out = probe_va;
    }
    0
}

/// Restores GSP-RM's original BAR1 root PDE, invalidates TLB, and frees BAR1 page tables.
///
/// # Safety
/// All pointers must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn volt_nv_linux_fini_mmu_bar1(
    ops: *const VoltLinuxHalOps,
    pool: *mut volt_nv_gsp::vram::VramPool,
    bar1_st: *mut volt_nv_gsp::vram::Bar1IdentityState,
) -> i32 {
    use volt_nv_gsp::vram::*;

    if ops.is_null() || pool.is_null() || bar1_st.is_null() {
        return -22;
    }
    let ops_val = unsafe { *ops };
    let hal = LinuxHal::new(ops_val);
    let pool_ref = unsafe { &mut *pool };
    let st_ref = unsafe { &mut *bar1_st };
    let mut win = Bar0VramWindow::new(true);
    match restore_bar1_identity_v3(hal.bar0(), &mut win, hal.clock(), pool_ref, st_ref) {
        Ok(()) => 0,
        Err(Error::TimedOut) => -110,
        Err(_) => -5,
    }
}

/// Reads a 32-bit word from GPU VRAM via Blackwell BAR0 PRAMIN (`NV_XAL_EP_BAR0_WINDOW`).
///
/// # Safety
/// `ops` and `out_val` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn volt_nv_linux_vram_rd32(
    ops: *const VoltLinuxHalOps,
    fb_pa: u64,
    out_val: *mut u32,
) -> i32 {
    if ops.is_null() || out_val.is_null() {
        return -22;
    }
    let hal = LinuxHal::new(unsafe { *ops });
    let mut win = volt_nv_gsp::vram::Bar0VramWindow::new(true);
    match win.rd32(hal.bar0(), fb_pa) {
        Ok(v) => {
            unsafe { *out_val = v };
            0
        }
        Err(_) => -5,
    }
}

/// Writes a 32-bit word to GPU VRAM via Blackwell BAR0 PRAMIN (`NV_XAL_EP_BAR0_WINDOW`) and flushes FB.
///
/// # Safety
/// `ops` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn volt_nv_linux_vram_wr32(
    ops: *const VoltLinuxHalOps,
    fb_pa: u64,
    val: u32,
) -> i32 {
    if ops.is_null() {
        return -22;
    }
    let hal = LinuxHal::new(unsafe { *ops });
    let mut win = volt_nv_gsp::vram::Bar0VramWindow::new(true);
    if win.wr32(hal.bar0(), fb_pa, val).is_err() {
        return -5;
    }
    if win.fb_flush(hal.bar0(), hal.clock()).is_err() {
        return -110;
    }
    0
}

/// Detailed result of the live Blackwell Copy Engine (`0xCA6F` / `0xCAB5`) H2D + D2H DMA self-test.
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct VoltCeDmaResult {
    /// Last step reached (1=mthd_sz, 2=vram, 3=client, 4=dev, 5=subdev, 6=vas, 7=pdes,
    /// 8=map, 9=chan, 10=copy, 11=sched, 12=submit, 13=verify, 14=teardown).
    pub step: u32,
    /// RM status code of the failing step (0 on success).
    pub rm_status: u32,
    pub ce_index: u32,
    pub runlist: u32,
    pub work_submit_token: u32,
    pub mthd_buf_size: u32,
    pub sema_value: u32,
    pub dwords_checked: u32,
    pub dwords_mismatched: u32,
    pub vram_word0: u32,
    pub vram_word_last: u32,
    pub free_status: u32,
    pub elapsed_us: u32,
    pub passed: u8,
    pub _pad: [u8; 3],
}

/// Allocates a Blackwell Copy Engine (`0xCA6F` + `0xCAB5`) channel on `(ce_index, runlist)`,
/// maps a 6-level MMU V3 VA space covering Host Sysmem + GDDR7 VRAM buffers, executes a
/// hardware H2D (Sysmem -> VRAM) + D2H (VRAM -> Sysmem) 4 KiB roundtrip DMA copy +
/// completion semaphore release via BAR1 VF doorbell, verifies bit-exact data integrity,
/// and cleanly tears down the RM client.
///
/// # Safety
/// All pointers must be valid (`ce_buf_cpu >= 64 KiB`, `elem_buf >= 64 KiB`, `rpc_scratch >= 8 KiB`).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn volt_nv_linux_ce_dma_selftest(
    ops: *const VoltLinuxHalOps,
    doorbell_ring: Option<unsafe extern "C" fn(ctx: *mut c_void, token: u32)>,
    doorbell_ctx: *mut c_void,
    shared_q_cpu: *mut u8,
    shared_q_bytes: usize,
    elem_buf: *mut u8,
    elem_buf_bytes: usize,
    rpc_scratch: *mut u8,
    rpc_scratch_bytes: usize,
    ce_buf_cpu: *mut u8,
    ce_buf_dma: u64,
    ce_buf_bytes: usize,
    ce_index: u32,
    runlist: u32,
    pool: *mut volt_nv_gsp::vram::VramPool,
    state: *mut VoltGspInitSummary,
    out: *mut VoltCeDmaResult,
) -> i32 {
    use volt_nv_gsp::ce::*;
    use volt_nv_gsp::msgq::*;
    use volt_nv_gsp::rmapi::*;
    use volt_nv_gsp::vram::*;

    let Some(doorbell_ring_fn) = doorbell_ring else {
        return -22;
    };
    if ops.is_null()
        || shared_q_cpu.is_null()
        || elem_buf.is_null()
        || rpc_scratch.is_null()
        || ce_buf_cpu.is_null()
        || pool.is_null()
        || state.is_null()
        || out.is_null()
    {
        return -22;
    }
    const CMD_PAGES: usize = 64;
    const STAT_PAGES: usize = 128;
    const CMDQ_OFF: usize = 4096;
    const CMDQ_LEN: usize = CMD_PAGES * 4096;
    const STATQ_OFF: usize = CMDQ_OFF + CMDQ_LEN;
    const STATQ_LEN: usize = STAT_PAGES * 4096;
    if shared_q_bytes < STATQ_OFF + STATQ_LEN
        || elem_buf_bytes < ELEMENT_SIZE_MAX as usize
        || rpc_scratch_bytes < 8192
        || ce_buf_bytes < 64 * 1024
    {
        return -22;
    }

    // SAFETY: Checked non-null and lengths above.
    let ops_val = unsafe { *ops };
    let hal = LinuxHal::new(ops_val);
    let shared_q = unsafe { core::slice::from_raw_parts_mut(shared_q_cpu, shared_q_bytes) };
    let staging = unsafe { core::slice::from_raw_parts_mut(elem_buf, ELEMENT_SIZE_MAX as usize) };
    let scratch = unsafe { core::slice::from_raw_parts_mut(rpc_scratch, 8192) };
    let (rpc_buf, param_buf) = scratch.split_at_mut(4096);
    let ce_buf = unsafe { core::slice::from_raw_parts_mut(ce_buf_cpu, 64 * 1024) };
    let pool_ref = unsafe { &mut *pool };
    let st = unsafe { &mut *state };
    let res = unsafe { &mut *out };
    *res = VoltCeDmaResult {
        ce_index,
        runlist,
        ..VoltCeDmaResult::default()
    };

    let mut mq = MsgqV2::new();
    let tx_hdr = MsgqTxHeaderV2::new(CMDQ_LEN as u32, ELEMENT_SIZE_MIN, ELEMENT_SIZE_MIN);
    let mut regs = MmioMsgqRegs(hal.bar0());
    let live_tx_tail = regs.read(gsp_queue_tail(0));
    if mq.tx_attach(
        tx_hdr,
        gsp_queue_head(0),
        gsp_queue_tail(0),
        st.cmdq_write_ptr,
        live_tx_tail,
    ) != 0
    {
        return -22;
    }
    let mut hdr_bytes = [0u8; MsgqTxHeaderV2::SIZE];
    unsafe {
        let src = shared_q.as_ptr().add(STATQ_OFF);
        for (i, b) in hdr_bytes.iter_mut().enumerate() {
            *b = core::ptr::read_volatile(src.add(i));
        }
    }
    let Ok(their) = MsgqTxHeaderV2::decode(&mut volt_core::ByteView::new(&hdr_bytes)) else {
        return -5;
    };
    if mq.rx_attach(
        &their,
        STATQ_LEN as u32,
        ELEMENT_SIZE_MIN,
        gsp_msgq_head(0),
        gsp_msgq_tail(0),
        st.msgq_read_ptr,
    ) != 0
    {
        return -5;
    }

    let mut mem = SharedQueueMem {
        shared_q,
        cmdq_off: CMDQ_OFF,
        cmdq_len: CMDQ_LEN,
        statq_off: STATQ_OFF,
        statq_len: STATQ_LEN,
    };
    let mut client = GspRmClient::new(mq, st.rpc_seq);
    let mut win = Bar0VramWindow::new(true);
    const TIMEOUT_MS: u32 = 2000;

    // Handles (disjoint from internal GSP-RM client and userspace).
    const H_CLIENT: u32 = 0xC1E0_F002;
    const H_DEVICE: u32 = 0xCAF0_0010;
    const H_SUBDEV: u32 = 0xCAF0_0011;
    const H_GROUP: u32 = 0xCAF0_0012;
    const H_VASPACE: u32 = 0xBABA_0052;
    const H_NOTIFIER: u32 = 0xBABA_0053;
    const H_USERD: u32 = 0xBABA_0054;
    const H_CHANNEL: u32 = 0xBABA_0055;
    const H_COPY: u32 = 0xBABA_0056;
    const CHID: u32 = 1;
    const TSG_ID: u32 = 1;

    // GPU VAs (strictly outside GSP-RM split-VAS reserved [0x1_0000_0000..0x1_2000_0000)).
    const PB_VA: u64 = 0x0000_0010_0000_0000;
    const GPFIFO_VA: u64 = PB_VA + 0x1000;
    const SEMA_VA: u64 = PB_VA + 0x1800;
    const SRC_VA: u64 = PB_VA + 0x2000;
    const DST_VA: u64 = PB_VA + 0x3000;
    const VRAM_VA: u64 = PB_VA + 0x4000;
    const NOTIFIER_VA: u64 = PB_VA + 0x0010_0000;
    const GPFIFO_ENTRIES: u32 = 128;
    const SEMA_MAGIC: u32 = 0xC0DE_D04E;

    let mut client_allocated = false;
    let mut inst_vram = 0u64;
    let mut userd_vram = 0u64;
    let mut vram_buf_pa = 0u64;
    let mut vas_root = 0u64;

    let run_ret: i32 = (|| -> i32 {
        // 1. Query fault method buffer size on GSP-RM internal subdevice.
        res.step = 1;
        let mut sz_buf = [0u8; 4];
        match client.rm_control(
            &mut regs,
            &mut mem,
            hal.clock(),
            staging,
            rpc_buf,
            st.static_cfg.internal_client,
            st.static_cfg.internal_subdevice,
            CMD_CE_GET_FAULT_METHOD_BUFFER_SIZE,
            &mut sz_buf,
            TIMEOUT_MS,
        ) {
            Ok((0, 4)) => {
                let sz = u32::from_le_bytes(sz_buf);
                res.mthd_buf_size = sz;
                if sz == 0 || sz as usize > 32 * 1024 {
                    return -22;
                }
            }
            Ok((rm_st, _)) => {
                res.rm_status = rm_st;
                return -5;
            }
            Err(_) => return -5,
        }

        // 2. Allocate instance block, USERD, and 4 KiB VRAM test buffer from VramPool.
        res.step = 2;
        inst_vram = match pool_ref.alloc_zeroed(hal.bar0(), &mut win, 4096, 4096) {
            Ok(pa) => pa,
            Err(_) => return -12,
        };
        userd_vram = match pool_ref.alloc_zeroed(hal.bar0(), &mut win, 4096, 4096) {
            Ok(pa) => pa,
            Err(_) => return -12,
        };
        vram_buf_pa = match pool_ref.alloc_zeroed(hal.bar0(), &mut win, 4096, 4096) {
            Ok(pa) => pa,
            Err(_) => return -12,
        };

        // 3. Allocate Client (NV01_ROOT).
        res.step = 3;
        let Some(p) = param_buf.get_mut(..CLIENT_PARAMS_BYTES) else {
            return -22;
        };
        if encode_client_params(p, H_CLIENT).is_err() {
            return -22;
        }
        match client.rm_alloc(
            &mut regs,
            &mut mem,
            hal.clock(),
            staging,
            rpc_buf,
            H_CLIENT,
            0,
            H_CLIENT,
            CLASS_ROOT,
            p,
            TIMEOUT_MS,
        ) {
            Ok(0) => client_allocated = true,
            Ok(rm_st) => {
                res.rm_status = rm_st;
                return -5;
            }
            Err(_) => return -5,
        }

        // 4. Allocate Device (NV01_DEVICE_0).
        res.step = 4;
        let Some(p) = param_buf.get_mut(..DEVICE_PARAMS_BYTES) else {
            return -22;
        };
        if encode_device_params(p, H_CLIENT).is_err() {
            return -22;
        }
        match client.rm_alloc(
            &mut regs,
            &mut mem,
            hal.clock(),
            staging,
            rpc_buf,
            H_CLIENT,
            H_CLIENT,
            H_DEVICE,
            CLASS_DEVICE,
            p,
            TIMEOUT_MS,
        ) {
            Ok(0) => {}
            Ok(rm_st) => {
                res.rm_status = rm_st;
                return -5;
            }
            Err(_) => return -5,
        }

        // 5. Allocate Subdevice (NV20_SUBDEVICE_0).
        res.step = 5;
        let Some(p) = param_buf.get_mut(..SUBDEVICE_PARAMS_BYTES) else {
            return -22;
        };
        if encode_subdevice_params(p).is_err() {
            return -22;
        }
        match client.rm_alloc(
            &mut regs,
            &mut mem,
            hal.clock(),
            staging,
            rpc_buf,
            H_CLIENT,
            H_DEVICE,
            H_SUBDEV,
            CLASS_SUBDEVICE,
            p,
            TIMEOUT_MS,
        ) {
            Ok(0) => {}
            Ok(rm_st) => {
                res.rm_status = rm_st;
                return -5;
            }
            Err(_) => return -5,
        }

        // 6. Allocate kernel-managed FERMI_VASPACE_A (0x90F1).
        res.step = 6;
        let Some(p) = param_buf.get_mut(..VASPACE_PARAMS_BYTES) else {
            return -22;
        };
        if encode_vaspace_params(p).is_err() {
            return -22;
        }
        match client.rm_alloc(
            &mut regs,
            &mut mem,
            hal.clock(),
            staging,
            rpc_buf,
            H_CLIENT,
            H_DEVICE,
            H_VASPACE,
            CLASS_VASPACE,
            p,
            TIMEOUT_MS,
        ) {
            Ok(0) => {}
            Ok(rm_st) => {
                res.rm_status = rm_st;
                return -5;
            }
            Err(_) => return -5,
        }

        // 7. Allocate MMU V3 server-reserved PDEs and register via 0x90F1_0106.
        res.step = 7;
        let Some(p) = param_buf.get_mut(..SERVER_PDES_PARAMS_BYTES) else {
            return -22;
        };
        vas_root = match vas_alloc_server_pdes_v3(hal.bar0(), &mut win, hal.clock(), pool_ref, p) {
            Ok(r) => r,
            Err(_) => return -12,
        };
        match client.rm_control(
            &mut regs,
            &mut mem,
            hal.clock(),
            staging,
            rpc_buf,
            H_CLIENT,
            H_VASPACE,
            CMD_VASPACE_COPY_SERVER_RESERVED_PDES,
            p,
            TIMEOUT_MS,
        ) {
            Ok((0, _)) => {}
            Ok((rm_st, _)) => {
                res.rm_status = rm_st;
                return -5;
            }
            Err(_) => return -5,
        }

        // 8. Map PB + GPFIFO/SEMA + SRC + DST (sysmem), VRAM test page (vidmem), and Notifier (sysmem).
        res.step = 8;
        let sys_pages = [
            ce_buf_dma,
            ce_buf_dma + 0x1000,
            ce_buf_dma + 0x2000,
            ce_buf_dma + 0x3000,
        ];
        if vas_map_4k_v3(
            hal.bar0(),
            &mut win,
            hal.clock(),
            pool_ref,
            vas_root,
            PB_VA,
            &sys_pages,
            true,
            0,
        )
        .is_err()
        {
            return -5;
        }
        if vas_map_4k_v3(
            hal.bar0(),
            &mut win,
            hal.clock(),
            pool_ref,
            vas_root,
            VRAM_VA,
            &[vram_buf_pa],
            false,
            0,
        )
        .is_err()
        {
            return -5;
        }
        if vas_map_4k_v3(
            hal.bar0(),
            &mut win,
            hal.clock(),
            pool_ref,
            vas_root,
            NOTIFIER_VA,
            &[ce_buf_dma + 0x4000],
            true,
            0,
        )
        .is_err()
        {
            return -5;
        }

        // 9. Allocate BLACKWELL_CHANNEL_GPFIFO_B (0xCA6F) on `ce_index`.
        res.step = 9;
        let ch_cfg = ChannelAllocR620 {
            h_error_notifier: H_NOTIFIER,
            h_vaspace: H_VASPACE,
            h_userd: H_USERD,
            h_phys_channel_group: H_GROUP,
            ce_index,
            chid: CHID,
            tsg: TSG_ID,
            gpfifo_va: GPFIFO_VA,
            gpfifo_entries: GPFIFO_ENTRIES,
            inst_vram,
            userd_vram,
            mthd_dma: ce_buf_dma + 0x8000,
            mthd_size: u64::from(res.mthd_buf_size),
            notifier_dma: ce_buf_dma + 0x4000,
            notifier_size: 0x30,
        };
        let Some(p) = param_buf.get_mut(..CHANNEL_ALLOC_BYTES_R620) else {
            return -22;
        };
        if encode_channel_params_r620(p, &ch_cfg).is_err() {
            return -22;
        }
        match client.rm_alloc(
            &mut regs,
            &mut mem,
            hal.clock(),
            staging,
            rpc_buf,
            H_CLIENT,
            H_DEVICE,
            H_CHANNEL,
            CLASS_CHANNEL_GB20X,
            p,
            TIMEOUT_MS,
        ) {
            Ok(0) => {}
            Ok(rm_st) => {
                res.rm_status = rm_st;
                return -5;
            }
            Err(_) => return -5,
        }

        // 10. Allocate BLACKWELL_DMA_COPY_B (0xCAB5) under channel.
        res.step = 10;
        let Some(p) = param_buf.get_mut(..COPY_PARAMS_BYTES) else {
            return -22;
        };
        if encode_copy_params(p, ce_index).is_err() {
            return -22;
        }
        match client.rm_alloc(
            &mut regs,
            &mut mem,
            hal.clock(),
            staging,
            rpc_buf,
            H_CLIENT,
            H_CHANNEL,
            H_COPY,
            CLASS_COPY_GB20X,
            p,
            TIMEOUT_MS,
        ) {
            Ok(0) => {}
            Ok(rm_st) => {
                res.rm_status = rm_st;
                return -5;
            }
            Err(_) => return -5,
        }

        // 11. Schedule channel via NVA06F_CTRL_CMD_GPFIFO_SCHEDULE (0xA06F_0103).
        res.step = 11;
        let Some(p) = param_buf.get_mut(..SCHEDULE_PARAMS_BYTES) else {
            return -22;
        };
        if let Some(hdr) = p.get_mut(..3) {
            hdr.copy_from_slice(&[1, 0, 0]);
        }
        match client.rm_control(
            &mut regs,
            &mut mem,
            hal.clock(),
            staging,
            rpc_buf,
            H_CLIENT,
            H_CHANNEL,
            CMD_GPFIFO_SCHEDULE,
            p,
            TIMEOUT_MS,
        ) {
            Ok((0, _)) => {}
            Ok((rm_st, _)) => {
                res.rm_status = rm_st;
                return -5;
            }
            Err(_) => return -5,
        }

        // 12. Prepare test buffers, pushbuffer, GPFIFO entry 0, USERD.GPPut, and ring BAR1 doorbell!
        res.step = 12;
        let token = work_submit_token_gb20x(runlist, CHID);
        res.work_submit_token = token;
        if let Some(notif) = ce_buf.get_mut(0x4000..0x4030) {
            let _ = write_work_submit_token_notifier(notif, hal.clock().now_ns(), token);
        }

        // Fill 4 KiB H2D source buffer (+0x2000), zero D2H dest (+0x3000) and semaphore (+0x1800).
        for i in 0..1024u32 {
            let pat = 0xDEAD_0000u32 ^ i.wrapping_mul(0x0101_0101);
            let off = 0x2000 + (i as usize) * 4;
            if let Some(dst) = ce_buf.get_mut(off..off + 4) {
                dst.copy_from_slice(&pat.to_le_bytes());
            }
        }
        if let Some(dst) = ce_buf.get_mut(0x3000..0x4000) {
            for b in dst {
                *b = core::hint::black_box(0);
            }
        }
        if let Some(sema) = ce_buf.get_mut(0x1800..0x1804) {
            sema.copy_from_slice(&0u32.to_le_bytes());
        }

        let mut pb_words = [0u32; 32];
        let Ok(pb_dwords) = encode_ce_roundtrip_copy_push(
            &mut pb_words,
            SRC_VA,
            VRAM_VA,
            DST_VA,
            4096,
            SEMA_VA,
            SEMA_MAGIC,
        ) else {
            return -22;
        };
        for (i, &w) in pb_words.get(..pb_dwords).unwrap_or(&[]).iter().enumerate() {
            if let Some(dst) = ce_buf.get_mut(i * 4..i * 4 + 4) {
                dst.copy_from_slice(&w.to_le_bytes());
            }
        }
        let gp = encode_gpfifo_entry(PB_VA, pb_dwords as u32);
        if let Some(dst) = ce_buf.get_mut(0x1000..0x1008) {
            let (lo, hi) = dst.split_at_mut(4);
            lo.copy_from_slice(&gp[0].to_le_bytes());
            hi.copy_from_slice(&gp[1].to_le_bytes());
        }

        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        if win
            .wr32(hal.bar0(), userd_vram + USERD_GP_PUT_OFFSET, 1)
            .is_err()
            || win.fb_flush(hal.bar0(), hal.clock()).is_err()
        {
            return -5;
        }
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);

        let t0 = hal.clock().now_ns();
        unsafe { doorbell_ring_fn(doorbell_ctx, token) };

        // 13. Poll completion semaphore (up to 500 ms) and verify all 1024 dwords + VRAM contents!
        res.step = 13;
        let deadline = t0.saturating_add(500_000_000);
        let sema_ptr = unsafe { ce_buf_cpu.add(0x1800).cast::<u32>() };
        let mut got_sema = 0u32;
        while hal.clock().now_ns() < deadline {
            core::sync::atomic::fence(core::sync::atomic::Ordering::Acquire);
            got_sema = unsafe { core::ptr::read_volatile(sema_ptr) };
            if got_sema == SEMA_MAGIC {
                break;
            }
            hal.clock().delay_us(20);
        }
        let elapsed_ns = hal.clock().now_ns().saturating_sub(t0);
        res.elapsed_us = (elapsed_ns / 1000) as u32;
        res.sema_value = got_sema;
        if got_sema != SEMA_MAGIC {
            return -110;
        }

        core::sync::atomic::fence(core::sync::atomic::Ordering::Acquire);
        let mut mismatches = 0u32;
        for i in 0..1024u32 {
            let want = 0xDEAD_0000u32 ^ i.wrapping_mul(0x0101_0101);
            let off = 0x3000 + (i as usize) * 4;
            let got = unsafe { core::ptr::read_volatile(ce_buf_cpu.add(off).cast::<u32>()) };
            if got != want {
                mismatches += 1;
            }
        }
        res.dwords_checked = 1024;
        res.dwords_mismatched = mismatches;
        res.vram_word0 = win.rd32(hal.bar0(), vram_buf_pa).unwrap_or(0);
        res.vram_word_last = win.rd32(hal.bar0(), vram_buf_pa + 4092).unwrap_or(0);
        if mismatches == 0
            && res.vram_word0 == 0xDEAD_0000
            && res.vram_word_last == (0xDEAD_0000u32 ^ 1023u32.wrapping_mul(0x0101_0101))
        {
            res.passed = 1;
            0
        } else {
            -5
        }
    })();

    // 14. Clean teardown: free RM client hierarchy, flush FB + invalidate VAS TLB, release VRAM pages.
    if client_allocated
        && let Ok(fst) = client.rm_free(
            &mut regs,
            &mut mem,
            hal.clock(),
            staging,
            H_CLIENT,
            0,
            H_CLIENT,
            TIMEOUT_MS,
        )
    {
        res.free_status = fst;
    }
    if vas_root != 0 {
        let _ = win.fb_flush(hal.bar0(), hal.clock());
        let _ = win.tlb_invalidate(hal.bar0(), hal.clock(), Some(vas_root));
    }
    if res.free_status == 0 {
        if vram_buf_pa != 0 {
            pool_ref.free(vram_buf_pa, 4096);
        }
        if userd_vram != 0 {
            pool_ref.free(userd_vram, 4096);
        }
        if inst_vram != 0 {
            pool_ref.free(inst_vram, 4096);
        }
    }

    // Sync live MSGQ v2.0 pointers & RPC sequence back to `state` for clean GSP_SUSPEND on remove.
    st.cmdq_read_ptr = regs.read(gsp_queue_tail(0));
    st.cmdq_write_ptr = client.mq.tx_write_ptr();
    st.msgq_read_ptr = client.mq.rx_read_ptr();
    st.msgq_write_ptr = regs.read(gsp_msgq_head(0));
    st.rpc_seq = client.next_seq;
    run_ret
}

/// Allocates `size` bytes (page-rounded, zeroed) from the kernel VRAM pool.
///
/// # Safety
/// `ops`, `pool`, and `out_pa` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn volt_nv_linux_vram_pool_alloc(
    ops: *const VoltLinuxHalOps,
    pool: *mut volt_nv_gsp::vram::VramPool,
    size: u64,
    align: u64,
    out_pa: *mut u64,
) -> i32 {
    use volt_nv_gsp::vram::*;
    if ops.is_null() || pool.is_null() || out_pa.is_null() || size == 0 {
        return -22;
    }
    let hal = LinuxHal::new(unsafe { *ops });
    let pool_ref = unsafe { &mut *pool };
    let mut win = Bar0VramWindow::new(true);
    match pool_ref.alloc_zeroed(hal.bar0(), &mut win, size, align.max(4096)) {
        Ok(pa) => {
            unsafe { *out_pa = pa };
            0
        }
        Err(Error::OutOfMemory) => -12,
        Err(_) => -5,
    }
}

/// Frees a VRAM pool allocation previously returned by `volt_nv_linux_vram_pool_alloc`.
///
/// # Safety
/// `pool` must be valid; `pa`/`size` must describe a live pool allocation.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn volt_nv_linux_vram_pool_free(
    pool: *mut volt_nv_gsp::vram::VramPool,
    pa: u64,
    size: u64,
) -> i32 {
    if pool.is_null() {
        return -22;
    }
    let pool_ref = unsafe { &mut *pool };
    pool_ref.free(pa, size);
    0
}

/// Result of a generalized Blackwell Copy Engine DMA copy (`volt_nv_linux_ce_copy`).
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct VoltCeCopyResult {
    pub step: u32,
    pub rm_status: u32,
    pub work_submit_token: u32,
    pub sema_value: u32,
    pub free_status: u32,
    pub elapsed_us: u32,
}

/// Performs one hardware Copy Engine DMA copy of `size` bytes (1..=64 KiB) between
/// two physical buffers (`src_dma`/`dst_dma`, each sysmem or vidmem per the
/// `*_is_vidmem` flags; unaligned addresses are handled by mapping the covering
/// pages) through a MMU V3 VA space, a `0xCA6F` channel + `0xCAB5` copy object on
/// `(ce_index, runlist)`, waiting up to `timeout_ms` (0 = 500 ms) for the release
/// semaphore. Pushbuffer/GPFIFO/semaphore live in `ce_buf` (sysmem scratch).
///
/// # Safety
/// All pointers valid (`ce_buf >= 64 KiB`, `elem_buf >= 64 KiB`, `rpc_scratch >= 8 KiB`);
/// `src_dma`/`dst_dma` must describe `size` readable/writable bytes for the copy.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn volt_nv_linux_ce_copy(
    ops: *const VoltLinuxHalOps,
    doorbell_ring: Option<unsafe extern "C" fn(ctx: *mut c_void, token: u32)>,
    doorbell_ctx: *mut c_void,
    shared_q_cpu: *mut u8,
    shared_q_bytes: usize,
    elem_buf: *mut u8,
    elem_buf_bytes: usize,
    rpc_scratch: *mut u8,
    rpc_scratch_bytes: usize,
    ce_buf_cpu: *mut u8,
    ce_buf_dma: u64,
    ce_buf_bytes: usize,
    ce_index: u32,
    runlist: u32,
    pool: *mut volt_nv_gsp::vram::VramPool,
    state: *mut VoltGspInitSummary,
    src_is_vidmem: u8,
    src_dma: u64,
    dst_is_vidmem: u8,
    dst_dma: u64,
    size: u32,
    timeout_ms: u32,
    out: *mut VoltCeCopyResult,
) -> i32 {
    use volt_nv_gsp::ce::*;
    use volt_nv_gsp::msgq::*;
    use volt_nv_gsp::rmapi::*;
    use volt_nv_gsp::vram::*;

    let Some(doorbell_ring_fn) = doorbell_ring else {
        return -22;
    };
    if ops.is_null()
        || shared_q_cpu.is_null()
        || elem_buf.is_null()
        || rpc_scratch.is_null()
        || ce_buf_cpu.is_null()
        || pool.is_null()
        || state.is_null()
        || out.is_null()
        || size == 0
        || size > 64 * 1024
    {
        return -22;
    }
    const CMD_PAGES: usize = 64;
    const STAT_PAGES: usize = 128;
    const CMDQ_OFF: usize = 4096;
    const CMDQ_LEN: usize = CMD_PAGES * 4096;
    const STATQ_OFF: usize = CMDQ_OFF + CMDQ_LEN;
    const STATQ_LEN: usize = STAT_PAGES * 4096;
    if shared_q_bytes < STATQ_OFF + STATQ_LEN
        || elem_buf_bytes < ELEMENT_SIZE_MAX as usize
        || rpc_scratch_bytes < 8192
        || ce_buf_bytes < 64 * 1024
    {
        return -22;
    }

    let ops_val = unsafe { *ops };
    let hal = LinuxHal::new(ops_val);
    let shared_q = unsafe { core::slice::from_raw_parts_mut(shared_q_cpu, shared_q_bytes) };
    let staging = unsafe { core::slice::from_raw_parts_mut(elem_buf, ELEMENT_SIZE_MAX as usize) };
    let scratch = unsafe { core::slice::from_raw_parts_mut(rpc_scratch, 8192) };
    let (rpc_buf, param_buf) = scratch.split_at_mut(4096);
    let ce_buf = unsafe { core::slice::from_raw_parts_mut(ce_buf_cpu, 64 * 1024) };
    let pool_ref = unsafe { &mut *pool };
    let st = unsafe { &mut *state };
    let res = unsafe { &mut *out };
    *res = VoltCeCopyResult::default();

    let mut mq = MsgqV2::new();
    let tx_hdr = MsgqTxHeaderV2::new(CMDQ_LEN as u32, ELEMENT_SIZE_MIN, ELEMENT_SIZE_MIN);
    let mut regs = MmioMsgqRegs(hal.bar0());
    let live_tx_tail = regs.read(gsp_queue_tail(0));
    if mq.tx_attach(
        tx_hdr,
        gsp_queue_head(0),
        gsp_queue_tail(0),
        st.cmdq_write_ptr,
        live_tx_tail,
    ) != 0
    {
        return -22;
    }
    let mut hdr_bytes = [0u8; MsgqTxHeaderV2::SIZE];
    unsafe {
        let src = shared_q.as_ptr().add(STATQ_OFF);
        for (i, b) in hdr_bytes.iter_mut().enumerate() {
            *b = core::ptr::read_volatile(src.add(i));
        }
    }
    let Ok(their) = MsgqTxHeaderV2::decode(&mut volt_core::ByteView::new(&hdr_bytes)) else {
        return -5;
    };
    if mq.rx_attach(
        &their,
        STATQ_LEN as u32,
        ELEMENT_SIZE_MIN,
        gsp_msgq_head(0),
        gsp_msgq_tail(0),
        st.msgq_read_ptr,
    ) != 0
    {
        return -5;
    }
    let mut mem = SharedQueueMem {
        shared_q,
        cmdq_off: CMDQ_OFF,
        cmdq_len: CMDQ_LEN,
        statq_off: STATQ_OFF,
        statq_len: STATQ_LEN,
    };
    let mut client = GspRmClient::new(mq, st.rpc_seq);
    let mut win = Bar0VramWindow::new(true);
    const TIMEOUT_MS: u32 = 2000;

    const H_CLIENT: u32 = 0xC1E0_F002;
    const H_DEVICE: u32 = 0xCAF0_0010;
    const H_SUBDEV: u32 = 0xCAF0_0011;
    const H_GROUP: u32 = 0xCAF0_0012;
    const H_VASPACE: u32 = 0xBABA_0052;
    const H_NOTIFIER: u32 = 0xBABA_0053;
    const H_USERD: u32 = 0xBABA_0054;
    const H_CHANNEL: u32 = 0xBABA_0055;
    const H_COPY: u32 = 0xBABA_0056;
    const CHID: u32 = 1;
    const TSG_ID: u32 = 1;
    const PB_VA: u64 = 0x0000_0010_0000_0000;
    const GPFIFO_VA: u64 = PB_VA + 0x1000;
    const SEMA_VA: u64 = PB_VA + 0x1800;
    const SRC_VA: u64 = PB_VA + 0x2000;
    const DST_VA: u64 = PB_VA + 0x1_2000;
    const NOTIFIER_VA: u64 = PB_VA + 0x0010_0000;
    const GPFIFO_ENTRIES: u32 = 128;
    const SEMA_MAGIC: u32 = 0xC0DE_C047;

    // Covering pages for possibly-unaligned src/dst physical addresses.
    let src_in_page = src_dma & 0xFFF;
    let dst_in_page = dst_dma & 0xFFF;
    let src_base = src_dma & !0xFFFu64;
    let dst_base = dst_dma & !0xFFFu64;
    let src_pages_n = ((src_in_page + u64::from(size) + 4095) >> 12) as usize;
    let dst_pages_n = ((dst_in_page + u64::from(size) + 4095) >> 12) as usize;
    if src_pages_n > 16 || dst_pages_n > 16 {
        return -22;
    }
    let mut src_pages = [0u64; 16];
    let mut dst_pages = [0u64; 16];
    for (i, slot) in src_pages.iter_mut().enumerate().take(src_pages_n) {
        *slot = src_base + (i as u64) * 4096;
    }
    for (i, slot) in dst_pages.iter_mut().enumerate().take(dst_pages_n) {
        *slot = dst_base + (i as u64) * 4096;
    }
    let src_va = SRC_VA + src_in_page;
    let dst_va = DST_VA + dst_in_page;

    let mut client_allocated = false;
    let mut inst_vram = 0u64;
    let mut userd_vram = 0u64;
    let mut vas_root = 0u64;

    let run_ret: i32 = (|| -> i32 {
        // 1. Fault-method buffer size.
        res.step = 1;
        let mut sz_buf = [0u8; 4];
        match client.rm_control(
            &mut regs,
            &mut mem,
            hal.clock(),
            staging,
            rpc_buf,
            st.static_cfg.internal_client,
            st.static_cfg.internal_subdevice,
            CMD_CE_GET_FAULT_METHOD_BUFFER_SIZE,
            &mut sz_buf,
            TIMEOUT_MS,
        ) {
            Ok((0, 4)) => {
                let sz = u32::from_le_bytes(sz_buf);
                if sz == 0 || sz as usize > 32 * 1024 {
                    return -22;
                }
                res.rm_status = sz; // stash mthd size in rm_status until real status needed
            }
            Ok((rm_st, _)) => {
                res.rm_status = rm_st;
                return -5;
            }
            Err(_) => return -5,
        }
        let mthd_size = res.rm_status;
        res.rm_status = 0;

        // 2. Instance block + USERD from VRAM pool.
        res.step = 2;
        inst_vram = match pool_ref.alloc_zeroed(hal.bar0(), &mut win, 4096, 4096) {
            Ok(p) => p,
            Err(_) => return -12,
        };
        userd_vram = match pool_ref.alloc_zeroed(hal.bar0(), &mut win, 4096, 4096) {
            Ok(p) => p,
            Err(_) => return -12,
        };

        // 3-5. Client / Device / Subdevice.
        res.step = 3;
        let Some(p) = param_buf.get_mut(..CLIENT_PARAMS_BYTES) else {
            return -22;
        };
        if encode_client_params(p, H_CLIENT).is_err() {
            return -22;
        }
        match client.rm_alloc(
            &mut regs,
            &mut mem,
            hal.clock(),
            staging,
            rpc_buf,
            H_CLIENT,
            0,
            H_CLIENT,
            CLASS_ROOT,
            p,
            TIMEOUT_MS,
        ) {
            Ok(0) => client_allocated = true,
            Ok(rm_st) => {
                res.rm_status = rm_st;
                return -5;
            }
            Err(_) => return -5,
        }
        res.step = 4;
        let Some(p) = param_buf.get_mut(..DEVICE_PARAMS_BYTES) else {
            return -22;
        };
        if encode_device_params(p, H_CLIENT).is_err() {
            return -22;
        }
        match client.rm_alloc(
            &mut regs,
            &mut mem,
            hal.clock(),
            staging,
            rpc_buf,
            H_CLIENT,
            H_CLIENT,
            H_DEVICE,
            CLASS_DEVICE,
            p,
            TIMEOUT_MS,
        ) {
            Ok(0) => {}
            Ok(rm_st) => {
                res.rm_status = rm_st;
                return -5;
            }
            Err(_) => return -5,
        }
        res.step = 5;
        let Some(p) = param_buf.get_mut(..SUBDEVICE_PARAMS_BYTES) else {
            return -22;
        };
        if encode_subdevice_params(p).is_err() {
            return -22;
        }
        match client.rm_alloc(
            &mut regs,
            &mut mem,
            hal.clock(),
            staging,
            rpc_buf,
            H_CLIENT,
            H_DEVICE,
            H_SUBDEV,
            CLASS_SUBDEVICE,
            p,
            TIMEOUT_MS,
        ) {
            Ok(0) => {}
            Ok(rm_st) => {
                res.rm_status = rm_st;
                return -5;
            }
            Err(_) => return -5,
        }

        // 6-7. VA space + MMU V3 server PDEs.
        res.step = 6;
        let Some(p) = param_buf.get_mut(..VASPACE_PARAMS_BYTES) else {
            return -22;
        };
        if encode_vaspace_params(p).is_err() {
            return -22;
        }
        match client.rm_alloc(
            &mut regs,
            &mut mem,
            hal.clock(),
            staging,
            rpc_buf,
            H_CLIENT,
            H_DEVICE,
            H_VASPACE,
            CLASS_VASPACE,
            p,
            TIMEOUT_MS,
        ) {
            Ok(0) => {}
            Ok(rm_st) => {
                res.rm_status = rm_st;
                return -5;
            }
            Err(_) => return -5,
        }
        res.step = 7;
        let Some(p) = param_buf.get_mut(..SERVER_PDES_PARAMS_BYTES) else {
            return -22;
        };
        vas_root = match vas_alloc_server_pdes_v3(hal.bar0(), &mut win, hal.clock(), pool_ref, p) {
            Ok(r) => r,
            Err(_) => return -12,
        };
        match client.rm_control(
            &mut regs,
            &mut mem,
            hal.clock(),
            staging,
            rpc_buf,
            H_CLIENT,
            H_VASPACE,
            CMD_VASPACE_COPY_SERVER_RESERVED_PDES,
            p,
            TIMEOUT_MS,
        ) {
            Ok((0, _)) => {}
            Ok((rm_st, _)) => {
                res.rm_status = rm_st;
                return -5;
            }
            Err(_) => return -5,
        }

        // 8. Map PB/GPFIFO/SEMA (sysmem), SRC, DST, Notifier (sysmem).
        res.step = 8;
        if vas_map_4k_v3(
            hal.bar0(),
            &mut win,
            hal.clock(),
            pool_ref,
            vas_root,
            PB_VA,
            &[ce_buf_dma, ce_buf_dma + 0x1000],
            true,
            0,
        )
        .is_err()
        {
            return -5;
        }
        if vas_map_4k_v3(
            hal.bar0(),
            &mut win,
            hal.clock(),
            pool_ref,
            vas_root,
            SRC_VA,
            src_pages.get(..src_pages_n).unwrap_or(&[]),
            src_is_vidmem == 0,
            0,
        )
        .is_err()
        {
            return -5;
        }
        if vas_map_4k_v3(
            hal.bar0(),
            &mut win,
            hal.clock(),
            pool_ref,
            vas_root,
            DST_VA,
            dst_pages.get(..dst_pages_n).unwrap_or(&[]),
            dst_is_vidmem == 0,
            0,
        )
        .is_err()
        {
            return -5;
        }
        if vas_map_4k_v3(
            hal.bar0(),
            &mut win,
            hal.clock(),
            pool_ref,
            vas_root,
            NOTIFIER_VA,
            &[ce_buf_dma + 0x4000],
            true,
            0,
        )
        .is_err()
        {
            return -5;
        }

        // 9-10. CE channel + copy object.
        res.step = 9;
        let ch_cfg = ChannelAllocR620 {
            h_error_notifier: H_NOTIFIER,
            h_vaspace: H_VASPACE,
            h_userd: H_USERD,
            h_phys_channel_group: H_GROUP,
            ce_index,
            chid: CHID,
            tsg: TSG_ID,
            gpfifo_va: GPFIFO_VA,
            gpfifo_entries: GPFIFO_ENTRIES,
            inst_vram,
            userd_vram,
            mthd_dma: ce_buf_dma + 0x8000,
            mthd_size: u64::from(mthd_size),
            notifier_dma: ce_buf_dma + 0x4000,
            notifier_size: 0x30,
        };
        let Some(p) = param_buf.get_mut(..CHANNEL_ALLOC_BYTES_R620) else {
            return -22;
        };
        if encode_channel_params_r620(p, &ch_cfg).is_err() {
            return -22;
        }
        match client.rm_alloc(
            &mut regs,
            &mut mem,
            hal.clock(),
            staging,
            rpc_buf,
            H_CLIENT,
            H_DEVICE,
            H_CHANNEL,
            CLASS_CHANNEL_GB20X,
            p,
            TIMEOUT_MS,
        ) {
            Ok(0) => {}
            Ok(rm_st) => {
                res.rm_status = rm_st;
                return -5;
            }
            Err(_) => return -5,
        }
        res.step = 10;
        let Some(p) = param_buf.get_mut(..COPY_PARAMS_BYTES) else {
            return -22;
        };
        if encode_copy_params(p, ce_index).is_err() {
            return -22;
        }
        match client.rm_alloc(
            &mut regs,
            &mut mem,
            hal.clock(),
            staging,
            rpc_buf,
            H_CLIENT,
            H_CHANNEL,
            H_COPY,
            CLASS_COPY_GB20X,
            p,
            TIMEOUT_MS,
        ) {
            Ok(0) => {}
            Ok(rm_st) => {
                res.rm_status = rm_st;
                return -5;
            }
            Err(_) => return -5,
        }

        // 11. Schedule.
        res.step = 11;
        let Some(p) = param_buf.get_mut(..SCHEDULE_PARAMS_BYTES) else {
            return -22;
        };
        if let Some(hdr) = p.get_mut(..3) {
            hdr.copy_from_slice(&[1, 0, 0]);
        }
        match client.rm_control(
            &mut regs,
            &mut mem,
            hal.clock(),
            staging,
            rpc_buf,
            H_CLIENT,
            H_CHANNEL,
            CMD_GPFIFO_SCHEDULE,
            p,
            TIMEOUT_MS,
        ) {
            Ok((0, _)) => {}
            Ok((rm_st, _)) => {
                res.rm_status = rm_st;
                return -5;
            }
            Err(_) => return -5,
        }

        // 12. Pushbuffer + GPFIFO entry 0 + USERD.GPPut + doorbell ring.
        res.step = 12;
        let token = work_submit_token_gb20x(runlist, CHID);
        res.work_submit_token = token;
        if let Some(notif) = ce_buf.get_mut(0x4000..0x4030) {
            let _ = write_work_submit_token_notifier(notif, hal.clock().now_ns(), token);
        }
        if let Some(sema) = ce_buf.get_mut(0x1800..0x1804) {
            sema.copy_from_slice(&0u32.to_le_bytes());
        }
        let mut pb_words = [0u32; 16];
        let Ok(pb_dwords) =
            encode_ce_copy_push(&mut pb_words, src_va, dst_va, size, SEMA_VA, SEMA_MAGIC)
        else {
            return -22;
        };
        for (i, &w) in pb_words.get(..pb_dwords).unwrap_or(&[]).iter().enumerate() {
            if let Some(dst) = ce_buf.get_mut(i * 4..i * 4 + 4) {
                dst.copy_from_slice(&w.to_le_bytes());
            }
        }
        let gp = encode_gpfifo_entry(PB_VA, pb_dwords as u32);
        if let Some(dst) = ce_buf.get_mut(0x1000..0x1008) {
            let (lo, hi) = dst.split_at_mut(4);
            lo.copy_from_slice(&gp[0].to_le_bytes());
            hi.copy_from_slice(&gp[1].to_le_bytes());
        }
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        if win
            .wr32(hal.bar0(), userd_vram + USERD_GP_PUT_OFFSET, 1)
            .is_err()
            || win.fb_flush(hal.bar0(), hal.clock()).is_err()
        {
            return -5;
        }
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        let t0 = hal.clock().now_ns();
        unsafe { doorbell_ring_fn(doorbell_ctx, token) };

        // 13. Poll semaphore.
        res.step = 13;
        let wait_ms = if timeout_ms == 0 { 500 } else { timeout_ms };
        let deadline = t0.saturating_add(u64::from(wait_ms) * 1_000_000);
        let sema_ptr = unsafe { ce_buf_cpu.add(0x1800).cast::<u32>() };
        let mut got_sema = 0u32;
        while hal.clock().now_ns() < deadline {
            core::sync::atomic::fence(core::sync::atomic::Ordering::Acquire);
            got_sema = unsafe { core::ptr::read_volatile(sema_ptr) };
            if got_sema == SEMA_MAGIC {
                break;
            }
            hal.clock().delay_us(20);
        }
        res.elapsed_us = ((hal.clock().now_ns().saturating_sub(t0)) / 1000) as u32;
        res.sema_value = got_sema;
        if got_sema != SEMA_MAGIC {
            return -110;
        }
        0
    })();

    // Teardown (mirrors self-test): free client, invalidate VA TLB, release inst/USERD.
    if client_allocated
        && let Ok(fst) = client.rm_free(
            &mut regs,
            &mut mem,
            hal.clock(),
            staging,
            H_CLIENT,
            0,
            H_CLIENT,
            TIMEOUT_MS,
        )
    {
        res.free_status = fst;
    }
    if vas_root != 0 {
        let _ = win.fb_flush(hal.bar0(), hal.clock());
        let _ = win.tlb_invalidate(hal.bar0(), hal.clock(), Some(vas_root));
    }
    if res.free_status == 0 {
        if userd_vram != 0 {
            pool_ref.free(userd_vram, 4096);
        }
        if inst_vram != 0 {
            pool_ref.free(inst_vram, 4096);
        }
    }
    st.cmdq_read_ptr = regs.read(gsp_queue_tail(0));
    st.cmdq_write_ptr = client.mq.tx_write_ptr();
    st.msgq_read_ptr = client.mq.rx_read_ptr();
    st.msgq_write_ptr = regs.read(gsp_msgq_head(0));
    st.rpc_seq = client.next_seq;
    run_ret
}

/// Result of programming the Hopper/Blackwell FMC BootROM registers and (optionally)
/// launching `RISCV_CPUCTL_STARTCPU`.
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct VoltFmcBootResult {
    pub br_retcode: u32,
    pub mailbox0: u32,
    pub mailbox1: u32,
    pub riscv_cpuctl: u32,
}

/// Encodes `GspFwWprMeta`, `GspArgumentsCached`, and `GspFmcBootParams` into caller-provided
/// 256-byte-aligned coherent DMA buffers, programs `FALCON_MAILBOX0/1` and
/// `NV_PRISCV_RISCV_BCR_*` registers, and if `trigger_start != 0`, triggers
/// `RISCV_CPUCTL_STARTCPU` and polls `RISCV_BR_RETCODE`.
///
/// # Safety
/// All non-null pointers must be valid for their respective buffer sizes.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn volt_nv_linux_boot_fmc(
    ops: *const VoltLinuxHalOps,
    vram_bytes: u64,
    bl_info: *const VoltBootloaderInfo,
    radix3_dma: u64,
    bl_dma: u64,
    sig_dma: u64,
    wpr_meta_cpu: *mut u8,
    wpr_meta_dma: u64,
    boot_args_cpu: *mut u8,
    boot_args_dma: u64,
    fmc_params_cpu: *mut u8,
    fmc_params_dma: u64,
    cmdq_dma: u64,
    trigger_start: u8,
    out: *mut VoltFmcBootResult,
) -> i32 {
    if ops.is_null()
        || bl_info.is_null()
        || wpr_meta_cpu.is_null()
        || boot_args_cpu.is_null()
        || fmc_params_cpu.is_null()
        || out.is_null()
    {
        return -22; // -EINVAL
    }

    // SAFETY: Checked non-null above.
    let ops_val = unsafe { *ops };
    let bl = unsafe { *bl_info };
    let hal = LinuxHal::new(ops_val);

    let mut wpr_meta = match GspFwWprMeta::compute_layout(
        vram_bytes,
        u64::from(bl.gsp_fwimage_size),
        u64::from(bl.data_size),
        GSP_FW_WPR_META_REV_2,
    ) {
        Ok(m) => m,
        Err(_) => return -12, // -ENOMEM
    };
    wpr_meta.sysmem_addr_of_radix3_elf = radix3_dma;
    wpr_meta.sysmem_addr_of_bootloader = bl_dma;
    wpr_meta.bootloader_code_offset = u64::from(bl.monitor_code_offset);
    wpr_meta.bootloader_data_offset = u64::from(bl.monitor_data_offset);
    wpr_meta.bootloader_manifest_offset = u64::from(bl.manifest_offset);
    wpr_meta.sysmem_addr_of_signature = sig_dma;
    wpr_meta.size_of_signature = u64::from(bl.gsp_sig_size);

    // SAFETY: Caller provides at least `GspFwWprMeta::SIZE` (224) bytes.
    let wpr_slice = unsafe { core::slice::from_raw_parts_mut(wpr_meta_cpu, GspFwWprMeta::SIZE) };
    if wpr_meta.encode(&mut ByteWriter::new(wpr_slice)).is_err() {
        return -22;
    }

    let gsp_args = GspArgumentsCached::new(GspMsgQueueInitArgs::new_standard(cmdq_dma, 64, 128));
    // SAFETY: Caller provides at least `GspArgumentsCached::SIZE` (24) bytes.
    let args_slice =
        unsafe { core::slice::from_raw_parts_mut(boot_args_cpu, GspArgumentsCached::SIZE) };
    if gsp_args.encode(&mut ByteWriter::new(args_slice)).is_err() {
        return -22;
    }

    let fmc_params =
        GspFmcBootParams::new_cold_boot(wpr_meta_dma, GspFwWprMeta::SIZE as u32, boot_args_dma);
    // SAFETY: Caller provides at least `GspFmcBootParams::SIZE` (256) bytes.
    let fmc_slice =
        unsafe { core::slice::from_raw_parts_mut(fmc_params_cpu, GspFmcBootParams::SIZE) };
    if fmc_params.encode(&mut ByteWriter::new(fmc_slice)).is_err() {
        return -22;
    }

    let mut res = VoltFmcBootResult::default();
    if trigger_start != 0 {
        if let Err(e) = reset_gsp_engine(hal.bar0(), hal.clock(), 100_000) {
            res.br_retcode = hal
                .bar0()
                .read32(gsp::reg(gsp::RISCV_BR_RETCODE))
                .unwrap_or(0);
            res.mailbox0 = hal.bar0().read32(gsp::reg(gsp::FALCON_ENGINE)).unwrap_or(0);
            res.mailbox1 = hal
                .bar0()
                .read32(gsp::reg(gsp::FALCON_MAILBOX0))
                .unwrap_or(0);
            res.riscv_cpuctl = hal.bar0().read32(gsp::reg(gsp::RISCV_CPUCTL)).unwrap_or(0);
            // SAFETY: `out` checked non-null above.
            unsafe { *out = res };
            return match e {
                Error::TimedOut => -110,
                _ => -5,
            };
        }
        let addrs = FmcBootDmaAddrs {
            fmc_code_dma: bl_dma + u64::from(bl.monitor_code_offset),
            fmc_data_dma: bl_dma + u64::from(bl.monitor_data_offset),
            manifest_dma: bl_dma + u64::from(bl.manifest_offset),
            boot_params_dma: fmc_params_dma,
        };
        if program_fmc_boot_regs(hal.bar0(), &addrs).is_err() {
            return -5; // -EIO
        }
        let boot_res = start_fmc_and_wait_br(hal.bar0(), hal.clock(), 500_000);
        res.br_retcode = hal
            .bar0()
            .read32(gsp::reg(gsp::RISCV_BR_RETCODE))
            .unwrap_or(0);
        res.mailbox0 = hal
            .bar0()
            .read32(gsp::reg(gsp::FALCON_MAILBOX0))
            .unwrap_or(0);
        res.mailbox1 = hal
            .bar0()
            .read32(gsp::reg(gsp::FALCON_MAILBOX1))
            .unwrap_or(0);
        res.riscv_cpuctl = hal.bar0().read32(gsp::reg(gsp::RISCV_CPUCTL)).unwrap_or(0);
        // SAFETY: `out` checked non-null above.
        unsafe { *out = res };
        return match boot_res {
            Ok(_) => 0,
            Err(Error::TimedOut) => -110, // -ETIMEDOUT
            Err(_) => -5,                 // -EIO
        };
    }

    res.riscv_cpuctl = hal.bar0().read32(gsp::reg(gsp::RISCV_CPUCTL)).unwrap_or(0);
    // SAFETY: `out` checked non-null above.
    unsafe { *out = res };
    0
}

// ============================================================================
// Persistent GPU VA Space (`VM_BIND`) + Persistent GPFIFO Channels (`UAPI v1.1`)
// ============================================================================

/// Persistent per-fd GPU VA space state (`#[repr(C)]`, kept in sync with `volt_nv_shim.c`).
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct VoltVmState {
    pub active: u8,
    pub slot: u8,
    pub _pad: [u8; 2],
    pub h_client: u32,
    pub h_device: u32,
    pub h_subdev: u32,
    pub h_vaspace: u32,
    pub vas_root: u64,
    pub pt_tracker: volt_nv_gsp::vram::VasPageTableTracker,
}

const _: () = assert!(core::mem::size_of::<VoltVmState>() == 2088);

/// Persistent scheduled GPFIFO channel state (`#[repr(C)]`, kept in sync with `volt_nv_shim.c`).
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct VoltChannelState {
    pub active: u8,
    pub slot: u8,
    pub engine_type: u8,
    pub _pad: u8,
    pub vm_h_client: u32,
    pub vm_h_device: u32,
    pub vm_h_vaspace: u32,
    pub h_group: u32,
    pub h_notifier: u32,
    pub h_userd: u32,
    pub h_channel: u32,
    pub h_engine: u32,
    pub engine_class: u32,
    pub subchannel: u32,
    pub ce_index: u32,
    pub runlist: u32,
    pub chid: u32,
    pub tsg: u32,
    pub work_submit_token: u32,
    pub gpfifo_entries: u32,
    pub gp_put: u32,
    pub _pad2: u32,
    pub inst_vram: u64,
    pub userd_vram: u64,
    pub gpfifo_va: u64,
    pub sema_va: u64,
    pub fence_pb_va: u64,
    pub notifier_va: u64,
    pub next_fence: u64,
    /// Number of GPFIFO entries consumed by each in-flight fence slot (`fence & 63`).
    pub fence_gp_entries: [u8; 64],
}

const _: () = assert!(core::mem::size_of::<VoltChannelState>() == 200);

/// Kernel internal VA base for persistent channel GPFIFO / semaphore / notifier pages
/// (disjoint from GSP-RM `SPLIT_VAS` `[0x1_0000_0000..0x1_2000_0000)` and userspace
/// `VOLT_USER_VA_MIN = 0x10_0000_0000`).
const PERSISTENT_CHAN_VA_BASE: u64 = 0x0000_0008_0000_0000;
const PERSISTENT_CHAN_VA_STRIDE: u64 = 0x0020_0000;
const PERSISTENT_GPFIFO_ENTRIES: u32 = 256;

fn attach_rm_client<'a>(
    hal: &LinuxHal,
    shared_q: &'a mut [u8],
    st: &VoltGspInitSummary,
) -> core::result::Result<(volt_nv_gsp::rmapi::GspRmClient, SharedQueueMem<'a>), i32> {
    use volt_nv_gsp::msgq::*;
    use volt_nv_gsp::rmapi::GspRmClient;

    const CMD_PAGES: usize = 64;
    const STAT_PAGES: usize = 128;
    const CMDQ_OFF: usize = 4096;
    const CMDQ_LEN: usize = CMD_PAGES * 4096;
    const STATQ_OFF: usize = CMDQ_OFF + CMDQ_LEN;
    const STATQ_LEN: usize = STAT_PAGES * 4096;
    if shared_q.len() < STATQ_OFF + STATQ_LEN {
        return Err(-22);
    }
    let mut mq = MsgqV2::new();
    let tx_hdr = MsgqTxHeaderV2::new(CMDQ_LEN as u32, ELEMENT_SIZE_MIN, ELEMENT_SIZE_MIN);
    let mut regs = MmioMsgqRegs(hal.bar0());
    let live_tx_tail = regs.read(gsp_queue_tail(0));
    if mq.tx_attach(
        tx_hdr,
        gsp_queue_head(0),
        gsp_queue_tail(0),
        st.cmdq_write_ptr,
        live_tx_tail,
    ) != 0
    {
        return Err(-22);
    }
    let mut hdr_bytes = [0u8; MsgqTxHeaderV2::SIZE];
    unsafe {
        let src = shared_q.as_ptr().add(STATQ_OFF);
        for (i, b) in hdr_bytes.iter_mut().enumerate() {
            *b = core::ptr::read_volatile(src.add(i));
        }
    }
    let Ok(their) = MsgqTxHeaderV2::decode(&mut volt_core::ByteView::new(&hdr_bytes)) else {
        return Err(-5);
    };
    if mq.rx_attach(
        &their,
        STATQ_LEN as u32,
        ELEMENT_SIZE_MIN,
        gsp_msgq_head(0),
        gsp_msgq_tail(0),
        st.msgq_read_ptr,
    ) != 0
    {
        return Err(-5);
    }
    let mem = SharedQueueMem {
        shared_q,
        cmdq_off: CMDQ_OFF,
        cmdq_len: CMDQ_LEN,
        statq_off: STATQ_OFF,
        statq_len: STATQ_LEN,
    };
    Ok((GspRmClient::new(mq, st.rpc_seq), mem))
}

fn sync_rm_client(
    hal: &LinuxHal,
    client: &volt_nv_gsp::rmapi::GspRmClient,
    st: &mut VoltGspInitSummary,
) {
    use volt_nv_gsp::msgq::*;
    let mut regs = MmioMsgqRegs(hal.bar0());
    st.cmdq_read_ptr = regs.read(gsp_queue_tail(0));
    st.cmdq_write_ptr = client.mq.tx_write_ptr();
    st.msgq_read_ptr = client.mq.rx_read_ptr();
    st.msgq_write_ptr = regs.read(gsp_msgq_head(0));
    st.rpc_seq = client.next_seq;
}

/// Creates a persistent GPU VA space (`NV01_ROOT`, `NV01_DEVICE_0`, `NV20_SUBDEVICE_0`,
/// `FERMI_VASPACE_A`, and MMU V3 server-reserved PDEs tracked in `out_vm.pt_tracker`).
///
/// # Safety
/// All non-null pointers must be valid for their declared buffer sizes.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn volt_nv_linux_vm_create(
    ops: *const VoltLinuxHalOps,
    shared_q_cpu: *mut u8,
    shared_q_bytes: usize,
    elem_buf: *mut u8,
    elem_buf_bytes: usize,
    rpc_scratch: *mut u8,
    rpc_scratch_bytes: usize,
    pool: *mut volt_nv_gsp::vram::VramPool,
    gsp_state: *mut VoltGspInitSummary,
    vm_slot: u32,
    out_vm: *mut VoltVmState,
    out_rm_status: *mut u32,
) -> i32 {
    use volt_nv_gsp::ce::*;
    use volt_nv_gsp::msgq::*;
    use volt_nv_gsp::vram::*;

    if ops.is_null()
        || shared_q_cpu.is_null()
        || elem_buf.is_null()
        || rpc_scratch.is_null()
        || pool.is_null()
        || gsp_state.is_null()
        || out_vm.is_null()
        || elem_buf_bytes < ELEMENT_SIZE_MAX as usize
        || rpc_scratch_bytes < 8192
        || vm_slot >= 32
    {
        return -22;
    }

    let hal = LinuxHal::new(unsafe { *ops });
    let shared_q = unsafe { core::slice::from_raw_parts_mut(shared_q_cpu, shared_q_bytes) };
    let staging = unsafe { core::slice::from_raw_parts_mut(elem_buf, ELEMENT_SIZE_MAX as usize) };
    let scratch = unsafe { core::slice::from_raw_parts_mut(rpc_scratch, 8192) };
    let (rpc_buf, param_buf) = scratch.split_at_mut(4096);
    let pool_ref = unsafe { &mut *pool };
    let st = unsafe { &mut *gsp_state };
    let vm = unsafe { &mut *out_vm };

    let (mut client, mut mem) = match attach_rm_client(&hal, shared_q, st) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let mut regs = MmioMsgqRegs(hal.bar0());
    let mut win = Bar0VramWindow::new(true);
    const TIMEOUT_MS: u32 = 2000;

    let h_client = 0xC1E1_0000u32 + vm_slot;
    let h_device = 0xCAF1_0000u32 + vm_slot;
    let h_subdev = 0xCAF2_0000u32 + vm_slot;
    let h_vaspace = 0xBAB1_0000u32 + vm_slot;

    vm.active = 0;
    vm.slot = vm_slot as u8;
    vm._pad = [0; 2];
    vm.h_client = h_client;
    vm.h_device = h_device;
    vm.h_subdev = h_subdev;
    vm.h_vaspace = h_vaspace;
    vm.vas_root = 0;
    vm.pt_tracker = VasPageTableTracker::ZERO;
    if !out_rm_status.is_null() {
        unsafe { *out_rm_status = 0 };
    }

    let mut client_allocated = false;
    let mut rm_st_out = 0u32;

    let ret: i32 = (|| -> i32 {
        let Some(p) = param_buf.get_mut(..CLIENT_PARAMS_BYTES) else {
            return -22;
        };
        if encode_client_params(p, h_client).is_err() {
            return -22;
        }
        match client.rm_alloc(
            &mut regs,
            &mut mem,
            hal.clock(),
            staging,
            rpc_buf,
            h_client,
            0,
            h_client,
            CLASS_ROOT,
            p,
            TIMEOUT_MS,
        ) {
            Ok(0) => client_allocated = true,
            Ok(s) => {
                rm_st_out = s;
                return -5;
            }
            Err(_) => return -5,
        }

        let Some(p) = param_buf.get_mut(..DEVICE_PARAMS_BYTES) else {
            return -22;
        };
        if encode_device_params(p, h_client).is_err() {
            return -22;
        }
        match client.rm_alloc(
            &mut regs,
            &mut mem,
            hal.clock(),
            staging,
            rpc_buf,
            h_client,
            h_client,
            h_device,
            CLASS_DEVICE,
            p,
            TIMEOUT_MS,
        ) {
            Ok(0) => {}
            Ok(s) => {
                rm_st_out = s;
                return -5;
            }
            Err(_) => return -5,
        }

        let Some(p) = param_buf.get_mut(..SUBDEVICE_PARAMS_BYTES) else {
            return -22;
        };
        if encode_subdevice_params(p).is_err() {
            return -22;
        }
        match client.rm_alloc(
            &mut regs,
            &mut mem,
            hal.clock(),
            staging,
            rpc_buf,
            h_client,
            h_device,
            h_subdev,
            CLASS_SUBDEVICE,
            p,
            TIMEOUT_MS,
        ) {
            Ok(0) => {}
            Ok(s) => {
                rm_st_out = s;
                return -5;
            }
            Err(_) => return -5,
        }

        let Some(p) = param_buf.get_mut(..VASPACE_PARAMS_BYTES) else {
            return -22;
        };
        if encode_vaspace_params(p).is_err() {
            return -22;
        }
        match client.rm_alloc(
            &mut regs,
            &mut mem,
            hal.clock(),
            staging,
            rpc_buf,
            h_client,
            h_device,
            h_vaspace,
            CLASS_VASPACE,
            p,
            TIMEOUT_MS,
        ) {
            Ok(0) => {}
            Ok(s) => {
                rm_st_out = s;
                return -5;
            }
            Err(_) => return -5,
        }

        let Some(p) = param_buf.get_mut(..SERVER_PDES_PARAMS_BYTES) else {
            return -22;
        };
        let root = match vas_alloc_server_pdes_v3_tracked(
            hal.bar0(),
            &mut win,
            hal.clock(),
            pool_ref,
            &mut vm.pt_tracker,
            p,
        ) {
            Ok(r) => r,
            Err(_) => return -12,
        };
        vm.vas_root = root;

        match client.rm_control(
            &mut regs,
            &mut mem,
            hal.clock(),
            staging,
            rpc_buf,
            h_client,
            h_vaspace,
            CMD_VASPACE_COPY_SERVER_RESERVED_PDES,
            p,
            TIMEOUT_MS,
        ) {
            Ok((0, _)) => {
                vm.active = 1;
                0
            }
            Ok((s, _)) => {
                rm_st_out = s;
                -5
            }
            Err(_) => -5,
        }
    })();

    if ret != 0 {
        if client_allocated {
            let _ = client.rm_free(
                &mut regs,
                &mut mem,
                hal.clock(),
                staging,
                h_client,
                0,
                h_client,
                TIMEOUT_MS,
            );
        }
        if vm.vas_root != 0 {
            let _ = win.fb_flush(hal.bar0(), hal.clock());
            let _ = win.tlb_invalidate(hal.bar0(), hal.clock(), Some(vm.vas_root));
        }
        vm.pt_tracker.free_all(pool_ref);
        vm.vas_root = 0;
        vm.active = 0;
    }
    if !out_rm_status.is_null() {
        unsafe { *out_rm_status = rm_st_out };
    }
    sync_rm_client(&hal, &client, st);
    ret
}

/// Destroys a persistent GPU VA space: frees the RM client hierarchy, flushes FB +
/// invalidates the VA space TLB, and returns all tracked page-table pages to `pool`.
///
/// # Safety
/// All pointers must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn volt_nv_linux_vm_destroy(
    ops: *const VoltLinuxHalOps,
    shared_q_cpu: *mut u8,
    shared_q_bytes: usize,
    elem_buf: *mut u8,
    elem_buf_bytes: usize,
    pool: *mut volt_nv_gsp::vram::VramPool,
    gsp_state: *mut VoltGspInitSummary,
    vm: *mut VoltVmState,
) -> i32 {
    use volt_nv_gsp::msgq::*;
    use volt_nv_gsp::vram::*;

    if ops.is_null()
        || shared_q_cpu.is_null()
        || elem_buf.is_null()
        || pool.is_null()
        || gsp_state.is_null()
        || vm.is_null()
        || elem_buf_bytes < ELEMENT_SIZE_MAX as usize
    {
        return -22;
    }

    let vm_ref = unsafe { &mut *vm };
    if vm_ref.active == 0 {
        return 0;
    }
    let hal = LinuxHal::new(unsafe { *ops });
    let shared_q = unsafe { core::slice::from_raw_parts_mut(shared_q_cpu, shared_q_bytes) };
    let staging = unsafe { core::slice::from_raw_parts_mut(elem_buf, ELEMENT_SIZE_MAX as usize) };
    let pool_ref = unsafe { &mut *pool };
    let st = unsafe { &mut *gsp_state };
    let win = Bar0VramWindow::new(true);

    let mut ret = 0i32;
    if let Ok((mut client, mut mem)) = attach_rm_client(&hal, shared_q, st) {
        let mut regs = MmioMsgqRegs(hal.bar0());
        match client.rm_free(
            &mut regs,
            &mut mem,
            hal.clock(),
            staging,
            vm_ref.h_client,
            0,
            vm_ref.h_client,
            2000,
        ) {
            Ok(0) => {}
            Ok(_) | Err(_) => ret = -5,
        }
        sync_rm_client(&hal, &client, st);
    }
    if vm_ref.vas_root != 0 {
        let _ = win.fb_flush(hal.bar0(), hal.clock());
        let _ = win.tlb_invalidate(hal.bar0(), hal.clock(), Some(vm_ref.vas_root));
    }
    if ret == 0 {
        vm_ref.pt_tracker.free_all(pool_ref);
    }
    vm_ref.vas_root = 0;
    vm_ref.active = 0;
    ret
}

/// Maps or unmaps `[gpu_va .. gpu_va + size)` (4 KiB-aligned) inside a persistent GPU VA space.
///
/// # Safety
/// `ops`, `pool`, and `vm` must be valid.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn volt_nv_linux_vm_bind(
    ops: *const VoltLinuxHalOps,
    pool: *mut volt_nv_gsp::vram::VramPool,
    vm: *mut VoltVmState,
    is_unmap: u8,
    is_sysmem: u8,
    read_only: u8,
    gpu_va: u64,
    phys_base: u64,
    size: u64,
) -> i32 {
    use volt_nv_gsp::vram::*;

    if ops.is_null()
        || pool.is_null()
        || vm.is_null()
        || size == 0
        || (size & 0xFFF) != 0
        || (gpu_va & 0xFFF) != 0
    {
        return -22;
    }
    let vm_ref = unsafe { &mut *vm };
    if vm_ref.active == 0 || vm_ref.vas_root == 0 {
        return -19; // -ENODEV
    }
    let num_pages = (size >> 12) as usize;
    let hal = LinuxHal::new(unsafe { *ops });
    let pool_ref = unsafe { &mut *pool };
    let mut win = Bar0VramWindow::new(true);

    let r = if is_unmap != 0 {
        vas_unmap_range_4k_v3(
            hal.bar0(),
            &mut win,
            hal.clock(),
            vm_ref.vas_root,
            gpu_va,
            num_pages,
        )
    } else {
        if (phys_base & 0xFFF) != 0 {
            return -22;
        }
        vas_map_range_4k_v3(
            hal.bar0(),
            &mut win,
            hal.clock(),
            pool_ref,
            &mut vm_ref.pt_tracker,
            vm_ref.vas_root,
            gpu_va,
            phys_base,
            num_pages,
            is_sysmem != 0,
            read_only != 0,
            0,
        )
    };
    match r {
        Ok(()) => 0,
        Err(Error::OutOfMemory) => -12,
        Err(Error::Misaligned) => -22,
        Err(_) => -5,
    }
}

/// Allocates and schedules a persistent Blackwell GPFIFO channel (`0xCA6F`) + engine
/// object (`0xCAB5` for `ENGINE_CE`) bound to `vm`.
///
/// # Safety
/// All non-null pointers must be valid (`ch_buf_bytes >= 64 KiB`, zeroed by caller).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn volt_nv_linux_channel_create(
    ops: *const VoltLinuxHalOps,
    shared_q_cpu: *mut u8,
    shared_q_bytes: usize,
    elem_buf: *mut u8,
    elem_buf_bytes: usize,
    rpc_scratch: *mut u8,
    rpc_scratch_bytes: usize,
    ch_buf_cpu: *mut u8,
    ch_buf_dma: u64,
    ch_buf_bytes: usize,
    ce_index: u32,
    runlist: u32,
    pool: *mut volt_nv_gsp::vram::VramPool,
    gsp_state: *mut VoltGspInitSummary,
    vm: *mut VoltVmState,
    ch_slot: u32,
    engine_type: u32,
    out_ch: *mut VoltChannelState,
    out_rm_status: *mut u32,
) -> i32 {
    use volt_nv_gsp::ce::*;
    use volt_nv_gsp::msgq::*;
    use volt_nv_gsp::vram::*;

    if ops.is_null()
        || shared_q_cpu.is_null()
        || elem_buf.is_null()
        || rpc_scratch.is_null()
        || ch_buf_cpu.is_null()
        || pool.is_null()
        || gsp_state.is_null()
        || vm.is_null()
        || out_ch.is_null()
        || elem_buf_bytes < ELEMENT_SIZE_MAX as usize
        || rpc_scratch_bytes < 8192
        || ch_buf_bytes < 64 * 1024
        || ch_slot >= 16
    {
        return -22;
    }
    if engine_type != volt_nv_hw::uapi::ENGINE_CE {
        return -95; // -EOPNOTSUPP (GR/Compute arrive in next step)
    }

    let vm_ref = unsafe { &mut *vm };
    if vm_ref.active == 0 || vm_ref.vas_root == 0 {
        return -19;
    }

    let hal = LinuxHal::new(unsafe { *ops });
    let shared_q = unsafe { core::slice::from_raw_parts_mut(shared_q_cpu, shared_q_bytes) };
    let staging = unsafe { core::slice::from_raw_parts_mut(elem_buf, ELEMENT_SIZE_MAX as usize) };
    let scratch = unsafe { core::slice::from_raw_parts_mut(rpc_scratch, 8192) };
    let (rpc_buf, param_buf) = scratch.split_at_mut(4096);
    let ch_buf = unsafe { core::slice::from_raw_parts_mut(ch_buf_cpu, 64 * 1024) };
    let pool_ref = unsafe { &mut *pool };
    let st = unsafe { &mut *gsp_state };
    let ch = unsafe { &mut *out_ch };

    let (mut client, mut mem) = match attach_rm_client(&hal, shared_q, st) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let mut regs = MmioMsgqRegs(hal.bar0());
    let mut win = Bar0VramWindow::new(true);
    const TIMEOUT_MS: u32 = 2000;

    let chid = 2u32 + ch_slot;
    let tsg = 2u32 + ch_slot;
    let base_va = PERSISTENT_CHAN_VA_BASE + (ch_slot as u64) * PERSISTENT_CHAN_VA_STRIDE;
    let gpfifo_va = base_va;
    let sema_va = base_va + 0x1000;
    let fence_pb_va = base_va + 0x2000;
    let notifier_va = base_va + 0x3000;
    let h_group = 0xCAF3_0000u32 + ch_slot;
    let h_notifier = 0xBAB2_0000u32 + ch_slot;
    let h_userd = 0xBAB3_0000u32 + ch_slot;
    let h_channel = 0xBAB4_0000u32 + ch_slot;
    let h_engine = 0xBAB5_0000u32 + ch_slot;

    *ch = VoltChannelState {
        active: 0,
        slot: ch_slot as u8,
        engine_type: engine_type as u8,
        _pad: 0,
        vm_h_client: vm_ref.h_client,
        vm_h_device: vm_ref.h_device,
        vm_h_vaspace: vm_ref.h_vaspace,
        h_group,
        h_notifier,
        h_userd,
        h_channel,
        h_engine,
        engine_class: CLASS_COPY_GB20X,
        subchannel: SUBCH_CE,
        ce_index,
        runlist,
        chid,
        tsg,
        work_submit_token: work_submit_token_gb20x(runlist, chid),
        gpfifo_entries: PERSISTENT_GPFIFO_ENTRIES,
        gp_put: 0,
        _pad2: 0,
        inst_vram: 0,
        userd_vram: 0,
        gpfifo_va,
        sema_va,
        fence_pb_va,
        notifier_va,
        next_fence: 0,
        fence_gp_entries: [0; 64],
    };
    if !out_rm_status.is_null() {
        unsafe { *out_rm_status = 0 };
    }

    let mut inst_vram = 0u64;
    let mut userd_vram = 0u64;
    let mut mapped_ctrl = false;
    let mut ch_allocated = false;
    let mut rm_st_out = 0u32;

    let ret: i32 = (|| -> i32 {
        // 1. Fault-method buffer size.
        let mut sz_buf = [0u8; 4];
        let mthd_size = match client.rm_control(
            &mut regs,
            &mut mem,
            hal.clock(),
            staging,
            rpc_buf,
            st.static_cfg.internal_client,
            st.static_cfg.internal_subdevice,
            CMD_CE_GET_FAULT_METHOD_BUFFER_SIZE,
            &mut sz_buf,
            TIMEOUT_MS,
        ) {
            Ok((0, 4)) => {
                let sz = u32::from_le_bytes(sz_buf);
                if sz == 0 || sz as usize > 32 * 1024 {
                    return -22;
                }
                sz
            }
            Ok((s, _)) => {
                rm_st_out = s;
                return -5;
            }
            Err(_) => return -5,
        };

        // 2. Allocate instance block + USERD from VramPool.
        inst_vram = match pool_ref.alloc_zeroed(hal.bar0(), &mut win, 4096, 4096) {
            Ok(p) => p,
            Err(_) => return -12,
        };
        userd_vram = match pool_ref.alloc_zeroed(hal.bar0(), &mut win, 4096, 4096) {
            Ok(p) => p,
            Err(_) => return -12,
        };
        ch.inst_vram = inst_vram;
        ch.userd_vram = userd_vram;

        // 3. Map 4 control pages (GPFIFO, fence sema, fence PB ring, notifier) into VM.
        if vas_map_range_4k_v3(
            hal.bar0(),
            &mut win,
            hal.clock(),
            pool_ref,
            &mut vm_ref.pt_tracker,
            vm_ref.vas_root,
            gpfifo_va,
            ch_buf_dma,
            4,
            true,
            false,
            0,
        )
        .is_err()
        {
            return -5;
        }
        mapped_ctrl = true;

        // 4. Allocate BLACKWELL_CHANNEL_GPFIFO_B (0xCA6F).
        let ch_cfg = ChannelAllocR620 {
            h_error_notifier: h_notifier,
            h_vaspace: vm_ref.h_vaspace,
            h_userd,
            h_phys_channel_group: h_group,
            ce_index,
            chid,
            tsg,
            gpfifo_va,
            gpfifo_entries: PERSISTENT_GPFIFO_ENTRIES,
            inst_vram,
            userd_vram,
            mthd_dma: ch_buf_dma + 0x8000,
            mthd_size: u64::from(mthd_size),
            notifier_dma: ch_buf_dma + 0x3000,
            notifier_size: 0x30,
        };
        let Some(p) = param_buf.get_mut(..CHANNEL_ALLOC_BYTES_R620) else {
            return -22;
        };
        if encode_channel_params_r620(p, &ch_cfg).is_err() {
            return -22;
        }
        match client.rm_alloc(
            &mut regs,
            &mut mem,
            hal.clock(),
            staging,
            rpc_buf,
            vm_ref.h_client,
            vm_ref.h_device,
            h_channel,
            CLASS_CHANNEL_GB20X,
            p,
            TIMEOUT_MS,
        ) {
            Ok(0) => ch_allocated = true,
            Ok(s) => {
                rm_st_out = s;
                return -5;
            }
            Err(_) => return -5,
        }

        // 5. Allocate BLACKWELL_DMA_COPY_B (0xCAB5) under channel.
        let Some(p) = param_buf.get_mut(..COPY_PARAMS_BYTES) else {
            return -22;
        };
        if encode_copy_params(p, ce_index).is_err() {
            return -22;
        }
        match client.rm_alloc(
            &mut regs,
            &mut mem,
            hal.clock(),
            staging,
            rpc_buf,
            vm_ref.h_client,
            h_channel,
            h_engine,
            CLASS_COPY_GB20X,
            p,
            TIMEOUT_MS,
        ) {
            Ok(0) => {}
            Ok(s) => {
                rm_st_out = s;
                return -5;
            }
            Err(_) => return -5,
        }

        // 6. Schedule channel once.
        let Some(p) = param_buf.get_mut(..SCHEDULE_PARAMS_BYTES) else {
            return -22;
        };
        if let Some(hdr) = p.get_mut(..3) {
            hdr.copy_from_slice(&[1, 0, 0]);
        }
        match client.rm_control(
            &mut regs,
            &mut mem,
            hal.clock(),
            staging,
            rpc_buf,
            vm_ref.h_client,
            h_channel,
            CMD_GPFIFO_SCHEDULE,
            p,
            TIMEOUT_MS,
        ) {
            Ok((0, _)) => {}
            Ok((s, _)) => {
                rm_st_out = s;
                return -5;
            }
            Err(_) => return -5,
        }

        // 7. Write work-submit-token notifier.
        if let Some(notif) = ch_buf.get_mut(0x3000..0x3030) {
            let _ =
                write_work_submit_token_notifier(notif, hal.clock().now_ns(), ch.work_submit_token);
        }
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        ch.active = 1;
        0
    })();

    if ret != 0 {
        if ch_allocated {
            let _ = client.rm_free(
                &mut regs,
                &mut mem,
                hal.clock(),
                staging,
                vm_ref.h_client,
                vm_ref.h_device,
                h_channel,
                TIMEOUT_MS,
            );
        }
        if mapped_ctrl {
            let _ = vas_unmap_range_4k_v3(
                hal.bar0(),
                &mut win,
                hal.clock(),
                vm_ref.vas_root,
                gpfifo_va,
                4,
            );
        }
        if userd_vram != 0 {
            pool_ref.free(userd_vram, 4096);
        }
        if inst_vram != 0 {
            pool_ref.free(inst_vram, 4096);
        }
        ch.active = 0;
    }
    if !out_rm_status.is_null() {
        unsafe { *out_rm_status = rm_st_out };
    }
    sync_rm_client(&hal, &client, st);
    ret
}

/// Destroys a persistent channel: drains pending fences briefly, frees `h_channel` in
/// GSP-RM, unmaps internal control pages, and frees `inst_vram` / `userd_vram`.
///
/// # Safety
/// All pointers must be valid.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn volt_nv_linux_channel_destroy(
    ops: *const VoltLinuxHalOps,
    shared_q_cpu: *mut u8,
    shared_q_bytes: usize,
    elem_buf: *mut u8,
    elem_buf_bytes: usize,
    ch_buf_cpu: *mut u8,
    ch_buf_bytes: usize,
    pool: *mut volt_nv_gsp::vram::VramPool,
    gsp_state: *mut VoltGspInitSummary,
    vm: *mut VoltVmState,
    ch: *mut VoltChannelState,
) -> i32 {
    use volt_nv_gsp::msgq::*;
    use volt_nv_gsp::vram::*;

    if ops.is_null()
        || shared_q_cpu.is_null()
        || elem_buf.is_null()
        || pool.is_null()
        || gsp_state.is_null()
        || vm.is_null()
        || ch.is_null()
        || elem_buf_bytes < ELEMENT_SIZE_MAX as usize
    {
        return -22;
    }
    let ch_ref = unsafe { &mut *ch };
    if ch_ref.active == 0 {
        return 0;
    }
    let hal = LinuxHal::new(unsafe { *ops });
    let vm_ref = unsafe { &mut *vm };

    // Wait briefly (up to 500 ms) for any in-flight work before tearing down the channel.
    if !ch_buf_cpu.is_null() && ch_buf_bytes >= 0x1008 && ch_ref.next_fence > 0 {
        let sema_ptr = unsafe { ch_buf_cpu.add(0x1000).cast::<u64>() };
        let deadline = hal.clock().now_ns().saturating_add(500_000_000);
        while hal.clock().now_ns() < deadline {
            core::sync::atomic::fence(core::sync::atomic::Ordering::Acquire);
            if unsafe { core::ptr::read_volatile(sema_ptr) } >= ch_ref.next_fence {
                break;
            }
            hal.clock().delay_us(20);
        }
    }

    let shared_q = unsafe { core::slice::from_raw_parts_mut(shared_q_cpu, shared_q_bytes) };
    let staging = unsafe { core::slice::from_raw_parts_mut(elem_buf, ELEMENT_SIZE_MAX as usize) };
    let pool_ref = unsafe { &mut *pool };
    let st = unsafe { &mut *gsp_state };
    let mut win = Bar0VramWindow::new(true);

    let mut free_ok = false;
    if let Ok((mut client, mut mem)) = attach_rm_client(&hal, shared_q, st) {
        let mut regs = MmioMsgqRegs(hal.bar0());
        if let Ok(0) = client.rm_free(
            &mut regs,
            &mut mem,
            hal.clock(),
            staging,
            ch_ref.vm_h_client,
            ch_ref.vm_h_device,
            ch_ref.h_channel,
            2000,
        ) {
            free_ok = true;
        }
        sync_rm_client(&hal, &client, st);
    }
    if vm_ref.active != 0 && vm_ref.vas_root != 0 && ch_ref.gpfifo_va != 0 {
        let _ = vas_unmap_range_4k_v3(
            hal.bar0(),
            &mut win,
            hal.clock(),
            vm_ref.vas_root,
            ch_ref.gpfifo_va,
            4,
        );
    }
    if free_ok {
        if ch_ref.userd_vram != 0 {
            pool_ref.free(ch_ref.userd_vram, 4096);
        }
        if ch_ref.inst_vram != 0 {
            pool_ref.free(ch_ref.inst_vram, 4096);
        }
    }
    ch_ref.userd_vram = 0;
    ch_ref.inst_vram = 0;
    ch_ref.active = 0;
    if free_ok { 0 } else { -5 }
}

/// Submits `num_entries` pushbuffer spans to a persistent scheduled channel, appends an
/// engine-independent `NVCA6F` host fence release (`WFI + SYS_MEMBAR + 64-bit SEM_RELEASE`),
/// updates `USERD.GPPut`, rings the BAR1 doorbell, and optionally waits for completion.
///
/// Zero GSP-RM RPCs on the submit path.
///
/// # Safety
/// All non-null pointers must be valid.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn volt_nv_linux_channel_submit(
    ops: *const VoltLinuxHalOps,
    doorbell_ring: Option<unsafe extern "C" fn(ctx: *mut c_void, token: u32)>,
    doorbell_ctx: *mut c_void,
    ch_buf_cpu: *mut u8,
    ch_buf_bytes: usize,
    ch: *mut VoltChannelState,
    entries: *const volt_nv_hw::uapi::PushbufEntry,
    num_entries: u32,
    sync: u8,
    timeout_ms: u32,
    out_fence: *mut u64,
    out_completed: *mut u64,
    out_elapsed_us: *mut u32,
) -> i32 {
    use volt_nv_gsp::ce::*;
    use volt_nv_gsp::vram::*;
    use volt_nv_hw::uapi::{PUSHBUF_FLAG_SYNC_WAIT, SUBMIT_MAX_ENTRIES};

    let Some(doorbell_ring_fn) = doorbell_ring else {
        return -22;
    };
    if ops.is_null()
        || ch_buf_cpu.is_null()
        || ch.is_null()
        || entries.is_null()
        || ch_buf_bytes < 64 * 1024
        || num_entries == 0
        || (num_entries as usize) > SUBMIT_MAX_ENTRIES
    {
        return -22;
    }
    let ch_ref = unsafe { &mut *ch };
    if ch_ref.active == 0 || ch_ref.gpfifo_entries == 0 {
        return -19;
    }
    let user_entries = unsafe { core::slice::from_raw_parts(entries, num_entries as usize) };
    for e in user_entries {
        if (e.gpu_va & 3) != 0
            || e.gpu_va >= 0x0000_0100_0000_0000
            || e.dwords == 0
            || e.dwords >= (1 << 21)
        {
            return -22;
        }
    }

    let hal = LinuxHal::new(unsafe { *ops });
    let ch_buf = unsafe { core::slice::from_raw_parts_mut(ch_buf_cpu, 64 * 1024) };
    let sema_ptr = unsafe { ch_buf_cpu.add(0x1000).cast::<u64>() };

    // Exact in-flight ring capacity check (256 GPFIFO entries, 64 fence pushbuffer slots).
    let need_gp = num_entries + 1;
    core::sync::atomic::fence(core::sync::atomic::Ordering::Acquire);
    let mut completed = unsafe { core::ptr::read_volatile(sema_ptr) };
    let in_flight = ch_ref.next_fence.saturating_sub(completed);
    let mut used_gp = 0u32;
    if in_flight < 64 {
        for f in (completed + 1)..=ch_ref.next_fence {
            used_gp += u32::from(
                ch_ref
                    .fence_gp_entries
                    .get((f as usize) & 63)
                    .copied()
                    .unwrap_or(0),
            );
        }
    } else {
        used_gp = ch_ref.gpfifo_entries;
    }
    if in_flight >= 63 || used_gp + need_gp >= ch_ref.gpfifo_entries {
        return -16; // -EBUSY (caller should wait on an earlier fence)
    }

    let fence = ch_ref.next_fence + 1;
    let slot = (fence as usize) & 63;
    let fpb_off = 0x2000 + slot * 64;
    let fpb_va = ch_ref.fence_pb_va + (slot as u64) * 64;

    let mut fpb_words = [0u32; 16];
    let Ok(fpb_dwords) = encode_host_fence_release_push(&mut fpb_words, ch_ref.sema_va, fence)
    else {
        return -22;
    };
    for (i, &w) in fpb_words
        .get(..fpb_dwords)
        .unwrap_or(&[])
        .iter()
        .enumerate()
    {
        if let Some(dst) = ch_buf.get_mut(fpb_off + i * 4..fpb_off + i * 4 + 4) {
            dst.copy_from_slice(&w.to_le_bytes());
        }
    }

    let ring_mask = ch_ref.gpfifo_entries - 1; // 256 is power of two
    let mut gp_put = ch_ref.gp_put;
    for e in user_entries {
        let gp =
            encode_gpfifo_entry_flags(e.gpu_va, e.dwords, (e.flags & PUSHBUF_FLAG_SYNC_WAIT) != 0);
        let off = ((gp_put & ring_mask) as usize) * 8;
        if let Some(dst) = ch_buf.get_mut(off..off + 8) {
            let (lo, hi) = dst.split_at_mut(4);
            lo.copy_from_slice(&gp[0].to_le_bytes());
            hi.copy_from_slice(&gp[1].to_le_bytes());
        }
        gp_put = (gp_put + 1) & ring_mask;
    }
    // Append kernel host fence release with SYNC_WAIT so PBDMA drains user entries first.
    let fgp = encode_gpfifo_entry_flags(fpb_va, fpb_dwords as u32, true);
    let foff = ((gp_put & ring_mask) as usize) * 8;
    if let Some(dst) = ch_buf.get_mut(foff..foff + 8) {
        let (lo, hi) = dst.split_at_mut(4);
        lo.copy_from_slice(&fgp[0].to_le_bytes());
        hi.copy_from_slice(&fgp[1].to_le_bytes());
    }
    gp_put = (gp_put + 1) & ring_mask;

    ch_ref.gp_put = gp_put;
    ch_ref.next_fence = fence;
    if let Some(entry) = ch_ref.fence_gp_entries.get_mut(slot) {
        *entry = need_gp as u8;
    }

    core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
    let mut win = Bar0VramWindow::new(true);
    if win
        .wr32(hal.bar0(), ch_ref.userd_vram + USERD_GP_PUT_OFFSET, gp_put)
        .is_err()
        || win.fb_flush(hal.bar0(), hal.clock()).is_err()
    {
        return -5;
    }
    core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);

    let t0 = hal.clock().now_ns();
    unsafe { doorbell_ring_fn(doorbell_ctx, ch_ref.work_submit_token) };

    let mut elapsed_us = 0u32;
    let mut ret = 0i32;
    if sync != 0 {
        let wait_ms = if timeout_ms == 0 { 5000 } else { timeout_ms };
        let deadline = t0.saturating_add(u64::from(wait_ms) * 1_000_000);
        loop {
            core::sync::atomic::fence(core::sync::atomic::Ordering::Acquire);
            completed = unsafe { core::ptr::read_volatile(sema_ptr) };
            if completed >= fence {
                break;
            }
            if hal.clock().now_ns() >= deadline {
                ret = -110; // -ETIMEDOUT
                break;
            }
            hal.clock().delay_us(5);
        }
        elapsed_us = ((hal.clock().now_ns().saturating_sub(t0)) / 1000) as u32;
    }
    if !out_fence.is_null() {
        unsafe { *out_fence = fence };
    }
    if !out_completed.is_null() {
        unsafe { *out_completed = completed };
    }
    if !out_elapsed_us.is_null() {
        unsafe { *out_elapsed_us = elapsed_us };
    }
    ret
}

/// Polls or waits until a persistent channel's hardware 64-bit fence reaches `target_fence`.
///
/// # Safety
/// All non-null pointers must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn volt_nv_linux_channel_wait(
    ops: *const VoltLinuxHalOps,
    ch_buf_cpu: *mut u8,
    ch_buf_bytes: usize,
    ch: *const VoltChannelState,
    target_fence: u64,
    timeout_ms: u32,
    out_completed: *mut u64,
    out_elapsed_us: *mut u32,
) -> i32 {
    if ops.is_null() || ch_buf_cpu.is_null() || ch.is_null() || ch_buf_bytes < 0x1008 {
        return -22;
    }
    let ch_ref = unsafe { &*ch };
    if ch_ref.active == 0 {
        return -19;
    }
    let hal = LinuxHal::new(unsafe { *ops });
    let sema_ptr = unsafe { ch_buf_cpu.add(0x1000).cast::<u64>() };
    let t0 = hal.clock().now_ns();
    let deadline = t0.saturating_add(u64::from(timeout_ms) * 1_000_000);

    let mut completed: u64;
    let mut ret = 0i32;
    loop {
        core::sync::atomic::fence(core::sync::atomic::Ordering::Acquire);
        completed = unsafe { core::ptr::read_volatile(sema_ptr) };
        if completed >= target_fence {
            break;
        }
        if timeout_ms == 0 || hal.clock().now_ns() >= deadline {
            ret = -110; // -ETIMEDOUT
            break;
        }
        hal.clock().delay_us(5);
    }
    let elapsed_us = ((hal.clock().now_ns().saturating_sub(t0)) / 1000) as u32;
    if !out_completed.is_null() {
        unsafe { *out_completed = completed };
    }
    if !out_elapsed_us.is_null() {
        unsafe { *out_elapsed_us = elapsed_us };
    }
    ret
}

#[cfg(feature = "kbuild")]
mod kbuild_panic {
    use core::panic::PanicInfo;

    unsafe extern "C" {
        fn volt_nv_kernel_panic() -> !;
    }

    #[panic_handler]
    fn panic(_info: &PanicInfo<'_>) -> ! {
        // SAFETY: Implemented in `kbuild/volt_nv_shim.c` using kernel `panic()`.
        unsafe { volt_nv_kernel_panic() }
    }
}
