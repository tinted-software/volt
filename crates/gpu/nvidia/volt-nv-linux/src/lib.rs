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
    FSP_COT_PACKET_SIZE, FmcBootDmaAddrs, FmcFirmwareSlices, FspCotParams, GSP_FW_WPR_META_REV_1,
    GSP_FW_WPR_META_REV_2, GspArgumentsCached, GspFirmwareSlices, GspFmcBootParams, GspFwWprMeta,
    GspMsgQueueInitArgs, NvFwBootloader, Radix3Layout, build_radix3_contiguous,
    build_radix3_scatter, encode_fsp_cot_packet, program_fmc_boot_regs, reset_gsp_engine,
    send_fsp_emem_packet, start_fmc_and_wait_br, wait_fsp_secure_boot,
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

    let cot_params = FspCotParams {
        version: 2,
        gsp_fmc_sysmem_offset: fmc_image_dma,
        frts_vidmem_offset: 0x12_0000,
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
            // Wait up to 500 ms for FSP to lift the PRI fence on NV_PGSP and start GSP-RM.
            for _ in 0..100 {
                let cpuctl = hal.bar0().read32(gsp::reg(gsp::RISCV_CPUCTL)).unwrap_or(0);
                if (cpuctl & 0xFFFF_0000) != 0xBADF_0000 {
                    res.post_gsp_cpuctl = cpuctl;
                    break;
                }
                hal.clock().sleep_us(5_000);
            }
        }
    }
    if res.post_gsp_cpuctl == 0 {
        res.post_gsp_cpuctl = hal.bar0().read32(gsp::reg(gsp::RISCV_CPUCTL)).unwrap_or(0);
    }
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

    let gsp_args = GspArgumentsCached {
        message_queue_init_arguments: GspMsgQueueInitArgs {
            shared_mem_phys_addr: cmdq_dma,
            page_table_entry_count: 64,
            cmd_queue_offset: 0,
            stat_queue_offset: 0x4_0000,
        },
        b_dmem_stack: 0,
        _pad: [0; 3],
    };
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
