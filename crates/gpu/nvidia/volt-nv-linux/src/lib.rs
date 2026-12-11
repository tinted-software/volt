//! Linux kernel module adapter (`kbuild`) for `volt-nv-kmd`.
//!
//! Bridges Linux PCI/BAR0/Clock/PM primitives (supplied by `kbuild/volt_nv_shim.c` or
//! future in-tree Rust-for-Linux `kernel` bindings) into `volt_hal::PlatformHal` so
//! `volt-nv-kmd` and `volt-nv-gsp` run unchanged inside `volt_nv.ko`.

#![no_std]

use core::ffi::c_void;
use volt_core::{Error, PowerProfile, Result};
use volt_hal::{Clock, DmaAddr, DmaAllocator, DmaBuffer, MmioRegion, PlatformHal, PowerDomain, PowerState};
use volt_nv_gsp::{GSP_FW_WPR_META_REV_1, GSP_FW_WPR_META_REV_2, GspFwWprMeta};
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
        if offset.checked_add(4).is_none_or(|end| end > self.ops.bar0_len) {
            return Err(Error::UnexpectedEof);
        }
        let f = self.ops.bar0_read32.ok_or(Error::Unsupported)?;
        // SAFETY: `ctx` and `bar0_read32` are provided by the Linux PCI shim for the mapped BAR0.
        Ok(unsafe { f(self.ops.ctx, offset) })
    }

    fn write32(&self, offset: usize, value: u32) -> Result<()> {
        if offset.checked_add(4).is_none_or(|end| end > self.ops.bar0_len) {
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

    let vram_reg_legacy = hal
        .bar0()
        .read32(mmu::NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE_LEGACY)
        .unwrap_or(0);
    let vram_reg_bw = hal
        .bar0()
        .read32(mmu::NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE_BLACKWELL)
        .unwrap_or(0);
    let gsp_cpuctl = hal
        .bar0()
        .read32(gsp::reg(gsp::RISCV_CPUCTL))
        .unwrap_or(0);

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
