//! Zero-copy `#![no_std]` Hopper/Blackwell (`GB20x`) GSP FMC booter parameters and register handoff.
//!
//! Matches NVIDIA's ABI-stable 256-byte `GSP_FMC_BOOT_PARAMS` structure and
//! `NV_PRISCV_RISCV_BCR_DMACFG` / `BCR_DMAADDR_*` BootROM handoff protocol.

use volt_core::{ByteWriter, Error, Result};
use volt_hal::{Clock, MmioRegion};
use volt_nv_hw::regs::gsp;

/// `GSP_FMC_BOOT_PARAMS` magic (`"FMC "` = `0x2043_4D46`).
pub const GSP_FMC_BOOT_PARAMS_MAGIC: u32 = 0x2043_4D46;

/// Target physical memory aperture for GSP DMA (`GSP_DMA_TARGET`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum GspDmaTarget {
    LocalFb = 0,
    #[default]
    CoherentSystem = 1,
    NonCoherentSystem = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct GspFmcInitParams {
    pub regkeys: u32,
    pub reserved: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct GspAcrBootGspRmParams {
    pub target: u32,
    pub gsp_rm_desc_size: u32,
    pub gsp_rm_desc_offset: u64,
    pub wpr_carveout_offset: u64,
    pub wpr_carveout_size: u32,
    pub b_is_gsp_rm_boot: u8,
    pub b_inst_in_sys_mode: u8,
    pub b_icu_enabled: u8,
    pub b_scrub_cbc_sr: u8,
    pub flags: u32,
    pub reserved: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct GspRmParams {
    pub target: u32,
    pub reserved: u32,
    pub boot_args_offset: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct GspSpdmParams {
    pub target: u32,
    pub payload_buffer_size: u32,
    pub payload_buffer_offset: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct GspRmMemParams {
    pub flush_sysmem_addr_val_lo: u32,
    pub flush_sysmem_addr_val_hi: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct GspTdispParams {
    pub b_tdisp_enabled: u8,
    pub _pad: [u8; 7],
}

/// Exact 256-byte `GSP_FMC_BOOT_PARAMS` passed in coherent DMA memory to the Hopper/Blackwell FMC.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct GspFmcBootParams {
    pub magic: u32,
    pub size: u16,
    pub reserved0: u16,
    pub reserved1: [u64; 3],
    pub init_params: GspFmcInitParams,
    pub reserved2: [u64; 3],
    pub boot_gsp_rm_params: GspAcrBootGspRmParams,
    pub reserved3: [u64; 3],
    pub gsp_rm_params: GspRmParams,
    pub reserved4: [u64; 2],
    pub gsp_spdm_params: GspSpdmParams,
    pub reserved5: [u64; 2],
    pub gsp_rm_mem_params: GspRmMemParams,
    pub reserved6: [u64; 6],
    pub gsp_tdisp_params: GspTdispParams,
}

const _: () = assert!(core::mem::size_of::<GspFmcBootParams>() == 256);

impl GspFmcBootParams {
    pub const SIZE: usize = 256;

    /// Constructs a cold-boot `GspFmcBootParams` pointing at the coherent DMA addresses
    /// of `GspFwWprMeta` (`wpr_meta_dma`) and `LibosMemoryRegionInitArgument[]` (`boot_args_dma`).
    pub const fn new_cold_boot(wpr_meta_dma: u64, wpr_meta_size: u32, boot_args_dma: u64) -> Self {
        Self {
            magic: GSP_FMC_BOOT_PARAMS_MAGIC,
            size: Self::SIZE as u16,
            reserved0: 0,
            reserved1: [0; 3],
            init_params: GspFmcInitParams {
                regkeys: 0,
                reserved: 0,
            },
            reserved2: [0; 3],
            boot_gsp_rm_params: GspAcrBootGspRmParams {
                target: GspDmaTarget::CoherentSystem as u32,
                gsp_rm_desc_size: wpr_meta_size,
                gsp_rm_desc_offset: wpr_meta_dma,
                wpr_carveout_offset: 0,
                wpr_carveout_size: 0,
                b_is_gsp_rm_boot: 1,
                b_inst_in_sys_mode: 0,
                b_icu_enabled: 0,
                b_scrub_cbc_sr: 1,
                flags: 0,
                reserved: 0,
            },
            reserved3: [0; 3],
            gsp_rm_params: GspRmParams {
                target: GspDmaTarget::CoherentSystem as u32,
                reserved: 0,
                boot_args_offset: boot_args_dma,
            },
            reserved4: [0; 2],
            gsp_spdm_params: GspSpdmParams {
                target: 0,
                payload_buffer_size: 0,
                payload_buffer_offset: 0,
            },
            reserved5: [0; 2],
            gsp_rm_mem_params: GspRmMemParams {
                flush_sysmem_addr_val_lo: 0,
                flush_sysmem_addr_val_hi: 0,
            },
            reserved6: [0; 6],
            gsp_tdisp_params: GspTdispParams {
                b_tdisp_enabled: 0,
                _pad: [0; 7],
            },
        }
    }

    /// Writes the exact 256-byte little-endian wire image into `writer`.
    pub fn encode(&self, writer: &mut ByteWriter<'_>) -> Result<()> {
        if writer.remaining() < Self::SIZE {
            return Err(Error::BufferTooSmall);
        }
        // SAFETY: `GspFmcBootParams` is `#[repr(C)]`, 256 bytes, with no uninitialized padding.
        let bytes =
            unsafe { core::slice::from_raw_parts((self as *const Self).cast::<u8>(), Self::SIZE) };
        writer.write_bytes(bytes)
    }
}

/// DMA addresses required to launch the Hopper/Blackwell GSP RISC-V FMC via BootROM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FmcBootDmaAddrs {
    /// 256-byte aligned DMA address of the FMC monitor code (`fmc_dma + monitor_code_offset`).
    pub fmc_code_dma: u64,
    /// 256-byte aligned DMA address of the FMC monitor data (`fmc_dma + monitor_data_offset`).
    pub fmc_data_dma: u64,
    /// 256-byte aligned DMA address of the FMC manifest (`fmc_dma + manifest_offset`).
    pub manifest_dma: u64,
    /// Coherent DMA address of `GspFmcBootParams` (passed via `FALCON_MAILBOX0/1`).
    pub boot_params_dma: u64,
}

/// Resets the Hopper/Blackwell GSP engine via `NV_PGSP_FALCON_ENGINE` (matching `kgspResetHw_GH100`).
pub fn reset_gsp_engine<M: MmioRegion, C: Clock>(
    bar0: &M,
    clock: &C,
    timeout_us: u64,
) -> Result<()> {
    let eng_reg = gsp::reg(gsp::FALCON_ENGINE);

    // Assert reset and wait for FSM status == ASSERTED.
    let cur = bar0.read32(eng_reg)?;
    bar0.write32(eng_reg, (cur & !1) | gsp::FALCON_ENGINE_RESET_ASSERT)?;
    wait_reset_status(
        bar0,
        clock,
        eng_reg,
        gsp::FALCON_ENGINE_RESET_STATUS_ASSERTED,
        timeout_us,
    )?;

    // Deassert reset and wait for FSM status == DEASSERTED.
    let cur = bar0.read32(eng_reg)?;
    bar0.write32(eng_reg, (cur & !1) | gsp::FALCON_ENGINE_RESET_DEASSERT)?;
    wait_reset_status(
        bar0,
        clock,
        eng_reg,
        gsp::FALCON_ENGINE_RESET_STATUS_DEASSERTED,
        timeout_us,
    )
}

fn wait_reset_status<M: MmioRegion, C: Clock>(
    bar0: &M,
    clock: &C,
    eng_reg: usize,
    expected: u32,
    timeout_us: u64,
) -> Result<()> {
    let deadline = clock
        .now_ns()
        .saturating_add(timeout_us.saturating_mul(1_000));
    loop {
        let status = bar0.read32(eng_reg)? & gsp::FALCON_ENGINE_RESET_STATUS_MASK;
        if status == expected {
            return Ok(());
        }
        if clock.now_ns() >= deadline {
            return Err(Error::TimedOut);
        }
        clock.delay_us(5);
    }
}

/// Programs Hopper/Blackwell `FALCON_MAILBOX0/1` and `NV_PRISCV_RISCV_BCR_*` DMA registers
/// for FMC BootROM handoff (matching `_kgspBootstrapGspFmc_GH100`).
///
/// `fmc_code_dma`, `fmc_data_dma`, and `manifest_dma` must be 256-byte aligned.
pub fn program_fmc_boot_regs<M: MmioRegion>(bar0: &M, addrs: &FmcBootDmaAddrs) -> Result<()> {
    if (addrs.fmc_code_dma & 0xFF) != 0
        || (addrs.fmc_data_dma & 0xFF) != 0
        || (addrs.manifest_dma & 0xFF) != 0
    {
        return Err(Error::Misaligned);
    }

    // Pass `GspFmcBootParams` physical DMA address via FALCON_MAILBOX0 (lo) & MAILBOX1 (hi).
    bar0.write32(gsp::reg(gsp::FALCON_MAILBOX0), addrs.boot_params_dma as u32)?;
    bar0.write32(
        gsp::reg(gsp::FALCON_MAILBOX1),
        (addrs.boot_params_dma >> 32) as u32,
    )?;

    write_bcr_addr(
        bar0,
        gsp::RISCV_BCR_DMAADDR_FMCCODE_LO,
        gsp::RISCV_BCR_DMAADDR_FMCCODE_HI,
        addrs.fmc_code_dma,
    )?;
    write_bcr_addr(
        bar0,
        gsp::RISCV_BCR_DMAADDR_FMCDATA_LO,
        gsp::RISCV_BCR_DMAADDR_FMCDATA_HI,
        addrs.fmc_data_dma,
    )?;
    write_bcr_addr(
        bar0,
        gsp::RISCV_BCR_DMAADDR_PKCPARAM_LO,
        gsp::RISCV_BCR_DMAADDR_PKCPARAM_HI,
        addrs.manifest_dma,
    )?;

    // Configure BootROM DMA target = coherent sysmem + lock.
    bar0.write32(
        gsp::reg(gsp::RISCV_BCR_DMACFG),
        gsp::RISCV_BCR_DMACFG_TARGET_COHERENT_SYSMEM | gsp::RISCV_BCR_DMACFG_LOCK,
    )?;

    // Select RISC-V core and mark BootROM config valid.
    bar0.write32(
        gsp::reg(gsp::RISCV_BCR_CTRL),
        gsp::RISCV_BCR_CTRL_CORE_SELECT_RISCV | gsp::RISCV_BCR_CTRL_VALID,
    )?;

    Ok(())
}

/// Starts the GSP RISC-V BootROM (`RISCV_CPUCTL_STARTCPU`) and polls `RISCV_BR_RETCODE`
/// with energy-efficient backoff until BootROM passes or times out.
pub fn start_fmc_and_wait_br<M: MmioRegion, C: Clock>(
    bar0: &M,
    clock: &C,
    timeout_us: u64,
) -> Result<u32> {
    bar0.write32(gsp::reg(gsp::RISCV_CPUCTL), gsp::RISCV_CPUCTL_STARTCPU)?;

    let deadline = clock
        .now_ns()
        .saturating_add(timeout_us.saturating_mul(1_000));
    let mut backoff_us = 20u32;

    loop {
        let retcode = bar0.read32(gsp::reg(gsp::RISCV_BR_RETCODE))?;
        let result = retcode & gsp::RISCV_BR_RETCODE_RESULT_MASK;
        if result == gsp::RISCV_BR_RETCODE_RESULT_PASS {
            return Ok(retcode);
        }
        if result != 0 {
            return Err(Error::DeviceError(retcode));
        }
        if clock.now_ns() >= deadline {
            return Err(Error::TimedOut);
        }
        if backoff_us <= 40 {
            clock.delay_us(backoff_us);
        } else {
            clock.sleep_us(backoff_us);
        }
        backoff_us = (backoff_us * 2).min(1_000);
    }
}

#[inline]
fn write_bcr_addr<M: MmioRegion>(
    bar0: &M,
    lo_off: usize,
    hi_off: usize,
    dma_addr: u64,
) -> Result<()> {
    let shifted = dma_addr >> 8;
    bar0.write32(gsp::reg(lo_off), shifted as u32)?;
    bar0.write32(gsp::reg(hi_off), (shifted >> 32) as u32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use volt_core::ByteView;

    #[test]
    fn fmc_boot_params_size_and_encode() -> Result<()> {
        let params = GspFmcBootParams::new_cold_boot(0x1_0000_0000, 224, 0x2_0000_0000);
        let mut buf = [0u8; GspFmcBootParams::SIZE];
        let mut w = ByteWriter::new(&mut buf);
        params.encode(&mut w)?;
        assert_eq!(w.written(), 256);
        let mut v = ByteView::new(&buf);
        assert_eq!(v.read_u32_le()?, GSP_FMC_BOOT_PARAMS_MAGIC);
        assert_eq!(v.read_u16_le()?, 256);
        Ok(())
    }
}
