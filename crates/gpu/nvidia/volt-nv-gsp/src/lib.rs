//! `#![no_std]` zero-copy NVIDIA GSP (GPU System Processor) RPC and lifecycle layer.
//!
//! Handles GSP-RM firmware boot handshakes, lock-free 4KB-page command/message queue framing,
//! and energy-efficient P-state / D3cold power state transitions.

#![no_std]

pub mod ce;
pub mod fmc;
pub mod fsp;
pub mod fw;
pub mod msgq;
pub mod payload;
pub mod queue;
pub mod radix3;
pub mod rmapi;
pub mod rpc;
pub mod sequencer;
pub mod vram;
pub mod wpr;

pub use fmc::{
    FmcBootDmaAddrs, GSP_FMC_BOOT_PARAMS_MAGIC, GspDmaTarget, GspFmcBootParams,
    program_fmc_boot_regs, reset_gsp_engine, start_fmc_and_wait_br,
};
pub use fsp::{
    FSP_COT_PACKET_SIZE, FspCmdResponse, FspCotParams, MCTP_HEADER_SINGLE_PACKET,
    MCTP_MSG_HEADER_COT, NVDM_PAYLOAD_COT_SIZE, encode_fsp_cot_packet, send_fsp_emem_packet,
    wait_fsp_secure_boot,
};
pub use fw::{FmcFirmwareSlices, GspFirmwareSlices, NvFwBootloader, find_elf_section};
pub use payload::{
    GspSystemInfo, RegistryEntry, RegistryType, RegistryValue, RmAllocHeader, RmControlHeader,
    RmFreeParams, encode_registry_table,
};
pub use queue::{GSP_MSG_ELEMENT_HEADER_SIZE, GSP_PAGE_SIZE, GspMsgElementHeader, GspRingQueue};
pub use radix3::{
    RADIX3_ENTRIES_PER_PAGE, Radix3Layout, build_radix3_contiguous, build_radix3_scatter,
};
pub use rpc::{GSP_RPC_HEADER_VERSION, GSP_RPC_SIGNATURE, GspRpcHeader, RpcFunction};
pub use sequencer::{CpuSequencerHeader, SeqCmd, execute_cpu_sequencer};
pub use wpr::{
    GB20X_FRTS_VIDMEM_OFFSET_R620, GB20X_NON_WPR_HEAP_SIZE_R620, GB20X_PMU_RESERVED_SIZE_R620,
    GB20X_VGA_WORKSPACE_SIZE, GSP_ARGUMENTS_MAGIC, GSP_FW_WPR_META_MAGIC, GSP_FW_WPR_META_REV_1,
    GSP_FW_WPR_META_REV_2, GspArgumentsCached, GspFwWprMeta, GspMsgQueueInitArgs,
    LibosMemoryRegionInitArgument, LibosRegionKind, LibosRegionLoc, MsgqTxHeaderV2,
    init_shared_queue_page_table,
};

use volt_core::{Error, Result};
use volt_hal::{Clock, MmioRegion};
use volt_nv_hw::regs::gsp;

/// Lifecycle state of the GPU System Processor (GSP).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GspState {
    #[default]
    Uninitialized,
    RiscvBooting,
    WaitingInitDone,
    Ready,
    SuspendedD3Hot,
    SuspendedD3Cold,
    Faulted,
}

/// Energy-aware GSP hardware controller operating over `volt-hal` MMIO & Clock traits.
#[derive(Debug)]
pub struct GspController {
    state: GspState,
    next_seq: u32,
}

impl Default for GspController {
    fn default() -> Self {
        Self::new()
    }
}

impl GspController {
    pub const fn new() -> Self {
        Self {
            state: GspState::Uninitialized,
            next_seq: 1,
        }
    }

    #[inline]
    pub const fn state(&self) -> GspState {
        self.state
    }

    #[inline]
    pub fn next_sequence(&mut self) -> u32 {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        seq
    }

    /// Selects the GSP RISC-V core via `NV_PRISCV_RISCV_BCR_CTRL` and waits for active status
    /// using an energy-efficient backoff loop (short spin, then CPU sleep).
    pub fn wait_riscv_active<M: MmioRegion, C: Clock>(
        &mut self,
        bar0: &M,
        clock: &C,
        timeout_us: u64,
    ) -> Result<()> {
        self.state = GspState::RiscvBooting;
        let deadline_ns = clock
            .now_ns()
            .saturating_add(timeout_us.saturating_mul(1_000));
        let mut backoff_us = 10u32;

        loop {
            let cpuctl = bar0.read32(gsp::reg(gsp::RISCV_CPUCTL))?;
            if (cpuctl & gsp::RISCV_CPUCTL_ACTIVE_STAT) != 0 {
                self.state = GspState::WaitingInitDone;
                return Ok(());
            }
            if (cpuctl & gsp::RISCV_CPUCTL_HALTED) != 0 {
                self.state = GspState::Faulted;
                return Err(Error::DeviceError(cpuctl));
            }
            if clock.now_ns() >= deadline_ns {
                self.state = GspState::Faulted;
                return Err(Error::TimedOut);
            }
            // Battery-efficient backoff: brief delay for fast hardware, sleep for slower firmware.
            if backoff_us <= 20 {
                clock.delay_us(backoff_us);
            } else {
                clock.sleep_us(backoff_us);
            }
            backoff_us = (backoff_us * 2).min(1_000);
        }
    }

    /// Sends an RPC via `cmdq` and rings the GSP BAR0 command queue doorbell (`QUEUE_HEAD_0`).
    pub fn send_rpc<M: MmioRegion>(
        &mut self,
        bar0: &M,
        cmdq: &mut GspRingQueue<'_>,
        function: RpcFunction,
        payload: &[u8],
    ) -> Result<u32> {
        let seq = self.next_sequence();
        let new_head = cmdq.push_rpc(function, seq, payload)?;
        bar0.write32(gsp::reg(gsp::QUEUE_HEAD_0), new_head)?;
        Ok(seq)
    }

    /// Polls `msgq` for an incoming GSP message or async event and updates `GspState` on `GspInitDone`.
    pub fn poll_message(
        &mut self,
        msgq: &mut GspRingQueue<'_>,
        payload_out: &mut [u8],
    ) -> Result<Option<(GspRpcHeader, usize)>> {
        let Some((hdr, len)) = msgq.pop_rpc(payload_out)? else {
            return Ok(None);
        };
        if RpcFunction::from_u32(hdr.rpc_function) == Some(RpcFunction::GspInitDone) {
            self.state = GspState::Ready;
        }
        Ok(Some((hdr, len)))
    }

    /// Marks the GSP state on runtime suspend (D3hot or D3cold).
    pub fn mark_suspended(&mut self, d3cold: bool) {
        self.state = if d3cold {
            GspState::SuspendedD3Cold
        } else {
            GspState::SuspendedD3Hot
        };
    }
}
