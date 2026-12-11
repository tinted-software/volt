//! `#![no_std]` core emulation engine (QEMU replacement).
//!
//! Connects ISA decoding/lifting (`volt-isa` -> `volt-ir`) with JIT codegen (`volt-codegen`)
//! and a tickless, idle-aware vCPU execution loop.

#![no_std]

use volt_core::Result;
use volt_isa::Arch;

/// Reason a vCPU yielded control back to the VMM / scheduler.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VcpuExit {
    /// Guest executed a low-power halt/wait instruction (`HLT` / `WFI`).
    /// Host should sleep/yield instead of busy-spinning to preserve battery.
    Halted,
    /// Guest performed an MMIO read/write requiring device dispatch.
    Mmio { addr: u64, size: u8, is_write: bool },
    /// Guest triggered a system call or hypercall.
    Syscall,
    /// Clean guest shutdown.
    Shutdown,
}

/// Core vCPU execution interface.
pub trait Vcpu {
    fn arch(&self) -> Arch;
    fn run_slice(&mut self) -> Result<VcpuExit>;
}
