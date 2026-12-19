//! `#![no_std]` backend code generation for CPU targets and NVIDIA SASS.

#![no_std]

#[cfg(any(feature = "alloc", test))]
extern crate alloc;

#[cfg(any(feature = "alloc", test))]
pub mod elf;

use volt_isa::Arch;
use volt_opt::OptLevel;

/// Code generation configuration shared by CPU JIT/AOT and GPU SASS backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CodegenConfig {
    pub target: Arch,
    pub opt_level: OptLevel,
    /// Optional register cap (e.g., max SASS registers per thread to maximize warp occupancy).
    pub max_registers: Option<u16>,
}
