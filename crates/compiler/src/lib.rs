#![cfg_attr(not(feature = "std"), no_std)]

//! Pure-Rust SSA IR, CPU (AArch64/x86_64) & GPU (AMDGPU GFX10) compiler and JIT.

extern crate alloc;
#[cfg(test)]
extern crate std;

pub mod ir;
pub mod shader_abi;
pub mod target;

#[cfg(feature = "amdgpu")]
pub mod codegen;

#[cfg(feature = "spirv")]
pub mod spirv;

pub use target::{DecodeError, Decoder, ExecImage, ExecMemory};
#[cfg(feature = "std")]
pub use target::{
    ExecError, HostExecImage, HostExecMemory, instruction_barrier, map_code, resolve_host_symbol,
    sync_icache,
};
