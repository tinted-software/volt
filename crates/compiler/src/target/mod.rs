//! Volt native code generation, encoding, linking, disassembly, and JIT execution.

#[cfg(feature = "aarch64")]
pub mod aarch64;

#[cfg(feature = "x86_64")]
pub mod x86_64;

pub mod exec;
pub mod regalloc;

#[cfg(feature = "std")]
pub use exec::{
    ExecError, HostExecImage, HostExecMemory, instruction_barrier, map_code, resolve_host_symbol,
    sync_icache,
};
pub use exec::{ExecImage, ExecMemory};

#[cfg(feature = "std")]
pub mod native;

#[cfg(all(
    test,
    feature = "std",
    feature = "x86_64",
    target_arch = "x86_64",
    target_os = "linux"
))]
mod x86_64_tests;

use core::fmt::Debug;

/// Failure to decode a guest instruction.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DecodeError<W> {
    /// Original instruction bits, useful for diagnostics and guest exceptions.
    pub word: W,
}

/// Architecture-specific decoder. `W` is the instruction word representation;
/// variable-length ISAs can use a byte slice in their own decoder implementation.
pub trait Decoder {
    /// Encoded instruction word.
    type Word: Copy + Debug;
    /// Decoded architecture-specific instruction.
    type Instruction: Debug;

    /// Decode one instruction or reject the encoding.
    fn decode(&self, word: Self::Word) -> Result<Self::Instruction, DecodeError<Self::Word>>;
}
