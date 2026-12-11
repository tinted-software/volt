//! Core `#![no_std]` zero-copy ISA decoding and encoding abstractions.

#![no_std]

use volt_core::{ByteView, ByteWriter, Result};

/// Supported CPU and GPU instruction set architectures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Arch {
    X86_64,
    AArch64,
    RiscV64,
    /// NVIDIA SASS (Streaming ASSembler) for Turing/Ampere/Ada/Blackwell SM generations.
    NvidiaSass {
        sm_major: u8,
        sm_minor: u8,
    },
}

/// Zero-copy instruction decoder over a borrowed byte stream.
pub trait Decoder {
    type Instruction;

    /// Decodes a single instruction from `view` at virtual address `pc`.
    fn decode_one(&self, pc: u64, view: &mut ByteView<'_>) -> Result<Self::Instruction>;
}

/// Zero-copy instruction encoder into a caller-provided byte buffer.
pub trait Encoder {
    type Instruction;

    /// Encodes `insn` into `writer`.
    fn encode_one(&self, insn: &Self::Instruction, writer: &mut ByteWriter<'_>) -> Result<()>;
}
