//! Zero-copy `#![no_std]` NVIDIA SASS decoder, encoder, and control-code metadata.
//!
//! Targets modern 128-bit SM75+ (Turing, Ampere, Ada, Blackwell) instruction encodings
//! with explicit stall counts, yield flags, and scoreboard barriers.

#![no_std]

use volt_core::{ByteView, ByteWriter, Result};
use volt_isa::{Decoder, Encoder};

/// Target NVIDIA Streaming Multiprocessor (SM) architecture generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SmArch {
    /// Turing (SM 7.5)
    Sm75,
    /// Ampere (SM 8.0 / 8.6)
    Sm86,
    /// Ada Lovelace (SM 8.9)
    Sm89,
    /// Blackwell (SM 10.0 / 12.0)
    Sm120,
}

/// 128-bit raw NVIDIA SASS instruction word (SM75+ encoding).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SassInsn {
    pub lo: u64,
    pub hi: u64,
}

/// Zero-copy NVIDIA SASS decoder/encoder.
#[derive(Debug, Clone, Copy)]
pub struct SassCodec {
    pub arch: SmArch,
}

impl Decoder for SassCodec {
    type Instruction = SassInsn;

    fn decode_one(&self, _pc: u64, view: &mut ByteView<'_>) -> Result<Self::Instruction> {
        let lo = view.read_u64_le()?;
        let hi = view.read_u64_le()?;
        Ok(SassInsn { lo, hi })
    }
}

impl Encoder for SassCodec {
    type Instruction = SassInsn;

    fn encode_one(&self, insn: &Self::Instruction, writer: &mut ByteWriter<'_>) -> Result<()> {
        writer.write_u64_le(insn.lo)?;
        writer.write_u64_le(insn.hi)
    }
}
