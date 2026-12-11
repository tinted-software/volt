//! Zero-copy `#![no_std]` AArch64 decoder, encoder, and lifter.

#![no_std]

use volt_core::{ByteView, Result};
use volt_isa::Decoder;

/// Fixed-width 32-bit AArch64 instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Arm64Insn {
    pub pc: u64,
    pub raw: u32,
}

/// Zero-copy AArch64 instruction decoder.
#[derive(Debug, Default, Clone, Copy)]
pub struct Arm64Decoder;

impl Decoder for Arm64Decoder {
    type Instruction = Arm64Insn;

    fn decode_one(&self, pc: u64, view: &mut ByteView<'_>) -> Result<Self::Instruction> {
        let raw = view.read_u32_le()?;
        Ok(Arm64Insn { pc, raw })
    }
}
