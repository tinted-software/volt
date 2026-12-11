//! Zero-copy `#![no_std]` x86 / x86_64 decoder, encoder, and lifter.

#![no_std]

use volt_core::{ByteView, Error, Result};
use volt_isa::Decoder;

/// Decoded x86_64 instruction representation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct X86Insn {
    pub pc: u64,
    pub len: u8,
    pub opcode: u8,
}

/// Zero-copy x86_64 instruction decoder.
#[derive(Debug, Default, Clone, Copy)]
pub struct X86Decoder;

impl Decoder for X86Decoder {
    type Instruction = X86Insn;

    fn decode_one(&self, pc: u64, view: &mut ByteView<'_>) -> Result<Self::Instruction> {
        let opcode = view.read_u8()?;
        match opcode {
            0x90 | 0xC3 => Ok(X86Insn { pc, len: 1, opcode }),
            _ => Err(Error::Unsupported),
        }
    }
}
