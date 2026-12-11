//! Zero-copy `#![no_std]` RISC-V (RV64GC+) decoder, encoder, and lifter.

#![no_std]

use volt_core::{ByteView, Result};
use volt_isa::Decoder;

/// Decoded RISC-V instruction (16-bit compressed or 32-bit standard).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RiscVInsn {
    pub pc: u64,
    pub len: u8,
    pub raw: u32,
}

/// Zero-copy RISC-V instruction decoder.
#[derive(Debug, Default, Clone, Copy)]
pub struct RiscVDecoder;

impl Decoder for RiscVDecoder {
    type Instruction = RiscVInsn;

    fn decode_one(&self, pc: u64, view: &mut ByteView<'_>) -> Result<Self::Instruction> {
        let lo = view.read_u16_le()?;
        if (lo & 0b11) != 0b11 {
            Ok(RiscVInsn {
                pc,
                len: 2,
                raw: u32::from(lo),
            })
        } else {
            let hi = view.read_u16_le()?;
            Ok(RiscVInsn {
                pc,
                len: 4,
                raw: u32::from(lo) | (u32::from(hi) << 16),
            })
        }
    }
}
