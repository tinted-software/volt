//! Zero-copy x86_64 instruction encoder.

use volt_core::{ByteWriter, Error, Result};
use volt_isa::Encoder;

use crate::insn::X86Op;
use crate::reg::{FloatWidth, Gpr, Mem, OpSize, SseAluOp};

/// Zero-copy x86_64 instruction encoder implementing [`volt_isa::Encoder`].
#[derive(Debug, Default, Clone, Copy)]
pub struct X86Encoder;

impl Encoder for X86Encoder {
    type Instruction = X86Op;

    #[inline]
    fn encode_one(&self, insn: &Self::Instruction, writer: &mut ByteWriter<'_>) -> Result<()> {
        encode_op(*insn, writer).map(|_| ())
    }
}

/// Encodes `op` into `writer` and returns the number of bytes written.
#[inline]
pub fn encode_op(op: X86Op, writer: &mut ByteWriter<'_>) -> Result<usize> {
    encode_op_with_reloc_offset(op, writer).map(|(len, _)| len)
}

/// Encodes `op` into `writer`, returning `(bytes_written, reloc_offset)`.
///
/// `reloc_offset` is the byte offset (relative to the start of this encoded
/// instruction) of the 4-byte `rel32` / `disp32` field for `JmpRel32`,
/// `JccRel32`, `CallRel32`, and any instruction using [`Mem::RipRel`].
pub fn encode_op_with_reloc_offset(
    op: X86Op,
    writer: &mut ByteWriter<'_>,
) -> Result<(usize, Option<usize>)> {
    let start = writer.written();
    let reloc = match op {
        // ---------------------------------------------------------------------
        // Moves
        // ---------------------------------------------------------------------
        X86Op::MovRR { size, dst, src } => {
            if size == OpSize::B16 {
                writer.write_u8(0x66)?;
            }
            emit_rex(
                writer,
                Rex {
                    force: size == OpSize::B8 && (dst.needs_byte_rex() || src.needs_byte_rex()),
                    w: size == OpSize::B64,
                    r: src.needs_rex(),
                    x: false,
                    b: dst.needs_rex(),
                },
            )?;
            let opcode = if size == OpSize::B8 { 0x88 } else { 0x89 };
            writer.write_bytes(&[opcode, modrm_rr(src.low3(), dst.low3())])?;
            None
        }

        X86Op::MovRI32 { size, dst, imm } => {
            match size {
                OpSize::B8 => {
                    emit_rex(
                        writer,
                        Rex {
                            force: dst.needs_byte_rex(),
                            b: dst.needs_rex(),
                            ..Rex::ZERO
                        },
                    )?;
                    writer.write_bytes(&[0xB0 + dst.low3(), imm as i8 as u8])?;
                }
                OpSize::B16 => {
                    writer.write_u8(0x66)?;
                    emit_rex(
                        writer,
                        Rex {
                            b: dst.needs_rex(),
                            ..Rex::ZERO
                        },
                    )?;
                    writer.write_u8(0xB8 + dst.low3())?;
                    writer.write_u16_le(imm as u16)?;
                }
                OpSize::B32 => {
                    emit_rex(
                        writer,
                        Rex {
                            b: dst.needs_rex(),
                            ..Rex::ZERO
                        },
                    )?;
                    writer.write_u8(0xB8 + dst.low3())?;
                    writer.write_i32_le(imm)?;
                }
                OpSize::B64 => {
                    emit_rex(
                        writer,
                        Rex {
                            w: true,
                            b: dst.needs_rex(),
                            ..Rex::ZERO
                        },
                    )?;
                    writer.write_bytes(&[0xC7, modrm_rr(0, dst.low3())])?;
                    writer.write_i32_le(imm)?;
                }
            }
            None
        }

        X86Op::MovRI64 { dst, imm } => {
            emit_rex(
                writer,
                Rex {
                    w: true,
                    b: dst.needs_rex(),
                    ..Rex::ZERO
                },
            )?;
            writer.write_u8(0xB8 + dst.low3())?;
            writer.write_u64_le(imm)?;
            None
        }

        X86Op::MovRM { size, dst, mem } => {
            let m = MemEncoding::from_mem(mem)?;
            if size == OpSize::B16 {
                writer.write_u8(0x66)?;
            }
            emit_rex(
                writer,
                Rex {
                    force: size == OpSize::B8 && dst.needs_byte_rex(),
                    w: size == OpSize::B64,
                    r: dst.needs_rex(),
                    x: m.rex_x,
                    b: m.rex_b,
                },
            )?;
            writer.write_u8(if size == OpSize::B8 { 0x8A } else { 0x8B })?;
            emit_mem_modrm(dst.low3(), m, start, writer)?
        }

        X86Op::MovMR { size, mem, src } => {
            let m = MemEncoding::from_mem(mem)?;
            if size == OpSize::B16 {
                writer.write_u8(0x66)?;
            }
            emit_rex(
                writer,
                Rex {
                    force: size == OpSize::B8 && src.needs_byte_rex(),
                    w: size == OpSize::B64,
                    r: src.needs_rex(),
                    x: m.rex_x,
                    b: m.rex_b,
                },
            )?;
            writer.write_u8(if size == OpSize::B8 { 0x88 } else { 0x89 })?;
            emit_mem_modrm(src.low3(), m, start, writer)?
        }

        X86Op::MovMI32 { size, mem, imm } => {
            let m = MemEncoding::from_mem(mem)?;
            if size == OpSize::B16 {
                writer.write_u8(0x66)?;
            }
            emit_rex(
                writer,
                Rex {
                    w: size == OpSize::B64,
                    x: m.rex_x,
                    b: m.rex_b,
                    ..Rex::ZERO
                },
            )?;
            writer.write_u8(if size == OpSize::B8 { 0xC6 } else { 0xC7 })?;
            let reloc = emit_mem_modrm(0, m, start, writer)?;
            match size {
                OpSize::B8 => writer.write_u8(imm as i8 as u8)?,
                OpSize::B16 => writer.write_u16_le(imm as u16)?,
                OpSize::B32 | OpSize::B64 => writer.write_i32_le(imm)?,
            }
            reloc
        }

        X86Op::MovzxRR {
            dst_size,
            src_size,
            dst,
            src,
        } => {
            let op2 = movzx_op2(src_size, dst_size)?;
            if dst_size == OpSize::B16 {
                writer.write_u8(0x66)?;
            }
            emit_rex(
                writer,
                Rex {
                    force: src_size == OpSize::B8 && src.needs_byte_rex(),
                    w: dst_size == OpSize::B64,
                    r: dst.needs_rex(),
                    x: false,
                    b: src.needs_rex(),
                },
            )?;
            writer.write_bytes(&[0x0F, op2, modrm_rr(dst.low3(), src.low3())])?;
            None
        }

        X86Op::MovzxRM {
            dst_size,
            src_size,
            dst,
            mem,
        } => {
            let op2 = movzx_op2(src_size, dst_size)?;
            let m = MemEncoding::from_mem(mem)?;
            if dst_size == OpSize::B16 {
                writer.write_u8(0x66)?;
            }
            emit_rex(
                writer,
                Rex {
                    w: dst_size == OpSize::B64,
                    r: dst.needs_rex(),
                    x: m.rex_x,
                    b: m.rex_b,
                    ..Rex::ZERO
                },
            )?;
            writer.write_bytes(&[0x0F, op2])?;
            emit_mem_modrm(dst.low3(), m, start, writer)?
        }

        X86Op::MovsxRR {
            dst_size,
            src_size,
            dst,
            src,
        } => {
            let kind = movsx_kind(src_size, dst_size)?;
            match kind {
                MovsxKind::TwoByte(op2) => {
                    if dst_size == OpSize::B16 {
                        writer.write_u8(0x66)?;
                    }
                    emit_rex(
                        writer,
                        Rex {
                            force: src_size == OpSize::B8 && src.needs_byte_rex(),
                            w: dst_size == OpSize::B64,
                            r: dst.needs_rex(),
                            x: false,
                            b: src.needs_rex(),
                        },
                    )?;
                    writer.write_bytes(&[0x0F, op2, modrm_rr(dst.low3(), src.low3())])?;
                }
                MovsxKind::Movsxd => {
                    emit_rex(
                        writer,
                        Rex {
                            w: true,
                            r: dst.needs_rex(),
                            x: false,
                            b: src.needs_rex(),
                            ..Rex::ZERO
                        },
                    )?;
                    writer.write_bytes(&[0x63, modrm_rr(dst.low3(), src.low3())])?;
                }
            }
            None
        }

        X86Op::MovsxRM {
            dst_size,
            src_size,
            dst,
            mem,
        } => {
            let kind = movsx_kind(src_size, dst_size)?;
            let m = MemEncoding::from_mem(mem)?;
            match kind {
                MovsxKind::TwoByte(op2) => {
                    if dst_size == OpSize::B16 {
                        writer.write_u8(0x66)?;
                    }
                    emit_rex(
                        writer,
                        Rex {
                            w: dst_size == OpSize::B64,
                            r: dst.needs_rex(),
                            x: m.rex_x,
                            b: m.rex_b,
                            ..Rex::ZERO
                        },
                    )?;
                    writer.write_bytes(&[0x0F, op2])?;
                    emit_mem_modrm(dst.low3(), m, start, writer)?
                }
                MovsxKind::Movsxd => {
                    emit_rex(
                        writer,
                        Rex {
                            w: true,
                            r: dst.needs_rex(),
                            x: m.rex_x,
                            b: m.rex_b,
                            ..Rex::ZERO
                        },
                    )?;
                    writer.write_u8(0x63)?;
                    emit_mem_modrm(dst.low3(), m, start, writer)?
                }
            }
        }

        X86Op::Lea { size, dst, mem } => {
            if !matches!(size, OpSize::B32 | OpSize::B64) {
                return Err(Error::InvalidEncoding);
            }
            let m = MemEncoding::from_mem(mem)?;
            emit_rex(
                writer,
                Rex {
                    w: size == OpSize::B64,
                    r: dst.needs_rex(),
                    x: m.rex_x,
                    b: m.rex_b,
                    ..Rex::ZERO
                },
            )?;
            writer.write_u8(0x8D)?;
            emit_mem_modrm(dst.low3(), m, start, writer)?
        }

        X86Op::Cmovcc { cc, size, dst, src } => {
            if size == OpSize::B8 {
                return Err(Error::InvalidEncoding);
            }
            if size == OpSize::B16 {
                writer.write_u8(0x66)?;
            }
            emit_rex(
                writer,
                Rex {
                    w: size == OpSize::B64,
                    r: dst.needs_rex(),
                    b: src.needs_rex(),
                    ..Rex::ZERO
                },
            )?;
            writer.write_bytes(&[0x0F, 0x40 + cc.code(), modrm_rr(dst.low3(), src.low3())])?;
            None
        }

        X86Op::Setcc { cc, dst } => {
            emit_rex(
                writer,
                Rex {
                    force: dst.needs_byte_rex(),
                    b: dst.needs_rex(),
                    ..Rex::ZERO
                },
            )?;
            writer.write_bytes(&[0x0F, 0x90 + cc.code(), modrm_rr(0, dst.low3())])?;
            None
        }

        X86Op::PushR(reg) => {
            emit_rex(
                writer,
                Rex {
                    b: reg.needs_rex(),
                    ..Rex::ZERO
                },
            )?;
            writer.write_u8(0x50 + reg.low3())?;
            None
        }

        X86Op::PopR(reg) => {
            emit_rex(
                writer,
                Rex {
                    b: reg.needs_rex(),
                    ..Rex::ZERO
                },
            )?;
            writer.write_u8(0x58 + reg.low3())?;
            None
        }

        // ---------------------------------------------------------------------
        // Integer ALU
        // ---------------------------------------------------------------------
        X86Op::AluRR { op, size, dst, src } => {
            if size == OpSize::B16 {
                writer.write_u8(0x66)?;
            }
            emit_rex(
                writer,
                Rex {
                    force: size == OpSize::B8 && (dst.needs_byte_rex() || src.needs_byte_rex()),
                    w: size == OpSize::B64,
                    r: src.needs_rex(),
                    x: false,
                    b: dst.needs_rex(),
                },
            )?;
            let opcode = op.ext() * 8 + if size == OpSize::B8 { 0 } else { 1 };
            writer.write_bytes(&[opcode, modrm_rr(src.low3(), dst.low3())])?;
            None
        }

        X86Op::AluRI { op, size, dst, imm } => {
            if size == OpSize::B16 {
                writer.write_u8(0x66)?;
            }
            emit_rex(
                writer,
                Rex {
                    force: size == OpSize::B8 && dst.needs_byte_rex(),
                    w: size == OpSize::B64,
                    b: dst.needs_rex(),
                    ..Rex::ZERO
                },
            )?;
            let modrm = modrm_rr(op.ext(), dst.low3());
            match size {
                OpSize::B8 => {
                    writer.write_bytes(&[0x80, modrm, imm as i8 as u8])?;
                }
                OpSize::B16 => {
                    if fits_i8(imm) {
                        writer.write_bytes(&[0x83, modrm, imm as i8 as u8])?;
                    } else {
                        writer.write_bytes(&[0x81, modrm])?;
                        writer.write_u16_le(imm as u16)?;
                    }
                }
                OpSize::B32 | OpSize::B64 => {
                    if fits_i8(imm) {
                        writer.write_bytes(&[0x83, modrm, imm as i8 as u8])?;
                    } else {
                        writer.write_bytes(&[0x81, modrm])?;
                        writer.write_i32_le(imm)?;
                    }
                }
            }
            None
        }

        X86Op::TestRR { size, lhs, rhs } => {
            if size == OpSize::B16 {
                writer.write_u8(0x66)?;
            }
            emit_rex(
                writer,
                Rex {
                    force: size == OpSize::B8 && (lhs.needs_byte_rex() || rhs.needs_byte_rex()),
                    w: size == OpSize::B64,
                    r: rhs.needs_rex(),
                    x: false,
                    b: lhs.needs_rex(),
                },
            )?;
            let opcode = if size == OpSize::B8 { 0x84 } else { 0x85 };
            writer.write_bytes(&[opcode, modrm_rr(rhs.low3(), lhs.low3())])?;
            None
        }

        X86Op::Not { size, dst } => {
            encode_grp3_r(writer, size, 2, dst)?;
            None
        }

        X86Op::Neg { size, dst } => {
            encode_grp3_r(writer, size, 3, dst)?;
            None
        }

        X86Op::Div { size, divisor } => {
            encode_grp3_r(writer, size, 6, divisor)?;
            None
        }

        X86Op::Idiv { size, divisor } => {
            encode_grp3_r(writer, size, 7, divisor)?;
            None
        }

        X86Op::ImulRR { size, dst, src } => {
            if size == OpSize::B8 {
                return Err(Error::InvalidEncoding);
            }
            if size == OpSize::B16 {
                writer.write_u8(0x66)?;
            }
            emit_rex(
                writer,
                Rex {
                    w: size == OpSize::B64,
                    r: dst.needs_rex(),
                    b: src.needs_rex(),
                    ..Rex::ZERO
                },
            )?;
            writer.write_bytes(&[0x0F, 0xAF, modrm_rr(dst.low3(), src.low3())])?;
            None
        }

        X86Op::ImulRRI {
            size,
            dst,
            src,
            imm,
        } => {
            if size == OpSize::B8 {
                return Err(Error::InvalidEncoding);
            }
            if size == OpSize::B16 {
                writer.write_u8(0x66)?;
            }
            emit_rex(
                writer,
                Rex {
                    w: size == OpSize::B64,
                    r: dst.needs_rex(),
                    b: src.needs_rex(),
                    ..Rex::ZERO
                },
            )?;
            let modrm = modrm_rr(dst.low3(), src.low3());
            if fits_i8(imm) {
                writer.write_bytes(&[0x6B, modrm, imm as i8 as u8])?;
            } else {
                writer.write_bytes(&[0x69, modrm])?;
                if size == OpSize::B16 {
                    writer.write_u16_le(imm as u16)?;
                } else {
                    writer.write_i32_le(imm)?;
                }
            }
            None
        }

        X86Op::Cdq => {
            writer.write_u8(0x99)?;
            None
        }

        X86Op::Cqo => {
            writer.write_bytes(&[0x48, 0x99])?;
            None
        }

        X86Op::ShiftCl { op, size, dst } => {
            if size == OpSize::B16 {
                writer.write_u8(0x66)?;
            }
            emit_rex(
                writer,
                Rex {
                    force: size == OpSize::B8 && dst.needs_byte_rex(),
                    w: size == OpSize::B64,
                    b: dst.needs_rex(),
                    ..Rex::ZERO
                },
            )?;
            let opcode = if size == OpSize::B8 { 0xD2 } else { 0xD3 };
            writer.write_bytes(&[opcode, modrm_rr(op.ext(), dst.low3())])?;
            None
        }

        X86Op::ShiftImm { op, size, dst, imm } => {
            if size == OpSize::B16 {
                writer.write_u8(0x66)?;
            }
            emit_rex(
                writer,
                Rex {
                    force: size == OpSize::B8 && dst.needs_byte_rex(),
                    w: size == OpSize::B64,
                    b: dst.needs_rex(),
                    ..Rex::ZERO
                },
            )?;
            let modrm = modrm_rr(op.ext(), dst.low3());
            if imm == 1 {
                let opcode = if size == OpSize::B8 { 0xD0 } else { 0xD1 };
                writer.write_bytes(&[opcode, modrm])?;
            } else {
                let opcode = if size == OpSize::B8 { 0xC0 } else { 0xC1 };
                writer.write_bytes(&[opcode, modrm, imm])?;
            }
            None
        }

        // ---------------------------------------------------------------------
        // Control Flow
        // ---------------------------------------------------------------------
        X86Op::JmpRel32(disp) => {
            writer.write_u8(0xE9)?;
            let reloc = writer.written() - start;
            writer.write_i32_le(disp)?;
            Some(reloc)
        }

        X86Op::JccRel32 { cc, disp } => {
            writer.write_bytes(&[0x0F, 0x80 + cc.code()])?;
            let reloc = writer.written() - start;
            writer.write_i32_le(disp)?;
            Some(reloc)
        }

        X86Op::CallRel32(disp) => {
            writer.write_u8(0xE8)?;
            let reloc = writer.written() - start;
            writer.write_i32_le(disp)?;
            Some(reloc)
        }

        X86Op::CallR(reg) => {
            emit_rex(
                writer,
                Rex {
                    b: reg.needs_rex(),
                    ..Rex::ZERO
                },
            )?;
            writer.write_bytes(&[0xFF, modrm_rr(2, reg.low3())])?;
            None
        }

        X86Op::JmpR(reg) => {
            emit_rex(
                writer,
                Rex {
                    b: reg.needs_rex(),
                    ..Rex::ZERO
                },
            )?;
            writer.write_bytes(&[0xFF, modrm_rr(4, reg.low3())])?;
            None
        }

        X86Op::Ret => {
            writer.write_u8(0xC3)?;
            None
        }

        X86Op::Nop => {
            writer.write_u8(0x90)?;
            None
        }

        X86Op::Ud2 => {
            writer.write_bytes(&[0x0F, 0x0B])?;
            None
        }

        X86Op::Int3 => {
            writer.write_u8(0xCC)?;
            None
        }

        // ---------------------------------------------------------------------
        // Scalar SSE2
        // ---------------------------------------------------------------------
        X86Op::MovSseRR { width, dst, src } => {
            writer.write_u8(sse_scalar_prefix(width))?;
            emit_rex(
                writer,
                Rex {
                    r: dst.needs_rex(),
                    b: src.needs_rex(),
                    ..Rex::ZERO
                },
            )?;
            writer.write_bytes(&[0x0F, 0x10, modrm_rr(dst.low3(), src.low3())])?;
            None
        }

        X86Op::MovSseRM { width, dst, mem } => {
            let m = MemEncoding::from_mem(mem)?;
            writer.write_u8(sse_scalar_prefix(width))?;
            emit_rex(
                writer,
                Rex {
                    r: dst.needs_rex(),
                    x: m.rex_x,
                    b: m.rex_b,
                    ..Rex::ZERO
                },
            )?;
            writer.write_bytes(&[0x0F, 0x10])?;
            emit_mem_modrm(dst.low3(), m, start, writer)?
        }

        X86Op::MovSseMR { width, mem, src } => {
            let m = MemEncoding::from_mem(mem)?;
            writer.write_u8(sse_scalar_prefix(width))?;
            emit_rex(
                writer,
                Rex {
                    r: src.needs_rex(),
                    x: m.rex_x,
                    b: m.rex_b,
                    ..Rex::ZERO
                },
            )?;
            writer.write_bytes(&[0x0F, 0x11])?;
            emit_mem_modrm(src.low3(), m, start, writer)?
        }

        X86Op::MovGprToXmm { size, dst, src } => {
            if !matches!(size, OpSize::B32 | OpSize::B64) {
                return Err(Error::InvalidEncoding);
            }
            writer.write_u8(0x66)?;
            emit_rex(
                writer,
                Rex {
                    w: size == OpSize::B64,
                    r: dst.needs_rex(),
                    b: src.needs_rex(),
                    ..Rex::ZERO
                },
            )?;
            writer.write_bytes(&[0x0F, 0x6E, modrm_rr(dst.low3(), src.low3())])?;
            None
        }

        X86Op::MovXmmToGpr { size, dst, src } => {
            if !matches!(size, OpSize::B32 | OpSize::B64) {
                return Err(Error::InvalidEncoding);
            }
            writer.write_u8(0x66)?;
            emit_rex(
                writer,
                Rex {
                    w: size == OpSize::B64,
                    r: src.needs_rex(),
                    b: dst.needs_rex(),
                    ..Rex::ZERO
                },
            )?;
            writer.write_bytes(&[0x0F, 0x7E, modrm_rr(src.low3(), dst.low3())])?;
            None
        }

        X86Op::SseAluRR {
            op,
            width,
            dst,
            src,
        } => {
            let op2 = match op {
                SseAluOp::Add => 0x58,
                SseAluOp::Mul => 0x59,
                SseAluOp::Sub => 0x5C,
                SseAluOp::Div => 0x5E,
            };
            writer.write_u8(sse_scalar_prefix(width))?;
            emit_rex(
                writer,
                Rex {
                    r: dst.needs_rex(),
                    b: src.needs_rex(),
                    ..Rex::ZERO
                },
            )?;
            writer.write_bytes(&[0x0F, op2, modrm_rr(dst.low3(), src.low3())])?;
            None
        }

        X86Op::Ucomis { width, lhs, rhs } => {
            if width == FloatWidth::F64 {
                writer.write_u8(0x66)?;
            }
            emit_rex(
                writer,
                Rex {
                    r: lhs.needs_rex(),
                    b: rhs.needs_rex(),
                    ..Rex::ZERO
                },
            )?;
            writer.write_bytes(&[0x0F, 0x2E, modrm_rr(lhs.low3(), rhs.low3())])?;
            None
        }

        X86Op::Cvtsi2s {
            width,
            src_size,
            dst,
            src,
        } => {
            if !matches!(src_size, OpSize::B32 | OpSize::B64) {
                return Err(Error::InvalidEncoding);
            }
            writer.write_u8(sse_scalar_prefix(width))?;
            emit_rex(
                writer,
                Rex {
                    w: src_size == OpSize::B64,
                    r: dst.needs_rex(),
                    b: src.needs_rex(),
                    ..Rex::ZERO
                },
            )?;
            writer.write_bytes(&[0x0F, 0x2A, modrm_rr(dst.low3(), src.low3())])?;
            None
        }

        X86Op::Cvtts2si {
            width,
            dst_size,
            dst,
            src,
        } => {
            if !matches!(dst_size, OpSize::B32 | OpSize::B64) {
                return Err(Error::InvalidEncoding);
            }
            writer.write_u8(sse_scalar_prefix(width))?;
            emit_rex(
                writer,
                Rex {
                    w: dst_size == OpSize::B64,
                    r: dst.needs_rex(),
                    b: src.needs_rex(),
                    ..Rex::ZERO
                },
            )?;
            writer.write_bytes(&[0x0F, 0x2C, modrm_rr(dst.low3(), src.low3())])?;
            None
        }

        X86Op::Cvtss2sd { dst, src } => {
            writer.write_u8(0xF3)?;
            emit_rex(
                writer,
                Rex {
                    r: dst.needs_rex(),
                    b: src.needs_rex(),
                    ..Rex::ZERO
                },
            )?;
            writer.write_bytes(&[0x0F, 0x5A, modrm_rr(dst.low3(), src.low3())])?;
            None
        }

        X86Op::Cvtsd2ss { dst, src } => {
            writer.write_u8(0xF2)?;
            emit_rex(
                writer,
                Rex {
                    r: dst.needs_rex(),
                    b: src.needs_rex(),
                    ..Rex::ZERO
                },
            )?;
            writer.write_bytes(&[0x0F, 0x5A, modrm_rr(dst.low3(), src.low3())])?;
            None
        }

        X86Op::Xorps { dst, src } => {
            emit_rex(
                writer,
                Rex {
                    r: dst.needs_rex(),
                    b: src.needs_rex(),
                    ..Rex::ZERO
                },
            )?;
            writer.write_bytes(&[0x0F, 0x57, modrm_rr(dst.low3(), src.low3())])?;
            None
        }

        X86Op::Xorpd { dst, src } => {
            writer.write_u8(0x66)?;
            emit_rex(
                writer,
                Rex {
                    r: dst.needs_rex(),
                    b: src.needs_rex(),
                    ..Rex::ZERO
                },
            )?;
            writer.write_bytes(&[0x0F, 0x57, modrm_rr(dst.low3(), src.low3())])?;
            None
        }
    };

    Ok((writer.written() - start, reloc))
}

#[derive(Clone, Copy)]
struct Rex {
    force: bool,
    w: bool,
    r: bool,
    x: bool,
    b: bool,
}

impl Rex {
    const ZERO: Self = Self {
        force: false,
        w: false,
        r: false,
        x: false,
        b: false,
    };
}

#[inline]
fn emit_rex(writer: &mut ByteWriter<'_>, rex: Rex) -> Result<()> {
    if rex.force || rex.w || rex.r || rex.x || rex.b {
        let byte = 0x40
            | ((rex.w as u8) << 3)
            | ((rex.r as u8) << 2)
            | ((rex.x as u8) << 1)
            | (rex.b as u8);
        writer.write_u8(byte)?;
    }
    Ok(())
}

#[inline]
const fn modrm_rr(reg_low3: u8, rm_low3: u8) -> u8 {
    0xC0 | ((reg_low3 & 0x07) << 3) | (rm_low3 & 0x07)
}

#[inline]
const fn fits_i8(val: i32) -> bool {
    val >= -128 && val <= 127
}

#[inline]
const fn sse_scalar_prefix(width: FloatWidth) -> u8 {
    match width {
        FloatWidth::F32 => 0xF3,
        FloatWidth::F64 => 0xF2,
    }
}

#[inline]
const fn movzx_op2(src_size: OpSize, dst_size: OpSize) -> Result<u8> {
    match (src_size, dst_size) {
        (OpSize::B8, OpSize::B16 | OpSize::B32 | OpSize::B64) => Ok(0xB6),
        (OpSize::B16, OpSize::B32 | OpSize::B64) => Ok(0xB7),
        _ => Err(Error::InvalidEncoding),
    }
}

#[derive(Clone, Copy)]
enum MovsxKind {
    TwoByte(u8),
    Movsxd,
}

#[inline]
const fn movsx_kind(src_size: OpSize, dst_size: OpSize) -> Result<MovsxKind> {
    match (src_size, dst_size) {
        (OpSize::B8, OpSize::B16 | OpSize::B32 | OpSize::B64) => Ok(MovsxKind::TwoByte(0xBE)),
        (OpSize::B16, OpSize::B32 | OpSize::B64) => Ok(MovsxKind::TwoByte(0xBF)),
        (OpSize::B32, OpSize::B64) => Ok(MovsxKind::Movsxd),
        _ => Err(Error::InvalidEncoding),
    }
}

#[inline]
fn encode_grp3_r(writer: &mut ByteWriter<'_>, size: OpSize, ext: u8, reg: Gpr) -> Result<()> {
    if size == OpSize::B16 {
        writer.write_u8(0x66)?;
    }
    emit_rex(
        writer,
        Rex {
            force: size == OpSize::B8 && reg.needs_byte_rex(),
            w: size == OpSize::B64,
            b: reg.needs_rex(),
            ..Rex::ZERO
        },
    )?;
    let opcode = if size == OpSize::B8 { 0xF6 } else { 0xF7 };
    writer.write_bytes(&[opcode, modrm_rr(ext, reg.low3())])
}

#[derive(Clone, Copy)]
enum DispKind {
    None,
    Disp8(i8),
    Disp32(i32),
}

#[derive(Clone, Copy)]
struct MemEncoding {
    rex_x: bool,
    rex_b: bool,
    mod_bits: u8,
    rm: u8,
    sib: Option<u8>,
    disp: DispKind,
    is_rip_rel: bool,
}

impl MemEncoding {
    fn from_mem(mem: Mem) -> Result<Self> {
        match mem {
            Mem::RipRel { disp } => Ok(Self {
                rex_x: false,
                rex_b: false,
                mod_bits: 0b00,
                rm: 5,
                sib: None,
                disp: DispKind::Disp32(disp),
                is_rip_rel: true,
            }),
            Mem::BaseDisp { base, disp } => {
                let base_low = base.low3();
                let (mod_bits, disp_kind) = select_disp(base_low, disp);
                let sib = if base_low == 4 { Some(0x24) } else { None };
                Ok(Self {
                    rex_x: false,
                    rex_b: base.needs_rex(),
                    mod_bits,
                    rm: base_low,
                    sib,
                    disp: disp_kind,
                    is_rip_rel: false,
                })
            }
            Mem::BaseIndexDisp {
                base,
                index,
                scale,
                disp,
            } => {
                if index == Gpr::Rsp {
                    return Err(Error::InvalidEncoding);
                }
                let base_low = base.low3();
                let (mod_bits, disp_kind) = select_disp(base_low, disp);
                let sib = (scale.bits() << 6) | (index.low3() << 3) | base_low;
                Ok(Self {
                    rex_x: index.needs_rex(),
                    rex_b: base.needs_rex(),
                    mod_bits,
                    rm: 4,
                    sib: Some(sib),
                    disp: disp_kind,
                    is_rip_rel: false,
                })
            }
        }
    }
}

#[inline]
const fn select_disp(base_low3: u8, disp: i32) -> (u8, DispKind) {
    if disp == 0 && base_low3 != 5 {
        (0b00, DispKind::None)
    } else if fits_i8(disp) {
        (0b01, DispKind::Disp8(disp as i8))
    } else {
        (0b10, DispKind::Disp32(disp))
    }
}

fn emit_mem_modrm(
    reg_low3: u8,
    m: MemEncoding,
    insn_start: usize,
    writer: &mut ByteWriter<'_>,
) -> Result<Option<usize>> {
    writer.write_u8((m.mod_bits << 6) | ((reg_low3 & 0x07) << 3) | (m.rm & 0x07))?;
    if let Some(sib) = m.sib {
        writer.write_u8(sib)?;
    }
    let reloc = if m.is_rip_rel {
        Some(writer.written() - insn_start)
    } else {
        None
    };
    match m.disp {
        DispKind::None => {}
        DispKind::Disp8(d) => writer.write_u8(d as u8)?,
        DispKind::Disp32(d) => writer.write_i32_le(d)?,
    }
    Ok(reloc)
}
