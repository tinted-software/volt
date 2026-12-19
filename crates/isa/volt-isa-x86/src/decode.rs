//! Zero-copy x86_64 instruction decoder.

use volt_core::{ByteView, Error, Result};
use volt_isa::Decoder;

use crate::insn::{X86Insn, X86Op};
use crate::reg::{AluOp, CondCode, FloatWidth, Gpr, Mem, OpSize, Scale, ShiftOp, SseAluOp, Xmm};

/// Zero-copy x86_64 instruction decoder implementing [`volt_isa::Decoder`].
#[derive(Debug, Default, Clone, Copy)]
pub struct X86Decoder;

impl Decoder for X86Decoder {
    type Instruction = X86Insn;

    fn decode_one(&self, pc: u64, view: &mut ByteView<'_>) -> Result<Self::Instruction> {
        let start = view.pos();
        let mut pfx = Prefixes::default();

        loop {
            if view.pos().saturating_sub(start) >= 15 {
                return Err(Error::InvalidEncoding);
            }
            match view.as_remaining_slice().first().copied() {
                Some(0x66) => {
                    pfx.has_66 = true;
                    view.read_u8()?;
                }
                Some(0xF2) => {
                    pfx.has_f2 = true;
                    view.read_u8()?;
                }
                Some(0xF3) => {
                    pfx.has_f3 = true;
                    view.read_u8()?;
                }
                _ => break,
            }
        }

        let mut rex = RexFlags::default();
        if let Some(b @ 0x40..=0x4F) = view.as_remaining_slice().first().copied() {
            view.read_u8()?;
            rex.w = (b & 0x08) != 0;
            rex.r = (b & 0x04) != 0;
            rex.x = (b & 0x02) != 0;
            rex.b = (b & 0x01) != 0;
        }

        let op1 = view.read_u8()?;
        let op = if op1 == 0x0F {
            let op2 = view.read_u8()?;
            decode_two_byte(op2, pfx, rex, view)?
        } else {
            decode_one_byte(op1, pfx, rex, view)?
        };

        let len = view.pos().saturating_sub(start);
        if len > 15 {
            return Err(Error::InvalidEncoding);
        }

        Ok(X86Insn {
            pc,
            len: len as u8,
            op,
        })
    }
}

#[derive(Clone, Copy, Default)]
struct Prefixes {
    has_66: bool,
    has_f2: bool,
    has_f3: bool,
}

impl Prefixes {
    #[inline]
    fn reject_sse_rep(self) -> Result<()> {
        if self.has_f2 || self.has_f3 {
            Err(Error::Unsupported)
        } else {
            Ok(())
        }
    }

    #[inline]
    fn sse_scalar_width(self) -> Result<FloatWidth> {
        match (self.has_f3, self.has_f2, self.has_66) {
            (true, false, false) => Ok(FloatWidth::F32),
            (false, true, false) => Ok(FloatWidth::F64),
            _ => Err(Error::Unsupported),
        }
    }
}

#[derive(Clone, Copy, Default)]
struct RexFlags {
    w: bool,
    r: bool,
    x: bool,
    b: bool,
}

#[derive(Clone, Copy)]
enum RmOperand {
    Reg(u8),
    Mem(Mem),
}

#[derive(Clone, Copy)]
struct ModRm {
    reg: u8,
    rm: RmOperand,
}

#[inline]
const fn int_size(rex_w: bool, has_66: bool) -> OpSize {
    if rex_w {
        OpSize::B64
    } else if has_66 {
        OpSize::B16
    } else {
        OpSize::B32
    }
}

#[inline]
fn gpr(enc: u8) -> Result<Gpr> {
    Gpr::from_u8(enc).ok_or(Error::InvalidEncoding)
}

#[inline]
fn xmm(enc: u8) -> Result<Xmm> {
    Xmm::from_u8(enc).ok_or(Error::InvalidEncoding)
}

#[inline]
fn gpr_low_b(low3: u8, rex_b: bool) -> Result<Gpr> {
    gpr((if rex_b { 8 } else { 0 }) | (low3 & 0x07))
}

fn decode_modrm(rex: RexFlags, view: &mut ByteView<'_>) -> Result<ModRm> {
    let byte = view.read_u8()?;
    let mod_bits = (byte >> 6) & 0x03;
    let reg = (if rex.r { 8 } else { 0 }) | ((byte >> 3) & 0x07);
    let rm_low = byte & 0x07;

    let rm = if mod_bits == 3 {
        RmOperand::Reg((if rex.b { 8 } else { 0 }) | rm_low)
    } else if mod_bits == 0 && rm_low == 5 {
        let disp = view.read_i32_le()?;
        RmOperand::Mem(Mem::RipRel { disp })
    } else if rm_low == 4 {
        let sib = view.read_u8()?;
        let scale = Scale::from_u8((sib >> 6) & 0x03).ok_or(Error::InvalidEncoding)?;
        let index_low = (sib >> 3) & 0x07;
        let base_low = sib & 0x07;
        let index_enc = (if rex.x { 8 } else { 0 }) | index_low;
        let base_enc = (if rex.b { 8 } else { 0 }) | base_low;

        if mod_bits == 0 && base_low == 5 {
            // SIB disp32-only base-less addressing `[index*scale + disp32]`
            return Err(Error::Unsupported);
        }

        let disp = decode_disp(mod_bits, view)?;
        let base = gpr(base_enc)?;
        if index_enc == 4 {
            RmOperand::Mem(Mem::BaseDisp { base, disp })
        } else {
            let index = gpr(index_enc)?;
            RmOperand::Mem(Mem::BaseIndexDisp {
                base,
                index,
                scale,
                disp,
            })
        }
    } else {
        let base = gpr((if rex.b { 8 } else { 0 }) | rm_low)?;
        let disp = decode_disp(mod_bits, view)?;
        RmOperand::Mem(Mem::BaseDisp { base, disp })
    };

    Ok(ModRm { reg, rm })
}

#[inline]
fn decode_disp(mod_bits: u8, view: &mut ByteView<'_>) -> Result<i32> {
    match mod_bits {
        0 => Ok(0),
        1 => Ok(view.read_i8()? as i32),
        2 => view.read_i32_le(),
        _ => Err(Error::InvalidEncoding),
    }
}

fn decode_one_byte(
    op1: u8,
    pfx: Prefixes,
    rex: RexFlags,
    view: &mut ByteView<'_>,
) -> Result<X86Op> {
    if op1 <= 0x3B && (op1 & 0x07) <= 3 {
        pfx.reject_sse_rep()?;
        let alu_op = AluOp::from_ext(op1 >> 3).ok_or(Error::InvalidEncoding)?;
        let m = decode_modrm(rex, view)?;
        let RmOperand::Reg(rm_enc) = m.rm else {
            return Err(Error::Unsupported);
        };
        let is_byte = (op1 & 0x01) == 0;
        let reg_is_dst = (op1 & 0x02) != 0;
        let size = if is_byte {
            OpSize::B8
        } else {
            int_size(rex.w, pfx.has_66)
        };
        let (dst, src) = if reg_is_dst {
            (gpr(m.reg)?, gpr(rm_enc)?)
        } else {
            (gpr(rm_enc)?, gpr(m.reg)?)
        };
        return Ok(X86Op::AluRR {
            op: alu_op,
            size,
            dst,
            src,
        });
    }

    match op1 {
        0x50..=0x57 => {
            pfx.reject_sse_rep()?;
            Ok(X86Op::PushR(gpr_low_b(op1 - 0x50, rex.b)?))
        }
        0x58..=0x5F => {
            pfx.reject_sse_rep()?;
            Ok(X86Op::PopR(gpr_low_b(op1 - 0x58, rex.b)?))
        }
        0x63 => {
            pfx.reject_sse_rep()?;
            if !rex.w {
                return Err(Error::Unsupported);
            }
            let m = decode_modrm(rex, view)?;
            let dst = gpr(m.reg)?;
            match m.rm {
                RmOperand::Reg(src) => Ok(X86Op::MovsxRR {
                    dst_size: OpSize::B64,
                    src_size: OpSize::B32,
                    dst,
                    src: gpr(src)?,
                }),
                RmOperand::Mem(mem) => Ok(X86Op::MovsxRM {
                    dst_size: OpSize::B64,
                    src_size: OpSize::B32,
                    dst,
                    mem,
                }),
            }
        }
        0x69 | 0x6B => {
            pfx.reject_sse_rep()?;
            let size = int_size(rex.w, pfx.has_66);
            let m = decode_modrm(rex, view)?;
            let RmOperand::Reg(src_enc) = m.rm else {
                return Err(Error::Unsupported);
            };
            let imm = if op1 == 0x6B {
                view.read_i8()? as i32
            } else if size == OpSize::B16 {
                view.read_u16_le()? as i16 as i32
            } else {
                view.read_i32_le()?
            };
            Ok(X86Op::ImulRRI {
                size,
                dst: gpr(m.reg)?,
                src: gpr(src_enc)?,
                imm,
            })
        }
        0x80 | 0x81 | 0x83 => {
            pfx.reject_sse_rep()?;
            let m = decode_modrm(rex, view)?;
            let RmOperand::Reg(dst_enc) = m.rm else {
                return Err(Error::Unsupported);
            };
            let alu_op = AluOp::from_ext(m.reg & 0x07).ok_or(Error::InvalidEncoding)?;
            let size = if op1 == 0x80 {
                OpSize::B8
            } else {
                int_size(rex.w, pfx.has_66)
            };
            let imm = if op1 == 0x80 || op1 == 0x83 {
                view.read_i8()? as i32
            } else if size == OpSize::B16 {
                view.read_u16_le()? as i16 as i32
            } else {
                view.read_i32_le()?
            };
            Ok(X86Op::AluRI {
                op: alu_op,
                size,
                dst: gpr(dst_enc)?,
                imm,
            })
        }
        0x84 | 0x85 => {
            pfx.reject_sse_rep()?;
            let m = decode_modrm(rex, view)?;
            let RmOperand::Reg(lhs_enc) = m.rm else {
                return Err(Error::Unsupported);
            };
            let size = if op1 == 0x84 {
                OpSize::B8
            } else {
                int_size(rex.w, pfx.has_66)
            };
            Ok(X86Op::TestRR {
                size,
                lhs: gpr(lhs_enc)?,
                rhs: gpr(m.reg)?,
            })
        }
        0x88 | 0x89 => {
            pfx.reject_sse_rep()?;
            let size = if op1 == 0x88 {
                OpSize::B8
            } else {
                int_size(rex.w, pfx.has_66)
            };
            let m = decode_modrm(rex, view)?;
            let src = gpr(m.reg)?;
            match m.rm {
                RmOperand::Reg(dst) => Ok(X86Op::MovRR {
                    size,
                    dst: gpr(dst)?,
                    src,
                }),
                RmOperand::Mem(mem) => Ok(X86Op::MovMR { size, mem, src }),
            }
        }
        0x8A | 0x8B => {
            pfx.reject_sse_rep()?;
            let size = if op1 == 0x8A {
                OpSize::B8
            } else {
                int_size(rex.w, pfx.has_66)
            };
            let m = decode_modrm(rex, view)?;
            let dst = gpr(m.reg)?;
            match m.rm {
                RmOperand::Reg(src) => Ok(X86Op::MovRR {
                    size,
                    dst,
                    src: gpr(src)?,
                }),
                RmOperand::Mem(mem) => Ok(X86Op::MovRM { size, dst, mem }),
            }
        }
        0x8D => {
            pfx.reject_sse_rep()?;
            if pfx.has_66 {
                return Err(Error::Unsupported);
            }
            let size = if rex.w { OpSize::B64 } else { OpSize::B32 };
            let m = decode_modrm(rex, view)?;
            let RmOperand::Mem(mem) = m.rm else {
                return Err(Error::InvalidEncoding);
            };
            Ok(X86Op::Lea {
                size,
                dst: gpr(m.reg)?,
                mem,
            })
        }
        0x90 => {
            pfx.reject_sse_rep()?;
            if pfx.has_66 || rex.b {
                return Err(Error::Unsupported);
            }
            Ok(X86Op::Nop)
        }
        0x99 => {
            pfx.reject_sse_rep()?;
            if pfx.has_66 && !rex.w {
                return Err(Error::Unsupported);
            }
            if rex.w {
                Ok(X86Op::Cqo)
            } else {
                Ok(X86Op::Cdq)
            }
        }
        0xB0..=0xB7 => {
            pfx.reject_sse_rep()?;
            let dst = gpr_low_b(op1 - 0xB0, rex.b)?;
            let imm = view.read_i8()? as i32;
            Ok(X86Op::MovRI32 {
                size: OpSize::B8,
                dst,
                imm,
            })
        }
        0xB8..=0xBF => {
            pfx.reject_sse_rep()?;
            let dst = gpr_low_b(op1 - 0xB8, rex.b)?;
            if rex.w {
                let imm = view.read_u64_le()?;
                Ok(X86Op::MovRI64 { dst, imm })
            } else if pfx.has_66 {
                let imm = view.read_u16_le()? as i16 as i32;
                Ok(X86Op::MovRI32 {
                    size: OpSize::B16,
                    dst,
                    imm,
                })
            } else {
                let imm = view.read_i32_le()?;
                Ok(X86Op::MovRI32 {
                    size: OpSize::B32,
                    dst,
                    imm,
                })
            }
        }
        0xC0 | 0xC1 | 0xD0 | 0xD1 | 0xD2 | 0xD3 => {
            pfx.reject_sse_rep()?;
            let m = decode_modrm(rex, view)?;
            let RmOperand::Reg(dst_enc) = m.rm else {
                return Err(Error::Unsupported);
            };
            let shift_op = ShiftOp::from_ext(m.reg & 0x07).ok_or(Error::Unsupported)?;
            let is_byte = (op1 & 0x01) == 0;
            let size = if is_byte {
                OpSize::B8
            } else {
                int_size(rex.w, pfx.has_66)
            };
            let dst = gpr(dst_enc)?;
            match op1 {
                0xC0 | 0xC1 => {
                    let imm = view.read_u8()?;
                    Ok(X86Op::ShiftImm {
                        op: shift_op,
                        size,
                        dst,
                        imm,
                    })
                }
                0xD0 | 0xD1 => Ok(X86Op::ShiftImm {
                    op: shift_op,
                    size,
                    dst,
                    imm: 1,
                }),
                _ => Ok(X86Op::ShiftCl {
                    op: shift_op,
                    size,
                    dst,
                }),
            }
        }
        0xC3 => {
            pfx.reject_sse_rep()?;
            Ok(X86Op::Ret)
        }
        0xC6 | 0xC7 => {
            pfx.reject_sse_rep()?;
            let m = decode_modrm(rex, view)?;
            if (m.reg & 0x07) != 0 {
                return Err(Error::Unsupported);
            }
            let size = if op1 == 0xC6 {
                OpSize::B8
            } else {
                int_size(rex.w, pfx.has_66)
            };
            let imm = match size {
                OpSize::B8 => view.read_i8()? as i32,
                OpSize::B16 => view.read_u16_le()? as i16 as i32,
                OpSize::B32 | OpSize::B64 => view.read_i32_le()?,
            };
            match m.rm {
                RmOperand::Reg(dst) => Ok(X86Op::MovRI32 {
                    size,
                    dst: gpr(dst)?,
                    imm,
                }),
                RmOperand::Mem(mem) => Ok(X86Op::MovMI32 { size, mem, imm }),
            }
        }
        0xCC => {
            pfx.reject_sse_rep()?;
            Ok(X86Op::Int3)
        }
        0xE8 => {
            pfx.reject_sse_rep()?;
            Ok(X86Op::CallRel32(view.read_i32_le()?))
        }
        0xE9 => {
            pfx.reject_sse_rep()?;
            Ok(X86Op::JmpRel32(view.read_i32_le()?))
        }
        0xF6 | 0xF7 => {
            pfx.reject_sse_rep()?;
            let m = decode_modrm(rex, view)?;
            let RmOperand::Reg(dst_enc) = m.rm else {
                return Err(Error::Unsupported);
            };
            let size = if op1 == 0xF6 {
                OpSize::B8
            } else {
                int_size(rex.w, pfx.has_66)
            };
            let dst = gpr(dst_enc)?;
            match m.reg & 0x07 {
                2 => Ok(X86Op::Not { size, dst }),
                3 => Ok(X86Op::Neg { size, dst }),
                6 => Ok(X86Op::Div { size, divisor: dst }),
                7 => Ok(X86Op::Idiv { size, divisor: dst }),
                _ => Err(Error::Unsupported),
            }
        }
        0xFF => {
            pfx.reject_sse_rep()?;
            let m = decode_modrm(rex, view)?;
            let RmOperand::Reg(reg_enc) = m.rm else {
                return Err(Error::Unsupported);
            };
            let reg = gpr(reg_enc)?;
            match m.reg & 0x07 {
                2 => Ok(X86Op::CallR(reg)),
                4 => Ok(X86Op::JmpR(reg)),
                _ => Err(Error::Unsupported),
            }
        }
        _ => Err(Error::Unsupported),
    }
}

fn decode_two_byte(
    op2: u8,
    pfx: Prefixes,
    rex: RexFlags,
    view: &mut ByteView<'_>,
) -> Result<X86Op> {
    match op2 {
        0x0B => {
            pfx.reject_sse_rep()?;
            Ok(X86Op::Ud2)
        }
        0x10 => {
            let width = pfx.sse_scalar_width()?;
            let m = decode_modrm(rex, view)?;
            let dst = xmm(m.reg)?;
            match m.rm {
                RmOperand::Reg(src) => Ok(X86Op::MovSseRR {
                    width,
                    dst,
                    src: xmm(src)?,
                }),
                RmOperand::Mem(mem) => Ok(X86Op::MovSseRM { width, dst, mem }),
            }
        }
        0x11 => {
            let width = pfx.sse_scalar_width()?;
            let m = decode_modrm(rex, view)?;
            let src = xmm(m.reg)?;
            match m.rm {
                RmOperand::Reg(dst) => Ok(X86Op::MovSseRR {
                    width,
                    dst: xmm(dst)?,
                    src,
                }),
                RmOperand::Mem(mem) => Ok(X86Op::MovSseMR { width, mem, src }),
            }
        }
        0x2A => {
            let width = pfx.sse_scalar_width()?;
            let m = decode_modrm(rex, view)?;
            let RmOperand::Reg(src) = m.rm else {
                return Err(Error::Unsupported);
            };
            Ok(X86Op::Cvtsi2s {
                width,
                src_size: if rex.w { OpSize::B64 } else { OpSize::B32 },
                dst: xmm(m.reg)?,
                src: gpr(src)?,
            })
        }
        0x2C => {
            let width = pfx.sse_scalar_width()?;
            let m = decode_modrm(rex, view)?;
            let RmOperand::Reg(src) = m.rm else {
                return Err(Error::Unsupported);
            };
            Ok(X86Op::Cvtts2si {
                width,
                dst_size: if rex.w { OpSize::B64 } else { OpSize::B32 },
                dst: gpr(m.reg)?,
                src: xmm(src)?,
            })
        }
        0x2E => {
            pfx.reject_sse_rep()?;
            let width = if pfx.has_66 {
                FloatWidth::F64
            } else {
                FloatWidth::F32
            };
            let m = decode_modrm(rex, view)?;
            let RmOperand::Reg(rhs) = m.rm else {
                return Err(Error::Unsupported);
            };
            Ok(X86Op::Ucomis {
                width,
                lhs: xmm(m.reg)?,
                rhs: xmm(rhs)?,
            })
        }
        0x40..=0x4F => {
            pfx.reject_sse_rep()?;
            let cc = CondCode::from_u8(op2 - 0x40).ok_or(Error::InvalidEncoding)?;
            let size = int_size(rex.w, pfx.has_66);
            let m = decode_modrm(rex, view)?;
            let RmOperand::Reg(src) = m.rm else {
                return Err(Error::Unsupported);
            };
            Ok(X86Op::Cmovcc {
                cc,
                size,
                dst: gpr(m.reg)?,
                src: gpr(src)?,
            })
        }
        0x57 => {
            pfx.reject_sse_rep()?;
            let m = decode_modrm(rex, view)?;
            let RmOperand::Reg(src) = m.rm else {
                return Err(Error::Unsupported);
            };
            let dst = xmm(m.reg)?;
            let src = xmm(src)?;
            if pfx.has_66 {
                Ok(X86Op::Xorpd { dst, src })
            } else {
                Ok(X86Op::Xorps { dst, src })
            }
        }
        0x58 | 0x59 | 0x5C | 0x5E => {
            let width = pfx.sse_scalar_width()?;
            let op = match op2 {
                0x58 => SseAluOp::Add,
                0x59 => SseAluOp::Mul,
                0x5C => SseAluOp::Sub,
                _ => SseAluOp::Div,
            };
            let m = decode_modrm(rex, view)?;
            let RmOperand::Reg(src) = m.rm else {
                return Err(Error::Unsupported);
            };
            Ok(X86Op::SseAluRR {
                op,
                width,
                dst: xmm(m.reg)?,
                src: xmm(src)?,
            })
        }
        0x5A => {
            let width = pfx.sse_scalar_width()?;
            let m = decode_modrm(rex, view)?;
            let RmOperand::Reg(src) = m.rm else {
                return Err(Error::Unsupported);
            };
            let dst = xmm(m.reg)?;
            let src = xmm(src)?;
            match width {
                FloatWidth::F32 => Ok(X86Op::Cvtss2sd { dst, src }),
                FloatWidth::F64 => Ok(X86Op::Cvtsd2ss { dst, src }),
            }
        }
        0x6E => {
            pfx.reject_sse_rep()?;
            if !pfx.has_66 {
                return Err(Error::Unsupported);
            }
            let m = decode_modrm(rex, view)?;
            let RmOperand::Reg(src) = m.rm else {
                return Err(Error::Unsupported);
            };
            Ok(X86Op::MovGprToXmm {
                size: if rex.w { OpSize::B64 } else { OpSize::B32 },
                dst: xmm(m.reg)?,
                src: gpr(src)?,
            })
        }
        0x7E => {
            pfx.reject_sse_rep()?;
            if !pfx.has_66 {
                return Err(Error::Unsupported);
            }
            let m = decode_modrm(rex, view)?;
            let RmOperand::Reg(dst) = m.rm else {
                return Err(Error::Unsupported);
            };
            Ok(X86Op::MovXmmToGpr {
                size: if rex.w { OpSize::B64 } else { OpSize::B32 },
                dst: gpr(dst)?,
                src: xmm(m.reg)?,
            })
        }
        0x80..=0x8F => {
            pfx.reject_sse_rep()?;
            let cc = CondCode::from_u8(op2 - 0x80).ok_or(Error::InvalidEncoding)?;
            let disp = view.read_i32_le()?;
            Ok(X86Op::JccRel32 { cc, disp })
        }
        0x90..=0x9F => {
            pfx.reject_sse_rep()?;
            let cc = CondCode::from_u8(op2 - 0x90).ok_or(Error::InvalidEncoding)?;
            let m = decode_modrm(rex, view)?;
            let RmOperand::Reg(dst) = m.rm else {
                return Err(Error::Unsupported);
            };
            Ok(X86Op::Setcc { cc, dst: gpr(dst)? })
        }
        0xAF => {
            pfx.reject_sse_rep()?;
            let size = int_size(rex.w, pfx.has_66);
            let m = decode_modrm(rex, view)?;
            let RmOperand::Reg(src) = m.rm else {
                return Err(Error::Unsupported);
            };
            Ok(X86Op::ImulRR {
                size,
                dst: gpr(m.reg)?,
                src: gpr(src)?,
            })
        }
        0xB6 | 0xB7 => {
            pfx.reject_sse_rep()?;
            let src_size = if op2 == 0xB6 { OpSize::B8 } else { OpSize::B16 };
            let dst_size = int_size(rex.w, pfx.has_66);
            let m = decode_modrm(rex, view)?;
            let dst = gpr(m.reg)?;
            match m.rm {
                RmOperand::Reg(src) => Ok(X86Op::MovzxRR {
                    dst_size,
                    src_size,
                    dst,
                    src: gpr(src)?,
                }),
                RmOperand::Mem(mem) => Ok(X86Op::MovzxRM {
                    dst_size,
                    src_size,
                    dst,
                    mem,
                }),
            }
        }
        0xBE | 0xBF => {
            pfx.reject_sse_rep()?;
            let src_size = if op2 == 0xBE { OpSize::B8 } else { OpSize::B16 };
            let dst_size = int_size(rex.w, pfx.has_66);
            let m = decode_modrm(rex, view)?;
            let dst = gpr(m.reg)?;
            match m.rm {
                RmOperand::Reg(src) => Ok(X86Op::MovsxRR {
                    dst_size,
                    src_size,
                    dst,
                    src: gpr(src)?,
                }),
                RmOperand::Mem(mem) => Ok(X86Op::MovsxRM {
                    dst_size,
                    src_size,
                    dst,
                    mem,
                }),
            }
        }
        _ => Err(Error::Unsupported),
    }
}
