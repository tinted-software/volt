//! Constant folding, algebraic simplification, and constant branch folding.

use alloc::vec;
use alloc::vec::Vec;
use volt_ir::{Function, InstOp, IntCC, Terminator, Type, ValueId};

use crate::{OptStats, reachable_rpo};

/// Masks an integer constant to the exact semantic bit width of `ty`.
#[inline]
pub(crate) const fn mask_to_type(value: u64, ty: Type) -> u64 {
    match ty {
        Type::Bool => value & 1,
        Type::I8 => value & 0xFF,
        Type::I16 => value & 0xFFFF,
        Type::I32 => value & 0xFFFF_FFFF,
        Type::I64 | Type::Ptr => value,
        _ => value,
    }
}

/// Returns the all-ones bitmask for `ty` (`1` for `Bool`, `0xFF` for `I8`, etc.).
#[inline]
const fn all_ones(ty: Type) -> Option<u64> {
    match ty {
        Type::Bool => Some(1),
        Type::I8 => Some(0xFF),
        Type::I16 => Some(0xFFFF),
        Type::I32 => Some(0xFFFF_FFFF),
        Type::I64 => Some(u64::MAX),
        _ => None,
    }
}

/// Sign-extends a masked value of type `ty` to `i64`.
#[inline]
const fn sign_extend_i64(value: u64, ty: Type) -> i64 {
    match ty {
        Type::Bool => {
            if (value & 1) != 0 {
                -1
            } else {
                0
            }
        }
        Type::I8 => (value as u8 as i8) as i64,
        Type::I16 => (value as u16 as i16) as i64,
        Type::I32 => (value as u32 as i32) as i64,
        _ => value as i64,
    }
}

#[inline]
fn eval_binary_const(op: InstOp, ty: Type, a: u64, b: u64) -> Option<u64> {
    let a = mask_to_type(a, ty);
    let b = mask_to_type(b, ty);
    match op {
        InstOp::Add(_, _) => Some(mask_to_type(a.wrapping_add(b), ty)),
        InstOp::Sub(_, _) => Some(mask_to_type(a.wrapping_sub(b), ty)),
        InstOp::Mul(_, _) => Some(mask_to_type(a.wrapping_mul(b), ty)),
        InstOp::And(_, _) => Some(mask_to_type(a & b, ty)),
        InstOp::Or(_, _) => Some(mask_to_type(a | b, ty)),
        InstOp::Xor(_, _) => Some(mask_to_type(a ^ b, ty)),
        InstOp::UDiv(_, _) => a.checked_div(b).map(|r| mask_to_type(r, ty)),
        InstOp::URem(_, _) => a.checked_rem(b).map(|r| mask_to_type(r, ty)),
        InstOp::SDiv(_, _) => match ty {
            Type::I8 => (a as u8 as i8)
                .checked_div(b as u8 as i8)
                .map(|r| r as u8 as u64),
            Type::I16 => (a as u16 as i16)
                .checked_div(b as u16 as i16)
                .map(|r| r as u16 as u64),
            Type::I32 => (a as u32 as i32)
                .checked_div(b as u32 as i32)
                .map(|r| r as u32 as u64),
            Type::I64 => (a as i64).checked_div(b as i64).map(|r| r as u64),
            _ => None,
        },
        InstOp::SRem(_, _) => match ty {
            Type::I8 => (a as u8 as i8)
                .checked_rem(b as u8 as i8)
                .map(|r| r as u8 as u64),
            Type::I16 => (a as u16 as i16)
                .checked_rem(b as u16 as i16)
                .map(|r| r as u16 as u64),
            Type::I32 => (a as u32 as i32)
                .checked_rem(b as u32 as i32)
                .map(|r| r as u32 as u64),
            Type::I64 => (a as i64).checked_rem(b as i64).map(|r| r as u64),
            _ => None,
        },
        InstOp::Shl(_, _) => {
            let sh = b as u32;
            match ty {
                Type::I8 => Some((a as u8).wrapping_shl(sh) as u64),
                Type::I16 => Some((a as u16).wrapping_shl(sh) as u64),
                Type::I32 => Some((a as u32).wrapping_shl(sh) as u64),
                Type::I64 => Some(a.wrapping_shl(sh)),
                _ => None,
            }
        }
        InstOp::LShr(_, _) => {
            let sh = b as u32;
            match ty {
                Type::I8 => Some((a as u8).wrapping_shr(sh) as u64),
                Type::I16 => Some((a as u16).wrapping_shr(sh) as u64),
                Type::I32 => Some((a as u32).wrapping_shr(sh) as u64),
                Type::I64 => Some(a.wrapping_shr(sh)),
                _ => None,
            }
        }
        InstOp::AShr(_, _) => {
            let sh = b as u32;
            match ty {
                Type::I8 => Some((a as u8 as i8).wrapping_shr(sh) as u8 as u64),
                Type::I16 => Some((a as u16 as i16).wrapping_shr(sh) as u16 as u64),
                Type::I32 => Some((a as u32 as i32).wrapping_shr(sh) as u32 as u64),
                Type::I64 => Some((a as i64).wrapping_shr(sh) as u64),
                _ => None,
            }
        }
        _ => None,
    }
}

#[inline]
const fn eval_icmp_const(cc: IntCC, operand_ty: Type, lhs: u64, rhs: u64) -> u64 {
    let lhs_u = mask_to_type(lhs, operand_ty);
    let rhs_u = mask_to_type(rhs, operand_ty);
    let res = match cc {
        IntCC::Eq => lhs_u == rhs_u,
        IntCC::Ne => lhs_u != rhs_u,
        IntCC::Ult => lhs_u < rhs_u,
        IntCC::Ule => lhs_u <= rhs_u,
        IntCC::Ugt => lhs_u > rhs_u,
        IntCC::Uge => lhs_u >= rhs_u,
        IntCC::Slt => sign_extend_i64(lhs_u, operand_ty) < sign_extend_i64(rhs_u, operand_ty),
        IntCC::Sle => sign_extend_i64(lhs_u, operand_ty) <= sign_extend_i64(rhs_u, operand_ty),
        IntCC::Sgt => sign_extend_i64(lhs_u, operand_ty) > sign_extend_i64(rhs_u, operand_ty),
        IntCC::Sge => sign_extend_i64(lhs_u, operand_ty) >= sign_extend_i64(rhs_u, operand_ty),
    };
    if res { 1 } else { 0 }
}

#[inline]
const fn eval_icmp_reflexive(cc: IntCC) -> u64 {
    let res = matches!(
        cc,
        IntCC::Eq | IntCC::Sle | IntCC::Sge | IntCC::Ule | IntCC::Uge
    );
    if res { 1 } else { 0 }
}

#[inline]
fn algebraic_simplify(op: InstOp, ty: Type, consts: &[Option<(Type, u64)>]) -> Option<InstOp> {
    let get_const = |v: ValueId| -> Option<u64> {
        consts.get(v.index()).copied().flatten().map(|(_, val)| val)
    };
    let ones = all_ones(ty);

    match op {
        InstOp::Add(a, b) => {
            if get_const(b) == Some(0) {
                Some(InstOp::Copy(a))
            } else if get_const(a) == Some(0) {
                Some(InstOp::Copy(b))
            } else {
                None
            }
        }
        InstOp::Sub(a, b) => {
            if get_const(b) == Some(0) {
                Some(InstOp::Copy(a))
            } else if a == b {
                Some(InstOp::ConstInt { value: 0 })
            } else {
                None
            }
        }
        InstOp::Mul(a, b) => {
            let ca = get_const(a);
            let cb = get_const(b);
            if ca == Some(0) || cb == Some(0) {
                Some(InstOp::ConstInt { value: 0 })
            } else if cb == Some(1) {
                Some(InstOp::Copy(a))
            } else if ca == Some(1) {
                Some(InstOp::Copy(b))
            } else {
                None
            }
        }
        InstOp::And(a, b) => {
            let ca = get_const(a);
            let cb = get_const(b);
            if ca == Some(0) || cb == Some(0) {
                Some(InstOp::ConstInt { value: 0 })
            } else if a == b || (ones.is_some() && cb == ones) {
                Some(InstOp::Copy(a))
            } else if ones.is_some() && ca == ones {
                Some(InstOp::Copy(b))
            } else {
                None
            }
        }
        InstOp::Or(a, b) => {
            let ca = get_const(a);
            let cb = get_const(b);
            if a == b || cb == Some(0) {
                Some(InstOp::Copy(a))
            } else if ca == Some(0) {
                Some(InstOp::Copy(b))
            } else {
                None
            }
        }
        InstOp::Xor(a, b) => {
            if a == b {
                Some(InstOp::ConstInt { value: 0 })
            } else if get_const(b) == Some(0) {
                Some(InstOp::Copy(a))
            } else if get_const(a) == Some(0) {
                Some(InstOp::Copy(b))
            } else {
                None
            }
        }
        InstOp::Shl(a, b) | InstOp::LShr(a, b) | InstOp::AShr(a, b) => {
            if get_const(b) == Some(0) {
                Some(InstOp::Copy(a))
            } else {
                None
            }
        }
        _ => None,
    }
}

#[inline]
fn lookup_const(consts: &[Option<(Type, u64)>], v: ValueId) -> Option<(Type, u64)> {
    consts.get(v.index()).copied().flatten()
}

pub(crate) fn run(func: &mut Function, stats: &mut OptStats) {
    if func.is_declaration() {
        return;
    }

    let rpo = reachable_rpo(func);
    let mut consts: Vec<Option<(Type, u64)>> = vec![None; func.values.len()];

    for &blk_idx in &rpo {
        let Some(block) = func.blocks.get(blk_idx) else {
            continue;
        };

        for idx in 0..block.insts.len() {
            let Some(&inst_id) = func.blocks.get(blk_idx).and_then(|b| b.insts.get(idx)) else {
                continue;
            };
            let Some(inst) = func.insts.get(inst_id.index()).copied() else {
                continue;
            };

            let replacement: Option<InstOp> = match inst.op {
                InstOp::ConstInt { value } => {
                    if let Some(res) = inst.result
                        && let Some(slot) = consts.get_mut(res.index())
                    {
                        *slot = Some((inst.ty, mask_to_type(value, inst.ty)));
                    }
                    None
                }
                InstOp::Copy(src) => {
                    if let Some(c) = lookup_const(&consts, src)
                        && let Some(res) = inst.result
                        && let Some(slot) = consts.get_mut(res.index())
                    {
                        *slot = Some(c);
                    }
                    None
                }
                InstOp::Add(a, b)
                | InstOp::Sub(a, b)
                | InstOp::Mul(a, b)
                | InstOp::SDiv(a, b)
                | InstOp::UDiv(a, b)
                | InstOp::SRem(a, b)
                | InstOp::URem(a, b)
                | InstOp::And(a, b)
                | InstOp::Or(a, b)
                | InstOp::Xor(a, b)
                | InstOp::Shl(a, b)
                | InstOp::LShr(a, b)
                | InstOp::AShr(a, b) => {
                    if let (Some((_, ca)), Some((_, cb))) =
                        (lookup_const(&consts, a), lookup_const(&consts, b))
                    {
                        eval_binary_const(inst.op, inst.ty, ca, cb)
                            .map(|value| InstOp::ConstInt { value })
                    } else {
                        algebraic_simplify(inst.op, inst.ty, &consts)
                    }
                }
                InstOp::Neg(v) => lookup_const(&consts, v).map(|(_, val)| InstOp::ConstInt {
                    value: mask_to_type(0u64.wrapping_sub(val), inst.ty),
                }),
                InstOp::Not(v) => lookup_const(&consts, v).map(|(_, val)| InstOp::ConstInt {
                    value: mask_to_type(!val, inst.ty),
                }),
                InstOp::ZExt(v) | InstOp::Trunc(v) => {
                    lookup_const(&consts, v).map(|(_, val)| InstOp::ConstInt {
                        value: mask_to_type(val, inst.ty),
                    })
                }
                InstOp::SExt(v) => lookup_const(&consts, v).map(|(src_ty, val)| {
                    let ext = sign_extend_i64(val, src_ty) as u64;
                    InstOp::ConstInt {
                        value: mask_to_type(ext, inst.ty),
                    }
                }),
                InstOp::ICmp { cc, lhs, rhs } => {
                    if let (Some((lty, ca)), Some((_, cb))) =
                        (lookup_const(&consts, lhs), lookup_const(&consts, rhs))
                    {
                        Some(InstOp::ConstInt {
                            value: eval_icmp_const(cc, lty, ca, cb),
                        })
                    } else if lhs == rhs {
                        Some(InstOp::ConstInt {
                            value: eval_icmp_reflexive(cc),
                        })
                    } else {
                        None
                    }
                }
                InstOp::Select {
                    cond,
                    then_val,
                    else_val,
                } => match lookup_const(&consts, cond) {
                    Some((_, 1)) => Some(InstOp::Copy(then_val)),
                    Some((_, 0)) => Some(InstOp::Copy(else_val)),
                    _ if then_val == else_val => Some(InstOp::Copy(then_val)),
                    _ => None,
                },
                _ => None,
            };

            if let Some(new_op) = replacement
                && let Some(inst_mut) = func.insts.get_mut(inst_id.index())
            {
                inst_mut.op = new_op;
                stats.consts_folded += 1;

                if let Some(res) = inst_mut.result {
                    match new_op {
                        InstOp::ConstInt { value } => {
                            if let Some(slot) = consts.get_mut(res.index()) {
                                *slot = Some((inst.ty, mask_to_type(value, inst.ty)));
                            }
                        }
                        InstOp::Copy(src) => {
                            if let Some(c) = lookup_const(&consts, src)
                                && let Some(slot) = consts.get_mut(res.index())
                            {
                                *slot = Some(c);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        // Fold constant / redundant branches.
        let Some(term) = func.blocks.get(blk_idx).map(|b| b.term) else {
            continue;
        };
        if let Terminator::Branch {
            cond,
            then_bb,
            then_args,
            else_bb,
            else_args,
        } = term
        {
            let folded_jump = match consts.get(cond.index()).copied().flatten() {
                Some((_, 1)) => Some(Terminator::Jump {
                    target: then_bb,
                    args: then_args,
                }),
                Some((_, 0)) => Some(Terminator::Jump {
                    target: else_bb,
                    args: else_args,
                }),
                _ if then_bb == else_bb
                    && func.value_range(then_args) == func.value_range(else_args) =>
                {
                    Some(Terminator::Jump {
                        target: then_bb,
                        args: then_args,
                    })
                }
                _ => None,
            };
            if let Some(new_term) = folded_jump
                && let Some(block_mut) = func.blocks.get_mut(blk_idx)
            {
                block_mut.term = new_term;
                stats.consts_folded += 1;
            }
        }
    }
}
