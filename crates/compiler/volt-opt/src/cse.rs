//! Local Common Subexpression Elimination (CSE) within basic blocks.

use alloc::collections::BTreeMap;
use volt_ir::{DataId, FloatCC, FuncId, Function, InstOp, IntCC, StackSlotId, Type, ValueId};

use crate::const_fold::mask_to_type;
use crate::{OptStats, reachable_rpo};

#[inline]
const fn type_tag(ty: Type) -> u8 {
    match ty {
        Type::Void => 0,
        Type::Bool => 1,
        Type::I8 => 2,
        Type::I16 => 3,
        Type::I32 => 4,
        Type::I64 => 5,
        Type::F16 => 6,
        Type::F32 => 7,
        Type::F64 => 8,
        Type::Ptr => 9,
    }
}

#[inline]
const fn int_cc_tag(cc: IntCC) -> u8 {
    match cc {
        IntCC::Eq => 0,
        IntCC::Ne => 1,
        IntCC::Slt => 2,
        IntCC::Sle => 3,
        IntCC::Sgt => 4,
        IntCC::Sge => 5,
        IntCC::Ult => 6,
        IntCC::Ule => 7,
        IntCC::Ugt => 8,
        IntCC::Uge => 9,
    }
}

#[inline]
const fn float_cc_tag(cc: FloatCC) -> u8 {
    match cc {
        FloatCC::Eq => 0,
        FloatCC::Ne => 1,
        FloatCC::Lt => 2,
        FloatCC::Le => 3,
        FloatCC::Gt => 4,
        FloatCC::Ge => 5,
    }
}

#[inline]
fn order_pair(a: ValueId, b: ValueId) -> (ValueId, ValueId) {
    if a <= b { (a, b) } else { (b, a) }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum CanonOp {
    ConstInt(u64),
    ConstFloat(u64),
    GlobalAddr(DataId),
    FuncAddr(FuncId),
    StackAddr(StackSlotId),

    Add(ValueId, ValueId),
    Sub(ValueId, ValueId),
    Mul(ValueId, ValueId),
    And(ValueId, ValueId),
    Or(ValueId, ValueId),
    Xor(ValueId, ValueId),
    Shl(ValueId, ValueId),
    LShr(ValueId, ValueId),
    AShr(ValueId, ValueId),
    Neg(ValueId),
    Not(ValueId),

    FAdd(ValueId, ValueId),
    FSub(ValueId, ValueId),
    FMul(ValueId, ValueId),
    FDiv(ValueId, ValueId),
    FNeg(ValueId),

    ICmp(u8, ValueId, ValueId),
    FCmp(u8, ValueId, ValueId),
    Select(ValueId, ValueId, ValueId),

    ZExt(ValueId),
    SExt(ValueId),
    Trunc(ValueId),
    IntToPtr(ValueId),
    PtrToInt(ValueId),
    Bitcast(ValueId),
    SIToFP(ValueId),
    FPToSI(ValueId),
    FPExt(ValueId),
    FPTrunc(ValueId),

    PtrAdd(ValueId, ValueId),
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct ExprKey {
    ty: u8,
    op: CanonOp,
}

#[inline]
fn canonicalize(ty: Type, op: &InstOp) -> Option<ExprKey> {
    if op.has_side_effects() || op.reads_memory() || op.writes_memory() || op.may_trap() {
        return None;
    }

    let canon_op = match *op {
        InstOp::ConstInt { value } => CanonOp::ConstInt(mask_to_type(value, ty)),
        InstOp::ConstFloat { bits } => CanonOp::ConstFloat(bits),
        InstOp::GlobalAddr(d) => CanonOp::GlobalAddr(d),
        InstOp::FuncAddr(f) => CanonOp::FuncAddr(f),
        InstOp::StackAddr(s) => CanonOp::StackAddr(s),

        InstOp::Add(a, b) => {
            let (x, y) = order_pair(a, b);
            CanonOp::Add(x, y)
        }
        InstOp::Sub(a, b) => CanonOp::Sub(a, b),
        InstOp::Mul(a, b) => {
            let (x, y) = order_pair(a, b);
            CanonOp::Mul(x, y)
        }
        InstOp::And(a, b) => {
            let (x, y) = order_pair(a, b);
            CanonOp::And(x, y)
        }
        InstOp::Or(a, b) => {
            let (x, y) = order_pair(a, b);
            CanonOp::Or(x, y)
        }
        InstOp::Xor(a, b) => {
            let (x, y) = order_pair(a, b);
            CanonOp::Xor(x, y)
        }
        InstOp::Shl(a, b) => CanonOp::Shl(a, b),
        InstOp::LShr(a, b) => CanonOp::LShr(a, b),
        InstOp::AShr(a, b) => CanonOp::AShr(a, b),
        InstOp::Neg(v) => CanonOp::Neg(v),
        InstOp::Not(v) => CanonOp::Not(v),

        InstOp::FAdd(a, b) => CanonOp::FAdd(a, b),
        InstOp::FSub(a, b) => CanonOp::FSub(a, b),
        InstOp::FMul(a, b) => CanonOp::FMul(a, b),
        InstOp::FDiv(a, b) => CanonOp::FDiv(a, b),
        InstOp::FNeg(v) => CanonOp::FNeg(v),

        InstOp::ICmp { cc, lhs, rhs } => {
            if lhs <= rhs {
                CanonOp::ICmp(int_cc_tag(cc), lhs, rhs)
            } else {
                CanonOp::ICmp(int_cc_tag(cc.swap_operands()), rhs, lhs)
            }
        }
        InstOp::FCmp { cc, lhs, rhs } => {
            if matches!(cc, FloatCC::Eq | FloatCC::Ne) && lhs > rhs {
                CanonOp::FCmp(float_cc_tag(cc), rhs, lhs)
            } else {
                CanonOp::FCmp(float_cc_tag(cc), lhs, rhs)
            }
        }
        InstOp::Select {
            cond,
            then_val,
            else_val,
        } => CanonOp::Select(cond, then_val, else_val),

        InstOp::ZExt(v) => CanonOp::ZExt(v),
        InstOp::SExt(v) => CanonOp::SExt(v),
        InstOp::Trunc(v) => CanonOp::Trunc(v),
        InstOp::IntToPtr(v) => CanonOp::IntToPtr(v),
        InstOp::PtrToInt(v) => CanonOp::PtrToInt(v),
        InstOp::Bitcast(v) => CanonOp::Bitcast(v),
        InstOp::SIToFP(v) => CanonOp::SIToFP(v),
        InstOp::FPToSI(v) => CanonOp::FPToSI(v),
        InstOp::FPExt(v) => CanonOp::FPExt(v),
        InstOp::FPTrunc(v) => CanonOp::FPTrunc(v),

        InstOp::PtrAdd { base, offset } => CanonOp::PtrAdd(base, offset),

        // Copy, Load, Store, Div/Rem, Call, CallIndirect are excluded.
        _ => return None,
    };

    Some(ExprKey {
        ty: type_tag(ty),
        op: canon_op,
    })
}

pub(crate) fn run(func: &mut Function, stats: &mut OptStats) {
    if func.is_declaration() {
        return;
    }

    let rpo = reachable_rpo(func);
    let mut table: BTreeMap<ExprKey, ValueId> = BTreeMap::new();

    for &blk_idx in &rpo {
        table.clear();
        let Some(block) = func.blocks.get(blk_idx) else {
            continue;
        };

        for &inst_id in &block.insts {
            let Some(inst) = func.insts.get_mut(inst_id.index()) else {
                continue;
            };
            let Some(res) = inst.result else {
                continue;
            };
            let Some(key) = canonicalize(inst.ty, &inst.op) else {
                continue;
            };
            if let Some(&existing) = table.get(&key) {
                inst.op = InstOp::Copy(existing);
                stats.cse_eliminated += 1;
            } else {
                table.insert(key, res);
            }
        }
    }
}
