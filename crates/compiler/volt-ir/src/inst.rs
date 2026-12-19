//! `#![no_std]` SSA instruction opcodes, terminators, and value definitions.

use crate::types::{
    BlockId, DataId, FloatCC, FuncId, InstId, IntCC, StackSlotId, Type, ValueId, ValueRange,
};

/// SSA instruction operation (result type is stored on `InstData::ty`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstOp {
    // Constants & Addresses
    /// Integer or boolean constant (`Type::Bool` or `I8..I64`).
    ConstInt {
        value: u64,
    },
    /// IEEE-754 floating-point constant bits (low 16/32 bits for `F16`/`F32`, all 64 bits for `F64`).
    ConstFloat {
        bits: u64,
    },
    /// Address of a global data object (`Type::Ptr`).
    GlobalAddr(DataId),
    /// Address of a function (`Type::Ptr`).
    FuncAddr(FuncId),
    /// Address of a local stack slot (`Type::Ptr`).
    StackAddr(StackSlotId),

    // Integer ALU
    Add(ValueId, ValueId),
    Sub(ValueId, ValueId),
    Mul(ValueId, ValueId),
    SDiv(ValueId, ValueId),
    UDiv(ValueId, ValueId),
    SRem(ValueId, ValueId),
    URem(ValueId, ValueId),
    And(ValueId, ValueId),
    Or(ValueId, ValueId),
    Xor(ValueId, ValueId),
    Shl(ValueId, ValueId),
    LShr(ValueId, ValueId),
    AShr(ValueId, ValueId),
    Neg(ValueId),
    Not(ValueId),

    // Float ALU
    FAdd(ValueId, ValueId),
    FSub(ValueId, ValueId),
    FMul(ValueId, ValueId),
    FDiv(ValueId, ValueId),
    FNeg(ValueId),

    // Comparisons & Select
    ICmp {
        cc: IntCC,
        lhs: ValueId,
        rhs: ValueId,
    },
    FCmp {
        cc: FloatCC,
        lhs: ValueId,
        rhs: ValueId,
    },
    Select {
        cond: ValueId,
        then_val: ValueId,
        else_val: ValueId,
    },

    // Conversions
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

    // Memory
    Load {
        ptr: ValueId,
        offset: i32,
    },
    Store {
        ptr: ValueId,
        offset: i32,
        val: ValueId,
    },
    PtrAdd {
        base: ValueId,
        offset: ValueId,
    },

    // Calls
    Call {
        callee: FuncId,
        args: ValueRange,
    },
    CallIndirect {
        callee: ValueId,
        args: ValueRange,
    },

    // Copy / Nop
    Copy(ValueId),
}

#[inline]
fn range_slice(pool: &[ValueId], range: ValueRange) -> &[ValueId] {
    let start = range.start as usize;
    let end = start.saturating_add(range.len as usize);
    pool.get(start..end).unwrap_or(&[])
}

#[inline]
fn range_slice_mut(pool: &mut [ValueId], range: ValueRange) -> &mut [ValueId] {
    let start = range.start as usize;
    let end = start.saturating_add(range.len as usize);
    pool.get_mut(start..end).unwrap_or(&mut [])
}

impl InstOp {
    /// Returns `true` if this instruction has side effects or may trap (so DCE must not
    /// eliminate it even when its result is unused).
    ///
    /// Note: `Load` reads memory (so CSE/GVN must respect intervening stores/calls via
    /// [`reads_memory`](Self::reads_memory)), while unused pure ops (and dead loads when
    /// safe) can be removed by DCE.
    #[inline]
    pub const fn has_side_effects(&self) -> bool {
        matches!(
            self,
            Self::Store { .. }
                | Self::Call { .. }
                | Self::CallIndirect { .. }
                | Self::SDiv(_, _)
                | Self::UDiv(_, _)
                | Self::SRem(_, _)
                | Self::URem(_, _)
        )
    }

    /// Returns `true` if this instruction may trap at runtime (division/remainder by zero,
    /// memory access, or call).
    #[inline]
    pub const fn may_trap(&self) -> bool {
        matches!(
            self,
            Self::SDiv(_, _)
                | Self::UDiv(_, _)
                | Self::SRem(_, _)
                | Self::URem(_, _)
                | Self::Load { .. }
                | Self::Store { .. }
                | Self::Call { .. }
                | Self::CallIndirect { .. }
        )
    }

    /// Returns `true` if this instruction may read memory.
    #[inline]
    pub const fn reads_memory(&self) -> bool {
        matches!(
            self,
            Self::Load { .. } | Self::Call { .. } | Self::CallIndirect { .. }
        )
    }

    /// Returns `true` if this instruction may write memory.
    #[inline]
    pub const fn writes_memory(&self) -> bool {
        matches!(
            self,
            Self::Store { .. } | Self::Call { .. } | Self::CallIndirect { .. }
        )
    }

    /// Visits every `ValueId` operand read by this instruction.
    pub fn visit_uses(&self, pool: &[ValueId], mut f: impl FnMut(ValueId)) {
        match *self {
            Self::ConstInt { .. }
            | Self::ConstFloat { .. }
            | Self::GlobalAddr(_)
            | Self::FuncAddr(_)
            | Self::StackAddr(_) => {}

            Self::Add(a, b)
            | Self::Sub(a, b)
            | Self::Mul(a, b)
            | Self::SDiv(a, b)
            | Self::UDiv(a, b)
            | Self::SRem(a, b)
            | Self::URem(a, b)
            | Self::And(a, b)
            | Self::Or(a, b)
            | Self::Xor(a, b)
            | Self::Shl(a, b)
            | Self::LShr(a, b)
            | Self::AShr(a, b)
            | Self::FAdd(a, b)
            | Self::FSub(a, b)
            | Self::FMul(a, b)
            | Self::FDiv(a, b)
            | Self::ICmp { lhs: a, rhs: b, .. }
            | Self::FCmp { lhs: a, rhs: b, .. }
            | Self::PtrAdd { base: a, offset: b } => {
                f(a);
                f(b);
            }

            Self::Neg(v)
            | Self::Not(v)
            | Self::FNeg(v)
            | Self::ZExt(v)
            | Self::SExt(v)
            | Self::Trunc(v)
            | Self::IntToPtr(v)
            | Self::PtrToInt(v)
            | Self::Bitcast(v)
            | Self::SIToFP(v)
            | Self::FPToSI(v)
            | Self::FPExt(v)
            | Self::FPTrunc(v)
            | Self::Load { ptr: v, .. }
            | Self::Copy(v) => f(v),

            Self::Select {
                cond,
                then_val,
                else_val,
            } => {
                f(cond);
                f(then_val);
                f(else_val);
            }

            Self::Store { ptr, val, .. } => {
                f(ptr);
                f(val);
            }

            Self::Call { args, .. } => {
                for &arg in range_slice(pool, args) {
                    f(arg);
                }
            }

            Self::CallIndirect { callee, args } => {
                f(callee);
                for &arg in range_slice(pool, args) {
                    f(arg);
                }
            }
        }
    }

    /// Rewrites every `ValueId` operand read by this instruction using `f`.
    pub fn rewrite_uses(&mut self, pool: &mut [ValueId], mut f: impl FnMut(ValueId) -> ValueId) {
        match self {
            Self::ConstInt { .. }
            | Self::ConstFloat { .. }
            | Self::GlobalAddr(_)
            | Self::FuncAddr(_)
            | Self::StackAddr(_) => {}

            Self::Add(a, b)
            | Self::Sub(a, b)
            | Self::Mul(a, b)
            | Self::SDiv(a, b)
            | Self::UDiv(a, b)
            | Self::SRem(a, b)
            | Self::URem(a, b)
            | Self::And(a, b)
            | Self::Or(a, b)
            | Self::Xor(a, b)
            | Self::Shl(a, b)
            | Self::LShr(a, b)
            | Self::AShr(a, b)
            | Self::FAdd(a, b)
            | Self::FSub(a, b)
            | Self::FMul(a, b)
            | Self::FDiv(a, b)
            | Self::ICmp { lhs: a, rhs: b, .. }
            | Self::FCmp { lhs: a, rhs: b, .. }
            | Self::PtrAdd { base: a, offset: b } => {
                *a = f(*a);
                *b = f(*b);
            }

            Self::Neg(v)
            | Self::Not(v)
            | Self::FNeg(v)
            | Self::ZExt(v)
            | Self::SExt(v)
            | Self::Trunc(v)
            | Self::IntToPtr(v)
            | Self::PtrToInt(v)
            | Self::Bitcast(v)
            | Self::SIToFP(v)
            | Self::FPToSI(v)
            | Self::FPExt(v)
            | Self::FPTrunc(v)
            | Self::Load { ptr: v, .. }
            | Self::Copy(v) => *v = f(*v),

            Self::Select {
                cond,
                then_val,
                else_val,
            } => {
                *cond = f(*cond);
                *then_val = f(*then_val);
                *else_val = f(*else_val);
            }

            Self::Store { ptr, val, .. } => {
                *ptr = f(*ptr);
                *val = f(*val);
            }

            Self::Call { args, .. } => {
                for arg in range_slice_mut(pool, *args) {
                    *arg = f(*arg);
                }
            }

            Self::CallIndirect { callee, args } => {
                *callee = f(*callee);
                for arg in range_slice_mut(pool, *args) {
                    *arg = f(*arg);
                }
            }
        }
    }
}

/// Basic block terminator instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Terminator {
    Unreachable,
    Return(Option<ValueId>),
    Jump {
        target: BlockId,
        args: ValueRange,
    },
    Branch {
        cond: ValueId,
        then_bb: BlockId,
        then_args: ValueRange,
        else_bb: BlockId,
        else_args: ValueRange,
    },
}

impl Terminator {
    /// Visits every `ValueId` operand read by this terminator.
    pub fn visit_uses(&self, pool: &[ValueId], mut f: impl FnMut(ValueId)) {
        match *self {
            Self::Unreachable | Self::Return(None) => {}
            Self::Return(Some(v)) => f(v),
            Self::Jump { args, .. } => {
                for &arg in range_slice(pool, args) {
                    f(arg);
                }
            }
            Self::Branch {
                cond,
                then_args,
                else_args,
                ..
            } => {
                f(cond);
                for &arg in range_slice(pool, then_args) {
                    f(arg);
                }
                for &arg in range_slice(pool, else_args) {
                    f(arg);
                }
            }
        }
    }

    /// Rewrites every `ValueId` operand read by this terminator using `f`.
    pub fn rewrite_uses(&mut self, pool: &mut [ValueId], mut f: impl FnMut(ValueId) -> ValueId) {
        match self {
            Self::Unreachable | Self::Return(None) => {}
            Self::Return(Some(v)) => *v = f(*v),
            Self::Jump { args, .. } => {
                for arg in range_slice_mut(pool, *args) {
                    *arg = f(*arg);
                }
            }
            Self::Branch {
                cond,
                then_args,
                else_args,
                ..
            } => {
                *cond = f(*cond);
                for arg in range_slice_mut(pool, *then_args) {
                    *arg = f(*arg);
                }
                for arg in range_slice_mut(pool, *else_args) {
                    *arg = f(*arg);
                }
            }
        }
    }

    /// Returns the successor block targets of this terminator.
    #[inline]
    pub const fn successors(&self) -> [Option<BlockId>; 2] {
        match *self {
            Self::Unreachable | Self::Return(_) => [None, None],
            Self::Jump { target, .. } => [Some(target), None],
            Self::Branch {
                then_bb, else_bb, ..
            } => [Some(then_bb), Some(else_bb)],
        }
    }
}

/// Stored metadata and operation for a single SSA instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InstData {
    pub ty: Type,
    pub op: InstOp,
    pub result: Option<ValueId>,
}

/// Origin of an SSA value definition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueOrigin {
    BlockParam { block: BlockId, index: u16 },
    Inst(InstId),
}

/// Metadata for an SSA value definition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ValueDef {
    pub ty: Type,
    pub origin: ValueOrigin,
}
