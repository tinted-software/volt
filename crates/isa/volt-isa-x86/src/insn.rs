//! x86_64 instruction AST representations.

use crate::reg::{AluOp, CondCode, FloatWidth, Gpr, Mem, OpSize, ShiftOp, SseAluOp, Xmm};

/// Semantic x86_64 instruction operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum X86Op {
    // Moves
    MovRR {
        size: OpSize,
        dst: Gpr,
        src: Gpr,
    },
    MovRI32 {
        size: OpSize,
        dst: Gpr,
        imm: i32,
    },
    MovRI64 {
        dst: Gpr,
        imm: u64,
    },
    MovRM {
        size: OpSize,
        dst: Gpr,
        mem: Mem,
    },
    MovMR {
        size: OpSize,
        mem: Mem,
        src: Gpr,
    },
    MovMI32 {
        size: OpSize,
        mem: Mem,
        imm: i32,
    },
    MovzxRR {
        dst_size: OpSize,
        src_size: OpSize,
        dst: Gpr,
        src: Gpr,
    },
    MovzxRM {
        dst_size: OpSize,
        src_size: OpSize,
        dst: Gpr,
        mem: Mem,
    },
    MovsxRR {
        dst_size: OpSize,
        src_size: OpSize,
        dst: Gpr,
        src: Gpr,
    },
    MovsxRM {
        dst_size: OpSize,
        src_size: OpSize,
        dst: Gpr,
        mem: Mem,
    },
    Lea {
        size: OpSize,
        dst: Gpr,
        mem: Mem,
    },
    Cmovcc {
        cc: CondCode,
        size: OpSize,
        dst: Gpr,
        src: Gpr,
    },
    Setcc {
        cc: CondCode,
        dst: Gpr,
    },
    PushR(Gpr),
    PopR(Gpr),

    // Integer ALU
    AluRR {
        op: AluOp,
        size: OpSize,
        dst: Gpr,
        src: Gpr,
    },
    AluRI {
        op: AluOp,
        size: OpSize,
        dst: Gpr,
        imm: i32,
    },
    TestRR {
        size: OpSize,
        lhs: Gpr,
        rhs: Gpr,
    },
    Neg {
        size: OpSize,
        dst: Gpr,
    },
    Not {
        size: OpSize,
        dst: Gpr,
    },
    ImulRR {
        size: OpSize,
        dst: Gpr,
        src: Gpr,
    },
    ImulRRI {
        size: OpSize,
        dst: Gpr,
        src: Gpr,
        imm: i32,
    },
    Cdq,
    Cqo,
    Idiv {
        size: OpSize,
        divisor: Gpr,
    },
    Div {
        size: OpSize,
        divisor: Gpr,
    },
    ShiftCl {
        op: ShiftOp,
        size: OpSize,
        dst: Gpr,
    },
    ShiftImm {
        op: ShiftOp,
        size: OpSize,
        dst: Gpr,
        imm: u8,
    },

    // Control flow
    JmpRel32(i32),
    JccRel32 {
        cc: CondCode,
        disp: i32,
    },
    CallRel32(i32),
    CallR(Gpr),
    JmpR(Gpr),
    Ret,
    Nop,
    Ud2,
    Int3,

    // Scalar SSE2
    MovSseRR {
        width: FloatWidth,
        dst: Xmm,
        src: Xmm,
    },
    MovSseRM {
        width: FloatWidth,
        dst: Xmm,
        mem: Mem,
    },
    MovSseMR {
        width: FloatWidth,
        mem: Mem,
        src: Xmm,
    },
    MovGprToXmm {
        size: OpSize,
        dst: Xmm,
        src: Gpr,
    },
    MovXmmToGpr {
        size: OpSize,
        dst: Gpr,
        src: Xmm,
    },
    SseAluRR {
        op: SseAluOp,
        width: FloatWidth,
        dst: Xmm,
        src: Xmm,
    },
    Ucomis {
        width: FloatWidth,
        lhs: Xmm,
        rhs: Xmm,
    },
    Cvtsi2s {
        width: FloatWidth,
        src_size: OpSize,
        dst: Xmm,
        src: Gpr,
    },
    Cvtts2si {
        width: FloatWidth,
        dst_size: OpSize,
        dst: Gpr,
        src: Xmm,
    },
    Cvtss2sd {
        dst: Xmm,
        src: Xmm,
    },
    Cvtsd2ss {
        dst: Xmm,
        src: Xmm,
    },
    Xorps {
        dst: Xmm,
        src: Xmm,
    },
    Xorpd {
        dst: Xmm,
        src: Xmm,
    },
}

/// Decoded x86_64 instruction with virtual address, byte length, and operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct X86Insn {
    pub pc: u64,
    pub len: u8,
    pub op: X86Op,
}
