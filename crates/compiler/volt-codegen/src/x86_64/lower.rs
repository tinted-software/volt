//! x86_64 instruction lowering, parallel move resolution, and machine code emission.

use alloc::vec;
use alloc::vec::Vec;
use volt_core::{ByteWriter, Error, Result};
use volt_ir::{
    BlockId, FloatCC, FuncId, Function, InstOp, IntCC, Linkage, Module, Terminator, Type, ValueId,
    ValueRange,
};
use volt_isa_x86::{
    AluOp, CondCode, FloatWidth, Gpr, Mem, OpSize, ShiftOp, SseAluOp, X86Op, Xmm,
    encode_op_with_reloc_offset,
};

use crate::elf::{RelocKind, Relocation, SymbolId};
use crate::x86_64::abi::{ArgLoc, classify_params};
use crate::x86_64::regalloc::{RegAllocResult, ValLoc};

const SCRATCH_GPR0: Gpr = Gpr::R10;
const SCRATCH_GPR1: Gpr = Gpr::R11;
const SCRATCH_XMM0: Xmm = Xmm::Xmm14;
const SCRATCH_XMM1: Xmm = Xmm::Xmm15;

/// Output of lowering a single defined function.
#[derive(Debug, Clone)]
pub struct LoweredFunction {
    pub code: Vec<u8>,
    pub relocs: Vec<Relocation>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MoveLoc {
    Gpr(Gpr),
    Xmm(Xmm),
    RbpStack(i32),
    RspStack(i32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MoveKind {
    Int64,
    Float(FloatWidth),
}

#[derive(Debug, Clone, Copy)]
struct MoveItem {
    src: MoveLoc,
    dst: MoveLoc,
    kind: MoveKind,
}

#[derive(Debug, Clone, Copy)]
struct LocalFixup {
    patch_offset: usize,
    insn_end: usize,
    target_label: usize,
}

struct Emitter<'a> {
    module: &'a Module,
    func: &'a Function,
    ra: &'a RegAllocResult,
    func_syms: &'a [SymbolId],
    data_syms: &'a [SymbolId],
    code: Vec<u8>,
    relocs: Vec<Relocation>,
    label_offsets: Vec<Option<usize>>,
    fixups: Vec<LocalFixup>,
}

#[inline]
fn op_size_of(ty: Type) -> Result<OpSize> {
    match ty {
        Type::Bool | Type::I8 => Ok(OpSize::B8),
        Type::I16 => Ok(OpSize::B16),
        Type::I32 => Ok(OpSize::B32),
        Type::I64 | Type::Ptr => Ok(OpSize::B64),
        Type::Void | Type::F16 | Type::F32 | Type::F64 => Err(Error::Unsupported),
    }
}

#[inline]
fn float_width_of(ty: Type) -> Result<FloatWidth> {
    match ty {
        Type::F32 => Ok(FloatWidth::F32),
        Type::F64 => Ok(FloatWidth::F64),
        _ => Err(Error::Unsupported),
    }
}

#[inline]
const fn int_cc_to_cond(cc: IntCC) -> CondCode {
    match cc {
        IntCC::Eq => CondCode::E,
        IntCC::Ne => CondCode::Ne,
        IntCC::Slt => CondCode::L,
        IntCC::Sle => CondCode::Le,
        IntCC::Sgt => CondCode::G,
        IntCC::Sge => CondCode::Ge,
        IntCC::Ult => CondCode::B,
        IntCC::Ule => CondCode::Be,
        IntCC::Ugt => CondCode::A,
        IntCC::Uge => CondCode::Ae,
    }
}

#[inline]
fn val_to_move_loc(loc: ValLoc) -> MoveLoc {
    match loc {
        ValLoc::Gpr(g) => MoveLoc::Gpr(g),
        ValLoc::Xmm(x) => MoveLoc::Xmm(x),
        ValLoc::Spill(disp) => MoveLoc::RbpStack(disp),
    }
}

#[inline]
fn move_kind_of(ty: Type) -> Result<MoveKind> {
    match ty {
        Type::F32 => Ok(MoveKind::Float(FloatWidth::F32)),
        Type::F64 => Ok(MoveKind::Float(FloatWidth::F64)),
        Type::Bool | Type::I8 | Type::I16 | Type::I32 | Type::I64 | Type::Ptr => {
            Ok(MoveKind::Int64)
        }
        Type::Void | Type::F16 => Err(Error::Unsupported),
    }
}

impl<'a> Emitter<'a> {
    fn new(
        module: &'a Module,
        func: &'a Function,
        ra: &'a RegAllocResult,
        func_syms: &'a [SymbolId],
        data_syms: &'a [SymbolId],
    ) -> Self {
        Self {
            module,
            func,
            ra,
            func_syms,
            data_syms,
            code: Vec::new(),
            relocs: Vec::new(),
            label_offsets: vec![None; func.blocks.len()],
            fixups: Vec::new(),
        }
    }

    #[inline]
    fn val_loc(&self, val: ValueId) -> Result<ValLoc> {
        self.ra
            .locs
            .get(val.index())
            .copied()
            .ok_or(Error::InvalidEncoding)
    }

    #[inline]
    fn val_type(&self, val: ValueId) -> Result<Type> {
        self.func.value_type(val).ok_or(Error::InvalidEncoding)
    }

    #[inline]
    fn new_label(&mut self) -> usize {
        let id = self.label_offsets.len();
        self.label_offsets.push(None);
        id
    }

    #[inline]
    fn bind_label(&mut self, label: usize) -> Result<()> {
        let slot = self
            .label_offsets
            .get_mut(label)
            .ok_or(Error::InvalidEncoding)?;
        *slot = Some(self.code.len());
        Ok(())
    }

    fn emit_op(&mut self, op: X86Op) -> Result<()> {
        let mut tmp = [0u8; 16];
        let mut writer = ByteWriter::new(&mut tmp);
        let (len, _) = encode_op_with_reloc_offset(op, &mut writer)?;
        let bytes = tmp.get(..len).ok_or(Error::BufferTooSmall)?;
        self.code.extend_from_slice(bytes);
        Ok(())
    }

    fn emit_branch_fixup(&mut self, op: X86Op, target_label: usize) -> Result<()> {
        let insn_start = self.code.len();
        let mut tmp = [0u8; 16];
        let mut writer = ByteWriter::new(&mut tmp);
        let (len, reloc_off) = encode_op_with_reloc_offset(op, &mut writer)?;
        let bytes = tmp.get(..len).ok_or(Error::BufferTooSmall)?;
        self.code.extend_from_slice(bytes);
        let reloc_off = reloc_off.ok_or(Error::InvalidEncoding)?;
        self.fixups.push(LocalFixup {
            patch_offset: insn_start + reloc_off,
            insn_end: self.code.len(),
            target_label,
        });
        Ok(())
    }

    fn emit_reloc_op(
        &mut self,
        op: X86Op,
        symbol: SymbolId,
        kind: RelocKind,
        addend: i64,
    ) -> Result<()> {
        let insn_start = self.code.len();
        let mut tmp = [0u8; 16];
        let mut writer = ByteWriter::new(&mut tmp);
        let (len, reloc_off) = encode_op_with_reloc_offset(op, &mut writer)?;
        let bytes = tmp.get(..len).ok_or(Error::BufferTooSmall)?;
        self.code.extend_from_slice(bytes);
        let reloc_off = reloc_off.ok_or(Error::InvalidEncoding)?;
        self.relocs.push(Relocation {
            offset: (insn_start + reloc_off) as u64,
            symbol,
            kind,
            addend,
        });
        Ok(())
    }

    fn load_gpr(&mut self, val: ValueId, dst: Gpr) -> Result<()> {
        match self.val_loc(val)? {
            ValLoc::Gpr(g) => {
                if g != dst {
                    self.emit_op(X86Op::MovRR {
                        size: OpSize::B64,
                        dst,
                        src: g,
                    })?;
                }
                Ok(())
            }
            ValLoc::Spill(disp) => self.emit_op(X86Op::MovRM {
                size: OpSize::B64,
                dst,
                mem: Mem::BaseDisp {
                    base: Gpr::Rbp,
                    disp,
                },
            }),
            ValLoc::Xmm(_) => Err(Error::InvalidEncoding),
        }
    }

    fn store_gpr(&mut self, src: Gpr, val: ValueId) -> Result<()> {
        match self.val_loc(val)? {
            ValLoc::Gpr(g) => {
                if g != src {
                    self.emit_op(X86Op::MovRR {
                        size: OpSize::B64,
                        dst: g,
                        src,
                    })?;
                }
                Ok(())
            }
            ValLoc::Spill(disp) => self.emit_op(X86Op::MovMR {
                size: OpSize::B64,
                mem: Mem::BaseDisp {
                    base: Gpr::Rbp,
                    disp,
                },
                src,
            }),
            ValLoc::Xmm(_) => Err(Error::InvalidEncoding),
        }
    }

    fn load_xmm(&mut self, val: ValueId, dst: Xmm, width: FloatWidth) -> Result<()> {
        match self.val_loc(val)? {
            ValLoc::Xmm(x) => {
                if x != dst {
                    self.emit_op(X86Op::MovSseRR { width, dst, src: x })?;
                }
                Ok(())
            }
            ValLoc::Spill(disp) => self.emit_op(X86Op::MovSseRM {
                width,
                dst,
                mem: Mem::BaseDisp {
                    base: Gpr::Rbp,
                    disp,
                },
            }),
            ValLoc::Gpr(_) => Err(Error::InvalidEncoding),
        }
    }

    fn store_xmm(&mut self, src: Xmm, val: ValueId, width: FloatWidth) -> Result<()> {
        match self.val_loc(val)? {
            ValLoc::Xmm(x) => {
                if x != src {
                    self.emit_op(X86Op::MovSseRR { width, dst: x, src })?;
                }
                Ok(())
            }
            ValLoc::Spill(disp) => self.emit_op(X86Op::MovSseMR {
                width,
                mem: Mem::BaseDisp {
                    base: Gpr::Rbp,
                    disp,
                },
                src,
            }),
            ValLoc::Gpr(_) => Err(Error::InvalidEncoding),
        }
    }

    fn emit_single_move(&mut self, src: MoveLoc, dst: MoveLoc, kind: MoveKind) -> Result<()> {
        if src == dst {
            return Ok(());
        }
        match kind {
            MoveKind::Int64 => match (src, dst) {
                (MoveLoc::Gpr(s), MoveLoc::Gpr(d)) => self.emit_op(X86Op::MovRR {
                    size: OpSize::B64,
                    dst: d,
                    src: s,
                }),
                (MoveLoc::RbpStack(disp), MoveLoc::Gpr(d)) => self.emit_op(X86Op::MovRM {
                    size: OpSize::B64,
                    dst: d,
                    mem: Mem::BaseDisp {
                        base: Gpr::Rbp,
                        disp,
                    },
                }),
                (MoveLoc::RspStack(disp), MoveLoc::Gpr(d)) => self.emit_op(X86Op::MovRM {
                    size: OpSize::B64,
                    dst: d,
                    mem: Mem::BaseDisp {
                        base: Gpr::Rsp,
                        disp,
                    },
                }),
                (MoveLoc::Gpr(s), MoveLoc::RbpStack(disp)) => self.emit_op(X86Op::MovMR {
                    size: OpSize::B64,
                    mem: Mem::BaseDisp {
                        base: Gpr::Rbp,
                        disp,
                    },
                    src: s,
                }),
                (MoveLoc::Gpr(s), MoveLoc::RspStack(disp)) => self.emit_op(X86Op::MovMR {
                    size: OpSize::B64,
                    mem: Mem::BaseDisp {
                        base: Gpr::Rsp,
                        disp,
                    },
                    src: s,
                }),
                (_, _) => {
                    // Memory-to-memory bounce through dedicated scratch GPR0 (R10).
                    self.emit_single_move(src, MoveLoc::Gpr(SCRATCH_GPR0), kind)?;
                    self.emit_single_move(MoveLoc::Gpr(SCRATCH_GPR0), dst, kind)
                }
            },
            MoveKind::Float(width) => match (src, dst) {
                (MoveLoc::Xmm(s), MoveLoc::Xmm(d)) => self.emit_op(X86Op::MovSseRR {
                    width,
                    dst: d,
                    src: s,
                }),
                (MoveLoc::RbpStack(disp), MoveLoc::Xmm(d)) => self.emit_op(X86Op::MovSseRM {
                    width,
                    dst: d,
                    mem: Mem::BaseDisp {
                        base: Gpr::Rbp,
                        disp,
                    },
                }),
                (MoveLoc::RspStack(disp), MoveLoc::Xmm(d)) => self.emit_op(X86Op::MovSseRM {
                    width,
                    dst: d,
                    mem: Mem::BaseDisp {
                        base: Gpr::Rsp,
                        disp,
                    },
                }),
                (MoveLoc::Xmm(s), MoveLoc::RbpStack(disp)) => self.emit_op(X86Op::MovSseMR {
                    width,
                    mem: Mem::BaseDisp {
                        base: Gpr::Rbp,
                        disp,
                    },
                    src: s,
                }),
                (MoveLoc::Xmm(s), MoveLoc::RspStack(disp)) => self.emit_op(X86Op::MovSseMR {
                    width,
                    mem: Mem::BaseDisp {
                        base: Gpr::Rsp,
                        disp,
                    },
                    src: s,
                }),
                (_, _) => {
                    // Memory-to-memory bounce through dedicated scratch XMM0 (Xmm14).
                    self.emit_single_move(src, MoveLoc::Xmm(SCRATCH_XMM0), kind)?;
                    self.emit_single_move(MoveLoc::Xmm(SCRATCH_XMM0), dst, kind)
                }
            },
        }
    }

    fn emit_parallel_moves(&mut self, moves: &[MoveItem]) -> Result<()> {
        let mut pending: Vec<MoveItem> = moves.iter().copied().filter(|m| m.src != m.dst).collect();

        while !pending.is_empty() {
            let mut ready_idx: Option<usize> = None;
            for (i, item) in pending.iter().enumerate() {
                let dst_is_read = pending
                    .iter()
                    .enumerate()
                    .any(|(j, other)| i != j && other.src == item.dst);
                if !dst_is_read {
                    ready_idx = Some(i);
                    break;
                }
            }

            if let Some(idx) = ready_idx {
                let item = pending.swap_remove(idx);
                self.emit_single_move(item.src, item.dst, item.kind)?;
            } else {
                // Every remaining destination is read by another move: break a cycle using
                // cycle-breaker scratch SCRATCH_GPR1 (R11) or SCRATCH_XMM1 (Xmm15).
                let first = *pending.first().ok_or(Error::InvalidEncoding)?;
                let temp = match first.kind {
                    MoveKind::Int64 => MoveLoc::Gpr(SCRATCH_GPR1),
                    MoveKind::Float(_) => MoveLoc::Xmm(SCRATCH_XMM1),
                };
                let old_src = first.src;
                self.emit_single_move(old_src, temp, first.kind)?;
                for item in &mut pending {
                    if item.src == old_src {
                        item.src = temp;
                    }
                }
            }
        }

        Ok(())
    }

    fn emit_edge_moves(&mut self, target: BlockId, args: ValueRange) -> Result<()> {
        let arg_vals = self.func.value_range(args);
        if arg_vals.is_empty() {
            return Ok(());
        }
        let target_blk = self.func.block(target).ok_or(Error::InvalidEncoding)?;
        if arg_vals.len() != target_blk.params.len() {
            return Err(Error::InvalidEncoding);
        }

        let mut moves = Vec::with_capacity(arg_vals.len());
        for (&arg_v, &param_v) in arg_vals.iter().zip(target_blk.params.iter()) {
            let src = val_to_move_loc(self.val_loc(arg_v)?);
            let dst = val_to_move_loc(self.val_loc(param_v)?);
            let kind = move_kind_of(self.val_type(param_v)?)?;
            moves.push(MoveItem { src, dst, kind });
        }
        self.emit_parallel_moves(&moves)
    }

    fn emit_prologue(&mut self) -> Result<()> {
        self.emit_op(X86Op::PushR(Gpr::Rbp))?;
        self.emit_op(X86Op::MovRR {
            size: OpSize::B64,
            dst: Gpr::Rbp,
            src: Gpr::Rsp,
        })?;
        for &cs in &self.ra.used_callee_saved {
            self.emit_op(X86Op::PushR(cs))?;
        }
        if self.ra.frame_size > 0 {
            let imm = i32::try_from(self.ra.frame_size).map_err(|_| Error::OutOfMemory)?;
            self.emit_op(X86Op::AluRI {
                op: AluOp::Sub,
                size: OpSize::B64,
                dst: Gpr::Rsp,
                imm,
            })?;
        }

        // Marshal incoming ABI parameters into entry block parameter locations.
        let entry_bb = self.func.entry_block().ok_or(Error::InvalidEncoding)?;
        let entry_blk = self.func.block(entry_bb).ok_or(Error::InvalidEncoding)?;
        let param_locs = classify_params(&self.func.params);
        let mut moves = Vec::with_capacity(entry_blk.params.len());

        for ((&param_val, &param_ty), arg_loc) in entry_blk
            .params
            .iter()
            .zip(self.func.params.iter())
            .zip(param_locs)
        {
            let src = match arg_loc {
                ArgLoc::Gpr(g) => MoveLoc::Gpr(g),
                ArgLoc::Xmm(x) => MoveLoc::Xmm(x),
                ArgLoc::Stack(idx) => {
                    let off = 16i32
                        .checked_add(
                            i32::try_from(idx)
                                .ok()
                                .and_then(|v| v.checked_mul(8))
                                .ok_or(Error::OutOfMemory)?,
                        )
                        .ok_or(Error::OutOfMemory)?;
                    MoveLoc::RbpStack(off)
                }
            };
            let dst = val_to_move_loc(self.val_loc(param_val)?);
            let kind = move_kind_of(param_ty)?;
            moves.push(MoveItem { src, dst, kind });
        }

        self.emit_parallel_moves(&moves)
    }

    fn emit_epilogue(&mut self) -> Result<()> {
        if self.ra.frame_size > 0 {
            if self.ra.used_callee_saved.is_empty() {
                self.emit_op(X86Op::MovRR {
                    size: OpSize::B64,
                    dst: Gpr::Rsp,
                    src: Gpr::Rbp,
                })?;
            } else {
                let saved_bytes = i32::try_from(self.ra.used_callee_saved.len().saturating_mul(8))
                    .map_err(|_| Error::OutOfMemory)?;
                self.emit_op(X86Op::Lea {
                    size: OpSize::B64,
                    dst: Gpr::Rsp,
                    mem: Mem::BaseDisp {
                        base: Gpr::Rbp,
                        disp: -saved_bytes,
                    },
                })?;
            }
        }

        for &cs in self.ra.used_callee_saved.iter().rev() {
            self.emit_op(X86Op::PopR(cs))?;
        }
        self.emit_op(X86Op::PopR(Gpr::Rbp))?;
        self.emit_op(X86Op::Ret)
    }

    fn emit_mov_imm64_gpr(&mut self, dst: Gpr, value: u64) -> Result<()> {
        let signed = value as i64;
        if signed >= i32::MIN as i64 && signed <= i32::MAX as i64 {
            self.emit_op(X86Op::MovRI32 {
                size: OpSize::B64,
                dst,
                imm: signed as i32,
            })
        } else {
            self.emit_op(X86Op::MovRI64 { dst, imm: value })
        }
    }

    fn emit_symbol_addr(
        &mut self,
        sym: SymbolId,
        linkage: Linkage,
        dst_val: ValueId,
    ) -> Result<()> {
        let dst_reg = match self.val_loc(dst_val)? {
            ValLoc::Gpr(g) => g,
            ValLoc::Spill(_) => SCRATCH_GPR0,
            ValLoc::Xmm(_) => return Err(Error::InvalidEncoding),
        };

        if linkage == Linkage::Import {
            self.emit_reloc_op(
                X86Op::MovRM {
                    size: OpSize::B64,
                    dst: dst_reg,
                    mem: Mem::RipRel { disp: 0 },
                },
                sym,
                RelocKind::GotPcRel,
                -4,
            )?;
        } else {
            self.emit_reloc_op(
                X86Op::Lea {
                    size: OpSize::B64,
                    dst: dst_reg,
                    mem: Mem::RipRel { disp: 0 },
                },
                sym,
                RelocKind::Pc32,
                -4,
            )?;
        }

        self.store_gpr(dst_reg, dst_val)
    }

    fn lower_inst(&mut self, inst_ty: Type, op: InstOp, res: Option<ValueId>) -> Result<()> {
        match op {
            InstOp::ConstInt { value } => {
                let res_val = res.ok_or(Error::InvalidEncoding)?;
                match inst_ty {
                    Type::Bool => {
                        self.emit_op(X86Op::MovRI32 {
                            size: OpSize::B32,
                            dst: SCRATCH_GPR0,
                            imm: (value & 1) as i32,
                        })?;
                    }
                    Type::I8 => {
                        self.emit_op(X86Op::MovRI32 {
                            size: OpSize::B32,
                            dst: SCRATCH_GPR0,
                            imm: (value as u8) as i32,
                        })?;
                    }
                    Type::I16 => {
                        self.emit_op(X86Op::MovRI32 {
                            size: OpSize::B32,
                            dst: SCRATCH_GPR0,
                            imm: (value as u16) as i32,
                        })?;
                    }
                    Type::I32 => {
                        self.emit_op(X86Op::MovRI32 {
                            size: OpSize::B32,
                            dst: SCRATCH_GPR0,
                            imm: value as i32,
                        })?;
                    }
                    Type::I64 => {
                        self.emit_mov_imm64_gpr(SCRATCH_GPR0, value)?;
                    }
                    _ => return Err(Error::Unsupported),
                }
                self.store_gpr(SCRATCH_GPR0, res_val)
            }

            InstOp::ConstFloat { bits } => {
                let res_val = res.ok_or(Error::InvalidEncoding)?;
                let width = float_width_of(inst_ty)?;
                match width {
                    FloatWidth::F32 => {
                        self.emit_op(X86Op::MovRI32 {
                            size: OpSize::B32,
                            dst: SCRATCH_GPR0,
                            imm: (bits as u32) as i32,
                        })?;
                        self.emit_op(X86Op::MovGprToXmm {
                            size: OpSize::B32,
                            dst: SCRATCH_XMM0,
                            src: SCRATCH_GPR0,
                        })?;
                    }
                    FloatWidth::F64 => {
                        self.emit_mov_imm64_gpr(SCRATCH_GPR0, bits)?;
                        self.emit_op(X86Op::MovGprToXmm {
                            size: OpSize::B64,
                            dst: SCRATCH_XMM0,
                            src: SCRATCH_GPR0,
                        })?;
                    }
                }
                self.store_xmm(SCRATCH_XMM0, res_val, width)
            }

            InstOp::GlobalAddr(data_id) => {
                let res_val = res.ok_or(Error::InvalidEncoding)?;
                let data_obj = self.module.data(data_id).ok_or(Error::InvalidEncoding)?;
                let sym = self
                    .data_syms
                    .get(data_id.index())
                    .copied()
                    .ok_or(Error::InvalidEncoding)?;
                self.emit_symbol_addr(sym, data_obj.linkage, res_val)
            }

            InstOp::FuncAddr(func_id) => {
                let res_val = res.ok_or(Error::InvalidEncoding)?;
                let target_fn = self.module.func(func_id).ok_or(Error::InvalidEncoding)?;
                let sym = self
                    .func_syms
                    .get(func_id.index())
                    .copied()
                    .ok_or(Error::InvalidEncoding)?;
                self.emit_symbol_addr(sym, target_fn.linkage, res_val)
            }

            InstOp::StackAddr(slot_id) => {
                let res_val = res.ok_or(Error::InvalidEncoding)?;
                let disp = self
                    .ra
                    .stack_slot_offsets
                    .get(slot_id.index())
                    .copied()
                    .ok_or(Error::InvalidEncoding)?;
                let dst_reg = match self.val_loc(res_val)? {
                    ValLoc::Gpr(g) => g,
                    ValLoc::Spill(_) => SCRATCH_GPR0,
                    ValLoc::Xmm(_) => return Err(Error::InvalidEncoding),
                };
                self.emit_op(X86Op::Lea {
                    size: OpSize::B64,
                    dst: dst_reg,
                    mem: Mem::BaseDisp {
                        base: Gpr::Rbp,
                        disp,
                    },
                })?;
                self.store_gpr(dst_reg, res_val)
            }

            InstOp::Add(lhs, rhs)
            | InstOp::Sub(lhs, rhs)
            | InstOp::And(lhs, rhs)
            | InstOp::Or(lhs, rhs)
            | InstOp::Xor(lhs, rhs) => {
                let res_val = res.ok_or(Error::InvalidEncoding)?;
                let alu_op = match op {
                    InstOp::Add(_, _) => AluOp::Add,
                    InstOp::Sub(_, _) => AluOp::Sub,
                    InstOp::And(_, _) => AluOp::And,
                    InstOp::Or(_, _) => AluOp::Or,
                    InstOp::Xor(_, _) => AluOp::Xor,
                    _ => return Err(Error::InvalidEncoding),
                };
                let size = op_size_of(inst_ty)?;
                self.load_gpr(lhs, SCRATCH_GPR0)?;
                self.load_gpr(rhs, SCRATCH_GPR1)?;
                self.emit_op(X86Op::AluRR {
                    op: alu_op,
                    size,
                    dst: SCRATCH_GPR0,
                    src: SCRATCH_GPR1,
                })?;
                self.store_gpr(SCRATCH_GPR0, res_val)
            }

            InstOp::Mul(lhs, rhs) => {
                let res_val = res.ok_or(Error::InvalidEncoding)?;
                let raw_size = op_size_of(inst_ty)?;
                let imul_size = if raw_size == OpSize::B8 {
                    OpSize::B32
                } else {
                    raw_size
                };
                self.load_gpr(lhs, SCRATCH_GPR0)?;
                self.load_gpr(rhs, SCRATCH_GPR1)?;
                self.emit_op(X86Op::ImulRR {
                    size: imul_size,
                    dst: SCRATCH_GPR0,
                    src: SCRATCH_GPR1,
                })?;
                self.store_gpr(SCRATCH_GPR0, res_val)
            }

            InstOp::Neg(v) => {
                let res_val = res.ok_or(Error::InvalidEncoding)?;
                let size = op_size_of(inst_ty)?;
                self.load_gpr(v, SCRATCH_GPR0)?;
                self.emit_op(X86Op::Neg {
                    size,
                    dst: SCRATCH_GPR0,
                })?;
                self.store_gpr(SCRATCH_GPR0, res_val)
            }

            InstOp::Not(v) => {
                let res_val = res.ok_or(Error::InvalidEncoding)?;
                self.load_gpr(v, SCRATCH_GPR0)?;
                if inst_ty == Type::Bool {
                    self.emit_op(X86Op::AluRI {
                        op: AluOp::Xor,
                        size: OpSize::B8,
                        dst: SCRATCH_GPR0,
                        imm: 1,
                    })?;
                } else {
                    let size = op_size_of(inst_ty)?;
                    self.emit_op(X86Op::Not {
                        size,
                        dst: SCRATCH_GPR0,
                    })?;
                }
                self.store_gpr(SCRATCH_GPR0, res_val)
            }

            InstOp::SDiv(lhs, rhs)
            | InstOp::UDiv(lhs, rhs)
            | InstOp::SRem(lhs, rhs)
            | InstOp::URem(lhs, rhs) => {
                let res_val = res.ok_or(Error::InvalidEncoding)?;
                let is_signed = matches!(op, InstOp::SDiv(_, _) | InstOp::SRem(_, _));
                let is_rem = matches!(op, InstOp::SRem(_, _) | InstOp::URem(_, _));
                let raw_size = op_size_of(inst_ty)?;

                self.load_gpr(lhs, Gpr::Rax)?;
                self.load_gpr(rhs, SCRATCH_GPR1)?;

                let div_size = match raw_size {
                    OpSize::B8 | OpSize::B16 => {
                        if is_signed {
                            self.emit_op(X86Op::MovsxRR {
                                dst_size: OpSize::B32,
                                src_size: raw_size,
                                dst: Gpr::Rax,
                                src: Gpr::Rax,
                            })?;
                            self.emit_op(X86Op::MovsxRR {
                                dst_size: OpSize::B32,
                                src_size: raw_size,
                                dst: SCRATCH_GPR1,
                                src: SCRATCH_GPR1,
                            })?;
                        } else {
                            self.emit_op(X86Op::MovzxRR {
                                dst_size: OpSize::B32,
                                src_size: raw_size,
                                dst: Gpr::Rax,
                                src: Gpr::Rax,
                            })?;
                            self.emit_op(X86Op::MovzxRR {
                                dst_size: OpSize::B32,
                                src_size: raw_size,
                                dst: SCRATCH_GPR1,
                                src: SCRATCH_GPR1,
                            })?;
                        }
                        OpSize::B32
                    }
                    OpSize::B32 | OpSize::B64 => raw_size,
                };

                if is_signed {
                    match div_size {
                        OpSize::B32 => self.emit_op(X86Op::Cdq)?,
                        OpSize::B64 => self.emit_op(X86Op::Cqo)?,
                        _ => return Err(Error::InvalidEncoding),
                    }
                    self.emit_op(X86Op::Idiv {
                        size: div_size,
                        divisor: SCRATCH_GPR1,
                    })?;
                } else {
                    self.emit_op(X86Op::AluRR {
                        op: AluOp::Xor,
                        size: OpSize::B32,
                        dst: Gpr::Rdx,
                        src: Gpr::Rdx,
                    })?;
                    self.emit_op(X86Op::Div {
                        size: div_size,
                        divisor: SCRATCH_GPR1,
                    })?;
                }

                let out_reg = if is_rem { Gpr::Rdx } else { Gpr::Rax };
                self.store_gpr(out_reg, res_val)
            }

            InstOp::Shl(lhs, rhs) | InstOp::LShr(lhs, rhs) | InstOp::AShr(lhs, rhs) => {
                let res_val = res.ok_or(Error::InvalidEncoding)?;
                let shift_op = match op {
                    InstOp::Shl(_, _) => ShiftOp::Shl,
                    InstOp::LShr(_, _) => ShiftOp::Shr,
                    InstOp::AShr(_, _) => ShiftOp::Sar,
                    _ => return Err(Error::InvalidEncoding),
                };
                let size = op_size_of(inst_ty)?;
                self.load_gpr(lhs, SCRATCH_GPR0)?;
                self.load_gpr(rhs, Gpr::Rcx)?;
                self.emit_op(X86Op::ShiftCl {
                    op: shift_op,
                    size,
                    dst: SCRATCH_GPR0,
                })?;
                self.store_gpr(SCRATCH_GPR0, res_val)
            }

            InstOp::FAdd(lhs, rhs)
            | InstOp::FSub(lhs, rhs)
            | InstOp::FMul(lhs, rhs)
            | InstOp::FDiv(lhs, rhs) => {
                let res_val = res.ok_or(Error::InvalidEncoding)?;
                let sse_op = match op {
                    InstOp::FAdd(_, _) => SseAluOp::Add,
                    InstOp::FSub(_, _) => SseAluOp::Sub,
                    InstOp::FMul(_, _) => SseAluOp::Mul,
                    InstOp::FDiv(_, _) => SseAluOp::Div,
                    _ => return Err(Error::InvalidEncoding),
                };
                let width = float_width_of(inst_ty)?;
                self.load_xmm(lhs, SCRATCH_XMM0, width)?;
                self.load_xmm(rhs, SCRATCH_XMM1, width)?;
                self.emit_op(X86Op::SseAluRR {
                    op: sse_op,
                    width,
                    dst: SCRATCH_XMM0,
                    src: SCRATCH_XMM1,
                })?;
                self.store_xmm(SCRATCH_XMM0, res_val, width)
            }

            InstOp::FNeg(v) => {
                let res_val = res.ok_or(Error::InvalidEncoding)?;
                let width = float_width_of(inst_ty)?;
                self.load_xmm(v, SCRATCH_XMM0, width)?;
                match width {
                    FloatWidth::F32 => {
                        self.emit_op(X86Op::MovXmmToGpr {
                            size: OpSize::B32,
                            dst: SCRATCH_GPR0,
                            src: SCRATCH_XMM0,
                        })?;
                        self.emit_op(X86Op::MovRI32 {
                            size: OpSize::B32,
                            dst: SCRATCH_GPR1,
                            imm: 0x8000_0000_u32 as i32,
                        })?;
                        self.emit_op(X86Op::AluRR {
                            op: AluOp::Xor,
                            size: OpSize::B32,
                            dst: SCRATCH_GPR0,
                            src: SCRATCH_GPR1,
                        })?;
                        self.emit_op(X86Op::MovGprToXmm {
                            size: OpSize::B32,
                            dst: SCRATCH_XMM0,
                            src: SCRATCH_GPR0,
                        })?;
                    }
                    FloatWidth::F64 => {
                        self.emit_op(X86Op::MovXmmToGpr {
                            size: OpSize::B64,
                            dst: SCRATCH_GPR0,
                            src: SCRATCH_XMM0,
                        })?;
                        self.emit_op(X86Op::MovRI64 {
                            dst: SCRATCH_GPR1,
                            imm: 0x8000_0000_0000_0000_u64,
                        })?;
                        self.emit_op(X86Op::AluRR {
                            op: AluOp::Xor,
                            size: OpSize::B64,
                            dst: SCRATCH_GPR0,
                            src: SCRATCH_GPR1,
                        })?;
                        self.emit_op(X86Op::MovGprToXmm {
                            size: OpSize::B64,
                            dst: SCRATCH_XMM0,
                            src: SCRATCH_GPR0,
                        })?;
                    }
                }
                self.store_xmm(SCRATCH_XMM0, res_val, width)
            }

            InstOp::ICmp { cc, lhs, rhs } => {
                let res_val = res.ok_or(Error::InvalidEncoding)?;
                let lty = self.val_type(lhs)?;
                let size = op_size_of(lty)?;
                self.load_gpr(lhs, SCRATCH_GPR0)?;
                self.load_gpr(rhs, SCRATCH_GPR1)?;
                self.emit_op(X86Op::AluRR {
                    op: AluOp::Cmp,
                    size,
                    dst: SCRATCH_GPR0,
                    src: SCRATCH_GPR1,
                })?;
                self.emit_op(X86Op::Setcc {
                    cc: int_cc_to_cond(cc),
                    dst: SCRATCH_GPR0,
                })?;
                self.emit_op(X86Op::MovzxRR {
                    dst_size: OpSize::B32,
                    src_size: OpSize::B8,
                    dst: SCRATCH_GPR0,
                    src: SCRATCH_GPR0,
                })?;
                self.store_gpr(SCRATCH_GPR0, res_val)
            }

            InstOp::FCmp { cc, lhs, rhs } => {
                let res_val = res.ok_or(Error::InvalidEncoding)?;
                let lty = self.val_type(lhs)?;
                let width = float_width_of(lty)?;
                self.load_xmm(lhs, SCRATCH_XMM0, width)?;
                self.load_xmm(rhs, SCRATCH_XMM1, width)?;

                match cc {
                    FloatCC::Lt => {
                        self.emit_op(X86Op::Ucomis {
                            width,
                            lhs: SCRATCH_XMM1,
                            rhs: SCRATCH_XMM0,
                        })?;
                        self.emit_op(X86Op::Setcc {
                            cc: CondCode::A,
                            dst: SCRATCH_GPR0,
                        })?;
                    }
                    FloatCC::Le => {
                        self.emit_op(X86Op::Ucomis {
                            width,
                            lhs: SCRATCH_XMM1,
                            rhs: SCRATCH_XMM0,
                        })?;
                        self.emit_op(X86Op::Setcc {
                            cc: CondCode::Ae,
                            dst: SCRATCH_GPR0,
                        })?;
                    }
                    FloatCC::Gt => {
                        self.emit_op(X86Op::Ucomis {
                            width,
                            lhs: SCRATCH_XMM0,
                            rhs: SCRATCH_XMM1,
                        })?;
                        self.emit_op(X86Op::Setcc {
                            cc: CondCode::A,
                            dst: SCRATCH_GPR0,
                        })?;
                    }
                    FloatCC::Ge => {
                        self.emit_op(X86Op::Ucomis {
                            width,
                            lhs: SCRATCH_XMM0,
                            rhs: SCRATCH_XMM1,
                        })?;
                        self.emit_op(X86Op::Setcc {
                            cc: CondCode::Ae,
                            dst: SCRATCH_GPR0,
                        })?;
                    }
                    FloatCC::Eq => {
                        self.emit_op(X86Op::Ucomis {
                            width,
                            lhs: SCRATCH_XMM0,
                            rhs: SCRATCH_XMM1,
                        })?;
                        self.emit_op(X86Op::Setcc {
                            cc: CondCode::E,
                            dst: SCRATCH_GPR0,
                        })?;
                        self.emit_op(X86Op::Setcc {
                            cc: CondCode::Np,
                            dst: SCRATCH_GPR1,
                        })?;
                        self.emit_op(X86Op::AluRR {
                            op: AluOp::And,
                            size: OpSize::B8,
                            dst: SCRATCH_GPR0,
                            src: SCRATCH_GPR1,
                        })?;
                    }
                    FloatCC::Ne => {
                        self.emit_op(X86Op::Ucomis {
                            width,
                            lhs: SCRATCH_XMM0,
                            rhs: SCRATCH_XMM1,
                        })?;
                        self.emit_op(X86Op::Setcc {
                            cc: CondCode::Ne,
                            dst: SCRATCH_GPR0,
                        })?;
                        self.emit_op(X86Op::Setcc {
                            cc: CondCode::P,
                            dst: SCRATCH_GPR1,
                        })?;
                        self.emit_op(X86Op::AluRR {
                            op: AluOp::Or,
                            size: OpSize::B8,
                            dst: SCRATCH_GPR0,
                            src: SCRATCH_GPR1,
                        })?;
                    }
                }

                self.emit_op(X86Op::MovzxRR {
                    dst_size: OpSize::B32,
                    src_size: OpSize::B8,
                    dst: SCRATCH_GPR0,
                    src: SCRATCH_GPR0,
                })?;
                self.store_gpr(SCRATCH_GPR0, res_val)
            }

            InstOp::Select {
                cond,
                then_val,
                else_val,
            } => {
                let res_val = res.ok_or(Error::InvalidEncoding)?;
                self.load_gpr(cond, SCRATCH_GPR0)?;
                self.emit_op(X86Op::TestRR {
                    size: OpSize::B8,
                    lhs: SCRATCH_GPR0,
                    rhs: SCRATCH_GPR0,
                })?;

                if inst_ty.is_float() {
                    let width = float_width_of(inst_ty)?;
                    let done_lbl = self.new_label();
                    self.load_xmm(then_val, SCRATCH_XMM0, width)?;
                    self.emit_branch_fixup(
                        X86Op::JccRel32 {
                            cc: CondCode::Ne,
                            disp: 0,
                        },
                        done_lbl,
                    )?;
                    self.load_xmm(else_val, SCRATCH_XMM0, width)?;
                    self.bind_label(done_lbl)?;
                    self.store_xmm(SCRATCH_XMM0, res_val, width)
                } else {
                    self.load_gpr(else_val, SCRATCH_GPR0)?;
                    self.load_gpr(then_val, SCRATCH_GPR1)?;
                    self.emit_op(X86Op::Cmovcc {
                        cc: CondCode::Ne,
                        size: OpSize::B64,
                        dst: SCRATCH_GPR0,
                        src: SCRATCH_GPR1,
                    })?;
                    self.store_gpr(SCRATCH_GPR0, res_val)
                }
            }

            InstOp::ZExt(v) => {
                let res_val = res.ok_or(Error::InvalidEncoding)?;
                let src_ty = self.val_type(v)?;
                let dst_size = op_size_of(inst_ty)?;
                self.load_gpr(v, SCRATCH_GPR0)?;
                match src_ty {
                    Type::Bool => {
                        self.emit_op(X86Op::MovzxRR {
                            dst_size,
                            src_size: OpSize::B8,
                            dst: SCRATCH_GPR0,
                            src: SCRATCH_GPR0,
                        })?;
                        self.emit_op(X86Op::AluRI {
                            op: AluOp::And,
                            size: OpSize::B32,
                            dst: SCRATCH_GPR0,
                            imm: 1,
                        })?;
                    }
                    Type::I8 => {
                        self.emit_op(X86Op::MovzxRR {
                            dst_size,
                            src_size: OpSize::B8,
                            dst: SCRATCH_GPR0,
                            src: SCRATCH_GPR0,
                        })?;
                    }
                    Type::I16 => {
                        self.emit_op(X86Op::MovzxRR {
                            dst_size,
                            src_size: OpSize::B16,
                            dst: SCRATCH_GPR0,
                            src: SCRATCH_GPR0,
                        })?;
                    }
                    Type::I32 => {
                        self.emit_op(X86Op::MovRR {
                            size: OpSize::B32,
                            dst: SCRATCH_GPR0,
                            src: SCRATCH_GPR0,
                        })?;
                    }
                    _ => return Err(Error::InvalidEncoding),
                }
                self.store_gpr(SCRATCH_GPR0, res_val)
            }

            InstOp::SExt(v) => {
                let res_val = res.ok_or(Error::InvalidEncoding)?;
                let src_ty = self.val_type(v)?;
                let dst_size = op_size_of(inst_ty)?;
                self.load_gpr(v, SCRATCH_GPR0)?;
                match src_ty {
                    Type::Bool => {
                        self.emit_op(X86Op::AluRI {
                            op: AluOp::And,
                            size: OpSize::B32,
                            dst: SCRATCH_GPR0,
                            imm: 1,
                        })?;
                        self.emit_op(X86Op::Neg {
                            size: dst_size,
                            dst: SCRATCH_GPR0,
                        })?;
                    }
                    Type::I8 | Type::I16 | Type::I32 => {
                        let src_size = op_size_of(src_ty)?;
                        self.emit_op(X86Op::MovsxRR {
                            dst_size,
                            src_size,
                            dst: SCRATCH_GPR0,
                            src: SCRATCH_GPR0,
                        })?;
                    }
                    _ => return Err(Error::InvalidEncoding),
                }
                self.store_gpr(SCRATCH_GPR0, res_val)
            }

            InstOp::Trunc(v) => {
                let res_val = res.ok_or(Error::InvalidEncoding)?;
                self.load_gpr(v, SCRATCH_GPR0)?;
                if inst_ty == Type::Bool {
                    self.emit_op(X86Op::AluRI {
                        op: AluOp::And,
                        size: OpSize::B32,
                        dst: SCRATCH_GPR0,
                        imm: 1,
                    })?;
                }
                self.store_gpr(SCRATCH_GPR0, res_val)
            }

            InstOp::IntToPtr(v) => {
                let res_val = res.ok_or(Error::InvalidEncoding)?;
                let src_ty = self.val_type(v)?;
                self.load_gpr(v, SCRATCH_GPR0)?;
                match src_ty {
                    Type::I8 | Type::I16 => {
                        self.emit_op(X86Op::MovzxRR {
                            dst_size: OpSize::B64,
                            src_size: op_size_of(src_ty)?,
                            dst: SCRATCH_GPR0,
                            src: SCRATCH_GPR0,
                        })?;
                    }
                    Type::I32 => {
                        self.emit_op(X86Op::MovRR {
                            size: OpSize::B32,
                            dst: SCRATCH_GPR0,
                            src: SCRATCH_GPR0,
                        })?;
                    }
                    Type::I64 => {}
                    _ => return Err(Error::InvalidEncoding),
                }
                self.store_gpr(SCRATCH_GPR0, res_val)
            }

            InstOp::PtrToInt(v) => {
                let res_val = res.ok_or(Error::InvalidEncoding)?;
                self.load_gpr(v, SCRATCH_GPR0)?;
                self.store_gpr(SCRATCH_GPR0, res_val)
            }

            InstOp::Bitcast(v) => {
                let res_val = res.ok_or(Error::InvalidEncoding)?;
                let src_ty = self.val_type(v)?;
                match (src_ty.is_float(), inst_ty.is_float()) {
                    (true, true) => {
                        let w = float_width_of(inst_ty)?;
                        self.load_xmm(v, SCRATCH_XMM0, w)?;
                        self.store_xmm(SCRATCH_XMM0, res_val, w)
                    }
                    (false, false) => {
                        self.load_gpr(v, SCRATCH_GPR0)?;
                        self.store_gpr(SCRATCH_GPR0, res_val)
                    }
                    (true, false) => {
                        let w = float_width_of(src_ty)?;
                        let gpr_size = match w {
                            FloatWidth::F32 => OpSize::B32,
                            FloatWidth::F64 => OpSize::B64,
                        };
                        self.load_xmm(v, SCRATCH_XMM0, w)?;
                        self.emit_op(X86Op::MovXmmToGpr {
                            size: gpr_size,
                            dst: SCRATCH_GPR0,
                            src: SCRATCH_XMM0,
                        })?;
                        self.store_gpr(SCRATCH_GPR0, res_val)
                    }
                    (false, true) => {
                        let w = float_width_of(inst_ty)?;
                        let gpr_size = match w {
                            FloatWidth::F32 => OpSize::B32,
                            FloatWidth::F64 => OpSize::B64,
                        };
                        self.load_gpr(v, SCRATCH_GPR0)?;
                        self.emit_op(X86Op::MovGprToXmm {
                            size: gpr_size,
                            dst: SCRATCH_XMM0,
                            src: SCRATCH_GPR0,
                        })?;
                        self.store_xmm(SCRATCH_XMM0, res_val, w)
                    }
                }
            }

            InstOp::SIToFP(v) => {
                let res_val = res.ok_or(Error::InvalidEncoding)?;
                let src_ty = self.val_type(v)?;
                let width = float_width_of(inst_ty)?;
                self.load_gpr(v, SCRATCH_GPR0)?;
                let src_size = match src_ty {
                    Type::I8 | Type::I16 => {
                        self.emit_op(X86Op::MovsxRR {
                            dst_size: OpSize::B32,
                            src_size: op_size_of(src_ty)?,
                            dst: SCRATCH_GPR0,
                            src: SCRATCH_GPR0,
                        })?;
                        OpSize::B32
                    }
                    Type::I32 => OpSize::B32,
                    Type::I64 => OpSize::B64,
                    _ => return Err(Error::InvalidEncoding),
                };
                self.emit_op(X86Op::Cvtsi2s {
                    width,
                    src_size,
                    dst: SCRATCH_XMM0,
                    src: SCRATCH_GPR0,
                })?;
                self.store_xmm(SCRATCH_XMM0, res_val, width)
            }

            InstOp::FPToSI(v) => {
                let res_val = res.ok_or(Error::InvalidEncoding)?;
                let src_ty = self.val_type(v)?;
                let width = float_width_of(src_ty)?;
                let dst_size = if inst_ty == Type::I64 {
                    OpSize::B64
                } else {
                    OpSize::B32
                };
                self.load_xmm(v, SCRATCH_XMM0, width)?;
                self.emit_op(X86Op::Cvtts2si {
                    width,
                    dst_size,
                    dst: SCRATCH_GPR0,
                    src: SCRATCH_XMM0,
                })?;
                self.store_gpr(SCRATCH_GPR0, res_val)
            }

            InstOp::FPExt(v) => {
                let res_val = res.ok_or(Error::InvalidEncoding)?;
                self.load_xmm(v, SCRATCH_XMM0, FloatWidth::F32)?;
                self.emit_op(X86Op::Cvtss2sd {
                    dst: SCRATCH_XMM0,
                    src: SCRATCH_XMM0,
                })?;
                self.store_xmm(SCRATCH_XMM0, res_val, FloatWidth::F64)
            }

            InstOp::FPTrunc(v) => {
                let res_val = res.ok_or(Error::InvalidEncoding)?;
                self.load_xmm(v, SCRATCH_XMM0, FloatWidth::F64)?;
                self.emit_op(X86Op::Cvtsd2ss {
                    dst: SCRATCH_XMM0,
                    src: SCRATCH_XMM0,
                })?;
                self.store_xmm(SCRATCH_XMM0, res_val, FloatWidth::F32)
            }

            InstOp::Load { ptr, offset } => {
                let res_val = res.ok_or(Error::InvalidEncoding)?;
                self.load_gpr(ptr, SCRATCH_GPR0)?;
                let mem = Mem::BaseDisp {
                    base: SCRATCH_GPR0,
                    disp: offset,
                };
                if inst_ty.is_float() {
                    let width = float_width_of(inst_ty)?;
                    self.emit_op(X86Op::MovSseRM {
                        width,
                        dst: SCRATCH_XMM0,
                        mem,
                    })?;
                    self.store_xmm(SCRATCH_XMM0, res_val, width)
                } else {
                    match inst_ty {
                        Type::Bool | Type::I8 => {
                            self.emit_op(X86Op::MovzxRM {
                                dst_size: OpSize::B32,
                                src_size: OpSize::B8,
                                dst: SCRATCH_GPR0,
                                mem,
                            })?;
                        }
                        Type::I16 => {
                            self.emit_op(X86Op::MovzxRM {
                                dst_size: OpSize::B32,
                                src_size: OpSize::B16,
                                dst: SCRATCH_GPR0,
                                mem,
                            })?;
                        }
                        Type::I32 => {
                            self.emit_op(X86Op::MovRM {
                                size: OpSize::B32,
                                dst: SCRATCH_GPR0,
                                mem,
                            })?;
                        }
                        Type::I64 | Type::Ptr => {
                            self.emit_op(X86Op::MovRM {
                                size: OpSize::B64,
                                dst: SCRATCH_GPR0,
                                mem,
                            })?;
                        }
                        _ => return Err(Error::Unsupported),
                    }
                    self.store_gpr(SCRATCH_GPR0, res_val)
                }
            }

            InstOp::Store { ptr, offset, val } => {
                let vty = self.val_type(val)?;
                self.load_gpr(ptr, SCRATCH_GPR0)?;
                let mem = Mem::BaseDisp {
                    base: SCRATCH_GPR0,
                    disp: offset,
                };
                if vty.is_float() {
                    let width = float_width_of(vty)?;
                    self.load_xmm(val, SCRATCH_XMM0, width)?;
                    self.emit_op(X86Op::MovSseMR {
                        width,
                        mem,
                        src: SCRATCH_XMM0,
                    })
                } else {
                    let size = op_size_of(vty)?;
                    self.load_gpr(val, SCRATCH_GPR1)?;
                    self.emit_op(X86Op::MovMR {
                        size,
                        mem,
                        src: SCRATCH_GPR1,
                    })
                }
            }

            InstOp::PtrAdd { base, offset } => {
                let res_val = res.ok_or(Error::InvalidEncoding)?;
                let oty = self.val_type(offset)?;
                self.load_gpr(base, SCRATCH_GPR0)?;
                self.load_gpr(offset, SCRATCH_GPR1)?;
                if oty == Type::I32 {
                    self.emit_op(X86Op::MovsxRR {
                        dst_size: OpSize::B64,
                        src_size: OpSize::B32,
                        dst: SCRATCH_GPR1,
                        src: SCRATCH_GPR1,
                    })?;
                }
                self.emit_op(X86Op::AluRR {
                    op: AluOp::Add,
                    size: OpSize::B64,
                    dst: SCRATCH_GPR0,
                    src: SCRATCH_GPR1,
                })?;
                self.store_gpr(SCRATCH_GPR0, res_val)
            }

            InstOp::Call { callee, args } => {
                self.lower_call(Some(callee), None, args, inst_ty, res)
            }

            InstOp::CallIndirect { callee, args } => {
                self.lower_call(None, Some(callee), args, inst_ty, res)
            }

            InstOp::Copy(v) => {
                let res_val = res.ok_or(Error::InvalidEncoding)?;
                let src = val_to_move_loc(self.val_loc(v)?);
                let dst = val_to_move_loc(self.val_loc(res_val)?);
                let kind = move_kind_of(inst_ty)?;
                self.emit_single_move(src, dst, kind)
            }
        }
    }

    fn lower_call(
        &mut self,
        direct: Option<FuncId>,
        indirect: Option<ValueId>,
        args: ValueRange,
        ret_ty: Type,
        res: Option<ValueId>,
    ) -> Result<()> {
        if let Some(callee_val) = indirect {
            let slot_disp = self.ra.indirect_call_slot.ok_or(Error::InvalidEncoding)?;
            self.load_gpr(callee_val, SCRATCH_GPR0)?;
            self.emit_op(X86Op::MovMR {
                size: OpSize::B64,
                mem: Mem::BaseDisp {
                    base: Gpr::Rbp,
                    disp: slot_disp,
                },
                src: SCRATCH_GPR0,
            })?;
        }

        let arg_vals: Vec<ValueId> = self.func.value_range(args).to_vec();
        let mut arg_types = Vec::with_capacity(arg_vals.len());
        for &v in &arg_vals {
            arg_types.push(self.val_type(v)?);
        }
        let arg_locs = classify_params(&arg_types);

        // 1. Store outgoing stack arguments to [rsp + 8 * stack_idx].
        for ((&arg_v, &arg_ty), &loc) in arg_vals.iter().zip(arg_types.iter()).zip(arg_locs.iter())
        {
            if let ArgLoc::Stack(stack_idx) = loc {
                let disp = i32::try_from(stack_idx)
                    .ok()
                    .and_then(|v| v.checked_mul(8))
                    .ok_or(Error::OutOfMemory)?;
                let src = val_to_move_loc(self.val_loc(arg_v)?);
                let kind = move_kind_of(arg_ty)?;
                self.emit_single_move(src, MoveLoc::RspStack(disp), kind)?;
            }
        }

        // 2. Marshal register arguments via parallel move resolver.
        let mut reg_moves = Vec::new();
        let mut num_xmm_args: i32 = 0;
        for ((&arg_v, &arg_ty), &loc) in arg_vals.iter().zip(arg_types.iter()).zip(arg_locs.iter())
        {
            let dst = match loc {
                ArgLoc::Gpr(g) => MoveLoc::Gpr(g),
                ArgLoc::Xmm(x) => {
                    num_xmm_args += 1;
                    MoveLoc::Xmm(x)
                }
                ArgLoc::Stack(_) => continue,
            };
            let src = val_to_move_loc(self.val_loc(arg_v)?);
            let kind = move_kind_of(arg_ty)?;
            reg_moves.push(MoveItem { src, dst, kind });
        }
        self.emit_parallel_moves(&reg_moves)?;

        // 3. System V AMD64 variadic ABI: %eax = number of XMM vector args.
        if num_xmm_args == 0 {
            self.emit_op(X86Op::AluRR {
                op: AluOp::Xor,
                size: OpSize::B32,
                dst: Gpr::Rax,
                src: Gpr::Rax,
            })?;
        } else {
            self.emit_op(X86Op::MovRI32 {
                size: OpSize::B32,
                dst: Gpr::Rax,
                imm: num_xmm_args,
            })?;
        }

        // 4. Emit direct or indirect call.
        if let Some(callee_id) = direct {
            let sym = self
                .func_syms
                .get(callee_id.index())
                .copied()
                .ok_or(Error::InvalidEncoding)?;
            self.emit_reloc_op(X86Op::CallRel32(0), sym, RelocKind::Plt32, -4)?;
        } else {
            let slot_disp = self.ra.indirect_call_slot.ok_or(Error::InvalidEncoding)?;
            self.emit_op(X86Op::MovRM {
                size: OpSize::B64,
                dst: SCRATCH_GPR1,
                mem: Mem::BaseDisp {
                    base: Gpr::Rbp,
                    disp: slot_disp,
                },
            })?;
            self.emit_op(X86Op::CallR(SCRATCH_GPR1))?;
        }

        // 5. Move return value from Rax / Xmm0 to result location.
        if let Some(res_val) = res {
            if ret_ty.is_float() {
                let width = float_width_of(ret_ty)?;
                self.store_xmm(Xmm::Xmm0, res_val, width)?;
            } else if ret_ty != Type::Void {
                self.store_gpr(Gpr::Rax, res_val)?;
            }
        }

        Ok(())
    }

    fn lower_term(&mut self, term: Terminator, next_bb: Option<BlockId>) -> Result<()> {
        match term {
            Terminator::Unreachable => self.emit_op(X86Op::Ud2),

            Terminator::Return(opt_val) => {
                if let Some(v) = opt_val {
                    if self.func.ret.is_float() {
                        let width = float_width_of(self.func.ret)?;
                        self.load_xmm(v, Xmm::Xmm0, width)?;
                    } else {
                        self.load_gpr(v, Gpr::Rax)?;
                    }
                }
                self.emit_epilogue()
            }

            Terminator::Jump { target, args } => {
                self.emit_edge_moves(target, args)?;
                if next_bb != Some(target) {
                    self.emit_branch_fixup(X86Op::JmpRel32(0), target.index())?;
                }
                Ok(())
            }

            Terminator::Branch {
                cond,
                then_bb,
                then_args,
                else_bb,
                else_args,
            } => {
                self.load_gpr(cond, SCRATCH_GPR0)?;
                self.emit_op(X86Op::TestRR {
                    size: OpSize::B8,
                    lhs: SCRATCH_GPR0,
                    rhs: SCRATCH_GPR0,
                })?;

                let then_empty = self.func.value_range(then_args).is_empty();
                let else_empty = self.func.value_range(else_args).is_empty();

                match (then_empty, else_empty) {
                    (true, true) => {
                        if next_bb == Some(then_bb) {
                            self.emit_branch_fixup(
                                X86Op::JccRel32 {
                                    cc: CondCode::E,
                                    disp: 0,
                                },
                                else_bb.index(),
                            )?;
                        } else if next_bb == Some(else_bb) {
                            self.emit_branch_fixup(
                                X86Op::JccRel32 {
                                    cc: CondCode::Ne,
                                    disp: 0,
                                },
                                then_bb.index(),
                            )?;
                        } else {
                            self.emit_branch_fixup(
                                X86Op::JccRel32 {
                                    cc: CondCode::Ne,
                                    disp: 0,
                                },
                                then_bb.index(),
                            )?;
                            self.emit_branch_fixup(X86Op::JmpRel32(0), else_bb.index())?;
                        }
                    }
                    (false, true) => {
                        self.emit_branch_fixup(
                            X86Op::JccRel32 {
                                cc: CondCode::E,
                                disp: 0,
                            },
                            else_bb.index(),
                        )?;
                        self.emit_edge_moves(then_bb, then_args)?;
                        if next_bb != Some(then_bb) {
                            self.emit_branch_fixup(X86Op::JmpRel32(0), then_bb.index())?;
                        }
                    }
                    (true, false) => {
                        self.emit_branch_fixup(
                            X86Op::JccRel32 {
                                cc: CondCode::Ne,
                                disp: 0,
                            },
                            then_bb.index(),
                        )?;
                        self.emit_edge_moves(else_bb, else_args)?;
                        if next_bb != Some(else_bb) {
                            self.emit_branch_fixup(X86Op::JmpRel32(0), else_bb.index())?;
                        }
                    }
                    (false, false) => {
                        let else_edge_lbl = self.new_label();
                        self.emit_branch_fixup(
                            X86Op::JccRel32 {
                                cc: CondCode::E,
                                disp: 0,
                            },
                            else_edge_lbl,
                        )?;
                        self.emit_edge_moves(then_bb, then_args)?;
                        self.emit_branch_fixup(X86Op::JmpRel32(0), then_bb.index())?;
                        self.bind_label(else_edge_lbl)?;
                        self.emit_edge_moves(else_bb, else_args)?;
                        if next_bb != Some(else_bb) {
                            self.emit_branch_fixup(X86Op::JmpRel32(0), else_bb.index())?;
                        }
                    }
                }
                Ok(())
            }
        }
    }

    fn patch_fixups(&mut self) -> Result<()> {
        for fixup in &self.fixups {
            let target_off = self
                .label_offsets
                .get(fixup.target_label)
                .copied()
                .flatten()
                .ok_or(Error::InvalidEncoding)?;
            let disp_i64 = (target_off as i64) - (fixup.insn_end as i64);
            let disp = i32::try_from(disp_i64).map_err(|_| Error::OutOfMemory)?;
            let patch = self
                .code
                .get_mut(fixup.patch_offset..fixup.patch_offset + 4)
                .ok_or(Error::BufferTooSmall)?;
            patch.copy_from_slice(&disp.to_le_bytes());
        }
        Ok(())
    }
}

/// Lowers a defined `volt_ir::Function` with its `RegAllocResult` into x86_64 machine code
/// and function-local ELF relocations.
pub fn lower_function(
    module: &Module,
    func: &Function,
    ra: &RegAllocResult,
    func_syms: &[SymbolId],
    data_syms: &[SymbolId],
) -> Result<LoweredFunction> {
    let mut emitter = Emitter::new(module, func, ra, func_syms, data_syms);

    emitter.emit_prologue()?;

    for (rpo_idx, &bb) in ra.rpo.iter().enumerate() {
        emitter.bind_label(bb.index())?;
        let block = func.block(bb).ok_or(Error::InvalidEncoding)?;
        for &inst_id in &block.insts {
            let inst = func.inst(inst_id).ok_or(Error::InvalidEncoding)?;
            emitter.lower_inst(inst.ty, inst.op, inst.result)?;
        }
        let next_bb = ra.rpo.get(rpo_idx + 1).copied();
        emitter.lower_term(block.term, next_bb)?;
    }

    emitter.patch_fixups()?;

    Ok(LoweredFunction {
        code: emitter.code,
        relocs: emitter.relocs,
    })
}
