//! Ergonomic SSA/CFG builder over a mutable `Function` (`alloc`-gated).

use volt_core::Id;

use crate::inst::{InstData, InstOp, Terminator, ValueDef, ValueOrigin};
use crate::module::{BasicBlock, Function};
use crate::types::{
    BlockId, DataId, FloatCC, FuncId, InstId, IntCC, StackSlot, StackSlotId, Type, ValueId,
    ValueRange,
};

#[cold]
fn capacity_panic() -> ! {
    panic!("volt-ir arena capacity exceeded")
}

#[inline]
fn alloc_id<T>(len: usize) -> Id<T> {
    let Ok(idx) = u32::try_from(len) else {
        capacity_panic();
    };
    let Some(id) = Id::from_index(idx) else {
        capacity_panic();
    };
    id
}

/// Ergonomic builder for constructing SSA instructions, blocks, and terminators inside a `Function`.
#[derive(Debug)]
pub struct FunctionBuilder<'a> {
    func: &'a mut Function,
    entry: BlockId,
    current_block: BlockId,
}

impl<'a> FunctionBuilder<'a> {
    /// Creates a builder targeting `func`.
    ///
    /// If `func` has no basic blocks yet, this automatically creates the entry block (`bb0`),
    /// populates its block parameters to match `func.params`, and positions the builder at `bb0`.
    pub fn new(func: &'a mut Function) -> Self {
        let entry = if func.blocks.is_empty() {
            let bb0: BlockId = alloc_id(0);
            let mut block = BasicBlock::new();
            let param_types_len = func.params.len();
            for i in 0..param_types_len {
                let Some(&ty) = func.params.get(i) else {
                    break;
                };
                let Ok(param_idx) = u16::try_from(i) else {
                    capacity_panic();
                };
                let val: ValueId = alloc_id(func.values.len());
                func.values.push(ValueDef {
                    ty,
                    origin: ValueOrigin::BlockParam {
                        block: bb0,
                        index: param_idx,
                    },
                });
                block.params.push(val);
            }
            func.blocks.push(block);
            bb0
        } else {
            alloc_id(0)
        };

        Self {
            func,
            entry,
            current_block: entry,
        }
    }

    /// Returns the entry block handle (`bb0`).
    #[inline]
    pub const fn entry_block(&self) -> BlockId {
        self.entry
    }

    /// Returns the entry block parameter `ValueId`s (corresponding to `func.params`).
    #[inline]
    pub fn entry_params(&self) -> &[ValueId] {
        self.func
            .blocks
            .first()
            .map_or(&[], |b| b.params.as_slice())
    }

    /// Returns the block currently receiving new instructions/terminators.
    #[inline]
    pub const fn current_block(&self) -> BlockId {
        self.current_block
    }

    /// Returns an immutable reference to the underlying `Function`.
    #[inline]
    pub fn func(&self) -> &Function {
        self.func
    }

    /// Returns a mutable reference to the underlying `Function`.
    #[inline]
    pub fn func_mut(&mut self) -> &mut Function {
        self.func
    }

    /// Creates a new empty basic block and returns its `BlockId`.
    pub fn create_block(&mut self) -> BlockId {
        let bb = alloc_id(self.func.blocks.len());
        self.func.blocks.push(BasicBlock::new());
        bb
    }

    /// Appends a block parameter of type `ty` to basic block `bb` and returns its `ValueId`.
    pub fn append_block_param(&mut self, bb: BlockId, ty: Type) -> ValueId {
        let Some(block) = self.func.blocks.get_mut(bb.index()) else {
            panic!("invalid BlockId passed to append_block_param");
        };
        let Ok(index) = u16::try_from(block.params.len()) else {
            capacity_panic();
        };
        let val: ValueId = alloc_id(self.func.values.len());
        self.func.values.push(ValueDef {
            ty,
            origin: ValueOrigin::BlockParam { block: bb, index },
        });
        block.params.push(val);
        val
    }

    /// Switches the builder's insertion point to `bb`.
    #[inline]
    pub fn switch_to_block(&mut self, bb: BlockId) {
        if bb.index() < self.func.blocks.len() {
            self.current_block = bb;
        } else {
            panic!("invalid BlockId passed to switch_to_block");
        }
    }

    /// Allocates a local stack slot in the function frame.
    pub fn alloc_stack_slot(&mut self, size: u32, align: u32) -> StackSlotId {
        let id = alloc_id(self.func.stack_slots.len());
        self.func.stack_slots.push(StackSlot { size, align });
        id
    }

    #[inline]
    fn val_ty(&self, val: ValueId) -> Type {
        self.func.value_type(val).unwrap_or(Type::Void)
    }

    #[inline]
    fn push_range(&mut self, vals: &[ValueId]) -> ValueRange {
        match self.func.push_value_range(vals) {
            Ok(r) => r,
            Err(_) => capacity_panic(),
        }
    }

    fn emit_val(&mut self, ty: Type, op: InstOp) -> ValueId {
        let inst_id: InstId = alloc_id(self.func.insts.len());
        let val_id: ValueId = alloc_id(self.func.values.len());
        self.func.values.push(ValueDef {
            ty,
            origin: ValueOrigin::Inst(inst_id),
        });
        self.func.insts.push(InstData {
            ty,
            op,
            result: Some(val_id),
        });
        let Some(block) = self.func.blocks.get_mut(self.current_block.index()) else {
            capacity_panic();
        };
        block.insts.push(inst_id);
        val_id
    }

    fn emit_void(&mut self, op: InstOp) {
        let inst_id: InstId = alloc_id(self.func.insts.len());
        self.func.insts.push(InstData {
            ty: Type::Void,
            op,
            result: None,
        });
        let Some(block) = self.func.blocks.get_mut(self.current_block.index()) else {
            capacity_panic();
        };
        block.insts.push(inst_id);
    }

    fn set_term(&mut self, term: Terminator) {
        let Some(block) = self.func.blocks.get_mut(self.current_block.index()) else {
            capacity_panic();
        };
        block.term = term;
    }

    // Constants & Addresses

    #[inline]
    pub fn iconst(&mut self, ty: Type, value: u64) -> ValueId {
        self.emit_val(ty, InstOp::ConstInt { value })
    }

    #[inline]
    pub fn f16const(&mut self, bits: u16) -> ValueId {
        self.emit_val(Type::F16, InstOp::ConstFloat { bits: bits as u64 })
    }

    #[inline]
    pub fn f32const(&mut self, bits: u32) -> ValueId {
        self.emit_val(Type::F32, InstOp::ConstFloat { bits: bits as u64 })
    }

    #[inline]
    pub fn f64const(&mut self, bits: u64) -> ValueId {
        self.emit_val(Type::F64, InstOp::ConstFloat { bits })
    }

    #[inline]
    pub fn global_addr(&mut self, data: DataId) -> ValueId {
        self.emit_val(Type::Ptr, InstOp::GlobalAddr(data))
    }

    #[inline]
    pub fn func_addr(&mut self, func: FuncId) -> ValueId {
        self.emit_val(Type::Ptr, InstOp::FuncAddr(func))
    }

    #[inline]
    pub fn stack_addr(&mut self, slot: StackSlotId) -> ValueId {
        self.emit_val(Type::Ptr, InstOp::StackAddr(slot))
    }

    // Integer ALU

    #[inline]
    pub fn add(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        let ty = self.val_ty(lhs);
        self.emit_val(ty, InstOp::Add(lhs, rhs))
    }

    #[inline]
    pub fn sub(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        let ty = self.val_ty(lhs);
        self.emit_val(ty, InstOp::Sub(lhs, rhs))
    }

    #[inline]
    pub fn mul(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        let ty = self.val_ty(lhs);
        self.emit_val(ty, InstOp::Mul(lhs, rhs))
    }

    #[inline]
    pub fn sdiv(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        let ty = self.val_ty(lhs);
        self.emit_val(ty, InstOp::SDiv(lhs, rhs))
    }

    #[inline]
    pub fn udiv(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        let ty = self.val_ty(lhs);
        self.emit_val(ty, InstOp::UDiv(lhs, rhs))
    }

    #[inline]
    pub fn srem(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        let ty = self.val_ty(lhs);
        self.emit_val(ty, InstOp::SRem(lhs, rhs))
    }

    #[inline]
    pub fn urem(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        let ty = self.val_ty(lhs);
        self.emit_val(ty, InstOp::URem(lhs, rhs))
    }

    #[inline]
    pub fn and(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        let ty = self.val_ty(lhs);
        self.emit_val(ty, InstOp::And(lhs, rhs))
    }

    #[inline]
    pub fn or(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        let ty = self.val_ty(lhs);
        self.emit_val(ty, InstOp::Or(lhs, rhs))
    }

    #[inline]
    pub fn xor(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        let ty = self.val_ty(lhs);
        self.emit_val(ty, InstOp::Xor(lhs, rhs))
    }

    #[inline]
    pub fn shl(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        let ty = self.val_ty(lhs);
        self.emit_val(ty, InstOp::Shl(lhs, rhs))
    }

    #[inline]
    pub fn lshr(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        let ty = self.val_ty(lhs);
        self.emit_val(ty, InstOp::LShr(lhs, rhs))
    }

    #[inline]
    pub fn ashr(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        let ty = self.val_ty(lhs);
        self.emit_val(ty, InstOp::AShr(lhs, rhs))
    }

    #[inline]
    pub fn neg(&mut self, val: ValueId) -> ValueId {
        let ty = self.val_ty(val);
        self.emit_val(ty, InstOp::Neg(val))
    }

    #[inline]
    pub fn not(&mut self, val: ValueId) -> ValueId {
        let ty = self.val_ty(val);
        self.emit_val(ty, InstOp::Not(val))
    }

    // Float ALU

    #[inline]
    pub fn fadd(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        let ty = self.val_ty(lhs);
        self.emit_val(ty, InstOp::FAdd(lhs, rhs))
    }

    #[inline]
    pub fn fsub(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        let ty = self.val_ty(lhs);
        self.emit_val(ty, InstOp::FSub(lhs, rhs))
    }

    #[inline]
    pub fn fmul(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        let ty = self.val_ty(lhs);
        self.emit_val(ty, InstOp::FMul(lhs, rhs))
    }

    #[inline]
    pub fn fdiv(&mut self, lhs: ValueId, rhs: ValueId) -> ValueId {
        let ty = self.val_ty(lhs);
        self.emit_val(ty, InstOp::FDiv(lhs, rhs))
    }

    #[inline]
    pub fn fneg(&mut self, val: ValueId) -> ValueId {
        let ty = self.val_ty(val);
        self.emit_val(ty, InstOp::FNeg(val))
    }

    // Comparisons & Select

    #[inline]
    pub fn icmp(&mut self, cc: IntCC, lhs: ValueId, rhs: ValueId) -> ValueId {
        self.emit_val(Type::Bool, InstOp::ICmp { cc, lhs, rhs })
    }

    #[inline]
    pub fn fcmp(&mut self, cc: FloatCC, lhs: ValueId, rhs: ValueId) -> ValueId {
        self.emit_val(Type::Bool, InstOp::FCmp { cc, lhs, rhs })
    }

    #[inline]
    pub fn select(&mut self, cond: ValueId, then_val: ValueId, else_val: ValueId) -> ValueId {
        let ty = self.val_ty(then_val);
        self.emit_val(
            ty,
            InstOp::Select {
                cond,
                then_val,
                else_val,
            },
        )
    }

    // Conversions

    #[inline]
    pub fn zext(&mut self, val: ValueId, to: Type) -> ValueId {
        self.emit_val(to, InstOp::ZExt(val))
    }

    #[inline]
    pub fn sext(&mut self, val: ValueId, to: Type) -> ValueId {
        self.emit_val(to, InstOp::SExt(val))
    }

    #[inline]
    pub fn trunc(&mut self, val: ValueId, to: Type) -> ValueId {
        self.emit_val(to, InstOp::Trunc(val))
    }

    #[inline]
    pub fn int_to_ptr(&mut self, val: ValueId) -> ValueId {
        self.emit_val(Type::Ptr, InstOp::IntToPtr(val))
    }

    #[inline]
    pub fn ptr_to_int(&mut self, val: ValueId, to: Type) -> ValueId {
        self.emit_val(to, InstOp::PtrToInt(val))
    }

    #[inline]
    pub fn bitcast(&mut self, val: ValueId, to: Type) -> ValueId {
        self.emit_val(to, InstOp::Bitcast(val))
    }

    #[inline]
    pub fn sitofp(&mut self, val: ValueId, to: Type) -> ValueId {
        self.emit_val(to, InstOp::SIToFP(val))
    }

    #[inline]
    pub fn fptosi(&mut self, val: ValueId, to: Type) -> ValueId {
        self.emit_val(to, InstOp::FPToSI(val))
    }

    #[inline]
    pub fn fpext(&mut self, val: ValueId, to: Type) -> ValueId {
        self.emit_val(to, InstOp::FPExt(val))
    }

    #[inline]
    pub fn fptrunc(&mut self, val: ValueId, to: Type) -> ValueId {
        self.emit_val(to, InstOp::FPTrunc(val))
    }

    // Memory

    #[inline]
    pub fn load(&mut self, ty: Type, ptr: ValueId, offset: i32) -> ValueId {
        self.emit_val(ty, InstOp::Load { ptr, offset })
    }

    #[inline]
    pub fn store(&mut self, ptr: ValueId, offset: i32, val: ValueId) {
        self.emit_void(InstOp::Store { ptr, offset, val });
    }

    #[inline]
    pub fn ptr_add(&mut self, base: ValueId, offset: ValueId) -> ValueId {
        self.emit_val(Type::Ptr, InstOp::PtrAdd { base, offset })
    }

    // Calls

    #[inline]
    pub fn call(&mut self, callee: FuncId, args: &[ValueId], ret_ty: Type) -> Option<ValueId> {
        let range = self.push_range(args);
        let op = InstOp::Call {
            callee,
            args: range,
        };
        if ret_ty == Type::Void {
            self.emit_void(op);
            None
        } else {
            Some(self.emit_val(ret_ty, op))
        }
    }

    #[inline]
    pub fn call_indirect(
        &mut self,
        callee: ValueId,
        args: &[ValueId],
        ret_ty: Type,
    ) -> Option<ValueId> {
        let range = self.push_range(args);
        let op = InstOp::CallIndirect {
            callee,
            args: range,
        };
        if ret_ty == Type::Void {
            self.emit_void(op);
            None
        } else {
            Some(self.emit_val(ret_ty, op))
        }
    }

    // Copy / Nop

    #[inline]
    pub fn copy(&mut self, val: ValueId) -> ValueId {
        let ty = self.val_ty(val);
        self.emit_val(ty, InstOp::Copy(val))
    }

    // Terminators

    #[inline]
    pub fn ret(&mut self, val: Option<ValueId>) {
        self.set_term(Terminator::Return(val));
    }

    #[inline]
    pub fn jump(&mut self, target: BlockId, args: &[ValueId]) {
        let range = self.push_range(args);
        self.set_term(Terminator::Jump {
            target,
            args: range,
        });
    }

    #[inline]
    pub fn branch(
        &mut self,
        cond: ValueId,
        then_bb: BlockId,
        then_args: &[ValueId],
        else_bb: BlockId,
        else_args: &[ValueId],
    ) {
        let then_range = self.push_range(then_args);
        let else_range = self.push_range(else_args);
        self.set_term(Terminator::Branch {
            cond,
            then_bb,
            then_args: then_range,
            else_bb,
            else_args: else_range,
        });
    }

    #[inline]
    pub fn unreachable(&mut self) {
        self.set_term(Terminator::Unreachable);
    }
}
