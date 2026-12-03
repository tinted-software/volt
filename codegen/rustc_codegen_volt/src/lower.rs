//! Minimal MIR -> volt IR lowering.

use rustc_attr_ir::Linkage;
use rustc_middle::mir::{
    self, BinOp, Body, CastKind, Const, ConstValue, Operand, Place, PlaceElem,
    Rvalue, StatementKind, TerminatorKind, UnOp,
};
use rustc_middle::ty::{self, Instance, Ty, TyCtxt, TypingEnv};
use rustc_target::callconv::{FnAbi, PassMode};

use volt_compiler::ir::function::{
    Arith, BinOp as VBinOp, Call, Compare, Convert, CmpOp, Function,
    Jump, Load, Opcode, Ret, Terminator, Value, ValueList,
};
use volt_compiler::ir::types::{FloatKind, IntDesc, Type, TypeKind};
use volt_compiler::target::x86_64::link::Module;

pub fn codegen_fn<'tcx>(tcx: TyCtxt<'tcx>, instance: Instance<'tcx>, linkage: Linkage) -> Function {
    let body = tcx.instance_mir(instance.def);
    let mut lower = FnLowerer::new(tcx, instance, body, linkage);
    lower.lower();
    lower.func
}

pub fn codegen_static<'tcx>(
    tcx: TyCtxt<'tcx>,
    _module: &mut Module,
    def_id: rustc_hir::def_id::DefId,
    _linkage: Linkage,
) {
    tcx.dcx().span_fatal(
        tcx.def_span(def_id),
        "statics are not supported by rustc_codegen_volt yet",
    );
}

struct FnLowerer<'tcx> {
    tcx: TyCtxt<'tcx>,
    body: &'tcx Body<'tcx>,
    func: Function,
    block_map: Vec<Option<volt_compiler::ir::function::Block>>,
    local_ptrs: Vec<Option<Value>>,
    local_tys: Vec<Ty<'tcx>>,
    fn_abi: &'tcx FnAbi<'tcx, Ty<'tcx>>,
    ptr_ty: Type,
}

impl<'tcx> FnLowerer<'tcx> {
    fn new(
        tcx: TyCtxt<'tcx>,
        instance: Instance<'tcx>,
        body: &'tcx Body<'tcx>,
        linkage: Linkage,
    ) -> Self {
        let fn_abi = tcx
            .fn_abi_of_instance(
                TypingEnv::fully_monomorphized()
                    .as_query_input((instance, ty::List::empty())),
            )
            .unwrap_or_else(|err| {
                tcx.dcx()
                    .span_fatal(body.span, format!("failed to compute fn ABI: {err:?}"))
            });
        let mut func = Function::new();
        func.is_local = matches!(linkage, Linkage::Internal);
        let ptr_ty = func.types.ptr_global();
        let nlocals = body.local_decls.len();
        FnLowerer {
            tcx,
            body,
            func,
            block_map: vec![None; body.basic_blocks.len()],
            local_ptrs: vec![None; nlocals],
            local_tys: vec![tcx.types.unit; nlocals],
            fn_abi,
            ptr_ty,
        }
    }

    fn layout(&self, ty: Ty<'tcx>) -> rustc_middle::ty::layout::TyAndLayout<'tcx> {
        self.tcx
            .layout_of(
                TypingEnv::fully_monomorphized().as_query_input(ty),
            )
            .unwrap_or_else(|err| {
                self.tcx
                    .dcx()
                    .span_fatal(self.body.span, format!("failed to compute layout: {err:?}"))
            })
    }

    fn scalar_type(&mut self, ty: Ty<'tcx>) -> Option<Type> {
        let kind = match *ty.kind() {
            ty::Int(i) => TypeKind::Int(IntDesc {
                signed: true,
                bits: i.bit_width().unwrap_or(128) as u16,
            }),
            ty::Uint(i) => TypeKind::Int(IntDesc {
                signed: false,
                bits: i.bit_width().unwrap_or(128) as u16,
            }),
            ty::Bool => TypeKind::Bool,
            ty::Char => TypeKind::Int(IntDesc {
                signed: false,
                bits: 32,
            }),
            ty::Float(ty::FloatTy::F32) => TypeKind::Float(FloatKind::F32),
            ty::Float(ty::FloatTy::F64) => TypeKind::Float(FloatKind::F64),
            ty::RawPtr(..) | ty::Ref(..) | ty::FnPtr(..) => TypeKind::Ptr(
                volt_compiler::ir::types::AddressSpace::Global,
            ),
            _ => return None,
        };
        Some(self.func.types.intern(kind))
    }

    fn byte_array_type(&mut self, size: usize) -> Type {
        let u8_ty = self.func.types.intern(TypeKind::Int(IntDesc {
            signed: false,
            bits: 8,
        }));
        self.func.types.intern(TypeKind::Array(
            volt_compiler::ir::types::ArrayDesc {
                len: size as u64,
                elem: u8_ty,
            },
        ))
    }

    fn lower(&mut self) {
        let entry = self.func.append_block();
        self.block_map[0] = Some(entry);

        // Entry ABI parameters.
        let mut abi_params = Vec::new();
        for arg in &self.fn_abi.args {
            match arg.mode {
                PassMode::Ignore => {}
                PassMode::Direct(_) => {
                    let ty = self.scalar_type(arg.layout.ty).unwrap_or_else(|| {
                        self.tcx.dcx().span_fatal(
                            self.body.span,
                            format!("unsupported ABI argument type {:?}", arg.layout.ty),
                        )
                    });
                    abi_params.push(self.func.append_block_param(entry, ty));
                }
                _ => {
                    self.tcx.dcx().span_fatal(
                        self.body.span,
                        format!("unsupported ABI argument pass mode {:?}", arg.mode),
                    );
                }
            }
        }

        // Allocate every local. Aggregates are byte arrays; fields are addressed
        // through pointer arithmetic.
        for local in self.body.local_decls.indices() {
            let ty = self.body.local_decls[local].ty;
            self.local_tys[local.index()] = ty;
            let layout = self.layout(ty);
            if layout.is_zst() {
                continue;
            }
            let elem = match self.scalar_type(ty) {
                Some(t) => t,
                None => self.byte_array_type(layout.size.bytes() as usize),
            };
            let ptr = self.func.append_inst(
                entry,
                self.ptr_ty,
                Opcode::Alloca(volt_compiler::ir::function::Alloca { elem }),
            );
            self.local_ptrs[local.index()] = Some(ptr);
        }

        // Store incoming ABI arguments into their MIR locals.
        let mut abi_index = 0;
        for (arg_index, arg) in self.fn_abi.args.iter().enumerate() {
            match arg.mode {
                PassMode::Ignore => {}
                PassMode::Direct(_) => {
                    let value = abi_params[abi_index];
                    abi_index += 1;
                    let local = mir::Local::from_usize(arg_index + 1);
                    if let Some(ptr) = self.local_ptrs[local.index()] {
                        self.func.append_store(entry, value, ptr);
                    }
                }
                _ => unreachable!(),
            }
        }

        // Lower reachable MIR blocks.
        for bb in self.body.basic_blocks.indices() {
            let block = self.block_for(bb);
            let data = &self.body[bb];
            for statement in &data.statements {
                self.statement(block, statement);
            }
            self.terminator(block, &data.terminator.kind);
        }
    }

    fn block_for(&mut self, bb: mir::BasicBlock) -> volt_compiler::ir::function::Block {
        if let Some(block) = self.block_map[bb.index()] {
            return block;
        }
        let block = self.func.append_block();
        self.block_map[bb.index()] = Some(block);
        block
    }

    fn jump(&mut self, from: volt_compiler::ir::function::Block, to: mir::BasicBlock) {
        let target = self.block_for(to);
        let args = self.empty_args();
        self.func
            .set_terminator(from, Terminator::Jump(Jump { target, args }));
    }

    fn empty_args(&mut self) -> ValueList {
        self.func.intern_values(&[])
    }

    fn ptr_add(
        &mut self,
        block: volt_compiler::ir::function::Block,
        ptr: Value,
        offset: i64,
    ) -> Value {
        let off = self
            .func
            .append_inst(block, self.ptr_ty, Opcode::Iconst(offset));
        self.func.append_inst(
            block,
            self.ptr_ty,
            Opcode::Arith(Arith {
                op: VBinOp::Add,
                lhs: ptr,
                rhs: off,
            }),
        )
    }

    fn place_addr(
        &mut self,
        block: volt_compiler::ir::function::Block,
        place: Place<'tcx>,
    ) -> Value {
        let mut ptr = self.local_ptrs[place.local.index()].unwrap_or_else(|| {
            self.tcx
                .dcx()
                .span_fatal(self.body.span, "ZST place has no address")
        });
        let mut ty = self.local_tys[place.local.index()];
        for elem in place.projection.iter() {
            match elem {
                PlaceElem::Deref => {
                    ptr = self.load_scalar(block, ptr, ty);
                    ty = match *ty.kind() {
                        ty::Ref(_, inner, _) | ty::RawPtr(inner, _) => inner,
                        _ => self.tcx.dcx().span_fatal(
                            self.body.span,
                            format!("deref of non-pointer type {ty:?}"),
                        ),
                    };
                }
                PlaceElem::Field(field, field_ty) => {
                    let layout = self.layout(ty);
                    let offset = layout.fields.offset(field.index()).bytes();
                    ptr = self.ptr_add(block, ptr, offset as i64);
                    ty = field_ty;
                }
                PlaceElem::Downcast(..) => {}
                PlaceElem::ConstantIndex { offset, min_length, from_end } => {
                    let layout = self.layout(ty);
                    let elem_size = match *ty.kind() {
                        ty::Array(elem, _) | ty::Slice(elem) => self.layout(elem).size.bytes(),
                        _ => self.tcx.dcx().span_fatal(
                            self.body.span,
                            format!("constant index on non-array type {ty:?}"),
                        ),
                    };
                    let index = if from_end {
                        min_length - offset
                    } else {
                        offset
                    };
                    ptr = self.ptr_add(block, ptr, (index * elem_size) as i64);
                    let _ = layout;
                }
                other => self.tcx.dcx().span_fatal(
                    self.body.span,
                    format!("unsupported place projection {other:?}"),
                ),
            }
        }
        ptr
    }

    fn load_scalar(
        &mut self,
        block: volt_compiler::ir::function::Block,
        ptr: Value,
        ty: Ty<'tcx>,
    ) -> Value {
        let vty = self.scalar_type(ty).unwrap_or_else(|| {
            self.tcx.dcx().span_fatal(
                self.body.span,
                format!("cannot load non-scalar type {ty:?}"),
            )
        });
        self.func.append_inst(
            block,
            vty,
            Opcode::Load(Load { ptr, volatile: false }),
        )
    }

    fn store_scalar(
        &mut self,
        block: volt_compiler::ir::function::Block,
        ptr: Value,
        value: Value,
    ) {
        self.func
            .append_store(block, value, ptr);
    }

    fn operand(
        &mut self,
        block: volt_compiler::ir::function::Block,
        operand: &Operand<'tcx>,
    ) -> Value {
        match operand {
            Operand::Copy(place) | Operand::Move(place) => {
                let ty = place.ty(&self.body.local_decls, self.tcx).ty;
                let ptr = self.place_addr(block, *place);
                self.load_scalar(block, ptr, ty)
            }
            Operand::Constant(c) => self.const_value(block, c.const_, c.const_.ty()),
            Operand::RuntimeChecks(_) => self
                .tcx
                .dcx()
                .span_fatal(self.body.span, "runtime-checks operand is not supported"),
        }
    }

    fn const_value(
        &mut self,
        block: volt_compiler::ir::function::Block,
        c: Const<'tcx>,
        ty: Ty<'tcx>,
    ) -> Value {
        let layout = self.layout(ty);
        if layout.is_zst() {
            self.tcx
                .dcx()
                .span_fatal(self.body.span, "ZST constant used as a value");
        }
        match c {
            Const::Val(value, _) => match value {
                ConstValue::Scalar(scalar) => {
                    let bits = scalar.to_bits(layout.size).unwrap_or_else(|err| {
                        self.tcx.dcx().span_fatal(
                            self.body.span,
                            format!("failed to read scalar constant: {err:?}"),
                        )
                    });
                    let vty = self.scalar_type(ty).unwrap_or_else(|| {
                        self.tcx.dcx().span_fatal(
                            self.body.span,
                            format!("unsupported constant type {ty:?}"),
                        )
                    });
                    self.func
                        .append_inst(block, vty, Opcode::Iconst(bits as i64))
                }
                ConstValue::ZeroSized => self.tcx.dcx().span_fatal(
                    self.body.span,
                    "zero-sized constant used as a value",
                ),
                other => self.tcx.dcx().span_fatal(
                    self.body.span,
                    format!("unsupported constant value {other:?}"),
                ),
            },
            Const::Ty(..) | Const::Unevaluated(..) => self.tcx.dcx().span_fatal(
                self.body.span,
                format!("unsupported constant {c:?}"),
            ),
        }
    }

    fn statement(
        &mut self,
        block: volt_compiler::ir::function::Block,
        statement: &mir::Statement<'tcx>,
    ) {
        match &statement.kind {
            StatementKind::Assign(assign) => {
                let (place, rvalue) = &**assign;
                self.assign(block, *place, rvalue);
            }
            StatementKind::StorageLive(_)
            | StatementKind::StorageDead(_)
            | StatementKind::Nop
            | StatementKind::FakeRead(_)
            | StatementKind::PlaceMention(_)
            | StatementKind::AscribeUserType { .. }
            | StatementKind::Coverage(_)
            | StatementKind::ConstEvalCounter
            | StatementKind::BackwardIncompatibleDropHint { .. } => {}
            other => self.tcx.dcx().span_fatal(
                statement.source_info.span,
                format!("unsupported MIR statement {other:?}"),
            ),
        }
    }

    fn assign(
        &mut self,
        block: volt_compiler::ir::function::Block,
        place: Place<'tcx>,
        rvalue: &Rvalue<'tcx>,
    ) {
        let place_ty = place.ty(&self.body.local_decls, self.tcx).ty;
        let value = self.rvalue(block, rvalue, place_ty);
        let ptr = self.place_addr(block, place);
        self.store_scalar(block, ptr, value);
    }

    fn rvalue(
        &mut self,
        block: volt_compiler::ir::function::Block,
        rvalue: &Rvalue<'tcx>,
        result_ty: Ty<'tcx>,
    ) -> Value {
        match rvalue {
            Rvalue::Use(operand, _) => self.operand(block, operand),
            Rvalue::CopyForDeref(place) => {
                let ty = place.ty(&self.body.local_decls, self.tcx).ty;
                let ptr = self.place_addr(block, *place);
                self.load_scalar(block, ptr, ty)
            }
            Rvalue::BinaryOp(op, operands) => {
                let lhs = self.operand(block, &operands.0);
                let rhs = self.operand(block, &operands.1);
                match op {
                    BinOp::Add
                    | BinOp::Sub
                    | BinOp::Mul
                    | BinOp::Div
                    | BinOp::Rem
                    | BinOp::BitXor
                    | BinOp::BitAnd
                    | BinOp::BitOr
                    | BinOp::Shl
                    | BinOp::Shr => {
                        let vop = match op {
                            BinOp::Add => VBinOp::Add,
                            BinOp::Sub => VBinOp::Sub,
                            BinOp::Mul => VBinOp::Mul,
                            BinOp::Div => VBinOp::Div,
                            BinOp::Rem => VBinOp::Rem,
                            BinOp::BitXor => VBinOp::BitXor,
                            BinOp::BitAnd => VBinOp::BitAnd,
                            BinOp::BitOr => VBinOp::BitOr,
                            BinOp::Shl => VBinOp::Shl,
                            BinOp::Shr => VBinOp::Shr,
                            _ => unreachable!(),
                        };
                        let ty = self.scalar_type(result_ty).unwrap();
                        self.func
                            .append_inst(block, ty, Opcode::Arith(Arith { op: vop, lhs, rhs }))
                    }
                    BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                        let op = match op {
                            BinOp::Eq => CmpOp::Eq,
                            BinOp::Ne => CmpOp::Ne,
                            BinOp::Lt => CmpOp::Lt,
                            BinOp::Le => CmpOp::Le,
                            BinOp::Gt => CmpOp::Gt,
                            BinOp::Ge => CmpOp::Ge,
                            _ => unreachable!(),
                        };
                        let bool_ty = self.func.types.intern(TypeKind::Bool);
                        self.func.append_inst(
                            block,
                            bool_ty,
                            Opcode::Icmp(Compare { op, lhs, rhs }),
                        )
                    }
                    other => self.tcx.dcx().span_fatal(
                        self.body.span,
                        format!("unsupported binary op {other:?}"),
                    ),
                }
            }
            Rvalue::Cast(kind, operand, to_ty) => {
                let value = self.operand(block, operand);
                match kind {
                    CastKind::IntToInt
                    | CastKind::PtrToPtr
                    | CastKind::FnPtrToPtr
                    | CastKind::PointerCoercion(..)
                    | CastKind::Transmute => {
                        let ty = self.scalar_type(*to_ty).unwrap_or_else(|| {
                            self.tcx.dcx().span_fatal(
                                self.body.span,
                                format!("unsupported cast target {to_ty:?}"),
                            )
                        });
                        self.func.append_inst(
                            block,
                            ty,
                            Opcode::Convert(Convert { value }),
                        )
                    }
                    other => self.tcx.dcx().span_fatal(
                        self.body.span,
                        format!("unsupported cast {other:?}"),
                    ),
                }
            }
            Rvalue::Ref(_, _, place) | Rvalue::RawPtr(_, place) => {
                self.place_addr(block, *place)
            }
            Rvalue::UnaryOp(op, operand) => {
                let value = self.operand(block, operand);
                match op {
                    UnOp::Not => {
                        let ty = self.scalar_type(result_ty).unwrap();
                        let mask = self.func.append_inst(block, ty, Opcode::Iconst(-1));
                        self.func.append_inst(
                            block,
                            ty,
                            Opcode::Arith(Arith {
                                op: VBinOp::BitXor,
                                lhs: value,
                                rhs: mask,
                            }),
                        )
                    }
                    UnOp::Neg => {
                        let ty = self.scalar_type(result_ty).unwrap();
                        let zero = self.func.append_inst(block, ty, Opcode::Iconst(0));
                        self.func.append_inst(
                            block,
                            ty,
                            Opcode::Arith(Arith {
                                op: VBinOp::Sub,
                                lhs: zero,
                                rhs: value,
                            }),
                        )
                    }
                    other => self.tcx.dcx().span_fatal(
                        self.body.span,
                        format!("unsupported unary op {other:?}"),
                    ),
                }
            }
            other => self.tcx.dcx().span_fatal(
                self.body.span,
                format!("unsupported MIR rvalue {other:?}"),
            ),
        }
    }

    fn terminator(
        &mut self,
        block: volt_compiler::ir::function::Block,
        terminator: &TerminatorKind<'tcx>,
    ) {
        match terminator {
            TerminatorKind::Goto { target, .. } => self.jump(block, *target),
            TerminatorKind::Return => self.ret(block),
            TerminatorKind::Unreachable => self.trap_loop(block),
            TerminatorKind::Call {
                func,
                args,
                destination,
                target,
                ..
            } => {
                self.call(block, func, args, *destination, *target);
            }
            TerminatorKind::SwitchInt { discr, targets } => {
                self.switch_int(block, discr, targets);
            }
            TerminatorKind::Assert { cond, target, .. } => {
                let cond = self.operand(block, cond);
                let target_block = self.block_for(*target);
                let trap_block = self.func.append_block();
                self.func.append_if(
                    block,
                    cond,
                    volt_compiler::ir::function::EdgeDesc {
                        target: target_block,
                        args: Vec::new(),
                    },
                    volt_compiler::ir::function::EdgeDesc {
                        target: trap_block,
                        args: Vec::new(),
                    },
                );
                self.trap_loop(trap_block);
            }
            TerminatorKind::Drop { place, target, .. } => {
                let place_ty = place.ty(&self.body.local_decls, self.tcx).ty;
                if place_ty.needs_drop(self.tcx, TypingEnv::fully_monomorphized()) {
                    self.tcx.dcx().span_fatal(
                        self.body.span,
                        "Drop terminators are not supported by rustc_codegen_volt yet",
                    );
                }
                self.jump(block, *target);
            }
            TerminatorKind::UnwindResume | TerminatorKind::UnwindTerminate(_) => {
                self.trap_loop(block)
            }
            other => self.tcx.dcx().span_fatal(
                self.body.span,
                format!("unsupported MIR terminator {other:?}"),
            ),
        }
    }

    fn trap_loop(&mut self, block: volt_compiler::ir::function::Block) {
        let target = self.func.append_block();
        let args = self.empty_args();
        self.func
            .set_terminator(block, Terminator::Jump(Jump { target, args }));
        let args = self.empty_args();
        self.func
            .set_terminator(target, Terminator::Jump(Jump { target, args }));
    }

    fn ret(&mut self, block: volt_compiler::ir::function::Block) {
        let ret_ty = self.body.local_decls[mir::RETURN_PLACE].ty;
        let ret = match &self.fn_abi.ret.mode {
            PassMode::Ignore => Ret::none(),
            PassMode::Direct(_) => {
                if self.layout(ret_ty).is_zst() {
                    Ret::none()
                } else {
                    let ptr = self.local_ptrs[mir::RETURN_PLACE.index()].unwrap();
                    let value = self.load_scalar(block, ptr, ret_ty);
                    Ret::one(value)
                }
            }
            _ => self.tcx.dcx().span_fatal(
                self.body.span,
                format!("unsupported return pass mode {:?}", self.fn_abi.ret.mode),
            ),
        };
        self.func.set_terminator(block, Terminator::Ret(ret));
    }

    fn switch_int(
        &mut self,
        block: volt_compiler::ir::function::Block,
        discr: &Operand<'tcx>,
        targets: &mir::SwitchTargets,
    ) {
        let value = self.operand(block, discr);
        let discr_ty = discr.ty(&self.body.local_decls, self.tcx);
        let mut current = block;
        for (val, target) in targets.iter() {
            let target_block = self.block_for(target);
            let next = self.func.append_block();
            let bool_ty = self.func.types.intern(TypeKind::Bool);
            let val_ty = self.scalar_type(discr_ty).unwrap();
            let val_const = self
                .func
                .append_inst(current, val_ty, Opcode::Iconst(val as i64));
            let c = self.func.append_inst(
                current,
                bool_ty,
                Opcode::Icmp(Compare {
                    op: CmpOp::Eq,
                    lhs: value,
                    rhs: val_const,
                }),
            );
            self.func.append_if(
                current,
                c,
                volt_compiler::ir::function::EdgeDesc {
                    target: target_block,
                    args: Vec::new(),
                },
                volt_compiler::ir::function::EdgeDesc {
                    target: next,
                    args: Vec::new(),
                },
            );
            current = next;
        }
        self.jump(current, targets.otherwise());
    }

    fn call(
        &mut self,
        block: volt_compiler::ir::function::Block,
        func: &Operand<'tcx>,
        args: &[rustc_span::Spanned<Operand<'tcx>>],
        destination: Place<'tcx>,
        target: Option<mir::BasicBlock>,
    ) {
        let func_ty = func.ty(&self.body.local_decls, self.tcx);
        let (instance, fn_abi, symbol) = match *func_ty.kind() {
            ty::FnDef(def_id, args) => {
                let instance = Instance::expect_resolve(
                    self.tcx,
                    TypingEnv::fully_monomorphized(),
                    def_id,
                    args.no_bound_vars().unwrap(),
                    self.body.span,
                );
                let fn_abi = self
                    .tcx
                    .fn_abi_of_instance(
                        TypingEnv::fully_monomorphized()
                            .as_query_input((instance, ty::List::empty())),
                    )
                    .unwrap();
                let symbol = self.tcx.symbol_name(instance).name.to_string();
                (Some(instance), fn_abi, symbol)
            }
            ty::FnPtr(..) => {
                let fn_abi = self
                    .tcx
                    .fn_abi_of_fn_ptr(
                        TypingEnv::fully_monomorphized().as_query_input((
                            func_ty.fn_sig(self.tcx),
                            ty::List::empty(),
                        )),
                    )
                    .unwrap();
                (None, fn_abi, String::new())
            }
            _ => self.tcx.dcx().span_fatal(
                self.body.span,
                format!("unsupported callee type {func_ty:?}"),
            ),
        };
        let _ = instance;

        let mut call_args = Vec::new();
        assert_eq!(fn_abi.args.len(), args.len());
        for (arg_abi, arg) in fn_abi.args.iter().zip(args.iter()) {
            let value = self.operand(block, &arg.node);
            match &arg_abi.mode {
                PassMode::Ignore => {}
                PassMode::Direct(_) => call_args.push(value),
                other => self.tcx.dcx().span_fatal(
                    self.body.span,
                    format!("unsupported argument pass mode {other:?}"),
                ),
            }
        }

        let ret_ty = destination.ty(&self.body.local_decls, self.tcx).ty;
        let args_list = self.func.intern_values(&call_args);
        let c = Call {
            symbol: self.func.intern_symbol(&symbol),
            args: args_list,
            is_variadic: fn_abi.c_variadic,
            num_fixed: fn_abi.fixed_count,
            ret_dest: None,
            ret_regs: 0,
            ret_pieces: [volt_compiler::ir::function::RetPiece::default(); 4],
            sret: false,
        };
        match &fn_abi.ret.mode {
            PassMode::Ignore => {
                self.func.append_stmt_raw(block, Opcode::Call(c));
            }
            PassMode::Direct(_) => {
                let vty = self.scalar_type(ret_ty).unwrap();
                let result = self
                    .func
                    .append_inst(block, vty, Opcode::Call(c));
                let ptr = self.place_addr(block, destination);
                self.store_scalar(block, ptr, result);
            }
            other => self.tcx.dcx().span_fatal(
                self.body.span,
                format!("unsupported return pass mode {other:?}"),
            ),
        }
        if let Some(target) = target {
            self.jump(block, target);
        } else {
            self.trap_loop(block);
        }
    }
}
