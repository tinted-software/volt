//! Minimal MIR -> volt IR lowering.

use rustc_abi::{BackendRepr, Primitive, Scalar};
use rustc_attr_ir::Linkage;
use rustc_middle::mir::{
    self, AggregateKind, BinOp, Body, CastKind, Const, ConstValue, Operand, Place, PlaceElem,
    Rvalue, StatementKind, TerminatorKind, UnOp,
};
use rustc_middle::ty::{self, EarlyBinder, Instance, Ty, TyCtxt, TypeFoldable, TypingEnv};
use rustc_target::callconv::{FnAbi, PassMode};

use volt_compiler::ir::function::{
    Arith, BinOp as VBinOp, Call, Compare, Convert, CmpOp, Function, GlobalAddr,
    Jump, Load, Opcode, Ret, RetPiece, Terminator, Value, ValueList,
};
use volt_compiler::ir::types::{FloatKind, IntDesc, Type, TypeKind};
use volt_compiler::target::x86_64::link::{DataReloc, Module};

pub fn codegen_fn<'tcx>(
    tcx: TyCtxt<'tcx>,
    instance: Instance<'tcx>,
    linkage: Linkage,
    module: &mut Module,
) -> Function {
    let body = tcx.instance_mir(instance.def);
    let mut lower = FnLowerer::new(tcx, instance, body, linkage, module);
    lower.lower();
    lower.func
}

pub fn codegen_static<'tcx>(
    tcx: TyCtxt<'tcx>,
    module: &mut Module,
    def_id: rustc_hir::def_id::DefId,
    _linkage: Linkage,
) {
    use rustc_middle::mir::interpret::GlobalAlloc;

    let instance = Instance::mono(tcx, def_id);
    let symbol = tcx.symbol_name(instance).name.to_string();
    let alloc = tcx.eval_static_initializer(def_id).unwrap_or_else(|err| {
        tcx.dcx()
            .span_fatal(tcx.def_span(def_id), format!("failed to evaluate static: {err:?}"))
    });
    let inner = alloc.inner();
    let bytes = inner
        .inspect_with_uninit_and_ptr_outside_interpreter(0..inner.len())
        .to_vec();
    let mut relocs = Vec::new();
    for (offset, prov) in inner.provenance().ptrs().iter() {
        let alloc_id = prov.alloc_id();
        let target = match tcx.global_alloc(alloc_id) {
            GlobalAlloc::Function { instance } => tcx.symbol_name(instance).name.to_string(),
            GlobalAlloc::Static(def_id) => {
                tcx.symbol_name(Instance::mono(tcx, def_id)).name.to_string()
            }
            other => tcx.dcx().span_fatal(
                tcx.def_span(def_id),
                format!("unsupported static relocation target {other:?}"),
            ),
        };
        relocs.push(DataReloc {
            off: offset.bytes() as usize,
            symbol: target,
        });
    }
    if inner.mutability.is_mut() {
        module.add_writable_relocs(&symbol, bytes, relocs);
    } else {
        module.add_data_relocs(&symbol, bytes, relocs);
    }
}

struct FnLowerer<'tcx, 'a> {
    tcx: TyCtxt<'tcx>,
    instance: Instance<'tcx>,
    body: &'tcx Body<'tcx>,
    func: Function,
    block_map: Vec<Option<volt_compiler::ir::function::Block>>,
    local_ptrs: Vec<Option<Value>>,
    local_tys: Vec<Ty<'tcx>>,
    fn_abi: &'tcx FnAbi<'tcx, Ty<'tcx>>,
    ptr_ty: Type,
    sret: Option<Value>,
    module: &'a mut Module,
}

impl<'tcx, 'a> FnLowerer<'tcx, 'a> {
    fn new(
        tcx: TyCtxt<'tcx>,
        instance: Instance<'tcx>,
        body: &'tcx Body<'tcx>,
        linkage: Linkage,
        module: &'a mut Module,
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
            instance,
            body,
            func,
            block_map: vec![None; body.basic_blocks.len()],
            local_ptrs: vec![None; nlocals],
            local_tys: vec![tcx.types.unit; nlocals],
            fn_abi,
            ptr_ty,
            sret: None,
            module,
        }
    }

    fn layout(&self, ty: Ty<'tcx>) -> rustc_middle::ty::layout::TyAndLayout<'tcx> {
        let ty = self.mono(ty);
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

    fn mono<T>(&self, value: T) -> T
    where
        T: TypeFoldable<rustc_middle::ty::TyCtxt<'tcx>> + Copy,
    {
        self.instance.instantiate_mir_and_normalize_erasing_regions(
            self.tcx,
            TypingEnv::fully_monomorphized(),
            EarlyBinder::bind(self.tcx, value),
        )
    }

    fn abi_scalar_type(&mut self, scalar: Scalar) -> Type {
        let primitive = match scalar {
            Scalar::Initialized { value, .. } | Scalar::Union { value } => value,
        };
        let kind = match primitive {
            Primitive::Bool => TypeKind::Bool,
            Primitive::Int(integer, signed) => TypeKind::Int(IntDesc {
                signed,
                bits: integer.size().bits() as u16,
            }),
            Primitive::Float(float) => match float {
                rustc_abi::Float::F32 => TypeKind::Float(FloatKind::F32),
                rustc_abi::Float::F64 => TypeKind::Float(FloatKind::F64),
                other => self.tcx.dcx().span_fatal(
                    self.body.span,
                    format!("unsupported ABI float {other:?}"),
                ),
            },
            Primitive::Pointer(_) => {
                TypeKind::Ptr(volt_compiler::ir::types::AddressSpace::Global)
            }
        };
        self.func.types.intern(kind)
    }

    fn abi_param_types(&mut self, arg: &rustc_target::callconv::ArgAbi<'tcx, Ty<'tcx>>) -> Vec<Type> {
        match &arg.mode {
            PassMode::Ignore => Vec::new(),
            PassMode::Direct(_) => match arg.layout.backend_repr {
                BackendRepr::Scalar(scalar) => vec![self.abi_scalar_type(scalar)],
                other => self.tcx.dcx().span_fatal(
                    self.body.span,
                    format!("unsupported ABI argument representation {other:?}"),
                ),
            },
            PassMode::Pair(_, _) => match arg.layout.backend_repr {
                BackendRepr::ScalarPair { a, b, .. } => {
                    vec![self.abi_scalar_type(a), self.abi_scalar_type(b)]
                }
                other => self.tcx.dcx().span_fatal(
                    self.body.span,
                    format!("unsupported ABI pair representation {other:?}"),
                ),
            },
            other => self.tcx.dcx().span_fatal(
                self.body.span,
                format!("unsupported ABI argument pass mode {other:?}"),
            ),
        }
    }

    fn scalar_piece(&mut self, scalar: Scalar, offset: rustc_abi::Size) -> RetPiece {
        let primitive = match scalar {
            Scalar::Initialized { value, .. } | Scalar::Union { value } => value,
        };
        let (fp, bytes) = match primitive {
            Primitive::Bool => (false, 1),
            Primitive::Int(integer, _) => (false, integer.size().bytes()),
            Primitive::Float(float) => (true, float.size().bytes()),
            Primitive::Pointer(_) => (false, 8),
        };
        RetPiece {
            fp,
            offset: offset.bytes() as u8,
            bytes: bytes as u8,
        }
    }

    fn scalar_type(&mut self, ty: Ty<'tcx>) -> Option<Type> {
        let kind = match *ty.kind() {
            ty::Int(i) => TypeKind::Int(IntDesc {
                signed: true,
                bits: i
                    .bit_width()
                    .unwrap_or(self.tcx.data_layout.pointer_size().bits() as u64)
                    as u16,
            }),
            ty::Uint(i) => TypeKind::Int(IntDesc {
                signed: false,
                bits: i
                    .bit_width()
                    .unwrap_or(self.tcx.data_layout.pointer_size().bits() as u64)
                    as u16,
            }),
            ty::Bool => TypeKind::Bool,
            ty::Char => TypeKind::Int(IntDesc {
                signed: false,
                bits: 32,
            }),
            ty::Float(ty::FloatTy::F32) => TypeKind::Float(FloatKind::F32),
            ty::Float(ty::FloatTy::F64) => TypeKind::Float(FloatKind::F64),
            ty::Ref(_, pointee, _) | ty::RawPtr(pointee, _)
                if pointee.is_sized(self.tcx, TypingEnv::fully_monomorphized()) =>
            {
                TypeKind::Ptr(volt_compiler::ir::types::AddressSpace::Global)
            }
            ty::Ref(..) | ty::RawPtr(..) => return None,
            ty::FnPtr(..) => TypeKind::Ptr(volt_compiler::ir::types::AddressSpace::Global),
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

        if matches!(self.fn_abi.ret.mode, PassMode::Indirect { .. }) {
            let sret = self.func.append_block_param(entry, self.ptr_ty);
            self.sret = Some(sret);
        }

        // Entry ABI parameters.
        let mut abi_params = Vec::new();
        for arg in &self.fn_abi.args {
            for ty in self.abi_param_types(arg) {
                abi_params.push(self.func.append_block_param(entry, ty));
            }
        }

        // Allocate every local. Aggregates are byte arrays; fields are addressed
        // through pointer arithmetic.
        for local in self.body.local_decls.indices() {
            let ty = self.mono(self.body.local_decls[local].ty);
            self.local_tys[local.index()] = ty;
            let layout = self.layout(ty);
            if layout.is_zst() {
                let u8_ty = self.func.types.intern(TypeKind::Int(IntDesc {
                    signed: false,
                    bits: 8,
                }));
                let ptr = self.func.append_inst(
                    entry,
                    self.ptr_ty,
                    Opcode::Alloca(volt_compiler::ir::function::Alloca { elem: u8_ty }),
                );
                self.local_ptrs[local.index()] = Some(ptr);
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
        for (arg_index, arg) in self
            .fn_abi
            .args
            .iter()
            .enumerate()
            .take(self.body.arg_count)
        {
            let local = mir::Local::from_usize(arg_index + 1);
            let Some(ptr) = self.local_ptrs[local.index()] else {
                continue;
            };
            match &arg.mode {
                PassMode::Ignore => {}
                PassMode::Direct(_) => {
                    let value = abi_params[abi_index];
                    abi_index += 1;
                    self.func.append_store(entry, value, ptr);
                }
                PassMode::Pair(_, _) => {
                    let a = abi_params[abi_index];
                    let b = abi_params[abi_index + 1];
                    abi_index += 2;
                    self.func.append_store(entry, a, ptr);
                    let b_offset = match arg.layout.backend_repr {
                        BackendRepr::ScalarPair { b_offset, .. } => b_offset.bytes(),
                        _ => unreachable!(),
                    };
                    let b_ptr = self.ptr_add(entry, ptr, b_offset as i64);
                    self.func.append_store(entry, b, b_ptr);
                }
                other => self.tcx.dcx().span_fatal(
                    self.body.span,
                    format!("unsupported ABI argument pass mode {other:?}"),
                ),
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
        let mut layout = self.layout(ty);
        for elem in place.projection.iter() {
            match elem {
                PlaceElem::Deref => {
                    ptr = match layout.backend_repr {
                        BackendRepr::Scalar(_) => self.load_scalar(block, ptr, ty),
                        BackendRepr::ScalarPair { .. } => {
                            let ptr_ty = self.func.types.intern(TypeKind::Int(IntDesc {
                                signed: false,
                                bits: 64,
                            }));
                            self.func.append_inst(
                                block,
                                ptr_ty,
                                Opcode::Load(Load { ptr, volatile: false }),
                            )
                        }
                        other => self.tcx.dcx().span_fatal(
                            self.body.span,
                            format!("unsupported deref representation {other:?}"),
                        ),
                    };
                    ty = match *ty.kind() {
                        ty::Ref(_, inner, _) | ty::RawPtr(inner, _) => inner,
                        _ => self.tcx.dcx().span_fatal(
                            self.body.span,
                            format!("deref of non-pointer type {ty:?}"),
                        ),
                    };
                    layout = self.layout(ty);
                }
                PlaceElem::Field(field, field_ty) => {
                    let offset = layout.fields.offset(field.index()).bytes();
                    ptr = self.ptr_add(block, ptr, offset as i64);
                    ty = field_ty;
                    layout = self.layout(ty);
                }
                PlaceElem::Downcast(_, variant) => {
                    layout = layout.for_variant(
                        &rustc_middle::ty::layout::LayoutCx::new(
                            self.tcx,
                            TypingEnv::fully_monomorphized(),
                        ),
                        variant,
                    );
                }
                PlaceElem::ConstantIndex { offset, min_length, from_end } => {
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
            let layout = self.layout(ty);
            match layout.backend_repr {
                BackendRepr::Scalar(scalar) => self.abi_scalar_type(scalar),
                other => self.tcx.dcx().span_fatal(
                    self.body.span,
                    format!("cannot load non-scalar type {ty:?} ({other:?})"),
                ),
            }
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
                let ty = self.mono(place.ty(&self.body.local_decls, self.tcx).ty);
                let ptr = self.place_addr(block, *place);
                self.load_scalar(block, ptr, ty)
            }
            Operand::Constant(c) => {
                let ty = self.mono(c.const_.ty());
                self.const_value(block, c.const_, ty)
            }
            Operand::RuntimeChecks(checks) => {
                let bool_ty = self.func.types.intern(TypeKind::Bool);
                let value = checks.value(self.tcx.sess) as i64;
                self.func
                    .append_inst(block, bool_ty, Opcode::Iconst(value))
            }
        }
    }

    fn anon_allocation_symbol(&mut self, alloc_id: rustc_middle::mir::interpret::AllocId) -> String {
        use rustc_middle::mir::interpret::GlobalAlloc;

        use std::sync::atomic::{AtomicUsize, Ordering};
        static ANON_COUNTER: AtomicUsize = AtomicUsize::new(0);
        let id = ANON_COUNTER.fetch_add(1, Ordering::Relaxed);
        let name = format!(".Lvolt_anon_{id}");
        let alloc = match self.tcx.global_alloc(alloc_id) {
            GlobalAlloc::Memory(alloc) => alloc,
            other => self.tcx.dcx().span_fatal(
                self.body.span,
                format!("unsupported anonymous allocation {other:?}"),
            ),
        };
        let inner = alloc.inner();
        let bytes = inner
            .inspect_with_uninit_and_ptr_outside_interpreter(0..inner.len())
            .to_vec();
        if !inner.provenance().ptrs().is_empty() {
            self.tcx.dcx().span_fatal(
                self.body.span,
                "relocations in anonymous constants are not supported yet",
            );
        }
        if inner.mutability.is_mut() {
            self.module.add_writable(&name, bytes);
        } else {
            self.module.add_data(&name, bytes);
        }
        name
    }

    fn const_value(
        &mut self,
        block: volt_compiler::ir::function::Block,
        c: Const<'tcx>,
        ty: Ty<'tcx>,
    ) -> Value {
        let c = self.mono(c);
        let ty = self.mono(ty);
        let layout = self.layout(ty);
        if layout.is_zst() {
            self.tcx
                .dcx()
                .span_fatal(self.body.span, "ZST constant used as a value");
        }
        let value = match c {
            Const::Val(value, _) => value,
            other => other
                .eval(
                    self.tcx,
                    TypingEnv::fully_monomorphized(),
                    self.body.span,
                )
                .unwrap_or_else(|err| {
                    self.tcx.dcx().span_fatal(
                        self.body.span,
                        format!("failed to evaluate constant: {err:?}"),
                    )
                }),
        };
        match value {
            ConstValue::Scalar(scalar) => {
                    if let Ok(int) = scalar.try_to_scalar_int() {
                        let bits = int.to_bits(layout.size);
                        let vty = self.scalar_type(ty).unwrap_or_else(|| {
                            match layout.backend_repr {
                                BackendRepr::Scalar(scalar) => self.abi_scalar_type(scalar),
                                other => self.tcx.dcx().span_fatal(
                                    self.body.span,
                                    format!(
                                        "unsupported constant type {ty:?} ({other:?})"
                                    ),
                                ),
                            }
                        });
                        return self
                            .func
                            .append_inst(block, vty, Opcode::Iconst(bits as i64));
                    }
                    let pointer = scalar.to_pointer(&self.tcx.data_layout);
                    let pointer = pointer.into_pointer_or_addr().unwrap_or_else(|addr| {
                        self.tcx.dcx().span_fatal(
                            self.body.span,
                            format!("unsupported absolute pointer constant {addr:?}"),
                        )
                    });
                    let (provenance, offset) = pointer.into_raw_parts();
                    let alloc_id = provenance.alloc_id();
                    let symbol = match self.tcx.global_alloc(alloc_id) {
                        rustc_middle::mir::interpret::GlobalAlloc::Function { instance } => {
                            self.tcx.symbol_name(instance).name.to_string()
                        }
                        rustc_middle::mir::interpret::GlobalAlloc::Static(def_id) => self
                            .tcx
                            .symbol_name(Instance::mono(self.tcx, def_id))
                            .name
                            .to_string(),
                        other => self.tcx.dcx().span_fatal(
                            self.body.span,
                            format!("unsupported constant pointer target {other:?}"),
                        ),
                    };
                    let symbol = self.func.intern_symbol(&symbol);
                    let base = self.func.append_inst(
                        block,
                        self.ptr_ty,
                        Opcode::GlobalAddr(GlobalAddr {
                            symbol,
                            via_got: false,
                        }),
                    );
                    if offset.bytes() == 0 {
                        base
                    } else {
                        self.ptr_add(block, base, offset.bytes() as i64)
                    }
                }
                ConstValue::ZeroSized => self.tcx.dcx().span_fatal(
                    self.body.span,
                    "zero-sized constant used as a value",
                ),
            ConstValue::Indirect { alloc_id, offset } => {
                let scalar = match layout.backend_repr {
                    BackendRepr::Scalar(scalar) => scalar,
                    other => self.tcx.dcx().span_fatal(
                        self.body.span,
                        format!("unsupported indirect constant {other:?}"),
                    ),
                };
                let ty = self.abi_scalar_type(scalar);
                let symbol = self.anon_allocation_symbol(alloc_id);
                let symbol = self.func.intern_symbol(&symbol);
                let mut ptr = self.func.append_inst(
                    block,
                    self.ptr_ty,
                    Opcode::GlobalAddr(GlobalAddr { symbol, via_got: false }),
                );
                if offset.bytes() != 0 {
                    ptr = self.ptr_add(block, ptr, offset.bytes() as i64);
                }
                self.func.append_inst(
                    block,
                    ty,
                    Opcode::Load(Load { ptr, volatile: false }),
                )
            }
            other => self.tcx.dcx().span_fatal(
                self.body.span,
                format!("unsupported constant value {other:?}"),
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
            StatementKind::SetDiscriminant { place, variant_index } => {
                let ty = self.mono(place.ty(&self.body.local_decls, self.tcx).ty);
                let ptr = self.place_addr(block, **place);
                self.write_discriminant(block, ptr, ty, *variant_index);
            }
            StatementKind::Intrinsic(intrinsic) => match &**intrinsic {
                mir::NonDivergingIntrinsic::Assume(_) => {}
                mir::NonDivergingIntrinsic::CopyNonOverlapping(copy) => {
                    let src = self.operand(block, &copy.src);
                    let dst = self.operand(block, &copy.dst);
                    let count = self.operand(block, &copy.count);
                    let src_ty = self.mono(copy.src.ty(&self.body.local_decls, self.tcx));
                    let pointee = match *src_ty.kind() {
                        ty::RawPtr(pointee, _) | ty::Ref(_, pointee, _) => pointee,
                        _ => self.tcx.dcx().span_fatal(
                            self.body.span,
                            format!("copy_nonoverlapping source type {src_ty:?}"),
                        ),
                    };
                    let elem_size = self.layout(pointee).size.bytes();
                    let bytes = if elem_size == 1 {
                        count
                    } else {
                        let usize_ty = self.func.types.intern(TypeKind::Int(IntDesc {
                            signed: false,
                            bits: 64,
                        }));
                        let size = self
                            .func
                            .append_inst(block, usize_ty, Opcode::Iconst(elem_size as i64));
                        self.func.append_inst(
                            block,
                            usize_ty,
                            Opcode::Arith(Arith {
                                op: VBinOp::Mul,
                                lhs: count,
                                rhs: size,
                            }),
                        )
                    };
                    self.func.append_void_call(block, "memcpy", &[dst, src, bytes]);
                }
            },
        }
    }

    fn copy_bytes(
        &mut self,
        block: volt_compiler::ir::function::Block,
        dst: Value,
        src: Value,
        mut size: usize,
    ) {
        let mut offset = 0usize;
        for (bytes, bits) in [(8usize, 64u16), (4, 32), (2, 16), (1, 8)] {
            let ty = self.func.types.intern(TypeKind::Int(IntDesc {
                signed: false,
                bits,
            }));
            while size >= bytes {
                let s = self.ptr_add(block, src, offset as i64);
                let d = self.ptr_add(block, dst, offset as i64);
                let value =
                    self.func
                        .append_inst(block, ty, Opcode::Load(Load { ptr: s, volatile: false }));
                self.func.append_store(block, value, d);
                offset += bytes;
                size -= bytes;
            }
        }
        assert_eq!(size, 0);
    }

    fn write_discriminant(
        &mut self,
        block: volt_compiler::ir::function::Block,
        ptr: Value,
        ty: Ty<'tcx>,
        variant: rustc_abi::VariantIdx,
    ) {
        let layout = self.layout(ty);
        let rustc_abi::Variants::Multiple { tag, tag_field, .. } = &layout.variants else {
            return;
        };
        let tag = *tag;
        let offset = layout.fields.offset(tag_field.index()).bytes();
        let tag_ty = self.abi_scalar_type(tag);
        let value = match self.tcx.tag_for_variant(
            TypingEnv::fully_monomorphized().as_query_input((ty, variant)),
        ) {
            Some(tag_value) => {
                let bits = tag_value.to_bits(tag_value.size());
                self.func
                    .append_inst(block, tag_ty, Opcode::Iconst(bits as i64))
            }
            // Untagged variant of a niche-encoded enum: the payload itself
            // encodes the variant (any value outside the niche tags), so
            // there is nothing to write. Writing a constant would corrupt
            // the tag and misclassify the variant.
            None => return,
        };
        let tag_ptr = self.ptr_add(block, ptr, offset as i64);
        self.func.append_store(block, value, tag_ptr);
    }

    fn assign(
        &mut self,
        block: volt_compiler::ir::function::Block,
        place: Place<'tcx>,
        rvalue: &Rvalue<'tcx>,
    ) {
        let place_ty = self.mono(place.ty(&self.body.local_decls, self.tcx).ty);
        let place_layout = self.layout(place_ty);
        if place_layout.is_zst() {
            return;
        }
        if let Rvalue::Cast(_, operand, _) = rvalue
            && !matches!(place_layout.backend_repr, BackendRepr::Scalar(_))
            && let Operand::Copy(source) | Operand::Move(source) = operand
        {
            let source_ty = self.mono(source.ty(&self.body.local_decls, self.tcx).ty);
            let source_layout = self.layout(source_ty);
            let dst = self.place_addr(block, place);
            let src = self.place_addr(block, *source);
            match (source_layout.backend_repr, place_layout.backend_repr) {
                (BackendRepr::ScalarPair { .. }, BackendRepr::ScalarPair { .. }) => {
                    self.copy_bytes(block, dst, src, place_layout.size.bytes() as usize);
                    return;
                }
                (BackendRepr::ScalarPair { .. }, BackendRepr::Scalar(_)) => {
                    let ty = self.abi_scalar_type(match place_layout.backend_repr {
                        BackendRepr::Scalar(scalar) => scalar,
                        _ => unreachable!(),
                    });
                    let value = self.func.append_inst(
                        block,
                        ty,
                        Opcode::Load(Load { ptr: src, volatile: false }),
                    );
                    self.func.append_store(block, value, dst);
                    return;
                }
                _ => {}
            }
        }
        if let Rvalue::Use(operand, _) = rvalue
            && !matches!(place_layout.backend_repr, BackendRepr::Scalar(_))
        {
            match operand {
                Operand::Copy(source) | Operand::Move(source) => {
                    let dst = self.place_addr(block, place);
                    let src = self.place_addr(block, *source);
                    self.copy_bytes(block, dst, src, place_layout.size.bytes() as usize);
                    return;
                }
                Operand::Constant(c) => {
                    let c = self.mono(c.const_);
                    let c = match c {
                        Const::Val(value, _) => value,
                        other => other
                            .eval(
                                self.tcx,
                                TypingEnv::fully_monomorphized(),
                                self.body.span,
                            )
                            .unwrap_or_else(|err| {
                                self.tcx.dcx().span_fatal(
                                    self.body.span,
                                    format!("failed to evaluate constant: {err:?}"),
                                )
                            }),
                    };
                    if let ConstValue::Indirect { alloc_id, offset } = c {
                        let dst = self.place_addr(block, place);
                        let symbol = self.anon_allocation_symbol(alloc_id);
                        let symbol = self.func.intern_symbol(&symbol);
                        let mut src = self.func.append_inst(
                            block,
                            self.ptr_ty,
                            Opcode::GlobalAddr(GlobalAddr { symbol, via_got: false }),
                        );
                        if offset.bytes() != 0 {
                            src = self.ptr_add(block, src, offset.bytes() as i64);
                        }
                        self.copy_bytes(block, dst, src, place_layout.size.bytes() as usize);
                        return;
                    }
                }
                _ => {}
            }
        }
        if let Rvalue::Use(Operand::Constant(c), _) = rvalue {
            let c = self.mono(c.const_);
            if let Const::Val(ConstValue::Slice { alloc_id, meta }, _) = c {
                let ptr = self.place_addr(block, place);
                let symbol = self.anon_allocation_symbol(alloc_id);
                let symbol = self.func.intern_symbol(&symbol);
                let data = self.func.append_inst(
                    block,
                    self.ptr_ty,
                    Opcode::GlobalAddr(GlobalAddr { symbol, via_got: false }),
                );
                self.func.append_store(block, data, ptr);
                let layout = self.layout(place_ty);
                let b_offset = match layout.backend_repr {
                    BackendRepr::ScalarPair { b_offset, .. } => b_offset.bytes(),
                    _ => 8,
                };
                let usize_ty = self.func.types.intern(TypeKind::Int(IntDesc {
                    signed: false,
                    bits: 64,
                }));
                let len = self
                    .func
                    .append_inst(block, usize_ty, Opcode::Iconst(meta as i64));
                let len_ptr = self.ptr_add(block, ptr, b_offset as i64);
                self.func.append_store(block, len, len_ptr);
                return;
            }
        }
        if let Rvalue::Aggregate(kind, operands) = rvalue {
            let kind = &**kind;
            let ptr = self.place_addr(block, place);
            let layout = self.layout(place_ty);
            let variant_layout = match kind {
                AggregateKind::Adt(_, variant, _, _, _) => {
                    layout.for_variant(
                        &rustc_middle::ty::layout::LayoutCx::new(
                            self.tcx,
                            TypingEnv::fully_monomorphized(),
                        ),
                        *variant,
                    )
                }
                _ => layout,
            };
            for (index, operand) in operands.iter().enumerate() {
                let field_ty = self.mono(operand.ty(&self.body.local_decls, self.tcx));
                let field_layout = self.layout(field_ty);
                if field_layout.is_zst() {
                    continue;
                }
                let offset = match kind {
                    AggregateKind::Array(_) => index * field_layout.size.bytes() as usize,
                    AggregateKind::Tuple | AggregateKind::Adt(..) => {
                        variant_layout.fields.offset(index).bytes() as usize
                    }
                    AggregateKind::RawPtr(pointee, _) => {
                        if index == 0
                            || pointee.is_sized(
                                self.tcx,
                                TypingEnv::fully_monomorphized(),
                            )
                        {
                            0
                        } else {
                            match layout.backend_repr {
                                BackendRepr::ScalarPair { b_offset, .. } => {
                                    b_offset.bytes() as usize
                                }
                                _ => 0,
                            }
                        }
                    }
                    other => self.tcx.dcx().span_fatal(
                        self.body.span,
                        format!("unsupported aggregate kind {other:?}"),
                    ),
                };
                let field_ptr = if offset == 0 {
                    ptr
                } else {
                    self.ptr_add(block, ptr, offset as i64)
                };
                match field_layout.backend_repr {
                    BackendRepr::Scalar(scalar) => {
                        let abi_ty = self.abi_scalar_type(scalar);
                        let value = self.operand_as_abi(block, operand, abi_ty, 0);
                        self.func.append_store(block, value, field_ptr);
                    }
                    _ => match operand {
                        Operand::Copy(source) | Operand::Move(source) => {
                            let src = self.place_addr(block, *source);
                            self.copy_bytes(
                                block,
                                field_ptr,
                                src,
                                field_layout.size.bytes() as usize,
                            );
                        }
                        Operand::Constant(c) => {
                            let c = self.mono(c.const_);
                            let cv = match c {
                                Const::Val(value, _) => value,
                                other => other
                                    .eval(
                                        self.tcx,
                                        TypingEnv::fully_monomorphized(),
                                        self.body.span,
                                    )
                                    .unwrap_or_else(|err| {
                                        self.tcx.dcx().span_fatal(
                                            self.body.span,
                                            format!("failed to evaluate constant: {err:?}"),
                                        )
                                    }),
                            };
                            if let ConstValue::Indirect { alloc_id, offset } = cv {
                                let symbol = self.anon_allocation_symbol(alloc_id);
                                let symbol = self.func.intern_symbol(&symbol);
                                let mut src = self.func.append_inst(
                                    block,
                                    self.ptr_ty,
                                    Opcode::GlobalAddr(GlobalAddr {
                                        symbol,
                                        via_got: false,
                                    }),
                                );
                                if offset.bytes() != 0 {
                                    src = self.ptr_add(block, src, offset.bytes() as i64);
                                }
                                self.copy_bytes(
                                    block,
                                    field_ptr,
                                    src,
                                    field_layout.size.bytes() as usize,
                                );
                            } else {
                                self.tcx.dcx().span_fatal(
                                    self.body.span,
                                    format!(
                                        "unsupported aggregate field constant {field_ty:?}: {cv:?}"
                                    ),
                                );
                            }
                        }
                        other => self.tcx.dcx().span_fatal(
                            self.body.span,
                            format!(
                                "unsupported aggregate field {field_ty:?} from {other:?}"
                            ),
                        ),
                    },
                }
            }
            if let AggregateKind::Adt(_, variant, _, _, _) = kind {
                self.write_discriminant(block, ptr, place_ty, *variant);
            }
            return;
        }
        let value = self.rvalue(block, rvalue, place_ty);
        let ptr = self.place_addr(block, place);
        self.store_scalar(block, ptr, value);
        if let Rvalue::BinaryOp(
            BinOp::AddWithOverflow
            | BinOp::SubWithOverflow
            | BinOp::MulWithOverflow
,
            _,
        ) = rvalue
            && let BackendRepr::ScalarPair { b_offset, .. } = place_layout.backend_repr
        {
            let bool_ty = self.func.types.intern(TypeKind::Bool);
            let flag = self.func.append_inst(block, bool_ty, Opcode::Iconst(0));
            let flag_ptr = self.ptr_add(block, ptr, b_offset.bytes() as i64);
            self.func.append_store(block, flag, flag_ptr);
        }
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
                let ty = self.mono(place.ty(&self.body.local_decls, self.tcx).ty);
                let ptr = self.place_addr(block, *place);
                self.load_scalar(block, ptr, ty)
            }
            Rvalue::BinaryOp(op, operands) => {
                let lhs = self.operand(block, &operands.0);
                let rhs = self.operand(block, &operands.1);
                match op {
                    BinOp::Add
                    | BinOp::AddUnchecked
                    | BinOp::Sub
                    | BinOp::SubUnchecked
                    | BinOp::Mul
                    | BinOp::MulUnchecked
                    | BinOp::MulWithOverflow
                    | BinOp::AddWithOverflow
                    | BinOp::SubWithOverflow
                    | BinOp::Div
                    | BinOp::Rem
                    | BinOp::BitXor
                    | BinOp::BitAnd
                    | BinOp::BitOr
                    | BinOp::Shl
                    | BinOp::ShlUnchecked
                    | BinOp::Shr
                    | BinOp::ShrUnchecked => {
                        let vop = match op {
                            BinOp::Add | BinOp::AddUnchecked => VBinOp::Add,
                            BinOp::Sub | BinOp::SubUnchecked => VBinOp::Sub,
                            BinOp::Mul | BinOp::MulUnchecked | BinOp::MulWithOverflow => {
                                VBinOp::Mul
                            }
                            BinOp::AddWithOverflow => VBinOp::Add,
                            BinOp::SubWithOverflow => VBinOp::Sub,
                            BinOp::Div => VBinOp::Div,
                            BinOp::Rem => VBinOp::Rem,
                            BinOp::BitXor => VBinOp::BitXor,
                            BinOp::BitAnd => VBinOp::BitAnd,
                            BinOp::BitOr => VBinOp::BitOr,
                            BinOp::Shl | BinOp::ShlUnchecked => VBinOp::Shl,
                            BinOp::Shr | BinOp::ShrUnchecked => VBinOp::Shr,
                            _ => unreachable!(),
                        };
                        let ty = self.scalar_type(result_ty).unwrap_or_else(|| {
                            let operand_ty =
                                self.mono(operands.0.ty(&self.body.local_decls, self.tcx));
                            self.scalar_type(operand_ty).unwrap()
                        });
                        self.func
                            .append_inst(block, ty, Opcode::Arith(Arith { op: vop, lhs, rhs }))
                    }
                    BinOp::Offset => {
                        let result_ty = self.scalar_type(result_ty).unwrap();
                        let lhs_ty = self.mono(operands.0.ty(&self.body.local_decls, self.tcx));
                        let pointee = match *lhs_ty.kind() {
                            ty::RawPtr(pointee, _) | ty::Ref(_, pointee, _) => pointee,
                            _ => self.tcx.dcx().span_fatal(
                                self.body.span,
                                format!("offset on non-pointer type {lhs_ty:?}"),
                            ),
                        };
                        let elem_size = self.layout(pointee).size.bytes();
                        let scaled = if elem_size == 1 {
                            rhs
                        } else {
                            let size = self.func.append_inst(
                                block,
                                result_ty,
                                Opcode::Iconst(elem_size as i64),
                            );
                            self.func.append_inst(
                                block,
                                result_ty,
                                Opcode::Arith(Arith {
                                    op: VBinOp::Mul,
                                    lhs: rhs,
                                    rhs: size,
                                }),
                            )
                        };
                        self.func.append_inst(
                            block,
                            result_ty,
                            Opcode::Arith(Arith {
                                op: VBinOp::Add,
                                lhs,
                                rhs: scaled,
                            }),
                        )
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
                let source_ty = self.mono(operand.ty(&self.body.local_decls, self.tcx));
                let source_layout = self.layout(source_ty);
                let target_layout = self.layout(*to_ty);
                if matches!(source_layout.backend_repr, BackendRepr::ScalarPair { .. })
                    && let BackendRepr::Scalar(target_scalar) = target_layout.backend_repr
                    && let Operand::Copy(place) | Operand::Move(place) = operand
                {
                    let ptr = self.place_addr(block, *place);
                    let ty = self.abi_scalar_type(target_scalar);
                    return self.func.append_inst(
                        block,
                        ty,
                        Opcode::Load(Load { ptr, volatile: false }),
                    );
                }
                if let Operand::Constant(c) = operand {
                    let c = self.mono(c.const_);
                    if let Const::Val(ConstValue::Slice { alloc_id, .. }, _) = c {
                        let symbol = self.anon_allocation_symbol(alloc_id);
                        let symbol = self.func.intern_symbol(&symbol);
                        return self.func.append_inst(
                            block,
                            self.ptr_ty,
                            Opcode::GlobalAddr(GlobalAddr {
                                symbol,
                                via_got: false,
                            }),
                        );
                    }
                }
                let value = self.operand(block, operand);
                match kind {
                    CastKind::IntToInt
                    | CastKind::PtrToPtr
                    | CastKind::FnPtrToPtr
                    | CastKind::PointerCoercion(..)
                    | CastKind::BoxDerefTransmute
                    | CastKind::Transmute => {
                        if matches!(to_ty.kind(), ty::Bool) {
                            let bool_ty = self.func.types.intern(TypeKind::Bool);
                            let zero = self.func.append_inst(
                                block,
                                self.func.value_type(value),
                                Opcode::Iconst(0),
                            );
                            return self.func.append_inst(
                                block,
                                bool_ty,
                                Opcode::Icmp(Compare {
                                    op: CmpOp::Ne,
                                    lhs: value,
                                    rhs: zero,
                                }),
                            );
                        }
                        let ty = self.scalar_type(*to_ty).unwrap_or_else(|| {
                            let layout = self.layout(*to_ty);
                            match layout.backend_repr {
                                BackendRepr::Scalar(scalar) => self.abi_scalar_type(scalar),
                                other => self.tcx.dcx().span_fatal(
                                    self.body.span,
                                    format!(
                                        "unsupported cast target {to_ty:?} ({other:?})"
                                    ),
                                ),
                            }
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
                if matches!(op, UnOp::PtrMetadata) {
                    let operand_ty = self.mono(operand.ty(&self.body.local_decls, self.tcx));
                    let layout = self.layout(operand_ty);
                    let usize_ty = self.func.types.intern(TypeKind::Int(IntDesc {
                        signed: false,
                        bits: 64,
                    }));
                    match layout.backend_repr {
                        BackendRepr::ScalarPair { b_offset, .. } => {
                            if let Operand::Constant(c) = operand {
                                let c = self.mono(c.const_);
                                if let Const::Val(ConstValue::Slice { meta, .. }, _) = c {
                                    return self.func.append_inst(
                                        block,
                                        usize_ty,
                                        Opcode::Iconst(meta as i64),
                                    );
                                }
                            }
                            let (Operand::Copy(place) | Operand::Move(place)) = operand else {
                                self.tcx.dcx().span_fatal(
                                    self.body.span,
                                    "PtrMetadata on a non-place operand is not supported",
                                )
                            };
                            let ptr = self.place_addr(block, *place);
                            let meta_ptr = self.ptr_add(block, ptr, b_offset.bytes() as i64);
                            return self.func.append_inst(
                                block,
                                usize_ty,
                                Opcode::Load(Load {
                                    ptr: meta_ptr,
                                    volatile: false,
                                }),
                            );
                        }
                        BackendRepr::Scalar(_) => {
                            // Metadata of a thin pointer is a ZST.
                            return self.func.append_inst(
                                block,
                                usize_ty,
                                Opcode::Iconst(0),
                            );
                        }
                        other => self.tcx.dcx().span_fatal(
                            self.body.span,
                            format!("unsupported PtrMetadata layout {other:?}"),
                        ),
                    }
                }
                let value = self.operand(block, operand);
                match op {
                    UnOp::Not => {
                        let ty = self.scalar_type(result_ty).unwrap();
                        if matches!(self.func.types.type_kind(ty), TypeKind::Bool) {
                            let zero = self.func.append_inst(block, ty, Opcode::Iconst(0));
                            let bool_ty = self.func.types.intern(TypeKind::Bool);
                            self.func.append_inst(
                                block,
                                bool_ty,
                                Opcode::Icmp(Compare {
                                    op: CmpOp::Eq,
                                    lhs: value,
                                    rhs: zero,
                                }),
                            )
                        } else {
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
            Rvalue::Discriminant(place) => {
                let ptr = self.place_addr(block, *place);
                let place_ty = self.mono(place.ty(&self.body.local_decls, self.tcx).ty);
                let layout = self.layout(place_ty);
                let result_ty = self.scalar_type(result_ty).unwrap_or_else(|| {
                    let layout = self.layout(result_ty);
                    match layout.backend_repr {
                        BackendRepr::Scalar(scalar) => self.abi_scalar_type(scalar),
                        other => self.tcx.dcx().span_fatal(
                            self.body.span,
                            format!("unsupported discriminant type {other:?}"),
                        ),
                    }
                });
                let (tag, tag_field, variants) = match &layout.variants {
                    rustc_abi::Variants::Single { .. } => {
                        return self.func.append_inst(
                            block,
                            result_ty,
                            Opcode::Iconst(0),
                        );
                    }
                    rustc_abi::Variants::Multiple { tag, tag_field, variants, .. } => {
                        (*tag, tag_field.index(), variants)
                    }
                    rustc_abi::Variants::Empty => self.tcx.dcx().span_fatal(
                        self.body.span,
                        "discriminant of an uninhabited type",
                    ),
                };
                let offset = layout.fields.offset(tag_field).bytes();
                let tag_ptr = self.ptr_add(block, ptr, offset as i64);
                let tag_ty = self.abi_scalar_type(tag);
                let tag_value = self.func.append_inst(
                    block,
                    tag_ty,
                    Opcode::Load(Load { ptr: tag_ptr, volatile: false }),
                );

                let mut default = None;
                let mut tagged = Vec::new();
                for (variant, _variant_layout) in variants.iter_enumerated() {
                    let Some(discr) = place_ty.discriminant_for_variant(self.tcx, variant) else {
                        continue;
                    };
                    let discr_value = self.func.append_inst(
                        block,
                        result_ty,
                        Opcode::Iconst(discr.val as i64),
                    );
                    let variant_tag = self.tcx.tag_for_variant(
                        TypingEnv::fully_monomorphized()
                            .as_query_input((place_ty, variant)),
                    );
                    match variant_tag {
                        Some(tag_scalar) => {
                            let bits = tag_scalar.to_bits(tag_scalar.size());
                            let tag_const = self.func.append_inst(
                                block,
                                tag_ty,
                                Opcode::Iconst(bits as i64),
                            );
                            let bool_ty = self.func.types.intern(TypeKind::Bool);
                            let cond = self.func.append_inst(
                                block,
                                bool_ty,
                                Opcode::Icmp(Compare {
                                    op: CmpOp::Eq,
                                    lhs: tag_value,
                                    rhs: tag_const,
                                }),
                            );
                            tagged.push((cond, discr_value));
                        }
                        None => default = Some(discr_value),
                    }
                }
                let mut current = default.unwrap_or_else(|| {
                    self.func
                        .append_inst(block, result_ty, Opcode::Iconst(0))
                });
                for (cond, value) in tagged {
                    current = self.func.append_inst(
                        block,
                        result_ty,
                        Opcode::Select(volt_compiler::ir::function::Select {
                            cond,
                            then: value,
                            else_: current,
                        }),
                    );
                }
                current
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
            TerminatorKind::Assert {
                cond, expected, target, ..
            } => {
                let value = self.operand(block, cond);
                // Branch on `cond == expected` (MIR asserts panic when the
                // condition does not match the expected value).
                let bool_ty = self.func.types.intern(TypeKind::Bool);
                let expected_value =
                    self.func
                        .append_inst(block, bool_ty, Opcode::Iconst(*expected as i64));
                let cond = self.func.append_inst(
                    block,
                    bool_ty,
                    Opcode::Icmp(Compare {
                        op: CmpOp::Eq,
                        lhs: value,
                        rhs: expected_value,
                    }),
                );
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
                let place_ty = self.mono(place.ty(&self.body.local_decls, self.tcx).ty);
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
        let ret_ty = self.mono(self.body.local_decls[mir::RETURN_PLACE].ty);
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
            PassMode::Indirect { .. } => {
                let sret = self.sret.unwrap();
                let ptr = self.local_ptrs[mir::RETURN_PLACE.index()].unwrap();
                let size = self.layout(ret_ty).size.bytes() as usize;
                self.copy_bytes(block, sret, ptr, size);
                Ret::none()
            }
            PassMode::Pair(_, _) => {
                let ptr = self.local_ptrs[mir::RETURN_PLACE.index()].unwrap();
                let (a, b, b_offset) = match self.fn_abi.ret.layout.backend_repr {
                    BackendRepr::ScalarPair { a, b, b_offset } => (a, b, b_offset),
                    _ => unreachable!(),
                };
                let a_ty = self.abi_scalar_type(a);
                let b_ty = self.abi_scalar_type(b);
                let a = self.func.append_inst(
                    block,
                    a_ty,
                    Opcode::Load(Load { ptr, volatile: false }),
                );
                let b_ptr = self.ptr_add(block, ptr, b_offset.bytes() as i64);
                let b = self.func.append_inst(
                    block,
                    b_ty,
                    Opcode::Load(Load { ptr: b_ptr, volatile: false }),
                );
                Ret::many(&[a, b])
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
        let discr_ty = self.mono(discr.ty(&self.body.local_decls, self.tcx));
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

    fn operand_as_abi(
        &mut self,
        block: volt_compiler::ir::function::Block,
        operand: &Operand<'tcx>,
        abi_ty: Type,
        offset: usize,
    ) -> Value {
        if let Operand::Constant(c) = operand {
            let c = self.mono(c.const_);
            let c = match c {
                Const::Val(value, _) => value,
                other => other
                    .eval(
                        self.tcx,
                        TypingEnv::fully_monomorphized(),
                        self.body.span,
                    )
                    .unwrap_or_else(|err| {
                        self.tcx.dcx().span_fatal(
                            self.body.span,
                            format!("failed to evaluate constant: {err:?}"),
                        )
                    }),
            };
            if let ConstValue::Slice { alloc_id, meta } = c {
                let symbol = self.anon_allocation_symbol(alloc_id);
                let symbol = self.func.intern_symbol(&symbol);
                return if offset == 0 {
                    self.func.append_inst(
                        block,
                        self.ptr_ty,
                        Opcode::GlobalAddr(GlobalAddr { symbol, via_got: false }),
                    )
                } else {
                    self.func
                        .append_inst(block, abi_ty, Opcode::Iconst(meta as i64))
                };
            }
            if let ConstValue::Indirect { alloc_id, offset: base } = c {
                let symbol = self.anon_allocation_symbol(alloc_id);
                let symbol = self.func.intern_symbol(&symbol);
                let mut ptr = self.func.append_inst(
                    block,
                    self.ptr_ty,
                    Opcode::GlobalAddr(GlobalAddr { symbol, via_got: false }),
                );
                let total = base.bytes() as usize + offset;
                if total != 0 {
                    ptr = self.ptr_add(block, ptr, total as i64);
                }
                return self.func.append_inst(
                    block,
                    abi_ty,
                    Opcode::Load(Load { ptr, volatile: false }),
                );
            }
        }
        match operand {
            Operand::Copy(place) | Operand::Move(place) => {
                let ptr = self.place_addr(block, *place);
                let ptr = if offset == 0 {
                    ptr
                } else {
                    self.ptr_add(block, ptr, offset as i64)
                };
                self.func.append_inst(
                    block,
                    abi_ty,
                    Opcode::Load(Load { ptr, volatile: false }),
                )
            }
            Operand::Constant(_) => self.operand(block, operand),
            Operand::RuntimeChecks(checks) => {
                let bool_ty = self.func.types.intern(TypeKind::Bool);
                let value = checks.value(self.tcx.sess) as i64;
                self.func
                    .append_inst(block, bool_ty, Opcode::Iconst(value))
            }
        }
    }

    fn codegen_intrinsic(
        &mut self,
        block: volt_compiler::ir::function::Block,
        name: rustc_span::Symbol,
        args: &[rustc_span::Spanned<Operand<'tcx>>],
        destination: Place<'tcx>,
        target: Option<mir::BasicBlock>,
    ) -> bool {
        use rustc_span::sym;

        match name {
            sym::cold_path => {}
            sym::integer_max | sym::integer_min => {
                let a = self.operand(block, &args[0].node);
                let b = self.operand(block, &args[1].node);
                let ty = self.mono(args[0].node.ty(&self.body.local_decls, self.tcx));
                let signed = matches!(ty.kind(), ty::Int(_));
                let _ = signed;
                let op = if name == sym::integer_max {
                    CmpOp::Gt
                } else {
                    CmpOp::Lt
                };
                let bool_ty = self.func.types.intern(TypeKind::Bool);
                let cond = self.func.append_inst(
                    block,
                    bool_ty,
                    Opcode::Icmp(Compare { op, lhs: a, rhs: b }),
                );
                let value = self.func.append_inst(
                    block,
                    self.func.value_type(a),
                    Opcode::Select(volt_compiler::ir::function::Select {
                        cond,
                        then: a,
                        else_: b,
                    }),
                );
                let ptr = self.place_addr(block, destination);
                self.func.append_store(block, value, ptr);
            }
            sym::write_bytes | sym::volatile_set_memory => {
                let dst = self.operand(block, &args[0].node);
                let val = self.operand(block, &args[1].node);
                let count = self.operand(block, &args[2].node);
                let dst_ty = self.mono(args[0].node.ty(&self.body.local_decls, self.tcx));
                let pointee = match *dst_ty.kind() {
                    ty::RawPtr(pointee, _) | ty::Ref(_, pointee, _) => pointee,
                    _ => self.tcx.dcx().span_fatal(
                        self.body.span,
                        format!("write_bytes destination type {dst_ty:?}"),
                    ),
                };
                let elem_size = self.layout(pointee).size.bytes();
                let count = if elem_size == 1 {
                    count
                } else {
                    let usize_ty = self.func.types.intern(TypeKind::Int(IntDesc {
                        signed: false,
                        bits: 64,
                    }));
                    let size = self
                        .func
                        .append_inst(block, usize_ty, Opcode::Iconst(elem_size as i64));
                    self.func.append_inst(
                        block,
                        usize_ty,
                        Opcode::Arith(Arith {
                            op: VBinOp::Mul,
                            lhs: count,
                            rhs: size,
                        }),
                    )
                };
                self.func.append_void_call(block, "memset", &[dst, val, count]);
            }
            sym::ctpop => {
                let arg = self.operand(block, &args[0].node);
                let arg_ty = self.mono(args[0].node.ty(&self.body.local_decls, self.tcx));
                let u64_ty = self.func.types.intern(TypeKind::Int(IntDesc {
                    signed: false,
                    bits: 64,
                }));
                let mut x = if self.layout(arg_ty).size.bytes() == 8 {
                    arg
                } else {
                    self.func
                        .append_inst(block, u64_ty, Opcode::Convert(Convert { value: arg }))
                };
                let c = |v: i64| Opcode::Iconst(v);
                let bin = |op: VBinOp, lhs: Value, rhs: Value| Opcode::Arith(Arith {
                    op,
                    lhs,
                    rhs,
                });
                let iconst = |this: &mut Self, v: i64| {
                    this.func.append_inst(block, u64_ty, c(v))
                };
                let one = iconst(self, 1);
                let m1 = iconst(self, 0x5555555555555555u64 as i64);
                let t = self.func.append_inst(
                    block,
                    u64_ty,
                    bin(VBinOp::Shr, x, one),
                );
                let t = self.func.append_inst(
                    block,
                    u64_ty,
                    bin(VBinOp::BitAnd, t, m1),
                );
                x = self.func.append_inst(
                    block,
                    u64_ty,
                    bin(VBinOp::Sub, x, t),
                );
                let m2 = iconst(self, 0x3333333333333333u64 as i64);
                let two = iconst(self, 2);
                let a = self.func.append_inst(
                    block,
                    u64_ty,
                    bin(VBinOp::BitAnd, x, m2),
                );
                let b = self.func.append_inst(
                    block,
                    u64_ty,
                    bin(VBinOp::Shr, x, two),
                );
                let b = self.func.append_inst(
                    block,
                    u64_ty,
                    bin(VBinOp::BitAnd, b, m2),
                );
                x = self.func.append_inst(
                    block,
                    u64_ty,
                    bin(VBinOp::Add, a, b),
                );
                let four = iconst(self, 4);
                let m4 = iconst(self, 0x0f0f0f0f0f0f0f0f);
                let t = self.func.append_inst(
                    block,
                    u64_ty,
                    bin(VBinOp::Shr, x, four),
                );
                let t = self.func.append_inst(
                    block,
                    u64_ty,
                    bin(VBinOp::Add, x, t),
                );
                x = self.func.append_inst(
                    block,
                    u64_ty,
                    bin(VBinOp::BitAnd, t, m4),
                );
                let m8 = iconst(self, 0x0101010101010101);
                let x = self.func.append_inst(
                    block,
                    u64_ty,
                    bin(VBinOp::Mul, x, m8),
                );
                let shift = iconst(self, 56);
                let x = self.func.append_inst(
                    block,
                    u64_ty,
                    bin(VBinOp::Shr, x, shift),
                );
                let ret_ty = self.mono(destination.ty(&self.body.local_decls, self.tcx).ty);
                let ret_ty = self.scalar_type(ret_ty).unwrap_or(u64_ty);
                let x = if ret_ty == u64_ty {
                    x
                } else {
                    self.func
                        .append_inst(block, ret_ty, Opcode::Convert(Convert { value: x }))
                };
                let ptr = self.place_addr(block, destination);
                self.func.append_store(block, x, ptr);
            }
            _ => return false,
        }
        if let Some(target) = target {
            self.jump(block, target);
        }
        true
    }

    fn call(
        &mut self,
        block: volt_compiler::ir::function::Block,
        func: &Operand<'tcx>,
        args: &[rustc_span::Spanned<Operand<'tcx>>],
        destination: Place<'tcx>,
        target: Option<mir::BasicBlock>,
    ) {
        let func_ty = self.mono(func.ty(&self.body.local_decls, self.tcx));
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
        if symbol.contains("precondition_check") {
            if let Some(target) = target {
                self.jump(block, target);
            }
            return;
        }

        if let Some(instance) = instance
            && let ty::InstanceKind::Intrinsic(_) = instance.def
            && let Some(def) = self.tcx.intrinsic(instance.def_id())
            && let ty::Intrinsic::Rustc(name) = def.name
        {
            if self.codegen_intrinsic(block, name, args, destination, target) {
                return;
            }
            self.tcx.dcx().span_fatal(
                self.body.span,
                format!("unsupported intrinsic `{name}`"),
            );
        }

        let mut call_args = Vec::new();
        let indirect_return = matches!(fn_abi.ret.mode, PassMode::Indirect { .. });
        if indirect_return {
            call_args.push(self.place_addr(block, destination));
        }
        for (arg_index, arg_abi) in fn_abi.args.iter().enumerate() {
            if let Some(arg) = args.get(arg_index) {
                let types = self.abi_param_types(arg_abi);
                match &arg_abi.mode {
                    PassMode::Ignore => {}
                    PassMode::Direct(_) => {
                        call_args.push(self.operand_as_abi(block, &arg.node, types[0], 0));
                    }
                    PassMode::Pair(_, _) => {
                        let b_offset = match arg_abi.layout.backend_repr {
                            BackendRepr::ScalarPair { b_offset, .. } => b_offset.bytes(),
                            _ => unreachable!(),
                        };
                        call_args.push(self.operand_as_abi(block, &arg.node, types[0], 0));
                        call_args.push(self.operand_as_abi(
                            block,
                            &arg.node,
                            types[1],
                            b_offset as usize,
                        ));
                    }
                    other => self.tcx.dcx().span_fatal(
                        self.body.span,
                        format!("unsupported argument pass mode {other:?}"),
                    ),
                }
            } else {
                // Implicit `#[track_caller]` location argument. The callee only
                // reads it on a panic path, so pass a null pointer for now.
                call_args.push(
                    self.func
                        .append_inst(block, self.ptr_ty, Opcode::Iconst(0)),
                );
            }
        }

        let ret_ty = self.mono(destination.ty(&self.body.local_decls, self.tcx).ty);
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
                let vty = self.scalar_type(ret_ty).unwrap_or_else(|| {
                    match fn_abi.ret.layout.backend_repr {
                        BackendRepr::Scalar(scalar) => self.abi_scalar_type(scalar),
                        other => self.tcx.dcx().span_fatal(
                            self.body.span,
                            format!("unsupported direct return {other:?}"),
                        ),
                    }
                });
                let result = self
                    .func
                    .append_inst(block, vty, Opcode::Call(c));
                let ptr = self.place_addr(block, destination);
                self.store_scalar(block, ptr, result);
            }
            PassMode::Indirect { .. } => {
                let mut c = c;
                c.sret = true;
                self.func.append_stmt_raw(block, Opcode::Call(c));
            }
            PassMode::Pair(_, _) => {
                let (a, b, b_offset) = match fn_abi.ret.layout.backend_repr {
                    BackendRepr::ScalarPair { a, b, b_offset } => (a, b, b_offset),
                    _ => unreachable!(),
                };
                let mut c = c;
                c.ret_dest = Some(self.place_addr(block, destination));
                c.ret_regs = 2;
                c.ret_pieces = [
                    self.scalar_piece(a, rustc_abi::Size::ZERO),
                    self.scalar_piece(b, b_offset),
                    RetPiece::default(),
                    RetPiece::default(),
                ];
                self.func.append_stmt_raw(block, Opcode::Call(c));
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
