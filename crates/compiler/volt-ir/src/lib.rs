//! Unified `#![no_std]` SSA/CFG Intermediate Representation for CPU and GPU/SIMT targets.
//!
//! Uses compact `volt_core::Id<T>` handles for cache-friendly, pointer-free SoA storage.

#![no_std]

#[cfg(any(feature = "alloc", test))]
extern crate alloc;

pub mod fmt;
pub mod inst;
pub mod types;

#[cfg(any(feature = "alloc", test))]
pub mod builder;
#[cfg(any(feature = "alloc", test))]
pub mod module;
#[cfg(any(feature = "alloc", test))]
pub mod verify;

pub use inst::{InstData, InstOp, Terminator, ValueDef, ValueOrigin};
pub use types::{
    BlockId, BlockTag, CallConv, DataId, DataKind, DataReloc, DataTag, ExecutionModel, FloatCC,
    FuncId, FuncTag, InstId, InstTag, IntCC, Linkage, StackSlot, StackSlotId, StackSlotTag,
    SymbolTarget, Type, ValueId, ValueRange, ValueTag,
};

#[cfg(any(feature = "alloc", test))]
pub use builder::FunctionBuilder;
#[cfg(any(feature = "alloc", test))]
pub use module::{BasicBlock, DataObject, Function, Module};
#[cfg(any(feature = "alloc", test))]
pub use verify::{VerifyError, verify_function, verify_module};

#[cfg(test)]
mod tests {
    use alloc::format;
    use alloc::vec;
    use alloc::vec::Vec;
    use volt_core::Result;

    use super::*;

    #[test]
    fn type_helpers_and_cc() {
        assert_eq!(Type::Void.size_bytes(), 0);
        assert_eq!(Type::Bool.size_bytes(), 1);
        assert_eq!(Type::I8.size_bytes(), 1);
        assert_eq!(Type::I16.size_bytes(), 2);
        assert_eq!(Type::F16.size_bytes(), 2);
        assert_eq!(Type::I32.size_bytes(), 4);
        assert_eq!(Type::F32.size_bytes(), 4);
        assert_eq!(Type::I64.size_bytes(), 8);
        assert_eq!(Type::F64.size_bytes(), 8);
        assert_eq!(Type::Ptr.size_bytes(), 8);

        assert_eq!(Type::Void.align_bytes(), 1);
        assert_eq!(Type::I16.align_bytes(), 2);
        assert_eq!(Type::F32.align_bytes(), 4);
        assert_eq!(Type::Ptr.align_bytes(), 8);

        assert!(Type::I32.is_int());
        assert!(!Type::Bool.is_int());
        assert!(Type::Bool.is_int_or_bool());
        assert!(Type::F16.is_float());
        assert!(Type::F64.is_float());
        assert!(Type::Ptr.is_ptr());
        assert_eq!(Type::Bool.bit_width(), 1);
        assert_eq!(Type::Ptr.bit_width(), 64);

        assert_eq!(IntCC::Slt.invert(), IntCC::Sge);
        assert_eq!(IntCC::Slt.swap_operands(), IntCC::Sgt);
        assert_eq!(IntCC::Ule.invert(), IntCC::Ugt);
        assert_eq!(IntCC::Ule.swap_operands(), IntCC::Uge);
        assert_eq!(FloatCC::Lt.swap_operands(), FloatCC::Gt);
    }

    #[test]
    fn inst_uses_rewrite_and_effects() -> Result<()> {
        let v0 = ValueId::from_index(0).ok_or(volt_core::Error::OutOfMemory)?;
        let v1 = ValueId::from_index(1).ok_or(volt_core::Error::OutOfMemory)?;
        let v2 = ValueId::from_index(2).ok_or(volt_core::Error::OutOfMemory)?;
        let v3 = ValueId::from_index(3).ok_or(volt_core::Error::OutOfMemory)?;
        let callee = FuncId::from_index(0).ok_or(volt_core::Error::OutOfMemory)?;

        let mut pool = vec![v0, v1];
        let mut op = InstOp::CallIndirect {
            callee: v2,
            args: ValueRange { start: 0, len: 2 },
        };
        assert!(op.has_side_effects());
        assert!(op.reads_memory());
        assert!(op.writes_memory());

        let mut seen = Vec::new();
        op.visit_uses(&pool, |v| seen.push(v));
        assert_eq!(seen, vec![v2, v0, v1]);

        op.rewrite_uses(&mut pool, |v| if v == v1 { v3 } else { v });
        seen.clear();
        op.visit_uses(&pool, |v| seen.push(v));
        assert_eq!(seen, vec![v2, v0, v3]);

        let pure_add = InstOp::Add(v0, v1);
        assert!(!pure_add.has_side_effects());
        assert!(!pure_add.may_trap());
        assert!(!pure_add.reads_memory());

        let load_op = InstOp::Load { ptr: v0, offset: 8 };
        assert!(!load_op.has_side_effects());
        assert!(load_op.may_trap());
        assert!(load_op.reads_memory());
        assert!(!load_op.writes_memory());

        let sdiv_op = InstOp::SDiv(v0, v1);
        assert!(sdiv_op.has_side_effects());
        assert!(sdiv_op.may_trap());

        let call_op = InstOp::Call {
            callee,
            args: ValueRange { start: 0, len: 2 },
        };
        assert!(call_op.has_side_effects());
        Ok(())
    }

    #[test]
    fn build_and_verify_loop_with_block_params() -> core::result::Result<(), VerifyError> {
        let mut module = Module::new();
        let Ok(sum_id) = module.define_func(
            "sum_to_n",
            Linkage::Export,
            CallConv::SysV64,
            ExecutionModel::Cpu,
            vec![Type::I64],
            Type::I64,
        ) else {
            return Err(VerifyError::DefinitionHasNoEntryBlock {
                func: FuncId::from_index(0).unwrap_or_else(|| unreachable!()),
            });
        };

        let Some(func) = module.func_mut(sum_id) else {
            return Err(VerifyError::InvalidFuncId {
                func: sum_id,
                target: sum_id,
            });
        };

        let mut b = FunctionBuilder::new(func);
        let n = b
            .entry_params()
            .first()
            .copied()
            .ok_or(VerifyError::EntryParamCountMismatch {
                func: sum_id,
                expected: 1,
                found: 0,
            })?;
        let zero = b.iconst(Type::I64, 0);
        let one = b.iconst(Type::I64, 1);

        let loop_hdr = b.create_block();
        let idx_param = b.append_block_param(loop_hdr, Type::I64);
        let acc_param = b.append_block_param(loop_hdr, Type::I64);
        let loop_body = b.create_block();
        let exit_bb = b.create_block();

        b.jump(loop_hdr, &[zero, zero]);

        b.switch_to_block(loop_hdr);
        let cond = b.icmp(IntCC::Slt, idx_param, n);
        b.branch(cond, loop_body, &[], exit_bb, &[]);

        b.switch_to_block(loop_body);
        let next_acc = b.add(acc_param, idx_param);
        let next_idx = b.add(idx_param, one);
        b.jump(loop_hdr, &[next_idx, next_acc]);

        b.switch_to_block(exit_bb);
        b.ret(Some(acc_param));

        verify_module(&module)?;

        let printed = format!("{module}");
        assert!(printed.contains("export sysv64 cpu fn @sum_to_n(v0: i64) -> i64"));
        assert!(printed.contains("bb1(v3: i64, v4: i64):"));
        assert!(printed.contains("icmp.slt"));
        assert!(printed.contains("ret v4"));
        Ok(())
    }

    #[test]
    fn build_and_verify_calls_stack_globals_and_relocs() -> Result<()> {
        let mut module = Module::new();
        let ext_fn = module.declare_func(
            "helper",
            CallConv::SysV64,
            ExecutionModel::Cpu,
            vec![Type::Ptr, Type::I32],
            Type::I64,
        )?;
        let ro_data = module.define_data(
            "msg",
            Linkage::Local,
            DataKind::ReadOnly,
            8,
            b"hello\0\0\0".to_vec(),
        )?;
        let bss_data = module.define_zero_data("scratch", Linkage::Local, 16, 64)?;
        let vtable = module.define_data(
            "vtable",
            Linkage::Export,
            DataKind::ReadOnly,
            8,
            vec![0u8; 16],
        )?;
        module.add_data_reloc(vtable, 0, SymbolTarget::Func(ext_fn), 0)?;
        module.add_data_reloc(vtable, 8, SymbolTarget::Data(ro_data), 4)?;

        let main_fn = module.define_func(
            "driver",
            Linkage::Export,
            CallConv::SysV64,
            ExecutionModel::GpuSimt,
            vec![Type::I32],
            Type::I64,
        )?;

        {
            let func = module
                .func_mut(main_fn)
                .ok_or(volt_core::Error::InvalidEncoding)?;
            let mut b = FunctionBuilder::new(func);
            let arg0 = *b
                .entry_params()
                .first()
                .ok_or(volt_core::Error::InvalidEncoding)?;
            let slot = b.alloc_stack_slot(16, 8);
            let slot_ptr = b.stack_addr(slot);
            let off = b.iconst(Type::I64, 8);
            let elem_ptr = b.ptr_add(slot_ptr, off);
            let val64 = b.sext(arg0, Type::I64);
            b.store(elem_ptr, 0, val64);
            let loaded = b.load(Type::I64, slot_ptr, 8);

            let msg_ptr = b.global_addr(ro_data);
            let _bss_ptr = b.global_addr(bss_data);
            let r1 = b
                .call(ext_fn, &[msg_ptr, arg0], Type::I64)
                .ok_or(volt_core::Error::InvalidEncoding)?;

            let fn_ptr = b.func_addr(ext_fn);
            let r2 = b
                .call_indirect(fn_ptr, &[msg_ptr, arg0], Type::I64)
                .ok_or(volt_core::Error::InvalidEncoding)?;

            let total = b.add(loaded, r1);
            let total2 = b.add(total, r2);
            b.ret(Some(total2));
        }

        let ver = verify_module(&module);
        assert!(ver.is_ok());

        let text = format!("{module}");
        assert!(text.contains("import sysv64 cpu fn @helper(ptr, i32) -> i64"));
        assert!(text.contains("gpu_simt fn @driver"));
        assert!(text.contains("stack_slot ss0: size=16, align=8"));
        assert!(text.contains("call @helper("));
        assert!(text.contains("+0: @helper"));
        assert!(text.contains("+8: @msg + 4"));
        Ok(())
    }

    #[test]
    fn reject_type_mismatch() -> Result<()> {
        let mut module = Module::new();
        let fid = module.define_func(
            "bad_add",
            Linkage::Export,
            CallConv::SysV64,
            ExecutionModel::Cpu,
            vec![Type::I64, Type::I32],
            Type::I64,
        )?;
        {
            let func = module
                .func_mut(fid)
                .ok_or(volt_core::Error::InvalidEncoding)?;
            let mut b = FunctionBuilder::new(func);
            let p0 = *b
                .entry_params()
                .first()
                .ok_or(volt_core::Error::InvalidEncoding)?;
            let p1 = *b
                .entry_params()
                .get(1)
                .ok_or(volt_core::Error::InvalidEncoding)?;
            let sum = b.add(p0, p1);
            b.ret(Some(sum));
        }
        let err = verify_function(&module, fid);
        assert!(matches!(err, Err(VerifyError::TypeMismatch { .. })));
        Ok(())
    }

    #[test]
    fn reject_wrong_branch_arg_count_and_type() -> Result<()> {
        let mut module = Module::new();
        let fid = module.define_func(
            "bad_branch",
            Linkage::Export,
            CallConv::SysV64,
            ExecutionModel::Cpu,
            vec![Type::I32],
            Type::I32,
        )?;
        {
            let func = module
                .func_mut(fid)
                .ok_or(volt_core::Error::InvalidEncoding)?;
            let mut b = FunctionBuilder::new(func);
            let p0 = *b
                .entry_params()
                .first()
                .ok_or(volt_core::Error::InvalidEncoding)?;
            let target = b.create_block();
            let _tp = b.append_block_param(target, Type::I32);
            b.jump(target, &[]);
            b.switch_to_block(target);
            b.ret(Some(p0));
        }
        let err = verify_function(&module, fid);
        assert!(matches!(
            err,
            Err(VerifyError::BranchArgCountMismatch {
                expected: 1,
                found: 0,
                ..
            })
        ));
        Ok(())
    }

    #[test]
    fn reject_use_before_def_same_block() -> Result<()> {
        let mut module = Module::new();
        let fid = module.define_func(
            "use_before_def",
            Linkage::Export,
            CallConv::SysV64,
            ExecutionModel::Cpu,
            vec![Type::I64],
            Type::I64,
        )?;
        {
            let func = module
                .func_mut(fid)
                .ok_or(volt_core::Error::InvalidEncoding)?;
            let mut b = FunctionBuilder::new(func);
            let p0 = *b
                .entry_params()
                .first()
                .ok_or(volt_core::Error::InvalidEncoding)?;
            let c1 = b.iconst(Type::I64, 1);
            let sum = b.add(p0, c1);
            b.ret(Some(sum));

            // Swap the two instructions in bb0 so `add` appears before `iconst`.
            let entry = b.entry_block();
            if let Some(bb) = b.func_mut().block_mut(entry) {
                bb.insts.swap(0, 1);
            }
        }
        let err = verify_function(&module, fid);
        assert!(matches!(err, Err(VerifyError::NonDominatingUse { .. })));
        Ok(())
    }

    #[test]
    fn reject_non_dominating_cross_block_use() -> Result<()> {
        let mut module = Module::new();
        let fid = module.define_func(
            "non_dom",
            Linkage::Export,
            CallConv::SysV64,
            ExecutionModel::Cpu,
            vec![Type::Bool, Type::I64],
            Type::I64,
        )?;
        {
            let func = module
                .func_mut(fid)
                .ok_or(volt_core::Error::InvalidEncoding)?;
            let mut b = FunctionBuilder::new(func);
            let cond = *b
                .entry_params()
                .first()
                .ok_or(volt_core::Error::InvalidEncoding)?;
            let p1 = *b
                .entry_params()
                .get(1)
                .ok_or(volt_core::Error::InvalidEncoding)?;

            let then_bb = b.create_block();
            let else_bb = b.create_block();
            let merge_bb = b.create_block();

            b.branch(cond, then_bb, &[], else_bb, &[]);

            b.switch_to_block(then_bb);
            let c42 = b.iconst(Type::I64, 42);
            let then_val = b.add(p1, c42);
            b.jump(merge_bb, &[]);

            b.switch_to_block(else_bb);
            b.jump(merge_bb, &[]);

            // `then_val` does not dominate `merge_bb`!
            b.switch_to_block(merge_bb);
            b.ret(Some(then_val));
        }
        let err = verify_function(&module, fid);
        assert!(matches!(err, Err(VerifyError::NonDominatingUse { .. })));
        Ok(())
    }

    #[test]
    fn float_conversions_select_and_verifier_edges() -> Result<()> {
        let mut module = Module::new();
        let fid = module.define_func(
            "fp_mix",
            Linkage::Local,
            CallConv::Fast,
            ExecutionModel::Cpu,
            vec![Type::I32, Type::F32],
            Type::F64,
        )?;
        {
            let func = module
                .func_mut(fid)
                .ok_or(volt_core::Error::InvalidEncoding)?;
            let mut b = FunctionBuilder::new(func);
            let i_arg = *b
                .entry_params()
                .first()
                .ok_or(volt_core::Error::InvalidEncoding)?;
            let f_arg = *b
                .entry_params()
                .get(1)
                .ok_or(volt_core::Error::InvalidEncoding)?;

            let f_from_i = b.sitofp(i_arg, Type::F32);
            let f_sum = b.fadd(f_arg, f_from_i);
            let f_neg = b.fneg(f_sum);
            let f_zero = b.f32const(0x0000_0000);
            let is_gt = b.fcmp(FloatCC::Gt, f_sum, f_zero);
            let chosen = b.select(is_gt, f_sum, f_neg);
            let wide = b.fpext(chosen, Type::F64);
            let copied = b.copy(wide);
            b.ret(Some(copied));
        }
        assert!(verify_module(&module).is_ok());

        // Reject out-of-bounds reloc offset.
        let data_id = module.define_data(
            "bad_reloc",
            Linkage::Local,
            DataKind::ReadOnly,
            8,
            vec![0u8; 4],
        )?;
        module.add_data_reloc(data_id, 4, SymbolTarget::Func(fid), 0)?;
        assert!(matches!(
            verify_module(&module),
            Err(VerifyError::InvalidDataRelocOffset { .. })
        ));
        Ok(())
    }
}
