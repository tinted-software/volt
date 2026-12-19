//! Structural, type, and strict SSA dominance verifier (`alloc`-gated).

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use crate::inst::{InstOp, Terminator, ValueOrigin};
use crate::module::{Function, Module};
use crate::types::{
    BlockId, DataId, FuncId, InstId, Linkage, StackSlotId, SymbolTarget, Type, ValueId, ValueRange,
};

/// Errors detected by [`verify_function`] and [`verify_module`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerifyError {
    ImportHasBody {
        func: FuncId,
    },
    DefinitionHasNoEntryBlock {
        func: FuncId,
    },
    EntryParamCountMismatch {
        func: FuncId,
        expected: usize,
        found: usize,
    },
    EntryParamTypeMismatch {
        func: FuncId,
        index: usize,
        expected: Type,
        found: Type,
    },
    InvalidBlockId {
        func: FuncId,
        block: BlockId,
    },
    InvalidInstId {
        func: FuncId,
        block: BlockId,
        inst: InstId,
    },
    InvalidValueId {
        func: FuncId,
        block: BlockId,
        value: ValueId,
    },
    InvalidFuncId {
        func: FuncId,
        target: FuncId,
    },
    InvalidDataId {
        func: FuncId,
        target: DataId,
    },
    InvalidStackSlotId {
        func: FuncId,
        slot: StackSlotId,
    },
    InvalidValueRange {
        func: FuncId,
        range: ValueRange,
    },
    InvalidStackSlotAlign {
        func: FuncId,
        slot: StackSlotId,
        align: u32,
    },
    InvalidBlockParamOrigin {
        func: FuncId,
        block: BlockId,
        index: usize,
        value: ValueId,
    },
    InvalidInstOrigin {
        func: FuncId,
        block: BlockId,
        inst: InstId,
        value: ValueId,
    },
    DuplicateInstPlacement {
        func: FuncId,
        inst: InstId,
    },
    ResultPresenceMismatch {
        func: FuncId,
        block: BlockId,
        inst: InstId,
    },
    TypeMismatch {
        func: FuncId,
        block: BlockId,
        inst: Option<InstId>,
        expected: &'static str,
        found: Type,
    },
    BranchArgCountMismatch {
        func: FuncId,
        from: BlockId,
        target: BlockId,
        expected: usize,
        found: usize,
    },
    BranchArgTypeMismatch {
        func: FuncId,
        from: BlockId,
        target: BlockId,
        index: usize,
        expected: Type,
        found: Type,
    },
    ReturnTypeMismatch {
        func: FuncId,
        block: BlockId,
        expected: Type,
        found: Option<Type>,
    },
    CallArgCountMismatch {
        func: FuncId,
        block: BlockId,
        inst: InstId,
        callee: FuncId,
        expected: usize,
        found: usize,
    },
    CallArgTypeMismatch {
        func: FuncId,
        block: BlockId,
        inst: InstId,
        callee: FuncId,
        index: usize,
        expected: Type,
        found: Type,
    },
    CallReturnTypeMismatch {
        func: FuncId,
        block: BlockId,
        inst: InstId,
        callee: FuncId,
        expected: Type,
        found: Type,
    },
    ValueNotDefined {
        func: FuncId,
        use_block: BlockId,
        use_inst: Option<InstId>,
        value: ValueId,
    },
    NonDominatingUse {
        func: FuncId,
        use_block: BlockId,
        use_inst: Option<InstId>,
        value: ValueId,
        def_block: BlockId,
    },
    InvalidDataRelocTarget {
        data: DataId,
        target: SymbolTarget,
    },
    InvalidDataRelocOffset {
        data: DataId,
        offset: u64,
    },
    InvalidDataAlign {
        data: DataId,
        align: u32,
    },
}

impl fmt::Display for VerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

/// Verifies every function and global data object in `module`.
pub fn verify_module(module: &Module) -> core::result::Result<(), VerifyError> {
    for idx in 0..module.funcs.len() {
        let Some(func_id) = u32::try_from(idx).ok().and_then(FuncId::from_index) else {
            continue;
        };
        verify_function(module, func_id)?;
    }

    for idx in 0..module.data.len() {
        let Some(data_id) = u32::try_from(idx).ok().and_then(DataId::from_index) else {
            continue;
        };
        let Some(obj) = module.data(data_id) else {
            continue;
        };
        if !obj.align.is_power_of_two() {
            return Err(VerifyError::InvalidDataAlign {
                data: data_id,
                align: obj.align,
            });
        }
        let obj_size = match obj.kind {
            crate::types::DataKind::ZeroInit => obj.zero_size as u64,
            _ => obj.bytes.len() as u64,
        };
        for reloc in &obj.relocs {
            match reloc.target {
                SymbolTarget::Func(fid) if module.func(fid).is_none() => {
                    return Err(VerifyError::InvalidDataRelocTarget {
                        data: data_id,
                        target: reloc.target,
                    });
                }
                SymbolTarget::Data(did) if module.data(did).is_none() => {
                    return Err(VerifyError::InvalidDataRelocTarget {
                        data: data_id,
                        target: reloc.target,
                    });
                }
                _ => {}
            }
            if reloc.offset >= obj_size {
                return Err(VerifyError::InvalidDataRelocOffset {
                    data: data_id,
                    offset: reloc.offset,
                });
            }
        }
    }

    Ok(())
}

/// Verifies structural validity, type soundness, and strict SSA dominance for `func_id`.
pub fn verify_function(module: &Module, func_id: FuncId) -> core::result::Result<(), VerifyError> {
    let Some(func) = module.func(func_id) else {
        return Err(VerifyError::InvalidFuncId {
            func: func_id,
            target: func_id,
        });
    };

    if func.linkage == Linkage::Import {
        if !func.blocks.is_empty()
            || !func.insts.is_empty()
            || !func.values.is_empty()
            || !func.stack_slots.is_empty()
        {
            return Err(VerifyError::ImportHasBody { func: func_id });
        }
        return Ok(());
    }

    if func.blocks.is_empty() {
        return Err(VerifyError::DefinitionHasNoEntryBlock { func: func_id });
    }

    for (s_idx, slot) in func.stack_slots.iter().enumerate() {
        if !slot.align.is_power_of_two()
            && let Some(slot_id) = u32::try_from(s_idx).ok().and_then(StackSlotId::from_index)
        {
            return Err(VerifyError::InvalidStackSlotAlign {
                func: func_id,
                slot: slot_id,
                align: slot.align,
            });
        }
    }

    // Entry block parameters must match function signature.
    if let Some(entry) = func.blocks.first() {
        if entry.params.len() != func.params.len() {
            return Err(VerifyError::EntryParamCountMismatch {
                func: func_id,
                expected: func.params.len(),
                found: entry.params.len(),
            });
        }
        for (i, (&val_id, &expected_ty)) in entry.params.iter().zip(func.params.iter()).enumerate()
        {
            let Some(val_def) = func.value(val_id) else {
                let Some(entry_id) = BlockId::from_index(0) else {
                    return Err(VerifyError::DefinitionHasNoEntryBlock { func: func_id });
                };
                return Err(VerifyError::InvalidValueId {
                    func: func_id,
                    block: entry_id,
                    value: val_id,
                });
            };
            if val_def.ty != expected_ty {
                return Err(VerifyError::EntryParamTypeMismatch {
                    func: func_id,
                    index: i,
                    expected: expected_ty,
                    found: val_def.ty,
                });
            }
        }
    }

    // Validate block params, instruction placement, result consistency, and record value def sites.
    let mut inst_placed: Vec<Option<(BlockId, usize)>> = vec![None; func.insts.len()];
    let mut val_def_pos: Vec<Option<(BlockId, usize)>> = vec![None; func.values.len()];

    for (b_idx, block) in func.blocks.iter().enumerate() {
        let Some(bb) = u32::try_from(b_idx).ok().and_then(BlockId::from_index) else {
            continue;
        };

        for (p_idx, &val_id) in block.params.iter().enumerate() {
            let Some(val_def) = func.value(val_id) else {
                return Err(VerifyError::InvalidValueId {
                    func: func_id,
                    block: bb,
                    value: val_id,
                });
            };
            let Ok(expected_idx) = u16::try_from(p_idx) else {
                return Err(VerifyError::InvalidBlockParamOrigin {
                    func: func_id,
                    block: bb,
                    index: p_idx,
                    value: val_id,
                });
            };
            if val_def.ty == Type::Void
                || val_def.origin
                    != (ValueOrigin::BlockParam {
                        block: bb,
                        index: expected_idx,
                    })
                || val_def_pos.get(val_id.index()).and_then(|x| *x).is_some()
            {
                return Err(VerifyError::InvalidBlockParamOrigin {
                    func: func_id,
                    block: bb,
                    index: p_idx,
                    value: val_id,
                });
            }
            if let Some(slot) = val_def_pos.get_mut(val_id.index()) {
                *slot = Some((bb, 0));
            }
        }

        for (i_pos, &inst_id) in block.insts.iter().enumerate() {
            let Some(inst) = func.inst(inst_id) else {
                return Err(VerifyError::InvalidInstId {
                    func: func_id,
                    block: bb,
                    inst: inst_id,
                });
            };
            if inst_placed.get(inst_id.index()).and_then(|x| *x).is_some() {
                return Err(VerifyError::DuplicateInstPlacement {
                    func: func_id,
                    inst: inst_id,
                });
            }
            if let Some(slot) = inst_placed.get_mut(inst_id.index()) {
                *slot = Some((bb, i_pos));
            }

            if inst.ty == Type::Void {
                if inst.result.is_some() {
                    return Err(VerifyError::ResultPresenceMismatch {
                        func: func_id,
                        block: bb,
                        inst: inst_id,
                    });
                }
            } else {
                let Some(res_val) = inst.result else {
                    return Err(VerifyError::ResultPresenceMismatch {
                        func: func_id,
                        block: bb,
                        inst: inst_id,
                    });
                };
                let Some(val_def) = func.value(res_val) else {
                    return Err(VerifyError::InvalidValueId {
                        func: func_id,
                        block: bb,
                        value: res_val,
                    });
                };
                if val_def.ty != inst.ty
                    || val_def.origin != ValueOrigin::Inst(inst_id)
                    || val_def_pos.get(res_val.index()).and_then(|x| *x).is_some()
                {
                    return Err(VerifyError::InvalidInstOrigin {
                        func: func_id,
                        block: bb,
                        inst: inst_id,
                        value: res_val,
                    });
                }
                if let Some(slot) = val_def_pos.get_mut(res_val.index()) {
                    *slot = Some((bb, i_pos + 1));
                }
            }
        }
    }

    // Type-check all instructions and terminators.
    for (b_idx, block) in func.blocks.iter().enumerate() {
        let Some(bb) = u32::try_from(b_idx).ok().and_then(BlockId::from_index) else {
            continue;
        };

        for &inst_id in &block.insts {
            let Some(inst) = func.inst(inst_id) else {
                continue;
            };
            verify_inst_types(module, func, func_id, bb, inst_id, inst.ty, &inst.op)?;
        }

        verify_terminator(func, func_id, bb, &block.term)?;
    }

    // Compute dominator tree via Cooper-Harvey-Kennedy iterative algorithm and check SSA dominance.
    let num_blocks = func.blocks.len();
    let (rpo, rpo_num) = compute_rpo(func);
    let mut preds_by_rpo: Vec<Vec<usize>> = vec![Vec::new(); rpo.len()];
    for (u_rpo, &u_blk) in rpo.iter().enumerate() {
        if let Some(block) = func.blocks.get(u_blk) {
            for succ in block.term.successors().into_iter().flatten() {
                if let Some(v_rpo) = rpo_num.get(succ.index()).copied().flatten()
                    && let Some(list) = preds_by_rpo.get_mut(v_rpo)
                {
                    list.push(u_rpo);
                }
            }
        }
    }

    let mut idom: Vec<Option<usize>> = vec![None; rpo.len()];
    if let Some(entry_idom) = idom.get_mut(0) {
        *entry_idom = Some(0);
    }

    let mut changed = true;
    while changed {
        changed = false;
        for b in 1..rpo.len() {
            let mut new_idom: Option<usize> = None;
            if let Some(preds) = preds_by_rpo.get(b) {
                for &p in preds {
                    if idom.get(p).copied().flatten().is_some() {
                        new_idom = match new_idom {
                            None => Some(p),
                            Some(cur) => Some(intersect(p, cur, &idom)),
                        };
                    }
                }
            }
            if let Some(nid) = new_idom
                && idom.get(b).copied().flatten() != Some(nid)
            {
                if let Some(slot) = idom.get_mut(b) {
                    *slot = Some(nid);
                }
                changed = true;
            }
        }
    }

    // Verify every use in every block obeys strict SSA dominance.
    for b_idx in 0..num_blocks {
        let Some(use_bb) = u32::try_from(b_idx).ok().and_then(BlockId::from_index) else {
            continue;
        };
        let Some(block) = func.blocks.get(b_idx) else {
            continue;
        };

        for (i_pos, &inst_id) in block.insts.iter().enumerate() {
            let Some(inst) = func.inst(inst_id) else {
                continue;
            };
            let use_pos = i_pos + 1;
            let mut err: Option<VerifyError> = None;
            inst.op.visit_uses(&func.value_pool, |val| {
                if err.is_none()
                    && let Err(e) = check_ssa_use(
                        func_id,
                        use_bb,
                        Some(inst_id),
                        use_pos,
                        val,
                        &val_def_pos,
                        &rpo_num,
                        &idom,
                    )
                {
                    err = Some(e);
                }
            });
            if let Some(e) = err {
                return Err(e);
            }
        }

        let term_pos = block.insts.len() + 1;
        let mut err: Option<VerifyError> = None;
        block.term.visit_uses(&func.value_pool, |val| {
            if err.is_none()
                && let Err(e) = check_ssa_use(
                    func_id,
                    use_bb,
                    None,
                    term_pos,
                    val,
                    &val_def_pos,
                    &rpo_num,
                    &idom,
                )
            {
                err = Some(e);
            }
        });
        if let Some(e) = err {
            return Err(e);
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn check_ssa_use(
    func_id: FuncId,
    use_block: BlockId,
    use_inst: Option<InstId>,
    use_pos: usize,
    value: ValueId,
    val_def_pos: &[Option<(BlockId, usize)>],
    rpo_num: &[Option<usize>],
    idom: &[Option<usize>],
) -> core::result::Result<(), VerifyError> {
    let Some((def_block, def_pos)) = val_def_pos.get(value.index()).copied().flatten() else {
        return Err(VerifyError::ValueNotDefined {
            func: func_id,
            use_block,
            use_inst,
            value,
        });
    };

    if def_block == use_block {
        if def_pos >= use_pos {
            return Err(VerifyError::NonDominatingUse {
                func: func_id,
                use_block,
                use_inst,
                value,
                def_block,
            });
        }
        return Ok(());
    }

    if let Some(use_rpo) = rpo_num.get(use_block.index()).copied().flatten() {
        let Some(def_rpo) = rpo_num.get(def_block.index()).copied().flatten() else {
            return Err(VerifyError::NonDominatingUse {
                func: func_id,
                use_block,
                use_inst,
                value,
                def_block,
            });
        };
        if !dominates_rpo(def_rpo, use_rpo, idom) {
            return Err(VerifyError::NonDominatingUse {
                func: func_id,
                use_block,
                use_inst,
                value,
                def_block,
            });
        }
    }

    Ok(())
}

fn compute_rpo(func: &Function) -> (Vec<usize>, Vec<Option<usize>>) {
    let n = func.blocks.len();
    let mut visited = vec![false; n];
    let mut postorder = Vec::with_capacity(n);
    // Explicit DFS stack: (block_index, next_successor_slot 0..2)
    let mut stack: Vec<(usize, u8)> = Vec::new();

    if n > 0 {
        if let Some(v) = visited.get_mut(0) {
            *v = true;
        }
        stack.push((0, 0));
    }

    while let Some((blk_idx, succ_slot)) = stack.pop() {
        let succs = func
            .blocks
            .get(blk_idx)
            .map_or([None, None], |b| b.term.successors());

        let mut pushed_child = false;
        let mut next_slot = succ_slot;
        while (next_slot as usize) < succs.len() {
            let slot_idx = next_slot as usize;
            next_slot += 1;
            if let Some(Some(succ_bb)) = succs.get(slot_idx) {
                let s_idx = succ_bb.index();
                if visited.get(s_idx).copied() == Some(false) {
                    if let Some(v) = visited.get_mut(s_idx) {
                        *v = true;
                    }
                    stack.push((blk_idx, next_slot));
                    stack.push((s_idx, 0));
                    pushed_child = true;
                    break;
                }
            }
        }
        if !pushed_child {
            postorder.push(blk_idx);
        }
    }

    postorder.reverse();
    let mut rpo_num = vec![None; n];
    for (rpo_idx, &blk_idx) in postorder.iter().enumerate() {
        if let Some(slot) = rpo_num.get_mut(blk_idx) {
            *slot = Some(rpo_idx);
        }
    }
    (postorder, rpo_num)
}

fn intersect(mut b1: usize, mut b2: usize, idom: &[Option<usize>]) -> usize {
    while b1 != b2 {
        while b1 > b2 {
            let Some(next) = idom.get(b1).copied().flatten() else {
                return b2;
            };
            b1 = next;
        }
        while b2 > b1 {
            let Some(next) = idom.get(b2).copied().flatten() else {
                return b1;
            };
            b2 = next;
        }
    }
    b1
}

fn dominates_rpo(def_rpo: usize, mut use_rpo: usize, idom: &[Option<usize>]) -> bool {
    while use_rpo > def_rpo {
        let Some(parent) = idom.get(use_rpo).copied().flatten() else {
            return false;
        };
        if parent == use_rpo {
            break;
        }
        use_rpo = parent;
    }
    use_rpo == def_rpo
}

#[inline]
fn value_type(
    func: &Function,
    func_id: FuncId,
    block: BlockId,
    val: ValueId,
) -> core::result::Result<Type, VerifyError> {
    func.value_type(val).ok_or(VerifyError::InvalidValueId {
        func: func_id,
        block,
        value: val,
    })
}

#[inline]
fn range_slice(
    func: &Function,
    func_id: FuncId,
    range: ValueRange,
) -> core::result::Result<&[ValueId], VerifyError> {
    let start = range.start as usize;
    let Some(end) = start.checked_add(range.len as usize) else {
        return Err(VerifyError::InvalidValueRange {
            func: func_id,
            range,
        });
    };
    func.value_pool
        .get(start..end)
        .ok_or(VerifyError::InvalidValueRange {
            func: func_id,
            range,
        })
}

fn verify_inst_types(
    module: &Module,
    func: &Function,
    func_id: FuncId,
    block: BlockId,
    inst_id: InstId,
    ty: Type,
    op: &InstOp,
) -> core::result::Result<(), VerifyError> {
    let err_ty = |expected: &'static str, found: Type| VerifyError::TypeMismatch {
        func: func_id,
        block,
        inst: Some(inst_id),
        expected,
        found,
    };

    match *op {
        InstOp::ConstInt { .. } => {
            if !ty.is_int_or_bool() {
                return Err(err_ty("int or bool", ty));
            }
        }
        InstOp::ConstFloat { .. } => {
            if !ty.is_float() {
                return Err(err_ty("float", ty));
            }
        }
        InstOp::GlobalAddr(data_id) => {
            if module.data(data_id).is_none() {
                return Err(VerifyError::InvalidDataId {
                    func: func_id,
                    target: data_id,
                });
            }
            if ty != Type::Ptr {
                return Err(err_ty("ptr", ty));
            }
        }
        InstOp::FuncAddr(target_func) => {
            if module.func(target_func).is_none() {
                return Err(VerifyError::InvalidFuncId {
                    func: func_id,
                    target: target_func,
                });
            }
            if ty != Type::Ptr {
                return Err(err_ty("ptr", ty));
            }
        }
        InstOp::StackAddr(slot_id) => {
            if func.stack_slot(slot_id).is_none() {
                return Err(VerifyError::InvalidStackSlotId {
                    func: func_id,
                    slot: slot_id,
                });
            }
            if ty != Type::Ptr {
                return Err(err_ty("ptr", ty));
            }
        }

        InstOp::Add(lhs, rhs)
        | InstOp::Sub(lhs, rhs)
        | InstOp::Mul(lhs, rhs)
        | InstOp::SDiv(lhs, rhs)
        | InstOp::UDiv(lhs, rhs)
        | InstOp::SRem(lhs, rhs)
        | InstOp::URem(lhs, rhs)
        | InstOp::Shl(lhs, rhs)
        | InstOp::LShr(lhs, rhs)
        | InstOp::AShr(lhs, rhs) => {
            let lty = value_type(func, func_id, block, lhs)?;
            let rty = value_type(func, func_id, block, rhs)?;
            if !lty.is_int() {
                return Err(err_ty("integer", lty));
            }
            if rty != lty {
                return Err(err_ty("matching integer operand type", rty));
            }
            if ty != lty {
                return Err(err_ty("matching integer result type", ty));
            }
        }

        InstOp::And(lhs, rhs) | InstOp::Or(lhs, rhs) | InstOp::Xor(lhs, rhs) => {
            let lty = value_type(func, func_id, block, lhs)?;
            let rty = value_type(func, func_id, block, rhs)?;
            if !lty.is_int_or_bool() {
                return Err(err_ty("integer or bool", lty));
            }
            if rty != lty {
                return Err(err_ty("matching operand type", rty));
            }
            if ty != lty {
                return Err(err_ty("matching result type", ty));
            }
        }

        InstOp::Neg(v) => {
            let vty = value_type(func, func_id, block, v)?;
            if !vty.is_int() {
                return Err(err_ty("integer", vty));
            }
            if ty != vty {
                return Err(err_ty("matching integer result type", ty));
            }
        }

        InstOp::Not(v) => {
            let vty = value_type(func, func_id, block, v)?;
            if !vty.is_int_or_bool() {
                return Err(err_ty("integer or bool", vty));
            }
            if ty != vty {
                return Err(err_ty("matching result type", ty));
            }
        }

        InstOp::FAdd(lhs, rhs)
        | InstOp::FSub(lhs, rhs)
        | InstOp::FMul(lhs, rhs)
        | InstOp::FDiv(lhs, rhs) => {
            let lty = value_type(func, func_id, block, lhs)?;
            let rty = value_type(func, func_id, block, rhs)?;
            if !lty.is_float() {
                return Err(err_ty("float", lty));
            }
            if rty != lty {
                return Err(err_ty("matching float operand type", rty));
            }
            if ty != lty {
                return Err(err_ty("matching float result type", ty));
            }
        }

        InstOp::FNeg(v) => {
            let vty = value_type(func, func_id, block, v)?;
            if !vty.is_float() {
                return Err(err_ty("float", vty));
            }
            if ty != vty {
                return Err(err_ty("matching float result type", ty));
            }
        }

        InstOp::ICmp { lhs, rhs, .. } => {
            let lty = value_type(func, func_id, block, lhs)?;
            let rty = value_type(func, func_id, block, rhs)?;
            if !(lty.is_int_or_bool() || lty.is_ptr()) {
                return Err(err_ty("int, bool, or ptr", lty));
            }
            if rty != lty {
                return Err(err_ty("matching icmp operand type", rty));
            }
            if ty != Type::Bool {
                return Err(err_ty("bool", ty));
            }
        }

        InstOp::FCmp { lhs, rhs, .. } => {
            let lty = value_type(func, func_id, block, lhs)?;
            let rty = value_type(func, func_id, block, rhs)?;
            if !lty.is_float() {
                return Err(err_ty("float", lty));
            }
            if rty != lty {
                return Err(err_ty("matching fcmp operand type", rty));
            }
            if ty != Type::Bool {
                return Err(err_ty("bool", ty));
            }
        }

        InstOp::Select {
            cond,
            then_val,
            else_val,
        } => {
            let cty = value_type(func, func_id, block, cond)?;
            let tty = value_type(func, func_id, block, then_val)?;
            let ety = value_type(func, func_id, block, else_val)?;
            if cty != Type::Bool {
                return Err(err_ty("bool", cty));
            }
            if tty == Type::Void {
                return Err(err_ty("non-void", tty));
            }
            if ety != tty {
                return Err(err_ty("matching select branch type", ety));
            }
            if ty != tty {
                return Err(err_ty("matching select result type", ty));
            }
        }

        InstOp::ZExt(v) | InstOp::SExt(v) => {
            let vty = value_type(func, func_id, block, v)?;
            if !vty.is_int_or_bool() {
                return Err(err_ty("int or bool", vty));
            }
            if !ty.is_int() || vty.bit_width() >= ty.bit_width() {
                return Err(err_ty("wider integer", ty));
            }
        }

        InstOp::Trunc(v) => {
            let vty = value_type(func, func_id, block, v)?;
            if !vty.is_int() {
                return Err(err_ty("integer", vty));
            }
            if !ty.is_int_or_bool() || ty.bit_width() >= vty.bit_width() {
                return Err(err_ty("narrower integer or bool", ty));
            }
        }

        InstOp::IntToPtr(v) => {
            let vty = value_type(func, func_id, block, v)?;
            if !vty.is_int() {
                return Err(err_ty("integer", vty));
            }
            if ty != Type::Ptr {
                return Err(err_ty("ptr", ty));
            }
        }

        InstOp::PtrToInt(v) => {
            let vty = value_type(func, func_id, block, v)?;
            if vty != Type::Ptr {
                return Err(err_ty("ptr", vty));
            }
            if !ty.is_int() {
                return Err(err_ty("integer", ty));
            }
        }

        InstOp::Bitcast(v) => {
            let vty = value_type(func, func_id, block, v)?;
            if vty == Type::Void {
                return Err(err_ty("non-void", vty));
            }
            if ty == Type::Void || ty.size_bytes() != vty.size_bytes() {
                return Err(err_ty("same-size non-void type", ty));
            }
        }

        InstOp::SIToFP(v) => {
            let vty = value_type(func, func_id, block, v)?;
            if !vty.is_int() {
                return Err(err_ty("integer", vty));
            }
            if !ty.is_float() {
                return Err(err_ty("float", ty));
            }
        }

        InstOp::FPToSI(v) => {
            let vty = value_type(func, func_id, block, v)?;
            if !vty.is_float() {
                return Err(err_ty("float", vty));
            }
            if !ty.is_int() {
                return Err(err_ty("integer", ty));
            }
        }

        InstOp::FPExt(v) => {
            let vty = value_type(func, func_id, block, v)?;
            if !vty.is_float() {
                return Err(err_ty("float", vty));
            }
            if !ty.is_float() || vty.bit_width() >= ty.bit_width() {
                return Err(err_ty("wider float", ty));
            }
        }

        InstOp::FPTrunc(v) => {
            let vty = value_type(func, func_id, block, v)?;
            if !vty.is_float() {
                return Err(err_ty("float", vty));
            }
            if !ty.is_float() || ty.bit_width() >= vty.bit_width() {
                return Err(err_ty("narrower float", ty));
            }
        }

        InstOp::Load { ptr, .. } => {
            let pty = value_type(func, func_id, block, ptr)?;
            if pty != Type::Ptr {
                return Err(err_ty("ptr", pty));
            }
            if ty == Type::Void {
                return Err(err_ty("non-void", ty));
            }
        }

        InstOp::Store { ptr, val, .. } => {
            let pty = value_type(func, func_id, block, ptr)?;
            let vty = value_type(func, func_id, block, val)?;
            if pty != Type::Ptr {
                return Err(err_ty("ptr", pty));
            }
            if vty == Type::Void {
                return Err(err_ty("non-void", vty));
            }
            if ty != Type::Void {
                return Err(err_ty("void", ty));
            }
        }

        InstOp::PtrAdd { base, offset } => {
            let bty = value_type(func, func_id, block, base)?;
            let oty = value_type(func, func_id, block, offset)?;
            if bty != Type::Ptr {
                return Err(err_ty("ptr", bty));
            }
            if !matches!(oty, Type::I32 | Type::I64) {
                return Err(err_ty("i32 or i64", oty));
            }
            if ty != Type::Ptr {
                return Err(err_ty("ptr", ty));
            }
        }

        InstOp::Call { callee, args } => {
            let Some(callee_fn) = module.func(callee) else {
                return Err(VerifyError::InvalidFuncId {
                    func: func_id,
                    target: callee,
                });
            };
            let arg_vals = range_slice(func, func_id, args)?;
            if arg_vals.len() != callee_fn.params.len() {
                return Err(VerifyError::CallArgCountMismatch {
                    func: func_id,
                    block,
                    inst: inst_id,
                    callee,
                    expected: callee_fn.params.len(),
                    found: arg_vals.len(),
                });
            }
            for (i, (&arg_val, &expected_ty)) in
                arg_vals.iter().zip(callee_fn.params.iter()).enumerate()
            {
                let arg_ty = value_type(func, func_id, block, arg_val)?;
                if arg_ty != expected_ty {
                    return Err(VerifyError::CallArgTypeMismatch {
                        func: func_id,
                        block,
                        inst: inst_id,
                        callee,
                        index: i,
                        expected: expected_ty,
                        found: arg_ty,
                    });
                }
            }
            if ty != callee_fn.ret {
                return Err(VerifyError::CallReturnTypeMismatch {
                    func: func_id,
                    block,
                    inst: inst_id,
                    callee,
                    expected: callee_fn.ret,
                    found: ty,
                });
            }
        }

        InstOp::CallIndirect { callee, args } => {
            let cty = value_type(func, func_id, block, callee)?;
            if cty != Type::Ptr {
                return Err(err_ty("ptr", cty));
            }
            let arg_vals = range_slice(func, func_id, args)?;
            for &arg_val in arg_vals {
                let arg_ty = value_type(func, func_id, block, arg_val)?;
                if arg_ty == Type::Void {
                    return Err(err_ty("non-void", arg_ty));
                }
            }
        }

        InstOp::Copy(v) => {
            let vty = value_type(func, func_id, block, v)?;
            if vty == Type::Void {
                return Err(err_ty("non-void", vty));
            }
            if ty != vty {
                return Err(err_ty("matching copy result type", ty));
            }
        }
    }

    Ok(())
}

fn verify_terminator(
    func: &Function,
    func_id: FuncId,
    block: BlockId,
    term: &Terminator,
) -> core::result::Result<(), VerifyError> {
    match *term {
        Terminator::Unreachable => Ok(()),
        Terminator::Return(opt_val) => match (func.ret, opt_val) {
            (Type::Void, None) => Ok(()),
            (Type::Void, Some(val)) => {
                let found = value_type(func, func_id, block, val)?;
                Err(VerifyError::ReturnTypeMismatch {
                    func: func_id,
                    block,
                    expected: Type::Void,
                    found: Some(found),
                })
            }
            (expected, None) => Err(VerifyError::ReturnTypeMismatch {
                func: func_id,
                block,
                expected,
                found: None,
            }),
            (expected, Some(val)) => {
                let found = value_type(func, func_id, block, val)?;
                if found != expected {
                    Err(VerifyError::ReturnTypeMismatch {
                        func: func_id,
                        block,
                        expected,
                        found: Some(found),
                    })
                } else {
                    Ok(())
                }
            }
        },
        Terminator::Jump { target, args } => {
            verify_branch_target(func, func_id, block, target, args)
        }
        Terminator::Branch {
            cond,
            then_bb,
            then_args,
            else_bb,
            else_args,
        } => {
            let cond_ty = value_type(func, func_id, block, cond)?;
            if cond_ty != Type::Bool {
                return Err(VerifyError::TypeMismatch {
                    func: func_id,
                    block,
                    inst: None,
                    expected: "bool",
                    found: cond_ty,
                });
            }
            verify_branch_target(func, func_id, block, then_bb, then_args)?;
            verify_branch_target(func, func_id, block, else_bb, else_args)
        }
    }
}

fn verify_branch_target(
    func: &Function,
    func_id: FuncId,
    from: BlockId,
    target: BlockId,
    args: ValueRange,
) -> core::result::Result<(), VerifyError> {
    let Some(target_block) = func.block(target) else {
        return Err(VerifyError::InvalidBlockId {
            func: func_id,
            block: target,
        });
    };
    let arg_vals = range_slice(func, func_id, args)?;
    if arg_vals.len() != target_block.params.len() {
        return Err(VerifyError::BranchArgCountMismatch {
            func: func_id,
            from,
            target,
            expected: target_block.params.len(),
            found: arg_vals.len(),
        });
    }
    for (i, (&arg_val, &param_val)) in arg_vals.iter().zip(target_block.params.iter()).enumerate() {
        let found = value_type(func, func_id, from, arg_val)?;
        let expected = value_type(func, func_id, target, param_val)?;
        if found != expected {
            return Err(VerifyError::BranchArgTypeMismatch {
                func: func_id,
                from,
                target,
                index: i,
                expected,
                found,
            });
        }
    }
    Ok(())
}
