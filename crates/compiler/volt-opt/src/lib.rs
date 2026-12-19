//! `#![no_std]` optimization pass pipeline for `volt-ir`.
//!
//! Supports tiered optimization levels so JIT emulation and shader compilation can
//! trade compile-time CPU energy against runtime throughput.

#![no_std]

#[cfg(any(feature = "alloc", test))]
extern crate alloc;

#[cfg(any(feature = "alloc", test))]
mod const_fold;
#[cfg(any(feature = "alloc", test))]
mod copy_prop;
#[cfg(any(feature = "alloc", test))]
mod cse;
#[cfg(any(feature = "alloc", test))]
mod dce;

use volt_core::PowerProfile;

/// Optimization tier balancing compile-time CPU/battery cost vs. generated code quality.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OptLevel {
    /// Minimal compile latency & CPU energy (baseline JIT / rapid shader warm-up).
    Fast,
    /// Standard optimizations (DCE, algebraic simplification, constant folding, copy propagation).
    #[default]
    Standard,
    /// Aggressive optimizations (local CSE, constant folding, copy propagation, DCE).
    Aggressive,
}

impl OptLevel {
    /// Selects a default optimization tier for a given system `PowerProfile`.
    #[inline]
    pub const fn for_power_profile(profile: PowerProfile) -> Self {
        match profile {
            PowerProfile::BatterySaver => Self::Fast,
            PowerProfile::Balanced => Self::Standard,
            PowerProfile::Performance => Self::Aggressive,
        }
    }
}

/// Summary metrics returned by optimization passes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct OptStats {
    pub consts_folded: usize,
    pub copies_propagated: usize,
    pub insts_eliminated: usize,
    pub blocks_eliminated: usize,
    pub cse_eliminated: usize,
}

#[cfg(any(feature = "alloc", test))]
impl OptStats {
    #[inline]
    fn add_assign(&mut self, other: Self) {
        self.consts_folded = self.consts_folded.saturating_add(other.consts_folded);
        self.copies_propagated = self
            .copies_propagated
            .saturating_add(other.copies_propagated);
        self.insts_eliminated = self.insts_eliminated.saturating_add(other.insts_eliminated);
        self.blocks_eliminated = self
            .blocks_eliminated
            .saturating_add(other.blocks_eliminated);
        self.cse_eliminated = self.cse_eliminated.saturating_add(other.cse_eliminated);
    }

    #[inline]
    const fn changed(&self) -> bool {
        self.consts_folded > 0
            || self.copies_propagated > 0
            || self.insts_eliminated > 0
            || self.blocks_eliminated > 0
            || self.cse_eliminated > 0
    }
}

/// Computes reachable basic block indices in reverse post-order starting from `BlockId(0)`.
#[cfg(any(feature = "alloc", test))]
pub(crate) fn reachable_rpo(func: &volt_ir::Function) -> alloc::vec::Vec<usize> {
    use alloc::vec;
    use alloc::vec::Vec;

    let n = func.blocks.len();
    if n == 0 {
        return Vec::new();
    }

    let mut visited = vec![false; n];
    let mut postorder = Vec::with_capacity(n);
    let mut stack: Vec<(usize, u8)> = Vec::with_capacity(n);

    if let Some(slot) = visited.get_mut(0) {
        *slot = true;
    }
    stack.push((0, 0));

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
    postorder
}

/// Runs the tiered SSA optimization pipeline on a single function.
#[cfg(any(feature = "alloc", test))]
pub fn optimize_function(
    func: &mut volt_ir::Function,
    level: OptLevel,
) -> volt_core::Result<OptStats> {
    let mut stats = OptStats::default();
    if func.is_declaration() {
        return Ok(stats);
    }

    match level {
        OptLevel::Fast => {
            copy_prop::run(func, &mut stats);
            dce::run(func, &mut stats);
        }
        OptLevel::Standard => {
            for _ in 0..4 {
                let mut iter_stats = OptStats::default();
                const_fold::run(func, &mut iter_stats);
                copy_prop::run(func, &mut iter_stats);
                dce::run(func, &mut iter_stats);
                stats.add_assign(iter_stats);
                if !iter_stats.changed() {
                    break;
                }
            }
        }
        OptLevel::Aggressive => {
            for _ in 0..8 {
                let mut iter_stats = OptStats::default();
                const_fold::run(func, &mut iter_stats);
                cse::run(func, &mut iter_stats);
                copy_prop::run(func, &mut iter_stats);
                dce::run(func, &mut iter_stats);
                stats.add_assign(iter_stats);
                if !iter_stats.changed() {
                    break;
                }
            }
        }
    }

    Ok(stats)
}

/// Runs [`optimize_function`] on every non-declaration function in `module`.
#[cfg(any(feature = "alloc", test))]
pub fn optimize_module(
    module: &mut volt_ir::Module,
    level: OptLevel,
) -> volt_core::Result<OptStats> {
    let mut total = OptStats::default();
    for func in &mut module.funcs {
        if !func.is_declaration() {
            let s = optimize_function(func, level)?;
            total.add_assign(s);
        }
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use volt_core::{Error, Result};
    use volt_ir::{
        CallConv, ExecutionModel, FunctionBuilder, InstOp, IntCC, Linkage, Module, Terminator,
        Type, verify_module,
    };

    use super::*;

    fn first_const_in_entry(module: &Module, func_idx: usize) -> Option<u64> {
        let func = module.funcs.get(func_idx)?;
        let entry = func.blocks.first()?;
        for &inst_id in &entry.insts {
            if let Some(inst) = func.inst(inst_id)
                && let InstOp::ConstInt { value } = inst.op
            {
                return Some(value);
            }
        }
        None
    }

    #[test]
    fn const_fold_wrapping_and_comparisons() -> Result<()> {
        let mut module = Module::new();
        let f_id = module.define_func(
            "fold_math",
            Linkage::Export,
            CallConv::SysV64,
            ExecutionModel::Cpu,
            vec![],
            Type::I64,
        )?;

        {
            let func = module.func_mut(f_id).ok_or(Error::InvalidEncoding)?;
            let mut b = FunctionBuilder::new(func);

            // 8-bit wrapping: 200 + 100 = 44 (0x2C)
            let c200 = b.iconst(Type::I8, 200);
            let c100 = b.iconst(Type::I8, 100);
            let sum8 = b.add(c200, c100);
            let sext8 = b.sext(sum8, Type::I32); // 44

            // 32-bit wrapping: 0xFFFF_FFF0 * 4 = -64 (0xFFFF_FFC0)
            let c_neg16 = b.iconst(Type::I32, 0xFFFF_FFF0);
            let c4 = b.iconst(Type::I32, 4);
            let mul32 = b.mul(c_neg16, c4);
            let sum32 = b.add(sext8, mul32); // 44 + (-64) = -20 (0xFFFF_FFEC)

            // Signed comparison: -20 < 0 -> true (1)
            let zero32 = b.iconst(Type::I32, 0);
            let cmp = b.icmp(IntCC::Slt, sum32, zero32);
            let zext_cmp = b.zext(cmp, Type::I64);

            // 64-bit arithmetic & shift
            let c_hi = b.iconst(Type::I64, 0x8000_0000_0000_0000);
            let c_sh = b.iconst(Type::I64, 63);
            let ashr = b.ashr(c_hi, c_sh); // -1 (u64::MAX)
            let res = b.sub(zext_cmp, ashr); // 1 - (-1) = 2
            b.ret(Some(res));
        }

        assert!(verify_module(&module).is_ok());
        let stats = optimize_module(&mut module, OptLevel::Standard)?;
        assert!(verify_module(&module).is_ok());

        assert!(stats.consts_folded > 0);
        assert!(stats.insts_eliminated > 0);

        let func = module.funcs.first().ok_or(Error::InvalidEncoding)?;
        let entry = func.blocks.first().ok_or(Error::InvalidEncoding)?;
        assert_eq!(entry.insts.len(), 1);
        assert_eq!(first_const_in_entry(&module, 0), Some(2));
        Ok(())
    }

    #[test]
    fn const_fold_preserves_div_by_zero_and_min_div_neg1() -> Result<()> {
        let mut module = Module::new();
        let f_id = module.define_func(
            "trap_divs",
            Linkage::Export,
            CallConv::SysV64,
            ExecutionModel::Cpu,
            vec![],
            Type::I64,
        )?;

        {
            let func = module.func_mut(f_id).ok_or(Error::InvalidEncoding)?;
            let mut b = FunctionBuilder::new(func);

            let c10 = b.iconst(Type::I64, 10);
            let c0 = b.iconst(Type::I64, 0);
            let div0 = b.udiv(c10, c0);

            let min64 = b.iconst(Type::I64, i64::MIN as u64);
            let neg1 = b.iconst(Type::I64, (-1i64) as u64);
            let min_div_neg1 = b.sdiv(min64, neg1);
            let min_rem_neg1 = b.srem(min64, neg1);

            // Safe signed div: -20 / 5 = -4
            let neg20 = b.iconst(Type::I64, (-20i64) as u64);
            let c5 = b.iconst(Type::I64, 5);
            let safe_div = b.sdiv(neg20, c5);

            let t1 = b.add(div0, min_div_neg1);
            let t2 = b.add(t1, min_rem_neg1);
            let t3 = b.add(t2, safe_div);
            b.ret(Some(t3));
        }

        assert!(verify_module(&module).is_ok());
        let stats = optimize_module(&mut module, OptLevel::Standard)?;
        assert!(verify_module(&module).is_ok());

        // Only safe_div (-20 / 5) should fold among the divisions.
        assert_eq!(stats.consts_folded, 1);

        let func = module.funcs.first().ok_or(Error::InvalidEncoding)?;
        let entry = func.blocks.first().ok_or(Error::InvalidEncoding)?;
        let mut has_udiv = false;
        let mut has_sdiv = false;
        let mut has_srem = false;
        let mut has_folded_neg4 = false;
        for &inst_id in &entry.insts {
            let inst = func.inst(inst_id).ok_or(Error::InvalidEncoding)?;
            match inst.op {
                InstOp::UDiv(_, _) => has_udiv = true,
                InstOp::SDiv(_, _) => has_sdiv = true,
                InstOp::SRem(_, _) => has_srem = true,
                InstOp::ConstInt { value } if value == (-4i64) as u64 => has_folded_neg4 = true,
                _ => {}
            }
        }
        assert!(has_udiv);
        assert!(has_sdiv);
        assert!(has_srem);
        assert!(has_folded_neg4);
        Ok(())
    }

    #[test]
    fn algebraic_identities_and_select() -> Result<()> {
        let mut module = Module::new();
        let f_id = module.define_func(
            "alg",
            Linkage::Export,
            CallConv::SysV64,
            ExecutionModel::Cpu,
            vec![Type::I32, Type::I32],
            Type::I32,
        )?;

        {
            let func = module.func_mut(f_id).ok_or(Error::InvalidEncoding)?;
            let mut b = FunctionBuilder::new(func);
            let x = *b.entry_params().first().ok_or(Error::InvalidEncoding)?;
            let y = *b.entry_params().get(1).ok_or(Error::InvalidEncoding)?;

            let zero = b.iconst(Type::I32, 0);
            let one = b.iconst(Type::I32, 1);
            let all_ones = b.iconst(Type::I32, 0xFFFF_FFFF);
            let b_true = b.iconst(Type::Bool, 1);

            let x_plus_0 = b.add(x, zero);
            let x_mul_1 = b.mul(x_plus_0, one);
            let y_mul_0 = b.mul(y, zero);
            let x_xor_x = b.xor(x, x);
            let x_and_all = b.and(x_mul_1, all_ones);
            let combined = b.or(x_and_all, y_mul_0);
            let combined2 = b.sub(combined, x_xor_x);
            let sel = b.select(b_true, combined2, y);
            b.ret(Some(sel));
        }

        assert!(verify_module(&module).is_ok());
        let stats = optimize_module(&mut module, OptLevel::Standard)?;
        assert!(verify_module(&module).is_ok());

        assert!(stats.consts_folded >= 7);
        assert!(stats.copies_propagated > 0);
        assert!(stats.insts_eliminated > 0);

        let func = module.funcs.first().ok_or(Error::InvalidEncoding)?;
        let x = *func
            .blocks
            .first()
            .and_then(|bb| bb.params.first())
            .ok_or(Error::InvalidEncoding)?;
        let entry = func.blocks.first().ok_or(Error::InvalidEncoding)?;
        assert!(entry.insts.is_empty());
        assert_eq!(entry.term, Terminator::Return(Some(x)));
        Ok(())
    }

    #[test]
    fn const_branch_folding_and_unreachable_pruning() -> Result<()> {
        let mut module = Module::new();
        let f_id = module.define_func(
            "branch_prune",
            Linkage::Export,
            CallConv::SysV64,
            ExecutionModel::Cpu,
            vec![Type::I64],
            Type::I64,
        )?;

        {
            let func = module.func_mut(f_id).ok_or(Error::InvalidEncoding)?;
            let mut b = FunctionBuilder::new(func);
            let x = *b.entry_params().first().ok_or(Error::InvalidEncoding)?;

            let cond_true = b.iconst(Type::Bool, 1);
            let then_bb = b.create_block();
            let dead_bb = b.create_block();
            let dead_param = b.append_block_param(dead_bb, Type::I64);
            let join_bb = b.create_block();
            let join_param = b.append_block_param(join_bb, Type::I64);

            b.branch(cond_true, then_bb, &[], dead_bb, &[x]);

            b.switch_to_block(dead_bb);
            let c99 = b.iconst(Type::I64, 99);
            let dead_sum = b.add(dead_param, c99);
            b.jump(join_bb, &[dead_sum]);

            b.switch_to_block(then_bb);
            let c1 = b.iconst(Type::I64, 1);
            let live_sum = b.add(x, c1);
            b.jump(join_bb, &[live_sum]);

            b.switch_to_block(join_bb);
            b.ret(Some(join_param));
        }

        assert!(verify_module(&module).is_ok());
        let stats = optimize_module(&mut module, OptLevel::Standard)?;
        assert!(verify_module(&module).is_ok());

        assert_eq!(stats.blocks_eliminated, 1);
        assert!(stats.consts_folded >= 1);

        let func = module.funcs.first().ok_or(Error::InvalidEncoding)?;
        assert_eq!(func.blocks.len(), 3); // entry, then_bb, join_bb (remapped!)
        Ok(())
    }

    #[test]
    fn copy_prop_and_cascading_dce() -> Result<()> {
        let mut module = Module::new();
        let f_id = module.define_func(
            "copies_and_dce",
            Linkage::Export,
            CallConv::SysV64,
            ExecutionModel::Cpu,
            vec![Type::I64, Type::Ptr],
            Type::I64,
        )?;

        {
            let func = module.func_mut(f_id).ok_or(Error::InvalidEncoding)?;
            let mut b = FunctionBuilder::new(func);
            let x = *b.entry_params().first().ok_or(Error::InvalidEncoding)?;
            let ptr = *b.entry_params().get(1).ok_or(Error::InvalidEncoding)?;

            // Transitive copy chain
            let c1 = b.copy(x);
            let c2 = b.copy(c1);
            let c3 = b.copy(c2);

            // Dead pure chain
            let d0 = b.iconst(Type::I64, 7);
            let d1 = b.add(x, d0);
            let _d2 = b.mul(d1, d0);

            // Side-effecting store must survive
            b.store(ptr, 0, c3);
            b.ret(Some(c3));
        }

        assert!(verify_module(&module).is_ok());
        let stats = optimize_module(&mut module, OptLevel::Fast)?;
        assert!(verify_module(&module).is_ok());

        assert_eq!(stats.copies_propagated, 4); // c2, c3, store val, ret val
        assert_eq!(stats.insts_eliminated, 6); // 3 copies + 3 dead pure ops

        let func = module.funcs.first().ok_or(Error::InvalidEncoding)?;
        let x = *func
            .blocks
            .first()
            .and_then(|bb| bb.params.first())
            .ok_or(Error::InvalidEncoding)?;
        let entry = func.blocks.first().ok_or(Error::InvalidEncoding)?;
        assert_eq!(entry.insts.len(), 1); // Only the Store remains!
        assert_eq!(entry.term, Terminator::Return(Some(x)));
        Ok(())
    }

    #[test]
    fn local_cse_aggressive_vs_fast() -> Result<()> {
        let build_module = || -> Result<Module> {
            let mut module = Module::new();
            let f_id = module.define_func(
                "cse_test",
                Linkage::Export,
                CallConv::SysV64,
                ExecutionModel::Cpu,
                vec![Type::I64, Type::I64, Type::Ptr],
                Type::I64,
            )?;

            {
                let func = module.func_mut(f_id).ok_or(Error::InvalidEncoding)?;
                let mut b = FunctionBuilder::new(func);
                let a = *b.entry_params().first().ok_or(Error::InvalidEncoding)?;
                let c = *b.entry_params().get(1).ok_or(Error::InvalidEncoding)?;
                let ptr = *b.entry_params().get(2).ok_or(Error::InvalidEncoding)?;

                // Commutative duplicates: (a + c) and (c + a)
                let s1 = b.add(a, c);
                let s2 = b.add(c, a);
                // Duplicate comparisons
                let cmp1 = b.icmp(IntCC::Eq, s1, s2);
                let cmp2 = b.icmp(IntCC::Eq, s2, s1);
                let _ = b.select(cmp1, s1, s2);
                let sel2 = b.select(cmp2, s2, s1);

                // Memory loads must NOT be CSE'd across a store
                let l1 = b.load(Type::I64, ptr, 0);
                b.store(ptr, 0, sel2);
                let l2 = b.load(Type::I64, ptr, 0);

                let sum_loads = b.add(l1, l2);
                let out = b.add(sel2, sum_loads);
                b.ret(Some(out));
            }
            Ok(module)
        };

        let mut fast_mod = build_module()?;
        assert!(verify_module(&fast_mod).is_ok());
        let fast_stats = optimize_module(&mut fast_mod, OptLevel::Fast)?;
        assert!(verify_module(&fast_mod).is_ok());
        assert_eq!(fast_stats.cse_eliminated, 0);

        let mut aggr_mod = build_module()?;
        assert!(verify_module(&aggr_mod).is_ok());
        let aggr_stats = optimize_module(&mut aggr_mod, OptLevel::Aggressive)?;
        assert!(verify_module(&aggr_mod).is_ok());
        assert!(aggr_stats.cse_eliminated >= 2);
        assert!(aggr_stats.insts_eliminated >= 2);

        // Ensure both loads survived Aggressive CSE
        let func = aggr_mod.funcs.first().ok_or(Error::InvalidEncoding)?;
        let entry = func.blocks.first().ok_or(Error::InvalidEncoding)?;
        let load_count = entry
            .insts
            .iter()
            .filter_map(|&id| func.inst(id))
            .filter(|inst| matches!(inst.op, InstOp::Load { .. }))
            .count();
        assert_eq!(load_count, 2);
        Ok(())
    }

    #[test]
    fn power_profile_mapping_and_declarations() -> Result<()> {
        assert_eq!(
            OptLevel::for_power_profile(PowerProfile::BatterySaver),
            OptLevel::Fast
        );
        assert_eq!(
            OptLevel::for_power_profile(PowerProfile::Balanced),
            OptLevel::Standard
        );
        assert_eq!(
            OptLevel::for_power_profile(PowerProfile::Performance),
            OptLevel::Aggressive
        );

        let mut module = Module::new();
        let _ext = module.declare_func(
            "extern_fn",
            CallConv::SysV64,
            ExecutionModel::Cpu,
            vec![Type::I64],
            Type::I64,
        )?;
        assert!(verify_module(&module).is_ok());
        let stats = optimize_module(&mut module, OptLevel::Aggressive)?;
        assert!(verify_module(&module).is_ok());
        assert_eq!(stats, OptStats::default());
        Ok(())
    }
}
