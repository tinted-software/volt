//! Liveness analysis and linear-scan register allocation for `x86_64`.

use alloc::vec;
use alloc::vec::Vec;
use volt_core::{Error, Result};
use volt_ir::{BlockId, ExecutionModel, Function, InstOp, Type};
use volt_isa_x86::{Gpr, Xmm};

use crate::CodegenConfig;
use crate::x86_64::abi::{ArgLoc, CALLEE_SAVED_GPRS, classify_params};

/// Caller-saved GPRs available to the register allocator (`R10`/`R11` are scratch).
const CALLER_SAVED_ALLOC_GPRS: [Gpr; 7] = [
    Gpr::Rdi,
    Gpr::Rsi,
    Gpr::R8,
    Gpr::R9,
    Gpr::Rdx,
    Gpr::Rcx,
    Gpr::Rax,
];

/// Allocatable XMM registers (`Xmm14`/`Xmm15` are scratch).
const ALLOC_XMMS: [Xmm; 14] = [
    Xmm::Xmm0,
    Xmm::Xmm1,
    Xmm::Xmm2,
    Xmm::Xmm3,
    Xmm::Xmm4,
    Xmm::Xmm5,
    Xmm::Xmm6,
    Xmm::Xmm7,
    Xmm::Xmm8,
    Xmm::Xmm9,
    Xmm::Xmm10,
    Xmm::Xmm11,
    Xmm::Xmm12,
    Xmm::Xmm13,
];

/// Assigned storage location for an SSA `ValueId`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValLoc {
    Gpr(Gpr),
    Xmm(Xmm),
    /// Negative displacement from `Rbp`, e.g., `[rbp + offset]` where `offset < 0`.
    Spill(i32),
}

/// Complete register allocation and stack frame layout for a single function.
#[derive(Debug, Clone)]
pub struct RegAllocResult {
    pub rpo: Vec<BlockId>,
    pub locs: Vec<ValLoc>,
    pub used_callee_saved: Vec<Gpr>,
    pub stack_slot_offsets: Vec<i32>,
    pub indirect_call_slot: Option<i32>,
    pub frame_size: u32,
}

#[derive(Debug, Clone, Copy)]
struct Interval {
    val_idx: usize,
    start: u32,
    end: u32,
    defined: bool,
    is_float: bool,
    crosses_call: bool,
    crosses_div: bool,
    crosses_shift: bool,
}

#[derive(Debug, Clone)]
struct BitSet {
    words: Vec<u64>,
}

impl BitSet {
    fn new(num_bits: usize) -> Self {
        let num_words = num_bits.div_ceil(64);
        Self {
            words: vec![0; num_words],
        }
    }

    #[inline]
    fn insert(&mut self, bit: usize) {
        let word_idx = bit / 64;
        let bit_idx = bit % 64;
        if let Some(w) = self.words.get_mut(word_idx) {
            *w |= 1u64 << bit_idx;
        }
    }

    #[inline]
    fn remove(&mut self, bit: usize) {
        let word_idx = bit / 64;
        let bit_idx = bit % 64;
        if let Some(w) = self.words.get_mut(word_idx) {
            *w &= !(1u64 << bit_idx);
        }
    }

    fn union_with(&mut self, other: &Self) -> bool {
        let mut changed = false;
        for (dst, &src) in self.words.iter_mut().zip(other.words.iter()) {
            let next = *dst | src;
            if next != *dst {
                *dst = next;
                changed = true;
            }
        }
        changed
    }

    fn for_each_set(&self, mut f: impl FnMut(usize)) {
        for (w_idx, &word) in self.words.iter().enumerate() {
            let mut w = word;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                f(w_idx * 64 + tz);
                w &= w - 1;
            }
        }
    }
}

#[inline]
const fn align_up_u32(val: u32, align: u32) -> Option<u32> {
    if align <= 1 {
        return Some(val);
    }
    let mask = align - 1;
    match val.checked_add(mask) {
        Some(v) => Some(v & !mask),
        None => None,
    }
}

fn check_supported_type(ty: Type) -> Result<()> {
    if ty == Type::F16 {
        Err(Error::Unsupported)
    } else {
        Ok(())
    }
}

fn compute_rpo(func: &Function) -> (Vec<BlockId>, Vec<Option<usize>>) {
    let n = func.blocks.len();
    let mut visited = vec![false; n];
    let mut postorder = Vec::with_capacity(n);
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
    let mut rpo = Vec::with_capacity(postorder.len());
    let mut rpo_num = vec![None; n];
    for (rpo_idx, &blk_idx) in postorder.iter().enumerate() {
        if let Ok(idx_u32) = u32::try_from(blk_idx)
            && let Some(bb) = BlockId::from_index(idx_u32)
        {
            rpo.push(bb);
            if let Some(slot) = rpo_num.get_mut(blk_idx) {
                *slot = Some(rpo_idx);
            }
        }
    }

    (rpo, rpo_num)
}

#[inline]
fn gpr_allowed(gpr: Gpr, iv: &Interval) -> bool {
    let is_callee_saved = CALLEE_SAVED_GPRS.contains(&gpr);
    if iv.crosses_call && !is_callee_saved {
        return false;
    }
    if iv.crosses_div && matches!(gpr, Gpr::Rax | Gpr::Rdx) {
        return false;
    }
    if iv.crosses_shift && gpr == Gpr::Rcx {
        return false;
    }
    true
}

/// Runs liveness analysis, linear-scan register allocation, and stack layout for `func`.
pub fn allocate_registers(func: &Function, config: CodegenConfig) -> Result<RegAllocResult> {
    if func.exec_model != ExecutionModel::Cpu {
        return Err(Error::Unsupported);
    }
    check_supported_type(func.ret)?;
    for &p in &func.params {
        check_supported_type(p)?;
    }
    for v in &func.values {
        check_supported_type(v.ty)?;
    }

    let (rpo, rpo_num) = compute_rpo(func);
    let num_rpo = rpo.len();
    let num_vals = func.values.len();

    // 1. Backward dataflow liveness over reachable RPO blocks.
    let mut live_in: Vec<BitSet> = vec![BitSet::new(num_vals); num_rpo];
    let mut live_out: Vec<BitSet> = vec![BitSet::new(num_vals); num_rpo];

    let mut changed = true;
    while changed {
        changed = false;
        for rpo_idx in (0..num_rpo).rev() {
            let Some(&bb) = rpo.get(rpo_idx) else {
                continue;
            };
            let Some(block) = func.block(bb) else {
                continue;
            };

            let mut out_set = BitSet::new(num_vals);
            for succ in block.term.successors().into_iter().flatten() {
                if let Some(succ_rpo) = rpo_num.get(succ.index()).copied().flatten()
                    && let Some(succ_in) = live_in.get(succ_rpo)
                    && let Some(succ_blk) = func.block(succ)
                {
                    let mut filtered = succ_in.clone();
                    for &param_val in &succ_blk.params {
                        filtered.remove(param_val.index());
                    }
                    out_set.union_with(&filtered);
                }
            }

            if let Some(slot) = live_out.get_mut(rpo_idx) {
                *slot = out_set.clone();
            }

            let mut cur = out_set;
            block.term.visit_uses(&func.value_pool, |v| {
                cur.insert(v.index());
            });

            for &inst_id in block.insts.iter().rev() {
                if let Some(inst) = func.inst(inst_id) {
                    if let Some(res) = inst.result {
                        cur.remove(res.index());
                    }
                    inst.op.visit_uses(&func.value_pool, |v| {
                        cur.insert(v.index());
                    });
                }
            }

            for &param_val in &block.params {
                cur.remove(param_val.index());
            }

            if let Some(in_slot) = live_in.get_mut(rpo_idx)
                && *in_slot != cur
            {
                *in_slot = cur;
                changed = true;
            }
        }
    }

    // 2. Build linear live intervals and special-register crossing masks.
    let mut intervals: Vec<Interval> = (0..num_vals)
        .map(|val_idx| {
            let is_float = func.values.get(val_idx).is_some_and(|v| v.ty.is_float());
            Interval {
                val_idx,
                start: u32::MAX,
                end: 0,
                defined: false,
                is_float,
                crosses_call: false,
                crosses_div: false,
                crosses_shift: false,
            }
        })
        .collect();

    let mut block_start = vec![0u32; num_rpo];
    let mut block_end = vec![0u32; num_rpo];
    let mut call_pts: Vec<(u32, u32)> = Vec::new();
    let mut div_pts: Vec<(u32, u32)> = Vec::new();
    let mut shift_pts: Vec<(u32, u32)> = Vec::new();
    let mut max_outgoing_stack_args: u32 = 0;
    let mut has_indirect_call = false;

    let mut pt: u32 = 0;
    for (rpo_idx, &bb) in rpo.iter().enumerate() {
        let Some(block) = func.block(bb) else {
            continue;
        };

        let entry_pt = pt;
        if let Some(slot) = block_start.get_mut(rpo_idx) {
            *slot = entry_pt;
        }
        pt = pt.saturating_add(2);

        for &param_val in &block.params {
            if let Some(iv) = intervals.get_mut(param_val.index()) {
                iv.defined = true;
                iv.start = entry_pt;
                iv.end = iv.end.max(entry_pt.saturating_add(1));
            }
        }

        for &inst_id in &block.insts {
            let use_pt = pt;
            let def_pt = pt.saturating_add(1);
            pt = pt.saturating_add(2);

            let Some(inst) = func.inst(inst_id) else {
                continue;
            };

            inst.op.visit_uses(&func.value_pool, |v| {
                if let Some(iv) = intervals.get_mut(v.index()) {
                    iv.end = iv.end.max(use_pt);
                }
            });

            if let Some(res) = inst.result
                && let Some(iv) = intervals.get_mut(res.index())
            {
                iv.defined = true;
                iv.start = def_pt;
                iv.end = iv.end.max(def_pt);
            }

            match inst.op {
                InstOp::Call { args, .. } => {
                    call_pts.push((use_pt, def_pt));
                    let arg_types: Vec<Type> = func
                        .value_range(args)
                        .iter()
                        .filter_map(|&v| func.value_type(v))
                        .collect();
                    let stack_count = classify_params(&arg_types)
                        .into_iter()
                        .filter(|loc| matches!(loc, ArgLoc::Stack(_)))
                        .count() as u32;
                    max_outgoing_stack_args = max_outgoing_stack_args.max(stack_count);
                }
                InstOp::CallIndirect { args, .. } => {
                    has_indirect_call = true;
                    call_pts.push((use_pt, def_pt));
                    let arg_types: Vec<Type> = func
                        .value_range(args)
                        .iter()
                        .filter_map(|&v| func.value_type(v))
                        .collect();
                    let stack_count = classify_params(&arg_types)
                        .into_iter()
                        .filter(|loc| matches!(loc, ArgLoc::Stack(_)))
                        .count() as u32;
                    max_outgoing_stack_args = max_outgoing_stack_args.max(stack_count);
                }
                InstOp::SDiv(_, _)
                | InstOp::UDiv(_, _)
                | InstOp::SRem(_, _)
                | InstOp::URem(_, _) => {
                    div_pts.push((use_pt, def_pt));
                }
                InstOp::Shl(_, _) | InstOp::LShr(_, _) | InstOp::AShr(_, _) => {
                    shift_pts.push((use_pt, def_pt));
                }
                _ => {}
            }
        }

        let term_pt = pt;
        pt = pt.saturating_add(2);
        block.term.visit_uses(&func.value_pool, |v| {
            if let Some(iv) = intervals.get_mut(v.index()) {
                iv.end = iv.end.max(term_pt);
            }
        });
        if let Some(slot) = block_end.get_mut(rpo_idx) {
            *slot = term_pt.saturating_add(1);
        }
    }

    for rpo_idx in 0..num_rpo {
        let b_start = block_start.get(rpo_idx).copied().unwrap_or(0);
        let b_end = block_end.get(rpo_idx).copied().unwrap_or(0);
        if let Some(in_set) = live_in.get(rpo_idx) {
            in_set.for_each_set(|v_idx| {
                if let Some(iv) = intervals.get_mut(v_idx)
                    && iv.defined
                {
                    iv.end = iv.end.max(b_start);
                }
            });
        }
        if let Some(out_set) = live_out.get(rpo_idx) {
            out_set.for_each_set(|v_idx| {
                if let Some(iv) = intervals.get_mut(v_idx)
                    && iv.defined
                {
                    iv.end = iv.end.max(b_end);
                }
            });
        }
    }

    for iv in &mut intervals {
        if !iv.defined {
            continue;
        }
        iv.crosses_call = call_pts.iter().any(|&(u, d)| iv.start < d && iv.end > u);
        iv.crosses_div = div_pts.iter().any(|&(u, d)| iv.start < d && iv.end > u);
        iv.crosses_shift = shift_pts.iter().any(|&(u, d)| iv.start < d && iv.end > u);
    }

    // 3. Linear-scan register allocation.
    let mut active_list: Vec<Interval> =
        intervals.iter().copied().filter(|iv| iv.defined).collect();
    active_list.sort_by_key(|iv| (iv.start, iv.end, iv.val_idx));

    let reg_cap = config.max_registers.map(|n| n as usize);
    let mut distinct_gprs: Vec<Gpr> = Vec::new();
    let mut distinct_xmms: Vec<Xmm> = Vec::new();

    let mut active_gpr: Vec<(usize, Gpr, u32)> = Vec::new();
    let mut active_xmm: Vec<(usize, Xmm, u32)> = Vec::new();

    let mut locs = vec![ValLoc::Spill(0); num_vals];
    let mut spilled_vals: Vec<usize> = Vec::new();

    for cur in active_list {
        active_gpr.retain(|&(_, _, end)| end >= cur.start);
        active_xmm.retain(|&(_, _, end)| end >= cur.start);

        if cur.is_float {
            if cur.crosses_call {
                spilled_vals.push(cur.val_idx);
                continue;
            }

            let mut chosen: Option<Xmm> = None;
            for &xmm in &ALLOC_XMMS {
                let busy = active_xmm.iter().any(|&(_, r, _)| r == xmm);
                if busy {
                    continue;
                }
                let allowed_by_cap = match reg_cap {
                    None => true,
                    Some(cap) => distinct_xmms.contains(&xmm) || distinct_xmms.len() < cap,
                };
                if allowed_by_cap {
                    chosen = Some(xmm);
                    break;
                }
            }

            if let Some(xmm) = chosen {
                if !distinct_xmms.contains(&xmm) {
                    distinct_xmms.push(xmm);
                }
                if let Some(slot) = locs.get_mut(cur.val_idx) {
                    *slot = ValLoc::Xmm(xmm);
                }
                active_xmm.push((cur.val_idx, xmm, cur.end));
            } else if let Some((pos, &(victim_val, victim_xmm, victim_end))) = active_xmm
                .iter()
                .enumerate()
                .max_by_key(|&(_, &(_, _, end))| end)
                && victim_end > cur.end
            {
                if let Some(slot) = locs.get_mut(cur.val_idx) {
                    *slot = ValLoc::Xmm(victim_xmm);
                }
                spilled_vals.push(victim_val);
                if let Some(entry) = active_xmm.get_mut(pos) {
                    *entry = (cur.val_idx, victim_xmm, cur.end);
                }
            } else {
                spilled_vals.push(cur.val_idx);
            }
        } else {
            let candidate_order: &[Gpr] = if cur.crosses_call {
                &CALLEE_SAVED_GPRS
            } else {
                // Prefer caller-saved registers first to avoid callee-saved push/pop overhead.
                &[
                    Gpr::Rdi,
                    Gpr::Rsi,
                    Gpr::R8,
                    Gpr::R9,
                    Gpr::Rdx,
                    Gpr::Rcx,
                    Gpr::Rax,
                    Gpr::Rbx,
                    Gpr::R12,
                    Gpr::R13,
                    Gpr::R14,
                    Gpr::R15,
                ]
            };

            let mut chosen: Option<Gpr> = None;
            for &gpr in candidate_order {
                if !gpr_allowed(gpr, &cur) {
                    continue;
                }
                let busy = active_gpr.iter().any(|&(_, r, _)| r == gpr);
                if busy {
                    continue;
                }
                let allowed_by_cap = match reg_cap {
                    None => true,
                    Some(cap) => distinct_gprs.contains(&gpr) || distinct_gprs.len() < cap,
                };
                if allowed_by_cap {
                    chosen = Some(gpr);
                    break;
                }
            }
            let _ = CALLER_SAVED_ALLOC_GPRS;

            if let Some(gpr) = chosen {
                if !distinct_gprs.contains(&gpr) {
                    distinct_gprs.push(gpr);
                }
                if let Some(slot) = locs.get_mut(cur.val_idx) {
                    *slot = ValLoc::Gpr(gpr);
                }
                active_gpr.push((cur.val_idx, gpr, cur.end));
            } else if let Some((pos, &(victim_val, victim_gpr, victim_end))) = active_gpr
                .iter()
                .enumerate()
                .filter(|&(_, &(_, gpr, _))| gpr_allowed(gpr, &cur))
                .max_by_key(|&(_, &(_, _, end))| end)
                && victim_end > cur.end
            {
                if let Some(slot) = locs.get_mut(cur.val_idx) {
                    *slot = ValLoc::Gpr(victim_gpr);
                }
                spilled_vals.push(victim_val);
                if let Some(entry) = active_gpr.get_mut(pos) {
                    *entry = (cur.val_idx, victim_gpr, cur.end);
                }
            } else {
                spilled_vals.push(cur.val_idx);
            }
        }
    }

    // 4. Collect used callee-saved registers and lay out the stack frame.
    let mut used_callee_saved = Vec::new();
    for &cs in &CALLEE_SAVED_GPRS {
        if locs.contains(&ValLoc::Gpr(cs)) {
            used_callee_saved.push(cs);
        }
    }

    let saved_bytes =
        u32::try_from(used_callee_saved.len().saturating_mul(8)).map_err(|_| Error::OutOfMemory)?;
    let mut local_top = saved_bytes;

    let mut stack_slot_offsets = Vec::with_capacity(func.stack_slots.len());
    for slot in &func.stack_slots {
        let eff_align = slot.align.max(8);
        let eff_size = slot.size.max(1);
        let next = local_top
            .checked_add(eff_size)
            .and_then(|v| align_up_u32(v, eff_align))
            .ok_or(Error::OutOfMemory)?;
        local_top = next;
        let disp = i32::try_from(local_top).map_err(|_| Error::OutOfMemory)?;
        stack_slot_offsets.push(-disp);
    }

    for &v_idx in &spilled_vals {
        let next = local_top
            .checked_add(8)
            .and_then(|v| align_up_u32(v, 8))
            .ok_or(Error::OutOfMemory)?;
        local_top = next;
        let disp = i32::try_from(local_top).map_err(|_| Error::OutOfMemory)?;
        if let Some(slot) = locs.get_mut(v_idx) {
            *slot = ValLoc::Spill(-disp);
        }
    }

    let indirect_call_slot = if has_indirect_call {
        let next = local_top
            .checked_add(8)
            .and_then(|v| align_up_u32(v, 8))
            .ok_or(Error::OutOfMemory)?;
        local_top = next;
        let disp = i32::try_from(local_top).map_err(|_| Error::OutOfMemory)?;
        Some(-disp)
    } else {
        None
    };

    let outgoing_bytes = max_outgoing_stack_args
        .checked_mul(8)
        .ok_or(Error::OutOfMemory)?;
    let total_below_rbp = local_top
        .checked_add(outgoing_bytes)
        .and_then(|v| align_up_u32(v, 16))
        .ok_or(Error::OutOfMemory)?;
    let frame_size = total_below_rbp
        .checked_sub(saved_bytes)
        .ok_or(Error::OutOfMemory)?;

    Ok(RegAllocResult {
        rpo,
        locs,
        used_callee_saved,
        stack_slot_offsets,
        indirect_call_slot,
        frame_size,
    })
}

impl PartialEq for BitSet {
    fn eq(&self, other: &Self) -> bool {
        self.words == other.words
    }
}

impl Eq for BitSet {}
