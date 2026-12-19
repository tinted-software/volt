//! Unreachable block pruning and iterative dead code elimination (DCE).

use alloc::vec;
use alloc::vec::Vec;
use volt_ir::{BlockId, Function, Terminator, ValueOrigin};

use crate::OptStats;

fn prune_unreachable_blocks(func: &mut Function, stats: &mut OptStats) {
    let num_blocks = func.blocks.len();
    if num_blocks == 0 {
        return;
    }

    let mut reachable = vec![false; num_blocks];
    let mut stack = Vec::with_capacity(num_blocks);

    if let Some(entry) = reachable.get_mut(0) {
        *entry = true;
    }
    stack.push(0usize);

    while let Some(blk_idx) = stack.pop() {
        let Some(block) = func.blocks.get(blk_idx) else {
            continue;
        };
        for succ in block.term.successors().into_iter().flatten() {
            let s_idx = succ.index();
            if reachable.get(s_idx).copied() == Some(false) {
                if let Some(slot) = reachable.get_mut(s_idx) {
                    *slot = true;
                }
                stack.push(s_idx);
            }
        }
    }

    let unreachable_count = reachable.iter().filter(|&&r| !r).count();
    if unreachable_count == 0 {
        return;
    }

    let mut block_remap: Vec<Option<BlockId>> = vec![None; num_blocks];
    let old_blocks = core::mem::take(&mut func.blocks);
    let mut new_blocks = Vec::with_capacity(num_blocks - unreachable_count);

    for (old_idx, block) in old_blocks.into_iter().enumerate() {
        if reachable.get(old_idx).copied() == Some(true)
            && let Ok(new_idx_u32) = u32::try_from(new_blocks.len())
            && let Some(new_bb) = BlockId::from_index(new_idx_u32)
        {
            if let Some(slot) = block_remap.get_mut(old_idx) {
                *slot = Some(new_bb);
            }
            new_blocks.push(block);
        }
    }

    // Remap BlockIds in BlockParam origins and surviving terminators.
    for val_def in &mut func.values {
        if let ValueOrigin::BlockParam { block, .. } = &mut val_def.origin
            && let Some(Some(new_bb)) = block_remap.get(block.index()).copied()
        {
            *block = new_bb;
        }
    }

    for block in &mut new_blocks {
        match &mut block.term {
            Terminator::Jump { target, .. } => {
                if let Some(Some(new_bb)) = block_remap.get(target.index()).copied() {
                    *target = new_bb;
                }
            }
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                if let Some(Some(new_bb)) = block_remap.get(then_bb.index()).copied() {
                    *then_bb = new_bb;
                }
                if let Some(Some(new_bb)) = block_remap.get(else_bb.index()).copied() {
                    *else_bb = new_bb;
                }
            }
            Terminator::Unreachable | Terminator::Return(_) => {}
        }
    }

    func.blocks = new_blocks;
    stats.blocks_eliminated += unreachable_count;
}

pub(crate) fn run(func: &mut Function, stats: &mut OptStats) {
    if func.is_declaration() {
        return;
    }

    prune_unreachable_blocks(func, stats);

    let mut use_counts = vec![0usize; func.values.len()];
    for block in &func.blocks {
        for &inst_id in &block.insts {
            if let Some(inst) = func.insts.get(inst_id.index()) {
                inst.op.visit_uses(&func.value_pool, |v| {
                    if let Some(c) = use_counts.get_mut(v.index()) {
                        *c += 1;
                    }
                });
            }
        }
        block.term.visit_uses(&func.value_pool, |v| {
            if let Some(c) = use_counts.get_mut(v.index()) {
                *c += 1;
            }
        });
    }

    let mut dead = vec![false; func.insts.len()];
    loop {
        let mut removed_any = false;
        for block in &mut func.blocks {
            let mut block_removed = false;
            for &inst_id in block.insts.iter().rev() {
                let Some(inst) = func.insts.get(inst_id.index()) else {
                    continue;
                };
                if inst.op.has_side_effects() || inst.op.may_trap() {
                    continue;
                }
                let is_unused = match inst.result {
                    Some(res) => use_counts.get(res.index()).copied().unwrap_or(0) == 0,
                    None => true,
                };
                if is_unused {
                    if let Some(slot) = dead.get_mut(inst_id.index()) {
                        *slot = true;
                    }
                    inst.op.visit_uses(&func.value_pool, |v| {
                        if let Some(c) = use_counts.get_mut(v.index()) {
                            *c = c.saturating_sub(1);
                        }
                    });
                    stats.insts_eliminated += 1;
                    block_removed = true;
                    removed_any = true;
                }
            }
            if block_removed {
                block
                    .insts
                    .retain(|id| !dead.get(id.index()).copied().unwrap_or(false));
            }
        }
        if !removed_any {
            break;
        }
    }
}
