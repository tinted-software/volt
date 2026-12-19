//! Transitive SSA copy propagation pass.

use alloc::vec;
use alloc::vec::Vec;
use volt_ir::{Function, InstOp, ValueId};

use crate::{OptStats, reachable_rpo};

/// Resolves a `Copy` chain `a -> b -> c` with Floyd's cycle detection.
#[inline]
fn resolve_copy(val: ValueId, copy_src: &[Option<ValueId>]) -> ValueId {
    let mut slow = val;
    let mut fast = val;
    loop {
        let Some(next1) = copy_src.get(fast.index()).copied().flatten() else {
            return fast;
        };
        let Some(next2) = copy_src.get(next1.index()).copied().flatten() else {
            return next1;
        };
        fast = next2;
        let Some(next_slow) = copy_src.get(slow.index()).copied().flatten() else {
            return fast;
        };
        slow = next_slow;
        if slow == fast {
            return val;
        }
    }
}

pub(crate) fn run(func: &mut Function, stats: &mut OptStats) {
    if func.is_declaration() {
        return;
    }

    let rpo = reachable_rpo(func);
    let mut copy_src: Vec<Option<ValueId>> = vec![None; func.values.len()];

    for &blk_idx in &rpo {
        let Some(block) = func.blocks.get(blk_idx) else {
            continue;
        };
        for &inst_id in &block.insts {
            let Some(inst) = func.insts.get(inst_id.index()) else {
                continue;
            };
            if let InstOp::Copy(src) = inst.op
                && let Some(res) = inst.result
                && let Some(slot) = copy_src.get_mut(res.index())
            {
                *slot = Some(src);
            }
        }
    }

    let blocks = &mut func.blocks;
    let insts = &mut func.insts;
    let pool = &mut func.value_pool;

    for &blk_idx in &rpo {
        let Some(block) = blocks.get_mut(blk_idx) else {
            continue;
        };
        for &inst_id in &block.insts {
            let Some(inst) = insts.get_mut(inst_id.index()) else {
                continue;
            };
            inst.op.rewrite_uses(pool, |v| {
                if copy_src.get(v.index()).copied().flatten().is_some() {
                    let resolved = resolve_copy(v, &copy_src);
                    if resolved != v {
                        stats.copies_propagated += 1;
                    }
                    resolved
                } else {
                    v
                }
            });
        }
        block.term.rewrite_uses(pool, |v| {
            if copy_src.get(v.index()).copied().flatten().is_some() {
                let resolved = resolve_copy(v, &copy_src);
                if resolved != v {
                    stats.copies_propagated += 1;
                }
                resolved
            } else {
                v
            }
        });
    }
}
