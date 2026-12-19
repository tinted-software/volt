//! System V AMD64 ABI classification and register definitions.

use alloc::vec::Vec;
use volt_ir::Type;
use volt_isa_x86::{Gpr, Xmm};

/// Integer/pointer/bool argument registers in System V AMD64 order.
pub const GPR_ARG_REGS: [Gpr; 6] = [Gpr::Rdi, Gpr::Rsi, Gpr::Rdx, Gpr::Rcx, Gpr::R8, Gpr::R9];

/// Floating-point argument registers in System V AMD64 order.
pub const XMM_ARG_REGS: [Xmm; 8] = [
    Xmm::Xmm0,
    Xmm::Xmm1,
    Xmm::Xmm2,
    Xmm::Xmm3,
    Xmm::Xmm4,
    Xmm::Xmm5,
    Xmm::Xmm6,
    Xmm::Xmm7,
];

/// Callee-saved general-purpose registers in System V AMD64 (excluding `Rbp`/`Rsp`).
pub const CALLEE_SAVED_GPRS: [Gpr; 5] = [Gpr::Rbx, Gpr::R12, Gpr::R13, Gpr::R14, Gpr::R15];

/// Location assigned to a function parameter or call argument under System V AMD64.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArgLoc {
    Gpr(Gpr),
    Xmm(Xmm),
    Stack(u32),
}

/// Classifies parameter types into System V AMD64 register or stack argument locations.
pub fn classify_params(params: &[Type]) -> Vec<ArgLoc> {
    let mut gpr_idx = 0usize;
    let mut xmm_idx = 0usize;
    let mut stack_idx = 0u32;
    let mut locs = Vec::with_capacity(params.len());

    for &ty in params {
        if ty.is_float() {
            if let Some(&reg) = XMM_ARG_REGS.get(xmm_idx) {
                xmm_idx += 1;
                locs.push(ArgLoc::Xmm(reg));
            } else {
                locs.push(ArgLoc::Stack(stack_idx));
                stack_idx = stack_idx.saturating_add(1);
            }
        } else if let Some(&reg) = GPR_ARG_REGS.get(gpr_idx) {
            gpr_idx += 1;
            locs.push(ArgLoc::Gpr(reg));
        } else {
            locs.push(ArgLoc::Stack(stack_idx));
            stack_idx = stack_idx.saturating_add(1);
        }
    }

    locs
}

/// Returns the ABI return location for `ty`, or `None` for `Type::Void`.
#[inline]
pub const fn ret_loc(ty: Type) -> Option<ArgLoc> {
    match ty {
        Type::Void => None,
        Type::F16 | Type::F32 | Type::F64 => Some(ArgLoc::Xmm(Xmm::Xmm0)),
        Type::Bool | Type::I8 | Type::I16 | Type::I32 | Type::I64 | Type::Ptr => {
            Some(ArgLoc::Gpr(Gpr::Rax))
        }
    }
}
