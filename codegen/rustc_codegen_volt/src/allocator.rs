//! Allocator shims for `#[global_allocator]` and the default allocator.

use rustc_ast::expand::allocator::{
    AllocatorMethod, AllocatorTy, NO_ALLOC_SHIM_IS_UNSTABLE, default_fn_name, global_fn_name,
};
use rustc_middle::ty::TyCtxt;
use rustc_symbol_mangling::mangle_internal_symbol;

use volt_compiler::ir::function::{
    Call, Function, Jump, Opcode, Ret, RetPiece, Terminator,
};
use volt_compiler::ir::types::TypeKind;

use crate::VoltModule;

pub(crate) fn codegen_allocator(
    tcx: TyCtxt<'_>,
    module: &mut VoltModule,
    methods: &[AllocatorMethod],
) {
    let names: Vec<(String, String)> = methods
        .iter()
        .map(|method| {
            (
                mangle_internal_symbol(tcx, &global_fn_name(method.name)),
                mangle_internal_symbol(tcx, &default_fn_name(method.name)),
            )
        })
        .collect();

    for (method, (from, to)) in methods.iter().zip(names) {
        let mut f = Function::new();
        let usize_ty = f.types.intern(TypeKind::Int(
            volt_compiler::ir::types::IntDesc {
                signed: false,
                bits: 64,
            },
        ));
        let ptr_ty = f.types.ptr_global();
        let entry = f.append_block();

        let mut args = Vec::new();
        for input in method.inputs {
            match input.ty {
                AllocatorTy::Layout => {
                    args.push(f.append_block_param(entry, usize_ty));
                    args.push(f.append_block_param(entry, usize_ty));
                }
                AllocatorTy::Ptr | AllocatorTy::Usize => {
                    args.push(f.append_block_param(entry, usize_ty));
                }
                AllocatorTy::Never | AllocatorTy::ResultPtr | AllocatorTy::Unit => {
                    panic!("invalid allocator argument")
                }
            }
        }

        let args = f.intern_values(&args);
        let call = Call {
            symbol: f.intern_symbol(&to),
            args,
            is_variadic: false,
            num_fixed: 0,
            ret_dest: None,
            ret_regs: 0,
            ret_pieces: [RetPiece::default(); 4],
            sret: false,
        };
        match method.output {
            AllocatorTy::ResultPtr => {
                let result = f.append_inst(entry, ptr_ty, Opcode::Call(call));
                f.set_terminator(entry, Terminator::Ret(Ret::one(result)));
            }
            AllocatorTy::Unit => {
                f.append_stmt_raw(entry, Opcode::Call(call));
                f.set_terminator(entry, Terminator::Ret(Ret::none()));
            }
            AllocatorTy::Never => {
                f.append_stmt_raw(entry, Opcode::Call(call));
                let trap = f.append_block();
                let no_args = f.intern_values(&[]);
                f.set_terminator(
                    entry,
                    Terminator::Jump(Jump { target: trap, args: no_args }),
                );
                let no_args = f.intern_values(&[]);
                f.set_terminator(
                    trap,
                    Terminator::Jump(Jump { target: trap, args: no_args }),
                );
            }
            AllocatorTy::Layout | AllocatorTy::Ptr | AllocatorTy::Usize => {
                panic!("invalid allocator output")
            }
        }
        module.module.add_function(&from, f);
    }

    // Marker checked by `alloc` to reject old allocator shims.
    let mut f = Function::new();
    let entry = f.append_block();
    f.set_terminator(entry, Terminator::Ret(Ret::none()));
    module.module.add_function(
        &mangle_internal_symbol(tcx, NO_ALLOC_SHIM_IS_UNSTABLE),
        f,
    );
}
