//! `rustc_codegen_volt`: a rustc codegen backend that lowers MIR to
//! volt-compiler's SSA IR and emits x86_64 ELF objects.
//!
//! This crate is a rustc codegen backend, so it uses `rustc_private` and must
//! be built with either a nightly/dev rustc or `RUSTC_BOOTSTRAP=1`.

#![feature(rustc_private)]
#![allow(unused_extern_crates)]

extern crate rustc_abi;
extern crate rustc_ast;
extern crate rustc_attr_ir;
extern crate rustc_codegen_ssa;
extern crate rustc_data_structures;
extern crate rustc_driver;
extern crate rustc_errors;
extern crate rustc_hir;
extern crate rustc_middle;
extern crate rustc_session;
extern crate rustc_span;
extern crate rustc_symbol_mangling;
extern crate rustc_target;

use std::any::Any;
use std::convert::Infallible;
use std::path::PathBuf;
use std::sync::Arc;

use rustc_codegen_ssa::back::lto::ThinModule;
use rustc_codegen_ssa::back::write::{
    CodegenContext, FatLtoInput, ModuleConfig, SharedEmitter, TargetMachineFactoryFn, ThinLtoInput,
};
use rustc_codegen_ssa::traits::{CodegenBackend, ExtraBackendMethods, WriteBackendMethods};
use rustc_codegen_ssa::{
    CachedModuleCodegen, CompiledModule, CompiledModules, CrateInfo, ModuleCodegen,
};
use rustc_data_structures::profiling::SelfProfilerRef;
use rustc_errors::DiagCtxtHandle;
use rustc_middle::dep_graph::{BorrowedIncrCompSession, IncrCompSession};
use rustc_middle::mono::MonoItem;
use rustc_middle::ty::TyCtxt;
use rustc_session::output::OutputType;
use rustc_session::{EarlySession, Session};
use rustc_span::Symbol;

use volt_compiler::target::x86_64::link::Module;

mod allocator;
mod lower;

#[derive(Default)]
struct VoltModule {
    module: Module,
}

#[derive(Copy, Clone)]
struct VoltDriver;

impl CodegenBackend for VoltDriver {
    fn name(&self) -> &'static str {
        "volt"
    }

    fn init(
        &mut self,
        _sess: &EarlySession,
    ) -> (rustc_session::CodegenBackendInit, rustc_codegen_ssa::TargetConfig) {
        use rustc_data_structures::unord::UnordSet;
        use rustc_span::sym;

        let features = if _sess.target.arch == rustc_target::spec::Arch::X86_64 {
            vec![sym::fxsr, sym::sse, sym::sse2, Symbol::intern("x87")]
        } else {
            Vec::new()
        };
        (
            Default::default(),
            rustc_codegen_ssa::TargetConfig {
                rust_target_features: UnordSet::from_iter(features),
                has_reliable_f16: false,
                has_reliable_f16_math: false,
                has_reliable_f16b: false,
                has_reliable_f128: false,
                has_reliable_f128_math: false,
            },
        )
    }

    fn target_cpu(&self, sess: &Session) -> String {
        match sess.opts.cg.target_cpu {
            Some(ref name) => name.clone(),
            None => sess.target.cpu.as_ref().to_owned(),
        }
    }

    fn codegen_crate(&self, tcx: TyCtxt<'_>) -> Box<dyn Any> {
        Box::new(rustc_codegen_ssa::base::codegen_crate(VoltDriver, tcx))
    }

    fn join_codegen(
        &self,
        ongoing_codegen: Box<dyn Any>,
        sess: &Session,
        incr_comp_session: Option<&mut IncrCompSession>,
        crate_info: &CrateInfo,
    ) -> CompiledModules {
        ongoing_codegen
            .downcast::<rustc_codegen_ssa::back::write::OngoingCodegen<VoltDriver>>()
            .unwrap()
            .join(sess, incr_comp_session, crate_info)
    }
}

impl ExtraBackendMethods for VoltDriver {
    type Module = VoltModule;

    fn codegen_allocator(
        &self,
        tcx: TyCtxt<'_>,
        _module_name: &str,
        methods: &[rustc_ast::expand::allocator::AllocatorMethod],
    ) -> Self::Module {
        let mut module = VoltModule::default();
        allocator::codegen_allocator(tcx, &mut module, methods);
        module
    }

    fn compile_codegen_unit(
        &self,
        tcx: TyCtxt<'_>,
        cgu_name: Symbol,
        _bitcode_needed: bool,
    ) -> (ModuleCodegen<Self::Module>, u64) {
        let cgu = tcx.codegen_unit(cgu_name);
        let mono_items = cgu.items_in_deterministic_order(tcx);
        let mut module = VoltModule::default();
        for (mono_item, item_data) in mono_items {
            match mono_item {
                MonoItem::Fn(instance) => {
                    let symbol = tcx.symbol_name(instance).name.to_string();
                    let f = lower::codegen_fn(tcx, instance, item_data.linkage, &mut module.module);
                    if std::env::var_os("VOLT_DUMP_IR").is_some() {
                        eprintln!("=== {symbol}\n{f:?}");
                    }
                    module.module.add_function(&symbol, f);
                }
                MonoItem::Static(def_id) => {
                    lower::codegen_static(tcx, &mut module.module, def_id, item_data.linkage)
                }
                MonoItem::GlobalAsm(item_id) => {
                    tcx.dcx().span_fatal(
                        tcx.def_span(item_id.owner_id.def_id),
                        "global_asm! is not supported by rustc_codegen_volt yet",
                    );
                }
            }
        }
        (ModuleCodegen::new_regular(cgu_name.to_string(), module), 0)
    }
}

impl WriteBackendMethods for VoltDriver {
    type Module = VoltModule;
    type ModuleBuffer = Infallible;
    type TargetMachine = ();
    type ThinData = Infallible;

    fn target_machine_factory(&self, _sess: &Session) -> TargetMachineFactoryFn<Self> {
        Arc::new(|_, _| ())
    }

    fn optimize_and_codegen_fat_lto(
        _sess: &Session,
        _cgcx: &CodegenContext,
        _shared_emitter: &SharedEmitter,
        _tm_factory: TargetMachineFactoryFn<Self>,
        _exported_symbols_for_lto: &[String],
        _each_linked_rlib_for_lto: &[PathBuf],
        _modules: Vec<FatLtoInput<Self>>,
    ) -> CompiledModule {
        unreachable!("LTO is not supported by rustc_codegen_volt")
    }

    fn run_thin_lto(
        _cgcx: &CodegenContext,
        _prof: &SelfProfilerRef,
        _incr_comp_session: Option<&BorrowedIncrCompSession>,
        _dcx: DiagCtxtHandle<'_>,
        _exported_symbols_for_lto: &[String],
        _each_linked_rlib_for_lto: &[PathBuf],
        _modules: Vec<ThinLtoInput<Self>>,
    ) -> (Vec<ThinModule<Self>>, Vec<CachedModuleCodegen>) {
        unreachable!("LTO is not supported by rustc_codegen_volt")
    }

    fn optimize(
        _cgcx: &CodegenContext,
        _prof: &SelfProfilerRef,
        _shared_emitter: &SharedEmitter,
        _module: &mut ModuleCodegen<Self::Module>,
        _config: &ModuleConfig,
    ) {
    }

    fn optimize_and_codegen_thin(
        _cgcx: &CodegenContext,
        _prof: &SelfProfilerRef,
        _shared_emitter: &SharedEmitter,
        _tm_factory: TargetMachineFactoryFn<Self>,
        _thin: ThinModule<Self>,
    ) -> CompiledModule {
        unreachable!("LTO is not supported by rustc_codegen_volt")
    }

    fn codegen(
        cgcx: &CodegenContext,
        _prof: &SelfProfilerRef,
        _shared_emitter: &SharedEmitter,
        module: ModuleCodegen<Self::Module>,
        _config: &ModuleConfig,
    ) -> CompiledModule {
        let name = module.name.clone();
        let kind = module.kind;
        let bytes = volt_compiler::target::x86_64::object::write_module(&module.module_llvm.module)
            .unwrap_or_else(|err| panic!("failed to write object file: {err}"));
        let path = cgcx
            .output_filenames
            .temp_path_for_cgu(OutputType::Object, &name);
        std::fs::write(&path, bytes).expect("failed to write object file");
        CompiledModule {
            name,
            kind,
            object: Some(path),
            global_asm_object: None,
            dwarf_object: None,
            bytecode: None,
            assembly: None,
            llvm_ir: None,
        }
    }

    fn serialize_module(_module: Self::Module, _is_thin: bool) -> Self::ModuleBuffer {
        unreachable!("LTO is not supported by rustc_codegen_volt")
    }
}

/// Entry point for a hot-plugged rustc codegen backend.
#[unsafe(no_mangle)]
pub fn __rustc_codegen_backend() -> Box<dyn CodegenBackend> {
    Box::new(VoltDriver)
}
