//! `#![no_std]` backend code generation for CPU targets and NVIDIA SASS.

#![no_std]

#[cfg(any(feature = "alloc", test))]
extern crate alloc;

#[cfg(any(feature = "alloc", test))]
pub mod elf;
#[cfg(any(feature = "alloc", test))]
pub mod x86_64;

use volt_isa::Arch;
use volt_opt::OptLevel;

/// Code generation configuration shared by CPU JIT/AOT and GPU SASS backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CodegenConfig {
    pub target: Arch,
    pub opt_level: OptLevel,
    /// Optional register cap (e.g., max SASS registers per thread to maximize warp occupancy).
    pub max_registers: Option<u16>,
}

/// Compiles a verified `volt_ir::Module` into an ELF64 relocatable object builder.
#[cfg(any(feature = "alloc", test))]
pub fn compile_module_to_elf(
    module: &volt_ir::Module,
    config: CodegenConfig,
) -> volt_core::Result<elf::ElfObject> {
    if config.target != Arch::X86_64 {
        return Err(volt_core::Error::Unsupported);
    }
    volt_ir::verify_module(module).map_err(|_| volt_core::Error::InvalidEncoding)?;
    let mut opt_module = module.clone();
    volt_opt::optimize_module(&mut opt_module, config.opt_level)?;
    x86_64::emit_module(&opt_module, config)
}

/// Compiles a verified `volt_ir::Module` directly into ELF64 `.o` object bytes.
#[cfg(any(feature = "alloc", test))]
pub fn compile_module_to_object(
    module: &volt_ir::Module,
    config: CodegenConfig,
) -> volt_core::Result<alloc::vec::Vec<u8>> {
    compile_module_to_elf(module, config)?.emit()
}
