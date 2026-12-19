//! System V AMD64 (`x86_64`) ABI, register allocation, and ELF64 code generation.

pub mod abi;
pub mod lower;
pub mod regalloc;

use alloc::vec::Vec;
use volt_core::{Error, Result};
use volt_ir::{DataKind, Linkage, Module, SymbolTarget};

use crate::CodegenConfig;
use crate::elf::{ElfObject, RelocKind, Relocation, SectionKind, SymbolBind, SymbolId, SymbolType};

#[inline]
const fn linkage_to_bind(linkage: Linkage) -> SymbolBind {
    match linkage {
        Linkage::Local => SymbolBind::Local,
        Linkage::Export | Linkage::Import => SymbolBind::Global,
        Linkage::Weak => SymbolBind::Weak,
    }
}

/// Emits an already-verified (and optionally optimized) `volt_ir::Module` into an [`ElfObject`].
pub fn emit_module(module: &Module, config: CodegenConfig) -> Result<ElfObject> {
    let mut elf = ElfObject::new();

    // 1. Pre-register all function and data symbols so forward references and
    //    mutually recursive calls/data relocations resolve immediately.
    let mut func_syms: Vec<SymbolId> = Vec::with_capacity(module.funcs.len());
    for func in &module.funcs {
        let sym = elf.add_symbol(
            func.name.clone(),
            linkage_to_bind(func.linkage),
            SymbolType::Func,
            None,
            0,
            0,
        );
        func_syms.push(sym);
    }

    let mut data_syms: Vec<SymbolId> = Vec::with_capacity(module.data.len());
    for obj in &module.data {
        let sym = elf.add_symbol(
            obj.name.clone(),
            linkage_to_bind(obj.linkage),
            SymbolType::Object,
            None,
            0,
            0,
        );
        data_syms.push(sym);
    }

    // 2. Emit all defined data objects and their relocations.
    for (idx, obj) in module.data.iter().enumerate() {
        if obj.linkage == Linkage::Import {
            continue;
        }
        let sym_id = data_syms.get(idx).copied().ok_or(Error::InvalidEncoding)?;

        let (section, base_offset, size) = match obj.kind {
            DataKind::ZeroInit => {
                if !obj.relocs.is_empty() {
                    return Err(Error::InvalidEncoding);
                }
                let size = obj.zero_size as u64;
                let off = elf.alloc_bss(size, obj.align as u64);
                (SectionKind::Bss, off, size)
            }
            DataKind::ReadOnly => {
                let sec = if obj.relocs.is_empty() {
                    SectionKind::Rodata
                } else {
                    SectionKind::DataRelRo
                };
                let off = elf.append_section_bytes(sec, &obj.bytes, obj.align as u64);
                (sec, off, obj.bytes.len() as u64)
            }
            DataKind::Writable => {
                let off = elf.append_section_bytes(SectionKind::Data, &obj.bytes, obj.align as u64);
                (SectionKind::Data, off, obj.bytes.len() as u64)
            }
        };

        elf.define_symbol_location(sym_id, section, base_offset, size);

        for reloc in &obj.relocs {
            let target_sym = match reloc.target {
                SymbolTarget::Func(fid) => func_syms
                    .get(fid.index())
                    .copied()
                    .ok_or(Error::InvalidEncoding)?,
                SymbolTarget::Data(did) => data_syms
                    .get(did.index())
                    .copied()
                    .ok_or(Error::InvalidEncoding)?,
            };
            let reloc_offset = base_offset
                .checked_add(reloc.offset)
                .ok_or(Error::OutOfMemory)?;
            elf.add_reloc(
                section,
                Relocation {
                    offset: reloc_offset,
                    symbol: target_sym,
                    kind: RelocKind::Abs64,
                    addend: reloc.addend,
                },
            );
        }
    }

    // 3. Emit all defined functions into `.text`.
    for (idx, func) in module.funcs.iter().enumerate() {
        if func.linkage == Linkage::Import {
            continue;
        }
        let sym_id = func_syms.get(idx).copied().ok_or(Error::InvalidEncoding)?;

        let ra = regalloc::allocate_registers(func, config)?;
        let lowered = lower::lower_function(module, func, &ra, &func_syms, &data_syms)?;

        let base_offset = elf.append_section_bytes(SectionKind::Text, &lowered.code, 16);
        elf.define_symbol_location(
            sym_id,
            SectionKind::Text,
            base_offset,
            lowered.code.len() as u64,
        );

        for r in lowered.relocs {
            let reloc_offset = base_offset
                .checked_add(r.offset)
                .ok_or(Error::OutOfMemory)?;
            elf.add_reloc(
                SectionKind::Text,
                Relocation {
                    offset: reloc_offset,
                    symbol: r.symbol,
                    kind: r.kind,
                    addend: r.addend,
                },
            );
        }
    }

    Ok(elf)
}

#[cfg(test)]
mod tests {
    use alloc::string::String;
    use alloc::vec;
    use alloc::vec::Vec;
    use volt_core::{ByteView, Error, Result};
    use volt_ir::{
        CallConv, DataKind, ExecutionModel, FloatCC, FunctionBuilder, IntCC, Linkage, Module,
        SymbolTarget, Type,
    };
    use volt_isa::{Arch, Decoder};
    use volt_isa_x86::{Gpr, X86Decoder, X86Insn, X86Op, Xmm};
    use volt_opt::OptLevel;

    use crate::elf::{
        ELF64_EHDR_SIZE, ELF64_SHDR_SIZE, ELFCLASS64, ELFDATA2LSB, ELFMAG, ELFOSABI_NONE,
        EM_X86_64, ET_REL, EV_CURRENT, RelocKind, STB_GLOBAL, STB_LOCAL, STB_WEAK, STT_FUNC,
        STT_OBJECT,
    };
    use crate::x86_64::abi::{ArgLoc, classify_params};
    use crate::x86_64::regalloc::{ValLoc, allocate_registers};
    use crate::{CodegenConfig, compile_module_to_elf, compile_module_to_object};

    fn default_cfg() -> CodegenConfig {
        CodegenConfig {
            target: Arch::X86_64,
            opt_level: OptLevel::Standard,
            max_registers: None,
        }
    }

    #[derive(Debug, Clone)]
    struct ShdrInfo {
        name: String,
        sh_type: u32,
        sh_offset: u64,
        sh_size: u64,
        sh_link: u32,
    }

    #[derive(Debug, Clone)]
    struct SymInfo {
        name: String,
        bind: u8,
        sym_type: u8,
        shndx: u16,
        value: u64,
        size: u64,
    }

    #[derive(Debug, Clone, Copy)]
    struct RelaInfo {
        offset: u64,
        sym_idx: u32,
        reloc_type: u32,
        addend: i64,
    }

    fn read_cstr(table: &[u8], off: u32) -> Result<String> {
        let tail = table.get(off as usize..).ok_or(Error::UnexpectedEof)?;
        let len = tail
            .iter()
            .position(|&b| b == 0)
            .ok_or(Error::InvalidEncoding)?;
        let s = tail
            .get(..len)
            .and_then(|b| core::str::from_utf8(b).ok())
            .ok_or(Error::InvalidEncoding)?;
        Ok(String::from(s))
    }

    #[derive(Debug)]
    struct ParsedElf {
        shdrs: Vec<ShdrInfo>,
        syms: Vec<SymInfo>,
        relas: Vec<(String, Vec<RelaInfo>)>,
    }

    fn parse_elf_summary(elf: &[u8]) -> Result<ParsedElf> {
        let mut hdr = ByteView::new(elf);
        if hdr.read_bytes(4)? != ELFMAG {
            return Err(Error::InvalidEncoding);
        }
        if hdr.read_u8()? != ELFCLASS64
            || hdr.read_u8()? != ELFDATA2LSB
            || hdr.read_u8()? != EV_CURRENT
            || hdr.read_u8()? != ELFOSABI_NONE
        {
            return Err(Error::InvalidEncoding);
        }
        let _pad = hdr.read_bytes(8)?;
        if hdr.read_u16_le()? != ET_REL || hdr.read_u16_le()? != EM_X86_64 {
            return Err(Error::InvalidEncoding);
        }
        let _e_version = hdr.read_u32_le()?;
        let _e_entry = hdr.read_u64_le()?;
        let _e_phoff = hdr.read_u64_le()?;
        let e_shoff = hdr.read_u64_le()?;
        let _e_flags = hdr.read_u32_le()?;
        if hdr.read_u16_le()? != ELF64_EHDR_SIZE {
            return Err(Error::InvalidEncoding);
        }
        let _e_phentsize = hdr.read_u16_le()?;
        let _e_phnum = hdr.read_u16_le()?;
        if hdr.read_u16_le()? != ELF64_SHDR_SIZE {
            return Err(Error::InvalidEncoding);
        }
        let e_shnum = hdr.read_u16_le()?;
        let e_shstrndx = hdr.read_u16_le()?;

        let sh_start = usize::try_from(e_shoff).map_err(|_| Error::UnexpectedEof)?;
        let mut sv = ByteView::new(elf.get(sh_start..).ok_or(Error::UnexpectedEof)?);
        let mut raw = Vec::with_capacity(e_shnum as usize);
        for _ in 0..e_shnum {
            let name_off = sv.read_u32_le()?;
            let sh_type = sv.read_u32_le()?;
            let _sh_flags = sv.read_u64_le()?;
            let _sh_addr = sv.read_u64_le()?;
            let sh_offset = sv.read_u64_le()?;
            let sh_size = sv.read_u64_le()?;
            let sh_link = sv.read_u32_le()?;
            let _sh_info = sv.read_u32_le()?;
            let _sh_addralign = sv.read_u64_le()?;
            let _sh_entsize = sv.read_u64_le()?;
            raw.push((name_off, sh_type, sh_offset, sh_size, sh_link));
        }

        let shstr_meta = raw.get(e_shstrndx as usize).ok_or(Error::InvalidEncoding)?;
        let shstr_off = usize::try_from(shstr_meta.2).map_err(|_| Error::UnexpectedEof)?;
        let shstr_len = usize::try_from(shstr_meta.3).map_err(|_| Error::UnexpectedEof)?;
        let shstr = elf
            .get(shstr_off..shstr_off + shstr_len)
            .ok_or(Error::UnexpectedEof)?;

        let mut shdrs = Vec::with_capacity(raw.len());
        for r in raw {
            shdrs.push(ShdrInfo {
                name: read_cstr(shstr, r.0)?,
                sh_type: r.1,
                sh_offset: r.2,
                sh_size: r.3,
                sh_link: r.4,
            });
        }

        let symtab = shdrs
            .iter()
            .find(|s| s.name == ".symtab")
            .ok_or(Error::InvalidEncoding)?;
        let strtab_hdr = shdrs
            .get(symtab.sh_link as usize)
            .ok_or(Error::InvalidEncoding)?;
        let str_off = usize::try_from(strtab_hdr.sh_offset).map_err(|_| Error::UnexpectedEof)?;
        let str_len = usize::try_from(strtab_hdr.sh_size).map_err(|_| Error::UnexpectedEof)?;
        let strtab = elf
            .get(str_off..str_off + str_len)
            .ok_or(Error::UnexpectedEof)?;

        let sym_off = usize::try_from(symtab.sh_offset).map_err(|_| Error::UnexpectedEof)?;
        let sym_len = usize::try_from(symtab.sh_size).map_err(|_| Error::UnexpectedEof)?;
        let mut symv = ByteView::new(
            elf.get(sym_off..sym_off + sym_len)
                .ok_or(Error::UnexpectedEof)?,
        );
        let mut syms = Vec::with_capacity(sym_len / 24);
        for _ in 0..(sym_len / 24) {
            let st_name = symv.read_u32_le()?;
            let st_info = symv.read_u8()?;
            let _st_other = symv.read_u8()?;
            let st_shndx = symv.read_u16_le()?;
            let st_value = symv.read_u64_le()?;
            let st_size = symv.read_u64_le()?;
            syms.push(SymInfo {
                name: read_cstr(strtab, st_name)?,
                bind: st_info >> 4,
                sym_type: st_info & 0x0F,
                shndx: st_shndx,
                value: st_value,
                size: st_size,
            });
        }

        let mut relas = Vec::new();
        for sh in &shdrs {
            if sh.sh_type == crate::elf::SHT_RELA {
                let r_off = usize::try_from(sh.sh_offset).map_err(|_| Error::UnexpectedEof)?;
                let r_len = usize::try_from(sh.sh_size).map_err(|_| Error::UnexpectedEof)?;
                let mut rv =
                    ByteView::new(elf.get(r_off..r_off + r_len).ok_or(Error::UnexpectedEof)?);
                let mut entries = Vec::with_capacity(r_len / 24);
                for _ in 0..(r_len / 24) {
                    let offset = rv.read_u64_le()?;
                    let info = rv.read_u64_le()?;
                    let addend = rv.read_u64_le()? as i64;
                    entries.push(RelaInfo {
                        offset,
                        sym_idx: (info >> 32) as u32,
                        reloc_type: (info & 0xFFFF_FFFF) as u32,
                        addend,
                    });
                }
                relas.push((sh.name.clone(), entries));
            }
        }

        Ok(ParsedElf { shdrs, syms, relas })
    }

    fn decode_text_range(elf: &[u8], shdrs: &[ShdrInfo], sym: &SymInfo) -> Result<Vec<X86Insn>> {
        let text = shdrs
            .iter()
            .find(|s| s.name == ".text")
            .ok_or(Error::InvalidEncoding)?;
        let start =
            usize::try_from(text.sh_offset + sym.value).map_err(|_| Error::UnexpectedEof)?;
        let len = usize::try_from(sym.size).map_err(|_| Error::UnexpectedEof)?;
        let slice = elf.get(start..start + len).ok_or(Error::UnexpectedEof)?;
        let decoder = X86Decoder;
        let mut view = ByteView::new(slice);
        let mut insns = Vec::new();
        while !view.is_empty() {
            let pc = view.pos() as u64;
            let insn = decoder.decode_one(pc, &mut view)?;
            insns.push(insn);
        }
        Ok(insns)
    }

    #[test]
    fn abi_param_classification() {
        let ints = [Type::I64; 8];
        let int_locs = classify_params(&ints);
        assert_eq!(
            int_locs,
            vec![
                ArgLoc::Gpr(Gpr::Rdi),
                ArgLoc::Gpr(Gpr::Rsi),
                ArgLoc::Gpr(Gpr::Rdx),
                ArgLoc::Gpr(Gpr::Rcx),
                ArgLoc::Gpr(Gpr::R8),
                ArgLoc::Gpr(Gpr::R9),
                ArgLoc::Stack(0),
                ArgLoc::Stack(1),
            ]
        );

        let floats = [Type::F64; 10];
        let flt_locs = classify_params(&floats);
        assert_eq!(
            flt_locs,
            vec![
                ArgLoc::Xmm(Xmm::Xmm0),
                ArgLoc::Xmm(Xmm::Xmm1),
                ArgLoc::Xmm(Xmm::Xmm2),
                ArgLoc::Xmm(Xmm::Xmm3),
                ArgLoc::Xmm(Xmm::Xmm4),
                ArgLoc::Xmm(Xmm::Xmm5),
                ArgLoc::Xmm(Xmm::Xmm6),
                ArgLoc::Xmm(Xmm::Xmm7),
                ArgLoc::Stack(0),
                ArgLoc::Stack(1),
            ]
        );

        let mixed = [
            Type::I32,
            Type::F32,
            Type::Ptr,
            Type::F64,
            Type::Bool,
            Type::I8,
            Type::I16,
            Type::I64,
            Type::I64,
        ];
        let mixed_locs = classify_params(&mixed);
        assert_eq!(
            mixed_locs,
            vec![
                ArgLoc::Gpr(Gpr::Rdi),
                ArgLoc::Xmm(Xmm::Xmm0),
                ArgLoc::Gpr(Gpr::Rsi),
                ArgLoc::Xmm(Xmm::Xmm1),
                ArgLoc::Gpr(Gpr::Rdx),
                ArgLoc::Gpr(Gpr::Rcx),
                ArgLoc::Gpr(Gpr::R8),
                ArgLoc::Gpr(Gpr::R9),
                ArgLoc::Stack(0),
            ]
        );
    }

    #[test]
    fn reject_unsupported_targets_and_f16() -> Result<()> {
        let mut m = Module::new();
        let fid = m.define_func(
            "id",
            Linkage::Export,
            CallConv::SysV64,
            ExecutionModel::Cpu,
            vec![Type::I64],
            Type::I64,
        )?;
        let f = m.func_mut(fid).ok_or(Error::InvalidEncoding)?;
        let mut b = FunctionBuilder::new(f);
        let p0 = b
            .entry_params()
            .first()
            .copied()
            .ok_or(Error::InvalidEncoding)?;
        b.ret(Some(p0));

        let arm_cfg = CodegenConfig {
            target: Arch::AArch64,
            opt_level: OptLevel::Fast,
            max_registers: None,
        };
        assert_eq!(
            compile_module_to_elf(&m, arm_cfg).err(),
            Some(Error::Unsupported)
        );

        let mut f16_mod = Module::new();
        let f16_id = f16_mod.define_func(
            "half",
            Linkage::Export,
            CallConv::SysV64,
            ExecutionModel::Cpu,
            vec![Type::F16],
            Type::F16,
        )?;
        let f16_fn = f16_mod.func_mut(f16_id).ok_or(Error::InvalidEncoding)?;
        let mut fb = FunctionBuilder::new(f16_fn);
        let hp = fb
            .entry_params()
            .first()
            .copied()
            .ok_or(Error::InvalidEncoding)?;
        fb.ret(Some(hp));
        assert_eq!(
            compile_module_to_elf(&f16_mod, default_cfg()).err(),
            Some(Error::Unsupported)
        );
        Ok(())
    }

    #[test]
    fn compile_loops_and_eight_arg_calls() -> Result<()> {
        let mut m = Module::new();

        // sum8(a0..a7: i64) -> i64
        let sum8_id = m.define_func(
            "sum8",
            Linkage::Export,
            CallConv::SysV64,
            ExecutionModel::Cpu,
            vec![Type::I64; 8],
            Type::I64,
        )?;
        {
            let f = m.func_mut(sum8_id).ok_or(Error::InvalidEncoding)?;
            let mut b = FunctionBuilder::new(f);
            let params: Vec<_> = b.entry_params().to_vec();
            let mut acc = params.first().copied().ok_or(Error::InvalidEncoding)?;
            for &p in params.iter().skip(1) {
                acc = b.add(acc, p);
            }
            b.ret(Some(acc));
        }

        // fact_loop(n: i64) -> i64 using loop header block params (i, acc)
        let fact_id = m.define_func(
            "fact_loop",
            Linkage::Export,
            CallConv::SysV64,
            ExecutionModel::Cpu,
            vec![Type::I64],
            Type::I64,
        )?;
        {
            let f = m.func_mut(fact_id).ok_or(Error::InvalidEncoding)?;
            let mut b = FunctionBuilder::new(f);
            let n = b
                .entry_params()
                .first()
                .copied()
                .ok_or(Error::InvalidEncoding)?;
            let loop_hdr = b.create_block();
            let loop_body = b.create_block();
            let exit_bb = b.create_block();

            let i_param = b.append_block_param(loop_hdr, Type::I64);
            let acc_param = b.append_block_param(loop_hdr, Type::I64);
            let res_param = b.append_block_param(exit_bb, Type::I64);

            let one = b.iconst(Type::I64, 1);
            b.jump(loop_hdr, &[one, one]);

            b.switch_to_block(loop_hdr);
            let cond = b.icmp(IntCC::Sle, i_param, n);
            b.branch(cond, loop_body, &[], exit_bb, &[acc_param]);

            b.switch_to_block(loop_body);
            let next_acc = b.mul(acc_param, i_param);
            let one_b = b.iconst(Type::I64, 1);
            let next_i = b.add(i_param, one_b);
            b.jump(loop_hdr, &[next_i, next_acc]);

            b.switch_to_block(exit_bb);
            b.ret(Some(res_param));
        }

        // caller_sum8() -> i64
        let caller_id = m.define_func(
            "caller_sum8",
            Linkage::Export,
            CallConv::SysV64,
            ExecutionModel::Cpu,
            vec![],
            Type::I64,
        )?;
        {
            let f = m.func_mut(caller_id).ok_or(Error::InvalidEncoding)?;
            let mut b = FunctionBuilder::new(f);
            let mut args = Vec::new();
            for v in 1u64..=8u64 {
                args.push(b.iconst(Type::I64, v));
            }
            let sum = b
                .call(sum8_id, &args, Type::I64)
                .ok_or(Error::InvalidEncoding)?;
            let fact = b
                .call(fact_id, &[sum], Type::I64)
                .ok_or(Error::InvalidEncoding)?;
            let total = b.add(sum, fact);
            b.ret(Some(total));
        }

        let caller_ra = allocate_registers(
            m.func(caller_id).ok_or(Error::InvalidEncoding)?,
            default_cfg(),
        )?;
        assert_eq!(
            (caller_ra.used_callee_saved.len() * 8 + caller_ra.frame_size as usize) % 16,
            0
        );

        let bytes = compile_module_to_object(&m, default_cfg())?;
        let ParsedElf { shdrs, syms, relas } = parse_elf_summary(&bytes)?;

        for name in ["sum8", "fact_loop", "caller_sum8"] {
            let sym = syms
                .iter()
                .find(|s| s.name == name)
                .ok_or(Error::InvalidEncoding)?;
            assert_eq!(sym.bind, STB_GLOBAL);
            assert_eq!(sym.sym_type, STT_FUNC);
            assert!(sym.size > 0);
            let insns = decode_text_range(&bytes, &shdrs, sym)?;
            assert!(insns.iter().any(|i| matches!(i.op, X86Op::Ret)));
            if name == "caller_sum8" {
                assert!(insns.iter().any(|i| matches!(i.op, X86Op::CallRel32(_))));
            }
        }

        let (_, text_relas) = relas
            .iter()
            .find(|(n, _)| n == ".rela.text")
            .ok_or(Error::InvalidEncoding)?;
        let sum8_idx = syms
            .iter()
            .position(|s| s.name == "sum8")
            .ok_or(Error::InvalidEncoding)? as u32;
        let fact_idx = syms
            .iter()
            .position(|s| s.name == "fact_loop")
            .ok_or(Error::InvalidEncoding)? as u32;
        let caller_sym = syms
            .iter()
            .find(|s| s.name == "caller_sum8")
            .ok_or(Error::InvalidEncoding)?;
        assert_eq!(text_relas.len(), 2);
        assert!(text_relas.iter().all(|r| {
            r.reloc_type == RelocKind::Plt32 as u32
                && r.addend == -4
                && r.offset >= caller_sym.value
                && r.offset < caller_sym.value + caller_sym.size
                && (r.sym_idx == sum8_idx || r.sym_idx == fact_idx)
        }));
        Ok(())
    }

    #[test]
    fn compile_globals_relocs_and_imports() -> Result<()> {
        let mut m = Module::new();

        let ro_id = m.define_data(
            "ro_const",
            Linkage::Export,
            DataKind::ReadOnly,
            8,
            vec![1, 2, 3, 4, 5, 6, 7, 8],
        )?;
        let rw_id = m.define_data(
            "rw_counter",
            Linkage::Local,
            DataKind::Writable,
            8,
            vec![0; 8],
        )?;
        let bss_id = m.define_zero_data("bss_buf", Linkage::Weak, 16, 64)?;
        let ext_data = m.declare_data("ext_global", 8)?;
        let ext_fn = m.declare_func(
            "ext_fn",
            CallConv::SysV64,
            ExecutionModel::Cpu,
            vec![Type::I64],
            Type::I64,
        )?;

        let helper_id = m.define_func(
            "helper",
            Linkage::Local,
            CallConv::SysV64,
            ExecutionModel::Cpu,
            vec![Type::I64],
            Type::I64,
        )?;
        {
            let f = m.func_mut(helper_id).ok_or(Error::InvalidEncoding)?;
            let mut b = FunctionBuilder::new(f);
            let p0 = b
                .entry_params()
                .first()
                .copied()
                .ok_or(Error::InvalidEncoding)?;
            let c1 = b.iconst(Type::I64, 42);
            let sum = b.add(p0, c1);
            b.ret(Some(sum));
        }

        let vtable_id = m.define_data(
            "ro_vtable",
            Linkage::Export,
            DataKind::ReadOnly,
            8,
            vec![0; 16],
        )?;
        m.add_data_reloc(vtable_id, 0, SymbolTarget::Func(helper_id), 0)?;
        m.add_data_reloc(vtable_id, 8, SymbolTarget::Data(ro_id), 4)?;

        let entry_id = m.define_func(
            "use_globals",
            Linkage::Export,
            CallConv::SysV64,
            ExecutionModel::Cpu,
            vec![Type::I64],
            Type::I64,
        )?;
        {
            let f = m.func_mut(entry_id).ok_or(Error::InvalidEncoding)?;
            let mut b = FunctionBuilder::new(f);
            let x = b
                .entry_params()
                .first()
                .copied()
                .ok_or(Error::InvalidEncoding)?;

            let p_ro = b.global_addr(ro_id);
            let v_ro = b.load(Type::I64, p_ro, 0);

            let p_rw = b.global_addr(rw_id);
            b.store(p_rw, 0, x);

            let p_bss = b.global_addr(bss_id);
            let off8 = b.iconst(Type::I32, 8);
            let p_bss8 = b.ptr_add(p_bss, off8);
            let v_bss = b.load(Type::I64, p_bss8, 0);

            let p_ext_g = b.global_addr(ext_data);
            let v_ext_g = b.load(Type::I64, p_ext_g, 0);

            let v_ext = b
                .call(ext_fn, &[v_ro], Type::I64)
                .ok_or(Error::InvalidEncoding)?;
            let fn_ptr = b.func_addr(helper_id);
            let v_ind = b
                .call_indirect(fn_ptr, &[v_ext], Type::I64)
                .ok_or(Error::InvalidEncoding)?;

            let ext_fn_ptr = b.func_addr(ext_fn);
            let v_ext_ind = b
                .call_indirect(ext_fn_ptr, &[v_bss], Type::I64)
                .ok_or(Error::InvalidEncoding)?;

            let s1 = b.add(v_ind, v_ext_g);
            let s2 = b.add(s1, v_ext_ind);
            b.ret(Some(s2));
        }

        let bytes = compile_module_to_object(&m, default_cfg())?;
        let ParsedElf { shdrs, syms, relas } = parse_elf_summary(&bytes)?;

        assert!(shdrs.iter().any(|s| s.name == ".rodata"));
        assert!(shdrs.iter().any(|s| s.name == ".data.rel.ro"));
        assert!(shdrs.iter().any(|s| s.name == ".data"));
        assert!(shdrs.iter().any(|s| s.name == ".bss"));

        let rw_sym = syms
            .iter()
            .find(|s| s.name == "rw_counter")
            .ok_or(Error::InvalidEncoding)?;
        assert_eq!(rw_sym.bind, STB_LOCAL);
        assert_eq!(rw_sym.sym_type, STT_OBJECT);

        let bss_sym = syms
            .iter()
            .find(|s| s.name == "bss_buf")
            .ok_or(Error::InvalidEncoding)?;
        assert_eq!(bss_sym.bind, STB_WEAK);
        assert_eq!(bss_sym.size, 64);

        let ext_g_sym = syms
            .iter()
            .find(|s| s.name == "ext_global")
            .ok_or(Error::InvalidEncoding)?;
        assert_eq!(ext_g_sym.shndx, 0);

        let (_, relro_relas) = relas
            .iter()
            .find(|(n, _)| n == ".rela.data.rel.ro")
            .ok_or(Error::InvalidEncoding)?;
        let helper_idx = syms
            .iter()
            .position(|s| s.name == "helper")
            .ok_or(Error::InvalidEncoding)? as u32;
        let ro_idx = syms
            .iter()
            .position(|s| s.name == "ro_const")
            .ok_or(Error::InvalidEncoding)? as u32;
        assert_eq!(relro_relas.len(), 2);
        assert_eq!(
            relro_relas.first().map(|r| (r.offset, r.sym_idx)),
            Some((0, helper_idx))
        );
        assert_eq!(
            relro_relas.get(1).map(|r| (r.offset, r.sym_idx)),
            Some((8, ro_idx))
        );
        assert!(
            relro_relas
                .iter()
                .all(|r| r.reloc_type == RelocKind::Abs64 as u32)
        );

        let (_, text_relas) = relas
            .iter()
            .find(|(n, _)| n == ".rela.text")
            .ok_or(Error::InvalidEncoding)?;
        assert!(
            text_relas
                .iter()
                .any(|r| r.reloc_type == RelocKind::GotPcRel as u32)
        );
        assert!(
            text_relas
                .iter()
                .any(|r| r.reloc_type == RelocKind::Pc32 as u32)
        );
        assert!(
            text_relas
                .iter()
                .any(|r| r.reloc_type == RelocKind::Plt32 as u32)
        );

        let entry_sym = syms
            .iter()
            .find(|s| s.name == "use_globals")
            .ok_or(Error::InvalidEncoding)?;
        let insns = decode_text_range(&bytes, &shdrs, entry_sym)?;
        assert!(insns.iter().any(|i| matches!(i.op, X86Op::CallR(_))));
        let _ = (ro_id, ext_fn, relro_relas);
        Ok(())
    }

    #[test]
    fn compile_floats_div_shifts_stack_and_spills() -> Result<()> {
        let mut m = Module::new();

        let flt_fn = m.define_func(
            "float_ops",
            Linkage::Export,
            CallConv::SysV64,
            ExecutionModel::Cpu,
            vec![Type::F32, Type::F64, Type::I32],
            Type::F64,
        )?;
        {
            let f = m.func_mut(flt_fn).ok_or(Error::InvalidEncoding)?;
            let mut b = FunctionBuilder::new(f);
            let p = b.entry_params().to_vec();
            let f32_a = p.first().copied().ok_or(Error::InvalidEncoding)?;
            let f64_b = p.get(1).copied().ok_or(Error::InvalidEncoding)?;
            let i32_c = p.get(2).copied().ok_or(Error::InvalidEncoding)?;

            let f32_const = b.f32const(0x3FC0_0000); // 1.5
            let f32_sum = b.fadd(f32_a, f32_const);
            let f32_neg = b.fneg(f32_sum);
            let ext = b.fpext(f32_neg, Type::F64);
            let from_i = b.sitofp(i32_c, Type::F64);
            let mul = b.fmul(ext, from_i);
            let sub = b.fsub(mul, f64_b);
            let div = b.fdiv(sub, f64_b);

            let cmp_lt = b.fcmp(FloatCC::Lt, ext, f64_b);
            let cmp_le = b.fcmp(FloatCC::Le, ext, f64_b);
            let cmp_gt = b.fcmp(FloatCC::Gt, ext, f64_b);
            let cmp_ge = b.fcmp(FloatCC::Ge, ext, f64_b);
            let cmp_eq = b.fcmp(FloatCC::Eq, ext, f64_b);
            let cmp_ne = b.fcmp(FloatCC::Ne, ext, f64_b);

            let b1 = b.and(cmp_lt, cmp_le);
            let b2 = b.or(cmp_gt, cmp_ge);
            let b3 = b.xor(cmp_eq, cmp_ne);
            let b4 = b.not(b3);
            let b5 = b.and(b1, b2);
            let cond = b.or(b5, b4);

            let chosen = b.select(cond, div, ext);
            let trunc32 = b.fptrunc(chosen, Type::F32);
            let bits = b.bitcast(trunc32, Type::I32);
            let back_f32 = b.bitcast(bits, Type::F32);
            let back_f64 = b.fpext(back_f32, Type::F64);
            let as_int = b.fptosi(back_f64, Type::I64);
            let back_flt = b.sitofp(as_int, Type::F64);
            b.ret(Some(back_flt));
        }

        let int_fn = m.define_func(
            "int_div_shift_stack",
            Linkage::Export,
            CallConv::SysV64,
            ExecutionModel::Cpu,
            vec![Type::I8, Type::I16, Type::I32, Type::I64],
            Type::I64,
        )?;
        {
            let f = m.func_mut(int_fn).ok_or(Error::InvalidEncoding)?;
            let mut b = FunctionBuilder::new(f);
            let slot = b.alloc_stack_slot(16, 16);
            let s_ptr = b.stack_addr(slot);

            let p = b.entry_params().to_vec();
            let a8 = p.first().copied().ok_or(Error::InvalidEncoding)?;
            let b16 = p.get(1).copied().ok_or(Error::InvalidEncoding)?;
            let c32 = p.get(2).copied().ok_or(Error::InvalidEncoding)?;
            let d64 = p.get(3).copied().ok_or(Error::InvalidEncoding)?;

            let c_two_8 = b.iconst(Type::I8, 2);
            let d8 = b.sdiv(a8, c_two_8);
            let r8 = b.srem(a8, c_two_8);
            let m8 = b.mul(d8, r8);
            b.store(s_ptr, 0, m8);
            let ld8 = b.load(Type::I8, s_ptr, 0);
            let z8 = b.zext(ld8, Type::I64);

            let c_three_16 = b.iconst(Type::I16, 3);
            let ud16 = b.udiv(b16, c_three_16);
            let ur16 = b.urem(b16, c_three_16);
            let sum16 = b.add(ud16, ur16);
            let sx16 = b.sext(sum16, Type::I64);

            let sh_amt = b.iconst(Type::I32, 2);
            let s1 = b.shl(c32, sh_amt);
            let s2 = b.lshr(s1, sh_amt);
            let s3 = b.ashr(s2, sh_amt);
            let neg32 = b.neg(s3);
            let not32 = b.not(neg32);
            let z32 = b.zext(not32, Type::I64);
            let sx32 = b.sext(not32, Type::I64);

            let cmp = b.icmp(IntCC::Ugt, d64, z32);
            let bool_sext = b.sext(cmp, Type::I64);
            let sel = b.select(cmp, sx32, z8);
            let tr = b.trunc(sel, Type::I16);
            let z_tr = b.zext(tr, Type::I64);

            let ptr_val = b.int_to_ptr(z_tr);
            let int_val = b.ptr_to_int(ptr_val, Type::I64);
            let copied = b.copy(int_val);
            let res = b.sub(copied, sx16);
            let res2 = b.xor(res, bool_sext);
            b.ret(Some(res2));
        }

        // Test critical-edge Branch with args to BOTH targets and aggressive register cap (spilling!).
        let swap_fn = m.define_func(
            "critical_edge_and_spill",
            Linkage::Export,
            CallConv::SysV64,
            ExecutionModel::Cpu,
            vec![Type::Bool, Type::I64, Type::I64],
            Type::I64,
        )?;
        {
            let f = m.func_mut(swap_fn).ok_or(Error::InvalidEncoding)?;
            let mut b = FunctionBuilder::new(f);
            let p = b.entry_params().to_vec();
            let cond = p.first().copied().ok_or(Error::InvalidEncoding)?;
            let x = p.get(1).copied().ok_or(Error::InvalidEncoding)?;
            let y = p.get(2).copied().ok_or(Error::InvalidEncoding)?;

            let join = b.create_block();
            let j_a = b.append_block_param(join, Type::I64);
            let j_b = b.append_block_param(join, Type::I64);

            // Both edges pass swapped/distinct arguments to `join`.
            b.branch(cond, join, &[x, y], join, &[y, x]);

            b.switch_to_block(join);
            let diff = b.sub(j_a, j_b);
            b.ret(Some(diff));
        }

        // Compile with normal config AND with max_registers: Some(2) to exercise spilling + parallel moves.
        for cfg in [
            default_cfg(),
            CodegenConfig {
                target: Arch::X86_64,
                opt_level: OptLevel::Standard,
                max_registers: Some(2),
            },
            CodegenConfig {
                target: Arch::X86_64,
                opt_level: OptLevel::Fast,
                max_registers: Some(0),
            },
        ] {
            let bytes = compile_module_to_object(&m, cfg)?;
            let ParsedElf { shdrs, syms, .. } = parse_elf_summary(&bytes)?;
            for name in [
                "float_ops",
                "int_div_shift_stack",
                "critical_edge_and_spill",
            ] {
                let sym = syms
                    .iter()
                    .find(|s| s.name == name)
                    .ok_or(Error::InvalidEncoding)?;
                let insns = decode_text_range(&bytes, &shdrs, sym)?;
                assert!(!insns.is_empty());
                assert!(insns.iter().any(|i| matches!(i.op, X86Op::Ret)));
            }
        }

        // Verify max_registers: Some(0) truly spills every defined value.
        let ra0 = allocate_registers(
            m.func(int_fn).ok_or(Error::InvalidEncoding)?,
            CodegenConfig {
                target: Arch::X86_64,
                opt_level: OptLevel::Fast,
                max_registers: Some(0),
            },
        )?;
        assert!(ra0.locs.iter().all(|l| matches!(l, ValLoc::Spill(_))));
        assert!(ra0.used_callee_saved.is_empty());

        Ok(())
    }
}
