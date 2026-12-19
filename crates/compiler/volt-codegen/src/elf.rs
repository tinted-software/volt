//! Zero-dependency, `#![no_std]` + `alloc` ELF64 relocatable object (`.o`) builder
//! and binary serializer for Linux `x86_64` (`ET_REL`, `EM_X86_64`).

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use volt_core::{ByteWriter, Error, Result};

// ---------------------------------------------------------------------------
// ELF64 Specification Constants
// ---------------------------------------------------------------------------

pub const ELFMAG: [u8; 4] = [0x7F, b'E', b'L', b'F'];
pub const ELFCLASS64: u8 = 2;
pub const ELFDATA2LSB: u8 = 1;
pub const EV_CURRENT: u8 = 1;
pub const ELFOSABI_NONE: u8 = 0;

pub const ET_REL: u16 = 1;
pub const EM_X86_64: u16 = 62;

pub const ELF64_EHDR_SIZE: u16 = 64;
pub const ELF64_SHDR_SIZE: u16 = 64;
pub const ELF64_SYM_SIZE: u64 = 24;
pub const ELF64_RELA_SIZE: u64 = 24;

pub const SHT_NULL: u32 = 0;
pub const SHT_PROGBITS: u32 = 1;
pub const SHT_SYMTAB: u32 = 2;
pub const SHT_STRTAB: u32 = 3;
pub const SHT_RELA: u32 = 4;
pub const SHT_NOBITS: u32 = 8;

pub const SHF_WRITE: u64 = 0x1;
pub const SHF_ALLOC: u64 = 0x2;
pub const SHF_EXECINSTR: u64 = 0x4;
pub const SHF_INFO_LINK: u64 = 0x40;

pub const SHN_UNDEF: u16 = 0;

pub const STB_LOCAL: u8 = 0;
pub const STB_GLOBAL: u8 = 1;
pub const STB_WEAK: u8 = 2;

pub const STT_NOTYPE: u8 = 0;
pub const STT_OBJECT: u8 = 1;
pub const STT_FUNC: u8 = 2;
pub const STT_SECTION: u8 = 3;

pub const STV_DEFAULT: u8 = 0;

// ---------------------------------------------------------------------------
// Public Types
// ---------------------------------------------------------------------------

/// Supported ELF64 sections in a relocatable object file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SectionKind {
    /// Executable machine code (`.text`, `SHT_PROGBITS`, `SHF_ALLOC | SHF_EXECINSTR`).
    Text,
    /// Read-only data (`.rodata`, `SHT_PROGBITS`, `SHF_ALLOC`).
    Rodata,
    /// Relocated read-only data (`.data.rel.ro`, `SHT_PROGBITS`, `SHF_WRITE | SHF_ALLOC`).
    DataRelRo,
    /// Writable initialized data (`.data`, `SHT_PROGBITS`, `SHF_WRITE | SHF_ALLOC`).
    Data,
    /// Zero-initialized writable data (`.bss`, `SHT_NOBITS`, `SHF_WRITE | SHF_ALLOC`).
    Bss,
}

impl SectionKind {
    /// Canonical ELF section name.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Text => ".text",
            Self::Rodata => ".rodata",
            Self::DataRelRo => ".data.rel.ro",
            Self::Data => ".data",
            Self::Bss => ".bss",
        }
    }

    /// Corresponding relocation section name, if this section holds progbits bytes.
    #[inline]
    pub const fn rela_name(self) -> Option<&'static str> {
        match self {
            Self::Text => Some(".rela.text"),
            Self::Rodata => Some(".rela.rodata"),
            Self::DataRelRo => Some(".rela.data.rel.ro"),
            Self::Data => Some(".rela.data"),
            Self::Bss => None,
        }
    }

    /// ELF section header `sh_type`.
    #[inline]
    pub const fn sh_type(self) -> u32 {
        match self {
            Self::Text | Self::Rodata | Self::DataRelRo | Self::Data => SHT_PROGBITS,
            Self::Bss => SHT_NOBITS,
        }
    }

    /// ELF section header `sh_flags`.
    #[inline]
    pub const fn sh_flags(self) -> u64 {
        match self {
            Self::Text => SHF_ALLOC | SHF_EXECINSTR,
            Self::Rodata => SHF_ALLOC,
            Self::DataRelRo | Self::Data | Self::Bss => SHF_WRITE | SHF_ALLOC,
        }
    }
}

/// ELF symbol binding (`ELF64_ST_BIND`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SymbolBind {
    Local = STB_LOCAL,
    Global = STB_GLOBAL,
    Weak = STB_WEAK,
}

/// ELF symbol type (`ELF64_ST_TYPE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SymbolType {
    NoType = STT_NOTYPE,
    Object = STT_OBJECT,
    Func = STT_FUNC,
    Section = STT_SECTION,
}

/// `x86_64` ELF64 relocation types (`R_X86_64_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum RelocKind {
    /// `R_X86_64_64` — direct 64-bit address (`S + A`).
    Abs64 = 1,
    /// `R_X86_64_PC32` — PC-relative signed 32-bit (`S + A - P`).
    Pc32 = 2,
    /// `R_X86_64_PLT32` — procedure linkage table relative 32-bit (`L + A - P`).
    Plt32 = 4,
    /// `R_X86_64_GOTPCREL` — 32-bit signed PC-relative offset to GOT entry (`G + GOT + A - P`).
    GotPcRel = 9,
    /// `R_X86_64_REX_GOTPCRELX` — relaxable 32-bit PC-relative GOT offset (`G + GOT + A - P`).
    RexGotPcRelX = 42,
}

/// Handle to a symbol registered in [`ElfObject`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SymbolId(pub u32);

/// A single `Elf64_Rela` relocation record to be emitted for a section.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Relocation {
    pub offset: u64,
    pub symbol: SymbolId,
    pub kind: RelocKind,
    pub addend: i64,
}

#[derive(Debug, Clone)]
struct SymbolEntry {
    name: String,
    bind: SymbolBind,
    sym_type: SymbolType,
    section: Option<SectionKind>,
    offset: u64,
    size: u64,
}

/// Relocatable ELF64 (`ET_REL`, `EM_X86_64`) builder and binary serializer.
#[derive(Debug, Clone)]
pub struct ElfObject {
    text: Vec<u8>,
    rodata: Vec<u8>,
    data_rel_ro: Vec<u8>,
    data: Vec<u8>,
    bss_size: u64,

    text_align: u64,
    rodata_align: u64,
    data_rel_ro_align: u64,
    data_align: u64,
    bss_align: u64,

    text_relocs: Vec<Relocation>,
    rodata_relocs: Vec<Relocation>,
    data_rel_ro_relocs: Vec<Relocation>,
    data_relocs: Vec<Relocation>,

    symbols: Vec<SymbolEntry>,
}

impl Default for ElfObject {
    fn default() -> Self {
        Self::new()
    }
}

impl ElfObject {
    /// Creates an empty relocatable ELF64 object builder.
    pub fn new() -> Self {
        Self {
            text: Vec::new(),
            rodata: Vec::new(),
            data_rel_ro: Vec::new(),
            data: Vec::new(),
            bss_size: 0,
            text_align: 16,
            rodata_align: 1,
            data_rel_ro_align: 1,
            data_align: 1,
            bss_align: 1,
            text_relocs: Vec::new(),
            rodata_relocs: Vec::new(),
            data_rel_ro_relocs: Vec::new(),
            data_relocs: Vec::new(),
            symbols: Vec::new(),
        }
    }

    /// Aligns the target section to `align` (padding `.text` with `0x90` NOPs and
    /// data sections with `0x00`), appends `bytes`, updates the section's maximum
    /// alignment, and returns the starting byte offset of `bytes`.
    pub fn append_section_bytes(&mut self, kind: SectionKind, bytes: &[u8], align: u64) -> u64 {
        let eff_align = normalize_align(align);
        match kind {
            SectionKind::Bss => self.alloc_bss(bytes.len() as u64, eff_align),
            SectionKind::Text
            | SectionKind::Rodata
            | SectionKind::DataRelRo
            | SectionKind::Data => {
                let (buf, sec_align, pad_byte) = match kind {
                    SectionKind::Text => (&mut self.text, &mut self.text_align, 0x90u8),
                    SectionKind::Rodata => (&mut self.rodata, &mut self.rodata_align, 0x00u8),
                    SectionKind::DataRelRo => {
                        (&mut self.data_rel_ro, &mut self.data_rel_ro_align, 0x00u8)
                    }
                    SectionKind::Data => (&mut self.data, &mut self.data_align, 0x00u8),
                    SectionKind::Bss => unreachable!(),
                };

                if eff_align > *sec_align {
                    *sec_align = eff_align;
                }

                let cur_len = buf.len();
                let align_usize = usize::try_from(eff_align).unwrap_or(1);
                let aligned_len = align_up_usize(cur_len, align_usize);
                let pad = aligned_len.saturating_sub(cur_len);
                if pad > 0 {
                    buf.resize(aligned_len, pad_byte);
                }
                let start_offset = buf.len() as u64;
                buf.extend_from_slice(bytes);
                start_offset
            }
        }
    }

    /// Allocates `size` zero-initialized bytes in `.bss` aligned to `align`,
    /// returning the starting byte offset within `.bss`.
    pub fn alloc_bss(&mut self, size: u64, align: u64) -> u64 {
        let eff_align = normalize_align(align);
        if eff_align > self.bss_align {
            self.bss_align = eff_align;
        }
        let start_offset = align_up_u64(self.bss_size, eff_align).unwrap_or(self.bss_size);
        self.bss_size = start_offset.saturating_add(size);
        start_offset
    }

    /// Adds a symbol to the object's symbol table and returns its handle.
    pub fn add_symbol(
        &mut self,
        name: impl Into<String>,
        bind: SymbolBind,
        sym_type: SymbolType,
        section: Option<SectionKind>,
        offset: u64,
        size: u64,
    ) -> SymbolId {
        let id = SymbolId(self.symbols.len() as u32);
        self.symbols.push(SymbolEntry {
            name: name.into(),
            bind,
            sym_type,
            section,
            offset,
            size,
        });
        id
    }

    /// Updates a previously declared symbol's section, offset, and size.
    pub fn define_symbol_location(
        &mut self,
        id: SymbolId,
        section: SectionKind,
        offset: u64,
        size: u64,
    ) {
        if let Some(sym) = self.symbols.get_mut(id.0 as usize) {
            sym.section = Some(section);
            sym.offset = offset;
            sym.size = size;
        }
    }

    /// Records a relocation entry against `section`.
    pub fn add_reloc(&mut self, section: SectionKind, reloc: Relocation) {
        match section {
            SectionKind::Text => self.text_relocs.push(reloc),
            SectionKind::Rodata => self.rodata_relocs.push(reloc),
            SectionKind::DataRelRo => self.data_rel_ro_relocs.push(reloc),
            SectionKind::Data => self.data_relocs.push(reloc),
            SectionKind::Bss => {}
        }
    }

    /// Returns the current byte length of a section (or `bss_size` for `.bss`).
    pub fn section_len(&self, kind: SectionKind) -> u64 {
        match kind {
            SectionKind::Text => self.text.len() as u64,
            SectionKind::Rodata => self.rodata.len() as u64,
            SectionKind::DataRelRo => self.data_rel_ro.len() as u64,
            SectionKind::Data => self.data.len() as u64,
            SectionKind::Bss => self.bss_size,
        }
    }

    fn has_symbol_in(&self, kind: SectionKind) -> bool {
        self.symbols.iter().any(|sym| sym.section == Some(kind))
    }

    fn relocs_for(&self, kind: SectionKind) -> &[Relocation] {
        match kind {
            SectionKind::Text => &self.text_relocs,
            SectionKind::Rodata => &self.rodata_relocs,
            SectionKind::DataRelRo => &self.data_rel_ro_relocs,
            SectionKind::Data => &self.data_relocs,
            SectionKind::Bss => &[],
        }
    }

    /// Serializes the complete ELF64 relocatable object file.
    pub fn emit(&self) -> Result<Vec<u8>> {
        // 1. Reorder symbols: NULL at index 0, then all STB_LOCAL, then STB_GLOBAL/STB_WEAK.
        let mut local_indices = Vec::new();
        let mut non_local_indices = Vec::new();
        for (idx, sym) in self.symbols.iter().enumerate() {
            match sym.bind {
                SymbolBind::Local => local_indices.push(idx),
                SymbolBind::Global | SymbolBind::Weak => non_local_indices.push(idx),
            }
        }

        let first_non_local = u32::try_from(1usize.saturating_add(local_indices.len()))
            .map_err(|_| Error::BufferTooSmall)?;
        let total_syms = 1usize
            .checked_add(self.symbols.len())
            .ok_or(Error::BufferTooSmall)?;

        let mut sym_remap = vec![0u32; self.symbols.len()];
        let mut ordered_orig_indices = Vec::with_capacity(self.symbols.len());
        for (pos, &orig_idx) in local_indices
            .iter()
            .chain(non_local_indices.iter())
            .enumerate()
        {
            let elf_idx =
                u32::try_from(1usize.saturating_add(pos)).map_err(|_| Error::BufferTooSmall)?;
            let slot = sym_remap.get_mut(orig_idx).ok_or(Error::InvalidEncoding)?;
            *slot = elf_idx;
            ordered_orig_indices.push(orig_idx);
        }

        // Validate all relocation symbol IDs upfront.
        for kind in [
            SectionKind::Text,
            SectionKind::Rodata,
            SectionKind::DataRelRo,
            SectionKind::Data,
        ] {
            for reloc in self.relocs_for(kind) {
                if (reloc.symbol.0 as usize) >= sym_remap.len() {
                    return Err(Error::InvalidEncoding);
                }
            }
        }

        // 2. Build .strtab in reordered symbol order.
        let mut strtab = StringTable::new();
        let mut sym_name_offsets = Vec::with_capacity(ordered_orig_indices.len());
        for &orig_idx in &ordered_orig_indices {
            let sym = self.symbols.get(orig_idx).ok_or(Error::InvalidEncoding)?;
            sym_name_offsets.push(strtab.add(&sym.name)?);
        }

        // 3. Plan sections and build .shstrtab.
        let mut shstrtab = StringTable::new();
        let mut sections: Vec<PlannedSection> = Vec::new();

        // Index 0: SHT_NULL
        sections.push(PlannedSection {
            name_off: 0,
            sh_type: SHT_NULL,
            sh_flags: 0,
            sh_offset: 0,
            sh_size: 0,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 0,
            sh_entsize: 0,
            kind: PlannedKind::Null,
        });

        let text_shndx = Some(u16::try_from(sections.len()).map_err(|_| Error::BufferTooSmall)?);
        sections.push(PlannedSection {
            name_off: shstrtab.add(SectionKind::Text.name())?,
            sh_type: SectionKind::Text.sh_type(),
            sh_flags: SectionKind::Text.sh_flags(),
            sh_offset: 0,
            sh_size: self.text.len() as u64,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: self.text_align,
            sh_entsize: 0,
            kind: PlannedKind::Text,
        });

        let rodata_shndx = if !self.rodata.is_empty()
            || !self.rodata_relocs.is_empty()
            || self.has_symbol_in(SectionKind::Rodata)
        {
            let idx = u16::try_from(sections.len()).map_err(|_| Error::BufferTooSmall)?;
            sections.push(PlannedSection {
                name_off: shstrtab.add(SectionKind::Rodata.name())?,
                sh_type: SectionKind::Rodata.sh_type(),
                sh_flags: SectionKind::Rodata.sh_flags(),
                sh_offset: 0,
                sh_size: self.rodata.len() as u64,
                sh_link: 0,
                sh_info: 0,
                sh_addralign: self.rodata_align,
                sh_entsize: 0,
                kind: PlannedKind::Rodata,
            });
            Some(idx)
        } else {
            None
        };

        let data_rel_ro_shndx = if !self.data_rel_ro.is_empty()
            || !self.data_rel_ro_relocs.is_empty()
            || self.has_symbol_in(SectionKind::DataRelRo)
        {
            let idx = u16::try_from(sections.len()).map_err(|_| Error::BufferTooSmall)?;
            sections.push(PlannedSection {
                name_off: shstrtab.add(SectionKind::DataRelRo.name())?,
                sh_type: SectionKind::DataRelRo.sh_type(),
                sh_flags: SectionKind::DataRelRo.sh_flags(),
                sh_offset: 0,
                sh_size: self.data_rel_ro.len() as u64,
                sh_link: 0,
                sh_info: 0,
                sh_addralign: self.data_rel_ro_align,
                sh_entsize: 0,
                kind: PlannedKind::DataRelRo,
            });
            Some(idx)
        } else {
            None
        };

        let data_shndx = if !self.data.is_empty()
            || !self.data_relocs.is_empty()
            || self.has_symbol_in(SectionKind::Data)
        {
            let idx = u16::try_from(sections.len()).map_err(|_| Error::BufferTooSmall)?;
            sections.push(PlannedSection {
                name_off: shstrtab.add(SectionKind::Data.name())?,
                sh_type: SectionKind::Data.sh_type(),
                sh_flags: SectionKind::Data.sh_flags(),
                sh_offset: 0,
                sh_size: self.data.len() as u64,
                sh_link: 0,
                sh_info: 0,
                sh_addralign: self.data_align,
                sh_entsize: 0,
                kind: PlannedKind::Data,
            });
            Some(idx)
        } else {
            None
        };

        let bss_shndx = if self.bss_size > 0 || self.has_symbol_in(SectionKind::Bss) {
            let idx = u16::try_from(sections.len()).map_err(|_| Error::BufferTooSmall)?;
            sections.push(PlannedSection {
                name_off: shstrtab.add(SectionKind::Bss.name())?,
                sh_type: SectionKind::Bss.sh_type(),
                sh_flags: SectionKind::Bss.sh_flags(),
                sh_offset: 0,
                sh_size: self.bss_size,
                sh_link: 0,
                sh_info: 0,
                sh_addralign: self.bss_align,
                sh_entsize: 0,
                kind: PlannedKind::Bss,
            });
            Some(idx)
        } else {
            None
        };

        let section_shndx = |kind: SectionKind| -> Option<u16> {
            match kind {
                SectionKind::Text => text_shndx,
                SectionKind::Rodata => rodata_shndx,
                SectionKind::DataRelRo => data_rel_ro_shndx,
                SectionKind::Data => data_shndx,
                SectionKind::Bss => bss_shndx,
            }
        };

        // Always emit .note.GNU-stack so Linux ld marks the stack non-executable.
        sections.push(PlannedSection {
            name_off: shstrtab.add(".note.GNU-stack")?,
            sh_type: SHT_PROGBITS,
            sh_flags: 0,
            sh_offset: 0,
            sh_size: 0,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 1,
            sh_entsize: 0,
            kind: PlannedKind::NoteGnuStack,
        });

        // Emit .rela.<sec> for each progbits section with non-empty relocations.
        let mut rela_plan_indices = Vec::new();
        for kind in [
            SectionKind::Text,
            SectionKind::Rodata,
            SectionKind::DataRelRo,
            SectionKind::Data,
        ] {
            let relocs = self.relocs_for(kind);
            if relocs.is_empty() {
                continue;
            }
            let target_shndx = section_shndx(kind).ok_or(Error::InvalidEncoding)?;
            let rela_name = kind.rela_name().ok_or(Error::InvalidEncoding)?;
            let rela_size = (relocs.len() as u64)
                .checked_mul(ELF64_RELA_SIZE)
                .ok_or(Error::BufferTooSmall)?;
            rela_plan_indices.push(sections.len());
            sections.push(PlannedSection {
                name_off: shstrtab.add(rela_name)?,
                sh_type: SHT_RELA,
                sh_flags: SHF_INFO_LINK,
                sh_offset: 0,
                sh_size: rela_size,
                sh_link: 0, // Patched below to symtab_shndx
                sh_info: u32::from(target_shndx),
                sh_addralign: 8,
                sh_entsize: ELF64_RELA_SIZE,
                kind: PlannedKind::Rela(kind),
            });
        }

        let symtab_shndx = u32::try_from(sections.len()).map_err(|_| Error::BufferTooSmall)?;
        let symtab_size = (total_syms as u64)
            .checked_mul(ELF64_SYM_SIZE)
            .ok_or(Error::BufferTooSmall)?;
        sections.push(PlannedSection {
            name_off: shstrtab.add(".symtab")?,
            sh_type: SHT_SYMTAB,
            sh_flags: 0,
            sh_offset: 0,
            sh_size: symtab_size,
            sh_link: 0, // Patched below to strtab_shndx
            sh_info: first_non_local,
            sh_addralign: 8,
            sh_entsize: ELF64_SYM_SIZE,
            kind: PlannedKind::Symtab,
        });

        let strtab_shndx = u32::try_from(sections.len()).map_err(|_| Error::BufferTooSmall)?;
        sections.push(PlannedSection {
            name_off: shstrtab.add(".strtab")?,
            sh_type: SHT_STRTAB,
            sh_flags: 0,
            sh_offset: 0,
            sh_size: strtab.buf.len() as u64,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 1,
            sh_entsize: 0,
            kind: PlannedKind::Strtab,
        });

        let shstrtab_shndx = u16::try_from(sections.len()).map_err(|_| Error::BufferTooSmall)?;
        let shstrtab_name_off = shstrtab.add(".shstrtab")?;
        sections.push(PlannedSection {
            name_off: shstrtab_name_off,
            sh_type: SHT_STRTAB,
            sh_flags: 0,
            sh_offset: 0,
            sh_size: shstrtab.buf.len() as u64,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 1,
            sh_entsize: 0,
            kind: PlannedKind::Shstrtab,
        });

        // Patch cross-section links now that indices are finalized.
        for rela_idx in rela_plan_indices {
            let sec = sections.get_mut(rela_idx).ok_or(Error::InvalidEncoding)?;
            sec.sh_link = symtab_shndx;
        }
        if let Some(symtab_sec) = sections.get_mut(symtab_shndx as usize) {
            symtab_sec.sh_link = strtab_shndx;
        }

        // 4. Compute section file offsets and total output size.
        let mut cursor = u64::from(ELF64_EHDR_SIZE);
        for sec in &mut sections {
            match sec.kind {
                PlannedKind::Null => {
                    sec.sh_offset = 0;
                }
                PlannedKind::Bss => {
                    sec.sh_offset = cursor;
                }
                PlannedKind::Text
                | PlannedKind::Rodata
                | PlannedKind::DataRelRo
                | PlannedKind::Data
                | PlannedKind::NoteGnuStack
                | PlannedKind::Rela(_)
                | PlannedKind::Symtab
                | PlannedKind::Strtab
                | PlannedKind::Shstrtab => {
                    cursor = align_up_u64(cursor, sec.sh_addralign).ok_or(Error::BufferTooSmall)?;
                    sec.sh_offset = cursor;
                    cursor = cursor
                        .checked_add(sec.sh_size)
                        .ok_or(Error::BufferTooSmall)?;
                }
            }
        }

        let e_shoff = align_up_u64(cursor, 8).ok_or(Error::BufferTooSmall)?;
        let e_shnum = u16::try_from(sections.len()).map_err(|_| Error::BufferTooSmall)?;
        let shdr_table_bytes = u64::from(e_shnum)
            .checked_mul(u64::from(ELF64_SHDR_SIZE))
            .ok_or(Error::BufferTooSmall)?;
        let total_size_u64 = e_shoff
            .checked_add(shdr_table_bytes)
            .ok_or(Error::BufferTooSmall)?;
        let total_size = usize::try_from(total_size_u64).map_err(|_| Error::BufferTooSmall)?;

        // 5. Serialize into pre-sized buffer via volt_core::ByteWriter.
        let mut out = vec![0u8; total_size];
        let mut w = ByteWriter::new(&mut out);

        // ELF64 Header (64 bytes)
        w.write_bytes(&ELFMAG)?;
        w.write_u8(ELFCLASS64)?;
        w.write_u8(ELFDATA2LSB)?;
        w.write_u8(EV_CURRENT)?;
        w.write_u8(ELFOSABI_NONE)?;
        w.write_bytes(&[0u8; 8])?; // EI_ABIVERSION + EI_PAD
        w.write_u16_le(ET_REL)?;
        w.write_u16_le(EM_X86_64)?;
        w.write_u32_le(u32::from(EV_CURRENT))?;
        w.write_u64_le(0)?; // e_entry
        w.write_u64_le(0)?; // e_phoff
        w.write_u64_le(e_shoff)?;
        w.write_u32_le(0)?; // e_flags
        w.write_u16_le(ELF64_EHDR_SIZE)?;
        w.write_u16_le(0)?; // e_phentsize
        w.write_u16_le(0)?; // e_phnum
        w.write_u16_le(ELF64_SHDR_SIZE)?;
        w.write_u16_le(e_shnum)?;
        w.write_u16_le(shstrtab_shndx)?;

        // Section contents
        for sec in &sections {
            match sec.kind {
                PlannedKind::Null | PlannedKind::Bss | PlannedKind::NoteGnuStack => {}
                PlannedKind::Text => {
                    write_zeros_to(&mut w, sec.sh_offset)?;
                    w.write_bytes(&self.text)?;
                }
                PlannedKind::Rodata => {
                    write_zeros_to(&mut w, sec.sh_offset)?;
                    w.write_bytes(&self.rodata)?;
                }
                PlannedKind::DataRelRo => {
                    write_zeros_to(&mut w, sec.sh_offset)?;
                    w.write_bytes(&self.data_rel_ro)?;
                }
                PlannedKind::Data => {
                    write_zeros_to(&mut w, sec.sh_offset)?;
                    w.write_bytes(&self.data)?;
                }
                PlannedKind::Rela(kind) => {
                    write_zeros_to(&mut w, sec.sh_offset)?;
                    for reloc in self.relocs_for(kind) {
                        let mapped_sym = sym_remap
                            .get(reloc.symbol.0 as usize)
                            .copied()
                            .ok_or(Error::InvalidEncoding)?;
                        let r_info = (u64::from(mapped_sym) << 32) | u64::from(reloc.kind as u32);
                        w.write_u64_le(reloc.offset)?;
                        w.write_u64_le(r_info)?;
                        w.write_u64_le(reloc.addend as u64)?;
                    }
                }
                PlannedKind::Symtab => {
                    write_zeros_to(&mut w, sec.sh_offset)?;
                    // Index 0: Null symbol (24 zero bytes)
                    w.write_bytes(&[0u8; 24])?;
                    for (pos, &orig_idx) in ordered_orig_indices.iter().enumerate() {
                        let sym = self.symbols.get(orig_idx).ok_or(Error::InvalidEncoding)?;
                        let st_name = sym_name_offsets
                            .get(pos)
                            .copied()
                            .ok_or(Error::InvalidEncoding)?;
                        let st_info = ((sym.bind as u8) << 4) | ((sym.sym_type as u8) & 0x0F);
                        let st_shndx = match sym.section {
                            None => SHN_UNDEF,
                            Some(sk) => section_shndx(sk).ok_or(Error::InvalidEncoding)?,
                        };
                        w.write_u32_le(st_name)?;
                        w.write_u8(st_info)?;
                        w.write_u8(STV_DEFAULT)?;
                        w.write_u16_le(st_shndx)?;
                        w.write_u64_le(sym.offset)?;
                        w.write_u64_le(sym.size)?;
                    }
                }
                PlannedKind::Strtab => {
                    write_zeros_to(&mut w, sec.sh_offset)?;
                    w.write_bytes(&strtab.buf)?;
                }
                PlannedKind::Shstrtab => {
                    write_zeros_to(&mut w, sec.sh_offset)?;
                    w.write_bytes(&shstrtab.buf)?;
                }
            }
        }

        // Section Header Table
        write_zeros_to(&mut w, e_shoff)?;
        for sec in &sections {
            w.write_u32_le(sec.name_off)?;
            w.write_u32_le(sec.sh_type)?;
            w.write_u64_le(sec.sh_flags)?;
            w.write_u64_le(0)?; // sh_addr
            w.write_u64_le(sec.sh_offset)?;
            w.write_u64_le(sec.sh_size)?;
            w.write_u32_le(sec.sh_link)?;
            w.write_u32_le(sec.sh_info)?;
            w.write_u64_le(sec.sh_addralign)?;
            w.write_u64_le(sec.sh_entsize)?;
        }

        if w.written() != total_size {
            return Err(Error::InvalidEncoding);
        }

        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// Internal Helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
enum PlannedKind {
    Null,
    Text,
    Rodata,
    DataRelRo,
    Data,
    Bss,
    NoteGnuStack,
    Rela(SectionKind),
    Symtab,
    Strtab,
    Shstrtab,
}

struct PlannedSection {
    name_off: u32,
    sh_type: u32,
    sh_flags: u64,
    sh_offset: u64,
    sh_size: u64,
    sh_link: u32,
    sh_info: u32,
    sh_addralign: u64,
    sh_entsize: u64,
    kind: PlannedKind,
}

struct StringTable<'a> {
    buf: Vec<u8>,
    offsets: BTreeMap<&'a str, u32>,
}

impl<'a> StringTable<'a> {
    fn new() -> Self {
        Self {
            buf: vec![0u8],
            offsets: BTreeMap::new(),
        }
    }

    fn add(&mut self, s: &'a str) -> Result<u32> {
        if s.is_empty() {
            return Ok(0);
        }
        if let Some(&off) = self.offsets.get(s) {
            return Ok(off);
        }
        let off = u32::try_from(self.buf.len()).map_err(|_| Error::BufferTooSmall)?;
        self.buf.extend_from_slice(s.as_bytes());
        self.buf.push(0);
        self.offsets.insert(s, off);
        Ok(off)
    }
}

#[inline]
fn normalize_align(align: u64) -> u64 {
    let a = align.max(1);
    if a.is_power_of_two() {
        a
    } else {
        a.checked_next_power_of_two().unwrap_or(1)
    }
}

#[inline]
fn align_up_u64(value: u64, align: u64) -> Option<u64> {
    let a = normalize_align(align);
    let mask = a - 1;
    value.checked_add(mask).map(|v| v & !mask)
}

#[inline]
fn align_up_usize(value: usize, align: usize) -> usize {
    let a = if align.is_power_of_two() { align } else { 1 };
    let mask = a - 1;
    value.saturating_add(mask) & !mask
}

fn write_zeros_to(w: &mut ByteWriter<'_>, target: u64) -> Result<()> {
    let target_usize = usize::try_from(target).map_err(|_| Error::BufferTooSmall)?;
    let cur = w.written();
    if target_usize < cur {
        return Err(Error::InvalidEncoding);
    }
    let mut rem = target_usize - cur;
    while rem >= 8 {
        w.write_u64_le(0)?;
        rem -= 8;
    }
    while rem > 0 {
        w.write_u8(0)?;
        rem -= 1;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use volt_core::ByteView;

    #[derive(Debug, Clone)]
    struct ParsedShdr {
        name: String,
        sh_type: u32,
        sh_flags: u64,
        sh_offset: u64,
        sh_size: u64,
        sh_link: u32,
        sh_info: u32,
        sh_addralign: u64,
        sh_entsize: u64,
    }

    #[derive(Debug, Clone)]
    struct ParsedSym {
        name: String,
        st_info: u8,
        st_other: u8,
        st_shndx: u16,
        st_value: u64,
        st_size: u64,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct ParsedRela {
        r_offset: u64,
        r_info: u64,
        r_addend: i64,
    }

    fn read_cstr(table: &[u8], offset: u32) -> Result<String> {
        let start = offset as usize;
        let tail = table.get(start..).ok_or(Error::UnexpectedEof)?;
        let len = tail
            .iter()
            .position(|&b| b == 0)
            .ok_or(Error::InvalidEncoding)?;
        let bytes = tail.get(..len).ok_or(Error::UnexpectedEof)?;
        let s = core::str::from_utf8(bytes).map_err(|_| Error::InvalidEncoding)?;
        Ok(String::from(s))
    }

    fn parse_sections(elf: &[u8]) -> Result<(u16, u16, u64, u16, Vec<ParsedShdr>)> {
        let mut hdr = ByteView::new(elf);
        let magic = hdr.read_bytes(4)?;
        if magic != ELFMAG {
            return Err(Error::InvalidEncoding);
        }
        let class = hdr.read_u8()?;
        let data = hdr.read_u8()?;
        let version = hdr.read_u8()?;
        let osabi = hdr.read_u8()?;
        let _pad = hdr.read_bytes(8)?;
        if class != ELFCLASS64
            || data != ELFDATA2LSB
            || version != EV_CURRENT
            || osabi != ELFOSABI_NONE
        {
            return Err(Error::InvalidEncoding);
        }
        let e_type = hdr.read_u16_le()?;
        let e_machine = hdr.read_u16_le()?;
        let _e_version = hdr.read_u32_le()?;
        let _e_entry = hdr.read_u64_le()?;
        let _e_phoff = hdr.read_u64_le()?;
        let e_shoff = hdr.read_u64_le()?;
        let _e_flags = hdr.read_u32_le()?;
        let e_ehsize = hdr.read_u16_le()?;
        let _e_phentsize = hdr.read_u16_le()?;
        let _e_phnum = hdr.read_u16_le()?;
        let e_shentsize = hdr.read_u16_le()?;
        let e_shnum = hdr.read_u16_le()?;
        let e_shstrndx = hdr.read_u16_le()?;
        if e_ehsize != ELF64_EHDR_SIZE || e_shentsize != ELF64_SHDR_SIZE {
            return Err(Error::InvalidEncoding);
        }

        let shoff = usize::try_from(e_shoff).map_err(|_| Error::UnexpectedEof)?;
        let sh_bytes = elf.get(shoff..).ok_or(Error::UnexpectedEof)?;
        let mut sv = ByteView::new(sh_bytes);

        let mut raw_shdrs = Vec::with_capacity(e_shnum as usize);
        for _ in 0..e_shnum {
            let name_off = sv.read_u32_le()?;
            let sh_type = sv.read_u32_le()?;
            let sh_flags = sv.read_u64_le()?;
            let _sh_addr = sv.read_u64_le()?;
            let sh_offset = sv.read_u64_le()?;
            let sh_size = sv.read_u64_le()?;
            let sh_link = sv.read_u32_le()?;
            let sh_info = sv.read_u32_le()?;
            let sh_addralign = sv.read_u64_le()?;
            let sh_entsize = sv.read_u64_le()?;
            raw_shdrs.push((
                name_off,
                sh_type,
                sh_flags,
                sh_offset,
                sh_size,
                sh_link,
                sh_info,
                sh_addralign,
                sh_entsize,
            ));
        }

        let shstr_meta = raw_shdrs
            .get(e_shstrndx as usize)
            .ok_or(Error::InvalidEncoding)?;
        let shstr_start = usize::try_from(shstr_meta.3).map_err(|_| Error::UnexpectedEof)?;
        let shstr_end = shstr_start
            .checked_add(usize::try_from(shstr_meta.4).map_err(|_| Error::UnexpectedEof)?)
            .ok_or(Error::UnexpectedEof)?;
        let shstrtab = elf
            .get(shstr_start..shstr_end)
            .ok_or(Error::UnexpectedEof)?;

        let mut out = Vec::with_capacity(raw_shdrs.len());
        for row in raw_shdrs {
            out.push(ParsedShdr {
                name: read_cstr(shstrtab, row.0)?,
                sh_type: row.1,
                sh_flags: row.2,
                sh_offset: row.3,
                sh_size: row.4,
                sh_link: row.5,
                sh_info: row.6,
                sh_addralign: row.7,
                sh_entsize: row.8,
            });
        }

        Ok((e_type, e_machine, e_shoff, e_shstrndx, out))
    }

    fn parse_symtab(elf: &[u8], shdrs: &[ParsedShdr]) -> Result<(u32, Vec<ParsedSym>)> {
        let symtab = shdrs
            .iter()
            .find(|s| s.name == ".symtab")
            .ok_or(Error::InvalidEncoding)?;
        let strtab_hdr = shdrs
            .get(symtab.sh_link as usize)
            .ok_or(Error::InvalidEncoding)?;

        let str_start = usize::try_from(strtab_hdr.sh_offset).map_err(|_| Error::UnexpectedEof)?;
        let str_len = usize::try_from(strtab_hdr.sh_size).map_err(|_| Error::UnexpectedEof)?;
        let strtab = elf
            .get(str_start..str_start + str_len)
            .ok_or(Error::UnexpectedEof)?;

        let sym_start = usize::try_from(symtab.sh_offset).map_err(|_| Error::UnexpectedEof)?;
        let sym_len = usize::try_from(symtab.sh_size).map_err(|_| Error::UnexpectedEof)?;
        let sym_bytes = elf
            .get(sym_start..sym_start + sym_len)
            .ok_or(Error::UnexpectedEof)?;

        let mut v = ByteView::new(sym_bytes);
        let count = sym_len / 24;
        let mut syms = Vec::with_capacity(count);
        for _ in 0..count {
            let st_name = v.read_u32_le()?;
            let st_info = v.read_u8()?;
            let st_other = v.read_u8()?;
            let st_shndx = v.read_u16_le()?;
            let st_value = v.read_u64_le()?;
            let st_size = v.read_u64_le()?;
            syms.push(ParsedSym {
                name: read_cstr(strtab, st_name)?,
                st_info,
                st_other,
                st_shndx,
                st_value,
                st_size,
            });
        }
        Ok((symtab.sh_info, syms))
    }

    fn parse_relas(elf: &[u8], shdr: &ParsedShdr) -> Result<Vec<ParsedRela>> {
        let start = usize::try_from(shdr.sh_offset).map_err(|_| Error::UnexpectedEof)?;
        let len = usize::try_from(shdr.sh_size).map_err(|_| Error::UnexpectedEof)?;
        let bytes = elf.get(start..start + len).ok_or(Error::UnexpectedEof)?;
        let mut v = ByteView::new(bytes);
        let count = len / 24;
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let r_offset = v.read_u64_le()?;
            let r_info = v.read_u64_le()?;
            let r_addend = v.read_u64_le()? as i64;
            out.push(ParsedRela {
                r_offset,
                r_info,
                r_addend,
            });
        }
        Ok(out)
    }

    #[test]
    fn elf64_header_and_all_sections() -> Result<()> {
        let mut obj = ElfObject::new();

        // Populate .text with NOP padding between two functions.
        let f1_off = obj.append_section_bytes(SectionKind::Text, &[0x90, 0xC3], 1);
        assert_eq!(f1_off, 0);
        let f2_off =
            obj.append_section_bytes(SectionKind::Text, &[0xB8, 0x00, 0x00, 0x00, 0x00, 0xC3], 16);
        assert_eq!(f2_off, 16);
        // Verify NOP padding in .text between offset 2 and 16.
        assert_eq!(obj.text.get(2..16), Some([0x90u8; 14].as_slice()));

        let ro_off = obj.append_section_bytes(SectionKind::Rodata, b"hello\0", 8);
        assert_eq!(ro_off, 0);

        let dro_off = obj.append_section_bytes(SectionKind::DataRelRo, &[0u8; 8], 8);
        assert_eq!(dro_off, 0);

        let d_off = obj.append_section_bytes(SectionKind::Data, &[1, 2, 3, 4], 4);
        assert_eq!(d_off, 0);

        let bss_off = obj.alloc_bss(32, 16);
        assert_eq!(bss_off, 0);

        let ext_sym = obj.add_symbol("puts", SymbolBind::Global, SymbolType::Func, None, 0, 0);
        let fn_sym = obj.add_symbol(
            "main",
            SymbolBind::Global,
            SymbolType::Func,
            Some(SectionKind::Text),
            f2_off,
            6,
        );
        obj.add_reloc(
            SectionKind::Text,
            Relocation {
                offset: f2_off + 1,
                symbol: ext_sym,
                kind: RelocKind::Plt32,
                addend: -4,
            },
        );
        obj.define_symbol_location(fn_sym, SectionKind::Text, f2_off, 6);

        let bytes = obj.emit()?;
        let (e_type, e_machine, e_shoff, e_shstrndx, shdrs) = parse_sections(&bytes)?;

        assert_eq!(e_type, ET_REL);
        assert_eq!(e_machine, EM_X86_64);
        assert_eq!(e_shoff % 8, 0);
        assert_eq!(
            shdrs.get(e_shstrndx as usize).map(|s| s.name.as_str()),
            Some(".shstrtab")
        );

        let expected_names = [
            "",
            ".text",
            ".rodata",
            ".data.rel.ro",
            ".data",
            ".bss",
            ".note.GNU-stack",
            ".rela.text",
            ".symtab",
            ".strtab",
            ".shstrtab",
        ];
        let actual_names: Vec<&str> = shdrs.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(actual_names, expected_names);

        // Verify .text properties
        let text_hdr = shdrs.get(1).ok_or(Error::InvalidEncoding)?;
        assert_eq!(text_hdr.sh_type, SHT_PROGBITS);
        assert_eq!(text_hdr.sh_flags, SHF_ALLOC | SHF_EXECINSTR);
        assert!(text_hdr.sh_addralign >= 16);
        assert_eq!(text_hdr.sh_size, 22);
        assert_eq!(text_hdr.sh_offset % text_hdr.sh_addralign, 0);

        // Verify .bss occupies 0 file bytes and is SHT_NOBITS
        let bss_hdr = shdrs.get(5).ok_or(Error::InvalidEncoding)?;
        assert_eq!(bss_hdr.sh_type, SHT_NOBITS);
        assert_eq!(bss_hdr.sh_flags, SHF_WRITE | SHF_ALLOC);
        assert_eq!(bss_hdr.sh_size, 32);
        assert_eq!(bss_hdr.sh_addralign, 16);

        // Verify .note.GNU-stack
        let note_hdr = shdrs.get(6).ok_or(Error::InvalidEncoding)?;
        assert_eq!(note_hdr.sh_type, SHT_PROGBITS);
        assert_eq!(note_hdr.sh_flags, 0);
        assert_eq!(note_hdr.sh_size, 0);
        assert_eq!(note_hdr.sh_addralign, 1);

        // Verify .rela.text links
        let rela_hdr = shdrs.get(7).ok_or(Error::InvalidEncoding)?;
        assert_eq!(rela_hdr.sh_type, SHT_RELA);
        assert_eq!(rela_hdr.sh_flags, SHF_INFO_LINK);
        assert_eq!(rela_hdr.sh_link, 8); // .symtab
        assert_eq!(rela_hdr.sh_info, 1); // .text
        assert_eq!(rela_hdr.sh_addralign, 8);
        assert_eq!(rela_hdr.sh_entsize, 24);

        Ok(())
    }

    #[test]
    fn symbol_reordering_and_rela_remapping() -> Result<()> {
        let mut obj = ElfObject::new();
        obj.append_section_bytes(SectionKind::Text, &[0xE8, 0, 0, 0, 0, 0xC3], 16);
        obj.append_section_bytes(SectionKind::Rodata, b"msg\0", 1);

        // Add Global BEFORE Local (and Weak) to exercise mandatory ELF64 reordering!
        let global_fn = obj.add_symbol(
            "global_target",
            SymbolBind::Global,
            SymbolType::Func,
            None,
            0,
            0,
        );
        let weak_fn = obj.add_symbol("weak_hook", SymbolBind::Weak, SymbolType::Func, None, 0, 0);
        let local_lbl = obj.add_symbol(
            ".L_msg",
            SymbolBind::Local,
            SymbolType::Object,
            Some(SectionKind::Rodata),
            0,
            4,
        );
        let local_helper = obj.add_symbol(
            "local_helper",
            SymbolBind::Local,
            SymbolType::Func,
            Some(SectionKind::Text),
            0,
            6,
        );

        // Forward-declared symbol updated via define_symbol_location
        let fwd_sym = obj.add_symbol(
            "forward_fn",
            SymbolBind::Global,
            SymbolType::Func,
            None,
            0,
            0,
        );
        let fwd_off = obj.append_section_bytes(SectionKind::Text, &[0xC3], 16);
        obj.define_symbol_location(fwd_sym, SectionKind::Text, fwd_off, 1);

        // Add relocations referencing both global and local symbols
        obj.add_reloc(
            SectionKind::Text,
            Relocation {
                offset: 1,
                symbol: global_fn,
                kind: RelocKind::Plt32,
                addend: -4,
            },
        );
        obj.add_reloc(
            SectionKind::Text,
            Relocation {
                offset: 8,
                symbol: local_lbl,
                kind: RelocKind::Pc32,
                addend: -4,
            },
        );
        obj.add_reloc(
            SectionKind::Text,
            Relocation {
                offset: 12,
                symbol: weak_fn,
                kind: RelocKind::GotPcRel,
                addend: -4,
            },
        );
        obj.add_reloc(
            SectionKind::Text,
            Relocation {
                offset: 16,
                symbol: local_helper,
                kind: RelocKind::Abs64,
                addend: 0,
            },
        );

        let bytes = obj.emit()?;
        let (_e_type, _e_machine, _e_shoff, _e_shstrndx, shdrs) = parse_sections(&bytes)?;
        let (sh_info, syms) = parse_symtab(&bytes, &shdrs)?;

        // Expected ELF .symtab order:
        // 0: NULL
        // 1: .L_msg (Local)
        // 2: local_helper (Local)
        // 3: global_target (Global)
        // 4: weak_hook (Weak)
        // 5: forward_fn (Global, defined in .text at offset 16)
        assert_eq!(sh_info, 3);
        assert_eq!(syms.len(), 6);

        let names: Vec<&str> = syms.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "",
                ".L_msg",
                "local_helper",
                "global_target",
                "weak_hook",
                "forward_fn"
            ]
        );

        let fwd_parsed = syms.get(5).ok_or(Error::InvalidEncoding)?;
        assert_eq!(fwd_parsed.st_shndx, 1); // .text
        assert_eq!(fwd_parsed.st_value, 16);
        assert_eq!(fwd_parsed.st_size, 1);
        assert_eq!(fwd_parsed.st_info >> 4, STB_GLOBAL);
        assert_eq!(fwd_parsed.st_info & 0xF, STT_FUNC);
        assert_eq!(fwd_parsed.st_other, STV_DEFAULT);

        let rela_text = shdrs
            .iter()
            .find(|s| s.name == ".rela.text")
            .ok_or(Error::InvalidEncoding)?;
        let relas = parse_relas(&bytes, rela_text)?;
        assert_eq!(relas.len(), 4);

        let r0 = relas.first().ok_or(Error::InvalidEncoding)?;
        assert_eq!(r0.r_offset, 1);
        assert_eq!(r0.r_info, (3u64 << 32) | 4u64); // global_target -> idx 3, R_X86_64_PLT32 (4)
        assert_eq!(r0.r_addend, -4);

        let r1 = relas.get(1).ok_or(Error::InvalidEncoding)?;
        assert_eq!(r1.r_offset, 8);
        assert_eq!(r1.r_info, (1u64 << 32) | 2u64); // .L_msg -> idx 1, R_X86_64_PC32 (2)
        assert_eq!(r1.r_addend, -4);

        let r2 = relas.get(2).ok_or(Error::InvalidEncoding)?;
        assert_eq!(r2.r_offset, 12);
        assert_eq!(r2.r_info, (4u64 << 32) | 9u64); // weak_hook -> idx 4, R_X86_64_GOTPCREL (9)
        assert_eq!(r2.r_addend, -4);

        let r3 = relas.get(3).ok_or(Error::InvalidEncoding)?;
        assert_eq!(r3.r_offset, 16);
        assert_eq!(r3.r_info, (2u64 << 32) | 1u64); // local_helper -> idx 2, R_X86_64_64 (1)
        assert_eq!(r3.r_addend, 0);

        Ok(())
    }

    #[test]
    fn relocations_serialize_exact_24_byte_records() -> Result<()> {
        let mut obj = ElfObject::new();
        obj.append_section_bytes(SectionKind::Text, &[0u8; 32], 16);
        let sym = obj.add_symbol(
            "ext_var",
            SymbolBind::Global,
            SymbolType::Object,
            None,
            0,
            0,
        );

        obj.add_reloc(
            SectionKind::Text,
            Relocation {
                offset: 0x02,
                symbol: sym,
                kind: RelocKind::Plt32,
                addend: -4,
            },
        );
        obj.add_reloc(
            SectionKind::Text,
            Relocation {
                offset: 0x08,
                symbol: sym,
                kind: RelocKind::Pc32,
                addend: 12,
            },
        );
        obj.add_reloc(
            SectionKind::Text,
            Relocation {
                offset: 0x10,
                symbol: sym,
                kind: RelocKind::Abs64,
                addend: 0x1122_3344_5566_7788,
            },
        );
        obj.add_reloc(
            SectionKind::Text,
            Relocation {
                offset: 0x18,
                symbol: sym,
                kind: RelocKind::GotPcRel,
                addend: -4,
            },
        );
        obj.add_reloc(
            SectionKind::Text,
            Relocation {
                offset: 0x1C,
                symbol: sym,
                kind: RelocKind::RexGotPcRelX,
                addend: -4,
            },
        );

        let bytes = obj.emit()?;
        let (_, _, _, _, shdrs) = parse_sections(&bytes)?;
        let rela_hdr = shdrs
            .iter()
            .find(|s| s.name == ".rela.text")
            .ok_or(Error::InvalidEncoding)?;

        assert_eq!(rela_hdr.sh_size, 5 * 24);
        assert_eq!(rela_hdr.sh_entsize, 24);

        let start = usize::try_from(rela_hdr.sh_offset).map_err(|_| Error::UnexpectedEof)?;
        let raw = bytes
            .get(start..start + 5 * 24)
            .ok_or(Error::UnexpectedEof)?;

        // Check exact 24-byte layout of R_X86_64_64 (entry index 2)
        let rec2 = raw.get(48..72).ok_or(Error::UnexpectedEof)?;
        let mut expected = [0u8; 24];
        if let Some(dst) = expected.get_mut(0..8) {
            dst.copy_from_slice(&0x10u64.to_le_bytes());
        }
        if let Some(dst) = expected.get_mut(8..16) {
            dst.copy_from_slice(&((1u64 << 32) | 1u64).to_le_bytes());
        }
        if let Some(dst) = expected.get_mut(16..24) {
            dst.copy_from_slice(&0x1122_3344_5566_7788i64.to_le_bytes());
        }
        assert_eq!(rec2, &expected);

        let parsed = parse_relas(&bytes, rela_hdr)?;
        assert_eq!(
            parsed,
            [
                ParsedRela {
                    r_offset: 0x02,
                    r_info: (1u64 << 32) | 4u64,
                    r_addend: -4,
                },
                ParsedRela {
                    r_offset: 0x08,
                    r_info: (1u64 << 32) | 2u64,
                    r_addend: 12,
                },
                ParsedRela {
                    r_offset: 0x10,
                    r_info: (1u64 << 32) | 1u64,
                    r_addend: 0x1122_3344_5566_7788,
                },
                ParsedRela {
                    r_offset: 0x18,
                    r_info: (1u64 << 32) | 9u64,
                    r_addend: -4,
                },
                ParsedRela {
                    r_offset: 0x1C,
                    r_info: (1u64 << 32) | 42u64,
                    r_addend: -4,
                },
            ]
        );

        Ok(())
    }

    #[test]
    fn omits_empty_optional_sections_and_rejects_bad_reloc_symbol() -> Result<()> {
        let mut obj = ElfObject::new();
        obj.append_section_bytes(SectionKind::Text, &[0xC3], 16);
        let bytes = obj.emit()?;
        let (_, _, _, _, shdrs) = parse_sections(&bytes)?;
        let names: Vec<&str> = shdrs.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "",
                ".text",
                ".note.GNU-stack",
                ".symtab",
                ".strtab",
                ".shstrtab"
            ]
        );
        let (sh_info, syms) = parse_symtab(&bytes, &shdrs)?;
        assert_eq!(syms.len(), 1);
        assert_eq!(sh_info, 1);

        // Invalid SymbolId in relocation returns Err(Error::InvalidEncoding)
        obj.add_reloc(
            SectionKind::Text,
            Relocation {
                offset: 0,
                symbol: SymbolId(99),
                kind: RelocKind::Plt32,
                addend: -4,
            },
        );
        assert_eq!(obj.emit(), Err(Error::InvalidEncoding));

        Ok(())
    }
}
