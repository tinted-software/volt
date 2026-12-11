//! User-mode binary emulation (zero-copy ELF inspection and syscall translation).

#![no_std]

use volt_core::{ByteView, Error, Result};

/// ELF magic bytes (`\x7fELF`).
pub const ELF_MAGIC: [u8; 4] = [0x7F, b'E', b'L', b'F'];

/// Zero-copy ELF64 identification summary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ElfIdent {
    pub class: u8,
    pub endian: u8,
    pub version: u8,
    pub os_abi: u8,
}

/// Validates and parses the 16-byte ELF identification header without copying.
pub fn parse_elf_ident(bytes: &[u8]) -> Result<ElfIdent> {
    let mut view = ByteView::new(bytes);
    let magic = view.read_bytes(4)?;
    if magic != ELF_MAGIC {
        return Err(Error::InvalidEncoding);
    }
    let class = view.read_u8()?;
    let endian = view.read_u8()?;
    let version = view.read_u8()?;
    let os_abi = view.read_u8()?;
    let _pad = view.read_bytes(8)?;
    Ok(ElfIdent {
        class,
        endian,
        version,
        os_abi,
    })
}
