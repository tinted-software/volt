//! Zero-copy `#![no_std]` ELF32/ELF64 section parser for NVIDIA GSP & FMC firmware images.
//!
//! Extracts `.fwimage`, `.fwversion`, `.fwsignature_*` (from 64-bit `gsp-*.bin`) and
//! `hash`, `signature`, `publickey`, `image` (from 32-bit `fmc-*.bin`) without copying
//! or allocating on the heap.

use volt_core::{ByteView, Error, Result};
use volt_nv_hw::chipset::{Architecture, Chipset};

const ELF_MAGIC: [u8; 4] = [0x7F, b'E', b'L', b'F'];
const ELF_CLASS_32: u8 = 1;
const ELF_CLASS_64: u8 = 2;
const ELF_DATA_LSB: u8 = 1;

/// Finds a named section inside an ELF32 or ELF64 little-endian image without copying.
pub fn find_elf_section<'a>(elf: &'a [u8], target_name: &str) -> Result<&'a [u8]> {
    let mut view = ByteView::new(elf);
    if view.read_bytes(4)? != ELF_MAGIC {
        return Err(Error::InvalidEncoding);
    }
    let class = view.read_u8()?;
    let endian = view.read_u8()?;
    if endian != ELF_DATA_LSB {
        return Err(Error::Unsupported);
    }

    match class {
        ELF_CLASS_32 => find_elf32_section(elf, target_name),
        ELF_CLASS_64 => find_elf64_section(elf, target_name),
        _ => Err(Error::Unsupported),
    }
}

fn find_elf32_section<'a>(elf: &'a [u8], target_name: &str) -> Result<&'a [u8]> {
    if elf.len() < 52 {
        return Err(Error::UnexpectedEof);
    }
    let e_shoff = read_u32_at(elf, 32)? as usize;
    let e_shentsize = read_u16_at(elf, 46)? as usize;
    let e_shnum = read_u16_at(elf, 48)? as usize;
    let e_shstrndx = read_u16_at(elf, 50)? as usize;

    if e_shentsize < 40 || e_shstrndx >= e_shnum {
        return Err(Error::InvalidEncoding);
    }

    let shstr_hdr = e_shoff
        .checked_add(
            e_shstrndx
                .checked_mul(e_shentsize)
                .ok_or(Error::InvalidEncoding)?,
        )
        .ok_or(Error::InvalidEncoding)?;
    let shstr_off = read_u32_at(elf, shstr_hdr + 16)? as usize;
    let shstr_size = read_u32_at(elf, shstr_hdr + 20)? as usize;
    let shstrtab = slice_checked(elf, shstr_off, shstr_size)?;

    for i in 0..e_shnum {
        let hdr = e_shoff
            .checked_add(i.checked_mul(e_shentsize).ok_or(Error::InvalidEncoding)?)
            .ok_or(Error::InvalidEncoding)?;
        let sh_name = read_u32_at(elf, hdr)? as usize;
        if cstr_eq(shstrtab, sh_name, target_name) {
            let sh_offset = read_u32_at(elf, hdr + 16)? as usize;
            let sh_size = read_u32_at(elf, hdr + 20)? as usize;
            return slice_checked(elf, sh_offset, sh_size);
        }
    }

    Err(Error::Unsupported)
}

fn find_elf64_section<'a>(elf: &'a [u8], target_name: &str) -> Result<&'a [u8]> {
    if elf.len() < 64 {
        return Err(Error::UnexpectedEof);
    }
    let e_shoff = read_u64_at(elf, 40)? as usize;
    let e_shentsize = read_u16_at(elf, 58)? as usize;
    let e_shnum = read_u16_at(elf, 60)? as usize;
    let e_shstrndx = read_u16_at(elf, 62)? as usize;

    if e_shentsize < 64 || e_shstrndx >= e_shnum {
        return Err(Error::InvalidEncoding);
    }

    let shstr_hdr = e_shoff
        .checked_add(
            e_shstrndx
                .checked_mul(e_shentsize)
                .ok_or(Error::InvalidEncoding)?,
        )
        .ok_or(Error::InvalidEncoding)?;
    let shstr_off = read_u64_at(elf, shstr_hdr + 24)? as usize;
    let shstr_size = read_u64_at(elf, shstr_hdr + 32)? as usize;
    let shstrtab = slice_checked(elf, shstr_off, shstr_size)?;

    for i in 0..e_shnum {
        let hdr = e_shoff
            .checked_add(i.checked_mul(e_shentsize).ok_or(Error::InvalidEncoding)?)
            .ok_or(Error::InvalidEncoding)?;
        let sh_name = read_u32_at(elf, hdr)? as usize;
        if cstr_eq(shstrtab, sh_name, target_name) {
            let sh_offset = read_u64_at(elf, hdr + 24)? as usize;
            let sh_size = read_u64_at(elf, hdr + 32)? as usize;
            return slice_checked(elf, sh_offset, sh_size);
        }
    }

    Err(Error::Unsupported)
}

/// Zero-copy borrowed slices extracted from `gsp-*.bin` (ELF64).
#[derive(Debug, Clone, Copy)]
pub struct GspFirmwareSlices<'a> {
    pub fwimage: &'a [u8],
    pub signature: &'a [u8],
    pub fwversion: Option<&'a [u8]>,
}

impl<'a> GspFirmwareSlices<'a> {
    /// Returns the expected `.fwsignature_*` section name for `chipset`.
    pub const fn signature_section_name(chipset: Chipset) -> &'static str {
        match chipset.arch {
            Architecture::Turing => ".fwsignature_tu10x",
            Architecture::Ampere => ".fwsignature_ga10x",
            Architecture::Ada => ".fwsignature_ad10x",
            Architecture::Hopper => ".fwsignature_gh100",
            Architecture::Blackwell => {
                if chipset.is_blackwell_gb20x() {
                    ".fwsignature_gb20x"
                } else {
                    ".fwsignature_gb10x"
                }
            }
        }
    }

    /// Parses `gsp-*.bin` zero-copy for `chipset`.
    pub fn parse(elf: &'a [u8], chipset: Chipset) -> Result<Self> {
        let fwimage = find_elf_section(elf, ".fwimage")?;
        let sig_name = Self::signature_section_name(chipset);
        let signature = find_elf_section(elf, sig_name)?;
        let fwversion = find_elf_section(elf, ".fwversion").ok();
        Ok(Self {
            fwimage,
            signature,
            fwversion,
        })
    }
}

/// Zero-copy borrowed slices extracted from Hopper/Blackwell `fmc-*.bin` (ELF32).
#[derive(Debug, Clone, Copy)]
pub struct FmcFirmwareSlices<'a> {
    pub hash: &'a [u8],
    pub signature: &'a [u8],
    pub publickey: &'a [u8],
    pub image: &'a [u8],
}

impl<'a> FmcFirmwareSlices<'a> {
    /// Parses `fmc-*.bin` zero-copy.
    pub fn parse(elf: &'a [u8]) -> Result<Self> {
        Ok(Self {
            hash: find_elf_section(elf, "hash")?,
            signature: find_elf_section(elf, "signature")?,
            publickey: find_elf_section(elf, "publickey")?,
            image: find_elf_section(elf, "image")?,
        })
    }
}

/// Zero-copy parsed Hopper/Blackwell `bootloader-*.bin` (`nvfw_bin_hdr_v1` + `RM_RISCV_UCODE_DESC`).
#[derive(Debug, Clone, Copy)]
pub struct NvFwBootloader<'a> {
    pub desc_version: u32,
    pub manifest_offset: u32,
    pub manifest_size: u32,
    pub monitor_code_offset: u32,
    pub monitor_code_size: u32,
    pub monitor_data_offset: u32,
    pub monitor_data_size: u32,
    /// Raw FMC payload blob starting at `nvfw_bin_hdr_v1.data_offset`.
    pub data: &'a [u8],
}

impl<'a> NvFwBootloader<'a> {
    /// Parses `bootloader-*.bin` (`nvfw_bin_hdr_v1` + `RM_RISCV_UCODE_DESC`) without copying.
    pub fn parse(bytes: &'a [u8]) -> Result<Self> {
        if bytes.len() < 24 {
            return Err(Error::UnexpectedEof);
        }
        let vendor_id = read_u32_at(bytes, 0)?;
        let hdr_ver = read_u32_at(bytes, 4)?;
        if vendor_id != 0x10DE || hdr_ver != 1 {
            return Err(Error::InvalidEncoding);
        }
        let header_offset = read_u32_at(bytes, 12)? as usize;
        let data_offset = read_u32_at(bytes, 16)? as usize;
        let data_size = read_u32_at(bytes, 20)? as usize;

        let desc = slice_checked(bytes, header_offset, 64)?;
        let desc_version = read_u32_at(desc, 0)?;
        // RM_RISCV_UCODE_DESC (v3/v5, matching `rmRiscvUcode.h`):
        // +0x20: manifestOffset, +0x24: manifestSize
        // +0x28: monitorDataOffset, +0x2C: monitorDataSize
        // +0x30: monitorCodeOffset, +0x34: monitorCodeSize
        let manifest_offset = read_u32_at(desc, 0x20)?;
        let manifest_size = read_u32_at(desc, 0x24)?;
        let monitor_data_offset = read_u32_at(desc, 0x28)?;
        let monitor_data_size = read_u32_at(desc, 0x2C)?;
        let monitor_code_offset = read_u32_at(desc, 0x30)?;
        let monitor_code_size = read_u32_at(desc, 0x34)?;

        let data = slice_checked(bytes, data_offset, data_size)?;
        Ok(Self {
            desc_version,
            manifest_offset,
            manifest_size,
            monitor_code_offset,
            monitor_code_size,
            monitor_data_offset,
            monitor_data_size,
            data,
        })
    }
}

#[inline]
fn slice_checked(buf: &[u8], offset: usize, len: usize) -> Result<&[u8]> {
    let end = offset.checked_add(len).ok_or(Error::UnexpectedEof)?;
    buf.get(offset..end).ok_or(Error::UnexpectedEof)
}

#[inline]
fn read_u16_at(buf: &[u8], offset: usize) -> Result<u16> {
    let b: [u8; 2] = slice_checked(buf, offset, 2)?
        .try_into()
        .map_err(|_| Error::UnexpectedEof)?;
    Ok(u16::from_le_bytes(b))
}

#[inline]
fn read_u32_at(buf: &[u8], offset: usize) -> Result<u32> {
    let b: [u8; 4] = slice_checked(buf, offset, 4)?
        .try_into()
        .map_err(|_| Error::UnexpectedEof)?;
    Ok(u32::from_le_bytes(b))
}

#[inline]
fn read_u64_at(buf: &[u8], offset: usize) -> Result<u64> {
    let b: [u8; 8] = slice_checked(buf, offset, 8)?
        .try_into()
        .map_err(|_| Error::UnexpectedEof)?;
    Ok(u64::from_le_bytes(b))
}

fn cstr_eq(table: &[u8], offset: usize, target: &str) -> bool {
    let Some(rest) = table.get(offset..) else {
        return false;
    };
    let target_bytes = target.as_bytes();
    let Some(prefix) = rest.get(..target_bytes.len()) else {
        return false;
    };
    prefix == target_bytes && rest.get(target_bytes.len()) == Some(&0)
}
