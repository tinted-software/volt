//! Zero-copy `#![no_std]` NVIDIA GSP WPR2 metadata and LibOS boot argument structs.
//!
//! Covers the Hopper/Blackwell (`GB20x` / RTX 5050) and Turing/Ampere/Ada WPR2
//! (`GspFwWprMeta`) and LibOS memory region (`LibosMemoryRegionInitArgument`) layouts.

use volt_core::{ByteView, ByteWriter, Error, Result};

/// `GspFwWprMeta` magic constant (`0xDC3AAE21371A60B3`).
pub const GSP_FW_WPR_META_MAGIC: u64 = 0xDC3A_AE21_371A_60B3;

/// `GspFwWprMeta` revision 1 (Turing/Ampere/Ada).
pub const GSP_FW_WPR_META_REV_1: u64 = 1;
/// `GspFwWprMeta` revision 2 (Hopper/Blackwell).
pub const GSP_FW_WPR_META_REV_2: u64 = 2;

/// Default WPR2 alignment (128 KiB).
pub const WPR2_ALIGN: u64 = 0x2_0000;
/// Default FRTS (Firmware Runtime Security) region size (1 MiB).
pub const FRTS_SIZE: u64 = 0x10_0000;
/// Default GSP-RM firmware heap size (128 MiB).
pub const GSP_FW_HEAP_SIZE: u64 = 0x0800_0000;

/// Metadata structure passed to the GSP booter describing the WPR2 VRAM layout
/// and sysmem radix-3 ELF / bootloader DMA addresses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct GspFwWprMeta {
    pub magic: u64,
    pub revision: u64,
    pub sysmem_addr_of_radix3_elf: u64,
    pub size_of_radix3_elf: u64,
    pub sysmem_addr_of_bootloader: u64,
    pub size_of_bootloader: u64,
    pub bootloader_code_offset: u64,
    pub bootloader_data_offset: u64,
    pub bootloader_manifest_offset: u64,
    pub sysmem_addr_of_signature: u64,
    pub size_of_signature: u64,
    pub gsp_firmware_offset: u64,
    pub partition_rpc_addr: u64,
    pub partition_rpc_request_offset: u16,
    pub partition_rpc_reply_offset: u16,
    pub verified: u32,
    pub fb_size: u64,
    pub vga_workspace_offset: u64,
    pub vga_workspace_size: u64,
    pub boot_count: u64,
    pub frts_offset: u64,
    pub frts_size: u64,
    pub gsp_fw_wpr_start: u64,
    pub gsp_fw_heap_offset: u64,
    pub gsp_fw_heap_size: u64,
    pub gsp_fw_offset: u64,
    pub boot_bin_offset: u64,
    pub gsp_fw_wpr_end: u64,
    pub non_wpr_heap_offset: u64,
    pub non_wpr_heap_size: u64,
}

impl GspFwWprMeta {
    /// Serialized wire size in bytes (27 `u64`s + 2 `u16`s + 1 `u32` = 224).
    pub const SIZE: usize = 27 * 8 + 2 * 2 + 4;

    /// Computes a standard top-of-VRAM WPR2 layout for a GPU with `fb_size` bytes of VRAM
    /// and a GSP firmware ELF image of `elf_size` bytes.
    pub fn compute_layout(
        fb_size: u64,
        elf_size: u64,
        bootloader_size: u64,
        revision: u64,
    ) -> Result<Self> {
        let vga_workspace_size = 0x2_0000u64;
        let non_wpr_heap_size = 0x10_0000u64;

        let vga_workspace_offset = align_down(
            fb_size
                .checked_sub(vga_workspace_size)
                .ok_or(Error::OutOfMemory)?,
            WPR2_ALIGN,
        );
        let frts_offset = align_down(
            vga_workspace_offset
                .checked_sub(FRTS_SIZE)
                .ok_or(Error::OutOfMemory)?,
            WPR2_ALIGN,
        );
        let boot_bin_offset = align_down(
            frts_offset
                .checked_sub(bootloader_size)
                .ok_or(Error::OutOfMemory)?,
            WPR2_ALIGN,
        );
        let gsp_fw_offset = align_down(
            boot_bin_offset
                .checked_sub(elf_size)
                .ok_or(Error::OutOfMemory)?,
            WPR2_ALIGN,
        );
        let gsp_fw_heap_offset = align_down(
            gsp_fw_offset
                .checked_sub(GSP_FW_HEAP_SIZE)
                .ok_or(Error::OutOfMemory)?,
            WPR2_ALIGN,
        );
        let gsp_fw_wpr_start = gsp_fw_heap_offset;
        let gsp_fw_wpr_end = align_down(vga_workspace_offset, WPR2_ALIGN);
        let non_wpr_heap_offset = align_down(
            gsp_fw_wpr_start
                .checked_sub(non_wpr_heap_size)
                .ok_or(Error::OutOfMemory)?,
            WPR2_ALIGN,
        );

        Ok(Self {
            magic: GSP_FW_WPR_META_MAGIC,
            revision,
            size_of_radix3_elf: elf_size,
            size_of_bootloader: bootloader_size,
            fb_size,
            vga_workspace_offset,
            vga_workspace_size,
            frts_offset,
            frts_size: FRTS_SIZE,
            gsp_fw_wpr_start,
            gsp_fw_heap_offset,
            gsp_fw_heap_size: GSP_FW_HEAP_SIZE,
            gsp_fw_offset,
            boot_bin_offset,
            gsp_fw_wpr_end,
            non_wpr_heap_offset,
            non_wpr_heap_size,
            ..Default::default()
        })
    }

    pub fn encode(&self, writer: &mut ByteWriter<'_>) -> Result<()> {
        writer.write_u64_le(self.magic)?;
        writer.write_u64_le(self.revision)?;
        writer.write_u64_le(self.sysmem_addr_of_radix3_elf)?;
        writer.write_u64_le(self.size_of_radix3_elf)?;
        writer.write_u64_le(self.sysmem_addr_of_bootloader)?;
        writer.write_u64_le(self.size_of_bootloader)?;
        writer.write_u64_le(self.bootloader_code_offset)?;
        writer.write_u64_le(self.bootloader_data_offset)?;
        writer.write_u64_le(self.bootloader_manifest_offset)?;
        writer.write_u64_le(self.sysmem_addr_of_signature)?;
        writer.write_u64_le(self.size_of_signature)?;
        writer.write_u64_le(self.gsp_firmware_offset)?;
        writer.write_u64_le(self.partition_rpc_addr)?;
        writer.write_bytes(&self.partition_rpc_request_offset.to_le_bytes())?;
        writer.write_bytes(&self.partition_rpc_reply_offset.to_le_bytes())?;
        writer.write_u32_le(self.verified)?;
        writer.write_u64_le(self.fb_size)?;
        writer.write_u64_le(self.vga_workspace_offset)?;
        writer.write_u64_le(self.vga_workspace_size)?;
        writer.write_u64_le(self.boot_count)?;
        writer.write_u64_le(self.frts_offset)?;
        writer.write_u64_le(self.frts_size)?;
        writer.write_u64_le(self.gsp_fw_wpr_start)?;
        writer.write_u64_le(self.gsp_fw_heap_offset)?;
        writer.write_u64_le(self.gsp_fw_heap_size)?;
        writer.write_u64_le(self.gsp_fw_offset)?;
        writer.write_u64_le(self.boot_bin_offset)?;
        writer.write_u64_le(self.gsp_fw_wpr_end)?;
        writer.write_u64_le(self.non_wpr_heap_offset)?;
        writer.write_u64_le(self.non_wpr_heap_size)
    }

    pub fn decode(view: &mut ByteView<'_>) -> Result<Self> {
        let magic = view.read_u64_le()?;
        if magic != GSP_FW_WPR_META_MAGIC {
            return Err(Error::InvalidEncoding);
        }
        Ok(Self {
            magic,
            revision: view.read_u64_le()?,
            sysmem_addr_of_radix3_elf: view.read_u64_le()?,
            size_of_radix3_elf: view.read_u64_le()?,
            sysmem_addr_of_bootloader: view.read_u64_le()?,
            size_of_bootloader: view.read_u64_le()?,
            bootloader_code_offset: view.read_u64_le()?,
            bootloader_data_offset: view.read_u64_le()?,
            bootloader_manifest_offset: view.read_u64_le()?,
            sysmem_addr_of_signature: view.read_u64_le()?,
            size_of_signature: view.read_u64_le()?,
            gsp_firmware_offset: view.read_u64_le()?,
            partition_rpc_addr: view.read_u64_le()?,
            partition_rpc_request_offset: view.read_u16_le()?,
            partition_rpc_reply_offset: view.read_u16_le()?,
            verified: view.read_u32_le()?,
            fb_size: view.read_u64_le()?,
            vga_workspace_offset: view.read_u64_le()?,
            vga_workspace_size: view.read_u64_le()?,
            boot_count: view.read_u64_le()?,
            frts_offset: view.read_u64_le()?,
            frts_size: view.read_u64_le()?,
            gsp_fw_wpr_start: view.read_u64_le()?,
            gsp_fw_heap_offset: view.read_u64_le()?,
            gsp_fw_heap_size: view.read_u64_le()?,
            gsp_fw_offset: view.read_u64_le()?,
            boot_bin_offset: view.read_u64_le()?,
            gsp_fw_wpr_end: view.read_u64_le()?,
            non_wpr_heap_offset: view.read_u64_le()?,
            non_wpr_heap_size: view.read_u64_le()?,
        })
    }
}

/// Memory layout kind for `LibosMemoryRegionInitArgument`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum LibosRegionKind {
    None = 0,
    Contiguous = 1,
    Radix3 = 2,
}

/// Memory location for `LibosMemoryRegionInitArgument`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum LibosRegionLoc {
    None = 0,
    Sysmem = 1,
    Fbmem = 2,
}

/// 40-byte LibOS boot memory region descriptor (`LibosMemoryRegionInitArgument`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct LibosMemoryRegionInitArgument {
    /// 8-byte ASCII identifier (big-endian packed, e.g., `"LOGINIT\0"`, `"GSP_ARG\0"`).
    pub id8: u64,
    /// Physical or DMA address of the buffer (or radix-3 page directory).
    pub pa: u64,
    /// Size of the region in bytes.
    pub size: u64,
    pub kind: u8,
    pub loc: u8,
    pub _pad: [u8; 6],
    pub _reserved: u64,
}

impl LibosMemoryRegionInitArgument {
    pub const SIZE: usize = 40;

    /// Packs an 8-byte ASCII tag into `id8` (e.g., `b"LOGINIT\0"`).
    #[inline]
    pub const fn tag(bytes: [u8; 8]) -> u64 {
        u64::from_be_bytes(bytes)
    }

    pub const fn new(
        tag: [u8; 8],
        pa: u64,
        size: u64,
        kind: LibosRegionKind,
        loc: LibosRegionLoc,
    ) -> Self {
        Self {
            id8: Self::tag(tag),
            pa,
            size,
            kind: kind as u8,
            loc: loc as u8,
            _pad: [0; 6],
            _reserved: 0,
        }
    }

    pub fn encode(&self, writer: &mut ByteWriter<'_>) -> Result<()> {
        writer.write_u64_le(self.id8)?;
        writer.write_u64_le(self.pa)?;
        writer.write_u64_le(self.size)?;
        writer.write_bytes(&[self.kind, self.loc])?;
        writer.write_bytes(&self._pad)?;
        writer.write_u64_le(self._reserved)
    }

    pub fn decode(view: &mut ByteView<'_>) -> Result<Self> {
        let id8 = view.read_u64_le()?;
        let pa = view.read_u64_le()?;
        let size = view.read_u64_le()?;
        let kind = view.read_u8()?;
        let loc = view.read_u8()?;
        let mut _pad = [0u8; 6];
        _pad.copy_from_slice(view.read_bytes(6)?);
        let _reserved = view.read_u64_le()?;
        Ok(Self {
            id8,
            pa,
            size,
            kind,
            loc,
            _pad,
            _reserved,
        })
    }
}

/// Queue initialization arguments embedded in `GspArgumentsCached`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct GspMsgQueueInitArgs {
    pub shared_mem_phys_addr: u64,
    pub page_table_entry_count: u32,
    pub cmd_queue_offset: u32,
    pub stat_queue_offset: u32,
}

impl GspMsgQueueInitArgs {
    pub const SIZE: usize = 20;

    pub fn encode(&self, writer: &mut ByteWriter<'_>) -> Result<()> {
        writer.write_u64_le(self.shared_mem_phys_addr)?;
        writer.write_u32_le(self.page_table_entry_count)?;
        writer.write_u32_le(self.cmd_queue_offset)?;
        writer.write_u32_le(self.stat_queue_offset)
    }

    pub fn decode(view: &mut ByteView<'_>) -> Result<Self> {
        Ok(Self {
            shared_mem_phys_addr: view.read_u64_le()?,
            page_table_entry_count: view.read_u32_le()?,
            cmd_queue_offset: view.read_u32_le()?,
            stat_queue_offset: view.read_u32_le()?,
        })
    }
}

/// Top-level boot argument block passed to GSP-RM (`GSP_ARGUMENTS_CACHED`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct GspArgumentsCached {
    pub message_queue_init_arguments: GspMsgQueueInitArgs,
    pub b_dmem_stack: u8,
    pub _pad: [u8; 3],
}

impl GspArgumentsCached {
    pub const SIZE: usize = GspMsgQueueInitArgs::SIZE + 4;

    pub fn encode(&self, writer: &mut ByteWriter<'_>) -> Result<()> {
        self.message_queue_init_arguments.encode(writer)?;
        writer.write_bytes(&[self.b_dmem_stack])?;
        writer.write_bytes(&self._pad)
    }

    pub fn decode(view: &mut ByteView<'_>) -> Result<Self> {
        let message_queue_init_arguments = GspMsgQueueInitArgs::decode(view)?;
        let b_dmem_stack = view.read_u8()?;
        let mut _pad = [0u8; 3];
        _pad.copy_from_slice(view.read_bytes(3)?);
        Ok(Self {
            message_queue_init_arguments,
            b_dmem_stack,
            _pad,
        })
    }
}

#[inline]
const fn align_down(val: u64, align: u64) -> u64 {
    val & !(align - 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blackwell_8gib_wpr2_layout_and_roundtrip() {
        let fb_8gib = 8u64 * 1024 * 1024 * 1024;
        let elf_size = 48 * 1024 * 1024;
        let booter_size = 256 * 1024;

        let meta =
            GspFwWprMeta::compute_layout(fb_8gib, elf_size, booter_size, GSP_FW_WPR_META_REV_2)
                .unwrap();
        assert_eq!(meta.magic, GSP_FW_WPR_META_MAGIC);
        assert_eq!(meta.revision, GSP_FW_WPR_META_REV_2);
        assert!(meta.non_wpr_heap_offset < meta.gsp_fw_wpr_start);
        assert!(meta.gsp_fw_wpr_start < meta.gsp_fw_offset);
        assert!(meta.gsp_fw_offset < meta.boot_bin_offset);
        assert!(meta.boot_bin_offset < meta.frts_offset);
        assert!(meta.frts_offset < meta.vga_workspace_offset);
        assert!(meta.gsp_fw_wpr_end <= fb_8gib);

        let mut buf = [0u8; GspFwWprMeta::SIZE];
        let mut w = ByteWriter::new(&mut buf);
        meta.encode(&mut w).unwrap();
        assert_eq!(w.written(), GspFwWprMeta::SIZE);

        let decoded = GspFwWprMeta::decode(&mut ByteView::new(&buf)).unwrap();
        assert_eq!(decoded, meta);
    }

    #[test]
    fn libos_region_and_args_roundtrip() {
        let region = LibosMemoryRegionInitArgument::new(
            *b"LOGINIT\0",
            0x1_0000_0000,
            0x1_0000,
            LibosRegionKind::Contiguous,
            LibosRegionLoc::Sysmem,
        );
        let mut buf = [0u8; LibosMemoryRegionInitArgument::SIZE];
        region.encode(&mut ByteWriter::new(&mut buf)).unwrap();
        assert_eq!(
            LibosMemoryRegionInitArgument::decode(&mut ByteView::new(&buf)).unwrap(),
            region
        );

        let args = GspArgumentsCached {
            message_queue_init_arguments: GspMsgQueueInitArgs {
                shared_mem_phys_addr: 0x2_0000_0000,
                page_table_entry_count: 64,
                cmd_queue_offset: 0,
                stat_queue_offset: 0x4_0000,
            },
            b_dmem_stack: 1,
            _pad: [0; 3],
        };
        let mut abuf = [0u8; GspArgumentsCached::SIZE];
        args.encode(&mut ByteWriter::new(&mut abuf)).unwrap();
        assert_eq!(
            GspArgumentsCached::decode(&mut ByteView::new(&abuf)).unwrap(),
            args
        );
    }
}
