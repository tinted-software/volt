//! Zero-copy `#![no_std]` NVIDIA GSP WPR2 metadata and LibOS boot argument structs.
//!
//! Covers the Hopper/Blackwell (`GB20x` / RTX 5050) and Turing/Ampere/Ada WPR2
//! (`GspFwWprMeta`) and LibOS memory region (`LibosMemoryRegionInitArgument`) layouts.

use volt_core::{ByteView, ByteWriter, Error, Result};

/// `GspFwWprMeta` magic constant (`0xDC3AAE21371A60B3`).
pub const GSP_FW_WPR_META_MAGIC: u64 = 0xDC3A_AE21_371A_60B3;

/// `GspFwWprMeta` revision (`1` for Turing through Blackwell).
pub const GSP_FW_WPR_META_REV_1: u64 = 1;
/// Alias kept for callers selecting Hopper/Blackwell WPR2 metadata.
pub const GSP_FW_WPR_META_REV_2: u64 = 1;

/// Value written by GSP FMC/Booter to `verified` once WPR2 is locked.
pub const GSP_FW_WPR_META_VERIFIED: u64 = 0xA0A0_A0A0_A0A0_A0A0;

/// Default WPR2 alignment (128 KiB).
pub const WPR2_ALIGN: u64 = 0x2_0000;
/// Default FRTS (Firmware Runtime Security) region size (1 MiB).
pub const FRTS_SIZE: u64 = 0x10_0000;
/// Default GSP-RM firmware heap size (128 MiB).
pub const GSP_FW_HEAP_SIZE: u64 = 0x0800_0000;

/// GB20x VGA workspace reservation at top of FB (`VGA_WORKSPACE_SIZE`, 128 KiB).
pub const GB20X_VGA_WORKSPACE_SIZE: u64 = 0x2_0000;
/// GB20x R620 PMU reserved memory (`kpmuReservedMemorySizeGet`: 9 MiB backing store, 128 KiB aligned).
/// In R620, PMU non-WPR surfaces (16.25 MiB) + misc (4 KiB) moved into `non_wpr_heap_size`.
pub const GB20X_PMU_RESERVED_SIZE_R620: u32 = 0x90_0000;
/// GB20x R620 non-WPR heap size (`kgspGetNonWprHeapSize_IMPL`:
/// `align_up(3 MiB + 16.25 MiB + 4 KiB, 64 KiB) = 0x135_0000`).
pub const GB20X_NON_WPR_HEAP_SIZE_R620: u64 = 0x135_0000;
/// GB20x R620 FRTS end offset from end of FB (`kfspPrepareBootCommands_GH100`:
/// `align_up(VGA 0x2_0000 + extra 0 + PMU 0x90_0000, 128 KiB) = 0x92_0000`).
pub const GB20X_FRTS_VIDMEM_OFFSET_R620: u64 = 0x92_0000;

/// Exact 256-byte `GspFwWprMeta` matching `gsp_fw_wpr_meta.h`.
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
    pub gsp_fw_rsvd_start: u64,
    pub non_wpr_heap_offset: u64,
    pub non_wpr_heap_size: u64,
    pub gsp_fw_wpr_start: u64,
    pub gsp_fw_heap_offset: u64,
    pub gsp_fw_heap_size: u64,
    pub gsp_fw_offset: u64,
    pub boot_bin_offset: u64,
    pub frts_offset: u64,
    pub frts_size: u64,
    pub gsp_fw_wpr_end: u64,
    pub fb_size: u64,
    pub vga_workspace_offset: u64,
    pub vga_workspace_size: u64,
    pub boot_count: u64,
    pub partition_rpc_addr: u64,
    pub partition_rpc_request_offset: u16,
    pub partition_rpc_reply_offset: u16,
    pub elf_code_offset: u32,
    pub elf_data_offset: u32,
    pub elf_code_size: u32,
    pub elf_data_size: u32,
    pub ls_ucode_version: u32,
    pub gsp_fw_heap_vf_partition_count: u8,
    pub flags: u8,
    pub paging_config: u16,
    pub pmu_reserved_size: u32,
    pub verified: u64,
}

const _: () = assert!(core::mem::size_of::<GspFwWprMeta>() == 256);

impl GspFwWprMeta {
    /// Exact wire size in bytes (`256`, matching `gsp_fw_wpr_meta.h`).
    pub const SIZE: usize = 256;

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
        let gsp_fw_wpr_start = align_down(
            gsp_fw_heap_offset
                .checked_sub(WPR2_ALIGN)
                .ok_or(Error::OutOfMemory)?,
            WPR2_ALIGN,
        );
        let gsp_fw_wpr_end = align_down(vga_workspace_offset, WPR2_ALIGN);
        let non_wpr_heap_offset = align_down(
            gsp_fw_wpr_start
                .checked_sub(non_wpr_heap_size)
                .ok_or(Error::OutOfMemory)?,
            WPR2_ALIGN,
        );
        let gsp_fw_rsvd_start = non_wpr_heap_offset;

        Ok(Self {
            magic: GSP_FW_WPR_META_MAGIC,
            revision,
            size_of_radix3_elf: elf_size,
            size_of_bootloader: bootloader_size,
            gsp_fw_rsvd_start,
            non_wpr_heap_offset,
            non_wpr_heap_size,
            gsp_fw_wpr_start,
            gsp_fw_heap_offset,
            gsp_fw_heap_size: GSP_FW_HEAP_SIZE,
            gsp_fw_offset,
            boot_bin_offset,
            frts_offset,
            frts_size: FRTS_SIZE,
            gsp_fw_wpr_end,
            fb_size,
            vga_workspace_offset,
            vga_workspace_size,
            ..Default::default()
        })
    }

    /// Constructs a Hopper/Blackwell `GspFwWprMeta` matching `kgspInitWprMeta_GH100`.
    ///
    /// On Hopper/Blackwell, ACR computes the FB offsets itself during WPR2 setup, so only
    /// sizes, sysmem DMA addresses, magic, and revision are populated by the host.
    #[allow(clippy::too_many_arguments)]
    pub const fn new_hopper_blackwell(
        elf_size: u64,
        bootloader_size: u64,
        radix3_dma: u64,
        bootloader_dma: u64,
        code_off: u64,
        data_off: u64,
        manifest_off: u64,
        sig_dma: u64,
        sig_size: u64,
        fb_size: u64,
    ) -> Self {
        // Stock R620 `_kgspCalculateFwHeapSize` bare-metal formula for GB20x (LibOS3):
        //   OsCarveout(7 MiB) + fwHeapParamBaseSize(18 MiB) + align1MiB(96 KiB * memGB)
        //   + align1MiB(client 48 KiB * 2048ch = 96 MiB) + ucodeReclaim(55 MiB),
        // clamped to [37 MiB, 265 MiB] (`GSP_FW_HEAP_SIZE_OVERRIDE_LIBOS3_BAREMETAL_{MIN,MAX}_MB`).
        let mem_gb = fb_size.div_ceil(1 << 30);
        let per_gb = (96 * 1024 * mem_gb).div_ceil(1 << 20) << 20;
        let mut heap_size = (7 << 20) + (18 << 20) + per_gb + (96 << 20) + (55 << 20);
        if heap_size < (37 << 20) {
            heap_size = 37 << 20;
        }
        if heap_size > (265 << 20) {
            heap_size = 265 << 20;
        }
        Self {
            magic: GSP_FW_WPR_META_MAGIC,
            revision: GSP_FW_WPR_META_REV_1,
            sysmem_addr_of_radix3_elf: radix3_dma,
            size_of_radix3_elf: elf_size,
            sysmem_addr_of_bootloader: bootloader_dma,
            size_of_bootloader: bootloader_size,
            bootloader_code_offset: code_off,
            bootloader_data_offset: data_off,
            bootloader_manifest_offset: manifest_off,
            sysmem_addr_of_signature: sig_dma,
            size_of_signature: sig_size,
            gsp_fw_rsvd_start: 0,
            non_wpr_heap_offset: 0,
            non_wpr_heap_size: GB20X_NON_WPR_HEAP_SIZE_R620,
            gsp_fw_wpr_start: 0,
            gsp_fw_heap_offset: 0,
            gsp_fw_heap_size: heap_size,
            gsp_fw_offset: 0,
            boot_bin_offset: 0,
            frts_offset: 0,
            frts_size: FRTS_SIZE,
            gsp_fw_wpr_end: 0,
            fb_size,
            vga_workspace_offset: 0,
            vga_workspace_size: GB20X_VGA_WORKSPACE_SIZE,
            boot_count: 0,
            partition_rpc_addr: 0,
            partition_rpc_request_offset: 0,
            partition_rpc_reply_offset: 0,
            elf_code_offset: 0,
            elf_data_offset: 0,
            elf_code_size: 0,
            elf_data_size: 0,
            ls_ucode_version: 0,
            gsp_fw_heap_vf_partition_count: 0,
            flags: 0,
            paging_config: 0,
            pmu_reserved_size: GB20X_PMU_RESERVED_SIZE_R620,
            verified: 0,
        }
    }

    pub fn encode(&self, writer: &mut ByteWriter<'_>) -> Result<()> {
        if writer.remaining() < Self::SIZE {
            return Err(Error::BufferTooSmall);
        }
        // SAFETY: `GspFwWprMeta` is `#[repr(C)]`, 256 bytes, with no uninitialized padding.
        let bytes =
            unsafe { core::slice::from_raw_parts((self as *const Self).cast::<u8>(), Self::SIZE) };
        writer.write_bytes(bytes)
    }

    pub fn decode(view: &mut ByteView<'_>) -> Result<Self> {
        let slice = view.read_bytes(Self::SIZE)?;
        let mut out = Self::default();
        // SAFETY: `GspFwWprMeta` is `#[repr(C)]`, 256 bytes, plain integer fields.
        let dst = unsafe {
            core::slice::from_raw_parts_mut((&mut out as *mut Self).cast::<u8>(), Self::SIZE)
        };
        dst.copy_from_slice(slice);
        if out.magic != GSP_FW_WPR_META_MAGIC {
            return Err(Error::InvalidEncoding);
        }
        Ok(out)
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

/// 32-byte LibOS boot memory region descriptor (`LibosMemoryRegionInitArgument`, matching `libos_init_args.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct LibosMemoryRegionInitArgument {
    /// 8-byte ASCII identifier (big-endian packed, e.g., `"LOGINIT\0"`, `"RMARGS\0\0"`).
    pub id8: u64,
    /// Physical or DMA address of the buffer (or radix-3 page directory).
    pub pa: u64,
    /// Size of the region in bytes.
    pub size: u64,
    pub kind: u8,
    pub loc: u8,
    pub _pad: [u8; 6],
}

const _: () = assert!(core::mem::size_of::<LibosMemoryRegionInitArgument>() == 32);

impl LibosMemoryRegionInitArgument {
    pub const SIZE: usize = 32;

    /// Packs a NUL-terminated ASCII tag (up to 8 bytes) into `id8`, matching NVIDIA's
    /// `_kgspGenerateInitArgId` (big-endian shift stopping at the first `0` byte, so
    /// `"RMARGS"` encodes as `0x0000_524D_4152_4753`, right-aligned).
    #[inline]
    pub const fn tag(bytes: [u8; 8]) -> u64 {
        let mut id = 0u64;
        let mut rem: &[u8] = &bytes;
        while let Some((&b, rest)) = rem.split_first() {
            if b == 0 {
                break;
            }
            id = (id << 8) | (b as u64);
            rem = rest;
        }
        id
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
        }
    }

    pub fn encode(&self, writer: &mut ByteWriter<'_>) -> Result<()> {
        writer.write_u64_le(self.id8)?;
        writer.write_u64_le(self.pa)?;
        writer.write_u64_le(self.size)?;
        writer.write_bytes(&[self.kind, self.loc])?;
        writer.write_bytes(&self._pad)
    }

    pub fn decode(view: &mut ByteView<'_>) -> Result<Self> {
        let id8 = view.read_u64_le()?;
        let pa = view.read_u64_le()?;
        let size = view.read_u64_le()?;
        let kind = view.read_u8()?;
        let loc = view.read_u8()?;
        let mut _pad = [0u8; 6];
        _pad.copy_from_slice(view.read_bytes(6)?);
        Ok(Self {
            id8,
            pa,
            size,
            kind,
            loc,
            _pad,
        })
    }
}

/// `GspArgumentsCached` magic constant (`"GSP "` = `0x2050_5347`).
pub const GSP_ARGUMENTS_MAGIC: u32 = 0x2050_5347;

/// Queue initialization arguments embedded in `GspArgumentsCached` (`MESSAGE_QUEUE_INIT_ARGUMENTS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct GspMsgQueueInitArgs {
    pub flags: u64,
    pub shared_mem_phys_addr: u64,
    pub cmd_queue_offset: u64,
    pub stat_queue_offset: u64,
    pub queue_element_hdr_size: u32,
    pub queue_element_size_min: u32,
    pub queue_element_size_max: u32,
    pub queue_header_align: u32,
    pub queue_element_align: u32,
    pub page_table_entry_count: u32,
    pub reserved: [u8; 8],
}

impl GspMsgQueueInitArgs {
    pub const SIZE: usize = 64;

    /// Constructs standard 64-page `cmdq` (256 KiB) + 128-page `statq` (512 KiB)
    /// (+ 1 page-table page = 193 pages) queue init arguments matching `message_queue_cpu.c`.
    pub const fn new_standard(shared_mem_phys_addr: u64, cmd_pages: u32, stat_pages: u32) -> Self {
        let cmd_off = 4096u64;
        let stat_off = cmd_off + (cmd_pages as u64) * 4096;
        Self {
            flags: 0,
            shared_mem_phys_addr,
            cmd_queue_offset: cmd_off,
            stat_queue_offset: stat_off,
            queue_element_hdr_size: 24, // GSP_MSG_QUEUE_ELEMENT_SIZE_NO_ENCRYPTION
            queue_element_size_min: 4096,
            queue_element_size_max: 16 * 4096,
            queue_header_align: 4,   // log2(16)
            queue_element_align: 12, // log2(4096)
            page_table_entry_count: 1 + cmd_pages + stat_pages,
            reserved: [0; 8],
        }
    }

    pub fn encode(&self, writer: &mut ByteWriter<'_>) -> Result<()> {
        writer.write_u64_le(self.flags)?;
        writer.write_u64_le(self.shared_mem_phys_addr)?;
        writer.write_u64_le(self.cmd_queue_offset)?;
        writer.write_u64_le(self.stat_queue_offset)?;
        writer.write_u32_le(self.queue_element_hdr_size)?;
        writer.write_u32_le(self.queue_element_size_min)?;
        writer.write_u32_le(self.queue_element_size_max)?;
        writer.write_u32_le(self.queue_header_align)?;
        writer.write_u32_le(self.queue_element_align)?;
        writer.write_u32_le(self.page_table_entry_count)?;
        writer.write_bytes(&self.reserved)
    }

    pub fn decode(view: &mut ByteView<'_>) -> Result<Self> {
        let flags = view.read_u64_le()?;
        let shared_mem_phys_addr = view.read_u64_le()?;
        let cmd_queue_offset = view.read_u64_le()?;
        let stat_queue_offset = view.read_u64_le()?;
        let queue_element_hdr_size = view.read_u32_le()?;
        let queue_element_size_min = view.read_u32_le()?;
        let queue_element_size_max = view.read_u32_le()?;
        let queue_header_align = view.read_u32_le()?;
        let queue_element_align = view.read_u32_le()?;
        let page_table_entry_count = view.read_u32_le()?;
        let mut reserved = [0u8; 8];
        reserved.copy_from_slice(view.read_bytes(8)?);
        Ok(Self {
            flags,
            shared_mem_phys_addr,
            cmd_queue_offset,
            stat_queue_offset,
            queue_element_hdr_size,
            queue_element_size_min,
            queue_element_size_max,
            queue_header_align,
            queue_element_align,
            page_table_entry_count,
            reserved,
        })
    }
}

/// NVIDIA MSGQ v2.0 backing-store TX header (`msgqTxHeader`, matching `msgq_priv.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct MsgqTxHeaderV2 {
    pub version_major: u16,
    pub version_minor: u16,
    pub size: u32,
    pub msg_size: u32,
    pub msg_count: u32,
    pub entry_off: u32,
    pub reserved: [u32; 3],
}

const _: () = assert!(core::mem::size_of::<MsgqTxHeaderV2>() == 32);

impl MsgqTxHeaderV2 {
    pub const SIZE: usize = 32;
    pub const VERSION_MAJOR: u16 = 2;
    pub const VERSION_MINOR: u16 = 0;

    pub const fn new(queue_bytes: u32, msg_size: u32, entry_off: u32) -> Self {
        Self {
            version_major: Self::VERSION_MAJOR,
            version_minor: Self::VERSION_MINOR,
            size: queue_bytes,
            msg_size,
            msg_count: (queue_bytes - entry_off) / msg_size,
            entry_off,
            reserved: [0; 3],
        }
    }

    pub fn encode(&self, writer: &mut ByteWriter<'_>) -> Result<()> {
        writer.write_bytes(&self.version_major.to_le_bytes())?;
        writer.write_bytes(&self.version_minor.to_le_bytes())?;
        writer.write_u32_le(self.size)?;
        writer.write_u32_le(self.msg_size)?;
        writer.write_u32_le(self.msg_count)?;
        writer.write_u32_le(self.entry_off)?;
        for w in self.reserved {
            writer.write_u32_le(w)?;
        }
        Ok(())
    }

    pub fn decode(view: &mut ByteView<'_>) -> Result<Self> {
        let version_major = view.read_u16_le()?;
        let version_minor = view.read_u16_le()?;
        let size = view.read_u32_le()?;
        let msg_size = view.read_u32_le()?;
        let msg_count = view.read_u32_le()?;
        let entry_off = view.read_u32_le()?;
        let reserved = [
            view.read_u32_le()?,
            view.read_u32_le()?,
            view.read_u32_le()?,
        ];
        Ok(Self {
            version_major,
            version_minor,
            size,
            msg_size,
            msg_count,
            entry_off,
            reserved,
        })
    }
}

/// Top-level boot argument block passed to GSP-RM (`GSP_ARGUMENTS_CACHED`, matching `gsp_init_args.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct GspArgumentsCached {
    pub magic: u32,
    pub size: u16,
    pub reserved: [u8; 2],
    pub flags: u64,
    pub message_queue_init_arguments: GspMsgQueueInitArgs,
    pub sr_init_arguments: [u8; 16],
    pub reserved2: [u8; 4],
    pub gpu_instance: u32,
    pub profiler_pa: u64,
    pub profiler_size: u64,
    pub sysmem_heap_pa: u64,
    pub sysmem_heap_size: u64,
    pub rm_state_monitor_pa: u64,
    pub rm_state_monitor_size: u64,
    pub bindata_radix3: u64,
    pub bindata_size: u64,
    pub vbios_override_pa: u64,
    pub vbios_override_size: u64,
    pub ctxsw_dump_radix3: u64,
    pub ctxsw_dump_size: u64,
}

const _: () = assert!(core::mem::size_of::<GspArgumentsCached>() == 200);

impl GspArgumentsCached {
    pub const SIZE: usize = 200;

    pub const fn new(mq_args: GspMsgQueueInitArgs) -> Self {
        Self {
            magic: GSP_ARGUMENTS_MAGIC,
            size: Self::SIZE as u16,
            reserved: [0; 2],
            flags: 0x02, // GSP_ARGUMENTS_FLAG_STACK_IN_DMEM
            message_queue_init_arguments: mq_args,
            sr_init_arguments: [0; 16],
            reserved2: [0; 4],
            gpu_instance: 0,
            profiler_pa: 0,
            profiler_size: 0,
            sysmem_heap_pa: 0,
            sysmem_heap_size: 0,
            rm_state_monitor_pa: 0,
            rm_state_monitor_size: 0,
            bindata_radix3: 0,
            bindata_size: 0,
            vbios_override_pa: 0,
            vbios_override_size: 0,
            ctxsw_dump_radix3: 0,
            ctxsw_dump_size: 0,
        }
    }

    pub fn encode(&self, writer: &mut ByteWriter<'_>) -> Result<()> {
        writer.write_u32_le(self.magic)?;
        writer.write_bytes(&self.size.to_le_bytes())?;
        writer.write_bytes(&self.reserved)?;
        writer.write_u64_le(self.flags)?;
        self.message_queue_init_arguments.encode(writer)?;
        writer.write_bytes(&self.sr_init_arguments)?;
        writer.write_bytes(&self.reserved2)?;
        writer.write_u32_le(self.gpu_instance)?;
        for v in [
            self.profiler_pa,
            self.profiler_size,
            self.sysmem_heap_pa,
            self.sysmem_heap_size,
            self.rm_state_monitor_pa,
            self.rm_state_monitor_size,
            self.bindata_radix3,
            self.bindata_size,
            self.vbios_override_pa,
            self.vbios_override_size,
            self.ctxsw_dump_radix3,
            self.ctxsw_dump_size,
        ] {
            writer.write_u64_le(v)?;
        }
        Ok(())
    }

    pub fn decode(view: &mut ByteView<'_>) -> Result<Self> {
        let magic = view.read_u32_le()?;
        if magic != GSP_ARGUMENTS_MAGIC {
            return Err(Error::InvalidEncoding);
        }
        let size = view.read_u16_le()?;
        let mut reserved = [0u8; 2];
        reserved.copy_from_slice(view.read_bytes(2)?);
        let flags = view.read_u64_le()?;
        let message_queue_init_arguments = GspMsgQueueInitArgs::decode(view)?;
        let mut sr_init_arguments = [0u8; 16];
        sr_init_arguments.copy_from_slice(view.read_bytes(16)?);
        let mut reserved2 = [0u8; 4];
        reserved2.copy_from_slice(view.read_bytes(4)?);
        let gpu_instance = view.read_u32_le()?;
        Ok(Self {
            magic,
            size,
            reserved,
            flags,
            message_queue_init_arguments,
            sr_init_arguments,
            reserved2,
            gpu_instance,
            profiler_pa: view.read_u64_le()?,
            profiler_size: view.read_u64_le()?,
            sysmem_heap_pa: view.read_u64_le()?,
            sysmem_heap_size: view.read_u64_le()?,
            rm_state_monitor_pa: view.read_u64_le()?,
            rm_state_monitor_size: view.read_u64_le()?,
            bindata_radix3: view.read_u64_le()?,
            bindata_size: view.read_u64_le()?,
            vbios_override_pa: view.read_u64_le()?,
            vbios_override_size: view.read_u64_le()?,
            ctxsw_dump_radix3: view.read_u64_le()?,
            ctxsw_dump_size: view.read_u64_le()?,
        })
    }
}

/// Populates page 0 of a contiguous shared command/status queue DMA buffer with its
/// flat 4 KiB page table (`page_count` 64-bit little-endian DMA addresses).
pub fn init_shared_queue_page_table(
    shared_buf: &mut [u8],
    shared_dma_base: u64,
    page_count: usize,
) -> Result<()> {
    if page_count == 0 || page_count > 512 || shared_buf.len() < page_count * 4096 {
        return Err(Error::BufferTooSmall);
    }
    shared_buf
        .get_mut(..4096)
        .ok_or(Error::BufferTooSmall)?
        .fill(0);
    for i in 0..page_count {
        let addr = shared_dma_base + (i as u64) * 4096;
        let off = i * 8;
        shared_buf
            .get_mut(off..off + 8)
            .ok_or(Error::BufferTooSmall)?
            .copy_from_slice(&addr.to_le_bytes());
    }
    Ok(())
}

#[inline]
const fn align_down(val: u64, align: u64) -> u64 {
    val & !(align - 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blackwell_8gib_wpr2_layout_and_roundtrip() -> Result<()> {
        let fb_8gib = 8u64 * 1024 * 1024 * 1024;
        let elf_size = 48 * 1024 * 1024;
        let booter_size = 256 * 1024;

        let meta =
            GspFwWprMeta::compute_layout(fb_8gib, elf_size, booter_size, GSP_FW_WPR_META_REV_2)?;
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
        meta.encode(&mut w)?;
        assert_eq!(w.written(), GspFwWprMeta::SIZE);

        let decoded = GspFwWprMeta::decode(&mut ByteView::new(&buf))?;
        assert_eq!(decoded, meta);
        Ok(())
    }

    #[test]
    fn libos_region_and_args_roundtrip() -> Result<()> {
        let region = LibosMemoryRegionInitArgument::new(
            *b"LOGINIT\0",
            0x1_0000_0000,
            0x1_0000,
            LibosRegionKind::Contiguous,
            LibosRegionLoc::Sysmem,
        );
        let mut buf = [0u8; LibosMemoryRegionInitArgument::SIZE];
        region.encode(&mut ByteWriter::new(&mut buf))?;
        assert_eq!(
            LibosMemoryRegionInitArgument::decode(&mut ByteView::new(&buf))?,
            region
        );

        let args =
            GspArgumentsCached::new(GspMsgQueueInitArgs::new_standard(0x2_0000_0000, 64, 128));
        let mut abuf = [0u8; GspArgumentsCached::SIZE];
        args.encode(&mut ByteWriter::new(&mut abuf))?;
        assert_eq!(GspArgumentsCached::decode(&mut ByteView::new(&abuf))?, args);
        Ok(())
    }
}
