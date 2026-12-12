//! Zero-copy `#![no_std]` Blackwell (`GB20x` / `0xCA6F` + `0xCAB5`) kernel Copy Engine
//! channel parameter encoders and DMA pushbuffer / GPFIFO builders.
//!
//! Matches NVIDIA open-gpu-kernel-modules `620.70.10` (`clca6f.h`, `clc8b5.h`, `clcab5.h`,
//! `channel_utils.c`, `mem_utils.c`) and `nvdriver` (`gpu/kchan.rs`, `gpu/gv100_ce_scrub.rs`).

use volt_core::{Error, Result};

/// RM object classes for GB20x Copy Engine channels.
pub const CLASS_ROOT: u32 = 0x0000;
pub const CLASS_DEVICE: u32 = 0x0080;
pub const CLASS_SUBDEVICE: u32 = 0x2080;
pub const CLASS_VASPACE: u32 = 0x90F1;
/// `BLACKWELL_CHANNEL_GPFIFO_B` (`clca6f.h`).
pub const CLASS_CHANNEL_GB20X: u32 = 0xCA6F;
/// `BLACKWELL_DMA_COPY_B` (`clcab5.h`).
pub const CLASS_COPY_GB20X: u32 = 0xCAB5;

/// RM control IDs used during kernel CE channel setup.
pub const CMD_VASPACE_COPY_SERVER_RESERVED_PDES: u32 = 0x90F1_0106;
pub const CMD_GPFIFO_SCHEDULE: u32 = 0xA06F_0103;
pub const CMD_CE_GET_FAULT_METHOD_BUFFER_SIZE: u32 = 0x2080_2A08;

/// Parameter struct byte sizes on R620 (`620.70.10`).
pub const CLIENT_PARAMS_BYTES: usize = 120;
pub const DEVICE_PARAMS_BYTES: usize = 0x38;
pub const SUBDEVICE_PARAMS_BYTES: usize = 4;
pub const VASPACE_PARAMS_BYTES: usize = 0x38;
pub const CHANNEL_ALLOC_BYTES_R620: usize = 0x178; // 376 B
pub const COPY_PARAMS_BYTES: usize = 8;
pub const SCHEDULE_PARAMS_BYTES: usize = 3;

/// `KERNEL_PID` (`0xFFFF_FFFF`).
pub const KERNEL_PID: u32 = 0xFFFF_FFFF;
/// `NV_VASPACE_ALLOCATION_FLAGS_PTETABLE_HEAP_MANAGED` (`1 << 13`).
pub const VASPACE_FLAGS_HEAP_MANAGED: u32 = 1 << 13;

/// `NVOS04_FLAGS_*` channel allocation bits.
pub const OS04_FLAGS_PRIVILEGED_CHANNEL: u32 = 1 << 5;
pub const OS04_FLAGS_USERD_INDEX_VALUE_SHIFT: u32 = 8;
pub const OS04_FLAGS_USERD_INDEX_PAGE_VALUE_SHIFT: u32 = 12;
pub const OS04_FLAGS_USERD_INDEX_PAGE_FIXED: u32 = 1 << 21;
pub const OS04_FLAGS_CHANNEL_SKIP_SCRUBBER: u32 = 1 << 23;

/// `NV_KERNELCHANNEL_ALLOC_INTERNALFLAGS_*` (R620).
pub const INTERNAL_PRIVILEGE_KERNEL: u32 = 2;
pub const INTERNAL_ERROR_NOTIFIER_CTXDMA: u32 = 2 << 2;
pub const INTERNAL_ECC_NOTIFIER_NONE: u32 = 1 << 4;
pub const INTERNAL_TSG_ID_SHIFT: u32 = 8;
pub const INTERNAL_TSG_ID_VALID: u32 = 1 << 24;

/// `NV_MEMORY_DESC_PARAMS` address space & cache attributes.
pub const ADDR_SYSMEM: u32 = 1;
pub const ADDR_FBMEM: u32 = 2;
pub const MEMORY_CACHED: u32 = 0;
pub const MEMORY_UNCACHED: u32 = 1;

/// Channel backing sizes.
pub const INSTANCE_BYTES: u64 = 0x1000;
pub const RAMFC_BYTES: u64 = 0x0200;
pub const USERD_BYTES: u64 = 0x0200;
/// `Nvca6fControl.GPPut` byte offset inside USERD (`clca6f.h`).
pub const USERD_GP_PUT_OFFSET: u64 = 0x008C;

/// Host GPFIFO subchannel (`0`, `NVCA6F` / `NVC86F` methods).
pub const SUBCH_HOST: u32 = 0;
/// Fixed hardware Copy Engine subchannel (`NVA06F_SUBCHANNEL_COPY_ENGINE = 4`).
pub const SUBCH_CE: u32 = 4;

/// `NVCA6F` / `NVC86F` host GPFIFO methods (`clca6f.h`, `clc86f.h`).
pub const HOST_METHOD_MEM_OP_C: u32 = 0x0030;
pub const HOST_METHOD_MEM_OP_D: u32 = 0x0034;
pub const HOST_METHOD_SEM_ADDR_LO: u32 = 0x005C;
pub const HOST_METHOD_SEM_ADDR_HI: u32 = 0x0060;
pub const HOST_METHOD_SEM_PAYLOAD_LO: u32 = 0x0064;
pub const HOST_METHOD_SEM_PAYLOAD_HI: u32 = 0x0068;
pub const HOST_METHOD_SEM_EXECUTE: u32 = 0x006C;
pub const HOST_METHOD_WFI: u32 = 0x0078;

/// `NVC86F_MEM_OP_C_MEMBAR_TYPE_SYS_MEMBAR` (`0`).
pub const HOST_MEM_OP_C_SYS_MEMBAR: u32 = 0;
/// `NVC86F_MEM_OP_D_OPERATION_MEMBAR` (`5 << 27`).
pub const HOST_MEM_OP_D_OP_MEMBAR: u32 = 5 << 27;
/// `NVC86F_WFI_SCOPE_ALL` (`1`).
pub const HOST_WFI_SCOPE_ALL: u32 = 1;
/// `NVCA6F_SEM_EXECUTE_OPERATION_RELEASE` (`1`).
pub const HOST_SEM_EXECUTE_RELEASE: u32 = 1;
/// `NVC56F_SEM_EXECUTE_PAYLOAD_SIZE_64BIT` (`1 << 24`).
pub const HOST_SEM_EXECUTE_PAYLOAD_64BIT: u32 = 1 << 24;
/// `NVCA6F_GP_ENTRY1_SYNC_WAIT` (`1 << 31`).
pub const GP_ENTRY1_SYNC_WAIT: u32 = 1 << 31;

/// `NVC8B5` / `NVCAB5` Copy Engine methods (`clc8b5.h`, `clcab5.h`, `clca6f.h`).
pub const METHOD_SET_OBJECT: u32 = 0x0000;
pub const METHOD_SET_SEMAPHORE_A: u32 = 0x0240;
pub const METHOD_SET_SEMAPHORE_B: u32 = 0x0244;
pub const METHOD_SET_SEMAPHORE_PAYLOAD: u32 = 0x0248;
pub const METHOD_SET_SRC_PHYS_MODE: u32 = 0x0260;
pub const METHOD_SET_DST_PHYS_MODE: u32 = 0x0264;
pub const METHOD_LAUNCH_DMA: u32 = 0x0300;
pub const METHOD_OFFSET_IN_UPPER: u32 = 0x0400;
pub const METHOD_OFFSET_OUT_UPPER: u32 = 0x0408;
pub const METHOD_LINE_LENGTH_IN: u32 = 0x0418;

/// `LAUNCH_DMA` bitfields (`clc8b5.h` / `clcab5.h`).
pub const LAUNCH_DMA_TRANSFER_NON_PIPELINED: u32 = 2;
pub const LAUNCH_DMA_FLUSH_ENABLE: u32 = 1 << 2;
pub const LAUNCH_DMA_SEMAPHORE_ONE_WORD: u32 = 1 << 3;
pub const LAUNCH_DMA_SRC_PITCH: u32 = 1 << 7;
pub const LAUNCH_DMA_DST_PITCH: u32 = 1 << 8;
pub const LAUNCH_DMA_SRC_PHYSICAL: u32 = 1 << 12;
pub const LAUNCH_DMA_DST_PHYSICAL: u32 = 1 << 13;

/// `NV_CHANNELGPFIFO_NOTIFICATION_TYPE_WORK_SUBMIT_TOKEN` slot offset (`1 * 16 = 0x10`).
pub const NOTIFIER_TOKEN_OFFSET: usize = 0x10;
pub const NOTIFIER_TOKEN_STATUS: u16 = 0xFFFF;

#[inline]
fn wr32(buf: &mut [u8], off: usize, v: u32) -> Result<()> {
    if off + 4 > buf.len() {
        return Err(Error::BufferTooSmall);
    }
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    Ok(())
}

#[inline]
fn wr64(buf: &mut [u8], off: usize, v: u64) -> Result<()> {
    if off + 8 > buf.len() {
        return Err(Error::BufferTooSmall);
    }
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
    Ok(())
}

#[inline]
fn zero(buf: &mut [u8]) {
    for b in buf.iter_mut() {
        *b = core::hint::black_box(0);
    }
}

/// Converts a copy engine index `ce` (`0..20`) to `NV2080_ENGINE_TYPE_COPY(ce)`.
#[inline]
pub const fn copy_engine_nv2080_type(ce: u32) -> Option<u32> {
    if ce < 10 {
        Some(0x09 + ce)
    } else if ce < 20 {
        Some(0x34 + (ce - 10))
    } else {
        None
    }
}

/// Computes the GB20x work-submit token (`kfifoGenerateWorkSubmitTokenHal_GB202`):
/// `(1 << 30) | ((runlist & 0x7f) << 16) | (chid & 0xfff)`.
#[inline]
pub const fn work_submit_token_gb20x(runlist: u32, chid: u32) -> u32 {
    (1u32 << 30) | ((runlist & 0x7F) << 16) | (chid & 0xFFF)
}

/// Encodes `NV0000_ALLOC_PARAMETERS` (120 B).
pub fn encode_client_params(out: &mut [u8], h_client: u32) -> Result<()> {
    if out.len() < CLIENT_PARAMS_BYTES {
        return Err(Error::BufferTooSmall);
    }
    zero(&mut out[..CLIENT_PARAMS_BYTES]);
    wr32(out, 0, h_client)?;
    wr32(out, 4, KERNEL_PID)
}

/// Encodes `NV0080_ALLOC_PARAMETERS` (56 B).
pub fn encode_device_params(out: &mut [u8], h_client: u32) -> Result<()> {
    if out.len() < DEVICE_PARAMS_BYTES {
        return Err(Error::BufferTooSmall);
    }
    zero(&mut out[..DEVICE_PARAMS_BYTES]);
    wr32(out, 4, h_client)
}

/// Encodes `NV2080_ALLOC_PARAMETERS` (4 B).
pub fn encode_subdevice_params(out: &mut [u8]) -> Result<()> {
    if out.len() < SUBDEVICE_PARAMS_BYTES {
        return Err(Error::BufferTooSmall);
    }
    zero(&mut out[..SUBDEVICE_PARAMS_BYTES]);
    Ok(())
}

/// Encodes `NV_VASPACE_ALLOCATION_PARAMETERS` (56 B, `PTETABLE_HEAP_MANAGED`).
pub fn encode_vaspace_params(out: &mut [u8]) -> Result<()> {
    if out.len() < VASPACE_PARAMS_BYTES {
        return Err(Error::BufferTooSmall);
    }
    zero(&mut out[..VASPACE_PARAMS_BYTES]);
    wr32(out, 4, VASPACE_FLAGS_HEAP_MANAGED)
}

/// Encodes `NVC0B5_ALLOCATION_PARAMETERS` (8 B) for copy engine index `ce`.
pub fn encode_copy_params(out: &mut [u8], ce: u32) -> Result<()> {
    let eng = copy_engine_nv2080_type(ce).ok_or(Error::InvalidEncoding)?;
    if out.len() < COPY_PARAMS_BYTES {
        return Err(Error::BufferTooSmall);
    }
    wr32(out, 0, 1)?; // VERSION_1
    wr32(out, 4, eng)
}

/// Parameters for encoding R620 `NV_CHANNEL_ALLOC_PARAMS` (376 B).
#[derive(Debug, Clone, Copy)]
pub struct ChannelAllocR620 {
    pub h_error_notifier: u32,
    pub h_vaspace: u32,
    pub h_userd: u32,
    pub h_phys_channel_group: u32,
    pub ce_index: u32,
    pub chid: u32,
    pub tsg: u32,
    pub gpfifo_va: u64,
    pub gpfifo_entries: u32,
    pub inst_vram: u64,
    pub userd_vram: u64,
    pub mthd_dma: u64,
    pub mthd_size: u64,
    pub notifier_dma: u64,
    pub notifier_size: u64,
}

fn put_memdesc(
    out: &mut [u8],
    at: usize,
    base: u64,
    size: u64,
    address_space: u32,
    cache_attrib: u32,
) -> Result<()> {
    wr64(out, at, base)?;
    wr64(out, at + 8, size)?;
    wr32(out, at + 16, address_space)?;
    wr32(out, at + 20, cache_attrib)
}

/// Encodes exact R620 `NV_CHANNEL_ALLOC_PARAMS` (376 B, matching `v620_85_02.rs` / `kchan.rs`).
pub fn encode_channel_params_r620(out: &mut [u8], p: &ChannelAllocR620) -> Result<()> {
    let eng = copy_engine_nv2080_type(p.ce_index).ok_or(Error::InvalidEncoding)?;
    if out.len() < CHANNEL_ALLOC_BYTES_R620 || p.chid >= (1 << 12) || p.tsg > 0xFFFF {
        return Err(Error::BufferTooSmall);
    }
    zero(&mut out[..CHANNEL_ALLOC_BYTES_R620]);

    let flags = OS04_FLAGS_CHANNEL_SKIP_SCRUBBER
        | OS04_FLAGS_PRIVILEGED_CHANNEL
        | OS04_FLAGS_USERD_INDEX_PAGE_FIXED
        | ((p.chid % 8) << OS04_FLAGS_USERD_INDEX_VALUE_SHIFT)
        | ((p.chid / 8) << OS04_FLAGS_USERD_INDEX_PAGE_VALUE_SHIFT);

    wr32(out, 0x00, p.h_error_notifier)?;
    wr64(out, 0x08, p.gpfifo_va)?;
    wr32(out, 0x10, p.gpfifo_entries)?;
    wr32(out, 0x14, flags)?;
    wr32(out, 0x1C, p.h_vaspace)?;
    wr32(out, 0x24, p.h_userd)?;
    wr64(out, 0x48, 0)?; // userdOffset[0]
    wr32(out, 0x88, eng)?;

    put_memdesc(
        out,
        0x98,
        p.inst_vram,
        INSTANCE_BYTES,
        ADDR_FBMEM,
        MEMORY_UNCACHED,
    )?;
    put_memdesc(
        out,
        0xB0,
        p.userd_vram,
        USERD_BYTES,
        ADDR_FBMEM,
        MEMORY_UNCACHED,
    )?;
    put_memdesc(
        out,
        0xC8,
        p.inst_vram,
        RAMFC_BYTES,
        ADDR_FBMEM,
        MEMORY_UNCACHED,
    )?;
    put_memdesc(
        out,
        0xE0,
        p.mthd_dma,
        p.mthd_size,
        ADDR_SYSMEM,
        MEMORY_CACHED,
    )?;

    wr32(out, 0xF8, p.h_phys_channel_group)?;
    let internal_flags = INTERNAL_PRIVILEGE_KERNEL
        | INTERNAL_ERROR_NOTIFIER_CTXDMA
        | INTERNAL_ECC_NOTIFIER_NONE
        | (p.tsg << INTERNAL_TSG_ID_SHIFT)
        | INTERNAL_TSG_ID_VALID;
    wr32(out, 0xFC, internal_flags)?;
    put_memdesc(
        out,
        0x100,
        p.notifier_dma,
        p.notifier_size,
        ADDR_SYSMEM,
        MEMORY_CACHED,
    )?;
    wr32(out, 0x130, KERNEL_PID)
}

/// Encodes a Type-1 incrementing pushbuffer method header (`NVC36F` / `NVCA6F`).
#[inline]
pub const fn method_inc(subch: u32, method_byte_addr: u32, count: u32) -> u32 {
    (1u32 << 29)
        | ((count & 0x1FFF) << 16)
        | ((subch & 0x7) << 13)
        | ((method_byte_addr >> 2) & 0x0FFF)
}

/// Encodes one 64-bit `NVCA6F_GP_ENTRY` (`clca6f.h`, `LEVEL_MAIN = 0`).
#[inline]
pub const fn encode_gpfifo_entry(pb_gpu_va: u64, dwords: u32) -> [u32; 2] {
    encode_gpfifo_entry_flags(pb_gpu_va, dwords, false)
}

/// Encodes one 64-bit `NVCA6F_GP_ENTRY` with optional `GP_ENTRY1_SYNC_WAIT`.
#[inline]
pub const fn encode_gpfifo_entry_flags(pb_gpu_va: u64, dwords: u32, sync_wait: bool) -> [u32; 2] {
    let gp0 = (pb_gpu_va as u32) & !3;
    let gp1 = (((pb_gpu_va >> 32) as u32) & 0xFF)
        | ((dwords & 0x1F_FFFF) << 10)
        | if sync_wait { GP_ENTRY1_SYNC_WAIT } else { 0 };
    [gp0, gp1]
}

/// Encodes an engine-independent `NVCA6F` host pushbuffer that waits for all prior
/// engine work (`WFI_SCOPE_ALL`), flushes GPU writes to sysmem (`SYS_MEMBAR`), and
/// releases a 64-bit fence semaphore at `sema_va`. Returns dwords written (11).
pub fn encode_host_fence_release_push(out: &mut [u32], sema_va: u64, fence: u64) -> Result<usize> {
    if out.len() < 11 {
        return Err(Error::BufferTooSmall);
    }
    out[0] = method_inc(SUBCH_HOST, HOST_METHOD_WFI, 1);
    out[1] = HOST_WFI_SCOPE_ALL;
    out[2] = method_inc(SUBCH_HOST, HOST_METHOD_MEM_OP_C, 2);
    out[3] = HOST_MEM_OP_C_SYS_MEMBAR;
    out[4] = HOST_MEM_OP_D_OP_MEMBAR;
    out[5] = method_inc(SUBCH_HOST, HOST_METHOD_SEM_ADDR_LO, 5);
    out[6] = sema_va as u32;
    out[7] = (sema_va >> 32) as u32;
    out[8] = fence as u32;
    out[9] = (fence >> 32) as u32;
    out[10] = HOST_SEM_EXECUTE_RELEASE | HOST_SEM_EXECUTE_PAYLOAD_64BIT;
    Ok(11)
}

/// Encodes a Copy Engine (`0xCAB5`) pushbuffer performing two virtual-addressed DMA copies
/// back-to-back (e.g. Host->VRAM then VRAM->Host) and releasing a 32-bit completion semaphore
/// with full `SYS` flush. Returns the number of 32-bit dwords written to `out`.
#[allow(clippy::too_many_arguments)]
pub fn encode_ce_roundtrip_copy_push(
    out: &mut [u32],
    src_va: u64,
    mid_vram_va: u64,
    dst_va: u64,
    len_bytes: u32,
    sema_va: u64,
    sema_payload: u32,
) -> Result<usize> {
    if out.len() < 24 {
        return Err(Error::BufferTooSmall);
    }
    let mut n = 0usize;
    macro_rules! push {
        ($w:expr) => {{
            out[n] = $w;
            n += 1;
        }};
    }

    // 1. Bind BLACKWELL_DMA_COPY_B (0xCAB5) on subchannel 4.
    push!(method_inc(SUBCH_CE, METHOD_SET_OBJECT, 1));
    push!(CLASS_COPY_GB20X);

    // 2. Copy 1 (H2D: src_va -> mid_vram_va, virtual addressing via MMU V3 VA space).
    push!(method_inc(SUBCH_CE, METHOD_OFFSET_IN_UPPER, 4));
    push!((src_va >> 32) as u32);
    push!(src_va as u32);
    push!((mid_vram_va >> 32) as u32);
    push!(mid_vram_va as u32);
    push!(method_inc(SUBCH_CE, METHOD_LINE_LENGTH_IN, 1));
    push!(len_bytes);
    push!(method_inc(SUBCH_CE, METHOD_LAUNCH_DMA, 1));
    push!(
        LAUNCH_DMA_TRANSFER_NON_PIPELINED
            | LAUNCH_DMA_FLUSH_ENABLE
            | LAUNCH_DMA_SRC_PITCH
            | LAUNCH_DMA_DST_PITCH
    );

    // 3. Copy 2 (D2H: mid_vram_va -> dst_va) + 1-word semaphore release with SYS flush.
    push!(method_inc(SUBCH_CE, METHOD_OFFSET_IN_UPPER, 4));
    push!((mid_vram_va >> 32) as u32);
    push!(mid_vram_va as u32);
    push!((dst_va >> 32) as u32);
    push!(dst_va as u32);
    push!(method_inc(SUBCH_CE, METHOD_LINE_LENGTH_IN, 1));
    push!(len_bytes);
    push!(method_inc(SUBCH_CE, METHOD_SET_SEMAPHORE_A, 3));
    push!((sema_va >> 32) as u32);
    push!(sema_va as u32);
    push!(sema_payload);
    push!(method_inc(SUBCH_CE, METHOD_LAUNCH_DMA, 1));
    push!(
        LAUNCH_DMA_TRANSFER_NON_PIPELINED
            | LAUNCH_DMA_FLUSH_ENABLE
            | LAUNCH_DMA_SEMAPHORE_ONE_WORD
            | LAUNCH_DMA_SRC_PITCH
            | LAUNCH_DMA_DST_PITCH
    );

    Ok(n)
}

/// Encodes a Copy Engine (`0xCAB5`) pushbuffer performing one virtual-addressed DMA copy
/// (`src_va` -> `dst_va`, `len_bytes`) and releasing a 32-bit completion semaphore with
/// full `SYS` flush. Returns dwords written (15).
#[allow(clippy::too_many_arguments)]
pub fn encode_ce_copy_push(
    out: &mut [u32],
    src_va: u64,
    dst_va: u64,
    len_bytes: u32,
    sema_va: u64,
    sema_payload: u32,
) -> Result<usize> {
    if out.len() < 15 {
        return Err(Error::BufferTooSmall);
    }
    let mut n = 0usize;
    macro_rules! push {
        ($w:expr) => {{
            out[n] = $w;
            n += 1;
        }};
    }
    push!(method_inc(SUBCH_CE, METHOD_SET_OBJECT, 1));
    push!(CLASS_COPY_GB20X);
    push!(method_inc(SUBCH_CE, METHOD_OFFSET_IN_UPPER, 4));
    push!((src_va >> 32) as u32);
    push!(src_va as u32);
    push!((dst_va >> 32) as u32);
    push!(dst_va as u32);
    push!(method_inc(SUBCH_CE, METHOD_LINE_LENGTH_IN, 1));
    push!(len_bytes);
    push!(method_inc(SUBCH_CE, METHOD_SET_SEMAPHORE_A, 3));
    push!((sema_va >> 32) as u32);
    push!(sema_va as u32);
    push!(sema_payload);
    push!(method_inc(SUBCH_CE, METHOD_LAUNCH_DMA, 1));
    push!(
        LAUNCH_DMA_TRANSFER_NON_PIPELINED
            | LAUNCH_DMA_FLUSH_ENABLE
            | LAUNCH_DMA_SEMAPHORE_ONE_WORD
            | LAUNCH_DMA_SRC_PITCH
            | LAUNCH_DMA_DST_PITCH
    );
    Ok(n)
}

/// Writes the 16-byte `NvNotification` work-submit-token record at `notifier[0x10..0x20]`.
pub fn write_work_submit_token_notifier(
    notifier: &mut [u8],
    time_ns: u64,
    token: u32,
) -> Result<()> {
    if notifier.len() < NOTIFIER_TOKEN_OFFSET + 16 {
        return Err(Error::BufferTooSmall);
    }
    wr32(notifier, NOTIFIER_TOKEN_OFFSET, (time_ns >> 32) as u32)?;
    wr32(notifier, NOTIFIER_TOKEN_OFFSET + 4, time_ns as u32)?;
    wr32(notifier, NOTIFIER_TOKEN_OFFSET + 8, token)?;
    notifier[NOTIFIER_TOKEN_OFFSET + 12..NOTIFIER_TOKEN_OFFSET + 14]
        .copy_from_slice(&0u16.to_le_bytes());
    notifier[NOTIFIER_TOKEN_OFFSET + 14..NOTIFIER_TOKEN_OFFSET + 16]
        .copy_from_slice(&NOTIFIER_TOKEN_STATUS.to_le_bytes());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gb20x_ce_channel_params_and_pushbuffer_encoding() {
        assert_eq!(work_submit_token_gb20x(13, 1), 0x400D_0001);
        assert_eq!(copy_engine_nv2080_type(4), Some(13));

        let mut ch_buf = [0u8; CHANNEL_ALLOC_BYTES_R620];
        let p = ChannelAllocR620 {
            h_error_notifier: 0xBABA_0053,
            h_vaspace: 0xBABA_0052,
            h_userd: 0xBABA_0054,
            h_phys_channel_group: 0xCAF0_0012,
            ce_index: 4,
            chid: 1,
            tsg: 1,
            gpfifo_va: 0x0000_0010_0000_1000,
            gpfifo_entries: 128,
            inst_vram: 0x1_E860_0000,
            userd_vram: 0x1_E860_1000,
            mthd_dma: 0x0_F000_0000,
            mthd_size: 0x4000,
            notifier_dma: 0x0_F001_0000,
            notifier_size: 0x30,
        };
        encode_channel_params_r620(&mut ch_buf, &p).unwrap();
        assert_eq!(
            u32::from_le_bytes(ch_buf[0x88..0x8C].try_into().unwrap()),
            13
        );
        assert_eq!(
            u64::from_le_bytes(ch_buf[0x98..0xA0].try_into().unwrap()),
            0x1_E860_0000
        );
        assert_eq!(
            u32::from_le_bytes(ch_buf[0xFC..0x100].try_into().unwrap()),
            INTERNAL_PRIVILEGE_KERNEL
                | INTERNAL_ERROR_NOTIFIER_CTXDMA
                | INTERNAL_ECC_NOTIFIER_NONE
                | (1 << INTERNAL_TSG_ID_SHIFT)
                | INTERNAL_TSG_ID_VALID
        );

        let mut pb = [0u32; 32];
        let dwords = encode_ce_roundtrip_copy_push(
            &mut pb,
            0x0010_0000_2000,
            0x0010_0000_4000,
            0x0010_0000_3000,
            4096,
            0x0010_0000_1800,
            0xC0DE_D04E,
        )
        .unwrap();
        assert_eq!(dwords, 24);
        assert_eq!(pb[1], CLASS_COPY_GB20X);
        assert_eq!(
            pb[dwords - 1] & LAUNCH_DMA_SEMAPHORE_ONE_WORD,
            LAUNCH_DMA_SEMAPHORE_ONE_WORD
        );

        let mut pb1 = [0u32; 16];
        let n1 = encode_ce_copy_push(
            &mut pb1,
            0x1_0000_0000,
            0x1_0000_4000,
            4096,
            0x1_0000_1800,
            0xC0DE_D04E,
        )
        .unwrap();
        assert_eq!(n1, 15);
        assert_eq!(pb1[1], CLASS_COPY_GB20X);
        assert_eq!(pb1[8], 4096);
        assert_eq!(pb1[12], 0xC0DE_D04E);
        assert_eq!(
            pb1[n1 - 1] & LAUNCH_DMA_SEMAPHORE_ONE_WORD,
            LAUNCH_DMA_SEMAPHORE_ONE_WORD
        );

        let gp = encode_gpfifo_entry(0x0010_0000_0000, dwords as u32);
        assert_eq!(gp[0], 0);
        assert_eq!(gp[1], 0x10 | ((dwords as u32) << 10));

        let mut fpb = [0u32; 16];
        let fn_dw =
            encode_host_fence_release_push(&mut fpb, 0x0000_0008_0000_1000, 0x0000_0001_0000_0042)
                .unwrap();
        assert_eq!(fn_dw, 11);
        assert_eq!(fpb[1], HOST_WFI_SCOPE_ALL);
        assert_eq!(fpb[4], HOST_MEM_OP_D_OP_MEMBAR);
        assert_eq!(fpb[6], 0x0000_1000);
        assert_eq!(fpb[7], 0x0000_0008);
        assert_eq!(fpb[8], 0x0000_0042);
        assert_eq!(fpb[9], 0x0000_0001);
        assert_eq!(
            fpb[10],
            HOST_SEM_EXECUTE_RELEASE | HOST_SEM_EXECUTE_PAYLOAD_64BIT
        );

        let gp_sync = encode_gpfifo_entry_flags(0x0000_0010_0000_0000, 11, true);
        assert_eq!(gp_sync[1] & GP_ENTRY1_SYNC_WAIT, GP_ENTRY1_SYNC_WAIT);
    }
}
