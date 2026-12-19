//! Zero-copy `#![no_std]` R620 GSP-RM RM-RPC client (`GSP_RM_CONTROL`, `GSP_RM_ALLOC`, `FREE`)
//! and typed control codecs built directly over [`crate::msgq::MsgqV2`].
//!
//! Wire layouts match NVIDIA open-gpu-kernel-modules `620.70.10`:
//! - `rpc_message_header_v03_00` (`g_rpc-message-header.h`, 32 bytes)
//! - `rpc_gsp_rm_control_v03_00` (`g_rpc-structures.h`, 40 bytes)
//! - `rpc_gsp_rm_alloc_v03_00` (`g_rpc-structures.h`, 32 bytes)
//! - `rpc_free_v03_00` (`g_rpc-structures.h`, 16 bytes)
//! - `ctrl2080fifo.h`, `ctrl2080internal.h`, `ctrl2080ce.h`, `ctrl2080perf.h`, `ctrl2080thermal.h`

use crate::msgq::{
    ELEM_HDR_BYTES, ELEMENT_SIZE_MAX, MsgqMem, MsgqRegs, MsgqV2, NVDM_TYPE_RM_RPC, ReceivedStatus,
    receive_status_whole, send_command, staged_payload,
};
use crate::payload::{RmAllocHeader, RmControlHeader, RmFreeParams};
use crate::rpc::{GspRpcHeader, RpcFunction};
use volt_core::{ByteView, ByteWriter, Error, Result};
use volt_hal::Clock;

/// Maximum single-record RPC payload bytes inside a 64 KiB MSGQ v2.0 element
/// (`ELEMENT_SIZE_MAX - ELEM_HDR_BYTES - GspRpcHeader::SIZE` = `65480` bytes).
pub const MAX_SINGLE_RPC_PAYLOAD: usize =
    (ELEMENT_SIZE_MAX as usize) - ELEM_HDR_BYTES - GspRpcHeader::SIZE;

/// Standard `NV2080_CTRL_CMD_*` subdevice control command IDs and R620 parameter sizes.
pub mod ctrl {
    /// `NV2080_CTRL_CMD_THERMAL_SYSTEM_EXECUTE_V2` (`ctrl2080thermal.h`, 1432 B).
    pub const THERMAL_SYSTEM_EXECUTE_V2: u32 = 0x2080_0513;
    pub const LEN_THERMAL_SYSTEM_EXECUTE_V2: usize = 1432;

    /// `NV2080_CTRL_CMD_THERMAL_CHANNEL_GET_INFO` / `GET_STATUS` (1456 B / 1832 B).
    pub const THERMAL_CHANNEL_GET_INFO: u32 = 0x2080_853A;
    pub const LEN_THERMAL_CHANNEL_GET_INFO: usize = 1456;
    pub const THERMAL_CHANNEL_GET_STATUS: u32 = 0x2080_853B;
    pub const LEN_THERMAL_CHANNEL_GET_STATUS: usize = 1832;

    /// `NV2080_CTRL_CMD_INTERNAL_DISPLAY_GET_STATIC_INFO` (`ctrl2080internal.h`, 32 B).
    pub const INTERNAL_DISPLAY_GET_STATIC_INFO: u32 = 0x2080_0A01;
    pub const LEN_INTERNAL_DISPLAY_GET_STATIC_INFO: usize = 32;

    /// `NV2080_CTRL_CMD_INTERNAL_STATIC_KGR_GET_CONTEXT_BUFFERS_INFO` (`ctrl2080internal.h`, 1664 B).
    pub const INTERNAL_STATIC_KGR_GET_CONTEXT_BUFFERS_INFO: u32 = 0x2080_0A32;
    pub const LEN_INTERNAL_STATIC_KGR_GET_CONTEXT_BUFFERS_INFO: usize = 0x680;

    /// `NV2080_CTRL_CMD_FIFO_GET_DEVICE_INFO_TABLE` (`ctrl2080fifo.h`, 3468 B in R620).
    pub const FIFO_GET_DEVICE_INFO_TABLE: u32 = 0x2080_1112;
    pub const LEN_FIFO_GET_DEVICE_INFO_TABLE: usize = 0x0D8C;
    pub const FIFO_DEVICE_INFO_MAX_ENTRIES: usize = 32;
    pub const FIFO_DEVICE_INFO_ENTRIES_OFF: usize = 0x0C;
    pub const FIFO_DEVICE_INFO_ENTRY_BYTES: usize = 108;

    /// `NV2080_CTRL_CMD_PERF_GET_CURRENT_PSTATE` (`ctrl2080perf.h`, 4 B).
    pub const PERF_GET_CURRENT_PSTATE: u32 = 0x2080_2068;
    pub const LEN_PERF_GET_CURRENT_PSTATE: usize = 4;

    /// `NV2080_CTRL_CMD_CE_UPDATE_CLASS_DB` (`ctrl2080ce.h`, 4 B).
    pub const CE_UPDATE_CLASS_DB: u32 = 0x2080_2A06;
    pub const LEN_CE_UPDATE_CLASS_DB: usize = 4;

    /// `NV2080_CTRL_CMD_CLK_GET_INFO_V2` (1544 B).
    pub const CLK_GET_INFO_V2: u32 = 0x2080_9004;
    pub const LEN_CLK_GET_INFO_V2: usize = 1544;
    pub const CLK_DOMAIN_GPCCLK: u32 = 0x0000_0001;
    pub const CLK_DOMAIN_MCLK: u32 = 0x0000_0010;
}

#[inline]
fn rd32_le(buf: &[u8], off: usize) -> u32 {
    buf.get(off..off + 4)
        .and_then(|s| <[u8; 4]>::try_from(s).ok())
        .map(u32::from_le_bytes)
        .unwrap_or(0)
}

#[inline]
fn wr32_le(buf: &mut [u8], off: usize, v: u32) {
    if let Some(dst) = buf.get_mut(off..off + 4) {
        dst.copy_from_slice(&v.to_le_bytes());
    }
}

#[inline]
fn copy_bytes(dst: &mut [u8], src: &[u8]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = s;
    }
}

#[inline]
fn zero_bytes(dst: &mut [u8]) {
    for b in dst.iter_mut() {
        *b = core::hint::black_box(0);
    }
}

/// Stateful R620 GSP-RM RPC client wrapping an initialized [`MsgqV2`] and monotonic sequence counter.
#[derive(Debug, Clone, Copy)]
pub struct GspRmClient {
    pub mq: MsgqV2,
    pub next_seq: u32,
}

impl GspRmClient {
    pub const fn new(mq: MsgqV2, next_seq: u32) -> Self {
        Self { mq, next_seq }
    }

    #[inline]
    fn alloc_seq(&mut self) -> u32 {
        let s = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        s
    }

    /// Executes one single-record synchronous RM RPC (`NVDM_TYPE_RM_RPC`) over `MsgqV2`.
    ///
    /// - `staging`: caller-provided 64 KiB queue element buffer (`>= ELEMENT_SIZE_MAX`).
    /// - `payload_buf`: holds the outbound RPC payload in `payload_buf[..tx_len]`; replaced
    ///   in place with the reply payload on return.
    /// - Returns `(rpc_result, reply_payload_bytes)`.
    #[allow(clippy::too_many_arguments)]
    pub fn rpc_call<C: Clock>(
        &mut self,
        regs: &mut impl MsgqRegs,
        mem: &mut impl MsgqMem,
        clock: &C,
        staging: &mut [u8],
        function: RpcFunction,
        payload_buf: &mut [u8],
        tx_len: usize,
        timeout_ms: u32,
    ) -> Result<(u32, usize)> {
        if staging.len() < ELEMENT_SIZE_MAX as usize
            || tx_len > payload_buf.len()
            || tx_len > MAX_SINGLE_RPC_PAYLOAD
        {
            return Err(Error::BufferTooSmall);
        }

        let seq = self.alloc_seq();
        let hdr = GspRpcHeader::new(function, seq, tx_len);
        let rpc_off = ELEM_HDR_BYTES;
        let data_off = rpc_off + GspRpcHeader::SIZE;
        hdr.encode(&mut ByteWriter::new(
            staging
                .get_mut(rpc_off..data_off)
                .ok_or(Error::BufferTooSmall)?,
        ))?;
        copy_bytes(
            staging
                .get_mut(data_off..data_off + tx_len)
                .ok_or(Error::BufferTooSmall)?,
            payload_buf.get(..tx_len).ok_or(Error::BufferTooSmall)?,
        );

        let deadline = clock
            .now_ns()
            .saturating_add(u64::from(timeout_ms).saturating_mul(1_000_000));
        send_command(
            &mut self.mq,
            regs,
            mem,
            staging,
            NVDM_TYPE_RM_RPC,
            (GspRpcHeader::SIZE + tx_len) as u32,
            || {
                if clock.now_ns() >= deadline {
                    false
                } else {
                    clock.sleep_us(50);
                    true
                }
            },
        )
        .map_err(|e| Error::DeviceError(e.nv_status()))?;

        // Poll status queue for matching `(function, seq)`, skipping async notifications.
        let spin_until = clock.now_ns().saturating_add(5_000_000);
        loop {
            match receive_status_whole(&mut self.mq, regs, mem, staging) {
                Ok(ReceivedStatus::Record(nvdm_type)) => {
                    if nvdm_type != NVDM_TYPE_RM_RPC {
                        continue;
                    }
                    let Ok(elem_payload) = staged_payload(staging) else {
                        continue;
                    };
                    if elem_payload.len() < GspRpcHeader::SIZE {
                        continue;
                    }
                    let Some(hdr_slice) = elem_payload.get(..GspRpcHeader::SIZE) else {
                        continue;
                    };
                    let Ok(reply_hdr) = GspRpcHeader::decode(&mut ByteView::new(hdr_slice)) else {
                        continue;
                    };
                    if reply_hdr.rpc_function != function as u32 || reply_hdr.sequence != seq {
                        continue;
                    }
                    let reply_total = (reply_hdr.length as usize).min(elem_payload.len());
                    let reply_len = reply_total.saturating_sub(GspRpcHeader::SIZE);
                    let copy_len = reply_len.min(payload_buf.len());
                    if let (Some(dst), Some(src)) = (
                        payload_buf.get_mut(..copy_len),
                        elem_payload.get(GspRpcHeader::SIZE..GspRpcHeader::SIZE + copy_len),
                    ) {
                        copy_bytes(dst, src);
                    }
                    return Ok((reply_hdr.rpc_result, reply_len));
                }
                Ok(ReceivedStatus::Empty | ReceivedStatus::Incomplete) => {
                    let now = clock.now_ns();
                    if now >= deadline {
                        return Err(Error::TimedOut);
                    }
                    if now < spin_until {
                        core::hint::spin_loop();
                    } else {
                        clock.sleep_us(50);
                    }
                }
                Err(e) => return Err(Error::DeviceError(e.nv_status())),
            }
        }
    }

    /// Executes `RpcFunction::GspRmControl` (`76`, 40-byte `rpc_gsp_rm_control_v03_00`).
    ///
    /// Uses caller-provided `rpc_scratch` (`>= RmControlHeader::SIZE + params.len()`) so
    /// zero large buffers are allocated on the stack. Copies returned `params` back in place
    /// when `rm_status == 0`. Returns `(rm_status, copied_bytes)`.
    #[allow(clippy::too_many_arguments)]
    pub fn rm_control<C: Clock>(
        &mut self,
        regs: &mut impl MsgqRegs,
        mem: &mut impl MsgqMem,
        clock: &C,
        staging: &mut [u8],
        rpc_scratch: &mut [u8],
        h_client: u32,
        h_object: u32,
        cmd: u32,
        params: &mut [u8],
        timeout_ms: u32,
    ) -> Result<(u32, usize)> {
        let tx_len = RmControlHeader::SIZE
            .checked_add(params.len())
            .ok_or(Error::BufferTooSmall)?;
        if rpc_scratch.len() < tx_len {
            return Err(Error::BufferTooSmall);
        }
        let ctrl_hdr = RmControlHeader {
            h_client,
            h_object,
            cmd,
            status: 0,
            params_size: params.len() as u32,
            rmapi_rpc_flags: 0,
            rmctrl_flags: 0,
            rmctrl_access_right: 0,
            reserved0: 0,
        };
        ctrl_hdr.encode(&mut ByteWriter::new(
            rpc_scratch
                .get_mut(..RmControlHeader::SIZE)
                .ok_or(Error::BufferTooSmall)?,
        ))?;
        copy_bytes(
            rpc_scratch
                .get_mut(RmControlHeader::SIZE..tx_len)
                .ok_or(Error::BufferTooSmall)?,
            params,
        );

        let (rpc_res, reply_len) = self.rpc_call(
            regs,
            mem,
            clock,
            staging,
            RpcFunction::GspRmControl,
            rpc_scratch,
            tx_len,
            timeout_ms,
        )?;
        if rpc_res != 0 {
            return Ok((rpc_res, 0));
        }
        if reply_len < RmControlHeader::SIZE {
            return Err(Error::InvalidEncoding);
        }
        let reply_hdr = RmControlHeader::decode(&mut ByteView::new(
            rpc_scratch
                .get(..RmControlHeader::SIZE)
                .ok_or(Error::BufferTooSmall)?,
        ))?;
        let avail = reply_len.saturating_sub(RmControlHeader::SIZE);
        let copied = if reply_hdr.status == 0 && !params.is_empty() && avail >= params.len() {
            copy_bytes(
                params,
                rpc_scratch
                    .get(RmControlHeader::SIZE..RmControlHeader::SIZE + params.len())
                    .ok_or(Error::BufferTooSmall)?,
            );
            params.len()
        } else {
            0
        };
        Ok((reply_hdr.status, copied))
    }

    /// Executes `RpcFunction::GspRmAlloc` (`103`, 32-byte `rpc_gsp_rm_alloc_v03_00`).
    #[allow(clippy::too_many_arguments)]
    pub fn rm_alloc<C: Clock>(
        &mut self,
        regs: &mut impl MsgqRegs,
        mem: &mut impl MsgqMem,
        clock: &C,
        staging: &mut [u8],
        rpc_scratch: &mut [u8],
        h_client: u32,
        h_parent: u32,
        h_object: u32,
        h_class: u32,
        params: &mut [u8],
        timeout_ms: u32,
    ) -> Result<u32> {
        let tx_len = RmAllocHeader::SIZE
            .checked_add(params.len())
            .ok_or(Error::BufferTooSmall)?;
        if rpc_scratch.len() < tx_len {
            return Err(Error::BufferTooSmall);
        }
        let alloc_hdr = RmAllocHeader {
            h_client,
            h_parent,
            h_object,
            h_class,
            status: 0,
            params_size: params.len() as u32,
            flags: 0,
            reserved: [0; 4],
        };
        alloc_hdr.encode(&mut ByteWriter::new(
            rpc_scratch
                .get_mut(..RmAllocHeader::SIZE)
                .ok_or(Error::BufferTooSmall)?,
        ))?;
        copy_bytes(
            rpc_scratch
                .get_mut(RmAllocHeader::SIZE..tx_len)
                .ok_or(Error::BufferTooSmall)?,
            params,
        );

        let (rpc_res, reply_len) = self.rpc_call(
            regs,
            mem,
            clock,
            staging,
            RpcFunction::GspRmAlloc,
            rpc_scratch,
            tx_len,
            timeout_ms,
        )?;
        if rpc_res != 0 {
            return Ok(rpc_res);
        }
        if reply_len < RmAllocHeader::SIZE {
            return Err(Error::InvalidEncoding);
        }
        let reply_hdr = RmAllocHeader::decode(&mut ByteView::new(
            rpc_scratch
                .get(..RmAllocHeader::SIZE)
                .ok_or(Error::BufferTooSmall)?,
        ))?;
        let avail = reply_len.saturating_sub(RmAllocHeader::SIZE);
        if reply_hdr.status == 0 && !params.is_empty() && avail >= params.len() {
            copy_bytes(
                params,
                rpc_scratch
                    .get(RmAllocHeader::SIZE..RmAllocHeader::SIZE + params.len())
                    .ok_or(Error::BufferTooSmall)?,
            );
        }
        Ok(reply_hdr.status)
    }

    /// Executes `RpcFunction::Free` (`10`, 16-byte `rpc_free_v03_00`).
    #[allow(clippy::too_many_arguments)]
    pub fn rm_free<C: Clock>(
        &mut self,
        regs: &mut impl MsgqRegs,
        mem: &mut impl MsgqMem,
        clock: &C,
        staging: &mut [u8],
        h_client: u32,
        h_parent: u32,
        h_object: u32,
        timeout_ms: u32,
    ) -> Result<u32> {
        let mut buf = [0u8; RmFreeParams::SIZE];
        let req = RmFreeParams {
            h_root: h_client,
            h_object_parent: h_parent,
            h_object_old: h_object,
            status: 0,
        };
        req.encode(&mut ByteWriter::new(&mut buf))?;
        let (rpc_res, reply_len) = self.rpc_call(
            regs,
            mem,
            clock,
            staging,
            RpcFunction::Free,
            &mut buf,
            RmFreeParams::SIZE,
            timeout_ms,
        )?;
        if rpc_res != 0 {
            return Ok(rpc_res);
        }
        if reply_len < RmFreeParams::SIZE {
            return Err(Error::InvalidEncoding);
        }
        let reply = RmFreeParams::decode(&mut ByteView::new(&buf))?;
        Ok(reply.status)
    }
}

// ---------------------------------------------------------------------------
// Typed R620 Subdevice Control Codecs
// ---------------------------------------------------------------------------

/// Maximum FIFO device info table engines captured in `FifoEngineTable`.
pub const MAX_FIFO_ENGINES: usize = 32;

/// One decoded engine entry from `NV2080_CTRL_CMD_FIFO_GET_DEVICE_INFO_TABLE` (`0x2080_1112`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(C)]
pub struct FifoEngineEntry {
    pub rm_engine_type: u32,
    pub runlist: u32,
    pub runlist_pri_base: u32,
    pub chram_pri_base: u32,
    pub is_host_driven: u32,
    pub num_pbdmas: u32,
    pub pbdma_ids: [u32; 2],
    pub engine_name: [u8; 16],
}

/// Decodes one page of `NV2080_CTRL_FIFO_GET_DEVICE_INFO_TABLE_PARAMS` (`0xD8C` bytes)
/// into `out[start..]`. Returns `(entries_decoded, b_more)`.
pub fn decode_fifo_device_info_page(
    buf: &[u8],
    out: &mut [FifoEngineEntry],
    start: usize,
) -> Result<(usize, bool)> {
    if buf.len() < ctrl::LEN_FIFO_GET_DEVICE_INFO_TABLE {
        return Err(Error::BufferTooSmall);
    }
    let num = (rd32_le(buf, 4) as usize).min(ctrl::FIFO_DEVICE_INFO_MAX_ENTRIES);
    let b_more = buf.get(8).copied().unwrap_or(0) != 0;
    let mut written = 0usize;
    for i in 0..num {
        let Some(slot) = out.get_mut(start + written) else {
            break;
        };
        let e = ctrl::FIFO_DEVICE_INFO_ENTRIES_OFF + i * ctrl::FIFO_DEVICE_INFO_ENTRY_BYTES;
        let mut entry = FifoEngineEntry {
            rm_engine_type: rd32_le(buf, e + 2 * 4),
            runlist: rd32_le(buf, e + 3 * 4),
            runlist_pri_base: rd32_le(buf, e + 11 * 4),
            is_host_driven: rd32_le(buf, e + 12 * 4),
            chram_pri_base: rd32_le(buf, e + 14 * 4),
            pbdma_ids: [rd32_le(buf, e + 72), rd32_le(buf, e + 76)],
            num_pbdmas: rd32_le(buf, e + 88),
            engine_name: [0; 16],
        };
        copy_bytes(
            &mut entry.engine_name,
            buf.get(e + 92..e + 108).unwrap_or(&[]),
        );
        if let Some(last) = entry.engine_name.last_mut() {
            *last = 0;
        }
        *slot = entry;
        written += 1;
    }
    Ok((written, b_more))
}

/// Decoded key GR0 context & global buffer sizes from
/// `NV2080_CTRL_CMD_INTERNAL_STATIC_KGR_GET_CONTEXT_BUFFERS_INFO` (`0x2080_0a32`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Gr0BufferSizes {
    pub main_size: u32,
    pub main_align: u32,
    pub pm_size: u32,
    pub patch_size: u32,
    pub bundle_cb_size: u32,
    pub pagepool_size: u32,
    pub attrib_cb_size: u32,
    pub rtv_cb_size: u32,
    pub fecs_event_size: u32,
    pub _pad: u32,
}

/// Decodes GR0's context & global buffer table from `0x2080_0a32` (`0x680` bytes).
pub fn decode_gr0_context_buffers(buf: &[u8]) -> Result<Gr0BufferSizes> {
    if buf.len() < 0x1A * 8 {
        return Err(Error::BufferTooSmall);
    }
    let sz = |idx: usize| rd32_le(buf, idx * 8);
    let al = |idx: usize| rd32_le(buf, idx * 8 + 4);
    Ok(Gr0BufferSizes {
        main_size: sz(0x00),
        main_align: al(0x00),
        pm_size: sz(0x09),
        patch_size: sz(0x10),
        bundle_cb_size: sz(0x11),
        pagepool_size: sz(0x12),
        attrib_cb_size: sz(0x13),
        rtv_cb_size: sz(0x14),
        fecs_event_size: sz(0x17),
        _pad: 0,
    })
}

/// Decoded `NV2080_CTRL_INTERNAL_DISPLAY_GET_STATIC_INFO_PARAMS` (`0x2080_0a01`, 32 B).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(C)]
pub struct DisplayStaticInfo {
    pub fe_hw_sys_cap: u32,
    pub window_present_mask: u32,
    pub num_heads: u32,
    pub i2c_port: u32,
    pub internal_disp_active_mask: u32,
    pub edp_mask: u32,
    pub num_disp_channels: u32,
    pub external_mux_supported: u8,
    pub internal_mux_supported: u8,
    pub _pad: [u8; 2],
}

pub fn decode_display_static_info(buf: &[u8]) -> Result<DisplayStaticInfo> {
    if buf.len() < ctrl::LEN_INTERNAL_DISPLAY_GET_STATIC_INFO {
        return Err(Error::BufferTooSmall);
    }
    Ok(DisplayStaticInfo {
        fe_hw_sys_cap: rd32_le(buf, 0x00),
        window_present_mask: rd32_le(buf, 0x04),
        num_heads: rd32_le(buf, 0x08),
        i2c_port: rd32_le(buf, 0x0C),
        internal_disp_active_mask: rd32_le(buf, 0x10),
        edp_mask: rd32_le(buf, 0x14),
        external_mux_supported: buf.get(0x18).copied().unwrap_or(0),
        internal_mux_supported: buf.get(0x19).copied().unwrap_or(0),
        num_disp_channels: rd32_le(buf, 0x1C),
        _pad: [0; 2],
    })
}

/// Decodes P-state number (`0..=15`) from `NV2080_CTRL_CMD_PERF_GET_CURRENT_PSTATE` bitmask.
#[inline]
pub const fn decode_current_pstate(mask: u32) -> Option<u32> {
    if mask == 0 {
        return None;
    }
    let idx = mask.trailing_zeros();
    if idx <= 15 { Some(idx) } else { None }
}

/// Encodes `NV2080_CTRL_CMD_THERMAL_SYSTEM_EXECUTE_V2` (`0x2080_0513`, 1432 B)
/// with two instructions:
/// 0. `GET_INFO_SENSORS_AVAILABLE` (`0x0500`)
/// 1. `GET_STATUS_SENSOR_READING` (`0x1500`) for `sensor_index`
pub fn encode_thermal_system_read_req(buf: &mut [u8], sensor_index: u32) -> Result<()> {
    zero_bytes(
        buf.get_mut(..ctrl::LEN_THERMAL_SYSTEM_EXECUTE_V2)
            .ok_or(Error::BufferTooSmall)?,
    );
    // Header (24 bytes):
    //   +0x00 clientAPIVersion = 1
    //   +0x04 clientAPIRevision = 0
    //   +0x08 clientInstructionSizeOf = 44 (3*4 + 8*4)
    //   +0x0C executeFlags = 1 (IGNORE_FAIL)
    //   +0x10 successfulInstructions = 0
    //   +0x14 instructionListSize = 2
    wr32_le(buf, 0x00, 1);
    wr32_le(buf, 0x04, 0);
    wr32_le(buf, 0x08, 44);
    wr32_le(buf, 0x0C, 1);
    wr32_le(buf, 0x14, 2);
    // Instruction 0 @ +0x18: opcode @ +8 = 0x0500 (SENSORS_AVAILABLE)
    wr32_le(buf, 0x18 + 8, 0x0000_0500);
    // Instruction 1 @ +0x18 + 44: opcode @ +8 = 0x1500 (SENSOR_READING), operand0 = sensor_index
    let i1 = 0x18 + 44;
    wr32_le(buf, i1 + 8, 0x0000_1500);
    wr32_le(buf, i1 + 12, sensor_index);
    Ok(())
}

/// Decodes `(sensors_available, sensor_temp_millic)` from `NV2080_CTRL_CMD_THERMAL_SYSTEM_EXECUTE_V2`.
pub fn decode_thermal_system_read(buf: &[u8]) -> (u32, Option<i32>) {
    if buf.len() < 0x18 + 88 {
        return (0, None);
    }
    let i0 = 0x18;
    let sensors = if rd32_le(buf, i0) == 0 && rd32_le(buf, i0 + 4) != 0 {
        rd32_le(buf, i0 + 12)
    } else {
        0
    };
    let i1 = 0x18 + 44;
    let temp_mc = if rd32_le(buf, i1) == 0 && rd32_le(buf, i1 + 4) != 0 {
        // `NV2080_CTRL_THERMAL_SYSTEM_GET_STATUS_SENSOR_READING` returns signed Celsius (integer or S24.8?
        // Stock RM returns integer Celsius in `value` for legacy thermal system execute; handle both ranges cleanly).
        let raw = rd32_le(buf, i1 + 16) as i32;
        if (-40..=150).contains(&raw) && raw != 0 {
            Some(raw * 1000)
        } else {
            let fxp_mc = (i64::from(raw) * 1000) >> 8;
            if (-40_000..=150_000).contains(&fxp_mc) && fxp_mc != 0 {
                Some(fxp_mc as i32)
            } else {
                None
            }
        }
    } else {
        None
    };
    (sensors, temp_mc)
}

/// Decodes primary GPU thermal channel index from `0x2080_853a` (`THERMAL_CHANNEL_GET_INFO`).
pub fn parse_thermal_channel_info(buf: &[u8]) -> Option<u8> {
    if buf.len() < 0x28 {
        return None;
    }
    let pri_avg = buf.get(0x24).copied().unwrap_or(0xFF);
    if pri_avg < 32 {
        return Some(pri_avg);
    }
    let pri_max = buf.get(0x25).copied().unwrap_or(0xFF);
    if pri_max < 32 {
        return Some(pri_max);
    }
    let mask = rd32_le(buf, 0x04);
    if mask != 0 {
        Some(mask.trailing_zeros() as u8)
    } else {
        None
    }
}

/// Encodes `0x2080_853b` (`THERMAL_CHANNEL_GET_STATUS`) request for channel `ch`.
pub fn encode_thermal_channel_status_req(buf: &mut [u8], ch: u8) -> Result<()> {
    if ch >= 32 {
        return Err(Error::BufferTooSmall);
    }
    zero_bytes(
        buf.get_mut(..ctrl::LEN_THERMAL_CHANNEL_GET_STATUS)
            .ok_or(Error::BufferTooSmall)?,
    );
    wr32_le(buf, 0x00, 1);
    wr32_le(buf, 0x04, 1u32 << ch);
    Ok(())
}

/// Decodes GPU temperature in millidegrees Celsius (S24.8 -> mC) from `0x2080_853b`.
pub fn decode_thermal_channel_status_mc(buf: &[u8], ch: u8) -> Option<i32> {
    if ch >= 32 || buf.len() < 0x28 + (ch as usize + 1) * 0x38 {
        return None;
    }
    let raw = rd32_le(buf, 0x28 + (ch as usize) * 0x38 + 4) as i32;
    let mc = (i64::from(raw) * 1000) >> 8;
    if (-40_000..=150_000).contains(&mc) && mc != 0 {
        Some(mc as i32)
    } else {
        None
    }
}

/// Encodes `0x2080_9004` (`CLK_GET_INFO_V2`) request for `GPCCLK` and `MCLK`.
pub fn encode_clk_get_info_v2_req(buf: &mut [u8]) -> Result<()> {
    zero_bytes(
        buf.get_mut(..ctrl::LEN_CLK_GET_INFO_V2)
            .ok_or(Error::BufferTooSmall)?,
    );
    wr32_le(buf, 0x00, 0);
    wr32_le(buf, 0x04, 2);
    wr32_le(buf, 8 + 4, ctrl::CLK_DOMAIN_GPCCLK);
    wr32_le(buf, 8 + 48 + 4, ctrl::CLK_DOMAIN_MCLK);
    Ok(())
}

/// Decodes `(gpc_mhz, mem_mhz)` from `0x2080_9004` (`CLK_GET_INFO_V2`).
pub fn decode_clk_get_info_v2(buf: &[u8]) -> (Option<u32>, Option<u32>) {
    if buf.len() < 8 {
        return (None, None);
    }
    let count = (rd32_le(buf, 0x04) as usize).min(32);
    let mut gpc = None;
    let mut mem = None;
    for i in 0..count {
        let base = 8 + i * 48;
        if base + 12 > buf.len() {
            break;
        }
        let dom = rd32_le(buf, base + 4);
        let khz = rd32_le(buf, base + 8);
        if khz == 0 {
            continue;
        }
        let mhz = khz / 1000;
        if dom == ctrl::CLK_DOMAIN_GPCCLK && mhz > 0 {
            gpc = Some(mhz);
        } else if dom == ctrl::CLK_DOMAIN_MCLK && mhz > 0 {
            mem = Some(mhz);
        }
    }
    (gpc, mem)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::msgq::{
        encode_element, gsp_msgq_head, gsp_msgq_tail, gsp_queue_head, gsp_queue_tail,
    };
    use crate::wpr::MsgqTxHeaderV2;
    use core::cell::Cell;

    struct TestClock(Cell<u64>);
    impl Clock for TestClock {
        fn now_ns(&self) -> u64 {
            self.0.get()
        }
        fn delay_us(&self, us: u32) {
            self.0.set(self.0.get() + u64::from(us) * 1000);
        }
        fn sleep_us(&self, us: u32) {
            self.0.set(self.0.get() + u64::from(us) * 1000);
        }
    }

    struct LoopbackRegs {
        tx_head: u32,
        tx_tail: u32,
        rx_head: u32,
        rx_tail: u32,
    }

    impl MsgqRegs for LoopbackRegs {
        fn read(&mut self, reg: usize) -> u32 {
            match reg {
                r if r == gsp_queue_head(0) => self.tx_head,
                r if r == gsp_queue_tail(0) => self.tx_tail,
                r if r == gsp_msgq_head(0) => self.rx_head,
                r if r == gsp_msgq_tail(0) => self.rx_tail,
                _ => 0,
            }
        }
        fn write(&mut self, reg: usize, value: u32) {
            match reg {
                r if r == gsp_queue_head(0) => self.tx_head = value,
                r if r == gsp_queue_tail(0) => self.tx_tail = value,
                r if r == gsp_msgq_head(0) => self.rx_head = value,
                r if r == gsp_msgq_tail(0) => self.rx_tail = value,
                _ => {}
            }
        }
    }

    struct LoopbackMem<'a> {
        cmdq: &'a mut [u8],
        statq: &'a mut [u8],
    }

    impl MsgqMem for LoopbackMem<'_> {
        fn read_status(&mut self, offset: u32, dst: &mut [u8]) -> bool {
            let off = offset as usize;
            let Some(src) = self.statq.get(off..off + dst.len()) else {
                return false;
            };
            dst.copy_from_slice(src);
            true
        }
        fn write_status_u32(&mut self, offset: u32, value: u32) -> bool {
            wr32_le(self.statq, offset as usize, value);
            true
        }
        fn write_command(&mut self, offset: u32, src: &[u8]) -> bool {
            let off = offset as usize;
            let Some(dst) = self.cmdq.get_mut(off..off + src.len()) else {
                return false;
            };
            dst.copy_from_slice(src);
            true
        }
    }

    #[test]
    fn rm_control_roundtrip_over_msgq_v2() -> Result<()> {
        let mut cmdq = [0u8; 4 * 4096];
        let mut statq = [0u8; 4 * 4096];
        let mut regs = LoopbackRegs {
            tx_head: 0,
            tx_tail: 0,
            rx_head: 0,
            rx_tail: 0,
        };
        let mut mq = MsgqV2::new();
        assert_eq!(
            mq.tx_create(
                &mut regs,
                4 * 4096,
                4096,
                4,
                12,
                gsp_queue_head(0),
                gsp_queue_tail(0),
                |h| {
                    let Some(dst) = cmdq.get_mut(..h.len()) else {
                        return false;
                    };
                    dst.copy_from_slice(h);
                    true
                }
            ),
            0
        );
        let peer_hdr = MsgqTxHeaderV2::new(4 * 4096, 4096, 4096);
        assert_eq!(
            mq.rx_link(
                &mut regs,
                &peer_hdr,
                4 * 4096,
                4096,
                gsp_msgq_head(0),
                gsp_msgq_tail(0)
            ),
            0
        );

        // Pre-populate statq with:
        //   slot 0: an unrelated async event (must be skipped)
        //   slot 1: the real GSP_RM_CONTROL reply for seq=7 returning P-state mask 1<<8 (P8)
        let mut evt_payload = [0u8; GspRpcHeader::SIZE];
        let evt_hdr = GspRpcHeader::new(RpcFunction::GspInitDone, 0, 0);
        evt_hdr.encode(&mut ByteWriter::new(&mut evt_payload))?;
        encode_element(
            statq.get_mut(4096..8192).ok_or(Error::BufferTooSmall)?,
            NVDM_TYPE_RM_RPC,
            &evt_payload,
        )?;

        let mut rep_payload = [0u8; GspRpcHeader::SIZE + RmControlHeader::SIZE + 4];
        let mut rep_rpc =
            GspRpcHeader::new(RpcFunction::GspRmControl, 7, RmControlHeader::SIZE + 4);
        rep_rpc.rpc_result = 0;
        rep_rpc.rpc_result_private = 0;
        rep_rpc.encode(&mut ByteWriter::new(
            rep_payload
                .get_mut(..GspRpcHeader::SIZE)
                .ok_or(Error::BufferTooSmall)?,
        ))?;
        let rep_ctrl = RmControlHeader {
            h_client: 0xC200_0007,
            h_object: 0xABCD_2080,
            cmd: ctrl::PERF_GET_CURRENT_PSTATE,
            status: 0,
            params_size: 4,
            rmapi_rpc_flags: 0,
            rmctrl_flags: 0,
            rmctrl_access_right: 0,
            reserved0: 0,
        };
        rep_ctrl.encode(&mut ByteWriter::new(
            rep_payload
                .get_mut(GspRpcHeader::SIZE..GspRpcHeader::SIZE + RmControlHeader::SIZE)
                .ok_or(Error::BufferTooSmall)?,
        ))?;
        wr32_le(
            &mut rep_payload,
            GspRpcHeader::SIZE + RmControlHeader::SIZE,
            1 << 8,
        );
        encode_element(
            statq.get_mut(8192..12288).ok_or(Error::BufferTooSmall)?,
            NVDM_TYPE_RM_RPC,
            &rep_payload,
        )?;
        regs.rx_head = 2;

        let mut client = GspRmClient::new(mq, 7);
        let clock = TestClock(Cell::new(0));
        let mut staging = [0u8; ELEMENT_SIZE_MAX as usize];
        let mut scratch = [0u8; 256];
        let mut pstate_buf = [0u8; 4];
        let mut mem = LoopbackMem {
            cmdq: &mut cmdq,
            statq: &mut statq,
        };
        let (st, copied) = client.rm_control(
            &mut regs,
            &mut mem,
            &clock,
            &mut staging,
            &mut scratch,
            0xC200_0007,
            0xABCD_2080,
            ctrl::PERF_GET_CURRENT_PSTATE,
            &mut pstate_buf,
            1000,
        )?;
        assert_eq!(st, 0);
        assert_eq!(copied, 4);
        assert_eq!(
            decode_current_pstate(u32::from_le_bytes(pstate_buf)),
            Some(8)
        );
        assert_eq!(regs.tx_head, 1);
        assert_eq!(regs.rx_tail, 2);
        // Verify outbound command carried R620 header_version @ +0, signature @ +4, function=76 @ +12.
        let sent = cmdq
            .get(4096 + ELEM_HDR_BYTES..)
            .ok_or(Error::UnexpectedEof)?;
        assert_eq!(rd32_le(sent, 0), crate::rpc::GSP_RPC_HEADER_VERSION);
        assert_eq!(rd32_le(sent, 4), crate::rpc::GSP_RPC_SIGNATURE);
        assert_eq!(rd32_le(sent, 12), RpcFunction::GspRmControl as u32);
        Ok(())
    }

    #[test]
    fn fifo_device_info_and_codecs() -> Result<()> {
        let mut page = [0u8; ctrl::LEN_FIFO_GET_DEVICE_INFO_TABLE];
        wr32_le(&mut page, 4, 1); // numEntries = 1
        if let Some(b) = page.get_mut(8) {
            *b = 0; // bMore = false
        }
        let e = ctrl::FIFO_DEVICE_INFO_ENTRIES_OFF;
        wr32_le(&mut page, e + 2 * 4, 1); // RM_ENGINE_TYPE_GR0
        wr32_le(&mut page, e + 3 * 4, 0); // runlist 0
        wr32_le(&mut page, e + 11 * 4, 0x00D0_0000); // runlist pri base
        wr32_le(&mut page, e + 12 * 4, 1); // host-driven
        wr32_le(&mut page, e + 88, 1); // numPbdmas
        page.get_mut(e + 92..e + 95)
            .ok_or(Error::BufferTooSmall)?
            .copy_from_slice(b"GR0");

        let mut entries = [FifoEngineEntry::default(); 4];
        let (n, more) = decode_fifo_device_info_page(&page, &mut entries, 0)?;
        assert_eq!(n, 1);
        assert!(!more);
        assert_eq!(entries[0].rm_engine_type, 1);
        assert_eq!(entries[0].runlist_pri_base, 0x00D0_0000);
        assert!(entries[0].engine_name.starts_with(b"GR0\0"));

        let mut th = [0u8; ctrl::LEN_THERMAL_SYSTEM_EXECUTE_V2];
        encode_thermal_system_read_req(&mut th, 0)?;
        // Simulate 42 C reading on sensor 0
        wr32_le(&mut th, 0x18 + 4, 1);
        wr32_le(&mut th, 0x18 + 12, 2);
        wr32_le(&mut th, 0x18 + 44 + 4, 1);
        wr32_le(&mut th, 0x18 + 44 + 16, 42);
        assert_eq!(decode_thermal_system_read(&th), (2, Some(42_000)));
        Ok(())
    }
}
