//! MSGQ v2.0 transport for GSP-RM 620+: MCTP/NVDM-framed multi-element queue
//! transport (no encryption) carrying either legacy VRPC (`NVDM_TYPE_RM_RPC`) or
//! GMCAPI (`NVDM_TYPE_GMCAPI`) payloads, plus the NVKV encoder/decoder used for
//! `GMCAPI_CMD_GSP_INIT` system info and static configuration responses.
//!
//! Wire layout matches stock 620.70.10 `GSP_MSG_QUEUE_ELEMENT`
//! (`message_queue_priv.h`), `msgqTxHeader` (`msgq_priv.h`, `msgq.c`),
//! `mctp_format.h`, `gmcapi_base.h`, `gmcapi_system_info.h`,
//! `gmcapi_gsp_config.h`, and `nvkv.h`/`nvkv.c`. Multi-element queue framing
//! and NVKV codec are ported from `nvdriver` (`msgq_gmc.rs`, `nvkv.rs`,
//! `gsp_gmc.rs`).

use crate::wpr::MsgqTxHeaderV2;
use volt_core::{Error, Result};
use volt_hal::MmioRegion;

/// `MCTP_MAGIC` (`"MCTP"`).
pub const MCTP_MAGIC: u32 = 0x4D43_5450;
/// `MCTP_MAGIC_SEEN` (`"SEEN"`), written to consumed status queue head slots.
pub const MCTP_MAGIC_SEEN: u32 = 0x5345_454E;
/// NVIDIA PCI vendor ID in NVDM-over-MCTP headers.
pub const MCTP_VENDOR_NV: u32 = 0x10DE;

/// `NVDM_TYPE_RM_RPC`.
pub const NVDM_TYPE_RM_RPC: u32 = 0x25;
/// `NVDM_TYPE_GMCAPI`.
pub const NVDM_TYPE_GMCAPI: u32 = 0x26;

/// Size of the no-encryption element prefix in bytes:
/// `mctpMagic + mctpPayloadSize + mctpHeader + nvdmHeader + nvdmPayloadSize + reserved`.
pub const ELEM_HDR_BYTES: usize = 24;
/// One queue slot (`queueElementSizeMin`).
pub const ELEMENT_SIZE_MIN: u32 = 0x1000;
/// Maximum single record size across multiple slots (`queueElementSizeMax`, 64 KiB).
pub const ELEMENT_SIZE_MAX: u32 = 0x1_0000;

/// `MSGQ_MSG_SIZE_MIN`.
pub const MSGQ_MSG_SIZE_MIN: u32 = 16;
/// `MSGQ_META_MIN_ALIGN` / `MSGQ_META_MAX_ALIGN` (log2).
pub const MSGQ_META_MIN_ALIGN: u32 = 3;
pub const MSGQ_META_MAX_ALIGN: u32 = 12;

/// `GMCAPI_CMD_GSP_INIT` (`GMCAPI_ID(GSP_MGMT=1, 1)`).
pub const GMCAPI_CMD_GSP_INIT: u32 = 0x0001_0001;
/// `GMCAPI_CMD_EXEC_GENERIC_BOOTLOADER` (`GMCAPI_ID(GSP_MGMT=1, 2)`).
pub const GMCAPI_CMD_EXEC_GENERIC_BOOTLOADER: u32 = 0x0001_0002;
/// `GMCAPI_CMD_EXEC_HS_BINARY` (`GMCAPI_ID(GSP_MGMT=1, 3)`).
pub const GMCAPI_CMD_EXEC_HS_BINARY: u32 = 0x0001_0003;
/// `GMCAPI_CMD_GSP_SUSPEND` (`GMCAPI_ID(GSP_MGMT=1, 4)`).
pub const GMCAPI_CMD_GSP_SUSPEND: u32 = 0x0001_0004;
/// `GMCAPI_CMD_GSP_RESUME_DONE` (`GMCAPI_ID(GSP_MGMT=1, 5)`).
pub const GMCAPI_CMD_GSP_RESUME_DONE: u32 = 0x0001_0005;

/// `GMCAPI_HEADER_COMMAND_FLAGS_RESPONSE`.
pub const GMCAPI_FLAG_RESPONSE: u32 = 0x0100_0000;
/// `sizeof(GMCAPI_HEADER)`.
pub const GMCAPI_HDR_BYTES: usize = 40;
/// Standard `maxResponseSize` for `GMCAPI_CMD_GSP_INIT` (48 KiB).
pub const GSP_INIT_MAX_RESPONSE: u32 = 48 * 1024;

/// `NV_PGSP_QUEUE_HEAD(i)` / `TAIL(i)` / `MSGQ_HEAD(i)` / `TAIL(i)` (`dev_gsp.h`, stride 8).
pub const fn gsp_queue_head(i: u32) -> usize {
    0x0011_0C00 + (i as usize) * 8
}
pub const fn gsp_queue_tail(i: u32) -> usize {
    0x0011_0C04 + (i as usize) * 8
}
pub const fn gsp_msgq_head(i: u32) -> usize {
    0x0011_0C80 + (i as usize) * 8
}
pub const fn gsp_msgq_tail(i: u32) -> usize {
    0x0011_0C84 + (i as usize) * 8
}

/// Builds an MCTP transport header dword: SOM=EOM=1, version 1, rest 0
/// (`mctpCreateTransportHeader(1,1,0,0,0)`).
pub const fn mctp_transport_header() -> u32 {
    1 | (1 << 30) | (1 << 31)
}

/// Builds an NVDM-over-MCTP header dword for `nvdm_type`
/// (`mctpCreateNvdmHeader`: vendor-PCI 0x7E, vendor-id NVIDIA 0x10DE).
pub const fn nvdm_header(nvdm_type: u32) -> u32 {
    0x7E | (MCTP_VENDOR_NV << 8) | ((nvdm_type & 0xFF) << 24)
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

/// Encodes one no-encryption queue element into `slot` (zero-filled to `slot.len()`).
///
/// `payload` is the NVDM payload (VRPC header + params, or GMCAPI header + data);
/// `nvdm_payload_size` written into the element is `payload.len()`.
/// Returns the number of bytes occupied (`ELEM_HDR_BYTES + payload.len()`).
pub fn encode_element(slot: &mut [u8], nvdm_type: u32, payload: &[u8]) -> Result<usize> {
    let total = ELEM_HDR_BYTES + payload.len();
    if slot.len() < total {
        return Err(Error::BufferTooSmall);
    }
    zero_bytes(slot);
    wr32_le(slot, 0, MCTP_MAGIC);
    wr32_le(slot, 4, total as u32); // mctpPayloadSize = hdrSize(24) + size
    wr32_le(slot, 8, mctp_transport_header());
    wr32_le(slot, 12, nvdm_header(nvdm_type));
    wr32_le(slot, 16, payload.len() as u32); // nvdmPayloadSize
    wr32_le(slot, 20, 0); // reserved
    copy_bytes(
        slot.get_mut(ELEM_HDR_BYTES..total)
            .ok_or(Error::BufferTooSmall)?,
        payload,
    );
    Ok(total)
}

/// Decoded queue element view.
#[derive(Debug)]
pub struct Element<'a> {
    pub nvdm_type: u32,
    pub payload: &'a [u8],
}

/// Decodes one no-encryption queue element (single- or multi-element staged copy) from `slot`.
pub fn decode_element(slot: &[u8]) -> Result<Element<'_>> {
    if slot.len() < ELEM_HDR_BYTES {
        return Err(Error::BufferTooSmall);
    }
    if rd32_le(slot, 0) != MCTP_MAGIC {
        return Err(Error::InvalidEncoding);
    }
    let mctp_payload_size = rd32_le(slot, 4) as usize;
    let nvdm_payload_size = rd32_le(slot, 16) as usize;
    if mctp_payload_size < ELEM_HDR_BYTES
        || mctp_payload_size > slot.len()
        || ELEM_HDR_BYTES + nvdm_payload_size > mctp_payload_size
    {
        return Err(Error::InvalidEncoding);
    }
    let nvdm_type = rd32_le(slot, 12) >> 24;
    Ok(Element {
        nvdm_type,
        payload: slot
            .get(ELEM_HDR_BYTES..ELEM_HDR_BYTES + nvdm_payload_size)
            .ok_or(Error::InvalidEncoding)?,
    })
}

/// Builds a `GMCAPI_HEADER` request into `out` (zero-filled), returns total bytes.
pub fn encode_gmcapi_request(
    out: &mut [u8],
    command: u32,
    sequence: u64,
    max_response: u32,
    data: &[u8],
) -> Result<usize> {
    let total = GMCAPI_HDR_BYTES + data.len();
    if out.len() < total {
        return Err(Error::BufferTooSmall);
    }
    zero_bytes(
        out.get_mut(..GMCAPI_HDR_BYTES)
            .ok_or(Error::BufferTooSmall)?,
    );
    wr32_le(out, 0, command);
    wr32_le(out, 4, data.len() as u32);
    out.get_mut(8..16)
        .ok_or(Error::BufferTooSmall)?
        .copy_from_slice(&sequence.to_le_bytes());
    wr32_le(out, 16, max_response);
    copy_bytes(
        out.get_mut(GMCAPI_HDR_BYTES..total)
            .ok_or(Error::BufferTooSmall)?,
        data,
    );
    Ok(total)
}

/// Writes just the 40-byte `GMCAPI_HEADER` at `out[0..40]` when request data is
/// already staged in place at `out[40..40 + data_len]`. Returns `40 + data_len`.
pub fn write_gmcapi_header_in_place(
    out: &mut [u8],
    command: u32,
    sequence: u64,
    data_len: u32,
    max_response: u32,
) -> Result<u32> {
    let total = GMCAPI_HDR_BYTES
        .checked_add(data_len as usize)
        .ok_or(Error::BufferTooSmall)?;
    if out.len() < total {
        return Err(Error::BufferTooSmall);
    }
    zero_bytes(
        out.get_mut(..GMCAPI_HDR_BYTES)
            .ok_or(Error::BufferTooSmall)?,
    );
    wr32_le(out, 0, command);
    wr32_le(out, 4, data_len);
    out.get_mut(8..16)
        .ok_or(Error::BufferTooSmall)?
        .copy_from_slice(&sequence.to_le_bytes());
    wr32_le(out, 16, max_response);
    Ok(total as u32)
}

/// Decoded `GMCAPI_HEADER` (fields relevant to requests and responses).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GmcapiHeader {
    pub command: u32,
    pub size: u32,
    pub sequence: u64,
    /// Request `max_response_size` or response `status` (same offset).
    pub union_word: u32,
    pub data_len: usize,
}

impl GmcapiHeader {
    pub fn decode(buf: &[u8]) -> Result<Self> {
        if buf.len() < GMCAPI_HDR_BYTES {
            return Err(Error::BufferTooSmall);
        }
        let size = rd32_le(buf, 4) as usize;
        if GMCAPI_HDR_BYTES + size > buf.len() {
            return Err(Error::InvalidEncoding);
        }
        let seq_bytes: [u8; 8] = buf
            .get(8..16)
            .ok_or(Error::BufferTooSmall)?
            .try_into()
            .map_err(|_| Error::BufferTooSmall)?;
        Ok(Self {
            command: rd32_le(buf, 0),
            size: size as u32,
            sequence: u64::from_le_bytes(seq_bytes),
            union_word: rd32_le(buf, 16),
            data_len: size,
        })
    }

    #[inline]
    pub const fn is_response(&self) -> bool {
        (self.command & GMCAPI_FLAG_RESPONSE) != 0
    }

    #[inline]
    pub const fn command_id(&self) -> u32 {
        self.command & 0x00FF_FFFF
    }
}

// ---------------------------------------------------------------------------
// MSGQ v2.0 multi-element ring transport (`msgq.c` + `message_queue_cpu.c`,
// ported from `nvdriver`'s `msgq_gmc.rs`).
// ---------------------------------------------------------------------------

/// Register access for MSGQ v2.0 monotonic head/tail counters.
pub trait MsgqRegs {
    fn read(&mut self, reg: usize) -> u32;
    fn write(&mut self, reg: usize, value: u32);
}

/// Adapter implementing `MsgqRegs` over any `volt_hal::MmioRegion`.
#[derive(Debug)]
pub struct MmioMsgqRegs<'a, M: MmioRegion>(pub &'a M);

impl<M: MmioRegion> MsgqRegs for MmioMsgqRegs<'_, M> {
    #[inline]
    fn read(&mut self, reg: usize) -> u32 {
        self.0.read32(reg).unwrap_or(0xFFFF_FFFF)
    }

    #[inline]
    fn write(&mut self, reg: usize, value: u32) {
        let _ = self.0.write32(reg, value);
    }
}

/// Backing-store DMA access for the command and status queues (offsets relative to each queue base).
pub trait MsgqMem {
    #[must_use]
    fn read_status(&mut self, offset: u32, dst: &mut [u8]) -> bool;
    #[must_use]
    fn write_status_u32(&mut self, offset: u32, value: u32) -> bool;
    #[must_use]
    fn write_command(&mut self, offset: u32, src: &[u8]) -> bool;
}

/// Errors from MSGQ v2.0 send/receive matching NVIDIA `message_queue_cpu.c`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MsgqError {
    /// `NV_ERR_INVALID_PARAM_STRUCT` (0x3a).
    InvalidParamStruct,
    /// `NV_ERR_BUSY_RETRY` (0x03).
    BusyRetry,
    /// `NV_ERR_INVALID_STATE` (0x40).
    InvalidState,
    /// `NV_ERR_NOT_READY` (0x55).
    NotReady,
    /// `NV_ERR_INVALID_DATA` (0x25).
    InvalidData,
    /// `NV_ERR_GENERIC` (0xffff).
    Generic,
    /// Backing-store memory copy failure.
    Memory,
}

impl MsgqError {
    pub const fn nv_status(self) -> u32 {
        match self {
            Self::InvalidParamStruct => 0x3A,
            Self::BusyRetry => 0x03,
            Self::InvalidState => 0x40,
            Self::NotReady => 0x55,
            Self::InvalidData => 0x25,
            Self::Generic | Self::Memory => 0xFFFF,
        }
    }
}

/// `gspMsgQueueBytesToElements`.
#[inline]
pub const fn bytes_to_elements(bytes: u32) -> u32 {
    bytes.div_ceil(ELEMENT_SIZE_MIN)
}

#[inline]
const fn align_up_u32(v: u32, a: u32) -> u32 {
    (v + a - 1) & !(a - 1)
}

/// `msgqMetadata`: one end of a MSGQ v2.0 queue pair (TX cmdq + RX statq).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MsgqV2 {
    pub tx: MsgqTxHeaderV2,
    reg_tx_head: usize,
    reg_tx_tail: usize,
    tx_write_ptr: u32,
    tx_read_ptr: u32,
    tx_free: u32,
    tx_linked: bool,
    pub rx: MsgqTxHeaderV2,
    reg_rx_head: usize,
    reg_rx_tail: usize,
    rx_write_ptr: u32,
    rx_read_ptr: u32,
    rx_avail: u32,
    rx_linked: bool,
}

impl MsgqV2 {
    pub const fn new() -> Self {
        Self {
            tx: MsgqTxHeaderV2 {
                version_major: 0,
                version_minor: 0,
                size: 0,
                msg_size: 0,
                msg_count: 0,
                entry_off: 0,
                reserved: [0; 3],
            },
            reg_tx_head: 0,
            reg_tx_tail: 0,
            tx_write_ptr: 0,
            tx_read_ptr: 0,
            tx_free: 0,
            tx_linked: false,
            rx: MsgqTxHeaderV2 {
                version_major: 0,
                version_minor: 0,
                size: 0,
                msg_size: 0,
                msg_count: 0,
                entry_off: 0,
                reserved: [0; 3],
            },
            reg_rx_head: 0,
            reg_rx_tail: 0,
            rx_write_ptr: 0,
            rx_read_ptr: 0,
            rx_avail: 0,
            rx_linked: false,
        }
    }

    /// `msgqTxCreate`: validates parameters, emits header via `write_header`, resets `reg_head` to 0.
    #[allow(clippy::too_many_arguments)]
    pub fn tx_create(
        &mut self,
        regs: &mut impl MsgqRegs,
        size: u32,
        msg_size: u32,
        hdr_align: u32,
        entry_align: u32,
        reg_head: usize,
        reg_tail: usize,
        write_header: impl FnOnce(&[u8; MsgqTxHeaderV2::SIZE]) -> bool,
    ) -> i32 {
        if self.tx_linked {
            return -1;
        }
        if msg_size < MSGQ_MSG_SIZE_MIN || msg_size > size {
            return -1;
        }
        if !(MSGQ_META_MIN_ALIGN..=MSGQ_META_MAX_ALIGN).contains(&hdr_align)
            || !(MSGQ_META_MIN_ALIGN..=MSGQ_META_MAX_ALIGN).contains(&entry_align)
        {
            return -1;
        }
        let entry_off = align_up_u32(MsgqTxHeaderV2::SIZE as u32, 1 << entry_align);
        if size < entry_off.wrapping_add(msg_size) {
            return -1;
        }
        self.tx = MsgqTxHeaderV2::new(size, msg_size, entry_off);
        self.tx_linked = true;
        self.tx_write_ptr = 0;
        self.tx_read_ptr = 0;
        self.rx_avail = 0;
        self.tx_free = self.tx.msg_count;
        self.reg_tx_head = reg_head;
        self.reg_tx_tail = reg_tail;

        let mut hdr_bytes = [0u8; MsgqTxHeaderV2::SIZE];
        hdr_bytes[0..2].copy_from_slice(&self.tx.version_major.to_le_bytes());
        hdr_bytes[2..4].copy_from_slice(&self.tx.version_minor.to_le_bytes());
        wr32_le(&mut hdr_bytes, 4, self.tx.size);
        wr32_le(&mut hdr_bytes, 8, self.tx.msg_size);
        wr32_le(&mut hdr_bytes, 12, self.tx.msg_count);
        wr32_le(&mut hdr_bytes, 16, self.tx.entry_off);
        if !write_header(&hdr_bytes) {
            return -1;
        }
        regs.write(reg_head, 0);
        0
    }

    /// Attaches TX state to an already-written `MsgqTxHeaderV2` (e.g. written during pre-boot
    /// before FSP lifted the PRI fence, or restored across calls using live `write_ptr`/`read_ptr`).
    pub fn tx_attach(
        &mut self,
        tx_hdr: MsgqTxHeaderV2,
        reg_head: usize,
        reg_tail: usize,
        write_ptr: u32,
        read_ptr: u32,
    ) -> i32 {
        if tx_hdr.version_major != MsgqTxHeaderV2::VERSION_MAJOR
            || tx_hdr.msg_size < MSGQ_MSG_SIZE_MIN
            || tx_hdr.msg_count == 0
            || tx_hdr.size < tx_hdr.entry_off.wrapping_add(tx_hdr.msg_size)
        {
            return -1;
        }
        let used = write_ptr.wrapping_sub(read_ptr);
        if used > tx_hdr.msg_count {
            return -1;
        }
        self.tx = tx_hdr;
        self.reg_tx_head = reg_head;
        self.reg_tx_tail = reg_tail;
        self.tx_write_ptr = write_ptr;
        self.tx_read_ptr = read_ptr;
        self.tx_free = tx_hdr.msg_count.wrapping_sub(used);
        self.tx_linked = true;
        0
    }

    /// `msgqRxLink` with the peer's `MsgqTxHeaderV2` already read from its backing store.
    pub fn rx_link(
        &mut self,
        regs: &mut impl MsgqRegs,
        their: &MsgqTxHeaderV2,
        size: u32,
        msg_size: u32,
        reg_head: usize,
        reg_tail: usize,
    ) -> i32 {
        if self.rx_linked {
            return -1;
        }
        if msg_size < MSGQ_MSG_SIZE_MIN {
            return -2;
        }
        if msg_size > size {
            return -3;
        }
        if !self.tx_linked {
            return -4;
        }
        self.rx = *their;
        if size < self.rx.entry_off.wrapping_add(msg_size) {
            return -6;
        }
        if self.rx.size != size {
            return -7;
        }
        if self.rx.msg_size != msg_size {
            return -8;
        }
        if self.rx.version_major != MsgqTxHeaderV2::VERSION_MAJOR {
            return -9;
        }
        if self.rx.msg_count != size.wrapping_sub(self.rx.entry_off) / msg_size {
            return -10;
        }
        if self.rx.entry_off < MsgqTxHeaderV2::SIZE as u32 || self.rx.entry_off > size - msg_size {
            return -12;
        }
        self.rx_linked = true;
        self.reg_rx_head = reg_head;
        self.reg_rx_tail = reg_tail;
        self.rx_read_ptr = 0;
        self.rx_write_ptr = 0;
        self.rx_avail = 0;
        regs.write(reg_tail, 0);
        0
    }

    /// Restores RX link state across separate FFI calls without resetting `reg_tail`.
    pub fn rx_attach(
        &mut self,
        their: &MsgqTxHeaderV2,
        size: u32,
        msg_size: u32,
        reg_head: usize,
        reg_tail: usize,
        read_ptr: u32,
    ) -> i32 {
        if !self.tx_linked
            || their.version_major != MsgqTxHeaderV2::VERSION_MAJOR
            || their.size != size
            || their.msg_size != msg_size
            || their.msg_count == 0
            || their.entry_off < MsgqTxHeaderV2::SIZE as u32
            || their.entry_off > size - msg_size
            || their.msg_count != size.wrapping_sub(their.entry_off) / msg_size
        {
            return -1;
        }
        self.rx = *their;
        self.reg_rx_head = reg_head;
        self.reg_rx_tail = reg_tail;
        self.rx_read_ptr = read_ptr;
        self.rx_write_ptr = read_ptr;
        self.rx_avail = 0;
        self.rx_linked = true;
        0
    }

    #[inline]
    pub const fn tx_write_ptr(&self) -> u32 {
        self.tx_write_ptr
    }

    #[inline]
    pub const fn tx_read_ptr(&self) -> u32 {
        self.tx_read_ptr
    }

    #[inline]
    pub const fn rx_read_ptr(&self) -> u32 {
        self.rx_read_ptr
    }

    #[inline]
    pub const fn rx_write_ptr(&self) -> u32 {
        self.rx_write_ptr
    }

    /// `msgqTxGetFreeSpace`.
    pub fn tx_free_space(&mut self, regs: &mut impl MsgqRegs) -> u32 {
        if !self.tx_linked {
            return 0;
        }
        let mut read = regs.read(self.reg_tx_tail);
        if self.tx_write_ptr.wrapping_sub(read) > self.tx.msg_count {
            read = if read == 0
                && self.tx_write_ptr.wrapping_sub(self.tx_read_ptr) == self.tx.msg_count
            {
                self.tx_write_ptr
            } else {
                self.tx_read_ptr
            };
        }
        self.tx_read_ptr = read;
        self.tx_free = self
            .tx
            .msg_count
            .wrapping_sub(self.tx_write_ptr.wrapping_sub(self.tx_read_ptr));
        self.tx_free
    }

    /// `msgqTxGetWriteBuffer`: byte offset of pending entry `n` in TX backing store.
    pub fn tx_write_buffer(&mut self, regs: &mut impl MsgqRegs, n: u32) -> Option<u32> {
        if !self.tx_linked || self.tx.msg_count == 0 {
            return None;
        }
        if n >= self.tx_free && n >= self.tx_free_space(regs) {
            return None;
        }
        let wp = self.tx_write_ptr.wrapping_add(n) % self.tx.msg_count;
        Some(
            self.tx
                .entry_off
                .wrapping_add(wp.wrapping_mul(self.tx.msg_size)),
        )
    }

    /// `msgqTxSubmitBuffers`.
    pub fn tx_submit(&mut self, regs: &mut impl MsgqRegs, n: u32) -> i32 {
        if !self.tx_linked {
            return -1;
        }
        if n > self.tx_free && n > self.tx_free_space(regs) {
            return -1;
        }
        let next = self.tx_write_ptr.wrapping_add(n);
        regs.write(self.reg_tx_head, next);
        self.tx_write_ptr = next;
        self.tx_free = self.tx_free.wrapping_sub(n);
        0
    }

    fn rx_write_from(&self, head: u32) -> u32 {
        if head.wrapping_sub(self.rx_read_ptr) > self.rx.msg_count {
            if head == 0 && self.rx_write_ptr.wrapping_sub(self.rx_read_ptr) == self.rx.msg_count {
                self.rx_read_ptr
            } else {
                self.rx_write_ptr
            }
        } else {
            head
        }
    }

    /// `msgqRxGetReadAvailable`.
    pub fn rx_available(&mut self, regs: &mut impl MsgqRegs) -> u32 {
        if !self.rx_linked {
            return 0;
        }
        let write = self.rx_write_from(regs.read(self.reg_rx_head));
        self.rx_write_ptr = write;
        self.rx_avail = self.rx_write_ptr.wrapping_sub(self.rx_read_ptr);
        self.rx_avail
    }

    /// `msgqRxGetReadBuffer`: byte offset of available entry `n` in RX backing store.
    pub fn rx_read_buffer(&mut self, regs: &mut impl MsgqRegs, n: u32) -> Option<u32> {
        if !self.rx_linked || self.rx.msg_count == 0 {
            return None;
        }
        if n >= self.rx_avail && n >= self.rx_available(regs) {
            return None;
        }
        let rp = self.rx_read_ptr.wrapping_add(n) % self.rx.msg_count;
        Some(
            self.rx
                .entry_off
                .wrapping_add(rp.wrapping_mul(self.rx.msg_size)),
        )
    }

    /// `msgqRxMarkConsumed`.
    pub fn rx_mark_consumed(&mut self, regs: &mut impl MsgqRegs, n: u32) -> i32 {
        if !self.rx_linked {
            return -1;
        }
        if n > self.rx_avail && n > self.rx_available(regs) {
            return -1;
        }
        self.rx_read_ptr = self.rx_read_ptr.wrapping_add(n);
        regs.write(self.reg_rx_tail, self.rx_read_ptr);
        self.rx_avail = self.rx_avail.wrapping_sub(n);
        0
    }
}

/// `GspMsgQueueSendCommand`: stages MCTP/NVDM header at `staging[0..24]` over the
/// payload already placed at `staging[24..24 + size]`, copies `bytes_to_elements(24 + size)`
/// 4 KiB slots into the command queue (handling ring wrap), and rings `QUEUE_HEAD`.
pub fn send_command(
    q: &mut MsgqV2,
    regs: &mut impl MsgqRegs,
    mem: &mut impl MsgqMem,
    staging: &mut [u8],
    nvdm_type: u32,
    size: u32,
    mut wait: impl FnMut() -> bool,
) -> core::result::Result<(), MsgqError> {
    let total = (ELEM_HDR_BYTES as u32)
        .checked_add(size)
        .ok_or(MsgqError::InvalidParamStruct)?;
    if total > ELEMENT_SIZE_MAX
        || staging.len() < (bytes_to_elements(total) * ELEMENT_SIZE_MIN) as usize
    {
        return Err(MsgqError::InvalidParamStruct);
    }
    let n = bytes_to_elements(total);
    let padded_bytes = (n * ELEMENT_SIZE_MIN) as usize;
    if padded_bytes > total as usize {
        let pad_slice = staging
            .get_mut(total as usize..padded_bytes)
            .ok_or(MsgqError::InvalidParamStruct)?;
        zero_bytes(pad_slice);
    }
    wr32_le(staging, 0, MCTP_MAGIC);
    wr32_le(staging, 4, total);
    wr32_le(staging, 8, mctp_transport_header());
    wr32_le(staging, 12, nvdm_header(nvdm_type));
    wr32_le(staging, 16, size);
    wr32_le(staging, 20, 0);

    for i in 0..n {
        let off = loop {
            if let Some(off) = q.tx_write_buffer(regs, i) {
                break Some(off);
            }
            if !wait() {
                break None;
            }
        };
        let Some(off) = off else {
            return Err(MsgqError::BusyRetry);
        };
        let s = (i * ELEMENT_SIZE_MIN) as usize;
        let elem = staging
            .get(s..s + ELEMENT_SIZE_MIN as usize)
            .ok_or(MsgqError::InvalidParamStruct)?;
        if !mem.write_command(off, elem) {
            return Err(MsgqError::Memory);
        }
    }
    if q.tx_submit(regs, n) == 0 {
        Ok(())
    } else {
        Err(MsgqError::InvalidState)
    }
}

/// Peek classification of the status queue head.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatusPeek {
    Empty,
    Incomplete,
    Stale(u32),
    Ready,
}

/// Inspects the head of the status queue without moving pointers or writing registers.
pub fn peek_status(
    q: &mut MsgqV2,
    regs: &mut impl MsgqRegs,
    mem: &mut impl MsgqMem,
) -> core::result::Result<StatusPeek, MsgqError> {
    let Some(off) = q.rx_read_buffer(regs, 0) else {
        return Ok(StatusPeek::Empty);
    };
    let mut hdr = [0u8; 16];
    if !mem.read_status(off, &mut hdr) {
        return Err(MsgqError::Memory);
    }
    let payload = rd32_le(&hdr, 4);
    if !(ELEM_HDR_BYTES as u32..=ELEMENT_SIZE_MAX).contains(&payload) {
        return Ok(StatusPeek::Ready);
    }
    let n = bytes_to_elements(payload);
    if n > q.rx_available(regs) {
        return Ok(StatusPeek::Incomplete);
    }
    let magic = rd32_le(&hdr, 0);
    let mctp_hdr = rd32_le(&hdr, 8);
    let nvdm_hdr = rd32_le(&hdr, 12);
    if magic == MCTP_MAGIC_SEEN
        && (mctp_hdr & 0xF) == 1
        && ((nvdm_hdr >> 8) & 0xFFFF) == MCTP_VENDOR_NV
    {
        return Ok(StatusPeek::Stale(n));
    }
    Ok(StatusPeek::Ready)
}

/// `GspMsgQueueReceiveStatus` for a whole record (may span up to 16 wrapped 4 KiB slots).
pub fn receive_status(
    q: &mut MsgqV2,
    regs: &mut impl MsgqRegs,
    mem: &mut impl MsgqMem,
    staging: &mut [u8],
) -> core::result::Result<Option<u32>, MsgqError> {
    if staging.len() < ELEMENT_SIZE_MAX as usize {
        return Err(MsgqError::InvalidParamStruct);
    }
    let mut max_retries = 3u32;
    let mut seen_ignores = 16u32;
    let mut n_elements = 1u32;
    let mut status: core::result::Result<(), MsgqError> = Ok(());
    let mut nvdm_type = 0u32;
    let mut retries = 0u32;

    'retry: while retries < max_retries {
        status = Ok(());
        n_elements = 1;
        let mut first_off = 0u32;
        let mut i = 0u32;
        while i < n_elements {
            let Some(off) = q.rx_read_buffer(regs, i) else {
                if i == 0 {
                    return Ok(None);
                }
                status = Err(MsgqError::NotReady);
                break;
            };
            let s = (i * ELEMENT_SIZE_MIN) as usize;
            let dst = staging
                .get_mut(s..s + ELEMENT_SIZE_MIN as usize)
                .ok_or(MsgqError::InvalidParamStruct)?;
            if !mem.read_status(off, dst) {
                return Err(MsgqError::Memory);
            }
            if i == 0 {
                let payload = rd32_le(staging, 4);
                if !(ELEM_HDR_BYTES as u32..=ELEMENT_SIZE_MAX).contains(&payload) {
                    status = Err(MsgqError::InvalidParamStruct);
                    break;
                }
                n_elements = bytes_to_elements(payload);
                first_off = off;
            }
            i += 1;
        }
        if status.is_err() {
            retries += 1;
            continue;
        }
        let magic = rd32_le(staging, 0);
        let mctp_hdr = rd32_le(staging, 8);
        let nvdm_hdr = rd32_le(staging, 12);
        if (mctp_hdr & 0xF) != 1
            || ((nvdm_hdr >> 8) & 0xFFFF) != MCTP_VENDOR_NV
            || (magic != MCTP_MAGIC && magic != MCTP_MAGIC_SEEN)
        {
            status = Err(MsgqError::InvalidData);
            retries += 1;
            continue;
        }
        nvdm_type = nvdm_hdr >> 24;
        if magic == MCTP_MAGIC_SEEN {
            status = Err(MsgqError::InvalidData);
            if seen_ignores > 0 {
                seen_ignores -= 1;
                max_retries += 1;
                if q.rx_mark_consumed(regs, n_elements) < 0 {
                    status = Err(MsgqError::Generic);
                    break 'retry;
                }
            } else {
                max_retries = 0;
            }
            retries += 1;
            continue;
        }
        let _ = mem.write_status_u32(first_off, MCTP_MAGIC_SEEN);
        break;
    }
    if q.rx_mark_consumed(regs, n_elements) < 0 {
        status = Err(MsgqError::Generic);
    }
    status.map(|()| Some(nvdm_type))
}

/// Result of [`receive_status_whole`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReceivedStatus {
    /// Complete record copied into `staging` and retired; carries NVDM type.
    Record(u32),
    /// Queue is empty.
    Empty,
    /// Multi-element head record is not fully published yet; left queued.
    Incomplete,
}

/// Production status-queue receiver: skips stale `MCTP_MAGIC_SEEN` records, leaves incomplete
/// multi-element records queued until whole, and copies complete records into `staging`.
pub fn receive_status_whole(
    q: &mut MsgqV2,
    regs: &mut impl MsgqRegs,
    mem: &mut impl MsgqMem,
    staging: &mut [u8],
) -> core::result::Result<ReceivedStatus, MsgqError> {
    let mut seen_ignores = 16u32;
    loop {
        match peek_status(q, regs, mem)? {
            StatusPeek::Empty => return Ok(ReceivedStatus::Empty),
            StatusPeek::Incomplete => return Ok(ReceivedStatus::Incomplete),
            StatusPeek::Stale(n) => {
                if q.rx_mark_consumed(regs, n) < 0 {
                    return Err(MsgqError::Generic);
                }
                if seen_ignores == 0 {
                    return Err(MsgqError::InvalidData);
                }
                seen_ignores -= 1;
            }
            StatusPeek::Ready => {
                return match receive_status(q, regs, mem, staging)? {
                    Some(t) => Ok(ReceivedStatus::Record(t)),
                    None => Ok(ReceivedStatus::Empty),
                };
            }
        }
    }
}

/// Returns the logical NVDM payload slice of a staged record returned by [`receive_status_whole`].
pub fn staged_payload(staging: &[u8]) -> Result<&[u8]> {
    Ok(decode_element(staging)?.payload)
}

// ---------------------------------------------------------------------------
// NVKV encoder & decoder (matching `nvkv.h` / `nvkv.c` of 620.70.10,
// ported from `nvdriver`'s `nvkv.rs`).
// Instruction word:
//   key[15:0] | index[27:16] | opcode[31:28] | count_or_imm[63:32]
// ---------------------------------------------------------------------------

pub const NVKV_OP_IMM32: u64 = 0x0;
pub const NVKV_OP_SEQ32: u64 = 0x1;
pub const NVKV_OP_SEQ64: u64 = 0x2;
pub const NVKV_OP_ARRAY8: u64 = 0x3;
pub const NVKV_OP_ARRAY32: u64 = 0x4;
pub const NVKV_OP_ARRAY64: u64 = 0x5;

pub const fn nvkv_instruction(opcode: u64, index: u64, key: u64, count_or_imm: u64) -> u64 {
    (key & 0xFFFF)
        | ((index & 0xFFF) << 16)
        | ((opcode & 0xF) << 28)
        | ((count_or_imm & 0xFFFF_FFFF) << 32)
}

/// Zero-copy NVKV encoder over a byte buffer (word-aligned, little-endian).
#[derive(Debug)]
pub struct NvkvEncoder<'a> {
    buf: &'a mut [u8],
    index: usize,
}

impl<'a> NvkvEncoder<'a> {
    pub const fn new(buf: &'a mut [u8]) -> Self {
        Self { buf, index: 0 }
    }

    pub const fn words(&self) -> usize {
        self.index
    }

    fn put(&mut self, word: u64) -> Result<()> {
        let off = self.index * 8;
        self.buf
            .get_mut(off..off + 8)
            .ok_or(Error::BufferTooSmall)?
            .copy_from_slice(&word.to_le_bytes());
        self.index += 1;
        Ok(())
    }

    /// `NVKV_SET_SEQ32_1U` (`nvkvSetImm32`).
    pub fn imm32(&mut self, key: u64, value: u32) -> Result<()> {
        self.imm32_idx(0, key, value)
    }

    pub fn imm32_idx(&mut self, idx: u64, key: u64, value: u32) -> Result<()> {
        self.put(nvkv_instruction(NVKV_OP_IMM32, idx, key, u64::from(value)))
    }

    /// `NVKV_SET_SEQ32_2U..4U`: consecutive keys packed two per 64-bit word.
    pub fn seq32(&mut self, key: u64, values: &[u32]) -> Result<()> {
        self.seq32_idx(0, key, values)
    }

    pub fn seq32_idx(&mut self, idx: u64, key: u64, values: &[u32]) -> Result<()> {
        self.put(nvkv_instruction(
            NVKV_OP_SEQ32,
            idx,
            key,
            values.len() as u64,
        ))?;
        for pair in values.chunks(2) {
            let lo = u64::from(pair.first().copied().unwrap_or(0));
            let hi = u64::from(pair.get(1).copied().unwrap_or(0));
            self.put(lo | (hi << 32))?;
        }
        Ok(())
    }

    /// `NVKV_SET_SEQ64_1U..4U`: consecutive 64-bit keys.
    pub fn seq64(&mut self, key: u64, values: &[u64]) -> Result<()> {
        self.seq64_idx(0, key, values)
    }

    pub fn seq64_idx(&mut self, idx: u64, key: u64, values: &[u64]) -> Result<()> {
        self.put(nvkv_instruction(
            NVKV_OP_SEQ64,
            idx,
            key,
            values.len() as u64,
        ))?;
        for &v in values {
            self.put(v)?;
        }
        Ok(())
    }

    /// `NVKV_SET_ARRAY8`.
    pub fn array8(&mut self, key: u64, bytes: &[u8]) -> Result<()> {
        self.put(nvkv_instruction(NVKV_OP_ARRAY8, 0, key, bytes.len() as u64))?;
        for slice in bytes.chunks(8) {
            let mut chunk = [0u8; 8];
            copy_bytes(&mut chunk, slice);
            self.put(u64::from_le_bytes(chunk))?;
        }
        Ok(())
    }

    /// `NVKV_SET_STRING8`: ARRAY8 with the string plus one trailing NUL;
    /// count is the byte length including the NUL, data zero-padded to words.
    pub fn string8(&mut self, key: u64, s: &[u8]) -> Result<()> {
        let len = s.iter().position(|&b| b == 0).unwrap_or(s.len());
        let size = len + 1;
        self.put(nvkv_instruction(NVKV_OP_ARRAY8, 0, key, size as u64))?;
        let str_bytes = s.get(..len).unwrap_or(&[]);
        for i in 0..size.div_ceil(8) {
            let mut chunk = [0u8; 8];
            if let Some(src) = str_bytes.get(i * 8..) {
                copy_bytes(&mut chunk, src);
            }
            self.put(u64::from_le_bytes(chunk))?;
        }
        Ok(())
    }
}

/// One decoded NVKV key/value callback item (`nvkvDecode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NvkvItem<'a> {
    pub decode_index: u64,
    pub index: u64,
    pub key: u64,
    pub value: NvkvValue<'a>,
}

/// Decoded NVKV value payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NvkvValue<'a> {
    U32(u32),
    U64(u64),
    Array8(&'a [u8]),
    Array32(&'a [u8]),
    Array64(&'a [u8]),
}

/// Errors from [`nvkv_decode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NvkvDecodeError {
    /// `NV_ERR_OUT_OF_RANGE` (0x5b).
    OutOfRange { decode_index: u64 },
    /// `NV_ERR_INVALID_COMMAND` (0x24).
    InvalidCommand { decode_index: u64, word: u64 },
}

fn rd64_word(kv: &[u8], i: u64) -> u64 {
    let at = (i as usize).saturating_mul(8);
    kv.get(at..at + 8)
        .and_then(|s| <[u8; 8]>::try_from(s).ok())
        .map(u64::from_le_bytes)
        .unwrap_or(0)
}

/// Zero-copy `nvkvDecode(keyHandler, pKV, maxKVCount, ctx)`.
pub fn nvkv_decode<'a>(
    kv: &'a [u8],
    max_words: u64,
    mut handler: impl FnMut(NvkvItem<'a>) -> bool,
) -> core::result::Result<(), NvkvDecodeError> {
    let max = max_words.min((kv.len() / 8) as u64);
    let mut i = 0u64;
    while i < max {
        let decode_index = i;
        let w = rd64_word(kv, i);
        i += 1;
        let key = w & 0xFFFF;
        let index = (w >> 16) & 0xFFF;
        let opcode = (w >> 28) & 0xF;
        let count = w >> 32;
        let make = |k: u64, value: NvkvValue<'a>| NvkvItem {
            decode_index,
            index,
            key: k,
            value,
        };
        match opcode {
            NVKV_OP_IMM32 => {
                if !handler(make(key, NvkvValue::U32(count as u32))) {
                    return Ok(());
                }
            }
            NVKV_OP_SEQ32 => {
                let words = (count.saturating_mul(4)).div_ceil(8);
                if i.checked_add(words).is_none_or(|e| e > max) {
                    return Err(NvkvDecodeError::OutOfRange { decode_index });
                }
                let base = (i * 8) as usize;
                for v in 0..count {
                    let at = base + (v * 4) as usize;
                    if !handler(make(key + v, NvkvValue::U32(rd32_le(kv, at)))) {
                        return Ok(());
                    }
                }
                i += words;
            }
            NVKV_OP_SEQ64 => {
                if i.checked_add(count).is_none_or(|e| e > max) {
                    return Err(NvkvDecodeError::OutOfRange { decode_index });
                }
                for v in 0..count {
                    if !handler(make(key + v, NvkvValue::U64(rd64_word(kv, i + v)))) {
                        return Ok(());
                    }
                }
                i += count;
            }
            NVKV_OP_ARRAY8 | NVKV_OP_ARRAY32 | NVKV_OP_ARRAY64 => {
                let elem = match opcode {
                    NVKV_OP_ARRAY8 => 1u64,
                    NVKV_OP_ARRAY32 => 4u64,
                    _ => 8u64,
                };
                let bytes_len = count
                    .checked_mul(elem)
                    .ok_or(NvkvDecodeError::OutOfRange { decode_index })?;
                let words = bytes_len.div_ceil(8);
                if i.checked_add(words).is_none_or(|e| e > max) {
                    return Err(NvkvDecodeError::OutOfRange { decode_index });
                }
                let at = (i * 8) as usize;
                let slice = kv
                    .get(at..at + bytes_len as usize)
                    .ok_or(NvkvDecodeError::OutOfRange { decode_index })?;
                let value = match opcode {
                    NVKV_OP_ARRAY8 => NvkvValue::Array8(slice),
                    NVKV_OP_ARRAY32 => NvkvValue::Array32(slice),
                    _ => NvkvValue::Array64(slice),
                };
                if !handler(make(key, value)) {
                    return Ok(());
                }
                i += words;
            }
            _ => {
                return Err(NvkvDecodeError::InvalidCommand {
                    decode_index,
                    word: w,
                });
            }
        }
    }
    Ok(())
}

/// NVKV keys used by `_kgspEncodeSystemInfo` (`gmcapi_system_info.h` + `gmcapi_system_info_unstable.h`).
pub mod si {
    pub const PCI_DEVICE_ID: u64 = 0x0001;
    pub const PCI_SUB_DEVICE_ID: u64 = 0x0002;
    pub const PCI_REVISION_ID: u64 = 0x0003;
    pub const PCI_CONFIG_MIRROR_BASE: u64 = 0x0010;
    pub const PCI_CONFIG_MIRROR_SIZE: u64 = 0x0011;
    pub const PCIE_ATOMICS_CPL_DEV_CAP_MASK: u64 = 0x0020;
    pub const CHIPSET: u64 = 0x0030;
    pub const CHIPSET_L1SS_ENABLE: u64 = 0x0031;
    pub const HYPERVISOR_TYPE: u64 = 0x0040;
    pub const VIRTUAL_CONFIG_BITS: u64 = 0x0041;
    pub const PCIE_POWER_CONTROL_VALUE: u64 = 0x0050;
    pub const PF0_DEVICE_CONTROL2_REG: u64 = 0x0051;
    pub const PCIE_LINK_CAP: u64 = 0x0052;
    pub const GRID_BUILD_CSP: u64 = 0x0060;
    pub const HOST_ARCH: u64 = 0x0070;
    pub const HOST_OS_TYPE: u64 = 0x0071;
    pub const HOST_PAGE_SIZE: u64 = 0x0078;
    pub const VF_TOTAL_VFS: u64 = 0x0080;
    pub const VF_FIRST_VF_OFFSET: u64 = 0x0081;
    pub const FHB_BUSINFO_REVISION_ID: u64 = 0x0090;
    pub const CHIPSET_BUSINFO_REVISION_ID: u64 = 0x0091;
    pub const DEFAULT_TIMEOUT_US_VGPU: u64 = 0x00A0;
    pub const DEFAULT_TIMEOUT_US_GRAPHICS_MODE: u64 = 0x00A1;
    pub const DEFAULT_TIMEOUT_US_COMPUTE_MODE: u64 = 0x00A2;
    pub const PCIE_FLAGS: u64 = 0x1000;
    pub const PLATFORM_FLAGS: u64 = 0x1001;
    pub const FEATURE_FLAGS: u64 = 0x1002;
    pub const VF_FLAGS: u64 = 0x1003;
    pub const GPU_PHYS_ADDR: u64 = 0x1010;
    pub const GPU_PHYS_FB_ADDR: u64 = 0x1011;
    pub const GPU_PHYS_INST_ADDR: u64 = 0x1012;
    pub const GPU_PHYS_IO_ADDR: u64 = 0x1013;
    pub const NV_DOMAIN_BUS_DEVICE_FUNC: u64 = 0x1020;
    pub const NOTIFY_OP_SHARED_SURF_PHYS_ADDR: u64 = 0x1022;
    pub const PCIE_ATOMICS_OP_MASK: u64 = 0x1030;
    pub const CONSOLE_MEM_SIZE: u64 = 0x1031;
    pub const MAX_USER_VA: u64 = 0x1032;
    pub const CL_FLAGS: u64 = 0x1033;
    pub const SYS_TIMER_OFFSET_NS: u64 = 0x1040;
    pub const VF_FIRST_BAR0_ADDRESS: u64 = 0x1050;
    pub const FHB_BUSINFO: u64 = 0x1090;
    pub const CHIPSET_BUSINFO: u64 = 0x1091;
    pub const KERNEL_DRIVER_NAME: u64 = 0x1100;
    pub const KERNEL_DRIVER_VERSION_STRING: u64 = 0x1101;
    pub const KERNEL_DRIVER_CHANGELIST: u64 = 0x1102;
    pub const UNSTABLE_INTERFACE_SUPPORT: u64 = 0x1110;
}

/// NVKV keys returned by `GMCAPI_CMD_GSP_INIT` (`gmcapi_gsp_config.h`).
pub mod sc {
    pub const SKU_BOARD_ID: u64 = 0x0001;
    pub const SKU_CONFIG_VERSION: u64 = 0x0002;
    pub const SKU_BUSINESS_CYCLE: u64 = 0x0003;
    pub const CHIP_SUB_REV: u64 = 0x0004;
    pub const EMULATION_REV1: u64 = 0x0005;
    pub const FB_REGION_COUNT: u64 = 0x0010;
    pub const FB_REGION_PERFORMANCE: u64 = 0x0011;
    pub const FB_REGION_FLAGS: u64 = 0x0012;
    pub const FB_REGION_TAG: u64 = 0x0013;
    pub const PDI: u64 = 0x0020;
    pub const GC6_RTD3_TOTAL_BOARD_POWER: u64 = 0x0030;
    pub const GC6_RTD3_PERST_DELAY: u64 = 0x0031;
    pub const VBIOS_SUB_VENDOR: u64 = 0x0050;
    pub const VBIOS_SUB_DEVICE: u64 = 0x0051;
    pub const VBIOS_REVISION: u64 = 0x0052;
    pub const VBIOS_OEM_REVISION: u64 = 0x0053;
    pub const SRIOV_MAX_GFID: u64 = 0x0200;
    pub const VGX_VERSION: u64 = 0x0210;
    pub const INTERNAL_CLIENT_HANDLE: u64 = 0x0FF0;
    pub const INTERNAL_DEVICE_HANDLE: u64 = 0x0FF1;
    pub const INTERNAL_SUBDEVICE_HANDLE: u64 = 0x0FF2;
    pub const BRANDING: u64 = 0x1000;
    pub const MISC_FEATURES: u64 = 0x1001;
    pub const POWER_FEATURES: u64 = 0x1002;
    pub const FB_LENGTH: u64 = 0x1010;
    pub const FB_REGION_BASE: u64 = 0x1011;
    pub const FB_REGION_LIMIT: u64 = 0x1012;
    pub const FB_REGION_RESERVED: u64 = 0x1013;
    pub const BAR1_PDE_BASE: u64 = 0x1020;
    pub const BAR2_PDE_BASE: u64 = 0x1021;
    pub const ECID_INFO: u64 = 0x1040;
    pub const VMMU_SEGMENT_SIZE: u64 = 0x1050;
    pub const WPR_LAYOUT_NON_WPR_HEAP_OFFSET: u64 = 0x1080;
    pub const WPR_LAYOUT_FRTS_OFFSET: u64 = 0x1081;
    pub const ENGINE_MASK: u64 = 0x1100;
    pub const SRIOV_BAR0_SIZE: u64 = 0x1200;
    pub const SRIOV_BAR1_SIZE: u64 = 0x1201;
    pub const SRIOV_BAR2_SIZE: u64 = 0x1202;
    pub const GPU_NAME_STRING: u64 = 0x2000;
    pub const GPU_SHORT_NAME_STRING: u64 = 0x2001;
    pub const GPU_GID_SHA1: u64 = 0x2002;
    pub const CHIP_SKU: u64 = 0x2003;
    pub const CHIP_SKU_MODIFIER: u64 = 0x2004;
    pub const PROJECT: u64 = 0x2005;
    pub const PROJECT_SKU: u64 = 0x2006;
    pub const PROJECT_SKU_MODIFIER: u64 = 0x2007;
    pub const CDP: u64 = 0x2008;
}

/// Inputs for the system-info NVKV encoding (bare-metal Linux desktop, matching `_kgspEncodeSystemInfo`).
#[derive(Debug, Clone, Copy)]
pub struct SystemInfoKv {
    pub pci_device_id: u32,     // device<<16 | vendor
    pub pci_sub_device_id: u32, // subdevice<<16 | subvendor
    pub pci_revision_id: u32,
    pub gpu_phys_addr: u64,      // BAR0
    pub gpu_phys_fb_addr: u64,   // BAR1
    pub gpu_phys_inst_addr: u64, // BAR3 (instance)
    pub gpu_phys_io_addr: u64,   // 0 on Linux stock
    pub nv_domain_bus_device_func: u64,
    pub host_arch: u32,    // 1 = x86_64
    pub host_os_type: u32, // 1 = UNIX
    pub pci_config_mirror_base: u32,
    pub pci_config_mirror_size: u32,
    pub pcie_atomics_op_mask: u64,
    pub console_mem_size: u64,
    pub max_user_va: u64,
    /// `NOTIFY_OP_SHARED_SURF_PHYS_ADDR` (0 = omit key).
    pub notify_op_shared_surf_phys_addr: u64,
    /// PCIe link capabilities register (PCIe cap + 0x0C).
    pub link_cap: u32,
    /// PCIe device control 2 register (PCIe cap + 0x28).
    pub devctl2: u32,
    /// PCIe Device Capabilities FLR bit (`NVGMC_SI_PCIE_FLAGS_FLR_SUPPORTED`).
    pub flr_supported: bool,
    /// 64-bit BAR0 capability (`NVGMC_SI_PCIE_FLAGS_64B_BAR0_SUPPORTED`).
    pub bar0_64b_supported: bool,
    /// Device sits behind a PCIe bridge (`NVGMC_SI_PCIE_FLAGS_GPU_BEHIND_BRIDGE`).
    pub gpu_behind_bridge: bool,
    /// Primary display device (`NVGMC_SI_PLATFORM_FLAGS_IS_PRIMARY`).
    pub is_primary: bool,
}

/// Encodes `_kgspEncodeSystemInfo`'s keys in exact stock 620.70.10 order and opcodes
/// (`nvkvSetImm32` for `NVKV_SET_SEQ32_1U`, `CL_FLAGS`, combined `CONSOLE_MEM_SIZE`/`MAX_USER_VA`).
pub fn encode_system_info_kv(out: &mut [u8], s: &SystemInfoKv) -> Result<usize> {
    let mut e = NvkvEncoder::new(out);
    e.seq32(
        si::PCI_DEVICE_ID,
        &[s.pci_device_id, s.pci_sub_device_id, s.pci_revision_id],
    )?;
    e.seq64(
        si::GPU_PHYS_ADDR,
        &[
            s.gpu_phys_addr,
            s.gpu_phys_fb_addr,
            s.gpu_phys_inst_addr,
            s.gpu_phys_io_addr,
        ],
    )?;
    e.seq64(
        si::NV_DOMAIN_BUS_DEVICE_FUNC,
        &[s.nv_domain_bus_device_func],
    )?;
    e.imm32(si::HOST_ARCH, s.host_arch)?;
    e.imm32(si::HOST_OS_TYPE, s.host_os_type)?;

    // KernelBif block
    e.seq32(
        si::PCI_CONFIG_MIRROR_BASE,
        &[s.pci_config_mirror_base, s.pci_config_mirror_size],
    )?;
    e.imm32(si::CHIPSET_L1SS_ENABLE, 0)?;
    e.seq32(si::PCIE_POWER_CONTROL_VALUE, &[0, s.devctl2, s.link_cap])?;
    e.seq64(si::PCIE_ATOMICS_OP_MASK, &[s.pcie_atomics_op_mask])?;
    e.imm32(si::PCIE_ATOMICS_CPL_DEV_CAP_MASK, 0)?;

    if s.notify_op_shared_surf_phys_addr != 0 {
        e.seq64(
            si::NOTIFY_OP_SHARED_SURF_PHYS_ADDR,
            &[s.notify_op_shared_surf_phys_addr],
        )?;
    }

    e.seq64(si::CONSOLE_MEM_SIZE, &[s.console_mem_size, s.max_user_va])?;

    // OBJCL block (`clSyncWithGsp`): bit 0 = PCIE_CONFIG_ACCESSIBLE.
    e.seq64(si::CL_FLAGS, &[1])?;
    e.seq64(si::FHB_BUSINFO, &[0, 0])?;
    e.seq32(si::FHB_BUSINFO_REVISION_ID, &[0, 0])?;
    e.imm32(si::CHIPSET, 0)?;

    e.imm32(si::HOST_PAGE_SIZE, 4096)?;
    e.seq32(
        si::DEFAULT_TIMEOUT_US_VGPU,
        &[1_800_000, 4_000_000, 30_000_000],
    )?;
    // 4 = OS_HYPERVISOR_UNKNOWN (bare metal), virtualConfigBits = 0.
    e.seq32(si::HYPERVISOR_TYPE, &[4, 0])?;
    e.seq32(si::VF_TOTAL_VFS, &[0, 0])?;
    e.seq64(si::VF_FIRST_BAR0_ADDRESS, &[0, 0, 0])?;
    e.seq64(si::SYS_TIMER_OFFSET_NS, &[0])?;
    e.imm32(si::GRID_BUILD_CSP, 0)?;

    let pcie_flags = u64::from(s.gpu_behind_bridge)
        | (u64::from(s.flr_supported) << 1)
        | (u64::from(s.bar0_64b_supported) << 2);
    let platform_flags = u64::from(s.is_primary) << 2;
    let feature_flags = 1u64 << 8; // DEFAULT_CHANNEL_INTERLEAVED_SCHED (UNIX default)
    let vf_flags = 0u64;
    e.seq64(
        si::PCIE_FLAGS,
        &[pcie_flags, platform_flags, feature_flags, vf_flags],
    )?;

    e.string8(si::KERNEL_DRIVER_NAME, b"NVRM")?;
    e.string8(si::KERNEL_DRIVER_VERSION_STRING, b"620.70.10")?;
    e.imm32(si::KERNEL_DRIVER_CHANGELIST, 39_357_055)?; // 0x0258_8A7F (620.70.10 nvBldVer.h)
    e.imm32(si::UNSTABLE_INTERFACE_SUPPORT, 0x3)?; // RPC | EVENTS
    Ok(e.words() * 8)
}

/// Max FB regions returned in `GspStaticConfig` (`NV2080_CTRL_CMD_FB_GET_FB_REGION_INFO_MAX_ENTRIES`).
pub const FB_REGION_MAX: usize = 16;

/// One FB memory region entry decoded from `GMCAPI_CMD_GSP_INIT` static info.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(C)]
pub struct FbRegionInfo {
    pub base: u64,
    pub limit: u64,
    pub reserved: u64,
    pub performance: u32,
    pub tag: u32,
    pub flags: u32,
    pub _pad: u32,
}

/// Decoded subset of `GspStaticConfigInfo` returned by `GMCAPI_CMD_GSP_INIT` (NVKV).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct GspStaticConfig {
    pub gpu_name: [u8; 64],
    pub gpu_short_name: [u8; 64],
    pub fb_length: u64,
    pub bar1_pde_base: u64,
    pub bar2_pde_base: u64,
    pub non_wpr_heap_offset: u64,
    pub frts_offset: u64,
    pub vmmu_segment_size: u64,
    pub pdi: u64,
    pub branding: u64,
    pub misc_features: u64,
    pub power_features: u64,
    pub ecid: [u64; 2],
    pub internal_client: u32,
    pub internal_device: u32,
    pub internal_subdevice: u32,
    pub sku_board_id: u32,
    pub vbios_sub_vendor: u32,
    pub vbios_sub_device: u32,
    pub vbios_revision: u32,
    pub vbios_oem_revision: u32,
    pub num_fb_regions: u32,
    pub _pad: u32,
    pub fb_regions: [FbRegionInfo; FB_REGION_MAX],
}

impl Default for GspStaticConfig {
    fn default() -> Self {
        Self::ZERO
    }
}

impl GspStaticConfig {
    pub const ZERO: Self = Self {
        gpu_name: [0; 64],
        gpu_short_name: [0; 64],
        fb_length: 0,
        bar1_pde_base: 0,
        bar2_pde_base: 0,
        non_wpr_heap_offset: 0,
        frts_offset: 0,
        vmmu_segment_size: 0,
        pdi: 0,
        branding: 0,
        misc_features: 0,
        power_features: 0,
        ecid: [0; 2],
        internal_client: 0,
        internal_device: 0,
        internal_subdevice: 0,
        sku_board_id: 0,
        vbios_sub_vendor: 0,
        vbios_sub_device: 0,
        vbios_revision: 0,
        vbios_oem_revision: 0,
        num_fb_regions: 0,
        _pad: 0,
        fb_regions: [FbRegionInfo {
            base: 0,
            limit: 0,
            reserved: 0,
            performance: 0,
            tag: 0,
            flags: 0,
            _pad: 0,
        }; FB_REGION_MAX],
    };

    pub fn clear(&mut self) {
        zero_bytes(&mut self.gpu_name);
        zero_bytes(&mut self.gpu_short_name);
        self.fb_length = 0;
        self.bar1_pde_base = 0;
        self.bar2_pde_base = 0;
        self.non_wpr_heap_offset = 0;
        self.frts_offset = 0;
        self.vmmu_segment_size = 0;
        self.pdi = 0;
        self.branding = 0;
        self.misc_features = 0;
        self.power_features = 0;
        self.ecid = [0; 2];
        self.internal_client = 0;
        self.internal_device = 0;
        self.internal_subdevice = 0;
        self.sku_board_id = 0;
        self.vbios_sub_vendor = 0;
        self.vbios_sub_device = 0;
        self.vbios_revision = 0;
        self.vbios_oem_revision = 0;
        self.num_fb_regions = 0;
        for r in &mut self.fb_regions {
            r.base = 0;
            r.limit = 0;
            r.reserved = 0;
            r.performance = 0;
            r.tag = 0;
            r.flags = 0;
        }
    }
}

fn copy_cstr(dst: &mut [u8], src: &[u8]) {
    zero_bytes(dst);
    if dst.is_empty() || src.is_empty() {
        return;
    }
    let len = src.iter().position(|&b| b == 0).unwrap_or(src.len());
    let n = len.min(dst.len() - 1);
    if let (Some(d), Some(s)) = (dst.get_mut(..n), src.get(..n)) {
        copy_bytes(d, s);
    }
    if let Some(term) = dst.get_mut(n) {
        *term = 0;
    }
}

fn scalar_u32(val: NvkvValue<'_>) -> Option<u32> {
    match val {
        NvkvValue::U32(v) => Some(v),
        NvkvValue::Array32(b) if b.len() == 4 => Some(rd32_le(b, 0)),
        _ => None,
    }
}

fn scalar_u64(val: NvkvValue<'_>) -> Option<u64> {
    match val {
        NvkvValue::U64(v) => Some(v),
        NvkvValue::Array64(b) if b.len() == 8 => Some(rd64_word(b, 0)),
        _ => None,
    }
}

/// Decodes an NVKV static config payload returned by `GMCAPI_CMD_GSP_INIT` into `out`.
/// Unknown keys are safely ignored (forward-compatible with newer firmware).
pub fn decode_static_config(
    kv: &[u8],
    out: &mut GspStaticConfig,
) -> core::result::Result<(), NvkvDecodeError> {
    out.clear();
    let max_words = (kv.len() / 8) as u64;
    nvkv_decode(kv, max_words, |it| {
        match it.key {
            sc::GPU_NAME_STRING if it.index == 0 => {
                if let NvkvValue::Array8(b) = it.value {
                    copy_cstr(&mut out.gpu_name, b);
                }
            }
            sc::GPU_SHORT_NAME_STRING if it.index == 0 => {
                if let NvkvValue::Array8(b) = it.value {
                    copy_cstr(&mut out.gpu_short_name, b);
                }
            }
            sc::SKU_BOARD_ID if it.index == 0 => {
                if let Some(v) = scalar_u32(it.value) {
                    out.sku_board_id = v;
                }
            }
            sc::INTERNAL_CLIENT_HANDLE if it.index == 0 => {
                if let Some(v) = scalar_u32(it.value) {
                    out.internal_client = v;
                }
            }
            sc::INTERNAL_DEVICE_HANDLE if it.index == 0 => {
                if let Some(v) = scalar_u32(it.value) {
                    out.internal_device = v;
                }
            }
            sc::INTERNAL_SUBDEVICE_HANDLE if it.index == 0 => {
                if let Some(v) = scalar_u32(it.value) {
                    out.internal_subdevice = v;
                }
            }
            sc::VBIOS_SUB_VENDOR if it.index == 0 => {
                if let Some(v) = scalar_u32(it.value) {
                    out.vbios_sub_vendor = v;
                }
            }
            sc::VBIOS_SUB_DEVICE if it.index == 0 => {
                if let Some(v) = scalar_u32(it.value) {
                    out.vbios_sub_device = v;
                }
            }
            sc::VBIOS_REVISION if it.index == 0 => {
                if let Some(v) = scalar_u32(it.value) {
                    out.vbios_revision = v;
                }
            }
            sc::VBIOS_OEM_REVISION if it.index == 0 => {
                if let Some(v) = scalar_u32(it.value) {
                    out.vbios_oem_revision = v;
                }
            }
            sc::FB_REGION_COUNT if it.index == 0 => {
                if let Some(v) = scalar_u32(it.value) {
                    out.num_fb_regions = v.min(FB_REGION_MAX as u32);
                }
            }
            sc::FB_REGION_BASE | sc::FB_REGION_LIMIT | sc::FB_REGION_RESERVED => {
                if let Some(region) = out.fb_regions.get_mut(it.index as usize)
                    && let Some(v) = scalar_u64(it.value)
                {
                    match it.key {
                        sc::FB_REGION_BASE => region.base = v,
                        sc::FB_REGION_LIMIT => region.limit = v,
                        _ => region.reserved = v,
                    }
                }
            }
            sc::FB_REGION_PERFORMANCE | sc::FB_REGION_FLAGS | sc::FB_REGION_TAG => {
                if let Some(region) = out.fb_regions.get_mut(it.index as usize)
                    && let Some(v) = scalar_u32(it.value)
                {
                    match it.key {
                        sc::FB_REGION_PERFORMANCE => region.performance = v,
                        sc::FB_REGION_FLAGS => region.flags = v,
                        _ => region.tag = v,
                    }
                }
            }
            sc::FB_LENGTH if it.index == 0 => {
                if let Some(v) = scalar_u64(it.value) {
                    out.fb_length = v;
                }
            }
            sc::BAR1_PDE_BASE if it.index == 0 => {
                if let Some(v) = scalar_u64(it.value) {
                    out.bar1_pde_base = v;
                }
            }
            sc::BAR2_PDE_BASE if it.index == 0 => {
                if let Some(v) = scalar_u64(it.value) {
                    out.bar2_pde_base = v;
                }
            }
            sc::WPR_LAYOUT_NON_WPR_HEAP_OFFSET if it.index == 0 => {
                if let Some(v) = scalar_u64(it.value) {
                    out.non_wpr_heap_offset = v;
                }
            }
            sc::WPR_LAYOUT_FRTS_OFFSET if it.index == 0 => {
                if let Some(v) = scalar_u64(it.value) {
                    out.frts_offset = v;
                }
            }
            sc::VMMU_SEGMENT_SIZE if it.index == 0 => {
                if let Some(v) = scalar_u64(it.value) {
                    out.vmmu_segment_size = v;
                }
            }
            sc::PDI if it.index == 0 => {
                if let Some(v) = scalar_u64(it.value) {
                    out.pdi = v;
                }
            }
            sc::BRANDING if it.index == 0 => {
                if let Some(v) = scalar_u64(it.value) {
                    out.branding = v;
                }
            }
            sc::MISC_FEATURES if it.index == 0 => {
                if let Some(v) = scalar_u64(it.value) {
                    out.misc_features = v;
                }
            }
            sc::POWER_FEATURES if it.index == 0 => {
                if let Some(v) = scalar_u64(it.value) {
                    out.power_features = v;
                }
            }
            sc::ECID_INFO if it.index == 0 => {
                if let NvkvValue::Array64(b) = it.value {
                    if b.len() >= 8 {
                        out.ecid[0] = rd64_word(b, 0);
                    }
                    if b.len() >= 16 {
                        out.ecid[1] = rd64_word(b, 1);
                    }
                }
            }
            _ => {}
        }
        true
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use volt_core::ByteView;

    struct MockRegs {
        tx_head: u32,
        tx_tail: u32,
        rx_head: u32,
        rx_tail: u32,
    }

    impl MsgqRegs for MockRegs {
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

    struct MockMem<'a> {
        cmdq: &'a mut [u8],
        statq: &'a mut [u8],
    }

    impl MsgqMem for MockMem<'_> {
        fn read_status(&mut self, offset: u32, dst: &mut [u8]) -> bool {
            let off = offset as usize;
            let Some(src) = self.statq.get(off..off + dst.len()) else {
                return false;
            };
            dst.copy_from_slice(src);
            true
        }

        fn write_status_u32(&mut self, offset: u32, value: u32) -> bool {
            let off = offset as usize;
            if off + 4 > self.statq.len() {
                return false;
            }
            wr32_le(self.statq, off, value);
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
    fn element_roundtrip() -> Result<()> {
        let mut slot = [0u8; 4096];
        let payload = b"hello gsp";
        let n = encode_element(&mut slot, NVDM_TYPE_GMCAPI, payload)?;
        assert_eq!(n, ELEM_HDR_BYTES + payload.len());
        let el = decode_element(&slot)?;
        assert_eq!(el.nvdm_type, NVDM_TYPE_GMCAPI);
        assert_eq!(el.payload, payload);
        assert_eq!(rd32_le(&slot, 8), 0xC000_0001);
        assert_eq!(nvdm_header(NVDM_TYPE_GMCAPI), 0x2610_DE7E);
        Ok(())
    }

    #[test]
    fn nvkv_system_info_and_static_config_roundtrip() -> Result<()> {
        let mut buf = [0u8; 1024];
        let kv = SystemInfoKv {
            pci_device_id: 0x2DD8_10DE,
            pci_sub_device_id: 0x3E3B_17AA,
            pci_revision_id: 0xa1,
            gpu_phys_addr: 0x8400_0000,
            gpu_phys_fb_addr: 0x42_0000_0000,
            gpu_phys_inst_addr: 0x41_FC00_0000,
            gpu_phys_io_addr: 0,
            nv_domain_bus_device_func: 0x100,
            host_arch: 1,
            host_os_type: 1,
            pci_config_mirror_base: 0x92000,
            pci_config_mirror_size: 0x1000,
            pcie_atomics_op_mask: 0,
            console_mem_size: 0,
            max_user_va: 0x7FFF_FFFF_F000,
            notify_op_shared_surf_phys_addr: 0x1_0006_A000,
            link_cap: 0x0041_1005,
            devctl2: 0x0400,
            flr_supported: true,
            bar0_64b_supported: false,
            gpu_behind_bridge: true,
            is_primary: false,
        };
        let n = encode_system_info_kv(&mut buf, &kv)?;
        let first = ByteView::new(&buf).read_u64_le()?;
        assert_eq!(
            first,
            nvkv_instruction(NVKV_OP_SEQ32, 0, si::PCI_DEVICE_ID, 3)
        );
        // Ensure NVKV decodes back cleanly and includes CL_FLAGS and IMM32 keys.
        let mut saw_cl_flags = false;
        let mut saw_host_arch = false;
        nvkv_decode(
            buf.get(..n).ok_or(Error::BufferTooSmall)?,
            (n / 8) as u64,
            |it| {
                if it.key == si::CL_FLAGS && it.value == NvkvValue::U64(1) {
                    saw_cl_flags = true;
                }
                if it.key == si::HOST_ARCH && it.value == NvkvValue::U32(1) {
                    saw_host_arch = true;
                }
                true
            },
        )
        .map_err(|_| Error::InvalidEncoding)?;
        assert!(saw_cl_flags);
        assert!(saw_host_arch);

        // Encode synthetic GSP_INIT static config response and decode it.
        let mut sc_buf = [0u8; 512];
        let mut enc = NvkvEncoder::new(&mut sc_buf);
        enc.string8(sc::GPU_NAME_STRING, b"NVIDIA GeForce RTX 5050 Laptop GPU")?;
        enc.seq64(sc::FB_LENGTH, &[0x2_0000_0000])?;
        enc.seq64(sc::BAR1_PDE_BASE, &[0x1_F000_0000, 0x1_F010_0000])?;
        enc.seq32(
            sc::INTERNAL_CLIENT_HANDLE,
            &[0xC1D0_0001, 0x0080_0001, 0x2080_0001],
        )?;
        enc.imm32(sc::FB_REGION_COUNT, 2)?;
        enc.seq64_idx(0, sc::FB_REGION_BASE, &[0, 0x1_E000_0000, 0])?;
        enc.seq64_idx(1, sc::FB_REGION_BASE, &[0x1_E000_0000, 0x1_FFFF_FFFF, 0])?;
        enc.imm32(sc::VBIOS_REVISION, 0x9807_2100)?;
        let sc_bytes = enc.words() * 8;

        let mut cfg = GspStaticConfig::ZERO;
        decode_static_config(
            sc_buf.get(..sc_bytes).ok_or(Error::BufferTooSmall)?,
            &mut cfg,
        )
        .map_err(|_| Error::InvalidEncoding)?;
        assert!(
            cfg.gpu_name
                .starts_with(b"NVIDIA GeForce RTX 5050 Laptop GPU\0")
        );
        assert_eq!(cfg.fb_length, 0x2_0000_0000);
        assert_eq!(cfg.bar1_pde_base, 0x1_F000_0000);
        assert_eq!(cfg.bar2_pde_base, 0x1_F010_0000);
        assert_eq!(cfg.internal_client, 0xC1D0_0001);
        assert_eq!(cfg.internal_device, 0x0080_0001);
        assert_eq!(cfg.internal_subdevice, 0x2080_0001);
        assert_eq!(cfg.num_fb_regions, 2);
        assert_eq!(cfg.fb_regions[1].base, 0x1_E000_0000);
        assert_eq!(cfg.vbios_revision, 0x9807_2100);
        Ok(())
    }

    #[test]
    fn msgq_v2_multi_element_wrap_roundtrip() -> Result<()> {
        // 4-slot ring (header page + 4 entry pages = 5 * 4096 bytes) to force wrap-around.
        let mut cmdq = [0u8; 5 * 4096];
        let mut statq = [0u8; 5 * 4096];
        let mut regs = MockRegs {
            tx_head: 0,
            tx_tail: 0,
            rx_head: 0,
            rx_tail: 0,
        };
        let mut q = MsgqV2::new();
        assert_eq!(
            q.tx_create(
                &mut regs,
                5 * 4096,
                4096,
                4,
                12,
                gsp_queue_head(0),
                gsp_queue_tail(0),
                |hdr| {
                    let Some(dst) = cmdq.get_mut(..hdr.len()) else {
                        return false;
                    };
                    dst.copy_from_slice(hdr);
                    true
                },
            ),
            0
        );
        let peer_hdr = MsgqTxHeaderV2::new(5 * 4096, 4096, 4096);
        assert_eq!(
            q.rx_link(
                &mut regs,
                &peer_hdr,
                5 * 4096,
                4096,
                gsp_msgq_head(0),
                gsp_msgq_tail(0),
            ),
            0
        );

        // Advance RX ring to slot 3 so a 3-slot (10 KiB) GSP_INIT response wraps 3 -> 0 -> 1.
        let mut staging = [0u8; ELEMENT_SIZE_MAX as usize];
        // Post a 1-slot dummy record at slot 0, 1, 2 and consume them.
        for s in 0..3u32 {
            let slot_off = 4096 + (s as usize) * 4096;
            encode_element(
                statq
                    .get_mut(slot_off..slot_off + 4096)
                    .ok_or(Error::BufferTooSmall)?,
                NVDM_TYPE_GMCAPI,
                b"ok",
            )?;
            regs.rx_head = s + 1;
            let mut mem = MockMem {
                cmdq: &mut cmdq,
                statq: &mut statq,
            };
            assert_eq!(
                receive_status_whole(&mut q, &mut regs, &mut mem, &mut staging),
                Ok(ReceivedStatus::Record(NVDM_TYPE_GMCAPI))
            );
            assert_eq!(rd32_le(&statq, slot_off), MCTP_MAGIC_SEEN);
        }

        // Now build a 10,000-byte payload (needs 3 slots: 3, 0, 1).
        let mut big_elem = [0u8; 3 * 4096];
        let mut big_payload = [0u8; 10_000];
        for (i, b) in big_payload.iter_mut().enumerate() {
            *b = (i & 0xFF) as u8;
        }
        encode_element(&mut big_elem, NVDM_TYPE_GMCAPI, &big_payload)?;
        statq
            .get_mut(4096 + 3 * 4096..4096 + 4 * 4096)
            .ok_or(Error::BufferTooSmall)?
            .copy_from_slice(big_elem.get(0..4096).ok_or(Error::BufferTooSmall)?);
        statq
            .get_mut(4096..4096 + 4096)
            .ok_or(Error::BufferTooSmall)?
            .copy_from_slice(big_elem.get(4096..8192).ok_or(Error::BufferTooSmall)?);
        statq
            .get_mut(4096 + 4096..4096 + 2 * 4096)
            .ok_or(Error::BufferTooSmall)?
            .copy_from_slice(big_elem.get(8192..12288).ok_or(Error::BufferTooSmall)?);

        // Publish only 2 of the 3 slots -> must report Incomplete without advancing rx_tail!
        regs.rx_head = 5;
        {
            let mut mem = MockMem {
                cmdq: &mut cmdq,
                statq: &mut statq,
            };
            assert_eq!(
                receive_status_whole(&mut q, &mut regs, &mut mem, &mut staging),
                Ok(ReceivedStatus::Incomplete)
            );
            assert_eq!(regs.rx_tail, 3);
        }

        // Publish the 3rd slot -> must reconstruct all 10,000 bytes and advance rx_tail to 6.
        regs.rx_head = 6;
        {
            let mut mem = MockMem {
                cmdq: &mut cmdq,
                statq: &mut statq,
            };
            assert_eq!(
                receive_status_whole(&mut q, &mut regs, &mut mem, &mut staging),
                Ok(ReceivedStatus::Record(NVDM_TYPE_GMCAPI))
            );
            assert_eq!(regs.rx_tail, 6);
            let el = decode_element(&staging)?;
            assert_eq!(el.nvdm_type, NVDM_TYPE_GMCAPI);
            assert_eq!(el.payload, &big_payload[..]);
        }
        Ok(())
    }
}
