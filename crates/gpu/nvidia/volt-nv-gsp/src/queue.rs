//! Zero-copy `#![no_std]` NVIDIA GSP Command/Message Queue ring buffer.
//!
//! Layout matches NVIDIA's 4KB-page-aligned `NV_GSP_MSG_QUEUE` DMA buffer:
//! - Page 0 (`0..4096`): Queue header page containing TX write pointer and RX read pointer.
//! - Pages `1..=num_pages`: Circular ring of 4KB slots storing `GspMsgElementHeader` + `GspRpcHeader` + payload.

use crate::rpc::{GspRpcHeader, RpcFunction};
use volt_core::{ByteView, ByteWriter, Error, Result};

/// Hardware page granularity of GSP command/message queue slots (4 KiB).
pub const GSP_PAGE_SIZE: usize = 4096;

/// Size of `GspMsgElementHeader` in bytes (`auth_tag[16] + aad[16] + 4 * u32`).
pub const GSP_MSG_ELEMENT_HEADER_SIZE: usize = 48;

/// Offset of `check_sum` within `GspMsgElementHeader` (after `auth_tag[16]` and `aad[16]`).
const CHECKSUM_FIELD_OFFSET: usize = 32;

/// Offset of the TX `write_ptr` (u32) inside metadata page 0.
const META_WRITE_PTR_OFFSET: usize = 0;
/// Offset of the RX `read_ptr` (u32) inside metadata page 0 (separate cache line).
const META_READ_PTR_OFFSET: usize = 64;

/// 48-byte `GSP_MSG_QUEUE_ELEMENT` header prefixing every RPC in the ring.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GspMsgElementHeader {
    pub auth_tag: [u8; 16],
    pub aad: [u8; 16],
    pub check_sum: u32,
    pub seq_num: u32,
    pub elem_count: u32,
    pub pad: u32,
}

impl GspMsgElementHeader {
    pub fn encode(&self, writer: &mut ByteWriter<'_>) -> Result<()> {
        writer.write_bytes(&self.auth_tag)?;
        writer.write_bytes(&self.aad)?;
        writer.write_u32_le(self.check_sum)?;
        writer.write_u32_le(self.seq_num)?;
        writer.write_u32_le(self.elem_count)?;
        writer.write_u32_le(self.pad)
    }

    pub fn decode(view: &mut ByteView<'_>) -> Result<Self> {
        let mut auth_tag = [0u8; 16];
        let mut aad = [0u8; 16];
        auth_tag.copy_from_slice(view.read_bytes(16)?);
        aad.copy_from_slice(view.read_bytes(16)?);
        Ok(Self {
            auth_tag,
            aad,
            check_sum: view.read_u32_le()?,
            seq_num: view.read_u32_le()?,
            elem_count: view.read_u32_le()?,
            pad: view.read_u32_le()?,
        })
    }
}

/// Computes NVIDIA's folded 64-bit XOR checksum over a stream of bytes.
#[derive(Debug, Default, Clone, Copy)]
struct XorChecksum {
    acc: u64,
    pending: [u8; 8],
    pending_len: usize,
}

impl XorChecksum {
    #[inline]
    fn update(&mut self, mut data: &[u8]) {
        if self.pending_len > 0 {
            let take = (8 - self.pending_len).min(data.len());
            if let (Some(dst), Some(src)) = (
                self.pending
                    .get_mut(self.pending_len..self.pending_len + take),
                data.get(..take),
            ) {
                dst.copy_from_slice(src);
            }
            self.pending_len += take;
            data = data.get(take..).unwrap_or(&[]);
            if self.pending_len == 8 {
                self.acc ^= u64::from_le_bytes(self.pending);
                self.pending = [0u8; 8];
                self.pending_len = 0;
            }
        }
        let (chunks, rem) = data.as_chunks::<8>();
        for chunk in chunks {
            self.acc ^= u64::from_le_bytes(*chunk);
        }
        if !rem.is_empty()
            && let Some(dst) = self.pending.get_mut(..rem.len())
        {
            dst.copy_from_slice(rem);
            self.pending_len = rem.len();
        }
    }

    #[inline]
    fn finish(mut self) -> u32 {
        if self.pending_len > 0 {
            self.acc ^= u64::from_le_bytes(self.pending);
        }
        ((self.acc >> 32) ^ (self.acc & 0xFFFF_FFFF)) as u32
    }
}

/// Zero-copy view over a 4KB-page-aligned GSP ring buffer (metadata page + `num_pages` data pages).
#[derive(Debug)]
pub struct GspRingQueue<'a> {
    buf: &'a mut [u8],
    num_pages: u32,
}

impl<'a> GspRingQueue<'a> {
    /// Wraps a DMA-backed byte slice as a GSP ring queue.
    ///
    /// Requires `buf.len()` to be a multiple of `GSP_PAGE_SIZE` with at least 3 pages
    /// (1 metadata page + >= 2 ring data pages).
    pub fn new(buf: &'a mut [u8]) -> Result<Self> {
        if !buf.len().is_multiple_of(GSP_PAGE_SIZE) {
            return Err(Error::Misaligned);
        }

        let total_pages = buf.len() / GSP_PAGE_SIZE;
        if total_pages < 3 {
            return Err(Error::BufferTooSmall);
        }
        Ok(Self {
            buf,
            num_pages: (total_pages - 1) as u32,
        })
    }

    /// Resets metadata pointers to 0.
    pub fn reset(&mut self) {
        self.set_write_ptr(0);
        self.set_read_ptr(0);
    }

    #[inline]
    pub const fn num_pages(&self) -> u32 {
        self.num_pages
    }

    #[inline]
    pub fn write_ptr(&self) -> u32 {
        self.buf
            .get(META_WRITE_PTR_OFFSET..META_WRITE_PTR_OFFSET + 4)
            .and_then(|s| <[u8; 4]>::try_from(s).ok())
            .map(u32::from_le_bytes)
            .unwrap_or(0)
    }

    #[inline]
    pub fn set_write_ptr(&mut self, ptr: u32) {
        if let Some(dst) = self
            .buf
            .get_mut(META_WRITE_PTR_OFFSET..META_WRITE_PTR_OFFSET + 4)
        {
            dst.copy_from_slice(&ptr.to_le_bytes());
        }
    }

    #[inline]
    pub fn read_ptr(&self) -> u32 {
        self.buf
            .get(META_READ_PTR_OFFSET..META_READ_PTR_OFFSET + 4)
            .and_then(|s| <[u8; 4]>::try_from(s).ok())
            .map(u32::from_le_bytes)
            .unwrap_or(0)
    }

    #[inline]
    pub fn set_read_ptr(&mut self, ptr: u32) {
        if let Some(dst) = self
            .buf
            .get_mut(META_READ_PTR_OFFSET..META_READ_PTR_OFFSET + 4)
        {
            dst.copy_from_slice(&ptr.to_le_bytes());
        }
    }

    /// Returns the number of free 4KB pages available for TX (leaves 1 sentinel page).
    #[inline]
    pub fn free_pages(&self) -> u32 {
        let w = self.write_ptr();
        let r = self.read_ptr();
        let used = (w + self.num_pages - r) % self.num_pages;
        self.num_pages - 1 - used
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.write_ptr() == self.read_ptr()
    }

    /// Encodes and pushes a GSP RPC into the ring buffer without heap allocation.
    ///
    /// Returns the updated `write_ptr` value to write to `NV_PGSP_QUEUE_HEAD_0`.
    pub fn push_rpc(
        &mut self,
        function: RpcFunction,
        sequence: u32,
        payload: &[u8],
    ) -> Result<u32> {
        let total_bytes = GSP_MSG_ELEMENT_HEADER_SIZE + GspRpcHeader::SIZE + payload.len();
        let elem_count = total_bytes.div_ceil(GSP_PAGE_SIZE) as u32;
        if elem_count > self.free_pages() {
            return Err(Error::WouldBlock);
        }

        let rpc_hdr = GspRpcHeader::new(function, sequence, payload.len());
        let mut elem_hdr = GspMsgElementHeader {
            seq_num: sequence,
            elem_count,
            ..Default::default()
        };

        // Serialize headers into small stack buffers to compute checksum cleanly.
        let mut elem_buf = [0u8; GSP_MSG_ELEMENT_HEADER_SIZE];
        let mut rpc_buf = [0u8; GspRpcHeader::SIZE];
        elem_hdr.encode(&mut ByteWriter::new(&mut elem_buf))?;
        rpc_hdr.encode(&mut ByteWriter::new(&mut rpc_buf))?;

        let mut csum = XorChecksum::default();
        csum.update(elem_buf.get(CHECKSUM_FIELD_OFFSET..).unwrap_or(&[]));
        csum.update(&rpc_buf);
        csum.update(payload);
        elem_hdr.check_sum = csum.finish();

        // Re-encode with finalized checksum.
        elem_hdr.encode(&mut ByteWriter::new(&mut elem_buf))?;

        let start_page = self.write_ptr();
        let mut byte_cursor = 0usize;
        self.write_wrapped(start_page, &mut byte_cursor, &elem_buf);
        self.write_wrapped(start_page, &mut byte_cursor, &rpc_buf);
        self.write_wrapped(start_page, &mut byte_cursor, payload);

        // Zero-fill trailing bytes in the final 4KB page for clean DMA/checksum hygiene.
        let padded_bytes = (elem_count as usize) * GSP_PAGE_SIZE;
        self.zero_wrapped(start_page, byte_cursor, padded_bytes - byte_cursor);

        let next_write = (start_page + elem_count) % self.num_pages;
        self.set_write_ptr(next_write);
        Ok(next_write)
    }

    /// Pops and validates the next GSP RPC from the ring buffer into `payload_out`.
    ///
    /// Returns `Ok(None)` if the queue is empty, or `Ok(Some((header, payload_len)))`.
    pub fn pop_rpc(&mut self, payload_out: &mut [u8]) -> Result<Option<(GspRpcHeader, usize)>> {
        if self.is_empty() {
            return Ok(None);
        }

        let start_page = self.read_ptr();
        let mut byte_cursor = 0usize;

        let mut elem_buf = [0u8; GSP_MSG_ELEMENT_HEADER_SIZE];
        let mut rpc_buf = [0u8; GspRpcHeader::SIZE];
        self.read_wrapped(start_page, &mut byte_cursor, &mut elem_buf);
        self.read_wrapped(start_page, &mut byte_cursor, &mut rpc_buf);

        let elem_hdr = GspMsgElementHeader::decode(&mut ByteView::new(&elem_buf))?;
        if elem_hdr.elem_count == 0 || elem_hdr.elem_count >= self.num_pages {
            return Err(Error::InvalidEncoding);
        }

        let rpc_hdr = GspRpcHeader::decode(&mut ByteView::new(&rpc_buf))?;
        let payload_len = rpc_hdr.payload_len()?;
        let payload_slice = payload_out
            .get_mut(..payload_len)
            .ok_or(Error::BufferTooSmall)?;

        self.read_wrapped(start_page, &mut byte_cursor, payload_slice);

        // Verify XOR checksum (clearing the stored checksum field during calculation).
        let mut elem_check = elem_buf;
        if let Some(slot) = elem_check.get_mut(CHECKSUM_FIELD_OFFSET..CHECKSUM_FIELD_OFFSET + 4) {
            slot.fill(0);
        }
        let mut csum = XorChecksum::default();
        csum.update(elem_check.get(CHECKSUM_FIELD_OFFSET..).unwrap_or(&[]));
        csum.update(&rpc_buf);
        csum.update(
            payload_out
                .get(..payload_len)
                .ok_or(Error::BufferTooSmall)?,
        );
        if csum.finish() != elem_hdr.check_sum {
            return Err(Error::InvalidEncoding);
        }

        let next_read = (start_page + elem_hdr.elem_count) % self.num_pages;
        self.set_read_ptr(next_read);
        Ok(Some((rpc_hdr, payload_len)))
    }

    fn write_wrapped(&mut self, start_page: u32, cursor: &mut usize, mut src: &[u8]) {
        let data_bytes = (self.num_pages as usize) * GSP_PAGE_SIZE;
        while !src.is_empty() {
            let ring_offset = ((start_page as usize) * GSP_PAGE_SIZE + *cursor) % data_bytes;
            let chunk = src.len().min(data_bytes - ring_offset);
            let abs = GSP_PAGE_SIZE + ring_offset;
            let (Some(dst), Some(s)) = (self.buf.get_mut(abs..abs + chunk), src.get(..chunk))
            else {
                return;
            };
            dst.copy_from_slice(s);
            *cursor += chunk;
            src = src.get(chunk..).unwrap_or(&[]);
        }
    }

    fn zero_wrapped(&mut self, start_page: u32, mut cursor: usize, mut len: usize) {
        let data_bytes = (self.num_pages as usize) * GSP_PAGE_SIZE;
        while len > 0 {
            let ring_offset = ((start_page as usize) * GSP_PAGE_SIZE + cursor) % data_bytes;
            let chunk = len.min(data_bytes - ring_offset);
            let abs = GSP_PAGE_SIZE + ring_offset;
            let Some(dst) = self.buf.get_mut(abs..abs + chunk) else {
                return;
            };
            dst.fill(0);
            cursor += chunk;
            len -= chunk;
        }
    }

    fn read_wrapped(&self, start_page: u32, cursor: &mut usize, mut dst: &mut [u8]) {
        let data_bytes = (self.num_pages as usize) * GSP_PAGE_SIZE;
        while !dst.is_empty() {
            let ring_offset = ((start_page as usize) * GSP_PAGE_SIZE + *cursor) % data_bytes;
            let chunk = dst.len().min(data_bytes - ring_offset);
            let abs = GSP_PAGE_SIZE + ring_offset;
            let (Some(d), Some(s)) = (dst.get_mut(..chunk), self.buf.get(abs..abs + chunk)) else {
                return;
            };
            d.copy_from_slice(s);
            *cursor += chunk;
            dst = dst.get_mut(chunk..).unwrap_or(&mut []);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_queue_wrap_around_and_checksum() -> Result<()> {
        // 1 metadata page + 4 ring pages = 5 * 4096 bytes.
        let mut backing = [0u8; 5 * GSP_PAGE_SIZE];
        let mut q = GspRingQueue::new(&mut backing)?;
        q.reset();
        assert_eq!(q.num_pages(), 4);
        assert_eq!(q.free_pages(), 3);

        // Push 2 single-page RPCs, pop them, then push a multi-page RPC that wraps across page 3 -> 0.
        let p1 = b"gsp-system-info";
        assert_eq!(q.push_rpc(RpcFunction::GspRmControl, 1, p1)?, 1);
        assert_eq!(q.push_rpc(RpcFunction::AllocRoot, 2, b"reg")?, 2);

        let mut out = [0u8; 6000];
        let (h1, l1) = q.pop_rpc(&mut out)?.ok_or(Error::WouldBlock)?;
        assert_eq!(h1.sequence, 1);
        assert_eq!(out.get(..l1), Some(p1.as_slice()));

        let (h2, l2) = q.pop_rpc(&mut out)?.ok_or(Error::WouldBlock)?;
        assert_eq!(h2.sequence, 2);
        assert_eq!(out.get(..l2), Some(b"reg".as_slice()));
        assert!(q.is_empty());

        // Multi-page payload (> 4096 bytes) starting at page 2, wrapping past page 3 into page 0.
        let mut big = [0u8; 5000];
        for (i, b) in big.iter_mut().enumerate() {
            *b = (i & 0xFF) as u8;
        }
        // Uses 2 pages: page 2 and page 3 -> next write_ptr wraps to 0.
        assert_eq!(q.push_rpc(RpcFunction::GspRmAlloc, 3, &big)?, 0);

        let (h3, l3) = q.pop_rpc(&mut out)?.ok_or(Error::WouldBlock)?;
        assert_eq!(h3.sequence, 3);
        assert_eq!(l3, big.len());
        assert_eq!(out.get(..l3), Some(big.as_slice()));
        assert!(q.is_empty());
        Ok(())
    }

    #[test]
    fn ring_queue_detects_corrupted_payload() -> Result<()> {
        let mut backing = [0u8; 4 * GSP_PAGE_SIZE];
        let mut q = GspRingQueue::new(&mut backing)?;
        q.reset();
        q.push_rpc(RpcFunction::GspInitDone, 7, b"hello")?;

        // Corrupt a byte inside page 0 of the ring (absolute offset 4096 + 80).
        let corrupt = backing
            .get_mut(GSP_PAGE_SIZE + GSP_MSG_ELEMENT_HEADER_SIZE + GspRpcHeader::SIZE)
            .ok_or(Error::BufferTooSmall)?;
        *corrupt ^= 0xFF;

        let mut q2 = GspRingQueue::new(&mut backing)?;
        let mut out = [0u8; 64];
        assert_eq!(q2.pop_rpc(&mut out), Err(Error::InvalidEncoding));
        Ok(())
    }
}
