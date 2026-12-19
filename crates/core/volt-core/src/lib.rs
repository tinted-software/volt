//! Core `#![no_std]` zero-copy primitives for the Volt stack.
//!
//! Designed with zero external dependencies so it can be compiled directly via
//! Linux `kbuild`, custom OSDev kernels, or userspace targets.

#![no_std]

use core::fmt;
use core::marker::PhantomData;
use core::num::NonZeroU32;

/// Core error type with zero heap allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// Input buffer ended unexpectedly.
    UnexpectedEof,
    /// Output buffer does not have enough capacity.
    BufferTooSmall,
    /// Alignment requirement was not met.
    Misaligned,
    /// Encountered an invalid or unsupported encoding/opcode/format.
    InvalidEncoding,
    /// Requested feature or target is not supported.
    Unsupported,
    /// Hardware or device returned an error status.
    DeviceError(u32),
    /// Operation timed out.
    TimedOut,
    /// Resource temporarily unavailable; caller should retry or yield.
    WouldBlock,
    /// Out of memory / arena capacity exhausted.
    OutOfMemory,
}

/// Convenience result alias for `volt-core`.
pub type Result<T> = core::result::Result<T, Error>;

/// Compact 32-bit non-zero handle for cache-friendly, pointer-free arena/SoA storage.
#[repr(transparent)]
pub struct Id<T> {
    raw: NonZeroU32,
    _marker: PhantomData<fn() -> T>,
}

impl<T> Id<T> {
    /// Creates a handle from a zero-based index. Returns `None` if `index == u32::MAX`.
    #[inline]
    pub const fn from_index(index: u32) -> Option<Self> {
        match NonZeroU32::new(index.wrapping_add(1)) {
            Some(raw) => Some(Self {
                raw,
                _marker: PhantomData,
            }),
            None => None,
        }
    }

    /// Returns the zero-based index into the backing slice/arena.
    #[inline]
    pub const fn index(self) -> usize {
        (self.raw.get() - 1) as usize
    }

    /// Returns the raw non-zero `u32` representation.
    #[inline]
    pub const fn get(self) -> u32 {
        self.raw.get()
    }
}

impl<T> Clone for Id<T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Id<T> {}

impl<T> PartialEq for Id<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.raw == other.raw
    }
}

impl<T> Eq for Id<T> {}

impl<T> PartialOrd for Id<T> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl<T> Ord for Id<T> {
    #[inline]
    fn cmp(&self, other: &Self) -> core::cmp::Ordering {
        self.raw.cmp(&other.raw)
    }
}

impl<T> core::hash::Hash for Id<T> {
    #[inline]
    fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
        self.raw.hash(state);
    }
}

impl<T> fmt::Debug for Id<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Id({})", self.index())
    }
}

/// Zero-copy read cursor over a borrowed byte slice.
#[derive(Debug, Clone, Copy)]
pub struct ByteView<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteView<'a> {
    #[inline]
    pub const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    #[inline]
    pub const fn pos(&self) -> usize {
        self.pos
    }

    #[inline]
    pub const fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.remaining() == 0
    }

    #[inline]
    pub fn as_remaining_slice(&self) -> &'a [u8] {
        self.buf.get(self.pos..).unwrap_or(&[])
    }

    #[inline]
    pub fn read_bytes(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(len).ok_or(Error::UnexpectedEof)?;
        let slice = self.buf.get(self.pos..end).ok_or(Error::UnexpectedEof)?;
        self.pos = end;
        Ok(slice)
    }

    #[inline]
    pub fn read_u8(&mut self) -> Result<u8> {
        self.read_bytes(1)?
            .first()
            .copied()
            .ok_or(Error::UnexpectedEof)
    }

    #[inline]
    pub fn read_i8(&mut self) -> Result<i8> {
        Ok(self.read_u8()? as i8)
    }

    #[inline]
    pub fn read_u16_le(&mut self) -> Result<u16> {
        let b: [u8; 2] = self
            .read_bytes(2)?
            .try_into()
            .map_err(|_| Error::UnexpectedEof)?;
        Ok(u16::from_le_bytes(b))
    }

    #[inline]
    pub fn read_u32_le(&mut self) -> Result<u32> {
        let b: [u8; 4] = self
            .read_bytes(4)?
            .try_into()
            .map_err(|_| Error::UnexpectedEof)?;
        Ok(u32::from_le_bytes(b))
    }

    #[inline]
    pub fn read_i32_le(&mut self) -> Result<i32> {
        Ok(self.read_u32_le()? as i32)
    }

    #[inline]
    pub fn read_u64_le(&mut self) -> Result<u64> {
        let b: [u8; 8] = self
            .read_bytes(8)?
            .try_into()
            .map_err(|_| Error::UnexpectedEof)?;
        Ok(u64::from_le_bytes(b))
    }
}

/// Zero-copy write cursor into a caller-provided mutable byte slice.
#[derive(Debug)]
pub struct ByteWriter<'a> {
    buf: &'a mut [u8],
    pos: usize,
}

impl<'a> ByteWriter<'a> {
    #[inline]
    pub fn new(buf: &'a mut [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    #[inline]
    pub const fn written(&self) -> usize {
        self.pos
    }

    #[inline]
    pub const fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    #[inline]
    pub fn as_written(&self) -> &[u8] {
        self.buf.get(..self.pos).unwrap_or(self.buf)
    }

    #[inline]
    pub fn write_bytes(&mut self, data: &[u8]) -> Result<()> {
        let end = self
            .pos
            .checked_add(data.len())
            .ok_or(Error::BufferTooSmall)?;
        let dst = self
            .buf
            .get_mut(self.pos..end)
            .ok_or(Error::BufferTooSmall)?;
        dst.copy_from_slice(data);
        self.pos = end;
        Ok(())
    }

    #[inline]
    pub fn write_u8(&mut self, val: u8) -> Result<()> {
        self.write_bytes(&[val])
    }

    #[inline]
    pub fn write_u16_le(&mut self, val: u16) -> Result<()> {
        self.write_bytes(&val.to_le_bytes())
    }

    #[inline]
    pub fn write_u32_le(&mut self, val: u32) -> Result<()> {
        self.write_bytes(&val.to_le_bytes())
    }

    #[inline]
    pub fn write_i32_le(&mut self, val: i32) -> Result<()> {
        self.write_bytes(&val.to_le_bytes())
    }

    #[inline]
    pub fn write_u64_le(&mut self, val: u64) -> Result<()> {
        self.write_bytes(&val.to_le_bytes())
    }
}

/// System-wide power vs. performance hint shared across compiler, emulator, and GPU driver.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PowerProfile {
    /// Minimize energy consumption (aggressive idle/D3cold, lower clocks, fast low-CPU compilation).
    BatterySaver,
    /// Balance responsiveness, throughput, and power draw.
    #[default]
    Balanced,
    /// Maximize throughput and minimize tail latency (higher P-states, aggressive optimizations).
    Performance,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_view_and_writer_roundtrip() -> Result<()> {
        let mut storage = [0u8; 12];
        let mut writer = ByteWriter::new(&mut storage);
        writer.write_u32_le(0xDEAD_BEEF)?;
        writer.write_u64_le(0x0123_4567_89AB_CDEF)?;
        assert_eq!(writer.written(), 12);

        let mut view = ByteView::new(&storage);
        assert_eq!(view.read_u32_le()?, 0xDEAD_BEEF);
        assert_eq!(view.read_u64_le()?, 0x0123_4567_89AB_CDEF);
        assert!(view.is_empty());
        Ok(())
    }

    #[test]
    fn typed_id_index() -> Result<()> {
        struct Dummy;
        let id = Id::<Dummy>::from_index(0).ok_or(Error::InvalidEncoding)?;
        assert_eq!(id.index(), 0);
        assert_eq!(id.get(), 1);
        assert!(Id::<Dummy>::from_index(u32::MAX).is_none());
        Ok(())
    }
}
