//! Platform abstraction traits for Volt's `no_std` emulator core.

use alloc::vec::Vec;
use core::time::Duration;

/// Guest-physical RAM backing buffer.
pub trait PhysMap: Send + Sync {
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn as_slice(&self) -> &[u8];
    fn as_mut_slice(&mut self) -> &mut [u8];
    fn as_ptr(&self) -> *const u8 {
        self.as_slice().as_ptr()
    }
    fn as_mut_ptr(&mut self) -> *mut u8 {
        self.as_mut_slice().as_mut_ptr()
    }
}

impl PhysMap for Vec<u8> {
    fn len(&self) -> usize {
        Vec::len(self)
    }
    fn as_slice(&self) -> &[u8] {
        self.as_slice()
    }
    fn as_mut_slice(&mut self) -> &mut [u8] {
        self.as_mut_slice()
    }
}

/// Storage backend for VirtIO block devices.
#[allow(clippy::result_unit_err)]
pub trait BlockBackend: Send {
    fn len(&self) -> u64;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn read_at(&mut self, offset: u64, buf: &mut [u8]) -> Result<(), ()>;
    fn write_at(&mut self, offset: u64, buf: &[u8]) -> Result<(), ()>;
    fn flush(&mut self) -> Result<(), ()>;
}

impl BlockBackend for Vec<u8> {
    fn len(&self) -> u64 {
        self.len() as u64
    }

    fn read_at(&mut self, offset: u64, buf: &mut [u8]) -> Result<(), ()> {
        let start = usize::try_from(offset).map_err(|_| ())?;
        let end = start.checked_add(buf.len()).ok_or(())?;
        if end <= self.len() {
            buf.copy_from_slice(&self[start..end]);
            Ok(())
        } else {
            Err(())
        }
    }

    fn write_at(&mut self, offset: u64, buf: &[u8]) -> Result<(), ()> {
        let start = usize::try_from(offset).map_err(|_| ())?;
        let end = start.checked_add(buf.len()).ok_or(())?;
        if end > self.len() {
            self.resize(end, 0);
        }
        self[start..end].copy_from_slice(buf);
        Ok(())
    }

    fn flush(&mut self) -> Result<(), ()> {
        Ok(())
    }
}

/// Serial / UART output sink.
pub trait Console {
    fn write_byte(&mut self, byte: u8);
    fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_byte(b);
        }
    }
    fn flush(&mut self) {}
}

#[derive(Clone, Copy, Debug, Default)]
pub struct NullConsole;

impl Console for NullConsole {
    fn write_byte(&mut self, _byte: u8) {}
}

impl Console for Vec<u8> {
    fn write_byte(&mut self, byte: u8) {
        self.push(byte);
    }
    fn write_bytes(&mut self, bytes: &[u8]) {
        self.extend_from_slice(bytes);
    }
}

impl<F: FnMut(u8)> Console for F {
    fn write_byte(&mut self, byte: u8) {
        self(byte);
    }
}

/// Monotonic clock source for emulated timers and timeouts.
pub trait Clock: Send + Sync {
    fn now(&self) -> Duration;
}

/// Sleep/wait interface paired with [`Clock`] for paced WFI idling.
pub trait Timer: Clock {
    fn sleep(&self, duration: Duration);
}

#[derive(Clone, Copy, Debug, Default)]
pub struct NullClock;

impl Clock for NullClock {
    fn now(&self) -> Duration {
        Duration::ZERO
    }
}

impl Timer for NullClock {
    fn sleep(&self, _duration: Duration) {}
}
