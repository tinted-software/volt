//! `#![no_std]` virtual device models for `volt-emu`.

#![no_std]

use volt_core::Result;

/// Virtual MMIO device attached to an emulated guest bus.
pub trait VirtualDevice {
    fn name(&self) -> &'static str;
    fn mmio_read(&mut self, offset: u64, size: u8) -> Result<u64>;
    fn mmio_write(&mut self, offset: u64, size: u8, value: u64) -> Result<()>;
}
