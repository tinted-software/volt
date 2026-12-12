//! Zero-copy `#![no_std]` NVIDIA hardware definitions and kernel/userspace UAPI contract.
//!
//! Shared between kernel space (`volt-nv-gsp`, `volt-nv-kmd`, `volt-nv-linux`) and
//! userspace (`volt-nv-umd`) without duplicating register layouts, pushbuffer headers,
//! or command submission ABI structures.

#![no_std]

pub mod chipset;
pub mod mmu;
pub mod regs;

use volt_core::{ByteWriter, Result};

/// NVIDIA PCI vendor ID (`0x10DE`).
pub const PCI_VENDOR_NVIDIA: u16 = 0x10DE;

/// Zero-copy GPFIFO / pushbuffer method header encoder (NV_FIFO_DMA).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PushMethodHeader {
    pub subchannel: u8,
    pub method: u16,
    pub count: u16,
    pub incrementing: bool,
}

impl PushMethodHeader {
    /// Encodes a 32-bit NVIDIA pushbuffer method header word.
    #[inline]
    pub const fn to_u32(self) -> u32 {
        let mode: u32 = if self.incrementing { 0x1 } else { 0x3 };
        (mode << 29)
            | (((self.count as u32) & 0x1FFF) << 16)
            | (((self.subchannel as u32) & 0x7) << 13)
            | (((self.method as u32) >> 2) & 0x0FFF)
    }

    #[inline]
    pub fn write_to(self, writer: &mut ByteWriter<'_>) -> Result<()> {
        writer.write_u32_le(self.to_u32())
    }
}

/// Versioned kernel <-> userspace UAPI ABI structures (zero-copy `#[repr(C)]`).
pub mod uapi {
    pub const UAPI_VERSION_MAJOR: u16 = 0;
    pub const UAPI_VERSION_MINOR: u16 = 1;

    /// Device query payload returned by KMD to UMD.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    #[repr(C)]
    pub struct DeviceInfo {
        pub uapi_major: u16,
        pub uapi_minor: u16,
        pub pci_device_id: u16,
        pub sm_major: u8,
        pub sm_minor: u8,
        pub vram_bytes: u64,
        pub gsp_ready: u8,
        pub _reserved: [u8; 7],
    }

    /// Command submission descriptor passed from UMD to KMD.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    #[repr(C)]
    pub struct SubmitDesc {
        pub channel_id: u32,
        pub flags: u32,
        pub gpfifo_va: u64,
        pub gpfifo_entries: u32,
        pub sync_handle: u32,
    }
}
