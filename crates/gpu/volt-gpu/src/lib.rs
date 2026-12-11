//! Vendor-agnostic `#![no_std]` GPU driver traits and data types.
//!
//! Shared across kernel-space drivers (`volt-nv-kmd`, future `volt-amd-kmd`,
//! `volt-virtio-gpu-kmd`) and userspace ICDs (`volt-vk`, `volt-gl`) so graphics
//! APIs remain decoupled from any single hardware vendor.

#![no_std]

use volt_core::{PowerProfile, Result};
use volt_hal::PowerState;

/// Hardware GPU vendor classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuVendor {
    Nvidia,
    Amd,
    Virtio,
    Intel,
    Other(u16),
}

impl GpuVendor {
    pub const fn from_pci_vendor_id(vendor_id: u16) -> Self {
        match vendor_id {
            0x10DE => Self::Nvidia,
            0x1002 => Self::Amd,
            0x1AF4 => Self::Virtio,
            0x8086 => Self::Intel,
            other => Self::Other(other),
        }
    }
}

/// Hardware execution queue classes exposed by a GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QueueClass {
    Graphics,
    Compute,
    CopyDma,
    VideoDecode,
    VideoEncode,
}

/// Vendor-agnostic device capability summary queried by ICDs (`volt-vk`, `volt-gl`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuCaps {
    pub vendor: GpuVendor,
    pub pci_device_id: u16,
    pub vram_bytes: u64,
    pub supports_compute: bool,
    pub supports_graphics: bool,
    pub supports_mesh_shaders: bool,
}

/// Vendor-agnostic Kernel Mode Driver interface implemented by each hardware KMD
/// (`volt-nv-kmd`, future `volt-amd-kmd`, `volt-virtio-gpu-kmd`).
pub trait GpuKmd {
    fn caps(&self) -> GpuCaps;
    fn set_power_profile(&mut self, profile: PowerProfile) -> Result<()>;
    fn suspend(&mut self, target: PowerState) -> Result<()>;
    fn resume(&mut self) -> Result<()>;
}

/// Vendor-agnostic Userspace Mode Driver interface consumed by `volt-vk` and `volt-gl`.
pub trait GpuUmd {
    fn caps(&self) -> GpuCaps;
}
