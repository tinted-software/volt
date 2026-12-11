//! Userspace Mode Driver (UMD) for NVIDIA GPUs.
//!
//! Strictly separated from kernel-space crates (`volt-nv-kmd`, `volt-nv-linux`).
//! Shares only the pure `#![no_std]` hardware/UAPI definitions from `volt-nv-hw`.

#![no_std]

use volt_core::Result;
use volt_gpu::{GpuCaps, GpuUmd, GpuVendor};
use volt_nv_hw::uapi::{DeviceInfo, SubmitDesc};

/// Abstract transport between userspace ICDs and the kernel driver (DRM ioctl, OSDev IPC, or mock).
pub trait KmdTransport {
    fn query_device(&self) -> Result<DeviceInfo>;
    fn submit(&self, desc: &SubmitDesc) -> Result<()>;
}

/// High-level userspace GPU device handle consumed by `volt-vk` and `volt-gl`.
#[derive(Debug)]
pub struct UmdDevice<T: KmdTransport> {
    transport: T,
    info: DeviceInfo,
}

impl<T: KmdTransport> UmdDevice<T> {
    pub fn open(transport: T) -> Result<Self> {
        let info = transport.query_device()?;
        Ok(Self { transport, info })
    }

    #[inline]
    pub const fn info(&self) -> &DeviceInfo {
        &self.info
    }

    #[inline]
    pub fn submit(&self, desc: &SubmitDesc) -> Result<()> {
        self.transport.submit(desc)
    }
}

impl<T: KmdTransport> GpuUmd for UmdDevice<T> {
    fn caps(&self) -> GpuCaps {
        GpuCaps {
            vendor: GpuVendor::Nvidia,
            pci_device_id: self.info.pci_device_id,
            vram_bytes: self.info.vram_bytes,
            supports_compute: true,
            supports_graphics: true,
            supports_mesh_shaders: self.info.sm_major >= 7,
        }
    }
}
