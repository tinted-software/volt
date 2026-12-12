//! Userspace Mode Driver (UMD) for NVIDIA GPUs.
//!
//! Strictly separated from kernel-space crates (`volt-nv-kmd`, `volt-nv-linux`).
//! Shares only the pure `#![no_std]` hardware/UAPI definitions from `volt-nv-hw`
//! (`volt_nv_hw::uapi`, the `/dev/volt_nv` ioctl ABI).

#![no_std]

use volt_core::Result;
use volt_gpu::{GpuCaps, GpuUmd, GpuVendor};
use volt_nv_hw::uapi::{CeCopy, MemAlloc, MemFree, QueryDevice, Telemetry};

/// Abstract transport between userspace ICDs and the kernel driver (DRM ioctl, OSDev IPC, or mock).
pub trait KmdTransport {
    fn query_device(&self, q: &mut QueryDevice) -> Result<()>;
    fn telemetry(&self, t: &mut Telemetry) -> Result<()>;
    fn mem_alloc(&self, a: &mut MemAlloc) -> Result<()>;
    fn mem_free(&self, f: &MemFree) -> Result<()>;
    fn ce_copy(&self, c: &mut CeCopy) -> Result<()>;
}

/// High-level userspace GPU device handle consumed by `volt-vk` and `volt-gl`.
#[derive(Debug)]
pub struct UmdDevice<T: KmdTransport> {
    transport: T,
    info: QueryDevice,
}

impl<T: KmdTransport> UmdDevice<T> {
    pub fn open(mut transport: T) -> Result<Self> {
        let mut info = QueryDevice::default();
        info.uapi_major = volt_nv_hw::uapi::VOLT_NV_UAPI_MAJOR;
        info.uapi_minor = volt_nv_hw::uapi::VOLT_NV_UAPI_MINOR;
        transport.query_device(&mut info)?;
        Ok(Self { transport, info })
    }

    #[inline]
    pub const fn info(&self) -> &QueryDevice {
        &self.info
    }

    #[inline]
    pub fn telemetry(&self, t: &mut Telemetry) -> Result<()> {
        self.transport.telemetry(t)
    }

    #[inline]
    pub fn mem_alloc(&self, a: &mut MemAlloc) -> Result<()> {
        self.transport.mem_alloc(a)
    }

    #[inline]
    pub fn mem_free(&self, f: &MemFree) -> Result<()> {
        self.transport.mem_free(f)
    }

    #[inline]
    pub fn ce_copy(&self, c: &mut CeCopy) -> Result<()> {
        self.transport.ce_copy(c)
    }
}

impl<T: KmdTransport> GpuUmd for UmdDevice<T> {
    fn caps(&self) -> GpuCaps {
        GpuCaps {
            vendor: GpuVendor::Nvidia,
            pci_device_id: self.info.pci_device_id,
            vram_bytes: self.info.vram_bytes,
            supports_compute: self.info.gsp_ready != 0,
            supports_graphics: self.info.gsp_ready != 0,
            supports_mesh_shaders: self.info.arch_id >= 0x80,
        }
    }
}
