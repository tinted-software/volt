//! Userspace Mode Driver (UMD) for NVIDIA GPUs.
//!
//! Strictly separated from kernel-space crates (`volt-nv-kmd`, `volt-nv-linux`).
//! Shares only the pure `#![no_std]` hardware/UAPI definitions from `volt-nv-hw`
//! (`volt_nv_hw::uapi`, the `/dev/volt_nv` ioctl ABI).

#![no_std]

use volt_core::Result;
use volt_gpu::{GpuCaps, GpuUmd, GpuVendor};
use volt_nv_hw::uapi::{
    CeCopy, ChannelCreate, ChannelDestroy, MemAlloc, MemFree, QueryDevice, Submit, Telemetry,
    VmBind, Wait,
};

/// Abstract transport between userspace ICDs and the kernel driver (DRM ioctl, OSDev IPC, or mock).
pub trait KmdTransport {
    fn query_device(&self, q: &mut QueryDevice) -> Result<()>;
    fn telemetry(&self, t: &mut Telemetry) -> Result<()>;
    fn mem_alloc(&self, a: &mut MemAlloc) -> Result<()>;
    fn mem_free(&self, f: &MemFree) -> Result<()>;
    fn ce_copy(&self, c: &mut CeCopy) -> Result<()>;
    fn vm_bind(&self, b: &VmBind) -> Result<()>;
    fn channel_create(&self, c: &mut ChannelCreate) -> Result<()>;
    fn channel_destroy(&self, d: &ChannelDestroy) -> Result<()>;
    fn submit(&self, s: &mut Submit) -> Result<()>;
    fn wait(&self, w: &mut Wait) -> Result<()>;
}

/// High-level userspace GPU device handle consumed by `volt-vk` and `volt-gl`.
#[derive(Debug)]
pub struct UmdDevice<T: KmdTransport> {
    transport: T,
    info: QueryDevice,
}

impl<T: KmdTransport> UmdDevice<T> {
    pub fn open(transport: T) -> Result<Self> {
        let mut info = QueryDevice {
            uapi_major: volt_nv_hw::uapi::VOLT_NV_UAPI_MAJOR,
            uapi_minor: volt_nv_hw::uapi::VOLT_NV_UAPI_MINOR,
            ..QueryDevice::default()
        };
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

    #[inline]
    pub fn vm_bind(&self, b: &VmBind) -> Result<()> {
        self.transport.vm_bind(b)
    }

    #[inline]
    pub fn channel_create(&self, c: &mut ChannelCreate) -> Result<()> {
        self.transport.channel_create(c)
    }

    #[inline]
    pub fn channel_destroy(&self, d: &ChannelDestroy) -> Result<()> {
        self.transport.channel_destroy(d)
    }

    #[inline]
    pub fn submit(&self, s: &mut Submit) -> Result<()> {
        self.transport.submit(s)
    }

    #[inline]
    pub fn wait(&self, w: &mut Wait) -> Result<()> {
        self.transport.wait(w)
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
