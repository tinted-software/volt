//! VirtIO-GPU hardware execution backend (`no_std`).
//!
//! Talks to a VirtIO-GPU device through an OS-independent [`VirtioGpuTransport`]
//! (Linux DRM `virtgpu`, FreeBSD/XNU drivers, or bare-metal MMIO virtqueues),
//! reusing the wire definitions in [`volt_hw::virtio_gpu`].

use crate::hal::backend::DrawParams;
use crate::hal::{ExtMem, Format, ImageId};
use alloc::boxed::Box;
use hashbrown::HashMap;
pub use volt_hw::virtio_gpu;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VirtioGpuError {
    NoDevice,
    Io(i32),
    Unsupported,
}

/// OS-independent transport for VirtIO-GPU resource management and command
/// submission (Linux DRM `virtgpu`, FreeBSD/XNU kexts, or bare-metal virtqueues).
pub trait VirtioGpuTransport: Send + Sync {
    /// Create a host-visible 2D/3D resource and return its resource ID.
    fn create_resource_2d(
        &mut self,
        format: u32,
        width: u32,
        height: u32,
    ) -> Result<u32, VirtioGpuError>;

    /// Unreference/destroy a VirtIO-GPU resource.
    fn unref_resource(&mut self, resource_id: u32) -> Result<(), VirtioGpuError>;

    /// Submit a 3D command buffer (e.g. virgl/venus/volt stream).
    fn submit_3d(&mut self, commands: &[u8]) -> Result<(), VirtioGpuError>;

    /// Synchronize/flush all pending submissions.
    fn flush(&mut self) -> Result<(), VirtioGpuError>;
}

/// VirtIO-GPU HAL driver backed by a [`VirtioGpuTransport`].
pub struct VirtioGpuDriver {
    pub transport: Box<dyn VirtioGpuTransport>,
    pub image_resources: HashMap<ImageId, u32>,
}

impl VirtioGpuDriver {
    pub fn from_transport(transport: Box<dyn VirtioGpuTransport>) -> Self {
        Self {
            transport,
            image_resources: HashMap::new(),
        }
    }

    pub fn alloc_color_image(
        &mut self,
        id: ImageId,
        format: Format,
        width: u32,
        height: u32,
    ) -> Option<(u32, ExtMem)> {
        let virtio_fmt = match format {
            Format::B8G8R8A8Unorm => virtio_gpu::VIRTIO_GPU_FORMAT_B8G8R8A8_UNORM,
            Format::R8G8B8A8Unorm => virtio_gpu::VIRTIO_GPU_FORMAT_R8G8B8A8_UNORM,
            _ => return None,
        };
        if let Ok(res_id) = self.transport.create_resource_2d(virtio_fmt, width, height) {
            self.image_resources.insert(id, res_id);
        }
        // Until blob/mapped-backing support is wired up, fall back to CPU-owned image storage.
        None
    }

    pub fn destroy_image(&mut self, id: ImageId) {
        let _ = self.transport.flush();
        if let Some(res_id) = self.image_resources.remove(&id) {
            let _ = self.transport.unref_resource(res_id);
        }
    }

    pub fn flush(&mut self) -> Result<(), VirtioGpuError> {
        self.transport.flush()
    }

    pub fn try_draw(&mut self, _params: &DrawParams<'_>) -> bool {
        // 3D command-stream encoding will submit via `self.transport.submit_3d(...)`.
        let _ = self.transport.flush();
        false
    }
}
