//! Static-dispatch hardware execution backend for [`crate::hal::Device`].

use crate::hal::{ExtMem, Format, ImageId, Pipeline};
use crate::raster::{FragState, Vertex};

/// Parameters passed to a hardware backend for a single draw call.
pub struct DrawParams<'a> {
    pub color_id: ImageId,
    pub pipeline: &'a Pipeline,
    pub vertices: &'a [Vertex],
    pub indices: Option<&'a [u32]>,
    pub viewport: (i32, i32, u32, u32),
    pub scissor: Option<(i32, i32, u32, u32)>,
    pub frag_state: &'a FragState,
    pub width: u32,
    pub height: u32,
    pub pitch: u32,
    pub is_bgra: bool,
}

/// Static-dispatch hardware accelerator attached to a HAL [`crate::hal::Device`].
///
/// Using an enum instead of `dyn` keeps the draw/flush hot path statically
/// dispatched and collapses to a zero-sized type when no hardware backend
/// feature (`amdgpu`, `virtio`) is enabled.
#[derive(Default)]
pub enum HwBackend {
    /// Pure-software rasterization (no hardware accelerator attached).
    #[default]
    Software,
    #[cfg(feature = "amdgpu")]
    Amdgpu(alloc::boxed::Box<crate::hal::amdgpu::AmdgpuHardwareDriver>),
    #[cfg(feature = "virtio")]
    Virtio(crate::hal::virtio::VirtioGpuDriver),
}

#[allow(unused_variables)]
impl HwBackend {
    /// Allocate hardware-accessible backing memory for a color image, if the
    /// active backend manages its own image memory.
    #[inline]
    pub fn alloc_color_image(
        &mut self,
        id: ImageId,
        format: Format,
        width: u32,
        height: u32,
    ) -> Option<(u32, ExtMem)> {
        if !format.is_color() {
            return None;
        }
        match self {
            Self::Software => None,
            #[cfg(feature = "amdgpu")]
            Self::Amdgpu(hw) => {
                let unaligned_pitch = width * format.bytes_per_pixel();
                let pitch = (unaligned_pitch + 255) & !255;
                let size = (pitch as u64) * (height as u64);
                let bo = hw.alloc_gtt(size).ok()?;
                let ptr = bo.cpu_ptr();
                let len = bo.size() as usize;
                hw.image_bos.insert(id, bo);
                Some((pitch, ExtMem { ptr, len }))
            }
            #[cfg(feature = "virtio")]
            Self::Virtio(hw) => hw.alloc_color_image(id, format, width, height),
        }
    }

    /// Flush pending hardware work and release any backend resources owned by `id`.
    #[inline]
    pub fn destroy_image(&mut self, id: ImageId) {
        match self {
            Self::Software => {}
            #[cfg(feature = "amdgpu")]
            Self::Amdgpu(hw) => {
                let _ = hw.flush();
                hw.image_bos.remove(&id);
            }
            #[cfg(feature = "virtio")]
            Self::Virtio(hw) => hw.destroy_image(id),
        }
    }

    /// Flush any batched hardware commands so CPU reads/writes observe up-to-date memory.
    #[inline]
    pub fn flush(&mut self) {
        match self {
            Self::Software => {}
            #[cfg(feature = "amdgpu")]
            Self::Amdgpu(hw) => {
                let _ = hw.flush();
            }
            #[cfg(feature = "virtio")]
            Self::Virtio(hw) => {
                let _ = hw.flush();
            }
        }
    }

    /// Attempt to execute a draw call on hardware.
    ///
    /// Returns `true` if handled on hardware, or `false` if the caller should
    /// fall back to the software rasterizer (in which case any pending hardware
    /// work has already been flushed).
    #[inline]
    pub fn try_draw(&mut self, params: &DrawParams<'_>) -> bool {
        match self {
            Self::Software => false,
            #[cfg(feature = "amdgpu")]
            Self::Amdgpu(hw) => {
                if let Some(ps_key) =
                    hw.can_draw(Some(params.color_id), params.pipeline, params.frag_state)
                    && hw
                        .record_draw(
                            params.color_id,
                            params.pipeline,
                            params.vertices,
                            params.indices,
                            params.viewport,
                            params.scissor,
                            params.frag_state,
                            &ps_key,
                            params.width,
                            params.height,
                            params.pitch,
                            params.is_bgra,
                        )
                        .is_ok()
                {
                    return true;
                }
                let _ = hw.flush();
                false
            }
            #[cfg(feature = "virtio")]
            Self::Virtio(hw) => hw.try_draw(params),
        }
    }
}
