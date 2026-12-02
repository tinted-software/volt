#![cfg_attr(not(feature = "std"), no_std)]

//! Pure-Rust software/AMDGPU rasterizer, HAL, DRM, WSI, and GLES 1.1 graphics stack.

extern crate alloc;
#[cfg(any(feature = "std", test))]
extern crate std;

pub mod hal;
pub mod raster;
pub mod shader;

#[cfg(feature = "drm")]
pub mod drm;
#[cfg(feature = "gles")]
pub mod gles;
#[cfg(feature = "wsi")]
pub mod wsi;

pub use hal::{
    Buffer, BufferId, Cmd, CommandBuffer, DescriptorSet, DescriptorSetId, Device, DrawParams,
    Format, HwBackend, Image, ImageId, IndexType, Instance, Limits, NullSurface, PhysicalDevice,
    Pipeline, PipelineId, PixelFormat, Queue, Surface,
};
pub use raster::{FragFn, FragState, RasterState, SampledTexture, Targets, Varyings, Vertex};
