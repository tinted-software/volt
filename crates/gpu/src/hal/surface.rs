//! Scanout presentation surface traits and pixel formats.

/// Pixel format for [`Surface`] scanout presentation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PixelFormat {
    B8G8R8A8Unorm,
    B8G8R8X8Unorm,
    R8G8B8A8Unorm,
    R8G8B8X8Unorm,
}

/// Scanout presentation target for VirtIO-GPU and EGL.
pub trait Surface: Send {
    fn present(
        &mut self,
        width: u32,
        height: u32,
        stride_bytes: u32,
        format: PixelFormat,
        pixels: &[u8],
    );
}

#[derive(Clone, Copy, Debug, Default)]
pub struct NullSurface;

impl Surface for NullSurface {
    fn present(
        &mut self,
        _width: u32,
        _height: u32,
        _stride_bytes: u32,
        _format: PixelFormat,
        _pixels: &[u8],
    ) {
    }
}

impl<S: Surface + ?Sized> Surface for alloc::boxed::Box<S> {
    fn present(
        &mut self,
        width: u32,
        height: u32,
        stride_bytes: u32,
        format: PixelFormat,
        pixels: &[u8],
    ) {
        (**self).present(width, height, stride_bytes, format, pixels);
    }
}
