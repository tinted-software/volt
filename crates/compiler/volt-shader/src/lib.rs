//! `#![no_std]` shader frontends for SPIR-V and GLSL.

#![no_std]

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(feature = "alloc")]
pub mod glsl;

use volt_core::{ByteView, Error, Result};

/// SPIR-V magic number (`0x07230203`).
pub const SPIRV_MAGIC: u32 = 0x0723_0203;

/// Graphics or compute shader stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShaderStage {
    Vertex,
    TessControl,
    TessEval,
    Geometry,
    Fragment,
    Compute,
    Task,
    Mesh,
}

/// Zero-copy parsed SPIR-V header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpirvHeader {
    pub version_major: u8,
    pub version_minor: u8,
    pub generator: u32,
    pub bound: u32,
}

/// Parses a SPIR-V binary header without copying or allocating.
pub fn parse_spirv_header(bytes: &[u8]) -> Result<SpirvHeader> {
    let mut view = ByteView::new(bytes);
    let magic = view.read_u32_le()?;
    if magic != SPIRV_MAGIC {
        return Err(Error::InvalidEncoding);
    }
    let version = view.read_u32_le()?;
    let generator = view.read_u32_le()?;
    let bound = view.read_u32_le()?;
    let _schema = view.read_u32_le()?;

    Ok(SpirvHeader {
        version_major: ((version >> 16) & 0xFF) as u8,
        version_minor: ((version >> 8) & 0xFF) as u8,
        generator,
        bound,
    })
}
