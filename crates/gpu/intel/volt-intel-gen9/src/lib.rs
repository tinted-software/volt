//! Linux i915 render-node backend for Intel Gen9 linear RGBA8 pbuffers.
//!
//! The Gen9 command stream is based on mesa.v (see `LICENSE-MESA-V`).

#![cfg(all(target_os = "linux", any(target_arch = "x86", target_arch = "x86_64")))]

extern crate alloc;

mod drm;
mod gen9;

use core::mem::{size_of, size_of_val};
use std::io::{self, ErrorKind};
use std::path::Path;

use drm::{Buffer, ExecObject, Relocation};
use gen9::Role;
use volt_gpu::{GpuCaps, GpuUmd, GpuVendor};

/// Largest width for a linear surface with 64-byte rows and signed BLT pitch.
pub const MAX_SURFACE_WIDTH: u32 = 8176;
/// Largest supported surface height.
pub const MAX_SURFACE_HEIGHT: u32 = 8191;
/// Largest vertex count whose packed attributes fit the Gen9 vertex-buffer size field.
pub const MAX_DRAW_VERTICES: usize = u32::MAX as usize / size_of::<[[f32; 4]; 3]>();

const RENDER_RING: u64 = 1;
const BLT_RING: u64 = 3;
const STATE_PAGE: u64 = 4096;
const KERNEL_ALIGN: usize = 64;

/// An open Gen9 i915 render node.
#[derive(Debug)]
pub struct Device(drm::Device);

/// A single-sample, linear RGBA8 render target.
#[derive(Debug)]
pub struct Surface {
    buffer: Buffer,
    width: u32,
    height: u32,
    pitch: u32,
}

impl Surface {
    pub const fn width(&self) -> u32 {
        self.width
    }

    pub const fn height(&self) -> u32 {
        self.height
    }
}

impl GpuUmd for Device {
    fn caps(&self) -> GpuCaps {
        GpuCaps {
            vendor: GpuVendor::Intel,
            pci_device_id: self.0.pci_device_id(),
            vram_bytes: 0, // Integrated GPU; GEM allocates from system memory.
            supports_compute: false,
            supports_graphics: true,
            supports_mesh_shaders: false,
        }
    }
}

impl Device {
    pub fn open(path: &Path) -> io::Result<Self> {
        drm::Device::open(path).map(Self)
    }

    pub fn create_surface(&self, width: u32, height: u32) -> io::Result<Surface> {
        if !(1..=MAX_SURFACE_WIDTH).contains(&width) || !(1..=MAX_SURFACE_HEIGHT).contains(&height)
        {
            return Err(invalid("unsupported Gen9 surface dimensions"));
        }
        let pitch = (width * 4).next_multiple_of(64);
        let buffer = self.0.alloc(u64::from(pitch) * u64::from(height))?;
        Ok(Surface {
            buffer,
            width,
            height,
            pitch,
        })
    }

    pub fn clear(&self, surface: &Surface, rgba: [u8; 4]) -> io::Result<()> {
        let commands = gen9::clear(
            surface.width,
            surface.height,
            surface.pitch,
            u32::from_le_bytes(rgba),
        );
        let batch = self.upload(as_bytes(&commands.words))?;
        let relocs: Vec<_> = commands
            .relocs
            .iter()
            .map(|r| relocation(r, &surface.buffer))
            .collect();
        self.0.submit(
            &[
                object(&surface.buffer, &[], true),
                object(&batch, &relocs, false),
            ],
            batch_len(&commands.words)?,
            BLT_RING,
        )
    }

    /// Draw sequential triangles. Each vertex contains two vec4 attributes and a reserved vec4.
    /// The supplied SIMD8 kernels must use the Gen9 VUE and render-target message ABI.
    /// The viewport uses OpenGL's lower-left origin.
    pub fn draw(
        &self,
        surface: &Surface,
        viewport: [i32; 4],
        vertices: &[[[f32; 4]; 3]],
        vertex: &[u32],
        fragment: &[u32],
    ) -> io::Result<()> {
        let count = vertices.len() - (vertices.len() % 3);
        let [x, y, width, height] = viewport;
        if count == 0 || width == 0 || height == 0 {
            return Ok(());
        }
        if width < 0
            || height < 0
            || x.checked_add(width).is_none()
            || y.checked_add(height).is_none()
        {
            return Err(invalid("invalid Gen9 viewport"));
        }
        if count > MAX_DRAW_VERTICES {
            return Err(invalid("Gen9 vertex buffer too large"));
        }
        if vertex.is_empty()
            || fragment.is_empty()
            || !vertex.len().is_multiple_of(4)
            || !fragment.len().is_multiple_of(4)
        {
            return Err(invalid(
                "Gen9 kernels must contain complete 128-bit instructions",
            ));
        }
        let vs = as_bytes(vertex);
        let ps = as_bytes(fragment);
        let ps_offset = vs
            .len()
            .checked_next_multiple_of(KERNEL_ALIGN)
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| invalid("Gen9 vertex kernel too large"))?;
        let instructions = self
            .0
            .alloc(u64::from(ps_offset) + ps.len() as u64 + KERNEL_ALIGN as u64)?;
        instructions.write(0, vs)?;
        instructions.write(u64::from(ps_offset), ps)?;

        let encoded = gen9::draw(
            surface.width,
            surface.height,
            surface.pitch,
            viewport,
            count as u32,
            ps_offset,
        );
        let vertex_buffer = self.upload(as_bytes(vertices.split_at(count).0))?;
        let surface_state = self.0.alloc(STATE_PAGE)?;
        surface_state.write(0, as_bytes(&encoded.surface))?;
        let dynamic = self.0.alloc(STATE_PAGE)?;
        dynamic.write(0, as_bytes(&encoded.dynamic))?;
        let batch = self.upload(as_bytes(&encoded.batch.words))?;

        let state_reloc = relocation(&encoded.surface_reloc, &surface.buffer);
        let relocs: Vec<_> = encoded
            .batch
            .relocs
            .iter()
            .map(|r| {
                let target = match r.target {
                    Role::Target => &surface.buffer,
                    Role::Vertex => &vertex_buffer,
                    Role::Instruction => &instructions,
                    Role::Surface => &surface_state,
                    Role::Dynamic => &dynamic,
                };
                relocation(r, target)
            })
            .collect();
        self.0.submit(
            &[
                object(&surface.buffer, &[], true),
                object(&surface_state, core::slice::from_ref(&state_reloc), false),
                object(&dynamic, &[], true), // Also contains PIPE_CONTROL scratch.
                object(&vertex_buffer, &[], false),
                object(&instructions, &[], false),
                object(&batch, &relocs, false),
            ],
            batch_len(&encoded.batch.words)?,
            RENDER_RING,
        )
    }

    /// Read a packed, in-bounds RGBA8 rectangle, bottom row first.
    pub fn read_rgba8(
        &self,
        surface: &Surface,
        x: i32,
        y: i32,
        width: u32,
        height: u32,
        dest: &mut [u8],
    ) -> io::Result<()> {
        if width == 0 || height == 0 {
            return Ok(());
        }
        let (Ok(x), Ok(y)) = (u32::try_from(x), u32::try_from(y)) else {
            return Err(invalid("read rectangle outside Gen9 surface"));
        };
        if width > surface.width
            || height > surface.height
            || x > surface.width - width
            || y > surface.height - height
        {
            return Err(invalid("read rectangle outside Gen9 surface"));
        }
        let row_bytes = width as usize * 4;
        let dest = dest
            .get_mut(..row_bytes * height as usize)
            .ok_or_else(|| invalid("short RGBA8 read destination"))?;
        for (row, bytes) in dest.chunks_exact_mut(row_bytes).enumerate() {
            let hw_y = surface.height - 1 - y - row as u32;
            let offset = u64::from(hw_y) * u64::from(surface.pitch) + u64::from(x) * 4;
            surface.buffer.read(offset, bytes)?;
        }
        Ok(())
    }

    pub fn finish(&self, surface: &Surface) -> io::Result<()> {
        surface.buffer.wait()
    }

    fn upload(&self, bytes: &[u8]) -> io::Result<Buffer> {
        let buffer = self.0.alloc(bytes.len() as u64)?;
        buffer.write(0, bytes)?;
        Ok(buffer)
    }
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(ErrorKind::InvalidInput, message)
}

fn batch_len(words: &[u32]) -> io::Result<u32> {
    u32::try_from(size_of_val(words)).map_err(|_| invalid("Gen9 batch too large"))
}

fn object<'a>(buffer: &'a Buffer, relocations: &'a [Relocation], write: bool) -> ExecObject<'a> {
    ExecObject {
        buffer,
        relocations,
        write,
    }
}

fn relocation(r: &gen9::Reloc, target: &Buffer) -> Relocation {
    Relocation::new(target, r.offset, r.delta, r.read_domains, r.write_domain)
}

// Only formats whose size is a multiple of 32 bits and which have no padding are uploaded.
fn as_bytes<T: UploadWord>(words: &[T]) -> &[u8] {
    // SAFETY: The only implementations below are initialized, padding-free and little-endian
    // on x86. u8 imposes no alignment constraint and the returned slice borrows `words`.
    unsafe { core::slice::from_raw_parts(words.as_ptr().cast(), size_of_val(words)) }
}

trait UploadWord {}
impl UploadWord for u32 {}
impl UploadWord for [[f32; 4]; 3] {}
