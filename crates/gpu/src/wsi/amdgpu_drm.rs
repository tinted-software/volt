//! Linux DRM transport implementation for `volt-hal`'s AMDGPU driver.

use crate::drm::{
    AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED, AMDGPU_GEM_DOMAIN_GTT, AMDGPU_HW_IP_GFX,
    AMDGPU_IB_FLAG_EMIT_MEM_SYNC, AmdgpuBo, AmdgpuDevice, DrmDevice, Error as DrmError,
};
use crate::hal::amdgpu::{AmdgpuError, AmdgpuTransport, GpuBo};
use alloc::sync::Arc;

fn map_err(err: DrmError) -> AmdgpuError {
    match err {
        DrmError::NoDevice => AmdgpuError::NoDevice,
        DrmError::WrongDriver(msg) => {
            AmdgpuError::WrongDriver(core::str::from_utf8(msg).unwrap_or("wrong driver"))
        }
        DrmError::Io(code) => AmdgpuError::Io(code),
        DrmError::NotMapped => AmdgpuError::Io(22),
    }
}

pub struct DrmBo(AmdgpuBo);

impl GpuBo for DrmBo {
    fn handle(&self) -> u32 {
        self.0.handle
    }
    fn gpu_va(&self) -> u64 {
        self.0.gpu_va
    }
    fn size(&self) -> u64 {
        self.0.size
    }
    fn cpu_ptr(&self) -> *mut u8 {
        self.0.cpu_ptr
    }
    fn as_slice_mut(&mut self) -> Option<&mut [u8]> {
        self.0.as_slice_mut()
    }
}

pub struct DrmAmdgpuTransport {
    dev: Arc<AmdgpuDevice>,
}

impl DrmAmdgpuTransport {
    pub fn probe() -> Result<Self, AmdgpuError> {
        let drm = select_render_node().map_err(map_err)?;
        let dev = AmdgpuDevice::new(drm).map_err(map_err)?;
        Ok(Self { dev })
    }
}

impl AmdgpuTransport for DrmAmdgpuTransport {
    fn ip_discovery_version(&self) -> u32 {
        self.dev.gfx_ip.ip_discovery_version
    }

    fn device_id(&self) -> u16 {
        self.dev.info.device_id as u16
    }

    fn virtual_address_range(&self) -> (u64, u64) {
        (
            self.dev.info.virtual_address_offset,
            self.dev.info.virtual_address_max,
        )
    }

    fn create_context(&self) -> Result<u32, AmdgpuError> {
        self.dev.create_context().map_err(map_err)
    }

    fn destroy_context(&self, ctx_id: u32) -> Result<(), AmdgpuError> {
        self.dev.destroy_context(ctx_id).map_err(map_err)
    }

    fn alloc_gtt_bo(&self, size: u64, align: u64, va: u64) -> Result<Box<dyn GpuBo>, AmdgpuError> {
        let bo = self
            .dev
            .alloc_bo(
                size,
                align,
                AMDGPU_GEM_DOMAIN_GTT,
                AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED,
                va,
                true,
            )
            .map_err(map_err)?;
        Ok(Box::new(DrmBo(bo)))
    }

    fn submit_gfx_ib(
        &self,
        ctx_id: u32,
        ib_gpu_va: u64,
        dwords: u32,
        handles: &[u32],
    ) -> Result<u64, AmdgpuError> {
        self.dev
            .submit(
                ctx_id,
                AMDGPU_HW_IP_GFX,
                ib_gpu_va,
                dwords,
                AMDGPU_IB_FLAG_EMIT_MEM_SYNC,
                handles,
            )
            .map_err(map_err)
    }

    fn wait_gfx_cs(&self, ctx_id: u32, seq: u64, timeout_ns: u64) -> Result<bool, AmdgpuError> {
        self.dev
            .wait_cs(ctx_id, AMDGPU_HW_IP_GFX, seq, timeout_ns)
            .map_err(map_err)
    }
}

/// Returns `true` when hardware AMDGPU acceleration is requested via
/// `VOLT_AMDGPU=1` or `VANTAGE_AMDGPU=1`.
pub fn is_amdgpu_env_enabled() -> bool {
    std::env::var("VOLT_AMDGPU")
        .or_else(|_| std::env::var("VANTAGE_AMDGPU"))
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

/// Probe and construct a `volt-hal` device with AMDGPU hardware acceleration when available.
pub fn new_hal_device() -> crate::hal::Device {
    match DrmAmdgpuTransport::probe() {
        Ok(transport) => crate::hal::Device::with_amdgpu(Box::new(transport)),
        Err(_) => crate::hal::Device::new(),
    }
}

/// Construct a `volt-hal` device with AMDGPU acceleration if `VOLT_AMDGPU=1`
/// (or `VANTAGE_AMDGPU=1`) is set, otherwise return a software device.
pub fn new_hal_device_from_env() -> crate::hal::Device {
    if is_amdgpu_env_enabled() {
        new_hal_device()
    } else {
        crate::hal::Device::new()
    }
}

fn select_render_node() -> Result<DrmDevice, DrmError> {
    if let Ok(path) =
        std::env::var("VOLT_AMDGPU_DEVICE").or_else(|_| std::env::var("VANTAGE_AMDGPU_DEVICE"))
    {
        let mut p = path.into_bytes();
        p.push(0);
        return DrmDevice::open_path(&p);
    }

    let mut candidates: Vec<(u32, DrmDevice, bool)> = Vec::new();
    for n in 128u32..160 {
        let path = format!("/dev/dri/renderD{n}\0");
        let Ok(dev) = DrmDevice::open_path(path.as_bytes()) else {
            continue;
        };
        let is_amd = dev
            .sysfs_driver_name()
            .as_deref()
            .map(|d| d == b"amdgpu")
            .unwrap_or(false);
        if !is_amd {
            continue;
        }
        let boot_vga =
            std::fs::read_to_string(format!("/sys/class/drm/renderD{n}/device/boot_vga"))
                .map(|s| s.trim() == "1")
                .unwrap_or(false);
        candidates.push((n, dev, boot_vga));
    }

    if let Some((n, dev, _)) = candidates
        .into_iter()
        .max_by_key(|(_, _, boot_vga)| *boot_vga)
    {
        eprintln!("volt-amdgpu: selecting render node /dev/dri/renderD{n}");
        return Ok(dev);
    }

    Err(DrmError::NoDevice)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hal::{Cmd, CommandBuffer, Device, Format, HwBackend, Pipeline};
    use crate::raster::{FragState, Vertex, gl};

    fn render_triangle(dev: &mut Device, w: u32, h: u32) -> Vec<u8> {
        let color = dev.create_image(Format::B8G8R8A8Unorm, w, h);
        let pipe = Pipeline {
            topology: 4, // GL_TRIANGLES
            cull_mode: 0,
            front_face_ccw: true,
            blend_enabled: false,
            src_factor: gl::ONE,
            dst_factor: gl::ZERO,
            depth_test: false,
            depth_write: false,
            depth_func: gl::LESS,
            color_mask: 0xF,
        };
        let verts = vec![
            Vertex {
                pos: [0.0, 0.75, 0.0, 1.0],
                color: [1.0, 0.0, 0.0, 1.0],
                tex0: [0.0, 0.0],
                tex1: [0.0, 0.0],
                fog: 0.0,
                _pad: 0.0,
            },
            Vertex {
                pos: [-0.75, -0.75, 0.0, 1.0],
                color: [0.0, 1.0, 0.0, 1.0],
                tex0: [0.0, 0.0],
                tex1: [0.0, 0.0],
                fog: 0.0,
                _pad: 0.0,
            },
            Vertex {
                pos: [0.75, -0.75, 0.0, 1.0],
                color: [0.0, 0.0, 1.0, 1.0],
                tex0: [0.0, 0.0],
                tex1: [0.0, 0.0],
                fog: 0.0,
                _pad: 0.0,
            },
        ];

        let mut cmd = CommandBuffer::default();
        cmd.push(Cmd::BindAttachments {
            color: Some(color),
            depth: None,
            stencil: None,
        });
        cmd.push(Cmd::SetViewport { x: 0, y: 0, w, h });
        cmd.push(Cmd::SetScissor(None));
        cmd.push(Cmd::SetFragState(Box::new(FragState::default())));
        cmd.push(Cmd::ClearAttachments {
            color: [0.0, 0.0, 0.0, 1.0],
            depth: 1.0,
            stencil: 0,
            mask: 1,
        });
        cmd.push(Cmd::DrawMesh {
            vertices: verts,
            indices: None,
            pipeline: pipe,
        });
        dev.submit(&cmd);

        let rb = dev.create_buffer((w * h * 4) as u64);
        let mut read_cmd = CommandBuffer::default();
        read_cmd.push(Cmd::CopyImageToBuffer {
            src: color,
            dst: rb,
        });
        dev.submit(&read_cmd);
        dev.buffer(rb).unwrap().data.clone()
    }

    #[test]
    fn real_amdgpu_triangle_matches_software_rasterizer() {
        let Ok(transport) = DrmAmdgpuTransport::probe() else {
            eprintln!(
                "skipping real_amdgpu_triangle_matches_software_rasterizer: no AMDGPU device"
            );
            return;
        };
        let mut hw_dev = Device::with_amdgpu(Box::new(transport));
        assert!(
            matches!(hw_dev.hw, HwBackend::Amdgpu(_)),
            "AMDGPU driver failed to initialize on probed hardware"
        );
        let mut sw_dev = Device::new();

        let (w, h) = (64, 64);
        let hw_pixels = render_triangle(&mut hw_dev, w, h);
        let sw_pixels = render_triangle(&mut sw_dev, w, h);

        let hw_nonzero = hw_pixels
            .chunks_exact(4)
            .filter(|p| p[0] > 0 || p[1] > 0 || p[2] > 0)
            .count();
        let sw_nonzero = sw_pixels
            .chunks_exact(4)
            .filter(|p| p[0] > 0 || p[1] > 0 || p[2] > 0)
            .count();
        eprintln!("hw_nonzero={hw_nonzero}, sw_nonzero={sw_nonzero}");
        assert!(
            hw_nonzero > 100,
            "expected hardware to render triangle pixels, got {hw_nonzero}"
        );

        // Compare interior pixels (allow small tolerance on edges/rounding).
        let center_idx = ((h / 2) * w + (w / 2)) as usize * 4;
        let hw_c = &hw_pixels[center_idx..center_idx + 4];
        let sw_c = &sw_pixels[center_idx..center_idx + 4];
        eprintln!("center hw={hw_c:?} sw={sw_c:?}");
        for ch in 0..3 {
            let diff = hw_c[ch].abs_diff(sw_c[ch]);
            assert!(
                diff <= 8,
                "center pixel channel {ch} mismatch: hw={hw_c:?} vs sw={sw_c:?}"
            );
        }
    }
}
