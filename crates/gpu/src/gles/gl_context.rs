//! Core OpenGL Context and State Machine.
#![allow(unused_imports, dead_code, unused_mut, unsafe_op_in_unsafe_fn)]
use crate::gles::display_list::{DisplayList, DisplayListOp, DisplayListRegistry, VertexData};
use crate::gles::matrix::{Mat4, MatrixMode, MatrixStack};
use crate::gles::pipeline::PipelineKey;
use crate::gles::shader::{FixedFunctionUniforms, ProgramObject, ShaderObject};
use crate::gles::sync::Mutex;
use crate::gles::texture::{TextureManager, TextureObject};
use crate::gles::types::*;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::ffi::c_void;

#[derive(Debug, Clone)]
pub struct LightState {
    pub position: [f32; 4],
    pub ambient: [f32; 4],
    pub diffuse: [f32; 4],
    pub specular: [f32; 4],
    pub spot_direction: [f32; 3],
    pub spot_exponent: f32,
    pub spot_cutoff: f32,
    pub constant_attenuation: f32,
    pub linear_attenuation: f32,
    pub quadratic_attenuation: f32,
}

impl Default for LightState {
    fn default() -> Self {
        Self {
            position: [0.0, 0.0, 1.0, 0.0],
            ambient: [0.0, 0.0, 0.0, 1.0],
            diffuse: [1.0, 1.0, 1.0, 1.0],
            specular: [1.0, 1.0, 1.0, 1.0],
            spot_direction: [0.0, 0.0, -1.0],
            spot_exponent: 0.0,
            spot_cutoff: 180.0,
            constant_attenuation: 1.0,
            linear_attenuation: 0.0,
            quadratic_attenuation: 0.0,
        }
    }
}

// Global current-context registry.
//
// no_std note: `std::thread_local!` is unavailable, and the target usage
// (a single implicit GL context shared across threads, as on the consoles
// this was ported from) makes globally-current state the correct semantics
// anyway. Both slots are plain lock-protected globals.
pub static CURRENT_CONTEXT: Mutex<Option<Arc<Mutex<GlContext>>>> = Mutex::new(None);
static LAST_ACTIVE_CONTEXT: Mutex<Option<Arc<Mutex<GlContext>>>> = Mutex::new(None);

/// The context current on this logical "thread group": the explicitly
/// current context, falling back to whichever context was last made current
/// on any thread (see egl.rs notes on implicit-context semantics).
pub fn get_current_gl_context() -> Option<Arc<Mutex<GlContext>>> {
    if let Some(ctx) = CURRENT_CONTEXT.lock().clone() {
        return Some(ctx);
    }
    LAST_ACTIVE_CONTEXT.lock().clone()
}

/// Set by `eglMakeCurrent` / `egl_release_context` in vantage-egl.
pub fn set_current_gl_context(ctx: Option<Arc<Mutex<GlContext>>>) {
    *CURRENT_CONTEXT.lock() = ctx.clone();
    if ctx.is_some() {
        *LAST_ACTIVE_CONTEXT.lock() = ctx;
    }
}

#[derive(Debug, Clone, Copy)]
pub struct VertexAttribArray {
    pub enabled: bool,
    pub size: GLint,
    pub type_: GLenum,
    pub normalized: bool,
    pub stride: GLsizei,
    pub pointer: usize,
    pub vbo_binding: GLuint,
}

impl Default for VertexAttribArray {
    fn default() -> Self {
        Self {
            enabled: false,
            size: 4,
            type_: GL_FLOAT,
            normalized: false,
            stride: 0,
            pointer: 0,
            vbo_binding: 0,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct VertexArrayObject {
    pub attribs: [VertexAttribArray; 16],
    pub element_array_buffer: GLuint,
}

pub struct GlContext {
    pub id: u32,
    /// Owned by the context: every access already happens under the
    /// context lock (`with_context` / `&mut self` methods), so no inner
    /// mutex is needed.
    pub texture_manager: TextureManager,
    pub display_lists: Arc<DisplayListRegistry>,

    // Matrix state
    pub matrix_mode: MatrixMode,
    pub modelview_stack: MatrixStack,
    pub projection_stack: MatrixStack,
    pub texture_stack: MatrixStack,

    // Current vertex attributes
    pub current_color: [f32; 4],
    pub material_ambient_diffuse: [f32; 4],
    pub current_normal: [f32; 3],
    pub current_texcoord: [f32; 2],

    // Client vertex arrays
    pub vertex_array_enabled: bool,
    pub vertex_pointer_size: GLint,
    pub vertex_pointer_type: GLenum,
    pub vertex_pointer_stride: GLsizei,
    pub vertex_pointer: *const c_void,

    pub texcoord_array_enabled: bool,
    pub texcoord_pointer_size: GLint,
    pub texcoord_pointer_type: GLenum,
    pub texcoord_pointer_stride: GLsizei,
    pub texcoord_pointer: *const c_void,

    pub color_array_enabled: bool,
    pub color_pointer_size: GLint,
    pub color_pointer_type: GLenum,
    pub color_pointer_stride: GLsizei,
    pub color_pointer: *const c_void,

    pub normal_array_enabled: bool,
    pub normal_pointer_type: GLenum,
    pub normal_pointer_stride: GLsizei,
    pub normal_pointer: *const c_void,

    pub array_buffer_binding: GLuint,
    pub element_array_buffer_binding: GLuint,
    pub buffers: hashbrown::HashMap<GLuint, Vec<u8>>,
    pub next_buffer_id: GLuint,

    // Shaders, programs, VAOs & Desktop GL state
    pub shaders: hashbrown::HashMap<GLuint, ShaderObject>,
    pub next_shader_id: GLuint,
    pub programs: hashbrown::HashMap<GLuint, ProgramObject>,
    pub next_program_id: GLuint,
    pub current_program: GLuint,
    pub vaos: hashbrown::HashMap<GLuint, VertexArrayObject>,
    pub next_vao_id: GLuint,
    pub vao_binding: GLuint,
    pub blend_equation_rgb: GLenum,
    pub blend_equation_alpha: GLenum,
    pub polygon_mode: [GLenum; 2],
    pub samplers: hashbrown::HashMap<GLuint, ()>,
    pub next_sampler_id: GLuint,
    pub bound_samplers: [GLuint; 8],
    pub is_desktop_gl: bool,
    pub client_version: i32,

    // Server enables
    pub texture_2d_enabled: bool,
    pub texenv_mode: [GLenum; 2],
    pub texenv_color: [[f32; 4]; 2],
    pub blend_enabled: bool,
    pub depth_test_enabled: bool,
    pub alpha_test_enabled: bool,
    pub cull_face_enabled: bool,
    pub cull_face_mode: GLenum,
    pub front_face: GLenum,
    pub lighting_enabled: bool,
    pub lights_enabled: [bool; 8],
    pub color_material_enabled: bool,
    pub rescale_normal_enabled: bool,
    pub normalize_enabled: bool,
    pub fog_enabled: bool,
    pub scissor_test_enabled: bool,
    pub stencil_test_enabled: bool,
    pub polygon_offset_fill_enabled: bool,

    // Blend state
    pub src_factor: GLenum,
    pub dst_factor: GLenum,
    pub src_factor_alpha: GLenum,
    pub dst_factor_alpha: GLenum,
    pub blend_color: [f32; 4],

    // Depth state
    pub depth_func: GLenum,
    pub depth_mask: bool,
    pub depth_range: (f32, f32),
    pub hints: hashbrown::HashMap<GLenum, GLenum>,

    // Alpha test state
    pub alpha_func: GLenum,
    pub alpha_ref: f32,

    // Fog state
    pub fog_mode: GLenum,
    pub fog_start: f32,
    pub fog_end: f32,
    pub fog_density: f32,
    pub fog_color: [f32; 4],

    // Lighting state
    pub lights: [LightState; 8],
    pub light_model_ambient: [f32; 4],

    // Viewport & Scissor
    pub viewport: (i32, i32, i32, i32),
    pub scissor: (i32, i32, i32, i32),

    // Clear values
    pub clear_color: [f32; 4],
    pub clear_depth: f32,
    pub clear_stencil: i32,

    // Color Mask
    pub color_mask: (bool, bool, bool, bool),

    // Polygon Offset
    pub polygon_offset_factor: f32,
    pub polygon_offset_units: f32,

    pub line_width: f32,
    pub point_size: f32,
    pub shade_model: GLenum,

    // Stencil
    pub stencil_func: GLenum,
    pub stencil_ref: i32,
    pub stencil_value_mask: u32,
    pub stencil_fail: GLenum,
    pub stencil_zfail: GLenum,
    pub stencil_zpass: GLenum,
    pub stencil_writemask: u32,

    // Immediate Mode (glBegin/glEnd)
    pub immediate_mode: Option<GLenum>,
    pub immediate_vertices: Vec<VertexData>,

    // Display List recording
    pub active_display_list: Option<DisplayList>,
    pub display_list_mode: GLenum,

    pub error: GLenum,

    // HAL device & recorded commands
    pub hal_device: crate::hal::Device,
    pub command_buffer: crate::hal::CommandBuffer,
    pub color_image: Option<crate::hal::ImageId>,
    pub depth_image: Option<crate::hal::ImageId>,
}

unsafe impl Send for GlContext {}
unsafe impl Sync for GlContext {}

impl GlContext {
    pub fn new(
        id: u32,
        texture_manager: TextureManager,
        display_lists: Arc<DisplayListRegistry>,
    ) -> Self {
        Self {
            id,
            texture_manager,
            display_lists,
            matrix_mode: MatrixMode::ModelView,
            modelview_stack: MatrixStack::new(32),
            projection_stack: MatrixStack::new(32),
            texture_stack: MatrixStack::new(32),
            current_color: [1.0, 1.0, 1.0, 1.0],
            material_ambient_diffuse: [1.0, 1.0, 1.0, 1.0],
            current_normal: [0.0, 0.0, 1.0],
            current_texcoord: [0.0, 0.0],
            vertex_array_enabled: false,
            vertex_pointer_size: 3,
            vertex_pointer_type: GL_FLOAT,
            vertex_pointer_stride: 0,
            vertex_pointer: core::ptr::null(),
            texcoord_array_enabled: false,
            texcoord_pointer_size: 2,
            texcoord_pointer_type: GL_FLOAT,
            texcoord_pointer_stride: 0,
            texcoord_pointer: core::ptr::null(),
            color_array_enabled: false,
            color_pointer_size: 4,
            color_pointer_type: GL_FLOAT,
            color_pointer_stride: 0,
            color_pointer: core::ptr::null(),
            normal_array_enabled: false,
            normal_pointer_type: GL_FLOAT,
            normal_pointer_stride: 0,
            normal_pointer: core::ptr::null(),
            array_buffer_binding: 0,
            element_array_buffer_binding: 0,
            buffers: hashbrown::HashMap::new(),
            next_buffer_id: 1,
            shaders: hashbrown::HashMap::new(),
            next_shader_id: 1,
            programs: hashbrown::HashMap::new(),
            next_program_id: 1,
            current_program: 0,
            vaos: {
                let mut m = hashbrown::HashMap::new();
                m.insert(0, VertexArrayObject::default());
                m
            },
            next_vao_id: 1,
            vao_binding: 0,
            blend_equation_rgb: GL_FUNC_ADD,
            blend_equation_alpha: GL_FUNC_ADD,
            polygon_mode: [GL_FILL, GL_FILL],
            samplers: hashbrown::HashMap::new(),
            next_sampler_id: 1,
            bound_samplers: [0; 8],
            is_desktop_gl: false,
            client_version: 1,
            texture_2d_enabled: false,
            texenv_mode: [GL_MODULATE; 2],
            texenv_color: [[0.0; 4]; 2],
            blend_enabled: false,
            depth_test_enabled: false,
            alpha_test_enabled: false,
            cull_face_enabled: false,
            cull_face_mode: GL_BACK,
            front_face: GL_CCW,
            lighting_enabled: false,
            lights_enabled: [false; 8],
            color_material_enabled: false,
            rescale_normal_enabled: false,
            normalize_enabled: false,
            fog_enabled: false,
            scissor_test_enabled: false,
            stencil_test_enabled: false,
            polygon_offset_fill_enabled: false,
            src_factor: GL_SRC_ALPHA,
            dst_factor: GL_ONE_MINUS_SRC_ALPHA,
            src_factor_alpha: GL_SRC_ALPHA,
            dst_factor_alpha: GL_ONE_MINUS_SRC_ALPHA,
            blend_color: [0.0, 0.0, 0.0, 0.0],
            depth_func: GL_LEQUAL,
            depth_mask: true,
            depth_range: (0.0, 1.0),
            hints: hashbrown::HashMap::new(),
            alpha_func: GL_ALWAYS,
            alpha_ref: 0.0,
            fog_mode: GL_LINEAR,
            fog_start: 0.0,
            fog_end: 1.0,
            fog_density: 1.0,
            fog_color: [0.0, 0.0, 0.0, 0.0],
            lights: [
                LightState::default(),
                LightState::default(),
                LightState::default(),
                LightState::default(),
                LightState::default(),
                LightState::default(),
                LightState::default(),
                LightState::default(),
            ],
            light_model_ambient: [0.2, 0.2, 0.2, 1.0],
            viewport: (0, 0, 1280, 720),
            scissor: (0, 0, 1280, 720),
            clear_color: [0.0, 0.0, 0.0, 0.0],
            clear_depth: 1.0,
            clear_stencil: 0,
            color_mask: (true, true, true, true),
            polygon_offset_factor: 0.0,
            polygon_offset_units: 0.0,
            line_width: 1.0,
            point_size: 1.0,
            shade_model: GL_SMOOTH,
            stencil_func: GL_ALWAYS,
            stencil_ref: 0,
            stencil_value_mask: 0xFF,
            stencil_fail: GL_KEEP,
            stencil_zfail: GL_KEEP,
            stencil_zpass: GL_KEEP,
            stencil_writemask: 0xFF,
            immediate_mode: None,
            immediate_vertices: Vec::new(),
            active_display_list: None,
            display_list_mode: GL_COMPILE,
            error: GL_NO_ERROR,
            hal_device: {
                #[cfg(all(
                    feature = "std",
                    feature = "wsi",
                    feature = "amdgpu",
                    target_os = "linux"
                ))]
                {
                    crate::wsi::amdgpu_drm::new_hal_device_from_env()
                }
                #[cfg(not(all(
                    feature = "std",
                    feature = "wsi",
                    feature = "amdgpu",
                    target_os = "linux"
                )))]
                {
                    crate::hal::Device::new()
                }
            },
            command_buffer: crate::hal::CommandBuffer::default(),
            color_image: None,
            depth_image: None,
        }
    }

    #[inline]
    pub fn ensure_buffer(&mut self, id: GLuint) {
        if id != 0 {
            self.buffers.entry(id).or_default();
            self.next_buffer_id = self.next_buffer_id.max(id + 1);
        }
    }

    /// Resolve a client-array pointer. If an ARRAY_BUFFER is bound, `pointer`
    /// is a byte offset into that buffer (including offset 0).
    pub fn array_base(&self, pointer: *const c_void) -> Option<*const u8> {
        if self.array_buffer_binding != 0 {
            let buf = self.buffers.get(&self.array_buffer_binding)?;
            let off = pointer as usize;
            if off > buf.len() {
                return None;
            }
            Some(unsafe { buf.as_ptr().add(off) })
        } else if !pointer.is_null() {
            Some(pointer as *const u8)
        } else {
            None
        }
    }

    pub fn active_vao(&self) -> &VertexArrayObject {
        self.vaos
            .get(&self.vao_binding)
            .unwrap_or_else(|| self.vaos.get(&0).expect("default VAO 0"))
    }

    pub fn active_vao_mut(&mut self) -> &mut VertexArrayObject {
        let id = self.vao_binding;
        self.vaos.entry(id).or_default()
    }

    pub fn element_base(&self, pointer: *const c_void) -> Option<*const u8> {
        let ebo = if self.vao_binding != 0 {
            let v_ebo = self.active_vao().element_array_buffer;
            if v_ebo != 0 {
                v_ebo
            } else {
                self.element_array_buffer_binding
            }
        } else {
            self.element_array_buffer_binding
        };
        if ebo != 0 {
            let buf = self.buffers.get(&ebo)?;
            let off = pointer as usize;
            if off > buf.len() {
                return None;
            }
            Some(unsafe { buf.as_ptr().add(off) })
        } else if !pointer.is_null() {
            Some(pointer as *const u8)
        } else {
            None
        }
    }

    unsafe fn read_generic_attrib(&self, attrib: &VertexAttribArray, index: usize) -> [f32; 4] {
        let mut out = [0.0, 0.0, 0.0, 1.0];
        if !attrib.enabled {
            return out;
        }
        let base = if attrib.vbo_binding != 0 {
            let Some(buf) = self.buffers.get(&attrib.vbo_binding) else {
                return out;
            };
            if attrib.pointer > buf.len() {
                return out;
            }
            buf.as_ptr().add(attrib.pointer)
        } else if attrib.pointer != 0 {
            attrib.pointer as *const u8
        } else {
            return out;
        };

        let elem_size = match attrib.type_ {
            GL_BYTE | GL_UNSIGNED_BYTE => 1usize,
            GL_SHORT | GL_UNSIGNED_SHORT => 2usize,
            _ => 4usize,
        };
        let count = (attrib.size as usize).clamp(1, 4);
        let stride = if attrib.stride > 0 {
            attrib.stride as usize
        } else {
            count * elem_size
        };
        let ptr = base.add(index * stride);
        for (c, dst) in out.iter_mut().enumerate().take(count) {
            *dst = match attrib.type_ {
                GL_UNSIGNED_BYTE => {
                    let v = *ptr.add(c);
                    if attrib.normalized {
                        v as f32 / 255.0
                    } else {
                        v as f32
                    }
                }
                GL_BYTE => {
                    let v = *(ptr.add(c) as *const i8);
                    if attrib.normalized {
                        (v as f32 / 127.0).max(-1.0)
                    } else {
                        v as f32
                    }
                }
                GL_UNSIGNED_SHORT => {
                    let v = core::ptr::read_unaligned(ptr.add(c * 2) as *const u16);
                    if attrib.normalized {
                        v as f32 / 65535.0
                    } else {
                        v as f32
                    }
                }
                GL_SHORT => {
                    let v = core::ptr::read_unaligned(ptr.add(c * 2) as *const i16);
                    if attrib.normalized {
                        (v as f32 / 32767.0).max(-1.0)
                    } else {
                        v as f32
                    }
                }
                _ => core::ptr::read_unaligned(ptr.add(c * 4) as *const f32),
            };
        }
        out
    }

    pub unsafe fn draw_programmable(
        &mut self,
        mode: GLenum,
        first: usize,
        count: usize,
        indices: Option<&[u32]>,
    ) {
        let Some(prog) = self.programs.get(&self.current_program).cloned() else {
            return;
        };
        let vao = self.active_vao().clone();
        let pos_loc = prog.position_attrib_location().unwrap_or(0);
        let col_loc = prog.color_attrib_location();
        let uv_loc = prog.texcoord_attrib_location();
        let mvp = prog
            .mvp_mat4()
            .map(|m| glam::Mat4::from_cols_array(&m))
            .unwrap_or(glam::Mat4::IDENTITY);
        let sampler_unit = prog.sampler_unit();

        let (vertex_indices, draw_indices): (Vec<usize>, Option<Vec<u32>>) =
            if let Some(inds) = indices {
                let mut remap = Vec::new();
                let mut unique = Vec::new();
                let mut remapped = Vec::with_capacity(inds.len());
                for &idx in inds {
                    let needed = idx as usize + 1;
                    if remap.len() < needed {
                        remap.resize(needed, u32::MAX);
                    }
                    let slot = &mut remap[idx as usize];
                    if *slot == u32::MAX {
                        *slot = unique.len() as u32;
                        unique.push(idx as usize);
                    }
                    remapped.push(*slot);
                }
                (unique, Some(remapped))
            } else {
                ((first..first + count).collect(), None)
            };

        let mut transformed = Vec::with_capacity(vertex_indices.len());
        for idx in vertex_indices {
            let p = if pos_loc < 16 {
                self.read_generic_attrib(&vao.attribs[pos_loc], idx)
            } else {
                [0.0, 0.0, 0.0, 1.0]
            };
            let pos_size = if pos_loc < 16 {
                vao.attribs[pos_loc].size
            } else {
                3
            };
            let p_vec = glam::Vec4::new(
                p[0],
                p[1],
                if pos_size >= 3 { p[2] } else { 0.0 },
                if pos_size >= 4 { p[3] } else { 1.0 },
            );
            let clip = mvp.mul_vec4(p_vec);

            let color = if let Some(loc) = col_loc
                && loc < 16
                && vao.attribs[loc].enabled
            {
                self.read_generic_attrib(&vao.attribs[loc], idx)
            } else {
                [1.0, 1.0, 1.0, 1.0]
            };

            let uv = if let Some(loc) = uv_loc
                && loc < 16
                && vao.attribs[loc].enabled
            {
                let t = self.read_generic_attrib(&vao.attribs[loc], idx);
                [t[0], t[1]]
            } else {
                [0.0, 0.0]
            };

            transformed.push(crate::raster::Vertex {
                pos: [clip.x, clip.y, clip.z, clip.w],
                color,
                tex0: uv,
                tex1: [0.0, 0.0],
                fog: 0.0,
                _pad: 0.0,
            });
        }

        let expanded_indices =
            Self::expand_primitive_indices(mode, transformed.len(), draw_indices.as_deref());
        self.submit_transformed_draw(mode, transformed, expanded_indices, sampler_unit);
    }

    pub unsafe fn read_vertex(&self, index: usize) -> VertexData {
        let v_stride = if self.vertex_pointer_stride > 0 {
            self.vertex_pointer_stride as usize
        } else {
            (self.vertex_pointer_size * 4) as usize
        };
        let t_stride = if self.texcoord_pointer_stride > 0 {
            self.texcoord_pointer_stride as usize
        } else {
            (self.texcoord_pointer_size * 4) as usize
        };
        let c_stride = if self.color_pointer_stride > 0 {
            self.color_pointer_stride as usize
        } else if self.color_pointer_type == GL_UNSIGNED_BYTE {
            self.color_pointer_size.max(1) as usize
        } else {
            (self.color_pointer_size * 4) as usize
        };
        let n_stride = if self.normal_pointer_stride > 0 {
            self.normal_pointer_stride as usize
        } else {
            12
        };

        let mut pos = [0.0f32; 3];
        if let Some(base) = self.array_base(self.vertex_pointer) {
            let p = base.add(index * v_stride) as *const f32;
            if self.vertex_pointer_size >= 2 {
                pos[0] = *p.add(0);
                pos[1] = *p.add(1);
            }
            if self.vertex_pointer_size >= 3 {
                pos[2] = *p.add(2);
            }
        }

        let mut tex = self.current_texcoord;
        if self.texcoord_array_enabled
            && let Some(base) = self.array_base(self.texcoord_pointer)
        {
            let p = base.add(index * t_stride) as *const f32;
            if self.texcoord_pointer_size >= 2 {
                tex[0] = *p.add(0);
                tex[1] = *p.add(1);
            }
        }

        let mut col = self.current_color;
        if self.color_array_enabled
            && let Some(base) = self.array_base(self.color_pointer)
        {
            let p = base.add(index * c_stride);
            if self.color_pointer_type == GL_UNSIGNED_BYTE {
                col[0] = (*p.add(0) as f32) / 255.0;
                col[1] = (*p.add(1) as f32) / 255.0;
                col[2] = (*p.add(2) as f32) / 255.0;
                col[3] = if self.color_pointer_size >= 4 {
                    (*p.add(3) as f32) / 255.0
                } else {
                    1.0
                };
            } else {
                let pf = p as *const f32;
                col[0] = *pf.add(0);
                col[1] = *pf.add(1);
                col[2] = *pf.add(2);
                col[3] = if self.color_pointer_size >= 4 {
                    *pf.add(3)
                } else {
                    1.0
                };
            }
        }

        let mut norm = self.current_normal;
        if self.normal_array_enabled
            && let Some(base) = self.array_base(self.normal_pointer)
        {
            if self.normal_pointer_type == GL_BYTE {
                let p = base.add(index * n_stride);
                norm[0] = (*p.add(0) as i8 as f32) / 127.0;
                norm[1] = (*p.add(1) as i8 as f32) / 127.0;
                norm[2] = (*p.add(2) as i8 as f32) / 127.0;
            } else {
                let p = base.add(index * n_stride) as *const f32;
                norm[0] = *p.add(0);
                norm[1] = *p.add(1);
                norm[2] = *p.add(2);
            }
        }

        VertexData {
            position: pos,
            tex_coord: tex,
            color: col,
            normal: norm,
        }
    }

    #[inline]
    pub fn current_matrix_stack(&mut self) -> &mut MatrixStack {
        match self.matrix_mode {
            MatrixMode::ModelView => &mut self.modelview_stack,
            MatrixMode::Projection => &mut self.projection_stack,
            MatrixMode::Texture => &mut self.texture_stack,
        }
    }

    #[inline]
    pub fn current_matrix_stack_ref(&self) -> &MatrixStack {
        match self.matrix_mode {
            MatrixMode::ModelView => &self.modelview_stack,
            MatrixMode::Projection => &self.projection_stack,
            MatrixMode::Texture => &self.texture_stack,
        }
    }

    pub fn build_uniforms(&self) -> FixedFunctionUniforms {
        let mv = self.modelview_stack.current;
        let proj = self.projection_stack.current;
        let tex_m = self.texture_stack.current;

        let norm_m = mv.normal_matrix_3x3();
        let normal_mat4 = [
            norm_m[0], norm_m[1], norm_m[2], 0.0, norm_m[3], norm_m[4], norm_m[5], 0.0, norm_m[6],
            norm_m[7], norm_m[8], 0.0, 0.0, 0.0, 0.0, 1.0,
        ];

        let alpha_test_code = if self.alpha_test_enabled {
            match self.alpha_func {
                GL_NEVER => 0,
                GL_LESS => 1,
                GL_EQUAL => 2,
                GL_LEQUAL => 3,
                GL_GREATER => 4,
                GL_NOTEQUAL => 5,
                GL_GEQUAL => 6,
                GL_ALWAYS => 7,
                _ => 7,
            }
        } else {
            7 // GL_ALWAYS
        };

        let fog_mode_code = if self.fog_enabled {
            match self.fog_mode {
                GL_LINEAR => 1.0,
                GL_EXP => 2.0,
                GL_EXP2 => 3.0,
                _ => 1.0,
            }
        } else {
            0.0
        };

        FixedFunctionUniforms {
            model_view: mv.to_array(),
            projection: proj.to_array(),
            texture_matrix: tex_m.to_array(),
            normal_matrix: normal_mat4,
            color: if self.lighting_enabled && !self.color_material_enabled {
                self.material_ambient_diffuse
            } else {
                self.current_color
            },
            fog_color: self.fog_color,
            fog_params: [
                self.fog_start,
                self.fog_end,
                self.fog_density,
                fog_mode_code,
            ],
            light0_dir: self.lights[0].position,
            light0_diffuse: self.lights[0].diffuse,
            light0_ambient: self.lights[0].ambient,
            light1_dir: self.lights[1].position,
            light1_diffuse: self.lights[1].diffuse,
            light1_ambient: self.lights[1].ambient,
            light_model_ambient: self.light_model_ambient,
            flags: [
                if self.texture_2d_enabled { 1 } else { 0 },
                if self.lighting_enabled { 1 } else { 0 },
                if self.fog_enabled { 1 } else { 0 },
                alpha_test_code,
            ],
            alpha_ref: [
                self.alpha_ref,
                0.0, // tex_gen
                if self.rescale_normal_enabled {
                    1.0
                } else {
                    0.0
                },
                0.0,
            ],
            tex_gen_s: [0.0; 4],
            tex_gen_t: [0.0; 4],
        }
    }

    pub fn build_pipeline_key(&self, mode: GLenum) -> PipelineKey {
        let topology = match mode {
            GL_TRIANGLES | GL_QUADS | GL_POLYGON => 0,
            GL_TRIANGLE_STRIP => 1,
            GL_TRIANGLE_FAN => 2,
            GL_LINES => 3,
            GL_LINE_STRIP | GL_LINE_LOOP => 4,
            GL_POINTS => 5,
            _ => 0,
        };

        let cull_mode = if self.cull_face_enabled {
            // RasterState.cull_mode expects actual GL enums (0 = none).
            match self.cull_face_mode {
                GL_FRONT | GL_BACK | GL_FRONT_AND_BACK => self.cull_face_mode,
                _ => 0,
            }
        } else {
            0
        };

        let mut color_mask_byte = 0u8;
        if self.color_mask.0 {
            color_mask_byte |= 1;
        }
        if self.color_mask.1 {
            color_mask_byte |= 2;
        }
        if self.color_mask.2 {
            color_mask_byte |= 4;
        }
        if self.color_mask.3 {
            color_mask_byte |= 8;
        }

        PipelineKey {
            topology,
            cull_mode,
            front_face_ccw: self.front_face == GL_CCW,
            blend_enabled: self.blend_enabled,
            src_factor: self.src_factor,
            dst_factor: self.dst_factor,
            depth_test: self.depth_test_enabled,
            depth_write: self.depth_mask,
            depth_func: self.depth_func,
            color_mask: color_mask_byte,
        }
    }

    pub fn draw_vertex_data(
        &mut self,
        mode: GLenum,
        vertices: &[VertexData],
        indices: Option<&[u32]>,
    ) {
        if let Some(list) = &mut self.active_display_list {
            list.push_op(DisplayListOp::Draw {
                mode,
                vertices: vertices.to_vec(),
                indices: indices.map(|i| i.to_vec()).unwrap_or_default(),
            });
            if self.display_list_mode == GL_COMPILE {
                return;
            }
        }

        let expanded_indices = Self::expand_primitive_indices(mode, vertices.len(), indices);

        let mv = self.modelview_stack.current.0;
        let proj = self.projection_stack.current.0;
        let mvp = proj.mul_mat4(&mv);

        let mut transformed = Vec::with_capacity(vertices.len());
        for v in vertices {
            // Transform position by MVP matrix
            let p = glam::Vec4::new(v.position[0], v.position[1], v.position[2], 1.0);
            let clip = mvp.mul_vec4(p);

            // In GLES 1.1 / GL 1.x, lighting & color material are applied per vertex on CPU.
            let mut color = if self.lighting_enabled && !self.color_material_enabled {
                self.material_ambient_diffuse
            } else {
                v.color
            };
            if self.lighting_enabled {
                let mut lit_rgb = [
                    self.light_model_ambient[0] * color[0],
                    self.light_model_ambient[1] * color[1],
                    self.light_model_ambient[2] * color[2],
                ];
                let normal_mat = glam::Mat3::from_mat4(mv);
                let norm = normal_mat
                    .mul_vec3(glam::Vec3::new(v.normal[0], v.normal[1], v.normal[2]))
                    .normalize_or_zero();

                for i in 0..8 {
                    if self.lights_enabled[i] {
                        let l = &self.lights[i];
                        let ldir = glam::Vec3::new(l.position[0], l.position[1], l.position[2])
                            .normalize_or_zero();
                        let n_dot_l = norm.dot(ldir).max(0.0);

                        lit_rgb[0] += l.ambient[0] * color[0] + l.diffuse[0] * color[0] * n_dot_l;
                        lit_rgb[1] += l.ambient[1] * color[1] + l.diffuse[1] * color[1] * n_dot_l;
                        lit_rgb[2] += l.ambient[2] * color[2] + l.diffuse[2] * color[2] * n_dot_l;
                    }
                }
                color = [
                    lit_rgb[0].min(1.0),
                    lit_rgb[1].min(1.0),
                    lit_rgb[2].min(1.0),
                    color[3],
                ];
            }

            // Eye distance for fog: in OpenGL §3.10, fog coordinate is eye-space distance |z_eye|
            let eye_p = mv.mul_vec4(p);
            let eye_dist = eye_p.z.abs();

            transformed.push(crate::raster::Vertex {
                pos: [clip.x, clip.y, clip.z, clip.w],
                color,
                tex0: [v.tex_coord[0], v.tex_coord[1]],
                tex1: [0.0, 0.0],
                fog: eye_dist,
                _pad: 0.0,
            });
        }

        self.submit_transformed_draw(mode, transformed, expanded_indices, None);
    }

    fn expand_primitive_indices(
        mode: GLenum,
        vertex_count: usize,
        indices: Option<&[u32]>,
    ) -> Option<Vec<u32>> {
        if mode == GL_QUADS && indices.is_none() {
            let quad_count = vertex_count / 4;
            let mut inds = Vec::with_capacity(quad_count * 6);
            for q in 0..quad_count as u32 {
                let base = q * 4;
                inds.push(base);
                inds.push(base + 1);
                inds.push(base + 2);
                inds.push(base);
                inds.push(base + 2);
                inds.push(base + 3);
            }
            Some(inds)
        } else if mode == GL_QUADS {
            let inds = indices.unwrap_or(&[]);
            let quad_count = inds.len() / 4;
            let mut out = Vec::with_capacity(quad_count * 6);
            for q in 0..quad_count {
                let b0 = inds[q * 4];
                let b1 = inds[q * 4 + 1];
                let b2 = inds[q * 4 + 2];
                let b3 = inds[q * 4 + 3];
                out.push(b0);
                out.push(b1);
                out.push(b2);
                out.push(b0);
                out.push(b2);
                out.push(b3);
            }
            Some(out)
        } else if mode == GL_QUAD_STRIP && indices.is_none() {
            let pairs = vertex_count / 2;
            let mut inds = Vec::with_capacity(pairs.saturating_sub(1) * 6);
            for q in 0..pairs.saturating_sub(1) as u32 {
                let b = q * 2;
                inds.push(b);
                inds.push(b + 1);
                inds.push(b + 3);
                inds.push(b);
                inds.push(b + 3);
                inds.push(b + 2);
            }
            Some(inds)
        } else if mode == GL_POLYGON && indices.is_none() {
            let mut inds = Vec::with_capacity(vertex_count.saturating_sub(2) * 3);
            for i in 1..vertex_count.saturating_sub(1) as u32 {
                inds.push(0);
                inds.push(i);
                inds.push(i + 1);
            }
            Some(inds)
        } else {
            indices.map(|s| s.to_vec())
        }
    }

    fn submit_transformed_draw(
        &mut self,
        mode: GLenum,
        transformed: Vec<crate::raster::Vertex>,
        expanded_indices: Option<Vec<u32>>,
        programmable_tex_unit: Option<usize>,
    ) {
        let key = self.build_pipeline_key(mode);
        let pipeline = crate::hal::Pipeline {
            topology: key.topology,
            cull_mode: key.cull_mode,
            front_face_ccw: key.front_face_ccw,
            blend_enabled: key.blend_enabled,
            src_factor: key.src_factor,
            dst_factor: key.dst_factor,
            depth_test: key.depth_test,
            depth_write: key.depth_write,
            depth_func: key.depth_func,
            color_mask: key.color_mask,
        };

        let mut frag_state = crate::raster::FragState {
            texenv_mode: self.texenv_mode,
            texenv_color: self.texenv_color,
            ..Default::default()
        };

        let tex_unit = if let Some(unit) = programmable_tex_unit {
            Some(unit)
        } else if self.texture_2d_enabled {
            Some(self.texture_manager.active_unit)
        } else {
            None
        };

        if let Some(unit) = tex_unit
            && unit < 8
        {
            let tex_id = self.texture_manager.bound_textures[unit];
            let tex_opt = if tex_id != 0 {
                self.texture_manager.textures.get(&tex_id)
            } else if programmable_tex_unit.is_none() {
                self.texture_manager.default_white.as_ref()
            } else {
                None
            };
            if let Some(tex) = tex_opt
                && let Some(level0) = tex.level_data.get(&0)
            {
                frag_state.textures[0] = crate::raster::SampledTexture {
                    data: level0.as_ptr(),
                    data_len: level0.len(),
                    width: tex.width,
                    height: tex.height,
                    format: tex.format,
                    min_filter: tex.min_filter,
                    mag_filter: tex.mag_filter,
                    wrap_s: tex.wrap_s,
                    wrap_t: tex.wrap_t,
                    enabled: true,
                };
            }
        }

        frag_state.alpha_func = if self.alpha_test_enabled {
            self.alpha_func
        } else {
            crate::raster::gl::ALWAYS
        };
        frag_state.alpha_ref = self.alpha_ref;

        if self.fog_enabled && programmable_tex_unit.is_none() {
            frag_state.fog_mode = match self.fog_mode {
                GL_LINEAR => 1,
                GL_EXP => 2,
                GL_EXP2 => 3,
                _ => 0,
            };
            frag_state.fog_start = self.fog_start;
            frag_state.fog_end = self.fog_end;
            frag_state.fog_density = self.fog_density;
            frag_state.fog_color = self.fog_color;
        }

        self.command_buffer
            .push(crate::hal::Cmd::SetFragState(alloc::boxed::Box::new(
                frag_state,
            )));

        self.command_buffer.push(crate::hal::Cmd::SetViewport {
            x: self.viewport.0,
            y: self.viewport.1,
            w: self.viewport.2.max(1) as u32,
            h: self.viewport.3.max(1) as u32,
        });
        self.command_buffer
            .push(crate::hal::Cmd::SetScissor(if self.scissor_test_enabled {
                Some((
                    self.scissor.0,
                    self.scissor.1,
                    self.scissor.2.max(1) as u32,
                    self.scissor.3.max(1) as u32,
                ))
            } else {
                None
            }));

        self.command_buffer.push(crate::hal::Cmd::DrawMesh {
            vertices: transformed,
            indices: expanded_indices,
            pipeline,
        });
    }

    pub fn call_display_list(&mut self, list_id: GLuint) {
        let Some(list) = self.display_lists.get_list(list_id) else {
            return;
        };
        for op in list.ops {
            match op {
                DisplayListOp::Draw {
                    mode,
                    vertices,
                    indices,
                } => {
                    let idx_slice = if indices.is_empty() {
                        None
                    } else {
                        Some(indices.as_slice())
                    };
                    self.draw_vertex_data(mode, &vertices, idx_slice);
                }
                DisplayListOp::MatrixPush(mode) => {
                    let prev = self.matrix_mode;
                    self.matrix_mode = mode;
                    let _ = self.current_matrix_stack().push();
                    self.matrix_mode = prev;
                }
                DisplayListOp::MatrixPop(mode) => {
                    let prev = self.matrix_mode;
                    self.matrix_mode = mode;
                    let _ = self.current_matrix_stack().pop();
                    self.matrix_mode = prev;
                }
                DisplayListOp::MatrixLoad(mode, m) => {
                    let prev = self.matrix_mode;
                    self.matrix_mode = mode;
                    self.current_matrix_stack().load_matrix(&m);
                    self.matrix_mode = prev;
                }
                DisplayListOp::MatrixMult(mode, m) => {
                    let prev = self.matrix_mode;
                    self.matrix_mode = mode;
                    self.current_matrix_stack().mult_matrix(&m);
                    self.matrix_mode = prev;
                }
                DisplayListOp::MatrixTranslate(x, y, z) => {
                    self.current_matrix_stack().translate(x, y, z);
                }
                DisplayListOp::MatrixRotate(a, x, y, z) => {
                    self.current_matrix_stack().rotate(a, x, y, z);
                }
                DisplayListOp::MatrixScale(x, y, z) => {
                    self.current_matrix_stack().scale(x, y, z);
                }
                DisplayListOp::BindTexture(id) => {
                    self.texture_manager.bind_texture(GL_TEXTURE_2D, id);
                }
                DisplayListOp::Enable(cap) => {
                    self.set_enable(cap, true);
                }
                DisplayListOp::Disable(cap) => {
                    self.set_enable(cap, false);
                }
                DisplayListOp::Color4f(r, g, b, a) => {
                    self.current_color = [r, g, b, a];
                }
                DisplayListOp::MaterialAmbientDiffuse(c) => {
                    self.material_ambient_diffuse = c;
                }
                DisplayListOp::Normal3f(x, y, z) => {
                    self.current_normal = [x, y, z];
                }
                DisplayListOp::TexCoord2f(u, v) => {
                    self.current_texcoord = [u, v];
                }
                DisplayListOp::BlendFunc(src, dst) => {
                    self.src_factor = src;
                    self.dst_factor = dst;
                }
                DisplayListOp::DepthFunc(func) => {
                    self.depth_func = func;
                }
                DisplayListOp::DepthMask(mask) => {
                    self.depth_mask = mask;
                }
                DisplayListOp::AlphaFunc(func, r) => {
                    self.alpha_func = func;
                    self.alpha_ref = r;
                }
                DisplayListOp::CullFace(mode) => {
                    self.cull_face_mode = mode;
                }
                DisplayListOp::PolygonOffset(factor, units) => {
                    self.polygon_offset_factor = factor;
                    self.polygon_offset_units = units;
                }
                DisplayListOp::ShadeModel(model) => {
                    self.shade_model = model;
                }
                DisplayListOp::CallList(child_id) => {
                    self.call_display_list(child_id);
                }
            }
        }
    }

    pub fn set_enable(&mut self, cap: GLenum, enable: bool) {
        match cap {
            GL_TEXTURE_2D => self.texture_2d_enabled = enable,
            GL_BLEND => self.blend_enabled = enable,
            GL_DEPTH_TEST => self.depth_test_enabled = enable,
            GL_ALPHA_TEST => self.alpha_test_enabled = enable,
            GL_CULL_FACE => self.cull_face_enabled = enable,
            GL_LIGHTING => self.lighting_enabled = enable,
            GL_LIGHT0 => self.lights_enabled[0] = enable,
            GL_LIGHT1 => self.lights_enabled[1] = enable,
            GL_LIGHT2 => self.lights_enabled[2] = enable,
            GL_LIGHT3 => self.lights_enabled[3] = enable,
            GL_LIGHT4 => self.lights_enabled[4] = enable,
            GL_LIGHT5 => self.lights_enabled[5] = enable,
            GL_LIGHT6 => self.lights_enabled[6] = enable,
            GL_LIGHT7 => self.lights_enabled[7] = enable,
            GL_COLOR_MATERIAL => self.color_material_enabled = enable,
            GL_RESCALE_NORMAL => self.rescale_normal_enabled = enable,
            GL_NORMALIZE => self.normalize_enabled = enable,
            GL_FOG => self.fog_enabled = enable,
            GL_SCISSOR_TEST => self.scissor_test_enabled = enable,
            GL_STENCIL_TEST => self.stencil_test_enabled = enable,
            GL_POLYGON_OFFSET_FILL => self.polygon_offset_fill_enabled = enable,
            _ => {}
        }
    }
}
