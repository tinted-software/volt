//! Vantage GLES 1.1 (CM) state machine and C ABI entry points.
//!
//! Entry points operate on the globally-current `GlContext` (see
//! context-registry semantics in `gl_context`). GLES 2.0 entry points are
//! documented stubs that raise `GL_INVALID_OPERATION` (see the `MISSING:`
//! doc comments on each stub).
#![allow(
    non_snake_case,
    non_camel_case_types,
    unsafe_op_in_unsafe_fn,
    clippy::missing_safety_doc
)]

pub mod display_list;
pub mod error;
pub mod gl_context;
pub mod matrix;
pub mod pipeline;
pub mod shader;
pub mod sync;
pub mod texture;
pub mod types;

pub use crate::gles::error::VantageError;
pub use crate::gles::types::*;

use crate::gles::display_list::VertexData;
use crate::gles::gl_context::GlContext;
use crate::gles::gl_context::get_current_gl_context;
use crate::gles::matrix::MatrixMode;
use alloc::vec;
use alloc::vec::Vec;
use core::ffi::c_void;

/// integer as-is (see `glFogx`).
#[inline]
fn fixed_to_float(x: GLfixed) -> GLfloat {
    x as GLfloat / 65536.0
}

#[inline]
fn clampx_to_float(x: GLclampx) -> GLclampf {
    (x as GLfloat / 65536.0).clamp(0.0, 1.0)
}

// Diagnostics: this crate has no logger and prints nothing. Failures are
// reported through typed `VantageError`s internally and through the
// EGL/GL error state (`eglGetError` / `glGetError`) at the C ABI boundary.
// ============================================================================
// Internal Helper: Helper to execute with current GL context
// ============================================================================

#[inline]
fn with_context<F, R>(f: F) -> R
where
    F: FnOnce(&mut GlContext) -> R,
    R: Default,
{
    if let Some(ctx_arc) = get_current_gl_context() {
        let mut ctx = ctx_arc.lock();
        f(&mut ctx)
    } else {
        R::default()
    }
}

// ============================================================================
// OpenGL Matrix and Transform Entry Points
// ============================================================================

pub unsafe extern "C" fn glMatrixMode(mode: GLenum) {
    with_context(|ctx| {
        ctx.matrix_mode = match mode {
            GL_MODELVIEW => MatrixMode::ModelView,
            GL_PROJECTION => MatrixMode::Projection,
            GL_TEXTURE => MatrixMode::Texture,
            _ => MatrixMode::ModelView,
        };
    });
}

pub unsafe extern "C" fn glLoadIdentity() {
    with_context(|ctx| {
        ctx.current_matrix_stack().load_identity();
    });
}

pub unsafe extern "C" fn glPushMatrix() {
    with_context(|ctx| {
        let mode = ctx.matrix_mode;
        if let Some(list) = &mut ctx.active_display_list {
            list.push_op(crate::gles::display_list::DisplayListOp::MatrixPush(mode));
        }
        let _ = ctx.current_matrix_stack().push();
    });
}

pub unsafe extern "C" fn glPopMatrix() {
    with_context(|ctx| {
        let mode = ctx.matrix_mode;
        if let Some(list) = &mut ctx.active_display_list {
            list.push_op(crate::gles::display_list::DisplayListOp::MatrixPop(mode));
        }
        let _ = ctx.current_matrix_stack().pop();
    });
}

pub unsafe extern "C" fn glTranslatef(x: GLfloat, y: GLfloat, z: GLfloat) {
    with_context(|ctx| {
        if let Some(list) = &mut ctx.active_display_list {
            list.push_op(crate::gles::display_list::DisplayListOp::MatrixTranslate(
                x, y, z,
            ));
        }
        ctx.current_matrix_stack().translate(x, y, z);
    });
}

pub unsafe extern "C" fn glTranslated(x: GLdouble, y: GLdouble, z: GLdouble) {
    glTranslatef(x as GLfloat, y as GLfloat, z as GLfloat);
}

pub unsafe extern "C" fn glRotatef(angle: GLfloat, x: GLfloat, y: GLfloat, z: GLfloat) {
    with_context(|ctx| {
        if let Some(list) = &mut ctx.active_display_list {
            list.push_op(crate::gles::display_list::DisplayListOp::MatrixRotate(
                angle, x, y, z,
            ));
        }
        ctx.current_matrix_stack().rotate(angle, x, y, z);
    });
}

pub unsafe extern "C" fn glScalef(x: GLfloat, y: GLfloat, z: GLfloat) {
    with_context(|ctx| {
        if let Some(list) = &mut ctx.active_display_list {
            list.push_op(crate::gles::display_list::DisplayListOp::MatrixScale(
                x, y, z,
            ));
        }
        ctx.current_matrix_stack().scale(x, y, z);
    });
}

pub unsafe extern "C" fn glScaled(x: GLdouble, y: GLdouble, z: GLdouble) {
    glScalef(x as GLfloat, y as GLfloat, z as GLfloat);
}

pub unsafe extern "C" fn glOrtho(
    left: GLdouble,
    right: GLdouble,
    bottom: GLdouble,
    top: GLdouble,
    near_val: GLdouble,
    far_val: GLdouble,
) {
    glOrthof(
        left as GLfloat,
        right as GLfloat,
        bottom as GLfloat,
        top as GLfloat,
        near_val as GLfloat,
        far_val as GLfloat,
    );
}

pub unsafe extern "C" fn glOrthof(
    left: GLfloat,
    right: GLfloat,
    bottom: GLfloat,
    top: GLfloat,
    near_val: GLfloat,
    far_val: GLfloat,
) {
    with_context(|ctx| {
        let ortho_m = crate::gles::matrix::Mat4::ortho(left, right, bottom, top, near_val, far_val);
        ctx.current_matrix_stack().mult_matrix(&ortho_m);
    });
}

pub unsafe extern "C" fn glFrustum(
    left: GLdouble,
    right: GLdouble,
    bottom: GLdouble,
    top: GLdouble,
    near_val: GLdouble,
    far_val: GLdouble,
) {
    glFrustumf(
        left as GLfloat,
        right as GLfloat,
        bottom as GLfloat,
        top as GLfloat,
        near_val as GLfloat,
        far_val as GLfloat,
    );
}

pub unsafe extern "C" fn glFrustumf(
    left: GLfloat,
    right: GLfloat,
    bottom: GLfloat,
    top: GLfloat,
    near_val: GLfloat,
    far_val: GLfloat,
) {
    with_context(|ctx| {
        let frustum_m =
            crate::gles::matrix::Mat4::frustum(left, right, bottom, top, near_val, far_val);
        ctx.current_matrix_stack().mult_matrix(&frustum_m);
    });
}

pub unsafe extern "C" fn glMultMatrixf(m: *const GLfloat) {
    if m.is_null() {
        return;
    }
    with_context(|ctx| {
        let mut data = [0.0f32; 16];
        data.copy_from_slice(core::slice::from_raw_parts(m, 16));
        let mat = crate::gles::matrix::Mat4::from_array(data);
        ctx.current_matrix_stack().mult_matrix(&mat);
    });
}

pub unsafe extern "C" fn glLoadMatrixf(m: *const GLfloat) {
    if m.is_null() {
        return;
    }
    with_context(|ctx| {
        let mut data = [0.0f32; 16];
        data.copy_from_slice(core::slice::from_raw_parts(m, 16));
        let mat = crate::gles::matrix::Mat4::from_array(data);
        ctx.current_matrix_stack().load_matrix(&mat);
    });
}

// ============================================================================

// Client State and Vertex Arrays
// ============================================================================

pub unsafe extern "C" fn glEnableClientState(array: GLenum) {
    with_context(|ctx| match array {
        GL_VERTEX_ARRAY => ctx.vertex_array_enabled = true,
        GL_TEXTURE_COORD_ARRAY => ctx.texcoord_array_enabled = true,
        GL_COLOR_ARRAY => ctx.color_array_enabled = true,
        GL_NORMAL_ARRAY => ctx.normal_array_enabled = true,
        _ => {}
    });
}

pub unsafe extern "C" fn glDisableClientState(array: GLenum) {
    with_context(|ctx| match array {
        GL_VERTEX_ARRAY => ctx.vertex_array_enabled = false,
        GL_TEXTURE_COORD_ARRAY => ctx.texcoord_array_enabled = false,
        GL_COLOR_ARRAY => ctx.color_array_enabled = false,
        GL_NORMAL_ARRAY => ctx.normal_array_enabled = false,
        _ => {}
    });
}

pub unsafe extern "C" fn glVertexPointer(
    size: GLint,
    type_: GLenum,
    stride: GLsizei,
    pointer: *const c_void,
) {
    with_context(|ctx| {
        ctx.vertex_pointer_size = size;
        ctx.vertex_pointer_type = type_;
        ctx.vertex_pointer_stride = stride;
        ctx.vertex_pointer = pointer;
    });
}

pub unsafe extern "C" fn glTexCoordPointer(
    size: GLint,
    type_: GLenum,
    stride: GLsizei,
    pointer: *const c_void,
) {
    with_context(|ctx| {
        ctx.texcoord_pointer_size = size;
        ctx.texcoord_pointer_type = type_;
        ctx.texcoord_pointer_stride = stride;
        ctx.texcoord_pointer = pointer;
    });
}

pub unsafe extern "C" fn glColorPointer(
    size: GLint,
    type_: GLenum,
    stride: GLsizei,
    pointer: *const c_void,
) {
    with_context(|ctx| {
        ctx.color_pointer_size = size;
        ctx.color_pointer_type = type_;
        ctx.color_pointer_stride = stride;
        ctx.color_pointer = pointer;
    });
}

pub unsafe extern "C" fn glNormalPointer(type_: GLenum, stride: GLsizei, pointer: *const c_void) {
    with_context(|ctx| {
        ctx.normal_pointer_type = type_;
        ctx.normal_pointer_stride = stride;
        ctx.normal_pointer = pointer;
    });
}

pub unsafe extern "C" fn glClientActiveTexture(texture: GLenum) {
    with_context(|ctx| {
        let idx = (texture.saturating_sub(GL_TEXTURE0)) as usize;
        if idx < 8 {
            ctx.texture_manager.client_active_unit = idx;
        }
    });
}

// ============================================================================
// Draw Calls
// ============================================================================

pub unsafe extern "C" fn glDrawArrays(mode: GLenum, first: GLint, count: GLsizei) {
    if count <= 0 {
        return;
    }

    with_context(|ctx| {
        if ctx.current_program != 0 {
            ctx.draw_programmable(mode, first.max(0) as usize, count as usize, None);
            return;
        }
        if !ctx.vertex_array_enabled || ctx.array_base(ctx.vertex_pointer).is_none() {
            return;
        }

        let total = count as usize;
        let mut vertices = Vec::with_capacity(total);
        for i in 0..total {
            vertices.push(ctx.read_vertex((first as usize) + i));
        }
        ctx.draw_vertex_data(mode, &vertices, None);
    });
}

pub unsafe extern "C" fn glDrawElementsBaseVertex(
    mode: GLenum,
    count: GLsizei,
    type_: GLenum,
    indices: *const c_void,
    basevertex: GLint,
) {
    if count <= 0 {
        return;
    }

    with_context(|ctx| {
        let Some(idx_base) = ctx.element_base(indices) else {
            return;
        };
        let num_indices = count as usize;

        if ctx.current_program != 0 {
            let mut raw_indices = Vec::with_capacity(num_indices);
            for i in 0..num_indices {
                let idx = match type_ {
                    GL_UNSIGNED_BYTE => *idx_base.add(i) as i64,
                    GL_UNSIGNED_SHORT => *(idx_base.add(i * 2) as *const u16) as i64,
                    GL_UNSIGNED_INT => *(idx_base.add(i * 4) as *const u32) as i64,
                    _ => *(idx_base.add(i * 2) as *const u16) as i64,
                };
                raw_indices.push((idx + basevertex as i64).max(0) as u32);
            }
            ctx.draw_programmable(mode, 0, num_indices, Some(&raw_indices));
            return;
        }

        if !ctx.vertex_array_enabled || ctx.array_base(ctx.vertex_pointer).is_none() {
            return;
        }

        let mut idx_vec = Vec::with_capacity(num_indices);
        // Compact gather: transform each referenced vertex exactly once and
        // remap indices, instead of reading the whole 0..=max_index span
        // (MCPE index buffers routinely reference a sparse subset).
        let mut remap: Vec<u32> = Vec::new();
        let mut vertices: Vec<VertexData> = Vec::new();
        for i in 0..num_indices {
            let raw_idx = match type_ {
                GL_UNSIGNED_BYTE => *idx_base.add(i) as i64,
                GL_UNSIGNED_SHORT => *(idx_base.add(i * 2) as *const u16) as i64,
                GL_UNSIGNED_INT => *(idx_base.add(i * 4) as *const u32) as i64,
                _ => *(idx_base.add(i * 2) as *const u16) as i64,
            };
            let idx = (raw_idx + basevertex as i64).max(0) as u32;
            let slot = {
                let needed = idx as usize + 1;
                if remap.len() < needed {
                    remap.resize(needed, u32::MAX);
                }
                let r = &mut remap[idx as usize];
                if *r == u32::MAX {
                    *r = vertices.len() as u32;
                    vertices.push(ctx.read_vertex(idx as usize));
                }
                *r
            };
            idx_vec.push(slot);
        }

        ctx.draw_vertex_data(mode, &vertices, Some(&idx_vec));
    });
}

pub unsafe extern "C" fn glDrawElements(
    mode: GLenum,
    count: GLsizei,
    type_: GLenum,
    indices: *const c_void,
) {
    glDrawElementsBaseVertex(mode, count, type_, indices, 0);
}

// ============================================================================
// Immediate Mode (glBegin/glEnd)
// ============================================================================

pub unsafe extern "C" fn glBegin(mode: GLenum) {
    with_context(|ctx| {
        ctx.immediate_mode = Some(mode);
        ctx.immediate_vertices.clear();
    });
}

pub unsafe extern "C" fn glEnd() {
    with_context(|ctx| {
        if let Some(mode) = ctx.immediate_mode.take() {
            let verts = core::mem::take(&mut ctx.immediate_vertices);
            ctx.draw_vertex_data(mode, &verts, None);
        }
    });
}

pub unsafe extern "C" fn glVertex3f(x: GLfloat, y: GLfloat, z: GLfloat) {
    with_context(|ctx| {
        if ctx.immediate_mode.is_some() {
            ctx.immediate_vertices.push(VertexData {
                position: [x, y, z],
                tex_coord: ctx.current_texcoord,
                color: ctx.current_color,
                normal: ctx.current_normal,
            });
        }
    });
}

pub unsafe extern "C" fn glVertex2f(x: GLfloat, y: GLfloat) {
    glVertex3f(x, y, 0.0);
}

pub unsafe extern "C" fn glTexCoord2f(u: GLfloat, v: GLfloat) {
    with_context(|ctx| {
        ctx.current_texcoord = [u, v];
        if let Some(list) = &mut ctx.active_display_list {
            list.push_op(crate::gles::display_list::DisplayListOp::TexCoord2f(u, v));
        }
    });
}

pub unsafe extern "C" fn glMultiTexCoord2f(_target: GLenum, s: GLfloat, t: GLfloat) {
    glTexCoord2f(s, t);
}

pub unsafe extern "C" fn glMultiTexCoord4f(
    _target: GLenum,
    s: GLfloat,
    t: GLfloat,
    _r: GLfloat,
    _q: GLfloat,
) {
    glTexCoord2f(s, t);
}

pub unsafe extern "C" fn glColor4f(r: GLfloat, g: GLfloat, b: GLfloat, a: GLfloat) {
    with_context(|ctx| {
        ctx.current_color = [r, g, b, a];
        if let Some(list) = &mut ctx.active_display_list {
            list.push_op(crate::gles::display_list::DisplayListOp::Color4f(
                r, g, b, a,
            ));
        }
    });
}

pub unsafe extern "C" fn glColor3f(r: GLfloat, g: GLfloat, b: GLfloat) {
    glColor4f(r, g, b, 1.0);
}

pub unsafe extern "C" fn glColor4ub(r: GLubyte, g: GLubyte, b: GLubyte, a: GLubyte) {
    glColor4f(
        r as f32 / 255.0,
        g as f32 / 255.0,
        b as f32 / 255.0,
        a as f32 / 255.0,
    );
}

pub unsafe extern "C" fn glColor3ub(r: GLubyte, g: GLubyte, b: GLubyte) {
    glColor4ub(r, g, b, 255);
}

pub unsafe extern "C" fn glColor4fv(v: *const GLfloat) {
    if !v.is_null() {
        glColor4f(*v.add(0), *v.add(1), *v.add(2), *v.add(3));
    }
}

pub unsafe extern "C" fn glNormal3f(x: GLfloat, y: GLfloat, z: GLfloat) {
    with_context(|ctx| {
        ctx.current_normal = [x, y, z];
        if let Some(list) = &mut ctx.active_display_list {
            list.push_op(crate::gles::display_list::DisplayListOp::Normal3f(x, y, z));
        }
    });
}

// ============================================================================
// Display Lists
// ============================================================================

pub unsafe extern "C" fn glGenLists(range: GLsizei) -> GLuint {
    if range <= 0 {
        return 0;
    }
    with_context(|ctx| ctx.display_lists.gen_lists(range as usize))
}

pub unsafe extern "C" fn glDeleteLists(list: GLuint, range: GLsizei) {
    if range <= 0 {
        return;
    }
    with_context(|ctx| {
        ctx.display_lists.delete_lists(list, range as usize);
    });
}

pub unsafe extern "C" fn glNewList(list: GLuint, mode: GLenum) {
    with_context(|ctx| {
        ctx.active_display_list = Some(crate::gles::display_list::DisplayList::new(list));
        ctx.display_list_mode = mode;
    });
}

pub unsafe extern "C" fn glEndList() {
    with_context(|ctx| {
        if let Some(list) = ctx.active_display_list.take() {
            ctx.display_lists.store_list(list);
        }
    });
}

pub unsafe extern "C" fn glCallList(list: GLuint) {
    with_context(|ctx| {
        if let Some(active) = &mut ctx.active_display_list {
            active.push_op(crate::gles::display_list::DisplayListOp::CallList(list));
            if ctx.display_list_mode == GL_COMPILE {
                return;
            }
        }
        ctx.call_display_list(list);
    });
}

pub unsafe extern "C" fn glCallLists(n: GLsizei, type_: GLenum, lists: *const c_void) {
    if n <= 0 || lists.is_null() {
        return;
    }
    for i in 0..n as usize {
        let list_id = match type_ {
            GL_UNSIGNED_BYTE => *(lists as *const u8).add(i) as u32,
            GL_UNSIGNED_SHORT => *(lists as *const u16).add(i) as u32,
            GL_UNSIGNED_INT => *(lists as *const u32).add(i),
            GL_INT => *(lists as *const i32).add(i) as u32,
            _ => *(lists as *const u32).add(i),
        };
        glCallList(list_id);
    }
}

pub unsafe extern "C" fn glIsList(list: GLuint) -> GLboolean {
    with_context(|ctx| {
        if ctx.display_lists.is_list(list) {
            GL_TRUE
        } else {
            GL_FALSE
        }
    })
}

// ============================================================================
// Textures
// ============================================================================

pub unsafe extern "C" fn glGenTextures(n: GLsizei, textures: *mut GLuint) {
    if n <= 0 || textures.is_null() {
        return;
    }
    with_context(|ctx| {
        let tm = &mut ctx.texture_manager;
        let ids = tm.gen_textures(n as usize);
        for (i, id) in ids.iter().enumerate() {
            *textures.add(i) = *id;
        }
    });
}

pub unsafe extern "C" fn glDeleteTextures(n: GLsizei, textures: *const GLuint) {
    if n <= 0 || textures.is_null() {
        return;
    }
    with_context(|ctx| {
        crate::gles::flush_pending(ctx);
        let slice = core::slice::from_raw_parts(textures, n as usize);
        ctx.texture_manager.delete_textures(slice);
    });
}

pub unsafe extern "C" fn glBindTexture(target: GLenum, texture: GLuint) {
    with_context(|ctx| {
        if let Some(list) = &mut ctx.active_display_list {
            list.push_op(crate::gles::display_list::DisplayListOp::BindTexture(
                texture,
            ));
        }
        ctx.texture_manager.bind_texture(target, texture);
    });
}

pub unsafe extern "C" fn glTexImage2D(
    _target: GLenum,
    level: GLint,
    internalformat: GLint,
    width: GLsizei,
    height: GLsizei,
    _border: GLint,
    format: GLenum,
    type_: GLenum,
    pixels: *const c_void,
) {
    if width <= 0 || height <= 0 {
        return;
    }
    with_context(|ctx| {
        crate::gles::flush_pending(ctx);
        let tm = &mut ctx.texture_manager;
        if let Some(tex) = tm.get_current_texture_mut() {
            let data_slice = if !pixels.is_null() {
                let num_pixels = (width * height) as usize;
                let bpp = crate::gles::texture::bytes_per_pixel(format, type_);
                Some(core::slice::from_raw_parts(
                    pixels as *const u8,
                    num_pixels * bpp,
                ))
            } else {
                None
            };

            tex.set_image_data(
                level as u32,
                internalformat as GLenum,
                width as u32,
                height as u32,
                format,
                type_,
                data_slice,
            );
        }
    });
}

pub unsafe extern "C" fn glTexSubImage2D(
    _target: GLenum,
    level: GLint,
    xoffset: GLint,
    yoffset: GLint,
    width: GLsizei,
    height: GLsizei,
    format: GLenum,
    type_: GLenum,
    pixels: *const c_void,
) {
    if width <= 0 || height <= 0 || pixels.is_null() {
        return;
    }
    with_context(|ctx| {
        crate::gles::flush_pending(ctx);
        let tm = &mut ctx.texture_manager;
        if let Some(tex) = tm.get_current_texture_mut() {
            let num_pixels = (width * height) as usize;
            let bpp = crate::gles::texture::bytes_per_pixel(format, type_);
            let data_slice = core::slice::from_raw_parts(pixels as *const u8, num_pixels * bpp);
            tex.set_sub_image_data(
                level as u32,
                xoffset as u32,
                yoffset as u32,
                width as u32,
                height as u32,
                format,
                type_,
                data_slice,
            );
        }
    });
}

pub unsafe extern "C" fn glTexParameteri(_target: GLenum, pname: GLenum, param: GLint) {
    with_context(|ctx| {
        let tm = &mut ctx.texture_manager;
        if let Some(tex) = tm.get_current_texture_mut() {
            match pname {
                GL_TEXTURE_MIN_FILTER => tex.min_filter = param as GLenum,
                GL_TEXTURE_MAG_FILTER => tex.mag_filter = param as GLenum,
                GL_TEXTURE_WRAP_S => tex.wrap_s = param as GLenum,
                GL_TEXTURE_WRAP_T => tex.wrap_t = param as GLenum,
                _ => {}
            }
            tex.dirty = true;
        }
    });
}

pub unsafe extern "C" fn glTexParameterf(target: GLenum, pname: GLenum, param: GLfloat) {
    glTexParameteri(target, pname, param as GLint);
}

pub unsafe extern "C" fn glTexParameteriv(target: GLenum, pname: GLenum, params: *const GLint) {
    if !params.is_null() {
        glTexParameteri(target, pname, *params);
    }
}

pub unsafe extern "C" fn glTexParameterfv(target: GLenum, pname: GLenum, params: *const GLfloat) {
    if !params.is_null() {
        glTexParameterf(target, pname, *params);
    }
}

pub unsafe extern "C" fn glActiveTexture(texture: GLenum) {
    with_context(|ctx| {
        let idx = (texture.saturating_sub(GL_TEXTURE0)) as usize;
        if idx < 8 {
            ctx.texture_manager.active_unit = idx;
        }
    });
}

pub unsafe extern "C" fn glTexImage1D(
    target: GLenum,
    level: GLint,
    internalformat: GLint,
    width: GLsizei,
    border: GLint,
    format: GLenum,
    type_: GLenum,
    pixels: *const c_void,
) {
    glTexImage2D(
        target,
        level,
        internalformat,
        width,
        1,
        border,
        format,
        type_,
        pixels,
    );
}

pub unsafe extern "C" fn glTexImage3D(
    _target: GLenum,
    _level: GLint,
    _internalformat: GLint,
    _width: GLsizei,
    _height: GLsizei,
    _depth: GLsizei,
    _border: GLint,
    _format: GLenum,
    _type_: GLenum,
    _pixels: *const c_void,
) {
}

pub unsafe extern "C" fn glGetTexLevelParameteri(
    _target: GLenum,
    _level: GLint,
    pname: GLenum,
    params: *mut GLint,
) {
    if params.is_null() {
        return;
    }
    with_context(|ctx| {
        let tm = &ctx.texture_manager;
        if let Some(tex) = tm.get_current_texture() {
            match pname {
                GL_TEXTURE_WIDTH => *params = tex.width as GLint,
                GL_TEXTURE_HEIGHT => *params = tex.height as GLint,
                GL_TEXTURE_INTERNAL_FORMAT => *params = tex.internal_format as GLint,
                _ => *params = 0,
            }
        }
    });
}

pub unsafe extern "C" fn glTexGen(_coord: GLenum, _pname: GLenum, _param: GLfloat) {}

pub unsafe extern "C" fn glTexGeni(_coord: GLenum, _pname: GLenum, _param: GLint) {}

pub unsafe extern "C" fn glTexEnvf(target: GLenum, pname: GLenum, param: GLfloat) {
    glTexEnvi(target, pname, param as GLint);
}

pub unsafe extern "C" fn glTexEnvi(target: GLenum, pname: GLenum, param: GLint) {
    with_context(|ctx| {
        let unit = ctx.texture_manager.active_unit.min(1);
        if target == GL_TEXTURE_ENV && pname == GL_TEXTURE_ENV_MODE {
            ctx.texenv_mode[unit] = param as GLenum;
        }
    });
}

pub unsafe extern "C" fn glTexEnvfv(target: GLenum, pname: GLenum, params: *const GLfloat) {
    if params.is_null() {
        return;
    }
    with_context(|ctx| {
        let unit = ctx.texture_manager.active_unit.min(1);
        if target == GL_TEXTURE_ENV {
            if pname == GL_TEXTURE_ENV_COLOR {
                unsafe {
                    ctx.texenv_color[unit] =
                        [*params, *params.add(1), *params.add(2), *params.add(3)];
                }
            } else if pname == GL_TEXTURE_ENV_MODE {
                unsafe {
                    ctx.texenv_mode[unit] = *params as GLenum;
                }
            }
        }
    });
}

// ============================================================================
// States and Enables
// ============================================================================

pub unsafe extern "C" fn glEnable(cap: GLenum) {
    with_context(|ctx| {
        if let Some(list) = &mut ctx.active_display_list {
            list.push_op(crate::gles::display_list::DisplayListOp::Enable(cap));
        }
        ctx.set_enable(cap, true);
    });
}

pub unsafe extern "C" fn glDisable(cap: GLenum) {
    with_context(|ctx| {
        if let Some(list) = &mut ctx.active_display_list {
            list.push_op(crate::gles::display_list::DisplayListOp::Disable(cap));
        }
        ctx.set_enable(cap, false);
    });
}

pub unsafe extern "C" fn glIsEnabled(cap: GLenum) -> GLboolean {
    with_context(|ctx| {
        let is_on = match cap {
            GL_TEXTURE_2D => ctx.texture_2d_enabled,
            GL_BLEND => ctx.blend_enabled,
            GL_DEPTH_TEST => ctx.depth_test_enabled,
            GL_ALPHA_TEST => ctx.alpha_test_enabled,
            GL_CULL_FACE => ctx.cull_face_enabled,
            GL_LIGHTING => ctx.lighting_enabled,
            GL_FOG => ctx.fog_enabled,
            GL_SCISSOR_TEST => ctx.scissor_test_enabled,
            GL_STENCIL_TEST => ctx.stencil_test_enabled,
            GL_COLOR_MATERIAL => ctx.color_material_enabled,
            GL_RESCALE_NORMAL => ctx.rescale_normal_enabled,
            GL_NORMALIZE => ctx.normalize_enabled,
            GL_POLYGON_OFFSET_FILL => ctx.polygon_offset_fill_enabled,
            _ => false,
        };
        if is_on { GL_TRUE } else { GL_FALSE }
    })
}

pub unsafe extern "C" fn glAlphaFunc(func: GLenum, ref_val: GLclampf) {
    with_context(|ctx| {
        if let Some(list) = &mut ctx.active_display_list {
            list.push_op(crate::gles::display_list::DisplayListOp::AlphaFunc(
                func, ref_val,
            ));
        }
        ctx.alpha_func = func;
        ctx.alpha_ref = ref_val;
    });
}

pub unsafe extern "C" fn glBlendFunc(sfactor: GLenum, dfactor: GLenum) {
    with_context(|ctx| {
        if let Some(list) = &mut ctx.active_display_list {
            list.push_op(crate::gles::display_list::DisplayListOp::BlendFunc(
                sfactor, dfactor,
            ));
        }
        ctx.src_factor = sfactor;
        ctx.dst_factor = dfactor;
        ctx.src_factor_alpha = sfactor;
        ctx.dst_factor_alpha = dfactor;
    });
}

pub unsafe extern "C" fn glBlendColor(
    red: GLclampf,
    green: GLclampf,
    blue: GLclampf,
    alpha: GLclampf,
) {
    with_context(|ctx| {
        ctx.blend_color = [red, green, blue, alpha];
    });
}

pub unsafe extern "C" fn glBlendFuncSeparate(
    srcRGB: GLenum,
    dstRGB: GLenum,
    srcAlpha: GLenum,
    dstAlpha: GLenum,
) {
    with_context(|ctx| {
        ctx.src_factor = srcRGB;
        ctx.dst_factor = dstRGB;
        ctx.src_factor_alpha = srcAlpha;
        ctx.dst_factor_alpha = dstAlpha;
    });
}

pub unsafe extern "C" fn glDepthFunc(func: GLenum) {
    with_context(|ctx| {
        if let Some(list) = &mut ctx.active_display_list {
            list.push_op(crate::gles::display_list::DisplayListOp::DepthFunc(func));
        }
        ctx.depth_func = func;
    });
}

pub unsafe extern "C" fn glDepthMask(flag: GLboolean) {
    with_context(|ctx| {
        let enable = flag != GL_FALSE;
        if let Some(list) = &mut ctx.active_display_list {
            list.push_op(crate::gles::display_list::DisplayListOp::DepthMask(enable));
        }
        ctx.depth_mask = enable;
    });
}

pub unsafe extern "C" fn glColorMask(
    red: GLboolean,
    green: GLboolean,
    blue: GLboolean,
    alpha: GLboolean,
) {
    with_context(|ctx| {
        ctx.color_mask = (
            red != GL_FALSE,
            green != GL_FALSE,
            blue != GL_FALSE,
            alpha != GL_FALSE,
        );
    });
}

pub unsafe extern "C" fn glCullFace(mode: GLenum) {
    with_context(|ctx| {
        if let Some(list) = &mut ctx.active_display_list {
            list.push_op(crate::gles::display_list::DisplayListOp::CullFace(mode));
        }
        ctx.cull_face_mode = mode;
    });
}

pub unsafe extern "C" fn glFrontFace(mode: GLenum) {
    with_context(|ctx| {
        ctx.front_face = mode;
    });
}

pub unsafe extern "C" fn glPolygonOffset(factor: GLfloat, units: GLfloat) {
    with_context(|ctx| {
        if let Some(list) = &mut ctx.active_display_list {
            list.push_op(crate::gles::display_list::DisplayListOp::PolygonOffset(
                factor, units,
            ));
        }
        ctx.polygon_offset_factor = factor;
        ctx.polygon_offset_units = units;
    });
}

pub unsafe extern "C" fn glLineWidth(width: GLfloat) {
    with_context(|ctx| {
        ctx.line_width = width;
    });
}

pub unsafe extern "C" fn glPointSize(size: GLfloat) {
    with_context(|ctx| {
        ctx.point_size = size;
    });
}

pub unsafe extern "C" fn glShadeModel(mode: GLenum) {
    with_context(|ctx| {
        if let Some(list) = &mut ctx.active_display_list {
            list.push_op(crate::gles::display_list::DisplayListOp::ShadeModel(mode));
        }
        ctx.shade_model = mode;
    });
}

pub unsafe extern "C" fn glColorMaterial(_face: GLenum, _mode: GLenum) {
    with_context(|ctx| {
        ctx.color_material_enabled = true;
    });
}

pub unsafe extern "C" fn glFogf(pname: GLenum, param: GLfloat) {
    with_context(|ctx| match pname {
        GL_FOG_START => ctx.fog_start = param,
        GL_FOG_END => ctx.fog_end = param,
        GL_FOG_DENSITY => ctx.fog_density = param,
        GL_FOG_MODE => ctx.fog_mode = param as GLenum,
        _ => {}
    });
}

pub unsafe extern "C" fn glFogfv(pname: GLenum, params: *const GLfloat) {
    if params.is_null() {
        return;
    }
    with_context(|ctx| {
        if pname == GL_FOG_COLOR {
            ctx.fog_color = [
                *params.add(0),
                *params.add(1),
                *params.add(2),
                *params.add(3),
            ];
        } else {
            glFogf(pname, *params);
        }
    });
}

pub unsafe extern "C" fn glFogi(pname: GLenum, param: GLint) {
    glFogf(pname, param as GLfloat);
}

pub unsafe extern "C" fn glFogx(pname: GLenum, param: GLfixed) {
    if pname == GL_FOG_MODE {
        glFogf(pname, param as GLfloat);
    } else {
        glFogf(pname, fixed_to_float(param));
    }
}

pub unsafe extern "C" fn glFogxv(pname: GLenum, params: *const GLfixed) {
    if params.is_null() {
        return;
    }
    with_context(|ctx| {
        if pname == GL_FOG_COLOR {
            ctx.fog_color = [
                fixed_to_float(*params.add(0)),
                fixed_to_float(*params.add(1)),
                fixed_to_float(*params.add(2)),
                fixed_to_float(*params.add(3)),
            ];
        } else {
            glFogx(pname, *params);
        }
    });
}

pub unsafe extern "C" fn glHint(target: GLenum, mode: GLenum) {
    match mode {
        GL_DONT_CARE | GL_FASTEST | GL_NICEST => {}
        _ => {
            with_context(|ctx| ctx.error = GL_INVALID_ENUM);
            return;
        }
    }
    with_context(|ctx| {
        ctx.hints.insert(target, mode);
    });
}

pub unsafe extern "C" fn glDepthRangef(n: GLclampf, f: GLclampf) {
    with_context(|ctx| {
        ctx.depth_range = (n.clamp(0.0, 1.0), f.clamp(0.0, 1.0));
    });
}

pub unsafe extern "C" fn glDepthRange(n: GLclampd, f: GLclampd) {
    glDepthRangef(n as GLclampf, f as GLclampf);
}

pub unsafe extern "C" fn glDepthRangex(n: GLclampx, f: GLclampx) {
    glDepthRangef(clampx_to_float(n), clampx_to_float(f));
}

pub unsafe extern "C" fn glLightf(_light: GLenum, _pname: GLenum, _param: GLfloat) {}

pub unsafe extern "C" fn glLightfv(light: GLenum, pname: GLenum, params: *const GLfloat) {
    if params.is_null() {
        return;
    }
    with_context(|ctx| {
        let idx = (light.saturating_sub(GL_LIGHT0)) as usize;
        if idx < 8 {
            match pname {
                GL_POSITION => {
                    ctx.lights[idx].position = [
                        *params.add(0),
                        *params.add(1),
                        *params.add(2),
                        *params.add(3),
                    ];
                }
                GL_DIFFUSE => {
                    ctx.lights[idx].diffuse = [
                        *params.add(0),
                        *params.add(1),
                        *params.add(2),
                        *params.add(3),
                    ];
                }
                GL_AMBIENT => {
                    ctx.lights[idx].ambient = [
                        *params.add(0),
                        *params.add(1),
                        *params.add(2),
                        *params.add(3),
                    ];
                }
                GL_SPECULAR => {
                    ctx.lights[idx].specular = [
                        *params.add(0),
                        *params.add(1),
                        *params.add(2),
                        *params.add(3),
                    ];
                }
                _ => {}
            }
        }
    });
}

pub unsafe extern "C" fn glLightModelf(_pname: GLenum, _param: GLfloat) {}

pub unsafe extern "C" fn glLightModelfv(pname: GLenum, params: *const GLfloat) {
    if params.is_null() {
        return;
    }
    with_context(|ctx| {
        if pname == GL_LIGHT_MODEL_AMBIENT {
            ctx.light_model_ambient = [
                *params.add(0),
                *params.add(1),
                *params.add(2),
                *params.add(3),
            ];
        }
    });
}

pub unsafe extern "C" fn glMaterialf(_face: GLenum, _pname: GLenum, _param: GLfloat) {}

pub unsafe extern "C" fn glMaterialfv(_face: GLenum, pname: GLenum, params: *const GLfloat) {
    if params.is_null() {
        return;
    }
    with_context(|ctx| match pname {
        GL_AMBIENT_AND_DIFFUSE | GL_DIFFUSE | GL_AMBIENT => {
            let color = [
                *params.add(0),
                *params.add(1),
                *params.add(2),
                if pname == GL_AMBIENT {
                    1.0
                } else {
                    *params.add(3)
                },
            ];
            if let Some(list) = &mut ctx.active_display_list {
                list.push_op(
                    crate::gles::display_list::DisplayListOp::MaterialAmbientDiffuse(color),
                );
                if ctx.display_list_mode == GL_COMPILE {
                    return;
                }
            }
            ctx.material_ambient_diffuse = color;
        }
        _ => {}
    });
}

pub unsafe extern "C" fn glStencilFunc(func: GLenum, ref_val: GLint, mask: GLuint) {
    with_context(|ctx| {
        ctx.stencil_func = func;
        ctx.stencil_ref = ref_val;
        ctx.stencil_value_mask = mask;
    });
}

pub unsafe extern "C" fn glStencilMask(mask: GLuint) {
    with_context(|ctx| {
        ctx.stencil_writemask = mask;
    });
}

pub unsafe extern "C" fn glStencilOp(fail: GLenum, zfail: GLenum, zpass: GLenum) {
    with_context(|ctx| {
        ctx.stencil_fail = fail;
        ctx.stencil_zfail = zfail;
        ctx.stencil_zpass = zpass;
    });
}

pub unsafe extern "C" fn glViewport(x: GLint, y: GLint, width: GLsizei, height: GLsizei) {
    with_context(|ctx| {
        ctx.viewport = (x, y, width, height);
    });
}

pub unsafe extern "C" fn glScissor(x: GLint, y: GLint, width: GLsizei, height: GLsizei) {
    with_context(|ctx| {
        ctx.scissor = (x, y, width, height);
    });
}

pub unsafe extern "C" fn glClearColor(
    red: GLclampf,
    green: GLclampf,
    blue: GLclampf,
    alpha: GLclampf,
) {
    with_context(|ctx| {
        ctx.clear_color = [red, green, blue, alpha];
    });
}

pub unsafe extern "C" fn glClearDepthf(depth: GLclampf) {
    with_context(|ctx| {
        ctx.clear_depth = depth;
    });
}

pub unsafe extern "C" fn glClearDepth(depth: GLclampd) {
    glClearDepthf(depth as GLclampf);
}

pub unsafe extern "C" fn glClearStencil(s: GLint) {
    with_context(|ctx| {
        ctx.clear_stencil = s;
    });
}

pub unsafe extern "C" fn glClear(mask: GLbitfield) {
    with_context(|ctx| {
        let mut hal_mask = 0u32;
        if (mask & GL_COLOR_BUFFER_BIT) != 0 {
            hal_mask |= 1;
        }
        if (mask & GL_DEPTH_BUFFER_BIT) != 0 {
            hal_mask |= 2;
        }
        if (mask & GL_STENCIL_BUFFER_BIT) != 0 {
            hal_mask |= 4;
        }

        ctx.command_buffer.push(crate::hal::Cmd::ClearAttachments {
            color: ctx.clear_color,
            depth: ctx.clear_depth,
            stencil: ctx.clear_stencil as u8,
            mask: hal_mask,
        });
    });
}

pub unsafe extern "C" fn glPixelStorei(_pname: GLenum, _param: GLint) {}

pub unsafe extern "C" fn glReadPixels(
    x: GLint,
    y: GLint,
    width: GLsizei,
    height: GLsizei,
    format: GLenum,
    type_: GLenum,
    pixels: *mut c_void,
) {
    if pixels.is_null() || width <= 0 || height <= 0 {
        return;
    }
    const GL_BGRA_EXT: GLenum = 0x80E1;
    let bpp = match format {
        GL_RGB => 3usize,
        GL_RGBA | GL_BGRA_EXT => 4usize,
        _ => return,
    };
    if type_ != GL_UNSIGNED_BYTE {
        return;
    }
    let out = core::slice::from_raw_parts_mut(pixels as *mut u8, (width * height) as usize * bpp);
    out.fill(0);

    with_context(|ctx| {
        flush_pending(ctx);
        let Some(cid) = ctx.color_image else {
            return;
        };
        let Some(img) = ctx.hal_device.image(cid) else {
            return;
        };
        let src = img.slice();
        let pitch = img.row_pitch as usize;
        let is_bgra = img.format == crate::hal::Format::B8G8R8A8Unorm;

        for row in 0..height {
            let gl_y = y + row;
            if gl_y < 0 || gl_y >= img.height as i32 {
                continue;
            }
            // OpenGL readback is bottom-up; HAL images are top-down.
            let src_y = (img.height as i32 - 1 - gl_y) as usize;
            let row_off = src_y * pitch;
            for col in 0..width {
                let gl_x = x + col;
                if gl_x < 0 || gl_x >= img.width as i32 {
                    continue;
                }
                let src_off = row_off + (gl_x as usize) * 4;
                if src_off + 4 > src.len() {
                    continue;
                }
                let (r, g, b, a) = if is_bgra {
                    (
                        src[src_off + 2],
                        src[src_off + 1],
                        src[src_off],
                        src[src_off + 3],
                    )
                } else {
                    (
                        src[src_off],
                        src[src_off + 1],
                        src[src_off + 2],
                        src[src_off + 3],
                    )
                };
                let dst_off = ((row * width + col) as usize) * bpp;
                match format {
                    GL_RGB => {
                        out[dst_off] = r;
                        out[dst_off + 1] = g;
                        out[dst_off + 2] = b;
                    }
                    GL_BGRA_EXT => {
                        out[dst_off] = b;
                        out[dst_off + 1] = g;
                        out[dst_off + 2] = r;
                        out[dst_off + 3] = a;
                    }
                    _ => {
                        out[dst_off] = r;
                        out[dst_off + 1] = g;
                        out[dst_off + 2] = b;
                        out[dst_off + 3] = a;
                    }
                }
            }
        }
    });
}

pub unsafe extern "C" fn glFlush() {
    with_context(|ctx| {
        let cmd = core::mem::take(&mut ctx.command_buffer);
        ctx.hal_device.submit(&cmd);
    });
}

/// Submit pending GL commands. Called before operations that would invalidate
/// state already referenced by queued commands (texture redefine/delete) so
/// rasterization observes a consistent snapshot.
pub fn flush_pending(ctx: &mut GlContext) {
    if !ctx.command_buffer.ops.is_empty() {
        let cmd = core::mem::take(&mut ctx.command_buffer);
        ctx.hal_device.submit(&cmd);
    }
}

pub unsafe extern "C" fn glFinish() {
    glFlush();
}
pub unsafe extern "C" fn glGetIntegerv(pname: GLenum, params: *mut GLint) {
    if params.is_null() {
        return;
    }
    with_context(|ctx| match pname {
        GL_VIEWPORT => {
            *params.add(0) = ctx.viewport.0;
            *params.add(1) = ctx.viewport.1;
            *params.add(2) = ctx.viewport.2;
            *params.add(3) = ctx.viewport.3;
        }
        GL_SCISSOR_BOX => {
            *params.add(0) = ctx.scissor.0;
            *params.add(1) = ctx.scissor.1;
            *params.add(2) = ctx.scissor.2;
            *params.add(3) = ctx.scissor.3;
        }
        GL_MATRIX_MODE => {
            *params = match ctx.matrix_mode {
                MatrixMode::ModelView => GL_MODELVIEW as GLint,
                MatrixMode::Projection => GL_PROJECTION as GLint,
                MatrixMode::Texture => GL_TEXTURE as GLint,
            };
        }
        GL_MAX_TEXTURE_SIZE => *params = 8192,
        GL_MAX_VIEWPORT_DIMS => {
            *params.add(0) = 8192;
            *params.add(1) = 8192;
        }
        GL_STENCIL_BITS => *params = 8,
        GL_DEPTH_BITS => *params = 24,
        GL_RED_BITS => *params = 8,
        GL_GREEN_BITS => *params = 8,
        GL_BLUE_BITS => *params = 8,
        GL_ALPHA_BITS => *params = 8,
        GL_MAJOR_VERSION => {
            *params = if ctx.is_desktop_gl {
                3
            } else {
                ctx.client_version
            }
        }
        GL_MINOR_VERSION => *params = 0,
        GL_NUM_EXTENSIONS => *params = 3,
        GL_CURRENT_PROGRAM => *params = ctx.current_program as GLint,
        GL_VERTEX_ARRAY_BINDING => *params = ctx.vao_binding as GLint,
        GL_ARRAY_BUFFER_BINDING => *params = ctx.array_buffer_binding as GLint,
        GL_ELEMENT_ARRAY_BUFFER_BINDING => {
            let ebo = if ctx.vao_binding != 0 {
                let v_ebo = ctx.active_vao().element_array_buffer;
                if v_ebo != 0 {
                    v_ebo
                } else {
                    ctx.element_array_buffer_binding
                }
            } else {
                ctx.element_array_buffer_binding
            };
            *params = ebo as GLint;
        }
        GL_ACTIVE_TEXTURE => {
            *params = (GL_TEXTURE0 + ctx.texture_manager.active_unit as u32) as GLint
        }
        GL_TEXTURE_BINDING_2D => {
            let unit = ctx.texture_manager.active_unit;
            *params = if unit < 8 {
                ctx.texture_manager.bound_textures[unit] as GLint
            } else {
                0
            };
        }
        GL_MAX_VERTEX_ATTRIBS => *params = 16,
        GL_MAX_TEXTURE_IMAGE_UNITS => *params = 8,
        GL_MAX_COMBINED_TEXTURE_IMAGE_UNITS => *params = 8,
        GL_BLEND_EQUATION_RGB => *params = ctx.blend_equation_rgb as GLint,
        GL_BLEND_EQUATION_ALPHA => *params = ctx.blend_equation_alpha as GLint,
        GL_BLEND_SRC_RGB | GL_BLEND_SRC => *params = ctx.src_factor as GLint,
        GL_BLEND_DST_RGB | GL_BLEND_DST => *params = ctx.dst_factor as GLint,
        GL_BLEND_SRC_ALPHA => *params = ctx.src_factor_alpha as GLint,
        GL_BLEND_DST_ALPHA => *params = ctx.dst_factor_alpha as GLint,
        GL_POLYGON_MODE => {
            *params.add(0) = ctx.polygon_mode[0] as GLint;
            *params.add(1) = ctx.polygon_mode[1] as GLint;
        }
        GL_SAMPLER_BINDING => {
            let unit = ctx.texture_manager.active_unit;
            *params = if unit < 8 {
                ctx.bound_samplers[unit] as GLint
            } else {
                0
            };
        }
        _ => *params = 0,
    });
}

pub unsafe extern "C" fn glGetFloatv(pname: GLenum, params: *mut GLfloat) {
    if params.is_null() {
        return;
    }
    with_context(|ctx| match pname {
        GL_MODELVIEW_MATRIX => {
            let data = ctx.modelview_stack.current.to_array();
            core::ptr::copy_nonoverlapping(data.as_ptr(), params, 16);
        }
        GL_PROJECTION_MATRIX => {
            let data = ctx.projection_stack.current.to_array();
            core::ptr::copy_nonoverlapping(data.as_ptr(), params, 16);
        }
        GL_TEXTURE_MATRIX => {
            let data = ctx.texture_stack.current.to_array();
            core::ptr::copy_nonoverlapping(data.as_ptr(), params, 16);
        }
        GL_DEPTH_RANGE => {
            *params.add(0) = ctx.depth_range.0;
            *params.add(1) = ctx.depth_range.1;
        }
        _ => {}
    });
}

pub unsafe extern "C" fn glGetBooleanv(pname: GLenum, params: *mut GLboolean) {
    if params.is_null() {
        return;
    }
    *params = glIsEnabled(pname);
}

pub unsafe extern "C" fn glGetString(name: GLenum) -> *const GLubyte {
    let (is_desktop, client_ver, is_amdgpu) =
        if let Some(ctx_arc) = crate::gles::gl_context::get_current_gl_context() {
            let ctx = ctx_arc.lock();
            (
                ctx.is_desktop_gl,
                ctx.client_version,
                !matches!(ctx.hal_device.hw, crate::hal::HwBackend::Software),
            )
        } else {
            (false, 1, false)
        };

    match name {
        GL_VENDOR => c"Volt".as_ptr().cast(),
        GL_RENDERER => {
            if is_amdgpu {
                c"Volt AMDGPU (GFX10.3)".as_ptr().cast()
            } else {
                c"Volt Software".as_ptr().cast()
            }
        }
        GL_VERSION => {
            if is_desktop {
                c"3.0 Volt".as_ptr().cast()
            } else if client_ver >= 2 {
                c"OpenGL ES 2.0 Volt".as_ptr().cast()
            } else {
                c"OpenGL ES-CM 1.1 Volt".as_ptr().cast()
            }
        }
        GL_SHADING_LANGUAGE_VERSION => {
            if is_desktop {
                c"1.30 Volt".as_ptr().cast()
            } else {
                c"OpenGL ES GLSL ES 1.00".as_ptr().cast()
            }
        }
        GL_EXTENSIONS => {
            c"GL_OES_texture_npot GL_OES_packed_depth_stencil GL_EXT_texture_format_BGRA8888"
                .as_ptr()
                .cast()
        }
        _ => c"".as_ptr().cast(),
    }
}

pub unsafe extern "C" fn glGetStringi(name: GLenum, index: GLuint) -> *const GLubyte {
    if name == GL_EXTENSIONS {
        return match index {
            0 => c"GL_OES_texture_npot".as_ptr().cast(),
            1 => c"GL_OES_packed_depth_stencil".as_ptr().cast(),
            2 => c"GL_EXT_texture_format_BGRA8888".as_ptr().cast(),
            _ => core::ptr::null(),
        };
    }
    core::ptr::null()
}

pub unsafe extern "C" fn glGetError() -> GLenum {
    with_context(|ctx| {
        let err = ctx.error;
        ctx.error = GL_NO_ERROR;
        err
    })
}

pub unsafe extern "C" fn glPushAttrib(_mask: GLbitfield) {}

pub unsafe extern "C" fn glPopAttrib() {}

pub unsafe extern "C" fn glPushClientAttrib(_mask: GLbitfield) {}

pub unsafe extern "C" fn glPopClientAttrib() {}

// ============================================================================
// GLES2 Shaders & Buffers & Programs
// ============================================================================

pub unsafe extern "C" fn glCreateShader(shader_type: GLenum) -> GLuint {
    with_context(|ctx| {
        let id = ctx.next_shader_id;
        ctx.next_shader_id = ctx.next_shader_id.saturating_add(1);
        ctx.shaders.insert(
            id,
            crate::gles::shader::ShaderObject {
                id,
                shader_type,
                source: alloc::string::String::new(),
                compiled: false,
                info_log: alloc::string::String::new(),
            },
        );
        id
    })
}

pub unsafe extern "C" fn glShaderSource(
    shader: GLuint,
    count: GLsizei,
    string: *const *const GLchar,
    length: *const GLint,
) {
    if count <= 0 || string.is_null() {
        return;
    }
    with_context(|ctx| {
        let Some(sh) = ctx.shaders.get_mut(&shader) else {
            ctx.error = GL_INVALID_OPERATION;
            return;
        };
        sh.source.clear();
        for i in 0..count as usize {
            let s_ptr = *string.add(i);
            if s_ptr.is_null() {
                continue;
            }
            let bytes = if !length.is_null() && *length.add(i) >= 0 {
                core::slice::from_raw_parts(s_ptr as *const u8, *length.add(i) as usize)
            } else {
                core::ffi::CStr::from_ptr(s_ptr).to_bytes()
            };
            sh.source
                .push_str(&alloc::string::String::from_utf8_lossy(bytes));
        }
    });
}

pub unsafe extern "C" fn glCompileShader(shader: GLuint) {
    with_context(|ctx| {
        if let Some(sh) = ctx.shaders.get_mut(&shader) {
            sh.compiled = true;
            sh.info_log.clear();
        } else {
            ctx.error = GL_INVALID_OPERATION;
        }
    });
}

pub unsafe extern "C" fn glGetShaderiv(shader: GLuint, pname: GLenum, params: *mut GLint) {
    if params.is_null() {
        return;
    }
    with_context(|ctx| {
        let Some(sh) = ctx.shaders.get(&shader) else {
            *params = 0;
            return;
        };
        *params = match pname {
            GL_SHADER_TYPE => sh.shader_type as GLint,
            GL_COMPILE_STATUS => {
                if sh.compiled {
                    GL_TRUE as GLint
                } else {
                    GL_FALSE as GLint
                }
            }
            GL_DELETE_STATUS => GL_FALSE as GLint,
            GL_INFO_LOG_LENGTH => sh.info_log.len() as GLint,
            GL_SHADER_SOURCE_LENGTH => (sh.source.len() + 1) as GLint,
            _ => 0,
        };
    });
}

pub unsafe extern "C" fn glGetShaderInfoLog(
    shader: GLuint,
    buf_size: GLsizei,
    length: *mut GLsizei,
    info_log: *mut GLchar,
) {
    with_context(|ctx| {
        let log_bytes = ctx
            .shaders
            .get(&shader)
            .map(|s| s.info_log.as_bytes())
            .unwrap_or(&[]);
        let max_copy = if buf_size > 0 {
            (buf_size as usize - 1).min(log_bytes.len())
        } else {
            0
        };
        if !info_log.is_null() && buf_size > 0 {
            if max_copy > 0 {
                core::ptr::copy_nonoverlapping(log_bytes.as_ptr(), info_log as *mut u8, max_copy);
            }
            *info_log.add(max_copy) = 0;
        }
        if !length.is_null() {
            *length = max_copy as GLsizei;
        }
    });
}

pub unsafe extern "C" fn glDeleteShader(shader: GLuint) {
    with_context(|ctx| {
        ctx.shaders.remove(&shader);
    });
}

pub unsafe extern "C" fn glCreateProgram() -> GLuint {
    with_context(|ctx| {
        let id = ctx.next_program_id;
        ctx.next_program_id = ctx.next_program_id.saturating_add(1);
        ctx.programs
            .insert(id, crate::gles::shader::ProgramObject::new(id));
        id
    })
}

pub unsafe extern "C" fn glAttachShader(program: GLuint, shader: GLuint) {
    with_context(|ctx| {
        if let Some(prog) = ctx.programs.get_mut(&program) {
            if !prog.attached_shaders.contains(&shader) {
                prog.attached_shaders.push(shader);
            }
        } else {
            ctx.error = GL_INVALID_OPERATION;
        }
    });
}

pub unsafe extern "C" fn glDetachShader(program: GLuint, shader: GLuint) {
    with_context(|ctx| {
        if let Some(prog) = ctx.programs.get_mut(&program) {
            prog.attached_shaders.retain(|&s| s != shader);
        }
    });
}

pub unsafe extern "C" fn glBindAttribLocation(program: GLuint, index: GLuint, name: *const GLchar) {
    if name.is_null() {
        return;
    }
    let name_str = core::ffi::CStr::from_ptr(name)
        .to_string_lossy()
        .into_owned();
    with_context(|ctx| {
        if let Some(prog) = ctx.programs.get_mut(&program) {
            prog.explicit_attribs.insert(name_str, index);
        }
    });
}

pub unsafe extern "C" fn glLinkProgram(program: GLuint) {
    with_context(|ctx| {
        if let Some(mut prog) = ctx.programs.remove(&program) {
            prog.link(&ctx.shaders);
            ctx.programs.insert(program, prog);
        } else {
            ctx.error = GL_INVALID_OPERATION;
        }
    });
}

pub unsafe extern "C" fn glGetProgramiv(program: GLuint, pname: GLenum, params: *mut GLint) {
    if params.is_null() {
        return;
    }
    with_context(|ctx| {
        let Some(prog) = ctx.programs.get(&program) else {
            *params = 0;
            return;
        };
        *params = match pname {
            GL_LINK_STATUS | GL_VALIDATE_STATUS => {
                if prog.linked {
                    GL_TRUE as GLint
                } else {
                    GL_FALSE as GLint
                }
            }
            GL_ATTACHED_SHADERS => prog.attached_shaders.len() as GLint,
            GL_ACTIVE_UNIFORMS => prog.uniform_names.len() as GLint,
            GL_ACTIVE_ATTRIBUTES => prog.attrib_names.len() as GLint,
            GL_INFO_LOG_LENGTH => prog.info_log.len() as GLint,
            GL_DELETE_STATUS => GL_FALSE as GLint,
            _ => 0,
        };
    });
}

pub unsafe extern "C" fn glGetProgramInfoLog(
    program: GLuint,
    buf_size: GLsizei,
    length: *mut GLsizei,
    info_log: *mut GLchar,
) {
    with_context(|ctx| {
        let log_bytes = ctx
            .programs
            .get(&program)
            .map(|p| p.info_log.as_bytes())
            .unwrap_or(&[]);
        let max_copy = if buf_size > 0 {
            (buf_size as usize - 1).min(log_bytes.len())
        } else {
            0
        };
        if !info_log.is_null() && buf_size > 0 {
            if max_copy > 0 {
                core::ptr::copy_nonoverlapping(log_bytes.as_ptr(), info_log as *mut u8, max_copy);
            }
            *info_log.add(max_copy) = 0;
        }
        if !length.is_null() {
            *length = max_copy as GLsizei;
        }
    });
}

pub unsafe extern "C" fn glUseProgram(program: GLuint) {
    with_context(|ctx| {
        if program == 0 || ctx.programs.contains_key(&program) {
            ctx.current_program = program;
        } else {
            ctx.error = GL_INVALID_VALUE;
        }
    });
}

pub unsafe extern "C" fn glDeleteProgram(program: GLuint) {
    with_context(|ctx| {
        ctx.programs.remove(&program);
        if ctx.current_program == program {
            ctx.current_program = 0;
        }
    });
}

pub unsafe extern "C" fn glGetUniformLocation(program: GLuint, name: *const GLchar) -> GLint {
    if name.is_null() {
        return -1;
    }
    let name_str = core::ffi::CStr::from_ptr(name).to_string_lossy();
    let trimmed = name_str.split('[').next().unwrap_or(name_str.as_ref());
    with_context(|ctx| {
        ctx.programs
            .get(&program)
            .and_then(|p| p.uniform_names.get(trimmed).copied())
            .unwrap_or(-1)
    })
}

pub unsafe extern "C" fn glGetAttribLocation(program: GLuint, name: *const GLchar) -> GLint {
    if name.is_null() {
        return -1;
    }
    let name_str = core::ffi::CStr::from_ptr(name).to_string_lossy();
    with_context(|ctx| {
        ctx.programs
            .get(&program)
            .and_then(|p| p.attrib_names.get(name_str.as_ref()).copied())
            .unwrap_or(-1)
    })
}

pub unsafe extern "C" fn glUniform1f(location: GLint, v0: GLfloat) {
    glUniform1fv(location, 1, &v0);
}
pub unsafe extern "C" fn glUniform2f(location: GLint, v0: GLfloat, v1: GLfloat) {
    let v = [v0, v1];
    glUniform2fv(location, 1, v.as_ptr());
}
pub unsafe extern "C" fn glUniform3f(location: GLint, v0: GLfloat, v1: GLfloat, v2: GLfloat) {
    let v = [v0, v1, v2];
    glUniform3fv(location, 1, v.as_ptr());
}
pub unsafe extern "C" fn glUniform4f(
    location: GLint,
    v0: GLfloat,
    v1: GLfloat,
    v2: GLfloat,
    v3: GLfloat,
) {
    let v = [v0, v1, v2, v3];
    glUniform4fv(location, 1, v.as_ptr());
}

unsafe fn set_uniform_f32_slice(
    location: GLint,
    count: GLsizei,
    comps: usize,
    value: *const GLfloat,
) {
    if location < 0 || count <= 0 || value.is_null() {
        return;
    }
    let vals = core::slice::from_raw_parts(value, count as usize * comps).to_vec();
    with_context(|ctx| {
        if let Some(prog) = ctx.programs.get_mut(&ctx.current_program) {
            prog.uniforms_f32.insert(location, vals);
        }
    });
}

pub unsafe extern "C" fn glUniform1fv(location: GLint, count: GLsizei, value: *const GLfloat) {
    set_uniform_f32_slice(location, count, 1, value);
}
pub unsafe extern "C" fn glUniform2fv(location: GLint, count: GLsizei, value: *const GLfloat) {
    set_uniform_f32_slice(location, count, 2, value);
}
pub unsafe extern "C" fn glUniform3fv(location: GLint, count: GLsizei, value: *const GLfloat) {
    set_uniform_f32_slice(location, count, 3, value);
}
pub unsafe extern "C" fn glUniform4fv(location: GLint, count: GLsizei, value: *const GLfloat) {
    set_uniform_f32_slice(location, count, 4, value);
}

pub unsafe extern "C" fn glUniform1i(location: GLint, v0: GLint) {
    if location < 0 {
        return;
    }
    with_context(|ctx| {
        if let Some(prog) = ctx.programs.get_mut(&ctx.current_program) {
            prog.uniforms_i32.insert(location, vec![v0]);
        }
    });
}
pub unsafe extern "C" fn glUniform2i(location: GLint, v0: GLint, v1: GLint) {
    if location < 0 {
        return;
    }
    with_context(|ctx| {
        if let Some(prog) = ctx.programs.get_mut(&ctx.current_program) {
            prog.uniforms_i32.insert(location, vec![v0, v1]);
        }
    });
}
pub unsafe extern "C" fn glUniform3i(location: GLint, v0: GLint, v1: GLint, v2: GLint) {
    if location < 0 {
        return;
    }
    with_context(|ctx| {
        if let Some(prog) = ctx.programs.get_mut(&ctx.current_program) {
            prog.uniforms_i32.insert(location, vec![v0, v1, v2]);
        }
    });
}
pub unsafe extern "C" fn glUniform4i(location: GLint, v0: GLint, v1: GLint, v2: GLint, v3: GLint) {
    if location < 0 {
        return;
    }
    with_context(|ctx| {
        if let Some(prog) = ctx.programs.get_mut(&ctx.current_program) {
            prog.uniforms_i32.insert(location, vec![v0, v1, v2, v3]);
        }
    });
}

pub unsafe extern "C" fn glUniformMatrix3fv(
    location: GLint,
    count: GLsizei,
    transpose: GLboolean,
    value: *const GLfloat,
) {
    if location < 0 || count <= 0 || value.is_null() {
        return;
    }
    let mut vals = core::slice::from_raw_parts(value, count as usize * 9).to_vec();
    if transpose != GL_FALSE {
        for m in vals.as_chunks_mut::<9>().0 {
            m.swap(1, 3);
            m.swap(2, 6);
            m.swap(5, 7);
        }
    }
    with_context(|ctx| {
        if let Some(prog) = ctx.programs.get_mut(&ctx.current_program) {
            prog.uniforms_f32.insert(location, vals);
        }
    });
}

pub unsafe extern "C" fn glUniformMatrix4fv(
    location: GLint,
    count: GLsizei,
    transpose: GLboolean,
    value: *const GLfloat,
) {
    if location < 0 || count <= 0 || value.is_null() {
        return;
    }
    let mut vals = core::slice::from_raw_parts(value, count as usize * 16).to_vec();
    if transpose != GL_FALSE {
        for m in vals.as_chunks_mut::<16>().0 {
            for r in 0..4 {
                for c in (r + 1)..4 {
                    m.swap(r * 4 + c, c * 4 + r);
                }
            }
        }
    }
    with_context(|ctx| {
        if let Some(prog) = ctx.programs.get_mut(&ctx.current_program) {
            prog.uniforms_f32.insert(location, vals);
        }
    });
}

pub unsafe extern "C" fn glGenBuffers(n: GLsizei, buffers: *mut GLuint) {
    if n <= 0 || buffers.is_null() {
        return;
    }
    with_context(|ctx| {
        for i in 0..n as usize {
            let id = ctx.next_buffer_id;
            ctx.next_buffer_id = ctx.next_buffer_id.saturating_add(1);
            ctx.buffers.insert(id, Vec::new());
            *buffers.add(i) = id;
        }
    });
}

pub unsafe extern "C" fn glGenBuffersARB(n: GLsizei, buffers: *mut GLuint) {
    glGenBuffers(n, buffers);
}

fn buffer_binding_for_target(ctx: &GlContext, target: GLenum) -> Option<GLuint> {
    match target {
        GL_ARRAY_BUFFER => Some(ctx.array_buffer_binding),
        GL_ELEMENT_ARRAY_BUFFER => Some(ctx.element_array_buffer_binding),
        _ => None,
    }
}

pub unsafe extern "C" fn glBindBuffer(target: GLenum, buffer: GLuint) {
    with_context(|ctx| {
        ctx.ensure_buffer(buffer);
        match target {
            GL_ELEMENT_ARRAY_BUFFER => {
                ctx.element_array_buffer_binding = buffer;
                if ctx.vao_binding != 0 {
                    ctx.active_vao_mut().element_array_buffer = buffer;
                }
            }
            GL_ARRAY_BUFFER => ctx.array_buffer_binding = buffer,
            _ => {}
        }
    });
}

pub unsafe extern "C" fn glBindBufferARB(target: GLenum, buffer: GLuint) {
    glBindBuffer(target, buffer);
}

pub unsafe extern "C" fn glBufferData(
    target: GLenum,
    size: GLsizeiptr,
    data: *const c_void,
    _usage: GLenum,
) {
    if size < 0 {
        return;
    }
    with_context(|ctx| {
        let Some(binding) = buffer_binding_for_target(ctx, target) else {
            return;
        };
        if binding == 0 {
            return;
        }
        ctx.ensure_buffer(binding);
        let nbytes = size as usize;
        let mut bytes = vec![0u8; nbytes];
        if !data.is_null() && nbytes > 0 {
            core::ptr::copy_nonoverlapping(data as *const u8, bytes.as_mut_ptr(), nbytes);
        }
        ctx.buffers.insert(binding, bytes);
    });
}

pub unsafe extern "C" fn glBufferDataARB(
    target: GLenum,
    size: GLsizeiptr,
    data: *const c_void,
    usage: GLenum,
) {
    glBufferData(target, size, data, usage);
}

pub unsafe extern "C" fn glBufferSubData(
    target: GLenum,
    offset: GLintptr,
    size: GLsizeiptr,
    data: *const c_void,
) {
    if size <= 0 || offset < 0 || data.is_null() {
        return;
    }
    with_context(|ctx| {
        let Some(binding) = buffer_binding_for_target(ctx, target) else {
            return;
        };
        let Some(buf) = ctx.buffers.get_mut(&binding) else {
            return;
        };
        let start = offset as usize;
        let end = start.saturating_add(size as usize);
        if end > buf.len() {
            buf.resize(end, 0);
        }
        core::ptr::copy_nonoverlapping(
            data as *const u8,
            buf.as_mut_ptr().add(start),
            size as usize,
        );
    });
}

pub unsafe extern "C" fn glDeleteBuffers(n: GLsizei, buffers: *const GLuint) {
    if n <= 0 || buffers.is_null() {
        return;
    }
    with_context(|ctx| {
        for i in 0..n as usize {
            let id = *buffers.add(i);
            ctx.buffers.remove(&id);
            if ctx.array_buffer_binding == id {
                ctx.array_buffer_binding = 0;
            }
            if ctx.element_array_buffer_binding == id {
                ctx.element_array_buffer_binding = 0;
            }
        }
    });
}

pub unsafe extern "C" fn glDeleteBuffersARB(n: GLsizei, buffers: *const GLuint) {
    glDeleteBuffers(n, buffers);
}

pub unsafe extern "C" fn glVertexAttribPointer(
    index: GLuint,
    size: GLint,
    type_: GLenum,
    normalized: GLboolean,
    stride: GLsizei,
    pointer: *const c_void,
) {
    let idx = index as usize;
    if idx >= 16 {
        return;
    }
    with_context(|ctx| {
        let vbo = ctx.array_buffer_binding;
        let vao = ctx.active_vao_mut();
        vao.attribs[idx].size = size;
        vao.attribs[idx].type_ = type_;
        vao.attribs[idx].normalized = normalized != GL_FALSE;
        vao.attribs[idx].stride = stride;
        vao.attribs[idx].pointer = pointer as usize;
        vao.attribs[idx].vbo_binding = vbo;
    });
}

pub unsafe extern "C" fn glEnableVertexAttribArray(index: GLuint) {
    let idx = index as usize;
    if idx >= 16 {
        return;
    }
    with_context(|ctx| {
        ctx.active_vao_mut().attribs[idx].enabled = true;
    });
}

pub unsafe extern "C" fn glDisableVertexAttribArray(index: GLuint) {
    let idx = index as usize;
    if idx >= 16 {
        return;
    }
    with_context(|ctx| {
        ctx.active_vao_mut().attribs[idx].enabled = false;
    });
}

pub unsafe extern "C" fn glGenVertexArrays(n: GLsizei, arrays: *mut GLuint) {
    if n <= 0 || arrays.is_null() {
        return;
    }
    with_context(|ctx| {
        for i in 0..n as usize {
            let id = ctx.next_vao_id;
            ctx.next_vao_id = ctx.next_vao_id.saturating_add(1);
            ctx.vaos
                .insert(id, crate::gles::gl_context::VertexArrayObject::default());
            *arrays.add(i) = id;
        }
    });
}

pub unsafe extern "C" fn glDeleteVertexArrays(n: GLsizei, arrays: *const GLuint) {
    if n <= 0 || arrays.is_null() {
        return;
    }
    with_context(|ctx| {
        for i in 0..n as usize {
            let id = *arrays.add(i);
            if id != 0 {
                ctx.vaos.remove(&id);
                if ctx.vao_binding == id {
                    ctx.vao_binding = 0;
                }
            }
        }
    });
}

pub unsafe extern "C" fn glBindVertexArray(array: GLuint) {
    with_context(|ctx| {
        if array != 0 && !ctx.vaos.contains_key(&array) {
            ctx.vaos
                .insert(array, crate::gles::gl_context::VertexArrayObject::default());
            ctx.next_vao_id = ctx.next_vao_id.max(array + 1);
        }
        ctx.vao_binding = array;
    });
}

pub unsafe extern "C" fn glIsVertexArray(array: GLuint) -> GLboolean {
    if array == 0 {
        return GL_FALSE;
    }
    with_context(|ctx| {
        if ctx.vaos.contains_key(&array) {
            GL_TRUE
        } else {
            GL_FALSE
        }
    })
}

pub unsafe extern "C" fn glBlendEquation(mode: GLenum) {
    glBlendEquationSeparate(mode, mode);
}

pub unsafe extern "C" fn glBlendEquationSeparate(modeRGB: GLenum, modeAlpha: GLenum) {
    with_context(|ctx| {
        ctx.blend_equation_rgb = modeRGB;
        ctx.blend_equation_alpha = modeAlpha;
    });
}

pub unsafe extern "C" fn glPolygonMode(face: GLenum, mode: GLenum) {
    with_context(|ctx| match face {
        GL_FRONT => ctx.polygon_mode[0] = mode,
        GL_BACK => ctx.polygon_mode[1] = mode,
        _ => ctx.polygon_mode = [mode, mode],
    });
}

pub unsafe extern "C" fn glDrawBuffer(_mode: GLenum) {}
pub unsafe extern "C" fn glReadBuffer(_mode: GLenum) {}

pub unsafe extern "C" fn glIsBuffer(buffer: GLuint) -> GLboolean {
    if buffer == 0 {
        return GL_FALSE;
    }
    with_context(|ctx| {
        if ctx.buffers.contains_key(&buffer) {
            GL_TRUE
        } else {
            GL_FALSE
        }
    })
}

pub unsafe extern "C" fn glIsTexture(texture: GLuint) -> GLboolean {
    if texture == 0 {
        return GL_FALSE;
    }
    with_context(|ctx| {
        if ctx.texture_manager.textures.contains_key(&texture) {
            GL_TRUE
        } else {
            GL_FALSE
        }
    })
}

pub unsafe extern "C" fn glIsProgram(program: GLuint) -> GLboolean {
    if program == 0 {
        return GL_FALSE;
    }
    with_context(|ctx| {
        if ctx.programs.contains_key(&program) {
            GL_TRUE
        } else {
            GL_FALSE
        }
    })
}

pub unsafe extern "C" fn glIsShader(shader: GLuint) -> GLboolean {
    if shader == 0 {
        return GL_FALSE;
    }
    with_context(|ctx| {
        if ctx.shaders.contains_key(&shader) {
            GL_TRUE
        } else {
            GL_FALSE
        }
    })
}

pub unsafe extern "C" fn glGetActiveUniform(
    program: GLuint,
    index: GLuint,
    buf_size: GLsizei,
    length: *mut GLsizei,
    size: *mut GLint,
    type_: *mut GLenum,
    name: *mut GLchar,
) {
    with_context(|ctx| {
        let Some(prog) = ctx.programs.get(&program) else {
            return;
        };
        if let Some((uname, _)) = prog.uniform_names.iter().nth(index as usize) {
            let bytes = uname.as_bytes();
            let n = if buf_size > 0 {
                (buf_size as usize - 1).min(bytes.len())
            } else {
                0
            };
            if !name.is_null() && buf_size > 0 {
                core::ptr::copy_nonoverlapping(bytes.as_ptr(), name as *mut u8, n);
                *name.add(n) = 0;
            }
            if !length.is_null() {
                *length = n as GLsizei;
            }
            if !size.is_null() {
                *size = 1;
            }
            if !type_.is_null() {
                *type_ = GL_FLOAT;
            }
        }
    });
}

pub unsafe extern "C" fn glGetActiveAttrib(
    program: GLuint,
    index: GLuint,
    buf_size: GLsizei,
    length: *mut GLsizei,
    size: *mut GLint,
    type_: *mut GLenum,
    name: *mut GLchar,
) {
    with_context(|ctx| {
        let Some(prog) = ctx.programs.get(&program) else {
            return;
        };
        if let Some((aname, _)) = prog.attrib_names.iter().nth(index as usize) {
            let bytes = aname.as_bytes();
            let n = if buf_size > 0 {
                (buf_size as usize - 1).min(bytes.len())
            } else {
                0
            };
            if !name.is_null() && buf_size > 0 {
                core::ptr::copy_nonoverlapping(bytes.as_ptr(), name as *mut u8, n);
                *name.add(n) = 0;
            }
            if !length.is_null() {
                *length = n as GLsizei;
            }
            if !size.is_null() {
                *size = 1;
            }
            if !type_.is_null() {
                *type_ = GL_FLOAT;
            }
        }
    });
}

pub unsafe extern "C" fn glVertex2fv(v: *const GLfloat) {
    if !v.is_null() {
        glVertex2f(*v.add(0), *v.add(1));
    }
}
pub unsafe extern "C" fn glVertex3fv(v: *const GLfloat) {
    if !v.is_null() {
        glVertex3f(*v.add(0), *v.add(1), *v.add(2));
    }
}
pub unsafe extern "C" fn glVertex2i(x: GLint, y: GLint) {
    glVertex2f(x as GLfloat, y as GLfloat);
}
pub unsafe extern "C" fn glVertex3i(x: GLint, y: GLint, z: GLint) {
    glVertex3f(x as GLfloat, y as GLfloat, z as GLfloat);
}
pub unsafe extern "C" fn glNormal3fv(v: *const GLfloat) {
    if !v.is_null() {
        glNormal3f(*v.add(0), *v.add(1), *v.add(2));
    }
}
pub unsafe extern "C" fn glRectf(x1: GLfloat, y1: GLfloat, x2: GLfloat, y2: GLfloat) {
    glBegin(GL_QUADS);
    glVertex2f(x1, y1);
    glVertex2f(x2, y1);
    glVertex2f(x2, y2);
    glVertex2f(x1, y2);
    glEnd();
}

pub unsafe extern "C" fn glGenSamplers(n: GLsizei, samplers: *mut GLuint) {
    if n <= 0 || samplers.is_null() {
        return;
    }
    with_context(|ctx| {
        for i in 0..n as usize {
            let id = ctx.next_sampler_id;
            ctx.next_sampler_id = ctx.next_sampler_id.saturating_add(1);
            ctx.samplers.insert(id, ());
            *samplers.add(i) = id;
        }
    });
}

pub unsafe extern "C" fn glDeleteSamplers(n: GLsizei, samplers: *const GLuint) {
    if n <= 0 || samplers.is_null() {
        return;
    }
    with_context(|ctx| {
        for i in 0..n as usize {
            let id = *samplers.add(i);
            ctx.samplers.remove(&id);
            for slot in &mut ctx.bound_samplers {
                if *slot == id {
                    *slot = 0;
                }
            }
        }
    });
}

pub unsafe extern "C" fn glBindSampler(unit: GLuint, sampler: GLuint) {
    with_context(|ctx| {
        if (unit as usize) < ctx.bound_samplers.len() {
            ctx.bound_samplers[unit as usize] = sampler;
        }
    });
}

pub unsafe extern "C" fn glSamplerParameteri(_sampler: GLuint, _pname: GLenum, _param: GLint) {}

pub unsafe extern "C" fn glGenFramebuffers(n: GLsizei, framebuffers: *mut GLuint) {
    if n <= 0 || framebuffers.is_null() {
        return;
    }
    for i in 0..n as usize {
        *framebuffers.add(i) = (i + 1) as GLuint;
    }
}

pub unsafe extern "C" fn glBindFramebuffer(_target: GLenum, _framebuffer: GLuint) {}

pub unsafe extern "C" fn glFramebufferTexture2D(
    _target: GLenum,
    _attachment: GLenum,
    _textarget: GLenum,
    _texture: GLuint,
    _level: GLint,
) {
}

pub unsafe extern "C" fn glDeleteFramebuffers(_n: GLsizei, _framebuffers: *const GLuint) {}

/// MISSING: Framebuffer object status — unsupported in fixed-function core.
pub unsafe extern "C" fn glCheckFramebufferStatus(_target: GLenum) -> GLenum {
    GL_FRAMEBUFFER_UNSUPPORTED
}

pub unsafe extern "C" fn glGenRenderbuffers(n: GLsizei, renderbuffers: *mut GLuint) {
    if n <= 0 || renderbuffers.is_null() {
        return;
    }
    for i in 0..n as usize {
        *renderbuffers.add(i) = (i + 1) as GLuint;
    }
}

pub unsafe extern "C" fn glBindRenderbuffer(_target: GLenum, _renderbuffer: GLuint) {}

pub unsafe extern "C" fn glRenderbufferStorage(
    _target: GLenum,
    _internalformat: GLenum,
    _width: GLsizei,
    _height: GLsizei,
) {
}

pub unsafe extern "C" fn glDeleteRenderbuffers(_n: GLsizei, _renderbuffers: *const GLuint) {}

pub unsafe extern "C" fn glGenerateMipmap(_target: GLenum) {}

pub unsafe extern "C" fn glGenQueries(n: GLsizei, ids: *mut GLuint) {
    if n <= 0 || ids.is_null() {
        return;
    }
    for i in 0..n as usize {
        *ids.add(i) = (i + 1) as GLuint;
    }
}

pub unsafe extern "C" fn glGenQueriesARB(n: GLsizei, ids: *mut GLuint) {
    glGenQueries(n, ids);
}

pub unsafe extern "C" fn glBeginQuery(_target: GLenum, _id: GLuint) {}
pub unsafe extern "C" fn glBeginQueryARB(target: GLenum, id: GLuint) {
    glBeginQuery(target, id);
}

pub unsafe extern "C" fn glEndQuery(_target: GLenum) {}
pub unsafe extern "C" fn glEndQueryARB(target: GLenum) {
    glEndQuery(target);
}

pub unsafe extern "C" fn glGetQueryObjectuiv(_id: GLuint, _pname: GLenum, params: *mut GLuint) {
    if !params.is_null() {
        *params = 1;
    }
}

pub unsafe extern "C" fn glGetQueryObjectuivARB(id: GLuint, pname: GLenum, params: *mut GLuint) {
    glGetQueryObjectuiv(id, pname, params);
}

pub unsafe extern "C" fn glDeleteQueries(_n: GLsizei, _ids: *const GLuint) {}
pub unsafe extern "C" fn glDeleteQueriesARB(n: GLsizei, ids: *const GLuint) {
    glDeleteQueries(n, ids);
}

// ============================================================================
