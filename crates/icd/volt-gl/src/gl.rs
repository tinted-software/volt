//! Desktop OpenGL subset for the Intel Gen9 EGL pbuffer.

extern crate alloc;

use alloc::{
    string::{String, ToString},
    vec::Vec,
};
use core::{
    ffi::{CStr, c_char, c_void},
    mem::size_of,
    ptr, slice, str,
};
use std::{collections::HashMap, io};
use volt_intel_gen9::{Device, MAX_DRAW_VERTICES, Surface};
use volt_shader::{
    ShaderStage,
    glsl::{self, Program, Shader},
};

const NO_ERROR: u32 = 0;
const INVALID_ENUM: u32 = 0x0500;
const INVALID_VALUE: u32 = 0x0501;
const INVALID_OPERATION: u32 = 0x0502;
const OUT_OF_MEMORY: u32 = 0x0505;

const TRIANGLES: u32 = 0x0004;
const DEPTH_BUFFER_BIT: u32 = 0x0100;
const ACCUM_BUFFER_BIT: u32 = 0x0200;
const STENCIL_BUFFER_BIT: u32 = 0x0400;
const COLOR_BUFFER_BIT: u32 = 0x4000;
const UNSIGNED_BYTE: u32 = 0x1401;
const FLOAT: u32 = 0x1406;
const RGBA: u32 = 0x1908;
const VENDOR: u32 = 0x1f00;
const RENDERER: u32 = 0x1f01;
const VERSION: u32 = 0x1f02;
const EXTENSIONS: u32 = 0x1f03;
const FRAGMENT_SHADER: u32 = 0x8b30;
const VERTEX_SHADER: u32 = 0x8b31;
const SHADER_TYPE: u32 = 0x8b4f;
const DELETE_STATUS: u32 = 0x8b80;
const COMPILE_STATUS: u32 = 0x8b81;
const LINK_STATUS: u32 = 0x8b82;
const INFO_LOG_LENGTH: u32 = 0x8b84;
const ATTACHED_SHADERS: u32 = 0x8b85;
const SHADER_SOURCE_LENGTH: u32 = 0x8b88;
const SHADING_LANGUAGE_VERSION: u32 = 0x8b8c;

const ATTRIB_COUNT: usize = 2;
const DEFAULT_ATTRIB: [f32; 4] = [0.0, 0.0, 0.0, 1.0];
type GlResult<T> = Result<T, u32>;

struct ShaderObject {
    stage: ShaderStage,
    source: Vec<u8>,
    code: Option<Shader>,
    log: String,
    attachments: usize,
    deleted: bool,
}

#[derive(Default)]
struct ProgramObject {
    attached: [Option<u32>; 2],
    executable: Option<Program>,
    log: String,
    linked: bool,
    deleted: bool,
}

#[derive(Clone, Copy)]
struct Attrib {
    pointer: *const u8,
    size: usize,
    stride: usize,
    enabled: bool,
}

// Moving a context only moves this address. The caller of glDrawArrays must
// ensure client memory is readable on the thread performing the draw.
unsafe impl Send for Attrib {}

impl Attrib {
    const DEFAULT: Self = Self {
        pointer: ptr::null(),
        size: 4,
        stride: 4 * size_of::<f32>(),
        enabled: false,
    };

    fn check_range(self, last: usize) -> GlResult<()> {
        if self.enabled {
            if self.pointer.is_null() {
                return Err(INVALID_OPERATION);
            }
            byte_len(last, self.stride)?
                .checked_add(self.size * size_of::<f32>())
                .filter(|&end| end <= isize::MAX as usize)
                .ok_or(INVALID_VALUE)?;
        }
        Ok(())
    }

    // The caller checked the offset range and owns the client memory contract.
    unsafe fn fetch(self, index: usize) -> [f32; 4] {
        let mut value = DEFAULT_ATTRIB;
        if self.enabled {
            let start = unsafe { self.pointer.add(index * self.stride) };
            for (i, dst) in value.iter_mut().take(self.size).enumerate() {
                *dst = unsafe {
                    start
                        .add(i * size_of::<f32>())
                        .cast::<f32>()
                        .read_unaligned()
                };
            }
        }
        value
    }
}

pub(crate) struct Context {
    shaders: HashMap<u32, ShaderObject>,
    programs: HashMap<u32, ProgramObject>,
    next_name: u32,
    current_program: u32,
    attribs: [Attrib; ATTRIB_COUNT],
    vertices: Vec<[[f32; 4]; 3]>,
    viewport: [i32; 4],
    viewport_initialized: bool,
    clear_color: [u8; 4],
    error: u32,
}

impl Context {
    pub(crate) fn new(width: u32, height: u32) -> Self {
        let mut context = Self {
            shaders: HashMap::new(),
            programs: HashMap::new(),
            next_name: 1,
            current_program: 0,
            attribs: [Attrib::DEFAULT; ATTRIB_COUNT],
            vertices: Vec::new(),
            viewport: [0; 4],
            viewport_initialized: false,
            clear_color: [0; 4],
            error: NO_ERROR,
        };
        context.bind_surface(width, height);
        context
    }

    pub(crate) fn bind_surface(&mut self, width: u32, height: u32) {
        if !self.viewport_initialized && width != 0 && height != 0 {
            self.viewport = [
                0,
                0,
                i32::try_from(width).unwrap_or(i32::MAX),
                i32::try_from(height).unwrap_or(i32::MAX),
            ];
            self.viewport_initialized = true;
        }
    }

    fn new_name(&mut self) -> GlResult<u32> {
        if self.next_name == 0 {
            return Err(OUT_OF_MEMORY);
        }
        let name = self.next_name;
        self.next_name = name.wrapping_add(1);
        Ok(name)
    }

    fn shader(&mut self, name: u32) -> GlResult<&mut ShaderObject> {
        self.shaders.get_mut(&name).ok_or_else(|| {
            if self.programs.contains_key(&name) {
                INVALID_OPERATION
            } else {
                INVALID_VALUE
            }
        })
    }

    fn program(&mut self, name: u32) -> GlResult<&mut ProgramObject> {
        self.programs.get_mut(&name).ok_or_else(|| {
            if self.shaders.contains_key(&name) {
                INVALID_OPERATION
            } else {
                INVALID_VALUE
            }
        })
    }

    fn attrib(&mut self, index: u32) -> GlResult<&mut Attrib> {
        self.attribs.get_mut(index as usize).ok_or(INVALID_VALUE)
    }

    fn release_shader(&mut self, name: u32) {
        if let Some(shader) = self.shaders.get_mut(&name) {
            shader.attachments -= 1;
            if shader.deleted && shader.attachments == 0 {
                self.shaders.remove(&name);
            }
        }
    }

    fn remove_program(&mut self, name: u32) {
        if let Some(program) = self.programs.remove(&name) {
            for shader in program.attached.into_iter().flatten() {
                self.release_shader(shader);
            }
        }
    }
}

fn with_gl<R: Copy>(
    default: R,
    call: impl FnOnce(&mut Context, &Device, &Surface) -> GlResult<R>,
) -> R {
    crate::egl::with_current(
        |context, device, surface| match call(context, device, surface) {
            Ok(value) => value,
            Err(error) => {
                if context.error == NO_ERROR {
                    context.error = error;
                }
                default
            }
        },
    )
    .unwrap_or(default)
}

fn with_context<R: Copy>(default: R, call: impl FnOnce(&mut Context) -> GlResult<R>) -> R {
    with_gl(default, |context, _, _| call(context))
}

fn backend(result: io::Result<()>) -> GlResult<()> {
    result.map_err(|error| match error.kind() {
        io::ErrorKind::OutOfMemory => OUT_OF_MEMORY,
        io::ErrorKind::InvalidInput => INVALID_VALUE,
        _ => INVALID_OPERATION,
    })
}

fn byte_len(count: usize, size: usize) -> GlResult<usize> {
    count
        .checked_mul(size)
        .filter(|&len| len <= isize::MAX as usize)
        .ok_or(INVALID_VALUE)
}

fn attachment(program: &mut ProgramObject, stage: ShaderStage) -> &mut Option<u32> {
    let [vertex, fragment] = &mut program.attached;
    if stage == ShaderStage::Vertex {
        vertex
    } else {
        fragment
    }
}

fn text_len(text: &[u8]) -> i32 {
    if text.is_empty() {
        0
    } else {
        i32::try_from(text.len().saturating_add(1)).unwrap_or(i32::MAX)
    }
}

// `dest` must hold `capacity` writable bytes and `length`, if nonnull, must
// point to a writable integer. No caller buffer needs prior initialization.
unsafe fn write_text(
    text: &[u8],
    capacity: i32,
    length: *mut i32,
    dest: *mut c_char,
) -> GlResult<()> {
    if capacity < 0 || (capacity != 0 && dest.is_null()) {
        return Err(INVALID_VALUE);
    }
    let copied = if capacity == 0 {
        0
    } else {
        let n = text.len().min(capacity as usize - 1);
        unsafe {
            ptr::copy_nonoverlapping(text.as_ptr(), dest.cast(), n);
            dest.add(n).write(0);
        }
        n
    };
    if !length.is_null() {
        unsafe { length.write(copied as i32) };
    }
    Ok(())
}

#[unsafe(no_mangle)]
pub extern "C" fn glCreateShader(kind: u32) -> u32 {
    with_context(0, |context| {
        let stage = match kind {
            VERTEX_SHADER => ShaderStage::Vertex,
            FRAGMENT_SHADER => ShaderStage::Fragment,
            _ => return Err(INVALID_ENUM),
        };
        context.shaders.try_reserve(1).map_err(|_| OUT_OF_MEMORY)?;
        let name = context.new_name()?;
        context.shaders.insert(
            name,
            ShaderObject {
                stage,
                source: Vec::new(),
                code: None,
                log: String::new(),
                attachments: 0,
                deleted: false,
            },
        );
        Ok(name)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn glDeleteShader(name: u32) {
    with_context((), |context| {
        if name != 0 {
            let shader = context.shader(name)?;
            if shader.attachments == 0 {
                context.shaders.remove(&name);
            } else {
                shader.deleted = true;
            }
        }
        Ok(())
    });
}

/// # Safety
/// For positive `count`, `strings` and nonnull `lengths` must address readable
/// arrays of `count` entries. Each string must be readable for its nonnegative
/// explicit length, or be NUL-terminated if no nonnegative length was supplied.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glShaderSource(
    name: u32,
    count: i32,
    strings: *const *const c_char,
    lengths: *const i32,
) {
    with_context((), |context| {
        let shader = context.shader(name)?;
        if count < 0 || (count != 0 && strings.is_null()) {
            return Err(INVALID_VALUE);
        }
        let count = count as usize;
        byte_len(count, size_of::<*const c_char>())?;
        if !lengths.is_null() {
            byte_len(count, size_of::<i32>())?;
        }
        let mut source = Vec::new();
        for i in 0..count {
            let string = unsafe { strings.add(i).read() };
            if string.is_null() {
                return Err(INVALID_VALUE);
            }
            let len = if lengths.is_null() {
                -1
            } else {
                unsafe { lengths.add(i).read() }
            };
            let bytes = if len < 0 {
                unsafe { CStr::from_ptr(string) }.to_bytes()
            } else {
                let len = byte_len(len as usize, 1)?;
                unsafe { slice::from_raw_parts(string.cast(), len) }
            };
            source.try_reserve(bytes.len()).map_err(|_| OUT_OF_MEMORY)?;
            source.extend_from_slice(bytes);
        }
        shader.source = source;
        Ok(())
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn glCompileShader(name: u32) {
    with_context((), |context| {
        let shader = context.shader(name)?;
        let result = str::from_utf8(&shader.source)
            .map_err(|_| String::from("GLSL source is not UTF-8"))
            .and_then(|source| glsl::compile(shader.stage, source).map_err(|err| err.to_string()));
        match result {
            Ok(code) => {
                shader.log.clear();
                shader.code = Some(code);
            }
            Err(log) => {
                shader.log = log;
                shader.code = None;
            }
        }
        Ok(())
    });
}

/// # Safety
/// A nonnull `params` must point to a writable integer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glGetShaderiv(name: u32, pname: u32, params: *mut i32) {
    with_context((), |context| {
        let shader = context.shader(name)?;
        let value = match pname {
            SHADER_TYPE if shader.stage == ShaderStage::Vertex => VERTEX_SHADER as i32,
            SHADER_TYPE => FRAGMENT_SHADER as i32,
            DELETE_STATUS => i32::from(shader.deleted),
            COMPILE_STATUS => i32::from(shader.code.is_some()),
            INFO_LOG_LENGTH => text_len(shader.log.as_bytes()),
            SHADER_SOURCE_LENGTH => text_len(&shader.source),
            _ => return Err(INVALID_ENUM),
        };
        if params.is_null() {
            return Err(INVALID_VALUE);
        }
        unsafe { params.write(value) };
        Ok(())
    });
}

/// # Safety
/// With positive `capacity` the `log` buffer must hold that many writable
/// bytes. A nonnull `length` must point to a writable integer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glGetShaderInfoLog(
    name: u32,
    capacity: i32,
    length: *mut i32,
    log: *mut c_char,
) {
    with_context((), |context| {
        let shader = context.shader(name)?;
        unsafe { write_text(shader.log.as_bytes(), capacity, length, log) }
    });
}

/// # Safety
/// With positive `capacity` the `source` buffer must hold that many writable
/// bytes. A nonnull `length` must point to a writable integer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glGetShaderSource(
    name: u32,
    capacity: i32,
    length: *mut i32,
    source: *mut c_char,
) {
    with_context((), |context| {
        let shader = context.shader(name)?;
        unsafe { write_text(&shader.source, capacity, length, source) }
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn glCreateProgram() -> u32 {
    with_context(0, |context| {
        context.programs.try_reserve(1).map_err(|_| OUT_OF_MEMORY)?;
        let name = context.new_name()?;
        context.programs.insert(name, ProgramObject::default());
        Ok(name)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn glDeleteProgram(name: u32) {
    with_context((), |context| {
        if name != 0 {
            let is_current = context.current_program == name;
            let program = context.program(name)?;
            if is_current {
                program.deleted = true;
            } else {
                context.remove_program(name);
            }
        }
        Ok(())
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn glAttachShader(program: u32, shader: u32) {
    with_context((), |context| {
        let stage = context.shader(shader)?.stage;
        let attached = attachment(context.program(program)?, stage);
        if attached.is_some() {
            return Err(INVALID_OPERATION);
        }
        *attached = Some(shader);
        context.shader(shader)?.attachments += 1;
        Ok(())
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn glDetachShader(program: u32, shader: u32) {
    with_context((), |context| {
        let stage = context.shader(shader)?.stage;
        let attached = attachment(context.program(program)?, stage);
        if *attached != Some(shader) {
            return Err(INVALID_OPERATION);
        }
        *attached = None;
        context.release_shader(shader);
        Ok(())
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn glLinkProgram(name: u32) {
    with_context((), |context| {
        let [vertex, fragment] = context.program(name)?.attached;
        let code = |id: Option<u32>| context.shaders.get(&id?).and_then(|s| s.code.as_ref());
        let result = match (code(vertex), code(fragment)) {
            (Some(vs), Some(fs)) => glsl::link(vs, fs).map_err(|err| err.to_string()),
            (None, _) => Err(String::from("no compiled vertex shader attached")),
            (_, None) => Err(String::from("no compiled fragment shader attached")),
        };
        let is_current = context.current_program == name;
        let program = context.program(name)?;
        program.linked = result.is_ok();
        match result {
            Ok(executable) => {
                program.executable = Some(executable);
                program.log.clear();
            }
            Err(log) => {
                // A failed relink does not replace the executable already in use.
                if !is_current {
                    program.executable = None;
                }
                program.log = log;
            }
        }
        Ok(())
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn glUseProgram(name: u32) {
    with_context((), |context| {
        if name != 0 && !context.program(name)?.linked {
            return Err(INVALID_OPERATION);
        }
        if context.current_program != name {
            let previous = core::mem::replace(&mut context.current_program, name);
            if let Some(program) = context.programs.get_mut(&previous) {
                if program.deleted {
                    context.remove_program(previous);
                } else if !program.linked {
                    program.executable = None;
                }
            }
        }
        Ok(())
    });
}

/// # Safety
/// A nonnull `params` must point to a writable integer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glGetProgramiv(name: u32, pname: u32, params: *mut i32) {
    with_context((), |context| {
        let program = context.program(name)?;
        let value = match pname {
            DELETE_STATUS => i32::from(program.deleted),
            LINK_STATUS => i32::from(program.linked),
            INFO_LOG_LENGTH => text_len(program.log.as_bytes()),
            ATTACHED_SHADERS => program.attached.iter().flatten().count() as i32,
            _ => return Err(INVALID_ENUM),
        };
        if params.is_null() {
            return Err(INVALID_VALUE);
        }
        unsafe { params.write(value) };
        Ok(())
    });
}

/// # Safety
/// With positive `capacity` the `log` buffer must hold that many writable
/// bytes. A nonnull `length` must point to a writable integer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glGetProgramInfoLog(
    name: u32,
    capacity: i32,
    length: *mut i32,
    log: *mut c_char,
) {
    with_context((), |context| {
        let program = context.program(name)?;
        unsafe { write_text(program.log.as_bytes(), capacity, length, log) }
    });
}

/// # Safety
/// A nonnull `name` must point to a readable NUL-terminated C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glGetAttribLocation(program: u32, name: *const c_char) -> i32 {
    with_context(-1, |context| {
        let program = context.program(program)?;
        if !program.linked {
            return Err(INVALID_OPERATION);
        }
        if name.is_null() {
            return Err(INVALID_VALUE);
        }
        let name = unsafe { CStr::from_ptr(name) };
        Ok(name
            .to_str()
            .ok()
            .and_then(|name| program.executable.as_ref()?.attrib_location(name))
            .map_or(-1, |location| location as i32))
    })
}

/// Stores a client-memory address without dereferencing it. The client owns
/// the memory and must keep it readable and stable for any draw that uses it.
#[unsafe(no_mangle)]
pub extern "C" fn glVertexAttribPointer(
    index: u32,
    size: i32,
    kind: u32,
    _normalized: u8,
    stride: i32,
    pointer: *const c_void,
) {
    with_context((), |context| {
        let attrib = context.attrib(index)?;
        if !(1..=4).contains(&size) || stride < 0 {
            return Err(INVALID_VALUE);
        }
        if kind != FLOAT {
            return Err(INVALID_ENUM);
        }
        attrib.size = size as usize;
        attrib.stride = if stride == 0 {
            attrib.size * size_of::<f32>()
        } else {
            stride as usize
        };
        attrib.pointer = pointer.cast();
        Ok(())
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn glEnableVertexAttribArray(index: u32) {
    with_context((), |context| {
        context.attrib(index)?.enabled = true;
        Ok(())
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn glDisableVertexAttribArray(index: u32) {
    with_context((), |context| {
        context.attrib(index)?.enabled = false;
        Ok(())
    });
}

/// # Safety
/// For each enabled attribute, every component of every complete triangle's
/// vertices must be readable through its stored client pointer and stride.
/// The storage must remain live and not be written during this call. Float
/// components use native byte order and may be unaligned.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glDrawArrays(mode: u32, first: i32, count: i32) {
    with_gl((), |context, device, surface| {
        if mode != TRIANGLES {
            return Err(INVALID_ENUM);
        }
        if first < 0 || count < 0 {
            return Err(INVALID_VALUE);
        }
        let count = count as usize / 3 * 3;
        if count == 0 || context.viewport[2] == 0 || context.viewport[3] == 0 {
            return Ok(());
        }
        if count > MAX_DRAW_VERTICES {
            return Err(INVALID_VALUE);
        }
        let program = context
            .programs
            .get(&context.current_program)
            .and_then(|program| program.executable.as_ref())
            .ok_or(INVALID_OPERATION)?;
        let first = first as usize;
        let end = first.checked_add(count).ok_or(INVALID_VALUE)?;
        let [slot0, slot1] = context.attribs;
        slot0.check_range(end - 1)?;
        slot1.check_range(end - 1)?;
        context.vertices.clear();
        context
            .vertices
            .try_reserve_exact(count)
            .map_err(|_| OUT_OF_MEMORY)?;
        for index in first..end {
            let (a, b) = unsafe { (slot0.fetch(index), slot1.fetch(index)) };
            context.vertices.push([a, b, [0.0; 4]]);
        }
        backend(device.draw(
            surface,
            context.viewport,
            &context.vertices,
            program.vertex(),
            program.fragment(),
        ))
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn glViewport(x: i32, y: i32, width: i32, height: i32) {
    with_context((), |context| {
        if width < 0 || height < 0 {
            return Err(INVALID_VALUE);
        }
        context.viewport = [x, y, width, height];
        context.viewport_initialized = true;
        Ok(())
    });
}

#[allow(
    clippy::float_arithmetic,
    reason = "OpenGL normalized floats are converted to RGBA8"
)]
#[unsafe(no_mangle)]
pub extern "C" fn glClearColor(red: f32, green: f32, blue: f32, alpha: f32) {
    with_context((), |context| {
        context.clear_color = [red, green, blue, alpha]
            .map(|component| (component.clamp(0.0, 1.0) * 255.0).round() as u8);
        Ok(())
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn glClear(mask: u32) {
    with_gl((), |context, device, surface| {
        if mask & !(COLOR_BUFFER_BIT | DEPTH_BUFFER_BIT | STENCIL_BUFFER_BIT | ACCUM_BUFFER_BIT)
            != 0
        {
            return Err(INVALID_VALUE);
        }
        // The pbuffer has no depth, stencil, or accumulation attachment.
        if mask & COLOR_BUFFER_BIT != 0 {
            backend(device.clear(surface, context.clear_color))?;
        }
        Ok(())
    });
}

struct ReadAxis {
    start: i32,
    count: u32,
    skip: usize,
}

impl ReadAxis {
    fn clip(start: i32, count: i32, limit: u32) -> Option<Self> {
        let lower = start.max(0);
        let upper = (i64::from(start) + i64::from(count)).min(i64::from(limit));
        if upper <= i64::from(lower) {
            return None;
        }
        Some(Self {
            start: lower,
            count: (upper - i64::from(lower)) as u32,
            skip: (i64::from(lower) - i64::from(start)) as usize,
        })
    }
}

/// # Safety
/// If pixels are read, `pixels` must address writable storage for `width *
/// height * 4` bytes, within one allocation. It need not be initialized.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glReadPixels(
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    format: u32,
    kind: u32,
    pixels: *mut c_void,
) {
    with_gl((), |_, device, surface| {
        if format != RGBA || kind != UNSIGNED_BYTE {
            return Err(INVALID_ENUM);
        }
        if width < 0 || height < 0 {
            return Err(INVALID_VALUE);
        }
        let (Some(cols), Some(rows)) = (
            ReadAxis::clip(x, width, surface.width()),
            ReadAxis::clip(y, height, surface.height()),
        ) else {
            return Ok(());
        };
        if pixels.is_null() {
            return Err(INVALID_VALUE);
        }
        let row_bytes = byte_len(width as usize, 4)?;
        byte_len(height as usize, row_bytes)?;
        let clipped_row_bytes = cols.count as usize * 4;
        let clipped_len = rows.count as usize * clipped_row_bytes;
        let start_offset = rows.skip * row_bytes + cols.skip * 4;
        let dest = unsafe { pixels.cast::<u8>().add(start_offset) };

        // GL leaves pixels outside the framebuffer undefined; leave those bytes
        // untouched. RGBA/ubyte rows need no padding at default pack alignment.
        if clipped_row_bytes == row_bytes {
            // The backend takes initialized u8 storage, unlike the C entrypoint.
            let buffer = unsafe {
                dest.write_bytes(0, clipped_len);
                slice::from_raw_parts_mut(dest, clipped_len)
            };
            backend(device.read_rgba8(
                surface, cols.start, rows.start, cols.count, rows.count, buffer,
            ))
        } else {
            for row in 0..rows.count {
                // Only initialize pixels in the framebuffer intersection.
                let buffer = unsafe {
                    let start = dest.add(row as usize * row_bytes);
                    start.write_bytes(0, clipped_row_bytes);
                    slice::from_raw_parts_mut(start, clipped_row_bytes)
                };
                backend(device.read_rgba8(
                    surface,
                    cols.start,
                    rows.start + row as i32,
                    cols.count,
                    1,
                    buffer,
                ))?;
            }
            Ok(())
        }
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn glFinish() {
    with_gl((), |_, device, surface| backend(device.finish(surface)));
}

#[unsafe(no_mangle)]
pub extern "C" fn glGetError() -> u32 {
    crate::egl::with_current(|context, _, _| core::mem::replace(&mut context.error, NO_ERROR))
        .unwrap_or(NO_ERROR)
}

#[unsafe(no_mangle)]
pub extern "C" fn glGetString(name: u32) -> *const u8 {
    with_context(ptr::null(), |_| {
        let string = match name {
            VENDOR => c"Volt",
            RENDERER => c"Intel Gen9 (i915)",
            VERSION => c"2.0 Volt (subset)",
            SHADING_LANGUAGE_VERSION => c"1.20 Volt (subset)",
            EXTENSIONS => c"",
            _ => return Err(INVALID_ENUM),
        };
        Ok(string.as_ptr().cast())
    })
}

macro_rules! proc_addresses {
    ($($name:ident),* $(,)?) => {
        pub(crate) fn proc_address(name: &[u8]) -> Option<*const c_void> {
            $(if name == stringify!($name).as_bytes() {
                return Some($name as *const c_void);
            })*
            None
        }
    };
}

proc_addresses!(
    glCreateShader,
    glDeleteShader,
    glShaderSource,
    glCompileShader,
    glGetShaderiv,
    glGetShaderInfoLog,
    glGetShaderSource,
    glCreateProgram,
    glDeleteProgram,
    glAttachShader,
    glDetachShader,
    glLinkProgram,
    glUseProgram,
    glGetProgramiv,
    glGetProgramInfoLog,
    glGetAttribLocation,
    glVertexAttribPointer,
    glEnableVertexAttribArray,
    glDisableVertexAttribArray,
    glDrawArrays,
    glViewport,
    glClearColor,
    glClear,
    glReadPixels,
    glFinish,
    glGetError,
    glGetString,
);

#[cfg(test)]
mod tests {
    use super::{Attrib, ReadAxis};

    #[test]
    fn client_array_supports_unaligned_strides_and_default_components() {
        let mut source = [0; 27];
        source[14..18].copy_from_slice(&0.25_f32.to_ne_bytes());
        source[18..22].copy_from_slice(&(-0.5_f32).to_ne_bytes());
        let attrib = Attrib {
            pointer: source[1..].as_ptr(),
            size: 2,
            stride: 13,
            enabled: true,
        };
        assert_eq!(attrib.check_range(1), Ok(()));
        assert_eq!(unsafe { attrib.fetch(1) }, [0.25, -0.5, 0.0, 1.0]);
    }

    #[test]
    fn readback_clipping_preserves_client_offsets_without_signed_overflow() {
        let clipped = ReadAxis::clip(-3, 10, 4).map(|axis| (axis.start, axis.count, axis.skip));
        assert_eq!(clipped, Some((0, 4, 3)));
        let clipped = ReadAxis::clip(i32::MAX - 2, 6, i32::MAX as u32)
            .map(|axis| (axis.start, axis.count, axis.skip));
        assert_eq!(clipped, Some((i32::MAX - 2, 2, 0)));
        assert!(ReadAxis::clip(i32::MIN, i32::MAX, u32::MAX).is_none());
    }
}
