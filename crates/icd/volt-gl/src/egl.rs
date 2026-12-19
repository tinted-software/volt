//! EGL 1.4 entry points for the default i915 render-node display.

extern crate alloc;

use alloc::sync::Arc;
use core::cell::{Cell, RefCell};
use core::ffi::{CStr, c_char, c_void};
use core::ptr::{from_ref, null, null_mut, without_provenance_mut};
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Mutex, MutexGuard, OnceLock};

use volt_intel_gen9::{Device, MAX_SURFACE_HEIGHT, MAX_SURFACE_WIDTH, Surface};

use crate::gl::{self, Context};

pub(super) type EglBoolean = u32;
pub(super) type EglEnum = u32;
pub(super) type EglInt = i32;
pub(super) type Handle = *mut c_void;

pub(super) const FALSE: EglBoolean = 0;
pub(super) const TRUE: EglBoolean = 1;
const SUCCESS: EglInt = 0x3000;
const NOT_INITIALIZED: EglInt = 0x3001;
const BAD_ACCESS: EglInt = 0x3002;
const BAD_ALLOC: EglInt = 0x3003;
pub(super) const BAD_ATTRIBUTE: EglInt = 0x3004;
const BAD_CONFIG: EglInt = 0x3005;
const BAD_CONTEXT: EglInt = 0x3006;
const BAD_CURRENT_SURFACE: EglInt = 0x3007;
const BAD_DISPLAY: EglInt = 0x3008;
const BAD_MATCH: EglInt = 0x3009;
const BAD_NATIVE_PIXMAP: EglInt = 0x300a;
const BAD_NATIVE_WINDOW: EglInt = 0x300b;
pub(super) const BAD_PARAMETER: EglInt = 0x300c;
const BAD_SURFACE: EglInt = 0x300d;

const BUFFER_SIZE: EglInt = 0x3020;
const ALPHA_SIZE: EglInt = 0x3021;
const BLUE_SIZE: EglInt = 0x3022;
const GREEN_SIZE: EglInt = 0x3023;
const RED_SIZE: EglInt = 0x3024;
const DEPTH_SIZE: EglInt = 0x3025;
const STENCIL_SIZE: EglInt = 0x3026;
const CONFIG_CAVEAT: EglInt = 0x3027;
const CONFIG_ID: EglInt = 0x3028;
const LEVEL: EglInt = 0x3029;
const MAX_PBUFFER_HEIGHT: EglInt = 0x302a;
const MAX_PBUFFER_PIXELS: EglInt = 0x302b;
const MAX_PBUFFER_WIDTH: EglInt = 0x302c;
const NATIVE_RENDERABLE: EglInt = 0x302d;
const NATIVE_VISUAL_ID: EglInt = 0x302e;
const NATIVE_VISUAL_TYPE: EglInt = 0x302f;
const SAMPLES: EglInt = 0x3031;
const SAMPLE_BUFFERS: EglInt = 0x3032;
const SURFACE_TYPE: EglInt = 0x3033;
const TRANSPARENT_TYPE: EglInt = 0x3034;
const TRANSPARENT_BLUE_VALUE: EglInt = 0x3035;
const TRANSPARENT_GREEN_VALUE: EglInt = 0x3036;
const TRANSPARENT_RED_VALUE: EglInt = 0x3037;
pub(super) const NONE: EglInt = 0x3038;
const BIND_TO_TEXTURE_RGB: EglInt = 0x3039;
const BIND_TO_TEXTURE_RGBA: EglInt = 0x303a;
const MIN_SWAP_INTERVAL: EglInt = 0x303b;
const MAX_SWAP_INTERVAL: EglInt = 0x303c;
const LUMINANCE_SIZE: EglInt = 0x303d;
const ALPHA_MASK_SIZE: EglInt = 0x303e;
const COLOR_BUFFER_TYPE: EglInt = 0x303f;
const RENDERABLE_TYPE: EglInt = 0x3040;
const MATCH_NATIVE_PIXMAP: EglInt = 0x3041;
const CONFORMANT: EglInt = 0x3042;

const SLOW_CONFIG: EglInt = 0x3050;
const NON_CONFORMANT_CONFIG: EglInt = 0x3051;
const TRANSPARENT_RGB: EglInt = 0x3052;
const VENDOR: EglInt = 0x3053;
const VERSION: EglInt = 0x3054;
pub(super) const EXTENSIONS: EglInt = 0x3055;
const HEIGHT: EglInt = 0x3056;
const WIDTH: EglInt = 0x3057;
const LARGEST_PBUFFER: EglInt = 0x3058;
const DRAW: EglInt = 0x3059;
const READ: EglInt = 0x305a;
const CORE_NATIVE_ENGINE: EglInt = 0x305b;
const NO_TEXTURE: EglInt = 0x305c;
const TEXTURE_FORMAT: EglInt = 0x3080;
const TEXTURE_TARGET: EglInt = 0x3081;
const MIPMAP_TEXTURE: EglInt = 0x3082;
const MIPMAP_LEVEL: EglInt = 0x3083;
const BACK_BUFFER: EglInt = 0x3084;
const RENDER_BUFFER: EglInt = 0x3086;
const VG_COLORSPACE: EglInt = 0x3087;
const VG_ALPHA_FORMAT: EglInt = 0x3088;
const VG_COLORSPACE_SRGB: EglInt = 0x3089;
const VG_ALPHA_FORMAT_NONPRE: EglInt = 0x308b;
const CLIENT_APIS: EglInt = 0x308d;
const HORIZONTAL_RESOLUTION: EglInt = 0x3090;
const VERTICAL_RESOLUTION: EglInt = 0x3091;
const PIXEL_ASPECT_RATIO: EglInt = 0x3092;
const SWAP_BEHAVIOR: EglInt = 0x3093;
const BUFFER_PRESERVED: EglInt = 0x3094;
const BUFFER_DESTROYED: EglInt = 0x3095;
const RGB_BUFFER: EglInt = 0x308e;
const LUMINANCE_BUFFER: EglInt = 0x308f;
const CONTEXT_CLIENT_TYPE: EglInt = 0x3097;
const CONTEXT_MAJOR_VERSION: EglInt = 0x3098;
const CONTEXT_CLIENT_VERSION: EglInt = CONTEXT_MAJOR_VERSION;
const CONTEXT_MINOR_VERSION: EglInt = 0x30fb;
const CONTEXT_FLAGS: EglInt = 0x30fc;
const CONTEXT_OPENGL_PROFILE_MASK: EglInt = 0x30fd;
const CONTEXT_OPENGL_RESET_NOTIFICATION_STRATEGY: EglInt = 0x31bd;
const CONTEXT_OPENGL_FORWARD_COMPATIBLE_BIT: EglInt = 0x0002;
const CONTEXT_OPENGL_ROBUST_ACCESS_BIT: EglInt = 0x0004;
const CONTEXT_OPENGL_CORE_PROFILE_BIT: EglInt = 0x0001;
const CONTEXT_OPENGL_COMPATIBILITY_PROFILE_BIT: EglInt = 0x0002;
const NO_RESET_NOTIFICATION: EglInt = 0x3038;
const LOSE_CONTEXT_ON_RESET: EglInt = 0x31bf;
const MULTISAMPLE_RESOLVE: EglInt = 0x3099;
const MULTISAMPLE_RESOLVE_DEFAULT: EglInt = 0x309a;
const MULTISAMPLE_RESOLVE_BOX: EglInt = 0x309b;
pub(super) const OPENGL_API: EglEnum = 0x30a2;

const DONT_CARE: EglInt = -1;
const PBUFFER_BIT: EglInt = 0x0001;
const OPENGL_BIT: EglInt = 0x0008;
const CONFIG_NUMBER: EglInt = 1;

macro_rules! egl_try {
    ($result:expr, $failure:expr) => {
        match $result {
            Ok(value) => value,
            Err(error) => return fail(error, $failure),
        }
    };
}

struct SurfaceEntry {
    surface: Arc<Surface>,
    bound: bool,
    swap_behavior: EglInt,
}

impl SurfaceEntry {
    fn bind(&mut self, context: &mut Context) -> Arc<Surface> {
        self.bound = true;
        context.bind_surface(self.surface.width(), self.surface.height());
        Arc::clone(&self.surface)
    }
}

struct Display {
    device: Option<Arc<Device>>,
    config: usize,
    // None in a context slot means the owning thread has the context itself.
    contexts: HashMap<usize, Option<Box<Context>>>,
    surfaces: HashMap<usize, SurfaceEntry>,
    next_handle: usize,
}

impl Display {
    fn new() -> Self {
        Self {
            device: None,
            config: 0,
            contexts: HashMap::new(),
            surfaces: HashMap::new(),
            next_handle: 1,
        }
    }

    fn mint_handle(&mut self) -> Result<usize, EglInt> {
        // Never recycle an opaque ID, including across display initialization.
        let id = self.next_handle;
        self.next_handle = id.checked_add(1).ok_or(BAD_ALLOC)?;
        Ok(id)
    }

    fn validate_config(&self, config: Handle) -> Result<(), EglInt> {
        if config.addr() == self.config {
            Ok(())
        } else {
            Err(BAD_CONFIG)
        }
    }

    fn unbind_surface(&mut self, surface_id: usize) {
        if let Some(surface) = self.surfaces.get_mut(&surface_id) {
            surface.bound = false;
        }
    }
}

struct Binding {
    context_id: usize,
    surface_id: usize,
    context: Box<Context>,
    surface: Arc<Surface>,
    device: Arc<Device>,
}

impl Binding {
    fn release(self, display: &mut Display, next_surface: Option<usize>) {
        if next_surface != Some(self.surface_id) {
            display.unbind_surface(self.surface_id);
        }
        // Missing entries have been destroyed, possibly by eglTerminate.
        if let Some(slot) = display.contexts.get_mut(&self.context_id) {
            *slot = Some(self.context);
        }
    }
}

struct ThreadState {
    api: EglEnum,
    current: Option<Binding>,
}

impl ThreadState {
    fn release_current(&mut self) -> Result<(), EglInt> {
        if let Some(binding) = self.current.take() {
            let mut display = display(display_handle(), false)?;
            binding.release(&mut display, None);
        }
        Ok(())
    }
}

impl Drop for ThreadState {
    fn drop(&mut self) {
        // On poison, release_current drops the binding without touching the registry.
        let _ = self.release_current();
    }
}

static DISPLAY: OnceLock<Mutex<Display>> = OnceLock::new();

thread_local! {
    static THREAD: RefCell<ThreadState> = const {
        RefCell::new(ThreadState { api: NONE as EglEnum, current: None })
    };
    static ERROR: Cell<EglInt> = const { Cell::new(SUCCESS) };
}

/// GL dispatch only touches the calling thread's context, not the EGL registry.
pub(crate) fn with_current<R>(f: impl FnOnce(&mut Context, &Device, &Surface) -> R) -> Option<R> {
    THREAD.with_borrow_mut(|thread| {
        let binding = thread.current.as_mut()?;
        Some(f(&mut binding.context, &binding.device, &binding.surface))
    })
}

pub(super) fn fail<T>(error: EglInt, result: T) -> T {
    ERROR.set(error);
    result
}

fn handle(id: usize) -> Handle {
    // Handles are tokens only; foreign handles are never dereferenced either.
    without_provenance_mut(id)
}

fn display_handle() -> Handle {
    // libEGL keys its display table by the handle alone, across all vendors.
    from_ref(&DISPLAY).cast_mut().cast()
}

fn display(dpy: Handle, require_initialized: bool) -> Result<MutexGuard<'static, Display>, EglInt> {
    if dpy != display_handle() {
        return Err(BAD_DISPLAY);
    }
    let display = DISPLAY
        .get()
        .ok_or(BAD_DISPLAY)?
        .lock()
        .map_err(|_| BAD_ACCESS)?;
    if require_initialized && display.device.is_none() {
        return Err(NOT_INITIALIZED);
    }
    Ok(display)
}

struct Attributes(*const EglInt);

impl Attributes {
    /// `list` must be null or point to readable pairs terminated by `EGL_NONE`.
    unsafe fn new(list: *const EglInt) -> Self {
        Self(list)
    }
}

impl Iterator for Attributes {
    type Item = (EglInt, EglInt);

    fn next(&mut self) -> Option<Self::Item> {
        if self.0.is_null() {
            return None;
        }
        // SAFETY: The EGL caller supplies the sentinel-terminated list.
        unsafe {
            let attribute = self.0.read();
            if attribute == NONE {
                self.0 = null();
                return None;
            }
            let value = self.0.add(1).read();
            self.0 = self.0.add(2);
            Some((attribute, value))
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn eglGetDisplay(native_display: Handle) -> Handle {
    if native_display.is_null() {
        default_display()
    } else {
        null_mut()
    }
}

pub(super) fn default_display() -> Handle {
    DISPLAY.get_or_init(|| Mutex::new(Display::new()));
    display_handle()
}

/// Non-null output pointers must be writable EGLints.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eglInitialize(
    dpy: Handle,
    major: *mut EglInt,
    minor: *mut EglInt,
) -> EglBoolean {
    let mut display = egl_try!(display(dpy, false), FALSE);
    if display.device.is_none() {
        let path = std::env::var_os("VOLT_DRM_DEVICE");
        let path = path
            .as_deref()
            .map(Path::new)
            .unwrap_or_else(|| Path::new("/dev/dri/renderD128"));
        let device = egl_try!(Device::open(path).map_err(|_| NOT_INITIALIZED), FALSE);
        display.config = egl_try!(display.mint_handle(), FALSE);
        display.device = Some(Arc::new(device));
    }
    if !major.is_null() {
        unsafe { major.write(1) };
    }
    if !minor.is_null() {
        unsafe { minor.write(4) };
    }
    TRUE
}

#[unsafe(no_mangle)]
pub extern "C" fn eglTerminate(dpy: Handle) -> EglBoolean {
    let mut display = egl_try!(display(dpy, false), FALSE);
    display.contexts.clear();
    display.surfaces.clear();
    display.device = None;
    TRUE
}

#[unsafe(no_mangle)]
pub extern "C" fn eglBindAPI(api: EglEnum) -> EglBoolean {
    if api != OPENGL_API {
        return fail(BAD_PARAMETER, FALSE);
    }
    THREAD.with_borrow_mut(|thread| thread.api = api);
    TRUE
}

#[unsafe(no_mangle)]
pub extern "C" fn eglQueryAPI() -> EglEnum {
    THREAD.with_borrow(|thread| thread.api)
}

#[unsafe(no_mangle)]
pub extern "C" fn eglGetError() -> EglInt {
    ERROR.replace(SUCCESS)
}

#[unsafe(no_mangle)]
pub extern "C" fn eglQueryString(dpy: Handle, name: EglInt) -> *const c_char {
    query_string(dpy, name)
}

pub(super) fn query_string(dpy: Handle, name: EglInt) -> *const c_char {
    let _display = egl_try!(display(dpy, true), null());
    match name {
        VENDOR => c"Volt".as_ptr(),
        VERSION => c"1.4 Volt".as_ptr(),
        EXTENSIONS => c"EGL_KHR_create_context".as_ptr(),
        CLIENT_APIS => c"OpenGL".as_ptr(),
        _ => fail(BAD_PARAMETER, null()),
    }
}

fn config_attrib(attribute: EglInt) -> Option<EglInt> {
    Some(match attribute {
        CONFIG_ID => CONFIG_NUMBER,
        BUFFER_SIZE => 32,
        RED_SIZE | GREEN_SIZE | BLUE_SIZE | ALPHA_SIZE => 8,
        SURFACE_TYPE => PBUFFER_BIT,
        RENDERABLE_TYPE => OPENGL_BIT,
        COLOR_BUFFER_TYPE => RGB_BUFFER,
        CONFIG_CAVEAT | NATIVE_VISUAL_TYPE | TRANSPARENT_TYPE => NONE,
        MAX_PBUFFER_WIDTH => MAX_SURFACE_WIDTH as EglInt,
        MAX_PBUFFER_HEIGHT => MAX_SURFACE_HEIGHT as EglInt,
        MAX_PBUFFER_PIXELS => (MAX_SURFACE_WIDTH * MAX_SURFACE_HEIGHT) as EglInt,
        DEPTH_SIZE
        | STENCIL_SIZE
        | SAMPLES
        | SAMPLE_BUFFERS
        | LEVEL
        | NATIVE_RENDERABLE
        | NATIVE_VISUAL_ID
        | TRANSPARENT_RED_VALUE
        | TRANSPARENT_GREEN_VALUE
        | TRANSPARENT_BLUE_VALUE
        | BIND_TO_TEXTURE_RGB
        | BIND_TO_TEXTURE_RGBA
        | MIN_SWAP_INTERVAL
        | MAX_SWAP_INTERVAL
        | LUMINANCE_SIZE
        | ALPHA_MASK_SIZE
        | CONFORMANT => 0,
        _ => return None,
    })
}

fn config_filter(attribute: EglInt, value: EglInt) -> Result<bool, EglInt> {
    if attribute == MATCH_NATIVE_PIXMAP {
        return if value == NONE {
            Ok(true)
        } else {
            Err(BAD_NATIVE_PIXMAP)
        };
    }
    let actual = config_attrib(attribute).ok_or(BAD_ATTRIBUTE)?;
    if value == DONT_CARE && attribute != LEVEL {
        return Ok(true);
    }
    let matches = match attribute {
        BUFFER_SIZE | RED_SIZE | GREEN_SIZE | BLUE_SIZE | ALPHA_SIZE | DEPTH_SIZE
        | STENCIL_SIZE | ALPHA_MASK_SIZE | LUMINANCE_SIZE | SAMPLE_BUFFERS | SAMPLES
            if value >= 0 =>
        {
            actual >= value
        }
        SURFACE_TYPE if value & !0x0667 == 0 => value & actual == value,
        RENDERABLE_TYPE | CONFORMANT if value & !0x000f == 0 => value & actual == value,
        BIND_TO_TEXTURE_RGB | BIND_TO_TEXTURE_RGBA | NATIVE_RENDERABLE
            if matches!(value, 0 | 1) =>
        {
            actual == value
        }
        CONFIG_CAVEAT if matches!(value, NONE | SLOW_CONFIG | NON_CONFORMANT_CONFIG) => {
            actual == value
        }
        COLOR_BUFFER_TYPE if matches!(value, RGB_BUFFER | LUMINANCE_BUFFER) => actual == value,
        TRANSPARENT_TYPE if matches!(value, NONE | TRANSPARENT_RGB) => actual == value,
        CONFIG_ID if value > 0 => actual == value,
        LEVEL | MIN_SWAP_INTERVAL | MAX_SWAP_INTERVAL => actual == value,
        // There is no native visual to filter on. Pbuffer limits are query-only.
        MAX_PBUFFER_WIDTH | MAX_PBUFFER_HEIGHT | MAX_PBUFFER_PIXELS | NATIVE_VISUAL_ID
        | NATIVE_VISUAL_TYPE => true,
        TRANSPARENT_RED_VALUE | TRANSPARENT_GREEN_VALUE | TRANSPARENT_BLUE_VALUE
            if (0..=255).contains(&value) =>
        {
            true
        }
        _ => return Err(BAD_ATTRIBUTE),
    };
    Ok(matches)
}

fn config_matches(attributes: impl Iterator<Item = (EglInt, EglInt)>) -> Result<bool, EglInt> {
    // All 1.4 defaults match except for the default window and GLES bits.
    let bit = |attribute| 1_u64 << (attribute - BUFFER_SIZE);
    let mut mismatches = bit(SURFACE_TYPE) | bit(RENDERABLE_TYPE);
    let mut explicit_id = false;
    for (attribute, value) in attributes {
        if config_filter(attribute, value)? {
            mismatches &= !bit(attribute);
        } else {
            mismatches |= bit(attribute);
        }
        if attribute == CONFIG_ID {
            explicit_id = value != DONT_CARE;
        }
    }
    // EGL_CONFIG_ID overrides the other selection criteria.
    Ok((if explicit_id {
        mismatches & bit(CONFIG_ID)
    } else {
        mismatches
    }) == 0)
}

unsafe fn write_configs(
    config: usize,
    configs: *mut Handle,
    size: EglInt,
    count: *mut EglInt,
) -> EglBoolean {
    if count.is_null() || (!configs.is_null() && size < 0) {
        return fail(BAD_PARAMETER, FALSE);
    }
    let available = config != 0;
    let returned = available && (configs.is_null() || size > 0);
    if returned && !configs.is_null() {
        unsafe { configs.write(handle(config)) };
    }
    unsafe { count.write(returned as EglInt) };
    TRUE
}

/// `attributes` must be null or a readable, EGL_NONE-terminated attribute list.
/// `count` and a non-null `configs` array must be writable as documented by EGL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eglChooseConfig(
    dpy: Handle,
    attributes: *const EglInt,
    configs: *mut Handle,
    size: EglInt,
    count: *mut EglInt,
) -> EglBoolean {
    let display = egl_try!(display(dpy, true), FALSE);
    let matches = egl_try!(
        config_matches(unsafe { Attributes::new(attributes) }),
        FALSE
    );
    unsafe {
        write_configs(
            if matches { display.config } else { 0 },
            configs,
            size,
            count,
        )
    }
}

/// `count` and a non-null `configs` array must be writable as documented by EGL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eglGetConfigs(
    dpy: Handle,
    configs: *mut Handle,
    size: EglInt,
    count: *mut EglInt,
) -> EglBoolean {
    let display = egl_try!(display(dpy, true), FALSE);
    unsafe { write_configs(display.config, configs, size, count) }
}

unsafe fn write_attrib(value: *mut EglInt, result: Option<EglInt>) -> EglBoolean {
    if value.is_null() {
        return fail(BAD_PARAMETER, FALSE);
    }
    let result = egl_try!(result.ok_or(BAD_ATTRIBUTE), FALSE);
    unsafe { value.write(result) };
    TRUE
}

/// A non-null `value` must point to a writable EGLint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eglGetConfigAttrib(
    dpy: Handle,
    config: Handle,
    attribute: EglInt,
    value: *mut EglInt,
) -> EglBoolean {
    let display = egl_try!(display(dpy, true), FALSE);
    egl_try!(display.validate_config(config), FALSE);
    unsafe { write_attrib(value, config_attrib(attribute)) }
}

/// `attributes` must be null or a readable, EGL_NONE-terminated attribute list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eglCreateContext(
    dpy: Handle,
    config: Handle,
    share: Handle,
    attributes: *const EglInt,
) -> Handle {
    let api = THREAD.with_borrow(|thread| thread.api);
    unsafe { create_context(dpy, config, share, attributes, api) }
}

/// `attributes` must be null or a readable, EGL_NONE-terminated attribute list.
pub(super) unsafe fn create_context(
    dpy: Handle,
    config: Handle,
    share: Handle,
    attributes: *const EglInt,
    api: EglEnum,
) -> Handle {
    let mut display = egl_try!(display(dpy, true), null_mut());
    egl_try!(display.validate_config(config), null_mut());
    if api != OPENGL_API {
        return fail(BAD_MATCH, null_mut());
    }
    if !share.is_null() {
        let error = if display.contexts.contains_key(&share.addr()) {
            BAD_MATCH
        } else {
            BAD_CONTEXT
        };
        return fail(error, null_mut());
    }
    egl_try!(
        context_matches(unsafe { Attributes::new(attributes) }),
        null_mut()
    );
    let id = egl_try!(display.mint_handle(), null_mut());
    display
        .contexts
        .insert(id, Some(Box::new(Context::new(0, 0))));
    handle(id)
}

#[unsafe(no_mangle)]
pub extern "C" fn eglDestroyContext(dpy: Handle, context: Handle) -> EglBoolean {
    let mut display = egl_try!(display(dpy, true), FALSE);
    if display.contexts.remove(&context.addr()).is_none() {
        return fail(BAD_CONTEXT, FALSE);
    }
    TRUE
}

/// Validates `EGL_KHR_create_context` attributes against the OpenGL implementation.
///
/// Volt exposes a desktop OpenGL 2.0 compatibility-profile subset. Requests for
/// a newer version, a core profile, forward-compatible, or robust-access
/// contexts therefore fail with `EGL_BAD_MATCH`, as that extension requires.
fn context_matches(attributes: impl Iterator<Item = (EglInt, EglInt)>) -> Result<(), EglInt> {
    let (mut major, mut minor) = (1, 0);
    let (mut flags, mut profile, mut reset) = (0, 0, NO_RESET_NOTIFICATION);
    for (attribute, value) in attributes {
        match attribute {
            CONTEXT_MAJOR_VERSION if value > 0 => major = value,
            CONTEXT_MINOR_VERSION if value >= 0 => minor = value,
            CONTEXT_FLAGS if value & !0x7 == 0 => flags = value,
            CONTEXT_OPENGL_PROFILE_MASK if value & !0x3 == 0 => profile = value,
            CONTEXT_OPENGL_RESET_NOTIFICATION_STRATEGY
                if matches!(value, NO_RESET_NOTIFICATION | LOSE_CONTEXT_ON_RESET) =>
            {
                reset = value
            }
            _ => return Err(BAD_ATTRIBUTE),
        }
    }
    if major > 2 || (major, minor) < (1, 0) {
        return Err(BAD_MATCH);
    }
    if profile == CONTEXT_OPENGL_CORE_PROFILE_BIT
        || profile == CONTEXT_OPENGL_CORE_PROFILE_BIT | CONTEXT_OPENGL_COMPATIBILITY_PROFILE_BIT
        || flags & (CONTEXT_OPENGL_FORWARD_COMPATIBLE_BIT | CONTEXT_OPENGL_ROBUST_ACCESS_BIT) != 0
        || reset == LOSE_CONTEXT_ON_RESET
    {
        return Err(BAD_MATCH);
    }
    Ok(())
}

/// `attributes` must be null or a readable, EGL_NONE-terminated attribute list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eglCreatePbufferSurface(
    dpy: Handle,
    config: Handle,
    attributes: *const EglInt,
) -> Handle {
    let mut display = egl_try!(display(dpy, true), null_mut());
    egl_try!(display.validate_config(config), null_mut());
    let (mut width, mut height) = (0, 0);
    for (attribute, value) in unsafe { Attributes::new(attributes) } {
        match attribute {
            WIDTH => width = value,
            HEIGHT => height = value,
            LARGEST_PBUFFER if value == 0 => (),
            VG_COLORSPACE if value == VG_COLORSPACE_SRGB => (),
            VG_ALPHA_FORMAT if value == VG_ALPHA_FORMAT_NONPRE => (),
            _ => return fail(BAD_ATTRIBUTE, null_mut()),
        }
    }
    if width <= 0 || height <= 0 {
        return fail(BAD_PARAMETER, null_mut());
    }
    if width as u32 > MAX_SURFACE_WIDTH || height as u32 > MAX_SURFACE_HEIGHT {
        return fail(BAD_ALLOC, null_mut());
    }
    let device = egl_try!(display.device.as_ref().ok_or(NOT_INITIALIZED), null_mut());
    let surface = egl_try!(
        device
            .create_surface(width as u32, height as u32)
            .map_err(|_| BAD_ALLOC),
        null_mut()
    );
    let id = egl_try!(display.mint_handle(), null_mut());
    display.surfaces.insert(
        id,
        SurfaceEntry {
            surface: Arc::new(surface),
            bound: false,
            swap_behavior: BUFFER_PRESERVED,
        },
    );
    handle(id)
}

#[unsafe(no_mangle)]
pub extern "C" fn eglCreatePbufferFromClientBuffer(
    dpy: Handle,
    _buffer_type: EglEnum,
    _buffer: Handle,
    config: Handle,
    _attributes: *const EglInt,
) -> Handle {
    let display = egl_try!(display(dpy, true), null_mut());
    egl_try!(display.validate_config(config), null_mut());
    // No client buffer type (including OpenVG images) is supported.
    fail(BAD_PARAMETER, null_mut())
}

#[unsafe(no_mangle)]
pub extern "C" fn eglCreateWindowSurface(
    dpy: Handle,
    config: Handle,
    _window: usize,
    _attributes: *const EglInt,
) -> Handle {
    let display = egl_try!(display(dpy, true), null_mut());
    egl_try!(display.validate_config(config), null_mut());
    fail(BAD_NATIVE_WINDOW, null_mut())
}

#[unsafe(no_mangle)]
pub extern "C" fn eglCreatePixmapSurface(
    dpy: Handle,
    config: Handle,
    _pixmap: usize,
    _attributes: *const EglInt,
) -> Handle {
    let display = egl_try!(display(dpy, true), null_mut());
    egl_try!(display.validate_config(config), null_mut());
    fail(BAD_NATIVE_PIXMAP, null_mut())
}

// The platform entry points take EGLAttrib* (core) or EGLint* (EXT). Neither
// list is read because the surfaceless platform has no native surfaces.
#[cfg(feature = "capi")]
pub(super) extern "C" fn create_platform_window_surface(
    dpy: Handle,
    _config: Handle,
    _window: Handle,
    _attributes: *const c_void,
) -> Handle {
    let _display = egl_try!(display(dpy, true), null_mut());
    fail(BAD_NATIVE_WINDOW, null_mut())
}

#[cfg(feature = "capi")]
pub(super) extern "C" fn create_platform_pixmap_surface(
    dpy: Handle,
    _config: Handle,
    _pixmap: Handle,
    _attributes: *const c_void,
) -> Handle {
    let _display = egl_try!(display(dpy, true), null_mut());
    fail(BAD_NATIVE_PIXMAP, null_mut())
}

#[unsafe(no_mangle)]
pub extern "C" fn eglDestroySurface(dpy: Handle, surface: Handle) -> EglBoolean {
    let mut display = egl_try!(display(dpy, true), FALSE);
    if display.surfaces.remove(&surface.addr()).is_none() {
        return fail(BAD_SURFACE, FALSE);
    }
    TRUE
}

fn bind_current(
    display: &mut Display,
    thread: &mut ThreadState,
    draw: Handle,
    read: Handle,
    context: Handle,
) -> Result<(), EglInt> {
    if context.is_null() {
        if !draw.is_null() || !read.is_null() {
            return Err(BAD_MATCH);
        }
        if let Some(binding) = thread.current.take() {
            binding.release(display, None);
        }
        return Ok(());
    }
    let context_id = context.addr();
    let surface_id = draw.addr();
    let slot = display.contexts.get_mut(&context_id).ok_or(BAD_CONTEXT)?;
    // Reject unknown non-null surfaces before checking draw/read compatibility.
    if draw != read && !read.is_null() && !display.surfaces.contains_key(&read.addr()) {
        return Err(BAD_SURFACE);
    }
    if draw.is_null() {
        return Err(BAD_MATCH);
    }
    let surface = display.surfaces.get_mut(&surface_id).ok_or(BAD_SURFACE)?;
    // This ICD has one default framebuffer for a context, shared by draw and read.
    if draw != read {
        return Err(BAD_MATCH);
    }

    let current = thread.current.as_mut();
    if surface.bound && !current.as_ref().is_some_and(|b| b.surface_id == surface_id) {
        return Err(BAD_ACCESS);
    }
    if let Some(binding) = current.filter(|b| b.context_id == context_id) {
        // This thread owns the context; its registry slot is empty.
        if binding.surface_id != surface_id {
            let previous_surface = binding.surface_id;
            binding.surface = surface.bind(&mut binding.context);
            binding.surface_id = surface_id;
            display.unbind_surface(previous_surface);
        }
        return Ok(());
    }

    let device = display.device.as_ref().ok_or(NOT_INITIALIZED)?;
    let mut context = slot.take().ok_or(BAD_ACCESS)?;
    let surface = surface.bind(&mut context);
    if let Some(previous) = thread.current.replace(Binding {
        context_id,
        surface_id,
        context,
        surface,
        device: Arc::clone(device),
    }) {
        previous.release(display, Some(surface_id));
    }
    Ok(())
}

#[unsafe(no_mangle)]
pub extern "C" fn eglMakeCurrent(
    dpy: Handle,
    draw: Handle,
    read: Handle,
    context: Handle,
) -> EglBoolean {
    let require_initialized = !context.is_null() || !draw.is_null() || !read.is_null();
    let mut display = egl_try!(display(dpy, require_initialized), FALSE);
    egl_try!(
        THREAD.with_borrow_mut(|thread| bind_current(&mut display, thread, draw, read, context)),
        FALSE
    );
    TRUE
}

#[unsafe(no_mangle)]
pub extern "C" fn eglGetCurrentContext() -> Handle {
    THREAD.with_borrow(|thread| {
        thread
            .current
            .as_ref()
            .map_or(null_mut(), |b| handle(b.context_id))
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn eglGetCurrentDisplay() -> Handle {
    THREAD.with_borrow(|thread| {
        thread
            .current
            .as_ref()
            .map_or(null_mut(), |_| display_handle())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn eglGetCurrentSurface(which: EglInt) -> Handle {
    if !matches!(which, DRAW | READ) {
        return fail(BAD_PARAMETER, null_mut());
    }
    THREAD.with_borrow(|thread| {
        thread
            .current
            .as_ref()
            .map_or(null_mut(), |b| handle(b.surface_id))
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn eglReleaseThread() -> EglBoolean {
    let result = THREAD.with_borrow_mut(|thread| {
        thread.api = NONE as EglEnum;
        thread.release_current()
    });
    egl_try!(result, FALSE);
    ERROR.set(SUCCESS);
    TRUE
}

/// A non-null `value` must point to a writable EGLint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eglQueryContext(
    dpy: Handle,
    context: Handle,
    attribute: EglInt,
    value: *mut EglInt,
) -> EglBoolean {
    let display = egl_try!(display(dpy, true), FALSE);
    let slot = egl_try!(
        display.contexts.get(&context.addr()).ok_or(BAD_CONTEXT),
        FALSE
    );
    let result = match attribute {
        CONFIG_ID => Some(CONFIG_NUMBER),
        CONTEXT_CLIENT_TYPE => Some(OPENGL_API as EglInt),
        // EGL specifies this attribute's meaning only for GLES contexts.
        CONTEXT_CLIENT_VERSION => Some(1),
        RENDER_BUFFER => Some(if slot.is_none() { BACK_BUFFER } else { NONE }),
        _ => None,
    };
    unsafe { write_attrib(value, result) }
}

/// A non-null `value` must point to a writable EGLint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eglQuerySurface(
    dpy: Handle,
    surface: Handle,
    attribute: EglInt,
    value: *mut EglInt,
) -> EglBoolean {
    let display = egl_try!(display(dpy, true), FALSE);
    let entry = egl_try!(
        display.surfaces.get(&surface.addr()).ok_or(BAD_SURFACE),
        FALSE
    );
    let surface = &entry.surface;
    let result = match attribute {
        CONFIG_ID => Some(CONFIG_NUMBER),
        WIDTH => Some(surface.width() as EglInt),
        HEIGHT => Some(surface.height() as EglInt),
        LARGEST_PBUFFER | MIPMAP_TEXTURE | MIPMAP_LEVEL => Some(0),
        TEXTURE_FORMAT | TEXTURE_TARGET => Some(NO_TEXTURE),
        VG_COLORSPACE => Some(VG_COLORSPACE_SRGB),
        VG_ALPHA_FORMAT => Some(VG_ALPHA_FORMAT_NONPRE),
        RENDER_BUFFER => Some(BACK_BUFFER),
        HORIZONTAL_RESOLUTION | VERTICAL_RESOLUTION | PIXEL_ASPECT_RATIO => Some(-1),
        SWAP_BEHAVIOR => Some(entry.swap_behavior),
        MULTISAMPLE_RESOLVE => Some(MULTISAMPLE_RESOLVE_DEFAULT),
        _ => None,
    };
    unsafe { write_attrib(value, result) }
}

#[unsafe(no_mangle)]
pub extern "C" fn eglSurfaceAttrib(
    dpy: Handle,
    surface: Handle,
    attribute: EglInt,
    value: EglInt,
) -> EglBoolean {
    let mut display = egl_try!(display(dpy, true), FALSE);
    let entry = egl_try!(
        display.surfaces.get_mut(&surface.addr()).ok_or(BAD_SURFACE),
        FALSE
    );
    match (attribute, value) {
        (MIPMAP_LEVEL, _) => fail(BAD_PARAMETER, FALSE), // EGL requires a GLES surface.
        (MULTISAMPLE_RESOLVE, MULTISAMPLE_RESOLVE_BOX) | (SWAP_BEHAVIOR, BUFFER_PRESERVED) => {
            fail(BAD_MATCH, FALSE) // The config advertises neither capability bit.
        }
        (MULTISAMPLE_RESOLVE, MULTISAMPLE_RESOLVE_DEFAULT) => TRUE,
        (SWAP_BEHAVIOR, BUFFER_DESTROYED) => {
            entry.swap_behavior = BUFFER_DESTROYED;
            TRUE
        }
        _ => fail(BAD_ATTRIBUTE, FALSE),
    }
}

fn reject_tex_image(dpy: Handle) -> EglBoolean {
    let _display = egl_try!(display(dpy, true), FALSE);
    // EGL 1.4 requires a surface supporting OpenGL ES for texture binding.
    fail(BAD_SURFACE, FALSE)
}

#[unsafe(no_mangle)]
pub extern "C" fn eglBindTexImage(dpy: Handle, _surface: Handle, _buffer: EglInt) -> EglBoolean {
    reject_tex_image(dpy)
}

#[unsafe(no_mangle)]
pub extern "C" fn eglReleaseTexImage(dpy: Handle, _surface: Handle, _buffer: EglInt) -> EglBoolean {
    reject_tex_image(dpy)
}

fn current_draw_surface(surface: Handle) -> bool {
    THREAD.with_borrow(|thread| {
        thread
            .current
            .as_ref()
            .is_some_and(|b| b.surface_id == surface.addr())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn eglCopyBuffers(dpy: Handle, surface: Handle, _target: usize) -> EglBoolean {
    let display = egl_try!(display(dpy, true), FALSE);
    if !display.surfaces.contains_key(&surface.addr()) || !current_draw_surface(surface) {
        return fail(BAD_SURFACE, FALSE);
    }
    // No native pixmaps exist on this platform.
    fail(BAD_NATIVE_PIXMAP, FALSE)
}

#[unsafe(no_mangle)]
pub extern "C" fn eglSwapBuffers(dpy: Handle, surface: Handle) -> EglBoolean {
    let display = egl_try!(display(dpy, true), FALSE);
    if !display.surfaces.contains_key(&surface.addr()) {
        return fail(BAD_SURFACE, FALSE);
    }
    drop(display);
    // A pbuffer has no window to post to. Complete rendering without changing its contents.
    let result = THREAD.with_borrow(|thread| {
        let binding = thread
            .current
            .as_ref()
            .filter(|b| b.surface_id == surface.addr())
            .ok_or(BAD_SURFACE)?;
        binding
            .device
            .finish(&binding.surface)
            .map_err(|_| BAD_SURFACE)
    });
    egl_try!(result, FALSE);
    TRUE
}

#[unsafe(no_mangle)]
pub extern "C" fn eglSwapInterval(dpy: Handle, _interval: EglInt) -> EglBoolean {
    let display = egl_try!(display(dpy, true), FALSE);
    let result = THREAD.with_borrow(|thread| {
        let binding = thread.current.as_ref().ok_or(BAD_CONTEXT)?;
        if !display.surfaces.contains_key(&binding.surface_id) {
            return Err(BAD_SURFACE);
        }
        Ok(())
    });
    egl_try!(result, FALSE);
    // Both config limits are zero, so every interval clamps to zero.
    TRUE
}

fn wait_current(operation: impl FnOnce(&Binding) -> Result<(), EglInt>) -> EglBoolean {
    let result = THREAD.with_borrow(|thread| {
        let Some(binding) = &thread.current else {
            return Ok(());
        };
        let display = display(display_handle(), false)?;
        if !display.contexts.contains_key(&binding.context_id)
            || !display.surfaces.contains_key(&binding.surface_id)
        {
            return Err(BAD_CURRENT_SURFACE);
        }
        drop(display);
        operation(binding)
    });
    egl_try!(result, FALSE);
    TRUE
}

fn wait_client() -> EglBoolean {
    wait_current(|binding| {
        binding
            .device
            .finish(&binding.surface)
            .map_err(|_| BAD_CURRENT_SURFACE)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn eglWaitClient() -> EglBoolean {
    wait_client()
}

#[unsafe(no_mangle)]
pub extern "C" fn eglWaitGL() -> EglBoolean {
    wait_client()
}

#[unsafe(no_mangle)]
pub extern "C" fn eglWaitNative(engine: EglInt) -> EglBoolean {
    wait_current(|_| {
        if engine != CORE_NATIVE_ENGINE {
            return Err(BAD_PARAMETER);
        }
        // Pbuffers never receive native rendering commands.
        Ok(())
    })
}

/// `name` must be null or a readable NUL-terminated byte string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eglGetProcAddress(name: *const c_char) -> *const c_void {
    if name.is_null() {
        return null();
    }
    proc_address(unsafe { CStr::from_ptr(name) }.to_bytes())
}

pub(super) fn proc_address(name: &[u8]) -> *const c_void {
    macro_rules! lookup_egl {
        ($($entry:ident),+ $(,)?) => {
            $(if name == stringify!($entry).as_bytes() { return $entry as *const c_void; })+
        };
    }
    if name.starts_with(b"egl") {
        lookup_egl!(
            eglGetDisplay,
            eglInitialize,
            eglTerminate,
            eglBindAPI,
            eglQueryAPI,
            eglGetError,
            eglQueryString,
            eglChooseConfig,
            eglGetConfigs,
            eglGetConfigAttrib,
            eglCreateContext,
            eglDestroyContext,
            eglCreatePbufferSurface,
            eglCreatePbufferFromClientBuffer,
            eglCreateWindowSurface,
            eglCreatePixmapSurface,
            eglDestroySurface,
            eglMakeCurrent,
            eglGetCurrentContext,
            eglGetCurrentDisplay,
            eglGetCurrentSurface,
            eglReleaseThread,
            eglQueryContext,
            eglQuerySurface,
            eglSurfaceAttrib,
            eglBindTexImage,
            eglReleaseTexImage,
            eglCopyBuffers,
            eglSwapBuffers,
            eglSwapInterval,
            eglWaitClient,
            eglWaitGL,
            eglWaitNative,
            eglGetProcAddress,
        );
        null()
    } else {
        gl::proc_address(name).unwrap_or(null())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WINDOW_BIT: EglInt = 0x0004;
    const OPENGL_ES_BIT: EglInt = 0x0001;

    #[test]
    fn config_selection_requires_all_requested_bits_and_applies_egl_defaults() {
        assert_eq!(config_matches([].into_iter()), Ok(false));
        let pbuffer = [(SURFACE_TYPE, PBUFFER_BIT), (RENDERABLE_TYPE, OPENGL_BIT)];
        assert_eq!(config_matches(pbuffer.into_iter()), Ok(true));
        assert_eq!(
            config_matches(pbuffer.into_iter().chain([(DEPTH_SIZE, 1)])),
            Ok(false)
        );
        assert_eq!(
            config_matches(pbuffer.into_iter().chain([(ALPHA_SIZE, DONT_CARE)])),
            Ok(true)
        );
        assert_eq!(
            config_matches(
                [
                    (SURFACE_TYPE, PBUFFER_BIT | WINDOW_BIT),
                    (RENDERABLE_TYPE, OPENGL_BIT)
                ]
                .into_iter()
            ),
            Ok(false)
        );
        assert_eq!(
            config_matches(
                [
                    (SURFACE_TYPE, PBUFFER_BIT),
                    (RENDERABLE_TYPE, OPENGL_BIT | OPENGL_ES_BIT)
                ]
                .into_iter()
            ),
            Ok(false)
        );
        assert_eq!(
            config_matches([(CONFIG_ID, CONFIG_NUMBER)].into_iter()),
            Ok(true)
        );
        assert_eq!(
            config_matches(pbuffer.into_iter().chain([(0x5555, 1)])),
            Err(BAD_ATTRIBUTE)
        );
    }

    #[test]
    fn error_and_api_binding_are_thread_local_and_release_resets_them() -> std::thread::Result<()> {
        std::thread::spawn(|| {
            assert_eq!(eglBindAPI(OPENGL_API), TRUE);
            assert!(eglGetCurrentSurface(-1).is_null());
            std::thread::spawn(|| {
                assert_eq!(eglQueryAPI(), NONE as EglEnum);
                assert_eq!(eglGetError(), SUCCESS);
                assert_eq!(eglBindAPI(0x30a0), FALSE);
                assert_eq!(eglGetError(), BAD_PARAMETER);
                assert_eq!(eglGetError(), SUCCESS);
            })
            .join()?;
            assert_eq!(eglQueryAPI(), OPENGL_API);
            assert_eq!(eglGetError(), BAD_PARAMETER);
            assert!(eglGetCurrentSurface(-1).is_null());
            assert_eq!(eglReleaseThread(), TRUE);
            assert_eq!(eglQueryAPI(), NONE as EglEnum);
            assert_eq!(eglGetError(), SUCCESS);
            Ok(())
        })
        .join()?
    }
}
