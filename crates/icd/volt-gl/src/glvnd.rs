//! libglvnd EGL vendor ABI (libeglabi.h).

use core::ffi::{CStr, c_char, c_void};
use core::ptr::{null, null_mut};
use core::sync::atomic::{AtomicPtr, Ordering};

use crate::egl::{
    self, BAD_ATTRIBUTE, BAD_PARAMETER, EXTENSIONS, EglBoolean, EglEnum, EglInt, FALSE, Handle,
    NONE, OPENGL_API, TRUE,
};

const ABI_MAJOR: u32 = 0;
const PLATFORM_EXTENSIONS: EglInt = 0;
const PLATFORM_SURFACELESS_MESA: EglEnum = 0x31dd;

type GetProcAddress = unsafe extern "C" fn(*const c_char) -> *const c_void;

// Only the prefix we use. Minor revisions of the ABI can append callbacks.
#[derive(Debug)]
#[repr(C)]
pub(super) struct ApiExports {
    thread_init: unsafe extern "C" fn(),
    get_current_api: unsafe extern "C" fn() -> EglEnum,
}

// libEGL zero-initializes the optional trailing callbacks, which we do not use.
#[derive(Debug)]
#[repr(C)]
pub(super) struct ApiImports {
    get_platform_display: unsafe extern "C" fn(EglEnum, Handle, *const isize) -> Handle,
    get_supports_api: extern "C" fn(EglEnum) -> EglBoolean,
    get_vendor_string: extern "C" fn(EglInt) -> *const c_char,
    get_proc_address: GetProcAddress,
    get_dispatch_address: GetProcAddress,
    set_dispatch_index: extern "C" fn(*const c_char, EglInt),
}

static EXPORTS: AtomicPtr<ApiExports> = AtomicPtr::new(null_mut());

/// For a compatible ABI, the loader provides a valid exports table for the
/// lifetime of the vendor and writable storage for the imports table.
#[unsafe(no_mangle)]
pub(super) unsafe extern "C" fn __egl_Main(
    version: u32,
    exports: *const ApiExports,
    _vendor: Handle,
    imports: *mut ApiImports,
) -> EglBoolean {
    if version >> 16 != ABI_MAJOR {
        return FALSE;
    }
    EXPORTS.store(exports.cast_mut(), Ordering::Release);
    unsafe {
        imports.write(ApiImports {
            get_platform_display,
            get_supports_api,
            get_vendor_string,
            get_proc_address,
            get_dispatch_address,
            set_dispatch_index,
        });
    }
    TRUE
}

unsafe extern "C" fn get_platform_display(
    platform: EglEnum,
    native_display: Handle,
    attributes: *const isize,
) -> Handle {
    const DEFAULT_PLATFORM: EglEnum = NONE as EglEnum;
    match platform {
        DEFAULT_PLATFORM if !native_display.is_null() => return null_mut(),
        DEFAULT_PLATFORM => (),
        PLATFORM_SURFACELESS_MESA if native_display.is_null() => (),
        _ => return egl::fail(BAD_PARAMETER, null_mut()),
    }
    // This platform defines no attributes and accepts either spelling of an empty list.
    if !attributes.is_null() && unsafe { attributes.read() } != NONE as isize {
        return egl::fail(BAD_ATTRIBUTE, null_mut());
    }
    egl::default_display()
}

extern "C" fn get_supports_api(api: EglEnum) -> EglBoolean {
    EglBoolean::from(api == OPENGL_API)
}

extern "C" fn get_vendor_string(name: EglInt) -> *const c_char {
    if name == PLATFORM_EXTENSIONS {
        c"EGL_MESA_platform_surfaceless".as_ptr()
    } else {
        null()
    }
}

unsafe extern "C" fn get_proc_address(name: *const c_char) -> *const c_void {
    if name.is_null() {
        return null();
    }
    let name = unsafe { CStr::from_ptr(name) }.to_bytes();
    // The dispatch table needs Volt's implementation addresses, not libEGL or
    // libOpenGL's public stubs. The cargo-c link binds exported functions locally.
    match name {
        b"eglBindAPI" => null(), // libEGL owns the API binding for this path.
        b"eglCreateContext" => create_context as *const c_void,
        b"eglQueryString" => query_string as *const c_void,
        b"eglCreatePlatformWindowSurface" | b"eglCreatePlatformWindowSurfaceEXT" => {
            egl::create_platform_window_surface as *const c_void
        }
        b"eglCreatePlatformPixmapSurface" | b"eglCreatePlatformPixmapSurfaceEXT" => {
            egl::create_platform_pixmap_surface as *const c_void
        }
        _ => egl::proc_address(name),
    }
}

extern "C" fn get_dispatch_address(_name: *const c_char) -> *const c_void {
    // The surfaceless client extension uses libEGL's existing platform entry points.
    null()
}

extern "C" fn set_dispatch_index(_name: *const c_char, _index: EglInt) {
    // There are no vendor-provided EGL display extension dispatch functions.
}

extern "C" fn query_string(dpy: Handle, name: EglInt) -> *const c_char {
    if dpy.is_null() && name == EXTENSIONS {
        c"EGL_EXT_platform_base".as_ptr()
    } else {
        egl::query_string(dpy, name)
    }
}

unsafe extern "C" fn create_context(
    dpy: Handle,
    config: Handle,
    share: Handle,
    attributes: *const EglInt,
) -> Handle {
    // libEGL can bind GLES when a different vendor supports it. Context creation
    // must check the actual current API, not a previously accepted binding.
    let exports = EXPORTS.load(Ordering::Acquire);
    let api = unsafe { ((*exports).get_current_api)() };
    unsafe { egl::create_context(dpy, config, share, attributes, api) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incompatible_major_does_not_access_loader_tables() {
        assert_eq!(
            unsafe { __egl_Main(1 << 16, null(), null_mut(), null_mut()) },
            FALSE
        );
    }

    #[test]
    fn surfaceless_display_accepts_only_default_native_display_and_no_attributes() {
        let native = core::ptr::dangling_mut();
        let attributes = [0x5555, 1, NONE as isize];
        let invalid_platform = unsafe { get_platform_display(0, null_mut(), null()) };
        assert!(invalid_platform.is_null());
        assert_eq!(egl::eglGetError(), BAD_PARAMETER);

        let invalid_native =
            unsafe { get_platform_display(PLATFORM_SURFACELESS_MESA, native, null()) };
        assert!(invalid_native.is_null());
        assert_eq!(egl::eglGetError(), BAD_PARAMETER);

        let invalid_attributes = unsafe {
            get_platform_display(PLATFORM_SURFACELESS_MESA, null_mut(), attributes.as_ptr())
        };
        assert!(invalid_attributes.is_null());
        assert_eq!(egl::eglGetError(), BAD_ATTRIBUTE);

        let default = unsafe { get_platform_display(NONE as EglEnum, null_mut(), null()) };
        let surfaceless =
            unsafe { get_platform_display(PLATFORM_SURFACELESS_MESA, null_mut(), &attributes[2]) };
        assert!(!surfaceless.is_null());
        assert_eq!(surfaceless, default);
    }
}
