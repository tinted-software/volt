//! Wayland `wl_shm` Window System Integration (`libwayland-client.so.0` via `libloading`).
//!
//! Presents `B8G8R8A8Unorm` (little-endian `WL_SHM_FORMAT_ARGB8888`) frames to a
//! `wl_egl_window`'s `wl_surface` using double-buffered `memfd_create` shared
//! memory pools on a private `wl_event_queue` so application events are never
//! disturbed.

use alloc::boxed::Box;
use core::ffi::{CStr, c_char, c_int, c_void};
use core::ptr;

const WL_MARSHAL_FLAG_DESTROY: u32 = 1;
const WL_SHM_FORMAT_XRGB8888: u32 = 1;

/// Matches `struct wl_egl_window` from `wayland-egl-backend.h` (version 3).
#[repr(C)]
pub struct WlEglWindow {
    pub version: isize,
    pub width: c_int,
    pub height: c_int,
    pub dx: c_int,
    pub dy: c_int,
    pub attached_width: c_int,
    pub attached_height: c_int,
    pub driver_private: *mut c_void,
    pub resize_callback: Option<unsafe extern "C" fn(*mut WlEglWindow, *mut c_void)>,
    pub destroy_window_callback: Option<unsafe extern "C" fn(*mut c_void)>,
    pub surface: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
union WlArgument {
    i: i32,
    u: u32,
    s: *const c_char,
    o: *mut c_void,
    n: u32,
    h: i32,
    _pad: u64,
}

#[repr(C)]
struct WlRegistryListener {
    global: unsafe extern "C" fn(
        data: *mut c_void,
        registry: *mut c_void,
        name: u32,
        interface: *const c_char,
        version: u32,
    ),
    global_remove: unsafe extern "C" fn(data: *mut c_void, registry: *mut c_void, name: u32),
}

#[repr(C)]
struct WlCallbackListener {
    done: unsafe extern "C" fn(data: *mut c_void, callback: *mut c_void, callback_data: u32),
}

struct WlClientApi {
    _lib: libloading::Library,
    display_create_queue: unsafe extern "C" fn(*mut c_void) -> *mut c_void,
    event_queue_destroy: unsafe extern "C" fn(*mut c_void),
    display_roundtrip_queue: unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int,
    display_dispatch_queue: unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int,
    display_dispatch_queue_pending: unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int,
    display_flush: unsafe extern "C" fn(*mut c_void) -> c_int,
    proxy_create_wrapper: unsafe extern "C" fn(*mut c_void) -> *mut c_void,
    proxy_wrapper_destroy: unsafe extern "C" fn(*mut c_void),
    proxy_set_queue: unsafe extern "C" fn(*mut c_void, *mut c_void),
    proxy_add_listener: unsafe extern "C" fn(*mut c_void, *const c_void, *mut c_void) -> c_int,
    proxy_marshal_array_flags: unsafe extern "C" fn(
        proxy: *mut c_void,
        opcode: u32,
        interface: *const c_void,
        version: u32,
        flags: u32,
        args: *mut WlArgument,
    ) -> *mut c_void,
    proxy_get_version: unsafe extern "C" fn(*mut c_void) -> u32,
    proxy_destroy: unsafe extern "C" fn(*mut c_void),
    registry_interface: *const c_void,
    shm_interface: *const c_void,
    shm_pool_interface: *const c_void,
    buffer_interface: *const c_void,
    callback_interface: *const c_void,
}

impl WlClientApi {
    unsafe fn load() -> Result<Self, &'static str> {
        let lib = unsafe { libloading::Library::new("libwayland-client.so.0") }
            .map_err(|_| "failed to load libwayland-client.so.0")?;
        macro_rules! sym {
            ($name:literal, $ty:ty) => {{
                let s: libloading::Symbol<'_, $ty> =
                    unsafe { lib.get($name) }.map_err(|_| "missing libwayland-client symbol")?;
                *s
            }};
        }
        macro_rules! iface {
            ($name:literal) => {{
                let s: libloading::Symbol<'_, *const c_void> =
                    unsafe { lib.get($name) }.map_err(|_| "missing wayland interface symbol")?;
                unsafe { s.into_raw() }.into_raw() as *const c_void
            }};
        }

        let display_create_queue = sym!(
            b"wl_display_create_queue\0",
            unsafe extern "C" fn(*mut c_void) -> *mut c_void
        );
        let event_queue_destroy = sym!(
            b"wl_event_queue_destroy\0",
            unsafe extern "C" fn(*mut c_void)
        );
        let display_roundtrip_queue = sym!(
            b"wl_display_roundtrip_queue\0",
            unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int
        );
        let display_dispatch_queue = sym!(
            b"wl_display_dispatch_queue\0",
            unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int
        );
        let display_dispatch_queue_pending = sym!(
            b"wl_display_dispatch_queue_pending\0",
            unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int
        );
        let display_flush = sym!(
            b"wl_display_flush\0",
            unsafe extern "C" fn(*mut c_void) -> c_int
        );
        let proxy_create_wrapper = sym!(
            b"wl_proxy_create_wrapper\0",
            unsafe extern "C" fn(*mut c_void) -> *mut c_void
        );
        let proxy_wrapper_destroy = sym!(
            b"wl_proxy_wrapper_destroy\0",
            unsafe extern "C" fn(*mut c_void)
        );
        let proxy_set_queue = sym!(
            b"wl_proxy_set_queue\0",
            unsafe extern "C" fn(*mut c_void, *mut c_void)
        );
        let proxy_add_listener = sym!(
            b"wl_proxy_add_listener\0",
            unsafe extern "C" fn(*mut c_void, *const c_void, *mut c_void) -> c_int
        );
        let proxy_marshal_array_flags = sym!(
            b"wl_proxy_marshal_array_flags\0",
            unsafe extern "C" fn(
                *mut c_void,
                u32,
                *const c_void,
                u32,
                u32,
                *mut WlArgument,
            ) -> *mut c_void
        );
        let proxy_get_version = sym!(
            b"wl_proxy_get_version\0",
            unsafe extern "C" fn(*mut c_void) -> u32
        );
        let proxy_destroy = sym!(b"wl_proxy_destroy\0", unsafe extern "C" fn(*mut c_void));

        let registry_interface = iface!(b"wl_registry_interface\0");
        let shm_interface = iface!(b"wl_shm_interface\0");
        let shm_pool_interface = iface!(b"wl_shm_pool_interface\0");
        let buffer_interface = iface!(b"wl_buffer_interface\0");
        let callback_interface = iface!(b"wl_callback_interface\0");

        Ok(Self {
            _lib: lib,
            display_create_queue,
            event_queue_destroy,
            display_roundtrip_queue,
            display_dispatch_queue,
            display_dispatch_queue_pending,
            display_flush,
            proxy_create_wrapper,
            proxy_wrapper_destroy,
            proxy_set_queue,
            proxy_add_listener,
            proxy_marshal_array_flags,
            proxy_get_version,
            proxy_destroy,
            registry_interface,
            shm_interface,
            shm_pool_interface,
            buffer_interface,
            callback_interface,
        })
    }
}

struct RegistryBindState {
    api: *const WlClientApi,
    shm: *mut c_void,
}

unsafe extern "C" fn on_registry_global(
    data: *mut c_void,
    registry: *mut c_void,
    name: u32,
    interface: *const c_char,
    _version: u32,
) {
    if data.is_null() || interface.is_null() {
        return;
    }
    let state = unsafe { &mut *(data as *mut RegistryBindState) };
    if !state.shm.is_null() {
        return;
    }
    let iface_bytes = unsafe { CStr::from_ptr(interface) }.to_bytes();
    if iface_bytes == b"wl_shm" {
        let api = unsafe { &*state.api };
        let mut args = [
            WlArgument { u: name },
            WlArgument { s: interface },
            WlArgument { u: 1 },
            WlArgument { n: 0 },
        ];
        state.shm = unsafe {
            (api.proxy_marshal_array_flags)(
                registry,
                0, // wl_registry::bind
                api.shm_interface,
                1,
                0,
                args.as_mut_ptr(),
            )
        };
    }
}

unsafe extern "C" fn on_registry_global_remove(
    _data: *mut c_void,
    _registry: *mut c_void,
    _name: u32,
) {
}

static REGISTRY_LISTENER: WlRegistryListener = WlRegistryListener {
    global: on_registry_global,
    global_remove: on_registry_global_remove,
};

unsafe extern "C" fn on_frame_done(data: *mut c_void, _callback: *mut c_void, _callback_data: u32) {
    if !data.is_null() {
        let flag = unsafe { &*(data as *const core::sync::atomic::AtomicBool) };
        flag.store(true, core::sync::atomic::Ordering::Release);
    }
}

static FRAME_LISTENER: WlCallbackListener = WlCallbackListener {
    done: on_frame_done,
};

struct ShmSwapchain {
    map_ptr: *mut u8,
    map_len: usize,
    stride: usize,
    width: u32,
    height: u32,
    pool: *mut c_void,
    buffers: [*mut c_void; 2],
    slot: usize,
}

impl ShmSwapchain {
    unsafe fn create(api: &WlClientApi, shm: *mut c_void, width: u32, height: u32) -> Option<Self> {
        let width = width.max(1);
        let height = height.max(1);
        let stride = (width as usize) * 4;
        let frame_bytes = stride * (height as usize);
        let total_bytes = frame_bytes * 2;

        let fd = unsafe { libc::memfd_create(c"volt-wl-shm".as_ptr(), libc::MFD_CLOEXEC) };
        if fd < 0 {
            return None;
        }
        if unsafe { libc::ftruncate(fd, total_bytes as libc::off_t) } != 0 {
            unsafe { libc::close(fd) };
            return None;
        }
        let mapped = unsafe {
            libc::mmap(
                ptr::null_mut(),
                total_bytes,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };
        if mapped == libc::MAP_FAILED {
            unsafe { libc::close(fd) };
            return None;
        }

        let mut pool_args = [
            WlArgument { n: 0 },
            WlArgument { h: fd },
            WlArgument {
                i: total_bytes as i32,
            },
        ];
        let pool = unsafe {
            (api.proxy_marshal_array_flags)(
                shm,
                0, // wl_shm::create_pool
                api.shm_pool_interface,
                1,
                0,
                pool_args.as_mut_ptr(),
            )
        };
        unsafe { libc::close(fd) };
        if pool.is_null() {
            unsafe { libc::munmap(mapped, total_bytes) };
            return None;
        }

        let mut buffers: [*mut c_void; 2] = [ptr::null_mut(); 2];
        for (idx, slot_buf) in buffers.iter_mut().enumerate() {
            let mut buf_args = [
                WlArgument { n: 0 },
                WlArgument {
                    i: (idx * frame_bytes) as i32,
                },
                WlArgument { i: width as i32 },
                WlArgument { i: height as i32 },
                WlArgument { i: stride as i32 },
                WlArgument {
                    u: WL_SHM_FORMAT_XRGB8888,
                },
            ];
            let buf = unsafe {
                (api.proxy_marshal_array_flags)(
                    pool,
                    0, // wl_shm_pool::create_buffer
                    api.buffer_interface,
                    1,
                    0,
                    buf_args.as_mut_ptr(),
                )
            };
            if buf.is_null() {
                for b in &buffers {
                    if !b.is_null() {
                        unsafe {
                            (api.proxy_marshal_array_flags)(
                                *b,
                                0,
                                ptr::null(),
                                1,
                                WL_MARSHAL_FLAG_DESTROY,
                                ptr::null_mut(),
                            );
                        }
                    }
                }
                unsafe {
                    (api.proxy_marshal_array_flags)(
                        pool,
                        1,
                        ptr::null(),
                        1,
                        WL_MARSHAL_FLAG_DESTROY,
                        ptr::null_mut(),
                    );
                    libc::munmap(mapped, total_bytes);
                }
                return None;
            }
            *slot_buf = buf;
        }

        Some(Self {
            map_ptr: mapped as *mut u8,
            map_len: total_bytes,
            stride,
            width,
            height,
            pool,
            buffers,
            slot: 0,
        })
    }

    unsafe fn destroy(self, api: &WlClientApi) {
        for buf in self.buffers {
            if !buf.is_null() {
                unsafe {
                    (api.proxy_marshal_array_flags)(
                        buf,
                        0, // wl_buffer::destroy
                        ptr::null(),
                        1,
                        WL_MARSHAL_FLAG_DESTROY,
                        ptr::null_mut(),
                    );
                }
            }
        }
        if !self.pool.is_null() {
            unsafe {
                (api.proxy_marshal_array_flags)(
                    self.pool,
                    1, // wl_shm_pool::destroy
                    ptr::null(),
                    1,
                    WL_MARSHAL_FLAG_DESTROY,
                    ptr::null_mut(),
                );
            }
        }
        unsafe { libc::munmap(self.map_ptr as *mut c_void, self.map_len) };
    }
}

/// Double-buffered Wayland `wl_shm` presentation surface for either an EGL
/// `wl_egl_window` or a raw Vulkan `wl_surface`.
pub struct WaylandShmSurface {
    api: Box<WlClientApi>,
    display: *mut c_void,
    queue: *mut c_void,
    registry: *mut c_void,
    shm: *mut c_void,
    surface: *mut c_void,
    egl_window: Option<*mut WlEglWindow>,
    fixed_size: (u32, u32),
    swapchain: Option<ShmSwapchain>,
    frame_cb: *mut c_void,
    frame_done: Box<core::sync::atomic::AtomicBool>,
}

// SAFETY: Managed exclusively under the EGL surface / Vulkan swapchain lock.
unsafe impl Send for WaylandShmSurface {}

impl WaylandShmSurface {
    /// Create a Wayland `wl_shm` surface backed by an EGL `wl_egl_window`.
    ///
    /// # Safety
    /// `display` must be a valid `wl_display *` and `egl_window` must be a valid
    /// `wl_egl_window *` that outlives this surface.
    pub unsafe fn new(
        display: *mut c_void,
        egl_window: *mut WlEglWindow,
    ) -> Result<Self, &'static str> {
        if display.is_null() || egl_window.is_null() {
            return Err("null wl_display or wl_egl_window");
        }
        let win_ref = unsafe { &*egl_window };
        if win_ref.surface.is_null() {
            return Err("wl_egl_window has null wl_surface");
        }
        let width = win_ref.width.max(1) as u32;
        let height = win_ref.height.max(1) as u32;
        unsafe { Self::from_parts(display, win_ref.surface, Some(egl_window), width, height) }
    }

    /// Create a Wayland `wl_shm` surface directly from a `wl_display` and
    /// `wl_surface` (used by Vulkan `VK_KHR_wayland_surface` swapchains).
    ///
    /// # Safety
    /// `display` and `surface` must be valid Wayland proxies that outlive this surface.
    pub unsafe fn from_raw_surface(
        display: *mut c_void,
        surface: *mut c_void,
        width: u32,
        height: u32,
    ) -> Result<Self, &'static str> {
        if display.is_null() || surface.is_null() {
            return Err("null wl_display or wl_surface");
        }
        unsafe { Self::from_parts(display, surface, None, width.max(1), height.max(1)) }
    }

    unsafe fn from_parts(
        display: *mut c_void,
        surface: *mut c_void,
        egl_window: Option<*mut WlEglWindow>,
        width: u32,
        height: u32,
    ) -> Result<Self, &'static str> {
        let api = Box::new(unsafe { WlClientApi::load()? });
        let queue = unsafe { (api.display_create_queue)(display) };
        if queue.is_null() {
            return Err("wl_display_create_queue failed");
        }

        let dpy_wrapper = unsafe { (api.proxy_create_wrapper)(display) };
        if dpy_wrapper.is_null() {
            unsafe { (api.event_queue_destroy)(queue) };
            return Err("wl_proxy_create_wrapper failed");
        }
        unsafe { (api.proxy_set_queue)(dpy_wrapper, queue) };

        let mut get_reg_args = [WlArgument { n: 0 }];
        let registry = unsafe {
            (api.proxy_marshal_array_flags)(
                dpy_wrapper,
                1, // wl_display::get_registry
                api.registry_interface,
                1,
                0,
                get_reg_args.as_mut_ptr(),
            )
        };
        unsafe { (api.proxy_wrapper_destroy)(dpy_wrapper) };
        if registry.is_null() {
            unsafe { (api.event_queue_destroy)(queue) };
            return Err("wl_display_get_registry failed");
        }

        let mut bind_state = RegistryBindState {
            api: &*api as *const WlClientApi,
            shm: ptr::null_mut(),
        };
        unsafe {
            (api.proxy_add_listener)(
                registry,
                &REGISTRY_LISTENER as *const WlRegistryListener as *const c_void,
                &mut bind_state as *mut RegistryBindState as *mut c_void,
            );
            (api.display_roundtrip_queue)(display, queue);
        }

        if bind_state.shm.is_null() {
            unsafe {
                (api.proxy_destroy)(registry);
                (api.event_queue_destroy)(queue);
            }
            return Err("compositor did not advertise wl_shm");
        }

        let swapchain = unsafe { ShmSwapchain::create(&api, bind_state.shm, width, height) };
        if swapchain.is_none() {
            unsafe {
                (api.proxy_destroy)(bind_state.shm);
                (api.proxy_destroy)(registry);
                (api.event_queue_destroy)(queue);
            }
            return Err("failed to create wl_shm swapchain");
        }

        Ok(Self {
            api,
            display,
            queue,
            registry,
            shm: bind_state.shm,
            surface,
            egl_window,
            fixed_size: (width, height),
            swapchain,
            frame_cb: ptr::null_mut(),
            frame_done: Box::new(core::sync::atomic::AtomicBool::new(true)),
        })
    }

    pub fn dimensions(&self) -> (u32, u32) {
        if let Some(egl_window) = self.egl_window {
            let win = unsafe { &*egl_window };
            (win.width.max(1) as u32, win.height.max(1) as u32)
        } else {
            self.fixed_size
        }
    }

    /// Copy `pixels` (BGRA8 / little-endian ARGB8888, row stride `src_pitch`)
    /// into the next `wl_shm` buffer and commit it to the `wl_surface`.
    ///
    /// # Safety
    /// The underlying `wl_display` and `wl_egl_window` must still be valid.
    pub unsafe fn present(&mut self, pixels: &[u8], src_pitch: usize) -> bool {
        // Wait for the previous frame's compositor frame callback (vblank pacing).
        if !self.frame_cb.is_null() {
            while !self.frame_done.load(core::sync::atomic::Ordering::Acquire) {
                let r = unsafe { (self.api.display_dispatch_queue)(self.display, self.queue) };
                if r < 0 {
                    break;
                }
            }
            unsafe { (self.api.proxy_destroy)(self.frame_cb) };
            self.frame_cb = ptr::null_mut();
        } else {
            unsafe { (self.api.display_dispatch_queue_pending)(self.display, self.queue) };
        }

        let (w, h) = self.dimensions();
        let need_recreate = self
            .swapchain
            .as_ref()
            .is_none_or(|sc| sc.width != w || sc.height != h);
        if need_recreate {
            if let Some(old) = self.swapchain.take() {
                unsafe { old.destroy(&self.api) };
            }
            self.swapchain = unsafe { ShmSwapchain::create(&self.api, self.shm, w, h) };
        }
        let Some(sc) = self.swapchain.as_mut() else {
            return false;
        };

        let frame_bytes = sc.stride * (sc.height as usize);
        let dst_base = unsafe { sc.map_ptr.add(sc.slot * frame_bytes) };
        let copy_row = sc.stride.min(src_pitch);
        for row in 0..sc.height as usize {
            let src_off = row * src_pitch;
            if src_off + copy_row > pixels.len() {
                break;
            }
            unsafe {
                ptr::copy_nonoverlapping(
                    pixels.as_ptr().add(src_off),
                    dst_base.add(row * sc.stride),
                    copy_row,
                );
            }
        }

        let (surface, dx, dy) = if let Some(egl_window) = self.egl_window {
            let win = unsafe { &*egl_window };
            (win.surface, win.dx, win.dy)
        } else {
            (self.surface, 0, 0)
        };
        let surf_ver = unsafe { (self.api.proxy_get_version)(surface) }.max(1);
        let buffer = sc.buffers[sc.slot];

        unsafe {
            let mut attach_args = [
                WlArgument { o: buffer },
                WlArgument { i: dx },
                WlArgument { i: dy },
            ];
            (self.api.proxy_marshal_array_flags)(
                surface,
                1, // wl_surface::attach
                ptr::null(),
                surf_ver,
                0,
                attach_args.as_mut_ptr(),
            );

            let mut dmg_args = [
                WlArgument { i: 0 },
                WlArgument { i: 0 },
                WlArgument { i: sc.width as i32 },
                WlArgument {
                    i: sc.height as i32,
                },
            ];
            (self.api.proxy_marshal_array_flags)(
                surface,
                2, // wl_surface::damage
                ptr::null(),
                surf_ver,
                0,
                dmg_args.as_mut_ptr(),
            );

            // Request a compositor frame callback on our private queue before commit.
            let surf_wrapper = (self.api.proxy_create_wrapper)(surface);
            if !surf_wrapper.is_null() {
                (self.api.proxy_set_queue)(surf_wrapper, self.queue);
                let mut frame_args = [WlArgument { n: 0 }];
                let cb = (self.api.proxy_marshal_array_flags)(
                    surf_wrapper,
                    3, // wl_surface::frame
                    self.api.callback_interface,
                    1,
                    0,
                    frame_args.as_mut_ptr(),
                );
                (self.api.proxy_wrapper_destroy)(surf_wrapper);
                if !cb.is_null() {
                    self.frame_done
                        .store(false, core::sync::atomic::Ordering::Release);
                    (self.api.proxy_add_listener)(
                        cb,
                        &FRAME_LISTENER as *const WlCallbackListener as *const c_void,
                        &*self.frame_done as *const core::sync::atomic::AtomicBool as *mut c_void,
                    );
                    self.frame_cb = cb;
                }
            }

            (self.api.proxy_marshal_array_flags)(
                surface,
                6, // wl_surface::commit
                ptr::null(),
                surf_ver,
                0,
                ptr::null_mut(),
            );

            (self.api.display_flush)(self.display);
        }

        if let Some(egl_window) = self.egl_window {
            let win = unsafe { &mut *egl_window };
            win.attached_width = sc.width as c_int;
            win.attached_height = sc.height as c_int;
            win.dx = 0;
            win.dy = 0;
        }
        sc.slot ^= 1;
        true
    }
}

impl Drop for WaylandShmSurface {
    fn drop(&mut self) {
        if let Some(sc) = self.swapchain.take() {
            unsafe { sc.destroy(&self.api) };
        }
        unsafe {
            if !self.frame_cb.is_null() {
                (self.api.proxy_destroy)(self.frame_cb);
            }
            if !self.shm.is_null() {
                (self.api.proxy_destroy)(self.shm);
            }
            if !self.registry.is_null() {
                (self.api.proxy_destroy)(self.registry);
            }
            if !self.queue.is_null() {
                (self.api.event_queue_destroy)(self.queue);
            }
        }
    }
}
