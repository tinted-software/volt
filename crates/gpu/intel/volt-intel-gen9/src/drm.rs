use alloc::sync::Arc;
use core::ffi::{c_char, c_int};
use core::ptr;
use std::fs::{File, OpenOptions};
use std::io;
use std::os::fd::AsRawFd;
use std::path::Path;

#[derive(Debug)]
pub(crate) struct Device {
    file: Arc<File>,
    pci_device_id: u16,
}

#[derive(Debug)]
pub(crate) struct Buffer(Arc<GemObject>);

#[derive(Debug)]
struct GemObject {
    file: Arc<File>,
    handle: u32,
    size: u64,
}

pub(crate) struct ExecObject<'a> {
    pub buffer: &'a Buffer,
    pub relocations: &'a [Relocation],
    pub write: bool,
}

#[derive(Debug)]
pub(crate) struct Relocation {
    entry: RelocationEntry,
    // Hold on to the target, even if its Buffer is dropped. GEM handles are
    // per-file and may be reused, so the number alone does not identify it.
    target: Arc<GemObject>,
}

impl Relocation {
    pub(crate) fn new(
        target: &Buffer,
        offset: u64,
        delta: u32,
        read_domains: u32,
        write_domain: u32,
    ) -> Self {
        Self {
            entry: RelocationEntry {
                target_handle: target.0.handle,
                delta,
                offset,
                presumed_offset: u64::MAX,
                read_domains,
                write_domain,
            },
            target: Arc::clone(&target.0),
        }
    }
}

impl Device {
    pub(crate) fn open(path: &Path) -> io::Result<Self> {
        let file = OpenOptions::new().read(true).write(true).open(path)?;
        let mut name = [0_u8; 4];
        let mut version = DrmVersion {
            major: 0,
            minor: 0,
            patchlevel: 0,
            name_len: name.len(),
            name: name.as_mut_ptr().cast(),
            date_len: 0,
            date: ptr::null_mut(),
            desc_len: 0,
            desc: ptr::null_mut(),
        };
        // SAFETY: The version request has the native DRM layout and `name`
        // is writable for the supplied length; no date or description is requested.
        unsafe { drm_ioctl(&file, DRM_IOCTL_VERSION, &mut version)? };
        if version.name_len != name.len() || &name != b"i915" {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "not an i915 DRM device",
            ));
        }

        let mut id = 0;
        let mut getparam = GetParam {
            param: I915_PARAM_CHIPSET_ID,
            value: &mut id,
        };
        // SAFETY: `getparam` has the native i915 layout and points to a writable int.
        unsafe { drm_ioctl(&file, I915_IOCTL_GETPARAM, &mut getparam)? };
        let pci_device_id = u16::try_from(id)
            .ok()
            .filter(|id| GEN9_PCI_IDS.contains(id))
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::Unsupported,
                    format!("i915 device {id:#06x} is not Intel Gen9"),
                )
            })?;
        Ok(Self {
            file: Arc::new(file),
            pci_device_id,
        })
    }

    pub(crate) fn pci_device_id(&self) -> u16 {
        self.pci_device_id
    }

    pub(crate) fn alloc(&self, size: u64) -> io::Result<Buffer> {
        let mut create = GemCreate {
            size,
            handle: 0,
            pad: 0,
        };
        // SAFETY: `create` has the GEM create layout and no indirect pointers.
        unsafe { drm_ioctl(&self.file, I915_IOCTL_GEM_CREATE, &mut create)? };
        Ok(Buffer(Arc::new(GemObject {
            file: Arc::clone(&self.file),
            handle: create.handle,
            size,
        })))
    }

    pub(crate) fn submit(
        &self,
        objects: &[ExecObject<'_>],
        batch_len: u32,
        ring: u64,
    ) -> io::Result<()> {
        if !matches!(ring, I915_EXEC_RENDER | I915_EXEC_BLT) {
            return Err(invalid_input("unsupported i915 execution ring"));
        }
        if objects.is_empty() {
            return Err(invalid_input("missing i915 batch object"));
        }
        let buffer_count = u32::try_from(objects.len())
            .map_err(|_| invalid_input("too many i915 execution objects"))?;
        let relocation_count = objects.iter().try_fold(0_usize, |count, object| {
            if !Arc::ptr_eq(&self.file, &object.buffer.0.file)
                || object
                    .relocations
                    .iter()
                    .any(|reloc| !Arc::ptr_eq(&self.file, &reloc.target.file))
            {
                return Err(invalid_input(
                    "i915 execution object or relocation target belongs to a different DRM file",
                ));
            }
            count
                .checked_add(object.relocations.len())
                .ok_or_else(|| invalid_input("too many i915 relocations"))
        })?;

        // i915 writes presumed offsets back through each relocation pointer.
        // Give it private, mutable storage rather than the caller's slices;
        // each call starts with invalid presumed offsets, including resubmits.
        let mut relocations = Vec::with_capacity(relocation_count);
        relocations.extend(
            objects
                .iter()
                .flat_map(|object| object.relocations.iter().map(|reloc| reloc.entry)),
        );
        let mut next_relocation = relocations.as_mut_ptr();
        let mut entries = Vec::with_capacity(objects.len());
        for object in objects {
            let relocation_count = u32::try_from(object.relocations.len())
                .map_err(|_| invalid_input("too many relocations for an i915 execution object"))?;
            entries.push(ExecEntry {
                handle: object.buffer.0.handle,
                relocation_count,
                relocs_ptr: if relocation_count == 0 {
                    0
                } else {
                    user_ptr(next_relocation)
                },
                flags: if object.write { EXEC_OBJECT_WRITE } else { 0 },
                ..ExecEntry::default()
            });
            next_relocation = next_relocation.wrapping_add(relocation_count as usize);
        }

        let mut exec = ExecBuffer {
            buffers_ptr: user_ptr(entries.as_mut_ptr()),
            buffer_count,
            batch_len,
            flags: ring,
            ..ExecBuffer::default()
        };
        // SAFETY: `exec`, `entries`, and `relocations` match the i915 layouts.
        // Each indirect pointer refers to a live, mutable array of the given
        // length for the duration of the ioctl. Without I915_EXEC_BATCH_FIRST,
        // i915 uses the last entry as the batch and checks all relocation handles.
        unsafe { drm_ioctl(&self.file, I915_IOCTL_GEM_EXECBUFFER2, &mut exec) }
    }
}

impl Buffer {
    pub(crate) fn write(&self, offset: u64, data: &[u8]) -> io::Result<()> {
        let mut transfer = self.transfer(offset, data.len(), user_ptr(data.as_ptr()))?;
        // SAFETY: `transfer` has the GEM pwrite layout and i915 only reads
        // `data`. The kernel handles GPU waits and CPU cache coherency.
        unsafe { drm_ioctl(&self.0.file, I915_IOCTL_GEM_PWRITE, &mut transfer) }
    }

    pub(crate) fn read(&self, offset: u64, data: &mut [u8]) -> io::Result<()> {
        let mut transfer = self.transfer(offset, data.len(), user_ptr(data.as_mut_ptr()))?;
        // SAFETY: `transfer` has the GEM pread layout and `data` is writable
        // for the supplied length. i915 waits for GPU writers before copying.
        unsafe { drm_ioctl(&self.0.file, I915_IOCTL_GEM_PREAD, &mut transfer) }
    }

    pub(crate) fn wait(&self) -> io::Result<()> {
        let mut wait = GemWait {
            handle: self.0.handle,
            flags: 0,
            timeout_ns: -1,
        };
        // SAFETY: `wait` has the GEM wait layout and no indirect pointers.
        unsafe { drm_ioctl(&self.0.file, I915_IOCTL_GEM_WAIT, &mut wait) }
    }

    fn transfer(&self, offset: u64, len: usize, data_ptr: u64) -> io::Result<GemTransfer> {
        let size = len as u64;
        if offset > self.0.size || size > self.0.size - offset {
            return Err(invalid_input("GEM transfer exceeds buffer size"));
        }
        Ok(GemTransfer {
            handle: self.0.handle,
            pad: 0,
            offset,
            size,
            data_ptr,
        })
    }
}

impl Drop for GemObject {
    fn drop(&mut self) {
        let mut close = GemClose {
            handle: self.handle,
            pad: 0,
        };
        // SAFETY: `close` has the GEM close layout and no indirect pointers.
        let _ = unsafe { drm_ioctl(&self.file, DRM_IOCTL_GEM_CLOSE, &mut close) };
    }
}

fn invalid_input(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

fn user_ptr<T>(ptr: *const T) -> u64 {
    ptr as usize as u64
}

// From drm/intel/pciids.h: the families marked graphics version 9 by i915.
const GEN9_PCI_IDS: &[u16] = &[
    // Skylake
    0x1902, 0x1906, 0x190a, 0x190b, 0x190e, 0x1912, 0x1913, 0x1915, 0x1916, 0x1917, 0x191a, 0x191b,
    0x191d, 0x191e, 0x1921, 0x1923, 0x1926, 0x1927, 0x192a, 0x192b, 0x192d, 0x1932, 0x193a, 0x193b,
    0x193d, // Broxton (Apollo Lake), Gemini Lake
    0x0a84, 0x1a84, 0x1a85, 0x5a84, 0x5a85, 0x3184, 0x3185,
    // Kaby Lake, Amber Lake (KBL)
    0x5902, 0x5906, 0x5908, 0x590a, 0x590b, 0x590e, 0x5912, 0x5913, 0x5915, 0x5916, 0x5917, 0x591a,
    0x591b, 0x591c, 0x591d, 0x591e, 0x5921, 0x5923, 0x5926, 0x5927, 0x593b, 0x87c0,
    // Coffee Lake, Whiskey Lake, Amber Lake (CFL)
    0x3e90, 0x3e91, 0x3e92, 0x3e93, 0x3e94, 0x3e96, 0x3e98, 0x3e99, 0x3e9a, 0x3e9b, 0x3e9c, 0x3ea0,
    0x3ea1, 0x3ea2, 0x3ea3, 0x3ea4, 0x3ea5, 0x3ea6, 0x3ea7, 0x3ea8, 0x3ea9, 0x87ca,
    // Comet Lake
    0x9b21, 0x9b41, 0x9ba2, 0x9ba4, 0x9ba5, 0x9ba8, 0x9baa, 0x9bac, 0x9bc2, 0x9bc4, 0x9bc5, 0x9bc6,
    0x9bc8, 0x9bca, 0x9bcc, 0x9be6, 0x9bf6,
];

// Wire layouts and request numbers from Linux uapi/drm/{drm,i915_drm}.h.
#[repr(C)]
struct DrmVersion {
    major: c_int,
    minor: c_int,
    patchlevel: c_int,
    name_len: usize,
    name: *mut c_char,
    date_len: usize,
    date: *mut c_char,
    desc_len: usize,
    desc: *mut c_char,
}

#[repr(C)]
struct GetParam {
    param: c_int,
    value: *mut c_int,
}

#[repr(C)]
struct GemCreate {
    size: u64,
    handle: u32,
    pad: u32,
}

#[repr(C)]
struct GemClose {
    handle: u32,
    pad: u32,
}

#[repr(C)]
struct GemTransfer {
    handle: u32,
    pad: u32,
    offset: u64,
    size: u64,
    data_ptr: u64,
}

#[repr(C)]
struct GemWait {
    handle: u32,
    flags: u32,
    timeout_ns: i64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct RelocationEntry {
    target_handle: u32,
    delta: u32,
    offset: u64,
    presumed_offset: u64,
    read_domains: u32,
    write_domain: u32,
}

#[repr(C)]
#[derive(Default)]
struct ExecEntry {
    handle: u32,
    relocation_count: u32,
    relocs_ptr: u64,
    alignment: u64,
    offset: u64,
    flags: u64,
    reserved: [u64; 2],
}

#[repr(C)]
#[derive(Default)]
struct ExecBuffer {
    buffers_ptr: u64,
    buffer_count: u32,
    batch_start_offset: u32,
    batch_len: u32,
    dr1: u32,
    dr4: u32,
    num_cliprects: u32,
    cliprects_ptr: u64,
    flags: u64,
    context_id: u64,
    reserved: u64,
}

const _: () = {
    assert!(
        size_of::<DrmVersion>()
            == if cfg!(target_pointer_width = "64") {
                64
            } else {
                36
            }
    );
    assert!(size_of::<GetParam>() == 2 * size_of::<usize>());
    assert!(size_of::<GemCreate>() == 16);
    assert!(size_of::<GemClose>() == 8);
    assert!(size_of::<GemTransfer>() == 32);
    assert!(size_of::<GemWait>() == 16);
    assert!(size_of::<RelocationEntry>() == 32);
    assert!(size_of::<ExecEntry>() == 56);
    assert!(size_of::<ExecBuffer>() == 64);
};

const I915_PARAM_CHIPSET_ID: c_int = 4;
const EXEC_OBJECT_WRITE: u64 = 1 << 2;
const I915_EXEC_RENDER: u64 = 1;
const I915_EXEC_BLT: u64 = 3;

const DRM_COMMAND_BASE: u32 = 0x40;
const IOC_WRITE: u32 = 1;
const IOC_READ_WRITE: u32 = IOC_WRITE | 2;
const DRM_IOCTL_VERSION: IoctlRequest = request::<DrmVersion>(IOC_READ_WRITE, 0x00);
const DRM_IOCTL_GEM_CLOSE: IoctlRequest = request::<GemClose>(IOC_WRITE, 0x09);
const I915_IOCTL_GETPARAM: IoctlRequest =
    request::<GetParam>(IOC_READ_WRITE, DRM_COMMAND_BASE + 0x06);
const I915_IOCTL_GEM_CREATE: IoctlRequest =
    request::<GemCreate>(IOC_READ_WRITE, DRM_COMMAND_BASE + 0x1b);
const I915_IOCTL_GEM_PREAD: IoctlRequest =
    request::<GemTransfer>(IOC_WRITE, DRM_COMMAND_BASE + 0x1c);
const I915_IOCTL_GEM_PWRITE: IoctlRequest =
    request::<GemTransfer>(IOC_WRITE, DRM_COMMAND_BASE + 0x1d);
const I915_IOCTL_GEM_EXECBUFFER2: IoctlRequest =
    request::<ExecBuffer>(IOC_WRITE, DRM_COMMAND_BASE + 0x29);
const I915_IOCTL_GEM_WAIT: IoctlRequest =
    request::<GemWait>(IOC_READ_WRITE, DRM_COMMAND_BASE + 0x2c);

// Linux x86/x86_64 _IOC: 8 request bits, 8 type bits, 14 size bits, 2 direction bits.
const fn request<T>(direction: u32, number: u32) -> IoctlRequest {
    ((direction << 30) | ((size_of::<T>() as u32) << 16) | ((b'd' as u32) << 8) | number)
        as IoctlRequest
}

#[cfg(not(target_env = "musl"))]
type IoctlRequest = core::ffi::c_ulong;
#[cfg(target_env = "musl")]
type IoctlRequest = c_int;

unsafe extern "C" {
    fn ioctl(fd: c_int, request: IoctlRequest, ...) -> c_int;
}

// SAFETY: `arg` and any pointers it contains must meet the request's ABI.
unsafe fn drm_ioctl<T>(file: &File, request: IoctlRequest, arg: &mut T) -> io::Result<()> {
    loop {
        // SAFETY: The caller supplies a valid ioctl argument and `file` retains the fd.
        if unsafe { ioctl(file.as_raw_fd(), request, ptr::from_mut(arg)) } >= 0 {
            return Ok(());
        }
        let error = io::Error::last_os_error();
        if error.kind() != io::ErrorKind::Interrupted {
            return Err(error);
        }
    }
}
