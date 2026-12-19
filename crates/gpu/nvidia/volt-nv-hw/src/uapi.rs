//! Versioned `/dev/volt_nv` kernel<->userspace ABI (`#![no_std]`, zero deps).
//!
//! Shared by the Linux KMD (`volt-nv-linux` / `volt_nv_shim.c`) and userspace UMD
//! (`volt-nv-umd`, `volt-cli`). All structures are `#[repr(C)]` and must stay
//! layout-identical to their C counterparts in `kbuild/volt_nv_shim.c`.
//!
//! # Design
//! The ABI is deliberately shallow and extensible: a device query, live telemetry,
//! memory allocation with `mmap`, and a synchronous Copy Engine copy. Channel
//! submission for rendering/compute builds on the same fd later (versioned by
//! [`VOLT_NV_UAPI_MAJOR`] / [`VOLT_NV_UAPI_MINOR`]).

/// UAPI major version: bumped on incompatible changes.
pub const VOLT_NV_UAPI_MAJOR: u16 = 1;
/// UAPI minor version: bumped on backwards-compatible additions.
pub const VOLT_NV_UAPI_MINOR: u16 = 1;

/// ioctl type magic (`'V'`).
pub const VOLT_NV_IOCTL_TYPE: u32 = 0x56;

const IOC_NRBITS: u32 = 8;
const IOC_TYPEBITS: u32 = 8;
const IOC_SIZEBITS: u32 = 14;
const IOC_DIRBITS: u32 = 2;
const _: () = assert!(IOC_NRBITS + IOC_TYPEBITS + IOC_SIZEBITS + IOC_DIRBITS == 32);
const IOC_NRSHIFT: u32 = 0;

const IOC_TYPESHIFT: u32 = IOC_NRSHIFT + IOC_NRBITS;
const IOC_SIZESHIFT: u32 = IOC_TYPESHIFT + IOC_TYPEBITS;
const IOC_DIRSHIFT: u32 = IOC_SIZESHIFT + IOC_SIZEBITS;
const IOC_NONE: u32 = 0;
const IOC_WRITE: u32 = 1;
const IOC_READ: u32 = 2;

/// Linux `_IOC(dir, type, nr, size)`.
pub const fn ioc(dir: u32, ty: u32, nr: u32, size: u32) -> u32 {
    (dir << IOC_DIRSHIFT) | (ty << IOC_TYPESHIFT) | (nr << IOC_NRSHIFT) | (size << IOC_SIZESHIFT)
}

/// Linux `_IOW(type, nr, size)`.
pub const fn ioctl_iow(ty: u32, nr: u32, size: u32) -> u32 {
    ioc(IOC_WRITE, ty, nr, size)
}

/// Linux `_IOR(type, nr, size)`.
pub const fn ioctl_ior(ty: u32, nr: u32, size: u32) -> u32 {
    ioc(IOC_READ, ty, nr, size)
}

/// Linux `_IOWR(type, nr, size)`.
pub const fn ioctl_iowr(ty: u32, nr: u32, size: u32) -> u32 {
    ioc(IOC_WRITE | IOC_READ, ty, nr, size)
}

/// Linux `_IO(type, nr)`.
pub const fn ioctl_io(ty: u32, nr: u32) -> u32 {
    ioc(IOC_NONE, ty, nr, 0)
}

/// `QueryDevice` ioctl number.
pub const VOLT_NV_IOCTL_QUERY_DEVICE: u32 = ioctl_iowr(VOLT_NV_IOCTL_TYPE, 0, 160);
/// `Telemetry` ioctl number.
pub const VOLT_NV_IOCTL_TELEMETRY: u32 = ioctl_iowr(VOLT_NV_IOCTL_TYPE, 1, 64);
/// `MemAlloc` ioctl number.
pub const VOLT_NV_IOCTL_MEM_ALLOC: u32 = ioctl_iowr(VOLT_NV_IOCTL_TYPE, 2, 72);
/// `MemFree` ioctl number.
pub const VOLT_NV_IOCTL_MEM_FREE: u32 = ioctl_iow(VOLT_NV_IOCTL_TYPE, 3, 8);
/// `CeCopy` ioctl number.
pub const VOLT_NV_IOCTL_CE_COPY: u32 = ioctl_iowr(VOLT_NV_IOCTL_TYPE, 4, 40);
/// `VmBind` ioctl number (UAPI v1.1).
pub const VOLT_NV_IOCTL_VM_BIND: u32 = ioctl_iowr(VOLT_NV_IOCTL_TYPE, 5, 48);
/// `ChannelCreate` ioctl number (UAPI v1.1).
pub const VOLT_NV_IOCTL_CHANNEL_CREATE: u32 = ioctl_iowr(VOLT_NV_IOCTL_TYPE, 6, 48);
/// `ChannelDestroy` ioctl number (UAPI v1.1).
pub const VOLT_NV_IOCTL_CHANNEL_DESTROY: u32 = ioctl_iow(VOLT_NV_IOCTL_TYPE, 7, 8);
/// `Submit` ioctl number (UAPI v1.1).
pub const VOLT_NV_IOCTL_SUBMIT: u32 = ioctl_iowr(VOLT_NV_IOCTL_TYPE, 8, 56);
/// `Wait` ioctl number (UAPI v1.1).
pub const VOLT_NV_IOCTL_WAIT: u32 = ioctl_iowr(VOLT_NV_IOCTL_TYPE, 9, 32);

/// Safe 40-bit userspace GPU virtual address range for [`VmBind`]
/// (disjoint from GSP-RM split-VAS `[0x1_0000_0000..0x1_2000_0000)` and kernel internal
/// channel VAs `[0x8_0000_0000..0x9_0000_0000)`).
pub const VOLT_USER_VA_MIN: u64 = 0x0000_0010_0000_0000;
pub const VOLT_USER_VA_MAX: u64 = 0x0000_00FF_FFFF_F000;

/// Answers the device's identity and supported UAPI version (`VOLT_NV_IOCTL_QUERY_DEVICE`).
///
/// On input, `uapi_major` / `uapi_minor` are the version userspace speaks; on output
/// they are the version the kernel implements ([`VOLT_NV_UAPI_MAJOR`] /
/// [`VOLT_NV_UAPI_MINOR`]). `gpu_name` is NUL-terminated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct QueryDevice {
    pub uapi_major: u16,
    pub uapi_minor: u16,
    pub pci_vendor_id: u16,
    pub pci_device_id: u16,
    pub pci_sub_vendor_id: u16,
    pub pci_sub_device_id: u16,
    pub pci_revision: u8,
    pub arch_id: u8,
    pub impl_id: u8,
    /// 1 once GSP-RM answered `GSP_INIT`.
    pub gsp_ready: u8,
    pub vram_bytes: u64,
    pub bar0_bytes: u64,
    pub bar1_bytes: u64,
    /// GSP-RM firmware version, packed BCD (`0x0620_7010` = 620.70.10), 0 if unknown.
    pub gsp_rm_version: u32,
    pub gpu_name: [u8; 64],
    /// Largest usable unprotected FB heap from GSP static info.
    pub fb_heap_base: u64,
    pub fb_heap_limit: u64,
    pub _reserved: [u64; 4],
}

const _: () = assert!(core::mem::size_of::<QueryDevice>() == 160);

impl Default for QueryDevice {
    fn default() -> Self {
        Self {
            uapi_major: 0,
            uapi_minor: 0,
            pci_vendor_id: 0,
            pci_device_id: 0,
            pci_sub_vendor_id: 0,
            pci_sub_device_id: 0,
            pci_revision: 0,
            arch_id: 0,
            impl_id: 0,
            gsp_ready: 0,
            vram_bytes: 0,
            bar0_bytes: 0,
            bar1_bytes: 0,
            gsp_rm_version: 0,
            gpu_name: [0; 64],
            fb_heap_base: 0,
            fb_heap_limit: 0,
            _reserved: [0; 4],
        }
    }
}

/// `Telemetry::valid_mask` bits.
pub const TELEM_VALID_PSTATE: u32 = 1 << 0;
pub const TELEM_VALID_TEMP: u32 = 1 << 1;
pub const TELEM_VALID_GPC_CLK: u32 = 1 << 2;
pub const TELEM_VALID_MEM_CLK: u32 = 1 << 3;
pub const TELEM_VALID_GPU_UTIL: u32 = 1 << 4;
pub const TELEM_VALID_MEM_UTIL: u32 = 1 << 5;
pub const TELEM_VALID_POWER: u32 = 1 << 6;
pub const TELEM_VALID_VOLTAGE: u32 = 1 << 7;

/// Live GPU telemetry sampled through GSP-RM (`VOLT_NV_IOCTL_TELEMETRY`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct Telemetry {
    pub valid_mask: u32,
    pub pstate: u32,
    pub temp_millic: i32,
    pub gpc_mhz: u32,
    pub mem_mhz: u32,
    pub gpu_util_pct: u32,
    pub mem_util_pct: u32,
    pub power_mw: u32,
    pub voltage_mv: u32,
    pub _reserved: [u32; 7],
}

const _: () = assert!(core::mem::size_of::<Telemetry>() == 64);

/// `MemAlloc::flags`: allocate in video memory (BAR1-mappable).
pub const MEM_FLAG_VRAM: u32 = 1 << 0;
/// `MemAlloc::flags`: allocate coherent system memory.
pub const MEM_FLAG_SYSMEM: u32 = 1 << 1;
/// `MemAlloc::flags`: cached CPU mapping (system memory only).
pub const MEM_FLAG_CACHED: u32 = 1 << 2;
/// `MemAlloc::flags`: zero the allocation.
pub const MEM_FLAG_ZEROED: u32 = 1 << 3;

/// Allocates a GPU-accessible buffer (`VOLT_NV_IOCTL_MEM_ALLOC`).
///
/// `mmap()` the fd at `mmap_offset` for `size` bytes to access it from the CPU.
/// VRAM buffers map through BAR1; system memory through the coherent DMA mapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct MemAlloc {
    pub flags: u32,
    pub _pad0: u32,
    pub size: u64,
    pub align: u64,
    // outputs
    pub handle: u32,
    pub _pad1: u32,
    pub gpu_va: u64,
    /// DMA / physical address of the buffer (usable by engines).
    pub dma_addr: u64,
    /// Byte offset to pass to `mmap()`.
    pub mmap_offset: u64,
    pub _reserved: [u64; 2],
}

const _: () = assert!(core::mem::size_of::<MemAlloc>() == 72);

/// Frees a buffer from [`MemAlloc`] (`VOLT_NV_IOCTL_MEM_FREE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct MemFree {
    pub handle: u32,
    pub _pad: u32,
}

const _: () = assert!(core::mem::size_of::<MemFree>() == 8);

/// Synchronous Copy Engine copy between two allocated buffers
/// (`VOLT_NV_IOCTL_CE_COPY`): `size` bytes from `src_handle + src_offset` to
/// `dst_handle + dst_offset` via a hardware CE channel, waiting for the
/// completion semaphore (up to `timeout_ms`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct CeCopy {
    pub src_handle: u32,
    pub dst_handle: u32,
    pub src_offset: u32,
    pub dst_offset: u32,
    pub size: u32,
    pub timeout_ms: u32,
    // outputs
    /// 0 on success, otherwise the RM status or a negative errno.
    pub status: u32,
    pub elapsed_us: u32,
    pub fence_value: u32,
    pub _pad: u32,
}

const _: () = assert!(core::mem::size_of::<CeCopy>() == 40);

/// `VmBind::op`: map `[obj_offset .. obj_offset + size)` of `handle` at `gpu_va`.
pub const VM_BIND_OP_MAP: u32 = 1;
/// `VmBind::op`: unmap `[gpu_va .. gpu_va + size)`.
pub const VM_BIND_OP_UNMAP: u32 = 2;
/// `VmBind::flags`: map pages read-only in the GPU MMU.
pub const VM_BIND_FLAG_READONLY: u32 = 1 << 0;

/// Maps or unmaps a [`MemAlloc`] buffer in the fd's persistent GPU VA space
/// (`VOLT_NV_IOCTL_VM_BIND`, UAPI v1.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct VmBind {
    pub op: u32,
    pub flags: u32,
    /// Buffer handle from [`MemAlloc`] (required for `VM_BIND_OP_MAP`, 0 for `UNMAP`).
    pub handle: u32,
    /// Reserved VM id (`0` selects the open fd's default GPU VA space).
    pub vm_id: u32,
    /// 4 KiB-aligned GPU virtual address in `[VOLT_USER_VA_MIN..VOLT_USER_VA_MAX]`.
    pub gpu_va: u64,
    /// 4 KiB-aligned byte offset into `handle` (for `MAP`).
    pub obj_offset: u64,
    /// 4 KiB-aligned byte length (`> 0`).
    pub size: u64,
    pub _reserved: u64,
}

const _: () = assert!(core::mem::size_of::<VmBind>() == 48);

/// `ChannelCreate::engine_type`: hardware Copy Engine (`0xCAB5` on GB20x).
pub const ENGINE_CE: u32 = 0;
/// `ChannelCreate::engine_type`: Graphics 3D engine (reserved for GR bring-up).
pub const ENGINE_GR: u32 = 1;
/// `ChannelCreate::engine_type`: Compute engine (reserved for GR bring-up).
pub const ENGINE_COMPUTE: u32 = 2;

/// Creates a persistent scheduled GPFIFO channel bound to the fd's GPU VA space
/// (`VOLT_NV_IOCTL_CHANNEL_CREATE`, UAPI v1.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct ChannelCreate {
    pub engine_type: u32,
    /// Reserved VM id (`0` = fd default VM).
    pub vm_id: u32,
    pub flags: u32,
    // outputs
    pub channel_id: u32,
    /// Hardware engine class id bound to this channel (e.g. `0xCAB5` for GB20x CE).
    pub engine_class: u32,
    /// Hardware subchannel index for this engine (e.g. `4` for CE).
    pub subchannel: u32,
    pub work_submit_token: u32,
    /// GPFIFO ring capacity in entries (e.g. `256`).
    pub gpfifo_entries: u32,
    pub _reserved: [u64; 2],
}

const _: () = assert!(core::mem::size_of::<ChannelCreate>() == 48);

/// Destroys a persistent channel created by [`ChannelCreate`]
/// (`VOLT_NV_IOCTL_CHANNEL_DESTROY`, UAPI v1.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct ChannelDestroy {
    pub channel_id: u32,
    pub _pad: u32,
}

const _: () = assert!(core::mem::size_of::<ChannelDestroy>() == 8);

/// `Submit::flags`: wait synchronously until the submitted fence completes.
pub const SUBMIT_FLAG_SYNC: u32 = 1 << 0;
/// `PushbufEntry::flags`: set `GP_ENTRY1_SYNC_WAIT` before fetching this pushbuffer.
pub const PUSHBUF_FLAG_SYNC_WAIT: u32 = 1 << 0;
/// Maximum GPFIFO pushbuffer entries per [`Submit`] ioctl.
pub const SUBMIT_MAX_ENTRIES: usize = 32;

/// One pushbuffer span in GPU virtual address space for [`Submit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct PushbufEntry {
    /// 4-byte-aligned GPU VA (mapped via [`VmBind`], `< 1 TiB`).
    pub gpu_va: u64,
    /// Number of 32-bit method words (`1 .. 0x20_0000`).
    pub dwords: u32,
    pub flags: u32,
}

const _: () = assert!(core::mem::size_of::<PushbufEntry>() == 16);

/// Submits one or more pushbuffer spans to a persistent GPFIFO channel, appends a
/// kernel host fence release (`WFI + SYS_MEMBAR + 64-bit SEM_RELEASE`), rings the
/// BAR1 doorbell, and optionally waits for completion (`VOLT_NV_IOCTL_SUBMIT`, UAPI v1.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct Submit {
    pub channel_id: u32,
    pub flags: u32,
    pub num_entries: u32,
    /// Sync wait timeout in ms when `SUBMIT_FLAG_SYNC` is set (`0` = 5000 ms).
    pub timeout_ms: u32,
    /// Userspace pointer to `[PushbufEntry; num_entries]`.
    pub entries_ptr: u64,
    // outputs
    /// Monotonically increasing fence assigned to this submission.
    pub fence: u64,
    /// Latest completed fence observed on this channel.
    pub completed_fence: u64,
    /// Elapsed wait time in microseconds (when `SUBMIT_FLAG_SYNC` is set).
    pub elapsed_us: u32,
    pub _pad: u32,
    pub _reserved: [u64; 1],
}

const _: () = assert!(core::mem::size_of::<Submit>() == 56);

/// Polls or waits for a channel's hardware fence semaphore to reach `fence`
/// (`VOLT_NV_IOCTL_WAIT`, UAPI v1.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct Wait {
    pub channel_id: u32,
    /// `0` = non-blocking poll; `> 0` = wait up to `timeout_ms` milliseconds.
    pub timeout_ms: u32,
    pub fence: u64,
    // outputs
    pub completed_fence: u64,
    pub elapsed_us: u32,
    pub _pad: u32,
}

const _: () = assert!(core::mem::size_of::<Wait>() == 32);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ioctl_numbers_match_linux_encoding() {
        // _IOWR('V', 0, 160): dir=3, type='V', nr=0, size=160
        assert_eq!(VOLT_NV_IOCTL_QUERY_DEVICE, 0xC0A0_5600);
        // _IOWR('V', 1, 64): dir=3<<30, size=64<<16, type='V'<<8, nr=1
        assert_eq!(VOLT_NV_IOCTL_TELEMETRY, 0xC040_5601);
        // _IOWR('V', 2, 72)
        assert_eq!(VOLT_NV_IOCTL_MEM_ALLOC, 0xC048_5602);
        // _IOW('V', 3, 8): dir=1<<30
        assert_eq!(VOLT_NV_IOCTL_MEM_FREE, 0x4008_5603);
        // _IOWR('V', 4, 40)
        assert_eq!(VOLT_NV_IOCTL_CE_COPY, 0xC028_5604);
        // _IOWR('V', 5, 48)
        assert_eq!(VOLT_NV_IOCTL_VM_BIND, 0xC030_5605);
        // _IOWR('V', 6, 48)
        assert_eq!(VOLT_NV_IOCTL_CHANNEL_CREATE, 0xC030_5606);
        // _IOW('V', 7, 8)
        assert_eq!(VOLT_NV_IOCTL_CHANNEL_DESTROY, 0x4008_5607);
        // _IOWR('V', 8, 56)
        assert_eq!(VOLT_NV_IOCTL_SUBMIT, 0xC038_5608);
        // _IOWR('V', 9, 32)
        assert_eq!(VOLT_NV_IOCTL_WAIT, 0xC020_5609);
    }
}
