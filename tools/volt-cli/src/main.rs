//! Volt developer CLI entrypoint.
//!
//! `volt info` / `volt telemetry` query `/dev/volt_nv`;
//! `volt memtest [bytes]` exercises UAPI memory allocation + hardware CE copy
//! (sysmem -> VRAM -> sysmem) against the live driver.

use std::ffi::c_void;
use std::os::raw::{c_char, c_int, c_ulong};
use volt_nv_hw::uapi::*;

unsafe extern "C" {
    fn open(path: *const c_char, flags: c_int, ...) -> c_int;
    fn close(fd: c_int) -> c_int;
    fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
    fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, length: usize) -> c_int;
}

const O_RDWR: c_int = 0o2;
const PROT_READ: c_int = 0x1;
const PROT_WRITE: c_int = 0x2;
const MAP_SHARED: c_int = 0x01;

struct Dev {
    fd: c_int,
}

impl Dev {
    fn open(path: &str) -> Result<Self, String> {
        let mut cpath = path.as_bytes().to_vec();
        cpath.push(0);
        let fd = unsafe { open(cpath.as_ptr().cast::<c_char>(), O_RDWR) };
        if fd < 0 {
            return Err(format!("open {path}: {}", std::io::Error::last_os_error()));
        }
        Ok(Self { fd })
    }

    fn ioctl(&self, req: u32, arg: *mut c_void) -> Result<(), String> {
        let ret = unsafe { ioctl(self.fd, req as c_ulong, arg) };
        if ret != 0 {
            return Err(format!(
                "ioctl 0x{req:08x}: {}",
                std::io::Error::last_os_error()
            ));
        }
        Ok(())
    }

    fn query(&self) -> Result<QueryDevice, String> {
        let mut q = QueryDevice::default();
        q.uapi_major = VOLT_NV_UAPI_MAJOR;
        q.uapi_minor = VOLT_NV_UAPI_MINOR;
        self.ioctl(VOLT_NV_IOCTL_QUERY_DEVICE, &mut q as *mut _ as *mut c_void)?;
        Ok(q)
    }

    fn telemetry(&self) -> Result<Telemetry, String> {
        let mut t = Telemetry::default();
        self.ioctl(VOLT_NV_IOCTL_TELEMETRY, &mut t as *mut _ as *mut c_void)?;
        Ok(t)
    }

    fn alloc(&self, flags: u32, size: u64) -> Result<MemAlloc, String> {
        let mut a = MemAlloc {
            flags,
            size,
            align: 4096,
            ..MemAlloc::default()
        };
        self.ioctl(VOLT_NV_IOCTL_MEM_ALLOC, &mut a as *mut _ as *mut c_void)?;
        Ok(a)
    }

    fn free(&self, handle: u32) -> Result<(), String> {
        let mut f = MemFree {
            handle,
            ..MemFree::default()
        };
        self.ioctl(VOLT_NV_IOCTL_MEM_FREE, &mut f as *mut _ as *mut c_void)
    }

    fn ce_copy(&self, c: &mut CeCopy) -> Result<(), String> {
        self.ioctl(VOLT_NV_IOCTL_CE_COPY, c as *mut _ as *mut c_void)
    }

    fn mmap(&self, alloc: &MemAlloc) -> Result<*mut u8, String> {
        let ptr = unsafe {
            mmap(
                std::ptr::null_mut(),
                alloc.size as usize,
                PROT_READ | PROT_WRITE,
                MAP_SHARED,
                self.fd,
                alloc.mmap_offset as i64,
            )
        };
        if ptr == usize::MAX as *mut c_void || ptr.is_null() {
            return Err(format!(
                "mmap handle {}: {}",
                alloc.handle,
                std::io::Error::last_os_error()
            ));
        }
        Ok(ptr as *mut u8)
    }
}

impl Drop for Dev {
    fn drop(&mut self) {
        unsafe { close(self.fd) };
    }
}

fn print_query(q: &QueryDevice) {
    let name = String::from_utf8_lossy(&q.gpu_name);
    let name = name.trim_end_matches('\0');
    println!(
        "GPU: {name} (PCI {:04x}:{:04x} rev {:02x}, arch=0x{:02x} impl=0x{:x})",
        q.pci_vendor_id, q.pci_device_id, q.pci_revision, q.arch_id, q.impl_id
    );
    println!(
        "UAPI: kernel {}.{}, VRAM {} MiB, BAR0 {} MiB, BAR1 {} MiB, GSP ready={}",
        q.uapi_major,
        q.uapi_minor,
        q.vram_bytes >> 20,
        q.bar0_bytes >> 20,
        q.bar1_bytes >> 20,
        q.gsp_ready
    );
    println!("FB heap: [0x{:x}..0x{:x}]", q.fb_heap_base, q.fb_heap_limit);
}

fn print_telemetry(t: &Telemetry) {
    println!("Telemetry valid_mask=0x{:x}", t.valid_mask);
    if t.valid_mask & TELEM_VALID_PSTATE != 0 {
        println!("  P-state: {}", t.pstate);
    }
    if t.valid_mask & TELEM_VALID_TEMP != 0 {
        println!(
            "  GPU temp: {:.1} C ({} mC)",
            t.temp_millic as f64 / 1000.0,
            t.temp_millic
        );
    }
    if t.valid_mask & TELEM_VALID_GPC_CLK != 0 {
        println!("  GPC clock: {} MHz", t.gpc_mhz);
    }
    if t.valid_mask & TELEM_VALID_MEM_CLK != 0 {
        println!("  Mem clock: {} MHz", t.mem_mhz);
    }
}

fn pattern(i: u32) -> u32 {
    0xA500_0000 ^ i.wrapping_mul(0x0101_0101)
}

fn memtest(dev: &Dev, size: usize) -> Result<(), String> {
    let size_u64 = size as u64;
    let sys = dev.alloc(MEM_FLAG_SYSMEM, size_u64)?;
    let vram = dev.alloc(MEM_FLAG_VRAM, size_u64)?;
    let sys2 = dev.alloc(MEM_FLAG_SYSMEM, size_u64)?;
    let result = (|| {
        let p_sys = dev.mmap(&sys)?;
        let p_vram = dev.mmap(&vram)?;
        let p_sys2 = dev.mmap(&sys2)?;
        let cleanup = |dev: &Dev, ptrs: [*mut u8; 3]| {
            for p in ptrs {
                if !p.is_null() {
                    unsafe { munmap(p as *mut c_void, size) };
                }
            }
            let _ = dev.free(sys.handle);
            let _ = dev.free(vram.handle);
            let _ = dev.free(sys2.handle);
        };
        let run = (|| -> Result<(), String> {
            unsafe {
                for i in 0..size / 4 {
                    (p_sys as *mut u32)
                        .add(i)
                        .write_unaligned(pattern(i as u32));
                }
                std::ptr::write_bytes(p_vram, 0, size);
                std::ptr::write_bytes(p_sys2, 0, size);
            }
            let mut c = CeCopy {
                src_handle: sys.handle,
                dst_handle: vram.handle,
                size: size as u32,
                timeout_ms: 5000,
                ..CeCopy::default()
            };
            if let Err(e) = dev.ce_copy(&mut c) {
                return Err(format!(
                    "CE sysmem->VRAM {e} (status=0x{:x} elapsed={}us fence=0x{:08x})",
                    c.status, c.elapsed_us, c.fence_value
                ));
            }
            if c.status != 0 {
                return Err(format!("CE sysmem->VRAM status=0x{:x}", c.status));
            }
            println!(
                "CE sysmem->VRAM: handle {} -> {} (dma 0x{:x}), {} us",
                c.src_handle, c.dst_handle, vram.dma_addr, c.elapsed_us
            );
            for i in 0..size / 4 {
                let got = unsafe { (p_vram as *const u32).add(i).read_unaligned() };
                if got != pattern(i as u32) {
                    return Err(format!("VRAM mismatch at dword {i}: got 0x{got:08x}"));
                }
            }
            let mut c2 = CeCopy {
                src_handle: vram.handle,
                dst_handle: sys2.handle,
                size: size as u32,
                timeout_ms: 5000,
                ..CeCopy::default()
            };
            if let Err(e) = dev.ce_copy(&mut c2) {
                return Err(format!(
                    "CE VRAM->sysmem {e} (status=0x{:x} elapsed={}us fence=0x{:08x})",
                    c2.status, c2.elapsed_us, c2.fence_value
                ));
            }
            if c2.status != 0 {
                return Err(format!("CE VRAM->sysmem status=0x{:x}", c2.status));
            }
            println!(
                "CE VRAM->sysmem: handle {} -> {} (dma 0x{:x}), {} us",
                c2.src_handle, c2.dst_handle, sys2.dma_addr, c2.elapsed_us
            );
            for i in 0..size / 4 {
                let got = unsafe { (p_sys2 as *const u32).add(i).read_unaligned() };
                if got != pattern(i as u32) {
                    return Err(format!("sysmem2 mismatch at dword {i}: got 0x{got:08x}"));
                }
            }
            Ok(())
        })();
        cleanup(dev, [p_sys, p_vram, p_sys2]);
        run
    })();
    result
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("info");
    let dev_path = args
        .iter()
        .position(|a| a == "--dev")
        .and_then(|i| args.get(i + 1))
        .map(String::as_str)
        .unwrap_or("/dev/volt_nv");
    if cmd == "version" || cmd == "--version" {
        println!("volt v{}", env!("CARGO_PKG_VERSION"));
        return;
    }
    let dev = match Dev::open(dev_path) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("volt: {e}");
            std::process::exit(1);
        }
    };
    let result: Result<(), String> = (|| match cmd {
        "info" => {
            let q = dev.query()?;
            print_query(&q);
            Ok(())
        }
        "telemetry" => {
            let t = dev.telemetry()?;
            print_telemetry(&t);
            Ok(())
        }
        "memtest" => {
            let size: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(4096);
            if size == 0 || size > 64 * 1024 {
                return Err("memtest size must be 1..=65536".into());
            }
            let q = dev.query()?;
            print_query(&q);
            memtest(&dev, size)?;
            println!("memtest: PASS ({size} bytes sysmem->VRAM->sysmem bit-exact)");
            Ok(())
        }
        other => Err(format!(
            "unknown command '{other}' (expected info|telemetry|memtest)"
        )),
    })();
    if let Err(e) = result {
        eprintln!("volt: {e}");
        std::process::exit(1);
    }
}
