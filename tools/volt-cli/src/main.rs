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

    fn vm_bind(&self, b: &mut VmBind) -> Result<(), String> {
        self.ioctl(VOLT_NV_IOCTL_VM_BIND, b as *mut _ as *mut c_void)
    }

    fn channel_create(&self, engine_type: u32) -> Result<ChannelCreate, String> {
        let mut c = ChannelCreate {
            engine_type,
            ..ChannelCreate::default()
        };
        self.ioctl(
            VOLT_NV_IOCTL_CHANNEL_CREATE,
            &mut c as *mut _ as *mut c_void,
        )?;
        Ok(c)
    }

    fn channel_destroy(&self, channel_id: u32) -> Result<(), String> {
        let mut d = ChannelDestroy {
            channel_id,
            ..ChannelDestroy::default()
        };
        self.ioctl(
            VOLT_NV_IOCTL_CHANNEL_DESTROY,
            &mut d as *mut _ as *mut c_void,
        )
    }

    fn submit(
        &self,
        channel_id: u32,
        entries: &[PushbufEntry],
        flags: u32,
        timeout_ms: u32,
    ) -> Result<Submit, String> {
        let mut s = Submit {
            channel_id,
            flags,
            num_entries: entries.len() as u32,
            timeout_ms,
            entries_ptr: entries.as_ptr() as u64,
            ..Submit::default()
        };
        self.ioctl(VOLT_NV_IOCTL_SUBMIT, &mut s as *mut _ as *mut c_void)
            .map_err(|e| {
                format!(
                    "{e} (fence={} completed={} elapsed={}us)",
                    s.fence, s.completed_fence, s.elapsed_us
                )
            })?;
        Ok(s)
    }

    fn wait(&self, channel_id: u32, fence: u64, timeout_ms: u32) -> Result<Wait, String> {
        let mut w = Wait {
            channel_id,
            timeout_ms,
            fence,
            ..Wait::default()
        };
        self.ioctl(VOLT_NV_IOCTL_WAIT, &mut w as *mut _ as *mut c_void)
            .map_err(|e| {
                format!(
                    "{e} (target={} completed={} elapsed={}us)",
                    w.fence, w.completed_fence, w.elapsed_us
                )
            })?;
        Ok(w)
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

fn method_inc(subch: u32, method_byte_addr: u32, count: u32) -> u32 {
    (1u32 << 29)
        | ((count & 0x1FFF) << 16)
        | ((subch & 0x7) << 13)
        | ((method_byte_addr >> 2) & 0x0FFF)
}

/// Encodes a pure userspace CE copy pushbuffer (no engine semaphore — kernel host fence tracks completion).
fn write_ce_copy_pb(
    dst_words: &mut [u32],
    subch: u32,
    engine_class: u32,
    src_va: u64,
    dst_va: u64,
    len_bytes: u32,
    bind_object: bool,
) -> usize {
    let mut n = 0;
    if bind_object {
        dst_words[n] = method_inc(subch, 0x0000, 1);
        dst_words[n + 1] = engine_class;
        n += 2;
    }
    dst_words[n] = method_inc(subch, 0x0400, 4); // OFFSET_IN_UPPER/LOWER, OFFSET_OUT_UPPER/LOWER
    dst_words[n + 1] = (src_va >> 32) as u32;
    dst_words[n + 2] = src_va as u32;
    dst_words[n + 3] = (dst_va >> 32) as u32;
    dst_words[n + 4] = dst_va as u32;
    n += 5;
    dst_words[n] = method_inc(subch, 0x0418, 1); // LINE_LENGTH_IN
    dst_words[n + 1] = len_bytes;
    n += 2;
    dst_words[n] = method_inc(subch, 0x0300, 1); // LAUNCH_DMA: non-pipelined | flush | src_pitch | dst_pitch
    dst_words[n + 1] = 2 | (1 << 2) | (1 << 7) | (1 << 8);
    n += 2;
    n
}

fn chantest(dev: &Dev, size: usize, iters: usize) -> Result<(), String> {
    let aligned_size = (size + 4095) & !4095;
    let pb_alloc = dev.alloc(MEM_FLAG_SYSMEM, 4096)?;
    let src_alloc = dev.alloc(MEM_FLAG_SYSMEM, aligned_size as u64)?;
    let vram_alloc = dev.alloc(MEM_FLAG_VRAM, aligned_size as u64)?;
    let dst_alloc = dev.alloc(MEM_FLAG_SYSMEM, aligned_size as u64)?;

    let p_pb = dev.mmap(&pb_alloc)?;
    let p_src = dev.mmap(&src_alloc)?;
    let p_vram = dev.mmap(&vram_alloc)?;
    let p_dst = dev.mmap(&dst_alloc)?;

    const PB_VA: u64 = 0x0000_0010_0000_0000;
    const SRC_VA: u64 = 0x0000_0010_0100_0000;
    const VRAM_VA: u64 = 0x0000_0010_1000_0000;
    const DST_VA: u64 = 0x0000_0010_2000_0000;

    let mut ch_id = 0u32;
    let run = (|| -> Result<(), String> {
        for &(handle, va, sz) in &[
            (pb_alloc.handle, PB_VA, 4096u64),
            (src_alloc.handle, SRC_VA, aligned_size as u64),
            (vram_alloc.handle, VRAM_VA, aligned_size as u64),
            (dst_alloc.handle, DST_VA, aligned_size as u64),
        ] {
            let mut b = VmBind {
                op: VM_BIND_OP_MAP,
                handle,
                gpu_va: va,
                size: sz,
                ..VmBind::default()
            };
            dev.vm_bind(&mut b)?;
        }

        let ch = dev.channel_create(ENGINE_CE)?;
        ch_id = ch.channel_id;
        println!(
            "Channel {}: class=0x{:04x} subch={} token=0x{:08x} gpfifo={}",
            ch.channel_id, ch.engine_class, ch.subchannel, ch.work_submit_token, ch.gpfifo_entries
        );

        // Build two userspace pushbuffer segments inside PB_VA:
        //   slot 0 (+0x000): H2D (SRC_VA -> VRAM_VA)
        //   slot 1 (+0x100): D2H (VRAM_VA -> DST_VA)
        let pb_slice = unsafe { std::slice::from_raw_parts_mut(p_pb as *mut u32, 1024) };
        let h2d_dw = write_ce_copy_pb(
            &mut pb_slice[0..64],
            ch.subchannel,
            ch.engine_class,
            SRC_VA,
            VRAM_VA,
            size as u32,
            true,
        );
        let d2h_dw = write_ce_copy_pb(
            &mut pb_slice[64..128],
            ch.subchannel,
            ch.engine_class,
            VRAM_VA,
            DST_VA,
            size as u32,
            false,
        );
        let e_h2d = PushbufEntry {
            gpu_va: PB_VA,
            dwords: h2d_dw as u32,
            flags: 0,
        };
        let e_d2h = PushbufEntry {
            gpu_va: PB_VA + 256,
            dwords: d2h_dw as u32,
            flags: PUSHBUF_FLAG_SYNC_WAIT,
        };

        // 1. Async pipelined submit test: H2D (fence 1) + D2H (fence 2), then WAIT(fence 2).
        unsafe {
            for i in 0..size / 4 {
                (p_src as *mut u32)
                    .add(i)
                    .write_unaligned(pattern(i as u32));
            }
            std::ptr::write_bytes(p_vram, 0, size);
            std::ptr::write_bytes(p_dst, 0, size);
        }
        let s1 = dev.submit(ch_id, &[e_h2d], 0, 0)?;
        let s2 = dev.submit(ch_id, &[e_d2h], 0, 0)?;
        let w = dev.wait(ch_id, s2.fence, 5000)?;
        for i in 0..size / 4 {
            let got = unsafe { (p_dst as *const u32).add(i).read_unaligned() };
            let want = pattern(i as u32);
            if got != want {
                return Err(format!(
                    "async roundtrip mismatch at dword {i}: got 0x{got:08x} want 0x{want:08x}"
                ));
            }
        }
        println!(
            "Async pipelined H2D+D2H: fences {} -> {}, completed={} in {} us (PASS)",
            s1.fence, s2.fence, w.completed_fence, w.elapsed_us
        );

        // 2. Repeated multi-entry sync submits on the same persistent channel (zero RM RPCs).
        let t0 = std::time::Instant::now();
        let mut total_hw_us = 0u64;
        for iter in 0..iters {
            let seed = ((iter as u32).wrapping_add(1)).wrapping_mul(0x1111_0001);
            unsafe {
                for i in 0..size / 4 {
                    (p_src as *mut u32)
                        .add(i)
                        .write_unaligned(pattern(i as u32) ^ seed);
                }
                std::ptr::write_bytes(p_dst, 0, size);
            }
            let sub = dev.submit(ch_id, &[e_h2d, e_d2h], SUBMIT_FLAG_SYNC, 5000)?;
            total_hw_us += u64::from(sub.elapsed_us);
            for i in 0..size / 4 {
                let got = unsafe { (p_dst as *const u32).add(i).read_unaligned() };
                let want = pattern(i as u32) ^ seed;
                if got != want {
                    return Err(format!(
                        "iter {iter} mismatch at dword {i}: got 0x{got:08x} want 0x{want:08x}"
                    ));
                }
            }
        }
        let wall_us = t0.elapsed().as_micros();
        println!(
            "Persistent loop ({iters}x {size} B H2D+D2H): avg hw={:.1} us/roundtrip, total wall={} us (PASS)",
            total_hw_us as f64 / iters.max(1) as f64,
            wall_us
        );

        // 3. Explicit unmap + channel destroy.
        dev.channel_destroy(ch_id)?;
        ch_id = 0;
        for &(va, sz) in &[
            (PB_VA, 4096u64),
            (SRC_VA, aligned_size as u64),
            (VRAM_VA, aligned_size as u64),
            (DST_VA, aligned_size as u64),
        ] {
            let mut u = VmBind {
                op: VM_BIND_OP_UNMAP,
                gpu_va: va,
                size: sz,
                ..VmBind::default()
            };
            dev.vm_bind(&mut u)?;
        }
        Ok(())
    })();

    if ch_id != 0 {
        let _ = dev.channel_destroy(ch_id);
    }
    unsafe {
        munmap(p_pb as *mut c_void, 4096);
        munmap(p_src as *mut c_void, aligned_size);
        munmap(p_vram as *mut c_void, aligned_size);
        munmap(p_dst as *mut c_void, aligned_size);
    }
    let _ = dev.free(pb_alloc.handle);
    let _ = dev.free(src_alloc.handle);
    let _ = dev.free(vram_alloc.handle);
    let _ = dev.free(dst_alloc.handle);
    run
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
        "chantest" => {
            let size: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(65536);
            let iters: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(16);
            if size == 0 || (size & 3) != 0 || size > (16 << 20) || iters == 0 {
                return Err("chantest size must be 4..=16MiB (4-byte aligned), iters >= 1".into());
            }
            let q = dev.query()?;
            print_query(&q);
            chantest(&dev, size, iters)?;
            println!("chantest: PASS (persistent VM_BIND + channel submit/wait + unmap/teardown)");
            Ok(())
        }
        other => Err(format!(
            "unknown command '{other}' (expected info|telemetry|memtest|chantest)"
        )),
    })();
    if let Err(e) = result {
        eprintln!("volt: {e}");
        std::process::exit(1);
    }
}
