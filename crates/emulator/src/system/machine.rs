//! One-vCPU machine over native translated blocks (Mirage aarch64/Machine.zig).
use super::afdt;
use super::fdt;
use crate::aarch64::cache::{Cache, SharedBlocks};
use crate::aarch64::cpu::{Exclusive, Trap};
use crate::aarch64::decode::SignExtend;
use crate::aarch64::simd_struct;
use crate::aarch64::{Cpu, exception, translate};
use crate::devices::{bus::Device, gicv2::Gicv2, pl011::Pl011};
use crate::memory::{GuestMemory, MemoryError};
use alloc::{format, string::String, sync::Arc, vec::Vec};
use volt_compiler::target::ExecMemory;
#[derive(Debug)]
pub enum Error {
    Compile(crate::aarch64::compile::Error),
    Memory(MemoryError),
    InvalidAccessWidth(u8),
    /// An LSE atomic on memory that is not host RAM, or not aligned to its size.
    UnsupportedAtomic(u64),
}
impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl core::error::Error for Error {}
pub trait DeviceIo {
    fn read_uart(&mut self, offset: u64, size: u8) -> u64;
    fn write_uart(&mut self, offset: u64, size: u8, value: u64);
    fn read_gic_distributor(&mut self, cpu_id: u32, offset: u64, size: u8) -> u64;
    fn write_gic_distributor(&mut self, cpu_id: u32, offset: u64, size: u8, value: u64);
    fn read_gic_cpu(&mut self, cpu_id: u32, offset: u64, size: u8) -> u64;
    fn write_gic_cpu(&mut self, cpu_id: u32, offset: u64, size: u8, value: u64);
    fn read_gic_redistributor(&mut self, offset: u64, size: u8) -> u64 {
        let _ = (offset, size);
        0
    }
    fn write_gic_redistributor(&mut self, offset: u64, size: u8, value: u64) {
        let _ = (offset, size, value);
    }
    fn read_virtio(&mut self, offset: u64, size: u8) -> u64 {
        let _ = (offset, size);
        0
    }
    fn write_virtio(&mut self, offset: u64, size: u8, value: u64) {
        let _ = (offset, size, value);
    }
    fn read_virtio_gpu(&mut self, offset: u64, size: u8) -> u64 {
        let _ = (offset, size);
        0
    }
    fn write_virtio_gpu(&mut self, offset: u64, size: u8, value: u64) {
        let _ = (offset, size, value);
    }
}

impl DeviceIo for (&mut Pl011, &mut Gicv2) {
    fn read_uart(&mut self, offset: u64, size: u8) -> u64 {
        self.0.read(offset, size)
    }
    fn write_uart(&mut self, offset: u64, size: u8, value: u64) {
        self.0.write(offset, size, value);
    }
    fn read_gic_distributor(&mut self, cpu_id: u32, offset: u64, size: u8) -> u64 {
        self.1.read_distributor_for(cpu_id, offset, size)
    }
    fn write_gic_distributor(&mut self, cpu_id: u32, offset: u64, size: u8, value: u64) {
        self.1.write_distributor_for(cpu_id, offset, size, value);
    }
    fn read_gic_cpu(&mut self, cpu_id: u32, offset: u64, size: u8) -> u64 {
        self.1.read_cpu_for(cpu_id, offset, size)
    }
    fn write_gic_cpu(&mut self, cpu_id: u32, offset: u64, size: u8, value: u64) {
        self.1.write_cpu_for(cpu_id, offset, size, value);
    }
}

#[derive(Debug, Clone, Copy)]
pub enum Exit {
    Interrupted,
    Wait,
    Timer,
    Psci { function: u32, args: [u64; 3] },
}
#[derive(Debug, Clone, Copy, Default)]
pub struct TraceEntry {
    pub pc: u64,
    pub sp: u64,
}

/// Instruction fetch through the guest MMU, with code-page write tracking.
struct SystemFetch<'a, M> {
    tlb: &'a mut translate::Tlb,
    memory: &'a mut M,
    /// Address and permission-ness of the last failed fetch, for abort reporting.
    fault: Option<(u64, bool)>,
}
impl<M: GuestMemory> crate::aarch64::cache::Fetch for SystemFetch<'_, M> {
    fn fetch(
        &mut self,
        cpu: &Cpu,
        address: u64,
        bytes: &mut [u8],
    ) -> Result<usize, crate::aarch64::compile::Error> {
        let physical = match translate::translate(
            self.tlb,
            cpu,
            self.memory,
            address,
            translate::Access::Execute,
        ) {
            Ok(physical) => physical,
            Err(error) => {
                self.fault = Some((
                    address,
                    matches!(error, translate::TranslateError::PermissionFault),
                ));
                return Err(crate::aarch64::compile::Error::Memory(
                    MemoryError::AccessFault {
                        address,
                        length: bytes.len(),
                    },
                ));
            }
        };
        if let Err(error) = self.memory.read(physical, bytes) {
            self.fault = Some((address, false));
            return Err(crate::aarch64::compile::Error::Memory(error));
        }
        Ok(bytes.len())
    }
    fn code_key(&mut self, cpu: &mut Cpu, pc: u64, watch: bool) -> Option<(u64, u32)> {
        self.memory.code_tracker()?;
        // Faults here are not reported: the caller falls back to `fetch`, which
        // repeats the translation and records the fault.
        let physical =
            translate::translate(self.tlb, &*cpu, self.memory, pc, translate::Access::Execute)
                .ok()?;
        let page = physical >> 12;
        let tracker = self.memory.code_tracker()?;
        let version = if watch {
            let (version, newly_watched) = tracker.watch_tracked(page)?;
            if newly_watched {
                // This vCPU may hold inline write permission for the page. Drop
                // it now: the block compiled next could store to its own page.
                cpu.dtlb.purge_writes();
            }
            version
        } else {
            tracker.version(page)?
        };
        Some((page, version))
    }
    fn translation_epoch(&self) -> Option<u64> {
        // `sync_dtlb` has already folded any context change into the
        // generation, and every TLB flush advances it.
        Some(self.tlb.generation)
    }
    fn page_version(&self, page: u64) -> Option<u32> {
        self.memory.code_tracker()?.version(page)
    }
    fn write_epoch(&self) -> Option<u64> {
        Some(self.memory.code_tracker()?.write_epoch())
    }
    fn write_epoch_relaxed(&self) -> Option<u64> {
        Some(self.memory.code_tracker()?.write_epoch_relaxed())
    }
}

pub struct Machine<M, E: ExecMemory> {
    pub cpu_id: u32,
    pub memory: M,
    pub cache: Cache<E>,
    pub cpu: Cpu,
    pub tlb: translate::Tlb,
    /// `tlb.generation` the inline data TLB (`cpu.dtlb`) was last synced to.
    dtlb_generation: u64,
    /// `CodeTracker::epoch` the inline data TLB's write permissions reflect.
    watch_epoch: u64,
    pub irq_line: bool,
    /// Set when a GICv3 forwards PPI 27 (the virtual timer) as a group 0 FIQ: the
    /// priority it was given. `None` leaves the timer to the GICv2 path.
    pub vtimer_fiq: Option<u8>,
    timer_fired: bool,
    pub stalled_at: u64,
    pub stalled: Option<String>,
    pub unmapped: u64,
    trace: [TraceEntry; 512],
    pub blocks_run: u64,
    faulted: bool,
    device_access: bool,
}
impl<M: GuestMemory, E: ExecMemory> Machine<M, E> {
    pub fn new_with(memory: M, exec: E, inline_memory: bool) -> Self {
        let cache = if inline_memory {
            Cache::with_inline_memory(exec)
        } else {
            Cache::new(exec)
        };
        Self::with_cache(memory, 0, cache)
    }
    pub fn with_cache(memory: M, cpu_id: u32, cache: Cache<E>) -> Self {
        Self {
            cpu_id,
            memory,
            cache,
            cpu: Cpu::default(),
            tlb: translate::Tlb::default(),
            dtlb_generation: 0,
            watch_epoch: 0,
            irq_line: false,
            vtimer_fiq: None,
            timer_fired: false,
            stalled_at: 0,
            stalled: None,
            unmapped: 0,
            trace: [TraceEntry::default(); 512],
            blocks_run: 0,
            faulted: false,
            device_access: false,
        }
    }
    /// A vCPU whose translated blocks are shared with other vCPUs.
    pub fn with_shared_blocks(memory: M, cpu_id: u32, blocks: Arc<SharedBlocks<E>>) -> Self {
        Self::with_cache(memory, cpu_id, Cache::with_shared(blocks))
    }
    pub fn with_cpu_id_and_exec(memory: M, cpu_id: u32, exec: E, inline_memory: bool) -> Self {
        Self {
            cpu_id,
            ..Self::new_with(memory, exec, inline_memory)
        }
    }
    pub fn recent_trace(&self, count: usize) -> Vec<TraceEntry> {
        let shown = self.blocks_run.min(count.min(self.trace.len()) as u64);
        (self.blocks_run - shown..self.blocks_run)
            .map(|at| self.trace[at as usize % self.trace.len()])
            .collect()
    }
    pub fn timer_due(&self) -> bool {
        self.cpu.system.cntvct_el0 >= self.cpu.system.cntv_cval_el0
            && self.cpu.system.cntv_ctl_el0 & 1 != 0
            && self.cpu.system.cntv_ctl_el0 & 2 == 0
    }
    fn timer_edge(&mut self) -> bool {
        if !self.timer_due() {
            self.timer_fired = false;
            return false;
        }
        if self.timer_fired {
            return false;
        }
        self.timer_fired = true;
        true
    }
    /// Whether the interrupt controller presents the virtual timer to this CPU as
    /// a FIQ right now: the GIC forwards it (`vtimer_fiq`), the CPU interface has
    /// group 0 enabled and its priority mask lets the interrupt through, and the
    /// timer's condition holds. Evaluated from live state, so the line drops as soon
    /// as the guest masks the timer or moves its compare value.
    fn fiq_asserted(&self) -> bool {
        let system = &self.cpu.system;
        self.vtimer_fiq.is_some_and(|priority| {
            system.icc_igrpen0_el1 & 1 != 0
                && u64::from(priority) < system.icc_pmr_el1 & 0xff
                && self.timer_due()
        })
    }
    pub fn run(&mut self, serial: &mut Pl011, gic: &mut Gicv2) -> Result<Exit, Error> {
        self.run_with_devices(&mut (serial, gic))
    }
    pub fn run_with_devices(&mut self, devices: &mut impl DeviceIo) -> Result<Exit, Error> {
        self.stalled = None;
        let mut total_blocks = 0usize;
        for _ in 0..64 {
            if total_blocks >= 4096 {
                break;
            }
            if self.timer_edge() {
                return Ok(Exit::Timer);
            }
            let fiq = self.fiq_asserted();
            self.cpu.system.isr_el1 = u64::from(self.irq_line) << 7 | u64::from(fiq) << 6;
            let kind = if fiq && self.cpu.system.daif & 1 == 0 {
                Some(exception::Kind::Fiq)
            } else if self.irq_line && self.cpu.system.daif & 2 == 0 {
                Some(exception::Kind::Irq)
            } else {
                None
            };
            if let Some(kind) = kind {
                let pc = self.cpu.pc;
                exception::take(
                    &mut self.cpu,
                    exception::Reason {
                        kind,
                        ..Default::default()
                    },
                    pc,
                );
            }
            self.sync_dtlb();
            let timer_armed = self.cpu.system.cntv_ctl_el0 & 3 == 1;
            let watch_timer = timer_armed
                && (!self.timer_fired
                    || (self.vtimer_fiq.is_some()
                        && self.cpu.system.daif & 1 == 0
                        && !self.fiq_asserted()));
            let mut source = SystemFetch {
                tlb: &mut self.tlb,
                memory: &mut self.memory,
                fault: None,
            };
            let result = self.cache.run_burst(
                &mut self.cpu,
                &mut source,
                &mut self.trace,
                &mut self.blocks_run,
                watch_timer,
                (4096 - total_blocks).min(512),
            );
            let fetch_fault = source.fault;
            let ran = match result {
                Ok(ran) => ran,
                Err(error) => {
                    if let (
                        Some((address, permission)),
                        crate::aarch64::compile::Error::Memory(_),
                    ) = (fetch_fault, &error)
                    {
                        // Cache executes a valid lookahead prefix first. An error here means
                        // the failing instruction itself is now the architectural PC.
                        self.cpu.pc = address;
                        self.abort(address, permission, true, false);
                        continue;
                    }
                    if let crate::aarch64::compile::Error::Decode { word, pc } = &error
                        && crate::aarch64::decode::is_undefined(*word)
                    {
                        // An Undefined Instruction exception (EC 0, 32-bit instruction).
                        self.cpu.pc = *pc;
                        exception::take(
                            &mut self.cpu,
                            exception::Reason {
                                ec: 0,
                                instruction: true,
                                status: 0,
                                ..Default::default()
                            },
                            0,
                        );
                        continue;
                    }
                    self.stalled_at = self.cpu.pc;
                    self.stalled = Some(format!("{error:?}"));
                    return Err(Error::Compile(error));
                }
            };
            total_blocks += ran;
            match self.cpu.trap {
                Trap::None => {}
                Trap::Wfi => {
                    self.cpu.trap = Trap::None;
                    return Ok(if self.timer_edge() {
                        Exit::Timer
                    } else {
                        Exit::Wait
                    });
                }
                Trap::Wfe => {
                    self.cpu.trap = Trap::None;
                    if self.cpu.event_set {
                        self.cpu.event_set = false;
                        continue;
                    }
                    return Ok(if self.timer_edge() {
                        Exit::Timer
                    } else {
                        Exit::Wait
                    });
                }
                Trap::DcZva => {
                    self.cpu.trap = Trap::None;
                    let virtual_address = self.cpu.address & !63;
                    let (physical, page_shift) = match translate::translate_with_shift(
                        &mut self.tlb,
                        &self.cpu,
                        &mut self.memory,
                        virtual_address,
                        translate::Access::Write,
                    ) {
                        Ok(res) => res,
                        Err(error) => {
                            self.abort(
                                virtual_address,
                                matches!(error, translate::TranslateError::PermissionFault),
                                false,
                                true,
                            );
                            continue;
                        }
                    };
                    self.memory
                        .write(physical, &[0; 64])
                        .map_err(Error::Memory)?;
                    if self.cache.inline_memory() {
                        self.fill_dtlb(virtual_address, physical, true, page_shift);
                    }
                }
                Trap::Eret => {
                    self.cpu.trap = Trap::None;
                    exception::eret(&mut self.cpu);
                }
                Trap::Svc | Trap::Brk => {
                    let ec = match self.cpu.trap {
                        Trap::Svc => 0x15,
                        Trap::Brk => 0x3c,
                        _ => 0,
                    };
                    self.cpu.trap = Trap::None;
                    let pc = self.cpu.pc;
                    exception::take(
                        &mut self.cpu,
                        exception::Reason {
                            ec,
                            ..Default::default()
                        },
                        pc,
                    );
                }
                Trap::Undefined => {
                    let pc = self.cpu.pc;
                    self.cpu.trap = Trap::None;
                    exception::take(
                        &mut self.cpu,
                        exception::Reason {
                            kind: exception::Kind::Sync,
                            ec: 0,
                            instruction: true,
                            status: 0,
                        },
                        pc,
                    );
                }
                Trap::Isb => {
                    self.tlb.purge_faults();
                    self.cpu.tlb_has_faulted = 0;
                    self.cpu.trap = Trap::None;
                }
                Trap::Tlbi => {
                    self.tlb.flush();
                    self.cpu.tlb_has_faulted = 0;
                    self.cpu.trap = Trap::None;
                }
                Trap::Host => {
                    let word = self.cpu.value as u32;
                    crate::aarch64::host::run(&mut self.cpu, word);
                    self.cpu.trap = Trap::None;
                }
                Trap::AddressTranslate => {
                    let (address, flags) = (self.cpu.address, self.cpu.value);
                    self.cpu.system.par_el1 =
                        self.address_translate(address, flags & 1 != 0, flags & 2 != 0);
                    self.cpu.trap = Trap::None;
                }
                Trap::Translation => {
                    let pc = self.cpu.pc;
                    self.abort(pc, false, true, false);
                }
                Trap::Psci => {
                    return Ok(Exit::Psci {
                        function: self.cpu.x[0] as u32,
                        args: [self.cpu.x[1], self.cpu.x[2], self.cpu.x[3]],
                    });
                }
                Trap::Load | Trap::Store => {
                    self.faulted = false;
                    self.device_access = false;
                    let (width, dest, _, exclusive) = self.cpu.memory_request();
                    self.cpu.exclusive = Exclusive::None;
                    let held = self.cpu.monitor_valid
                        && self.cpu.monitor_address == self.cpu.address
                        && self.cpu.monitor_width == width;
                    if exclusive == Exclusive::Load {
                        self.cpu.monitor_valid = true;
                        self.cpu.monitor_address = self.cpu.address;
                        self.cpu.monitor_width = width;
                    }
                    if exclusive == Exclusive::Store {
                        self.cpu.monitor_valid = false;
                    }
                    let mut success = held;
                    if exclusive == Exclusive::Store {
                        if held {
                            success = self.store_exclusive(
                                self.cpu.address,
                                width,
                                self.cpu.value,
                                devices,
                            )?;
                        }
                    } else {
                        self.access(self.cpu.address, width, dest, self.cpu.value, devices)?;
                    }
                    if exclusive == Exclusive::Load && !self.faulted {
                        let mask = if width >= 8 {
                            u64::MAX
                        } else {
                            (1u64 << (width * 8)) - 1
                        };
                        self.cpu.monitor_value = if dest == 31 {
                            0
                        } else {
                            self.cpu.x[dest as usize] & mask
                        };
                        // `ldxr xzr` discards the value, so it cannot be compared later.
                        self.cpu.monitor_valid = dest != 31;
                    }
                    if exclusive == Exclusive::Store && !self.faulted && self.cpu.status_dest != 31
                    {
                        self.cpu.x[self.cpu.status_dest as usize] = u64::from(!success);
                    }
                    if self.faulted {
                        self.cpu.second_pending = false;
                        self.cpu.writeback = false;
                        continue;
                    }
                    if self.cpu.second_pending {
                        self.cpu.second_pending = false;
                        self.cpu.vector_dest = self.cpu.second_vector;
                        self.cpu.second_vector = false;
                        let (second_width, second_dest, second_signed) =
                            self.cpu.second_memory_request();
                        self.cpu.load_signed = second_signed;
                        self.cpu.second_signed = SignExtend::None;
                        self.access(
                            self.cpu.second_address,
                            second_width,
                            second_dest,
                            self.cpu.second_value,
                            devices,
                        )?;
                    }
                    self.cpu.vector_dest = false;
                    if self.cpu.writeback && !self.faulted {
                        if self.cpu.writeback_dest == 31 {
                            self.cpu.sp = self.cpu.writeback_value;
                        } else {
                            self.cpu.x[self.cpu.writeback_dest as usize] = self.cpu.writeback_value;
                        }
                    }
                    self.cpu.writeback = false;
                    if self.device_access {
                        return Ok(Exit::Interrupted);
                    }
                }
                Trap::Atomic => {
                    self.faulted = false;
                    let Some(old) = self.atomic()? else {
                        continue;
                    };
                    // The words read go to the registers the instruction named;
                    // register 31 is XZR and discards them.
                    for (slot, value) in old
                        .into_iter()
                        .enumerate()
                        .take(self.cpu.atomic_kind.words())
                    {
                        let dest = usize::from(self.cpu.atomic_dests[slot]);
                        if dest < 31 {
                            self.cpu.x[dest] = value;
                        }
                    }
                }
                Trap::SimdStruct => {
                    self.faulted = false;
                    self.device_access = false;
                    self.simd_struct(devices)?;
                    if self.faulted {
                        self.cpu.writeback = false;
                        continue;
                    }
                    if self.cpu.writeback {
                        if self.cpu.writeback_dest == 31 {
                            self.cpu.sp = self.cpu.writeback_value;
                        } else {
                            self.cpu.x[self.cpu.writeback_dest as usize] = self.cpu.writeback_value;
                        }
                    }
                    self.cpu.writeback = false;
                    if self.device_access {
                        return Ok(Exit::Interrupted);
                    }
                }
            }
        }
        Ok(Exit::Interrupted)
    }
    /// Bring the inline data TLB in line with the translation state. Generated
    /// code hits it without calling `translate`, so every reason an entry could
    /// have become wrong must be handled here, before the next block runs.
    fn sync_dtlb(&mut self) {
        // Context changes (TTBR/TCR/SCTLR writes, exception entry and return)
        // are noticed lazily by `translate`; do it eagerly instead.
        self.tlb.update_context(&self.cpu);
        self.cpu.tlb_has_faulted = u8::from(self.tlb.has_faulted());
        if self.tlb.generation != self.dtlb_generation {
            self.dtlb_generation = self.tlb.generation;
            self.cpu.dtlb.flush();
        }
        // Pages that just became code must stop accepting inline writes, which
        // would bypass the code-page write tracking.
        if let Some(tracker) = self.memory.code_tracker() {
            let epoch = tracker.epoch();
            if epoch != self.watch_epoch {
                self.watch_epoch = epoch;
                self.cpu.dtlb.purge_writes();
            }
        }
    }
    /// Remember a completed RAM access in the inline data TLB so later accesses
    /// to the same page (or enclosing 16 KiB block/page) skip the machine entirely.
    fn fill_dtlb(&mut self, address: u64, physical: u64, write: bool, page_shift: u8) {
        let subpages = if page_shift >= 14 { 4u64 } else { 1u64 };
        let base_va = if page_shift >= 14 {
            address & !0x3fff
        } else {
            address & !0xfff
        };
        let base_pa = if page_shift >= 14 {
            physical & !0x3fff
        } else {
            physical & !0xfff
        };
        for i in 0..subpages {
            let page = base_va + i * 0x1000;
            let physical_page = base_pa + i * 0x1000;
            let Some(host) = self.memory.host_page(physical_page) else {
                continue;
            };
            let addend = (host as u64).wrapping_sub(page);
            let writable = write
                && self
                    .memory
                    .code_tracker()
                    .and_then(|tracker| tracker.version(physical_page >> 12))
                    .is_none_or(|version| version & 1 == 0);
            let entry = &mut self.cpu.dtlb.entries[crate::aarch64::cpu::Dtlb::index(page)];
            if entry.addend != addend || (entry.read != page && entry.write != page) {
                *entry = Default::default();
            }
            entry.addend = addend;
            if write {
                if writable {
                    entry.write = page;
                }
            } else {
                entry.read = page;
            }
        }
    }
    fn abort(&mut self, address: u64, permission: bool, instruction: bool, write: bool) {
        let ec = if instruction {
            if self.cpu.system.el == 1 { 0x21 } else { 0x20 }
        } else if self.cpu.system.el == 1 {
            0x25
        } else {
            0x24
        };
        let status = if permission {
            // Permission faults exist only at levels 1-3 (0x0d-0x0f); XNU rejects
            // anything else. Report the leaf level of a page mapping.
            0b001111
        } else {
            4
        };
        self.cpu.trap = Trap::None;
        if !instruction {
            self.cpu.pc = self.cpu.pc.wrapping_sub(4);
        }
        exception::take(
            &mut self.cpu,
            exception::Reason {
                kind: exception::Kind::Sync,
                ec,
                // ESR.IL: every AArch64 instruction is 32 bits. XNU panics on IL=0.
                instruction: true,
                status,
            },
            address,
        );
        if write {
            self.cpu.system.esr_el1 |= 1 << 6;
        }
        self.faulted = true;
    }
    /// Store-exclusive: succeeds only if the location still holds the value the
    /// paired load-exclusive saw. RAM uses a host compare-exchange, so it is
    /// atomic against every other vCPU (and against their inline stores).
    /// Returns whether the store happened; a fault aborts and returns `false`.
    fn store_exclusive(
        &mut self,
        address: u64,
        width: u8,
        value: u64,
        devices: &mut impl DeviceIo,
    ) -> Result<bool, Error> {
        use core::sync::atomic::{AtomicU8, AtomicU16, AtomicU32, AtomicU64, Ordering::SeqCst};
        if !matches!(width, 1 | 2 | 4 | 8) {
            return Err(Error::InvalidAccessWidth(width));
        }
        let physical = match translate::translate(
            &mut self.tlb,
            &self.cpu,
            &mut self.memory,
            address,
            translate::Access::Write,
        ) {
            Ok(physical) => physical,
            Err(error) => {
                self.abort(
                    address,
                    matches!(error, translate::TranslateError::PermissionFault),
                    false,
                    true,
                );
                return Ok(false);
            }
        };
        if physical % u64::from(width) == 0
            && let Some(page) = self.memory.host_page(physical & !0xfff)
        {
            let mask = if width == 8 {
                u64::MAX
            } else {
                (1u64 << (width * 8)) - 1
            };
            let (expected, new) = (self.cpu.monitor_value & mask, value & mask);
            // SAFETY: `page` is a live RAM page; the offset stays inside it and
            // is aligned to `width`.
            let stored = unsafe {
                let at = page.add((physical & 0xfff) as usize);
                match width {
                    1 => AtomicU8::from_ptr(at)
                        .compare_exchange(expected as u8, new as u8, SeqCst, SeqCst)
                        .is_ok(),
                    2 => AtomicU16::from_ptr(at.cast())
                        .compare_exchange(expected as u16, new as u16, SeqCst, SeqCst)
                        .is_ok(),
                    4 => AtomicU32::from_ptr(at.cast())
                        .compare_exchange(expected as u32, new as u32, SeqCst, SeqCst)
                        .is_ok(),
                    _ => AtomicU64::from_ptr(at.cast())
                        .compare_exchange(expected, new, SeqCst, SeqCst)
                        .is_ok(),
                }
            };
            if stored && let Some(tracker) = self.memory.code_tracker() {
                tracker.note_write(physical, width as usize);
            }
            return Ok(stored);
        }
        // Device memory or a misaligned address: an ordinary store.
        self.access(address, width, 31, value, devices)?;
        Ok(!self.faulted)
    }
    /// `AT S1E{1,0}{R,W}`: the `PAR_EL1` value of a stage-1 walk of `address`. Success
    /// holds the page's physical address; failure sets `F` with a fault status code
    /// (level 3 translation or permission fault).
    fn address_translate(&mut self, address: u64, write: bool, user: bool) -> u64 {
        let access = if write {
            translate::Access::Write
        } else {
            translate::Access::Read
        };
        let result = if user {
            // Walk with EL0 permissions on a scratch TLB: switching the context of
            // the real one would flush it.
            let mut cpu = self.cpu.clone();
            cpu.system.el = 0;
            translate::translate(
                &mut translate::Tlb::new(),
                &cpu,
                &mut self.memory,
                address,
                access,
            )
        } else {
            translate::translate(&mut self.tlb, &self.cpu, &mut self.memory, address, access)
        };
        match result {
            Ok(physical) => (physical & 0x0000_ffff_ffff_f000) | 1 << 11,
            Err(translate::TranslateError::PermissionFault) => 1 | 0b001111 << 1,
            Err(_) => 1 | 0b000111 << 1,
        }
    }
    /// SIMD structure load/store: `simd_struct::execute` over the vector registers,
    /// one element per `access`. The registers change only if every element succeeded.
    fn simd_struct(&mut self, devices: &mut impl DeviceIo) -> Result<(), Error> {
        let desc = self.cpu.structure;
        let saved = self.cpu.v;
        let mut registers = saved;
        // `access` takes its direction from the trap kind.
        self.cpu.trap = if desc.store { Trap::Store } else { Trap::Load };
        // `Err(None)` is a guest fault `access` already recorded; `Some` is fatal.
        let result = simd_struct::execute(
            &desc,
            &mut registers,
            self.cpu.address,
            |address, width, store| {
                if let Some(value) = store {
                    self.cpu.vector_dest = false;
                    self.access(address, width, 31, value, devices)
                        .map_err(Some)?;
                } else {
                    // `access` loads whole registers: use v0 as scratch and merge the
                    // element into `registers` (v0 is restored below).
                    self.cpu.vector_dest = true;
                    self.access(address, width, 0, 0, devices).map_err(Some)?;
                }
                if self.faulted {
                    return Err(None);
                }
                Ok(self.cpu.v[0][0])
            },
        );
        self.cpu.vector_dest = false;
        self.cpu.trap = Trap::None;
        self.cpu.v = saved;
        match result {
            Ok(()) => {
                self.cpu.v = registers;
                Ok(())
            }
            Err(None) => Ok(()),
            Err(Some(error)) => Err(error),
        }
    }
    /// LSE atomic (`ldadd`, `swp`, `cas`, `casp`, ...) on RAM. Every LSE operation
    /// holds one global lock while it reads, combines and writes back, so a CASP
    /// pair stays consistent against every other LSE operation on any vCPU; each
    /// word is still accessed through a host atomic. Plain stores that bypass this
    /// path (inline JIT stores, `stxr`) are not ordered against the lock.
    /// Returns the words read, or `None` if translation faulted.
    fn atomic(&mut self) -> Result<Option<[u64; 2]>, Error> {
        static LSE: spin::Mutex<()> = spin::Mutex::new(());
        let (kind, address, width) = (self.cpu.atomic_kind, self.cpu.address, self.cpu.width);
        if !matches!(width, 1 | 2 | 4 | 8) {
            return Err(Error::InvalidAccessWidth(width));
        }
        let words = kind.words();
        let span = u64::from(width) * words as u64;
        let physical = match translate::translate(
            &mut self.tlb,
            &self.cpu,
            &mut self.memory,
            address,
            translate::Access::Write,
        ) {
            Ok(physical) => physical,
            Err(error) => {
                self.abort(
                    address,
                    matches!(error, translate::TranslateError::PermissionFault),
                    false,
                    true,
                );
                return Ok(None);
            }
        };
        // Aligned to the whole span, so every word lies in this one page.
        let page = (physical % span == 0)
            .then(|| self.memory.host_page(physical & !0xfff))
            .flatten()
            .ok_or(Error::UnsupportedAtomic(address))?;
        let width_bytes = usize::from(width);
        // SAFETY: `page` is a live RAM page and `physical` is aligned to `span`, so
        // each word's address is inside the page and aligned to `width`.
        let word =
            |slot: usize| unsafe { page.add((physical & 0xfff) as usize + slot * width_bytes) };
        let guard = LSE.lock();
        let mut old = [0u64; 2];
        for (slot, value) in old.iter_mut().enumerate().take(words) {
            *value = Self::load_word(word(slot), width);
        }
        let new = if kind.is_exclusive_pair() {
            self.cpu.exclusive_pair(kind, old)
        } else {
            kind.apply(old, self.cpu.atomic_operands, width)
        };
        let mut changed = false;
        for slot in 0..words {
            if new[slot] != old[slot] {
                Self::store_word(word(slot), width, new[slot]);
                changed = true;
            }
        }
        drop(guard);
        if changed && let Some(tracker) = self.memory.code_tracker() {
            tracker.note_write(physical, span as usize);
        }
        Ok(Some(old))
    }
    fn load_word(at: *mut u8, width: u8) -> u64 {
        use core::sync::atomic::{AtomicU8, AtomicU16, AtomicU32, AtomicU64, Ordering::SeqCst};
        // SAFETY: callers pass an address inside a live RAM page, aligned to `width`.
        unsafe {
            match width {
                1 => u64::from(AtomicU8::from_ptr(at).load(SeqCst)),
                2 => u64::from(AtomicU16::from_ptr(at.cast()).load(SeqCst)),
                4 => u64::from(AtomicU32::from_ptr(at.cast()).load(SeqCst)),
                _ => AtomicU64::from_ptr(at.cast()).load(SeqCst),
            }
        }
    }
    fn store_word(at: *mut u8, width: u8, value: u64) {
        use core::sync::atomic::{AtomicU8, AtomicU16, AtomicU32, AtomicU64, Ordering::SeqCst};
        // SAFETY: callers pass an address inside a live RAM page, aligned to `width`.
        unsafe {
            match width {
                1 => AtomicU8::from_ptr(at).store(value as u8, SeqCst),
                2 => AtomicU16::from_ptr(at.cast()).store(value as u16, SeqCst),
                4 => AtomicU32::from_ptr(at.cast()).store(value as u32, SeqCst),
                _ => AtomicU64::from_ptr(at.cast()).store(value, SeqCst),
            }
        }
    }
    fn access(
        &mut self,
        address: u64,
        width: u8,
        dest: u8,
        value: u64,
        devices: &mut impl DeviceIo,
    ) -> Result<(), Error> {
        if !matches!(width, 1 | 2 | 4 | 8 | 16) {
            return Err(Error::InvalidAccessWidth(width));
        }
        let load = self.cpu.trap == Trap::Load;
        let signed = self.cpu.memory_request().2;
        self.cpu.load_signed = SignExtend::None;
        let access = if load {
            translate::Access::Read
        } else {
            translate::Access::Write
        };
        let (physical, page_shift) = match translate::translate_with_shift(
            &mut self.tlb,
            &self.cpu,
            &mut self.memory,
            address,
            access,
        ) {
            Ok(res) => res,
            Err(error) => {
                self.abort(
                    address,
                    matches!(error, translate::TranslateError::PermissionFault),
                    false,
                    !load,
                );
                return Ok(());
            }
        };
        let mut bytes = [0u8; 16];
        if !load {
            if self.cpu.vector_dest {
                let v = self.cpu.v[dest as usize];
                bytes[0..8].copy_from_slice(&v[0].to_le_bytes());
                bytes[8..16].copy_from_slice(&v[1].to_le_bytes());
                if width != 16 {
                    bytes[8..16].fill(0);
                }
            } else {
                bytes[0..8].copy_from_slice(&value.to_le_bytes());
            }
        }
        let first = (4096 - (address & 4095) as usize).min(width as usize);
        let result = if first == width as usize {
            if load {
                self.memory.read(physical, &mut bytes[..first])
            } else {
                self.memory.write(physical, &bytes[..first])
            }
        } else {
            let second_address = address.wrapping_add(first as u64);
            let second_physical = match translate::translate(
                &mut self.tlb,
                &self.cpu,
                &mut self.memory,
                second_address,
                access,
            ) {
                Ok(physical) => physical,
                Err(error) => {
                    self.abort(
                        second_address,
                        matches!(error, translate::TranslateError::PermissionFault),
                        false,
                        !load,
                    );
                    return Ok(());
                }
            };
            let result = if load {
                self.memory
                    .read(physical, &mut bytes[..first])
                    .and_then(|()| {
                        self.memory
                            .read(second_physical, &mut bytes[first..width as usize])
                    })
            } else {
                self.memory.write(physical, &bytes[..first]).and_then(|()| {
                    self.memory
                        .write(second_physical, &bytes[first..width as usize])
                })
            };
            if matches!(result, Err(MemoryError::AccessFault { .. })) {
                self.unmapped += 1;
                self.abort(address, false, false, !load);
                return Ok(());
            }
            result
        };
        match result {
            Ok(()) => {}
            Err(MemoryError::AccessFault { .. }) => {
                self.device_access = true;
                let end = physical.checked_add(width as u64);
                let window =
                    |base, length| physical >= base && end.is_some_and(|end| end <= base + length);
                let read = if window(fdt::UART_BASE, crate::devices::pl011::LEN) {
                    if load {
                        Some(devices.read_uart(physical - fdt::UART_BASE, width))
                    } else {
                        devices.write_uart(physical - fdt::UART_BASE, width, value);
                        None
                    }
                } else if window(fdt::GICD_BASE, crate::devices::gicv3::DISTRIBUTOR_SIZE) {
                    if load {
                        Some(devices.read_gic_distributor(
                            self.cpu_id,
                            physical - fdt::GICD_BASE,
                            width,
                        ))
                    } else {
                        devices.write_gic_distributor(
                            self.cpu_id,
                            physical - fdt::GICD_BASE,
                            width,
                            value,
                        );
                        None
                    }
                } else if window(fdt::GIC_CPU_BASE, crate::devices::gicv2::CPU_SIZE) {
                    if load {
                        Some(devices.read_gic_cpu(self.cpu_id, physical - fdt::GIC_CPU_BASE, width))
                    } else {
                        devices.write_gic_cpu(
                            self.cpu_id,
                            physical - fdt::GIC_CPU_BASE,
                            width,
                            value,
                        );
                        None
                    }
                } else if window(afdt::GICR_BASE, crate::devices::gicv3::REDISTRIBUTOR_SIZE) {
                    if load {
                        Some(devices.read_gic_redistributor(physical - afdt::GICR_BASE, width))
                    } else {
                        devices.write_gic_redistributor(physical - afdt::GICR_BASE, width, value);
                        None
                    }
                } else if window(fdt::VIRTIO_MMIO_BASE, fdt::VIRTIO_MMIO_SIZE) {
                    if load {
                        Some(devices.read_virtio(physical - fdt::VIRTIO_MMIO_BASE, width))
                    } else {
                        devices.write_virtio(physical - fdt::VIRTIO_MMIO_BASE, width, value);
                        None
                    }
                } else if window(fdt::VIRTIO_GPU_MMIO_BASE, fdt::VIRTIO_MMIO_SIZE) {
                    if load {
                        Some(devices.read_virtio_gpu(physical - fdt::VIRTIO_GPU_MMIO_BASE, width))
                    } else {
                        devices.write_virtio_gpu(
                            physical - fdt::VIRTIO_GPU_MMIO_BASE,
                            width,
                            value,
                        );
                        None
                    }
                } else {
                    self.unmapped += 1;
                    self.abort(address, false, false, !load);
                    return Ok(());
                };
                if let Some(value) = read {
                    bytes[0..8].copy_from_slice(&value.to_le_bytes());
                }
            }
            Err(error) => return Err(Error::Memory(error)),
        }
        if first == width as usize && !self.device_access && self.cache.inline_memory() {
            self.fill_dtlb(address, physical, !load, page_shift);
        }
        if load {
            if self.cpu.vector_dest {
                let lo = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
                let hi = if width == 16 {
                    u64::from_le_bytes(bytes[8..16].try_into().unwrap())
                } else {
                    0
                };
                let bits = (width as u32).min(8) * 8;
                let mask = if bits == 64 {
                    u64::MAX
                } else {
                    (1u64 << bits) - 1
                };
                self.cpu.v[dest as usize] = [lo & mask, hi];
            } else if dest != 31 {
                let value = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
                let bits = width as u32 * 8;
                let kept = if bits == 64 {
                    value
                } else {
                    value & ((1u64 << bits) - 1)
                };
                self.cpu.x[dest as usize] = match signed {
                    SignExtend::None => kept,
                    SignExtend::To32 => {
                        (((kept << (64 - bits)) as i64 >> (64 - bits)) as u64) & 0xffff_ffff
                    }
                    SignExtend::To64 => ((kept << (64 - bits)) as i64 >> (64 - bits)) as u64,
                };
            }
        }
        Ok(())
    }
}

#[cfg(feature = "std")]
impl<M: GuestMemory> Machine<M, volt_compiler::target::HostExecMemory> {
    pub fn new(memory: M) -> Self {
        let inline_memory = !std::env::var_os("VOLT_INLINE_MEMORY").is_some_and(|v| v == "0");
        let m = Self::new_with(memory, volt_compiler::target::HostExecMemory, inline_memory);
        if let Some(reader) = m.memory.code_reader() {
            crate::aarch64::cache::enable_ahead(
                m.cache.shared(),
                reader,
                crate::aarch64::ahead::default_threads(),
            );
        }
        m
    }

    pub fn with_cpu_id(memory: M, cpu_id: u32) -> Self {
        let mut m = Self::new(memory);
        m.cpu_id = cpu_id;
        m
    }
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use alloc::vec;

    use super::*;
    use crate::memory::{PhysicalMemory, Region};

    use volt_compiler::target::HostExecMemory;

    fn machine() -> Machine<PhysicalMemory, HostExecMemory> {
        Machine::new_with(
            PhysicalMemory::new(vec![Region::ram(0x40000000, vec![0; 4096]).unwrap()]).unwrap(),
            HostExecMemory,
            true,
        )
    }

    #[test]
    fn timer_reports_one_rising_edge_per_due_condition() {
        let mut machine = machine();
        machine.cpu.system.cntv_ctl_el0 = 1;
        machine.cpu.system.cntv_cval_el0 = 10;
        machine.cpu.system.cntvct_el0 = 9;
        assert!(!machine.timer_edge());
        machine.cpu.system.cntvct_el0 = 10;
        assert!(machine.timer_edge());
        assert!(!machine.timer_edge());
        machine.cpu.system.cntv_ctl_el0 = 3;
        assert!(!machine.timer_edge());
        machine.cpu.system.cntv_ctl_el0 = 1;
        assert!(machine.timer_edge());
    }

    #[test]
    fn narrow_reads_extend_to_the_selected_register_width() {
        let mut machine = machine();
        machine.memory.write(0x40000000, &[0x80]).unwrap();
        let mut serial = Pl011::new(|_| {});
        let mut gic = Gicv2::default();
        machine.cpu.trap = Trap::Load;
        machine.cpu.load_signed = SignExtend::To64;
        machine
            .access(0x40000000, 1, 0, 0, &mut (&mut serial, &mut gic))
            .unwrap();
        assert_eq!(machine.cpu.x[0], 0xffff_ffff_ffff_ff80);
        machine.cpu.load_signed = SignExtend::To32;
        machine
            .access(0x40000000, 1, 1, 0, &mut (&mut serial, &mut gic))
            .unwrap();
        assert_eq!(machine.cpu.x[1], 0xffff_ff80);
        assert_eq!(machine.cpu.load_signed, SignExtend::None);
    }

    #[test]
    fn unmapped_device_access_enters_guest_data_abort_and_retries_instruction() {
        let mut machine = machine();
        machine.cpu.pc = 0x40000004;
        machine.cpu.system.vbar_el1 = 0x40000800;
        machine.cpu.trap = Trap::Store;
        let mut serial = Pl011::new(|_| {});
        let mut gic = Gicv2::default();
        machine
            .access(0x0b000000, 4, 31, 123, &mut (&mut serial, &mut gic))
            .unwrap();
        assert_eq!(machine.cpu.system.elr_el1, 0x40000000);
        assert_eq!(machine.cpu.system.far_el1, 0x0b000000);
        assert_eq!(machine.cpu.system.esr_el1 >> 26, 0x25);
        assert_ne!(machine.cpu.system.esr_el1 & (1 << 6), 0);
        assert_eq!(machine.cpu.pc, 0x40000a00);
        assert!(machine.faulted);
        assert_eq!(machine.unmapped, 1);
    }

    #[test]
    fn instruction_abort_follows_retired_fetch_prefix_at_the_actual_fault_pc() {
        let mut machine = machine();
        machine.cpu.pc = 0x40000ffc;
        machine.cpu.system.vbar_el1 = 0x40000000;
        machine
            .memory
            .write(0x40000ffc, &0xd2800020u32.to_le_bytes())
            .unwrap(); // movz x0, #1
        machine
            .memory
            .write(0x40000200, &0xd4000002u32.to_le_bytes())
            .unwrap(); // hvc #0 at synchronous vector
        let mut serial = Pl011::new(|_| {});
        let mut gic = Gicv2::default();
        let exit = machine.run(&mut serial, &mut gic).unwrap();
        assert!(matches!(exit, Exit::Psci { function: 1, .. }));
        assert_eq!(machine.cpu.system.elr_el1, 0x40001000);
        assert_eq!(machine.cpu.system.far_el1, 0x40001000);
        assert_eq!(machine.cpu.system.esr_el1 >> 26, 0x21);
        assert_eq!(machine.cpu.system.cntvct_el0, 2);
    }

    #[test]
    fn an_architecturally_undefined_word_raises_undef_after_the_decoded_prefix_ran() {
        let mut machine = machine();
        machine.cpu.pc = 0x40000000;
        machine.cpu.system.vbar_el1 = 0x40000000;
        // movz x0, #1; XNU's TRAP_DEBUGGER word; the guest's synchronous vector.
        for (at, word) in [
            (0x40000000, 0xd2800020u32),
            (0x40000004, 0xe7ffdeff),
            (0x40000200, 0xd4000002),
        ] {
            machine.memory.write(at, &word.to_le_bytes()).unwrap();
        }
        let mut serial = Pl011::new(|_| {});
        let mut gic = Gicv2::default();
        let exit = machine.run(&mut serial, &mut gic).unwrap();
        assert!(matches!(exit, Exit::Psci { function: 1, .. }));
        assert_eq!(machine.cpu.x[0], 1, "the instruction before it ran");
        assert_eq!(
            machine.cpu.system.elr_el1, 0x40000004,
            "the exception is taken at the word"
        );
        assert_eq!(machine.cpu.system.esr_el1 >> 26, 0, "unknown reason");
        assert_ne!(
            machine.cpu.system.esr_el1 & (1 << 25),
            0,
            "32-bit instruction"
        );
    }

    #[test]
    fn the_virtual_timer_is_a_fiq_only_while_every_gate_is_open() {
        // (F masked, forwarded by the GIC, ICC_IGRPEN0, ICC_PMR, timer CTL, expect FIQ)
        let cases = [
            (false, true, 1, 0xff, 1, true),
            (true, true, 1, 0xff, 1, false),
            (false, false, 1, 0xff, 1, false),
            (false, true, 0, 0xff, 1, false),
            (false, true, 1, 0x00, 1, false),
            (false, true, 1, 0xff, 3, false),
        ];
        for (masked, forwarded, group0, pmr, ctl, expect) in cases {
            let mut machine = machine();
            machine.cpu.pc = 0x40000000;
            machine.cpu.system.vbar_el1 = 0x40000000;
            machine.cpu.system.daif = u64::from(masked);
            machine.vtimer_fiq = forwarded.then_some(0);
            machine.cpu.system.icc_igrpen0_el1 = group0;
            machine.cpu.system.icc_pmr_el1 = pmr;
            machine.cpu.system.cntv_ctl_el0 = ctl;
            // The mainline code and the FIQ vector (current EL, SPx: +0x200 + 2 * 0x80)
            // both end in `hvc`; only a taken FIQ sets ELR.
            for at in [0x40000000, 0x40000300] {
                machine
                    .memory
                    .write(at, &0xd4000002u32.to_le_bytes())
                    .unwrap();
            }
            let mut serial = Pl011::new(|_| {});
            let mut gic = Gicv2::default();
            let exit = loop {
                match machine.run(&mut serial, &mut gic).unwrap() {
                    Exit::Timer => continue,
                    other => break other,
                }
            };
            assert!(matches!(exit, Exit::Psci { .. }));
            assert_eq!(
                machine.cpu.system.elr_el1 == 0x40000000,
                expect,
                "masked={masked} forwarded={forwarded} group0={group0} pmr={pmr:#x} ctl={ctl}"
            );
            // `ISR_EL1.F` reports the asserted line whether or not the CPU masks it.
            let asserted = forwarded && group0 == 1 && pmr > 0 && ctl == 1;
            assert_eq!(machine.cpu.system.isr_el1 & (1 << 6) != 0, asserted);
        }
    }

    #[test]
    fn address_translation_reports_the_physical_page_in_par() {
        // `at s1e1r, x0` with the MMU off translates to the same address.
        let mut machine = machine();
        machine.cpu.x[0] = 0x40000123;
        run_to_hvc(&mut machine, &[0xd5087800, HVC]);
        assert_eq!(machine.cpu.system.par_el1 & 1, 0, "no fault");
        assert_eq!(
            machine.cpu.system.par_el1 & 0x0000_ffff_ffff_f000,
            0x40000000
        );
    }

    /// Run guest code at `0x40000000` until it hits the `hvc` that ends it.
    fn run_to_hvc(machine: &mut Machine<PhysicalMemory, HostExecMemory>, words: &[u32]) {
        for (i, word) in words.iter().enumerate() {
            machine
                .memory
                .write(0x40000000 + 4 * i as u64, &word.to_le_bytes())
                .unwrap();
        }
        machine.cpu.pc = 0x40000000;
        let mut serial = Pl011::new(|_| {});
        let mut gic = Gicv2::default();
        assert!(matches!(
            machine.run(&mut serial, &mut gic).unwrap(),
            Exit::Psci { .. }
        ));
    }
    const LDXR_X1_X0: u32 = 0xc85f7c01;
    const STXR_W2_X3_X0: u32 = 0xc8027c03;
    const HVC: u32 = 0xd4000002;
    #[test]
    fn ld1_of_several_registers_loads_every_register_and_post_indexes() {
        // `ld1.2d {v16, v17, v18, v19}, [x10]`, then the same with `, #64`.
        for (word, advance) in [(0x4c402d50, 0), (0x4cdf2d50, 64)] {
            let mut machine = machine();
            machine.cpu.x[10] = 0x40000800;
            for i in 0..8u64 {
                machine
                    .memory
                    .write(0x40000800 + 8 * i, &(11 + i).to_le_bytes())
                    .unwrap();
            }
            run_to_hvc(&mut machine, &[word, HVC]);
            assert_eq!(machine.cpu.v[16], [11, 12]);
            assert_eq!(machine.cpu.v[17], [13, 14]);
            assert_eq!(machine.cpu.v[18], [15, 16]);
            assert_eq!(machine.cpu.v[19], [17, 18]);
            assert_eq!(machine.cpu.x[10], 0x40000800 + advance);
        }
    }

    const LDXP_X9_X21_X8: u32 = 0xc87f5509;
    /// `stxp w11, x19, x10, [x8]`.
    const STXP_W11_X19_X10_X8: u32 = 0xc82b2913;

    #[test]
    fn exclusive_pair_stores_only_while_both_words_are_unchanged() {
        let read_pair = |machine: &mut Machine<PhysicalMemory, HostExecMemory>| {
            let mut bytes = [0u8; 16];
            machine.memory.read(0x40000800, &mut bytes).unwrap();
            [
                u64::from_le_bytes(bytes[..8].try_into().unwrap()),
                u64::from_le_bytes(bytes[8..].try_into().unwrap()),
            ]
        };
        for (interfere, status, stored) in [(false, 0, [30, 40]), (true, 1, [1, 99])] {
            let mut machine = machine();
            machine.cpu.x[8] = 0x40000800;
            machine.cpu.x[19] = 30;
            machine.cpu.x[10] = 40;
            let mut init = [0u8; 16];
            init[..8].copy_from_slice(&1u64.to_le_bytes());
            init[8..].copy_from_slice(&2u64.to_le_bytes());
            machine.memory.write(0x40000800, &init).unwrap();
            run_to_hvc(&mut machine, &[LDXP_X9_X21_X8, HVC]);
            assert_eq!(
                (machine.cpu.x[9], machine.cpu.x[21]),
                (1, 2),
                "ldxp loads both words"
            );
            if interfere {
                // Another agent changes the second word before the store.
                machine
                    .memory
                    .write(0x40000808, &99u64.to_le_bytes())
                    .unwrap();
            }
            run_to_hvc(&mut machine, &[STXP_W11_X19_X10_X8, HVC]);
            assert_eq!(machine.cpu.x[11], status, "interfere = {interfere}");
            assert_eq!(read_pair(&mut machine), stored);
            // The monitor is spent: a second stxp without a new ldxp fails.
            run_to_hvc(&mut machine, &[STXP_W11_X19_X10_X8, HVC]);
            assert_eq!(machine.cpu.x[11], 1);
        }
    }

    #[test]
    fn store_exclusive_succeeds_when_memory_is_unchanged() {
        let mut machine = machine();
        machine.cpu.x[0] = 0x40000800;
        machine.cpu.x[3] = 7;
        machine
            .memory
            .write(0x40000800, &5u64.to_le_bytes())
            .unwrap();
        run_to_hvc(&mut machine, &[LDXR_X1_X0, STXR_W2_X3_X0, HVC]);
        assert_eq!(machine.cpu.x[1], 5, "ldxr loaded the old value");
        assert_eq!(machine.cpu.x[2], 0, "stxr reports success");
        let mut now = [0u8; 8];
        machine.memory.read(0x40000800, &mut now).unwrap();
        assert_eq!(u64::from_le_bytes(now), 7);
    }

    #[test]
    fn store_exclusive_fails_after_another_cpu_writes_the_location() {
        let mut machine = machine();
        machine.cpu.x[0] = 0x40000800;
        machine.cpu.x[3] = 7;
        machine
            .memory
            .write(0x40000800, &5u64.to_le_bytes())
            .unwrap();
        run_to_hvc(&mut machine, &[LDXR_X1_X0, HVC]);
        // Another vCPU (or an inline store) changes the word before our stxr.
        machine
            .memory
            .write(0x40000800, &9u64.to_le_bytes())
            .unwrap();
        run_to_hvc(&mut machine, &[STXR_W2_X3_X0, HVC]);
        assert_eq!(machine.cpu.x[2], 1, "stxr reports failure");
        let mut now = [0u8; 8];
        machine.memory.read(0x40000800, &mut now).unwrap();
        assert_eq!(u64::from_le_bytes(now), 9, "a failed stxr must not store");
        // The reservation is consumed: a second stxr cannot succeed either.
        run_to_hvc(&mut machine, &[STXR_W2_X3_X0, HVC]);
        assert_eq!(machine.cpu.x[2], 1);
    }
}
