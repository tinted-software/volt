use super::{
    compile::{Block, Error, compile_decoded_with_exec, compile_with_exec},
    cpu::Cpu,
    decode::{Instruction, decode},
};
use alloc::{boxed::Box, sync::Arc, vec, vec::Vec};
use core::sync::atomic::{AtomicUsize, Ordering};
use hashbrown::HashMap;
use spin::{Mutex, MutexGuard, Once};
use volt_compiler::target::ExecMemory;

/// Reads guest-physical bytes without any vCPU state, for ahead-of-time workers.
pub trait CodeReader: Send + Sync {
    fn read(&self, physical: u64, out: &mut [u8]) -> bool;
}

/// Optional background pre-compilation hook attached to [`SharedBlocks`].
pub trait AheadCompiler: Send + Sync {
    fn offer_successors(&self, instruction: Instruction, guest_pc: u64, physical_pc: u64);
    fn shutdown(&self);
}

pub(super) const MAX_INSNS: usize = 64;
const DIRECT_SET_BITS: u32 = 13;
const DIRECT_WAYS: usize = 4;
const NO_ENTRY: u32 = u32::MAX;
/// `Entry::epoch` value that matches no `Fetch::translation_epoch`.
const NO_EPOCH: u64 = u64::MAX;

fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

#[derive(Clone, Copy)]
struct HotEntry {
    pc: u64,
    entry: unsafe extern "C" fn(*mut Cpu) -> u64,
    tlb_epoch: u64,
    write_epoch: u64,
    page: u64,
    version: u32,
    modifies_sys: bool,
    fast: bool,
    succ: [u32; 2],
}

pub struct Cache<E: ExecMemory> {
    entries: Vec<Entry<E::Image>>,
    hot: Vec<HotEntry>,
    index: HashMap<(u64, u64), Vec<usize>>,
    /// Set-associative `pc -> entry` table for the hit fast path, `DIRECT_WAYS`
    /// slots per set, newest first. Slots carry the pc so a probe never touches
    /// `entries` unless it matches.
    direct: Box<[DirectSlot]>,
    last_idx: u32,
    /// Where blocks come from on a local miss. Private to this cache unless
    /// built with `with_shared`.
    shared: Arc<SharedBlocks<E>>,
}
impl<E: ExecMemory + Default> Default for Cache<E> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            hot: Vec::new(),
            index: HashMap::new(),
            direct: alloc_direct(),
            last_idx: NO_ENTRY,
            shared: Arc::new(SharedBlocks::new(E::default(), false)),
        }
    }
}
#[derive(Clone, Copy)]
struct DirectSlot {
    pc: u64,
    at: u32,
}
fn alloc_direct() -> Box<[DirectSlot]> {
    let empty = DirectSlot {
        pc: 0,
        at: NO_ENTRY,
    };
    vec![empty; DIRECT_WAYS << DIRECT_SET_BITS].into_boxed_slice()
}
struct Entry<I: volt_compiler::target::ExecImage> {
    pc: u64,
    bytes: Box<[u8]>,
    block: Arc<Block<I>>,
    /// True when the block is fully determined by its own bytes: it ended at a
    /// terminator or the instruction cap, and stays inside one 4 KiB page. A
    /// hit can then be validated by re-reading and comparing just those bytes,
    /// without decoding, and cannot differ from what a fresh scan would build.
    fast: bool,
    /// Physical page and write-tracker version the block was last validated
    /// against. Only set when the memory provides a `CodeTracker`.
    key: Option<(u64, u32)>,
    /// `Fetch::translation_epoch` at the time `key` was last confirmed. While
    /// it is unchanged `pc` still maps to `key`'s page, so a hit needs only the
    /// page version, not a fresh address translation.
    epoch: u64,
}
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock()
}

type BlockMap<I> = Mutex<HashMap<(u64, u64), Vec<Arc<Slot<I>>>>>;

/// Compiled blocks shared by every vCPU.
pub struct SharedBlocks<E: ExecMemory> {
    exec: E,
    inline_memory: bool,
    map: BlockMap<E::Image>,
    compiled: AtomicUsize,
    /// Optional background compilation hook.
    ahead: Once<Arc<dyn AheadCompiler>>,
}

impl<E: ExecMemory> Drop for SharedBlocks<E> {
    fn drop(&mut self) {
        if let Some(ahead) = self.ahead.get() {
            ahead.shutdown();
        }
    }
}

struct Slot<I: volt_compiler::target::ExecImage> {
    bytes: Box<[u8]>,
    block: Mutex<Option<Arc<Block<I>>>>,
}

impl<E: ExecMemory> SharedBlocks<E> {
    pub fn new(exec: E, inline_memory: bool) -> Self {
        Self {
            exec,
            inline_memory,
            map: Mutex::new(HashMap::new()),
            compiled: AtomicUsize::new(0),
            ahead: Once::new(),
        }
    }
    pub fn exec(&self) -> &E {
        &self.exec
    }
    /// Attach a background compiler. Does nothing if already set.
    pub fn attach_ahead(&self, ahead: Arc<dyn AheadCompiler>) {
        self.ahead.call_once(|| ahead);
    }
    fn ahead(&self) -> Option<&Arc<dyn AheadCompiler>> {
        self.ahead.get()
    }
    /// Number of blocks compiled so far (not the number of lookups).
    pub fn compiled(&self) -> usize {
        self.compiled.load(Ordering::Relaxed)
    }
    pub fn inline_memory(&self) -> bool {
        self.inline_memory
    }
    pub fn get(&self, pc: u64, bytes: &[u8]) -> Result<Arc<Block<E::Image>>, Error> {
        self.get_with_origin(pc, bytes, None)
            .map(|(block, _)| block)
    }

    pub fn get_decoded(
        &self,
        pc: u64,
        bytes: &[u8],
        decoded: &[Instruction],
    ) -> Result<Arc<Block<E::Image>>, Error> {
        self.get_with_origin(pc, bytes, Some(decoded))
            .map(|(block, _)| block)
    }

    /// Look up or compile `(pc, bytes)`, returning `(block, compiled_here)`.
    #[allow(clippy::type_complexity)]
    pub fn get_with_origin(
        &self,
        pc: u64,
        bytes: &[u8],
        decoded: Option<&[Instruction]>,
    ) -> Result<(Arc<Block<E::Image>>, bool), Error> {
        let key = (pc, hash_bytes(bytes));
        let slot = {
            let mut map = lock(&self.map);
            let bucket = map.entry(key).or_default();
            match bucket.iter().find(|slot| slot.bytes.as_ref() == bytes) {
                Some(slot) => slot.clone(),
                None => {
                    let slot = Arc::new(Slot {
                        bytes: bytes.into(),
                        block: Mutex::new(None),
                    });
                    bucket.push(slot.clone());
                    slot
                }
            }
        };
        let mut compiled = lock(&slot.block);
        if let Some(block) = &*compiled {
            return Ok((block.clone(), false));
        }
        // A failed compile leaves the slot empty, so the next request retries.
        let compiled_block = match decoded {
            Some(insns) => compile_decoded_with_exec(&self.exec, pc, insns, self.inline_memory)?,
            None => compile_with_exec(&self.exec, pc, bytes, self.inline_memory)?,
        };
        let block = Arc::new(compiled_block);
        self.compiled.fetch_add(1, Ordering::Relaxed);
        *compiled = Some(block.clone());
        Ok((block, true))
    }
}

/// Source of instruction bytes for the cache.
pub trait Fetch {
    /// Read `out.len()` bytes of code at virtual address `at`.
    fn fetch(&mut self, cpu: &Cpu, at: u64, out: &mut [u8]) -> Result<usize, Error>;
    /// Identify the physical code page behind `pc` for write tracking: the
    /// page number and its current version. With `watch`, start tracking the
    /// page first (call before fetching the bytes). `None` if untracked or if
    /// `pc` cannot be fetched; the cache then validates by content instead.
    fn code_key(&mut self, _cpu: &mut Cpu, _pc: u64, _watch: bool) -> Option<(u64, u32)> {
        None
    }
    /// A value that changes whenever some virtual-to-physical code mapping
    /// may have changed. A `code_key` taken under the same epoch still names
    /// the page `pc` fetches from. `None` (the default) means no such promise,
    /// so every hit re-derives its key through `code_key`.
    fn translation_epoch(&self) -> Option<u64> {
        None
    }
    /// Current write-tracker version of physical code page `page`.
    fn page_version(&self, _page: u64) -> Option<u32> {
        None
    }
    /// Global watched-page write epoch (Acquire).
    fn write_epoch(&self) -> Option<u64> {
        None
    }
    /// Global watched-page write epoch (Relaxed) for burst validation.
    fn write_epoch_relaxed(&self) -> Option<u64> {
        None
    }
}
struct Plain<F>(F);
impl<F: FnMut(&Cpu, u64, &mut [u8]) -> Result<usize, Error>> Fetch for Plain<F> {
    fn fetch(&mut self, cpu: &Cpu, at: u64, out: &mut [u8]) -> Result<usize, Error> {
        (self.0)(cpu, at, out)
    }
}
/// Index of the first slot of `pc`'s set.
fn set_base(pc: u64) -> usize {
    let word = pc >> 2;
    (((word ^ (word >> DIRECT_SET_BITS)) as usize) & ((1 << DIRECT_SET_BITS) - 1)) * DIRECT_WAYS
}
impl<E: ExecMemory> Cache<E> {
    pub fn new(exec: E) -> Self {
        Self::with_shared(Arc::new(SharedBlocks::new(exec, false)))
    }
    /// Whether blocks from this cache read `Cpu::dtlb`.
    pub fn inline_memory(&self) -> bool {
        self.shared.inline_memory()
    }
    /// A cache whose blocks access memory through `Cpu::dtlb` when possible.
    /// Only valid when something fills `Cpu::dtlb` (the system machine does).
    pub fn with_inline_memory(exec: E) -> Self {
        Self::with_shared(Arc::new(SharedBlocks::new(exec, true)))
    }
    /// A per-vCPU cache backed by blocks shared with other vCPUs.
    pub fn with_shared(shared: Arc<SharedBlocks<E>>) -> Self {
        Self {
            entries: Vec::new(),
            hot: Vec::new(),
            index: HashMap::new(),
            direct: alloc_direct(),
            last_idx: NO_ENTRY,
            shared,
        }
    }
    pub fn shared(&self) -> &Arc<SharedBlocks<E>> {
        &self.shared
    }
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    pub fn get_or_compile(&mut self, pc: u64, bytes: &[u8]) -> Result<&Block<E::Image>, Error> {
        let at = self.lookup_or_compile(pc, bytes, None)?;
        Ok(&self.entries[at].block)
    }
    fn lookup_or_compile(
        &mut self,
        pc: u64,
        bytes: &[u8],
        decoded: Option<&[Instruction]>,
    ) -> Result<usize, Error> {
        let key = (pc, hash_bytes(bytes));
        if let Some(bucket) = self.index.get(&key) {
            for &at in bucket {
                if self.entries[at].bytes.as_ref() == bytes {
                    return Ok(at);
                }
            }
        }
        let (block, compiled_here) = self.shared.get_with_origin(pc, bytes, decoded)?;
        // Another thread may have written this block's code; make sure this
        // thread fetches the new instructions. When compiled here, `map_code`
        // already executed `sync_icache` on this thread.
        if !compiled_here {
            self.shared.exec().instruction_barrier();
        }
        let at = self.entries.len();
        self.hot.push(HotEntry {
            pc,
            entry: block.entry,
            tlb_epoch: NO_EPOCH,
            write_epoch: NO_EPOCH,
            page: 0,
            version: 0,
            modifies_sys: block.meta.modifies_sys,
            fast: false,
            succ: [NO_ENTRY, NO_ENTRY],
        });
        self.entries.push(Entry {
            pc,
            bytes: bytes.into(),
            block,
            fast: false,
            key: None,
            epoch: NO_EPOCH,
        });
        self.index.entry(key).or_default().push(at);
        Ok(at)
    }
    fn find_direct(&self, pc: u64) -> u32 {
        let set = &self.direct[set_base(pc)..][..DIRECT_WAYS];
        for slot in set {
            if slot.pc == pc && slot.at != NO_ENTRY {
                return slot.at;
            }
        }
        NO_ENTRY
    }
    /// Make `at` the newest slot of `pc`'s set, replacing any slot already
    /// holding `pc` or else the oldest.
    fn insert_direct(&mut self, pc: u64, at: u32) {
        let set = &mut self.direct[set_base(pc)..][..DIRECT_WAYS];
        let way = set
            .iter()
            .position(|slot| slot.pc == pc && slot.at != NO_ENTRY)
            .unwrap_or(DIRECT_WAYS - 1);
        set.copy_within(..way, 1);
        set[0] = DirectSlot { pc, at };
    }
    #[inline(always)]
    fn record_chain(&mut self, at: u32) {
        if self.last_idx != NO_ENTRY {
            let s0 = self.hot[self.last_idx as usize].succ[0];
            if s0 != at {
                self.hot[self.last_idx as usize].succ = [at, s0];
            }
        }
        self.last_idx = at;
    }

    pub fn run_burst<T: Fetch>(
        &mut self,
        cpu: &mut Cpu,
        fetch: &mut T,
        trace: &mut [crate::system::machine::TraceEntry; 512],
        blocks_run: &mut u64,
        watch_timer: bool,
        budget: usize,
    ) -> Result<usize, Error> {
        let Some(cur_tlb_epoch) = fetch.translation_epoch() else {
            trace[*blocks_run as usize & 511] = crate::system::machine::TraceEntry {
                pc: cpu.pc,
                sp: cpu.sp,
            };
            self.run_block_with(cpu, fetch)?;
            *blocks_run += 1;
            return Ok(1);
        };
        let Some(_) = fetch.write_epoch() else {
            trace[*blocks_run as usize & 511] = crate::system::machine::TraceEntry {
                pc: cpu.pc,
                sp: cpu.sp,
            };
            self.run_block_with(cpu, fetch)?;
            *blocks_run += 1;
            return Ok(1);
        };

        let mut pc = cpu.pc;
        let cval = cpu.system.cntv_cval_el0;
        cpu.trap = super::cpu::Trap::None;
        let mut ran = 0usize;

        while ran < budget {
            let mut hit = NO_ENTRY;
            if self.last_idx != NO_ENTRY {
                let succ = self.hot[self.last_idx as usize].succ;
                if succ[0] != NO_ENTRY && self.hot[succ[0] as usize].pc == pc {
                    hit = succ[0];
                } else if succ[1] != NO_ENTRY && self.hot[succ[1] as usize].pc == pc {
                    hit = succ[1];
                    self.hot[self.last_idx as usize].succ = [hit, succ[0]];
                }
            }
            if hit == NO_ENTRY {
                let cand = self.find_direct(pc);
                if cand != NO_ENTRY && self.hot[cand as usize].pc == pc {
                    hit = cand;
                    if self.last_idx != NO_ENTRY {
                        let s0 = self.hot[self.last_idx as usize].succ[0];
                        if s0 != hit {
                            self.hot[self.last_idx as usize].succ = [hit, s0];
                        }
                    }
                }
            }
            if hit != NO_ENTRY {
                let h = &mut self.hot[hit as usize];
                if h.fast && h.tlb_epoch == cur_tlb_epoch {
                    let relaxed_we = fetch.write_epoch_relaxed().unwrap_or(NO_EPOCH);
                    let valid = if h.write_epoch == relaxed_we {
                        true
                    } else {
                        let cur_we = fetch.write_epoch().unwrap_or(NO_EPOCH);
                        if fetch.page_version(h.page) == Some(h.version) {
                            h.write_epoch = cur_we;
                            true
                        } else {
                            false
                        }
                    };
                    if valid {
                        trace[*blocks_run as usize & 511] =
                            crate::system::machine::TraceEntry { pc, sp: cpu.sp };
                        *blocks_run += 1;
                        ran += 1;
                        let entry = h.entry;
                        let modifies_sys = h.modifies_sys;
                        pc = unsafe { entry(cpu) };
                        self.last_idx = hit;
                        if cpu.trap != super::cpu::Trap::None || modifies_sys {
                            cpu.pc = pc;
                            return Ok(ran);
                        }
                        if watch_timer && cpu.system.cntvct_el0 >= cval {
                            cpu.pc = pc;
                            return Ok(ran);
                        }
                        continue;
                    }
                }
            }
            cpu.pc = pc;
            trace[*blocks_run as usize & 511] =
                crate::system::machine::TraceEntry { pc, sp: cpu.sp };
            self.run_block_with(cpu, fetch)?;
            *blocks_run += 1;
            return Ok(ran + 1);
        }
        cpu.pc = pc;
        Ok(ran)
    }

    pub fn run_block<F>(&mut self, cpu: &mut Cpu, fetch: F) -> Result<u64, Error>
    where
        F: FnMut(&Cpu, u64, &mut [u8]) -> Result<usize, Error>,
    {
        self.run_block_with(cpu, &mut Plain(fetch))
    }
    pub fn run_block_with<T: Fetch>(&mut self, cpu: &mut Cpu, fetch: &mut T) -> Result<u64, Error> {
        let pc = cpu.pc;
        // Fast path. Any failure or mismatch falls through to the full scan,
        // which reports faults and handles changed code exactly as before.
        let candidate = self.find_direct(pc);
        if candidate != NO_ENTRY {
            let at = candidate as usize;
            if self.entries[at].pc == pc && self.entries[at].fast {
                // 1. Tracked memory: the block is valid while its page's write
                //    version is unchanged. No fetch, no compare. Under an
                //    unchanged translation epoch even the address translation
                //    is skipped.
                let epoch = fetch.translation_epoch().unwrap_or(NO_EPOCH);
                if epoch != NO_EPOCH
                    && self.entries[at].epoch == epoch
                    && let Some((page, version)) = self.entries[at].key
                {
                    let we = fetch.write_epoch().unwrap_or(NO_EPOCH);
                    if fetch.page_version(page) == Some(version) {
                        self.hot[at].write_epoch = we;
                        self.record_chain(candidate);
                        return Ok(self.entries[at].block.run(cpu));
                    }
                }
                let we = fetch.write_epoch().unwrap_or(NO_EPOCH);
                if let Some(now) = fetch.code_key(cpu, pc, false)
                    && self.entries[at].key == Some(now)
                {
                    self.entries[at].epoch = epoch;
                    self.hot[at].tlb_epoch = epoch;
                    self.hot[at].write_epoch = we;
                    self.record_chain(candidate);
                    return Ok(self.entries[at].block.run(cpu));
                }
                // 2. Otherwise (untracked memory, or the page was written):
                //    refetch the stored length and compare the bytes. On a match
                //    the entry is still valid and gets the fresh version.
                let watched = fetch.code_key(cpu, pc, true);
                let we = fetch.write_epoch().unwrap_or(NO_EPOCH);
                let len = self.entries[at].bytes.len();
                let mut bytes = [0u8; MAX_INSNS * 4];
                let room = &mut bytes[..len];
                if matches!(fetch.fetch(cpu, pc, room), Ok(n) if n == len)
                    && room == self.entries[at].bytes.as_ref()
                {
                    self.entries[at].key = watched;
                    self.entries[at].epoch = epoch;
                    if let Some((page, version)) = watched {
                        self.hot[at].page = page;
                        self.hot[at].version = version;
                        self.hot[at].tlb_epoch = epoch;
                        self.hot[at].write_epoch = we;
                    }
                    self.record_chain(candidate);
                    return Ok(self.entries[at].block.run(cpu));
                }
            }
        }
        // Slow path. Watch the page BEFORE reading any bytes so a concurrent
        // write can only ever make the recorded version stale, never the bytes.
        let watched = fetch.code_key(cpu, pc, true);
        let we = fetch.write_epoch().unwrap_or(NO_EPOCH);
        let mut bytes = [0u8; MAX_INSNS * 4];
        let mut decoded = [Instruction::Nop; MAX_INSNS];
        let mut decoded_len = 0usize;
        let mut count = 0usize;
        let mut complete = false;
        let mut last = None;
        for n in 0..MAX_INSNS {
            let at = cpu
                .pc
                .checked_add(count as u64)
                .ok_or(Error::AddressOverflow)?;
            let room = &mut bytes[count..count + 4];
            let length = match fetch.fetch(cpu, at, room) {
                Ok(l) => l,
                Err(_) if count > 0 => break,
                Err(e) => return Err(e),
            };
            if length != 4 {
                return Err(Error::InvalidInstructionLength);
            }
            count += 4;
            let word = u32::from_le_bytes(room.try_into().unwrap());
            let instruction = match decode(word) {
                Ok(insn) => insn,
                // Run the decoded prefix first: the undecodable word then heads the
                // next block, where it is reported at its own address.
                Err(_) if count > 4 => {
                    count -= 4;
                    break;
                }
                Err(_) => {
                    // Architecturally undefined words are the guest's to handle.
                    #[cfg(test)]
                    if !super::decode::is_undefined(word) {
                        std::eprintln!("cache decode failure at pc {at:x}: word {word:08x}");
                    }
                    return Err(Error::Decode { word, pc: at });
                }
            };
            decoded[decoded_len] = instruction;
            decoded_len += 1;
            last = Some((instruction, at));
            if instruction.terminates_with(self.shared.inline_memory()) {
                complete = true;
                break;
            }
            // Never straddle a page: a block inside one page is validated by
            // that page's version alone, and the next page is translated and
            // checked when its own block starts.
            complete = n + 1 == MAX_INSNS || (pc + count as u64) & 0xfff == 0;
            if complete {
                break;
            }
        }
        let known = self.entries.len();
        let at = self.lookup_or_compile(pc, &bytes[..count], Some(&decoded[..decoded_len]))?;
        if complete && (pc & 0xfff) + count as u64 <= 0x1000 {
            let epoch = fetch.translation_epoch().unwrap_or(NO_EPOCH);
            self.entries[at].fast = true;
            self.entries[at].key = watched;
            self.entries[at].epoch = epoch;
            if let Some((page, version)) = watched {
                self.hot[at].fast = true;
                self.hot[at].page = page;
                self.hot[at].version = version;
                self.hot[at].tlb_epoch = epoch;
                self.hot[at].write_epoch = we;
            }
            self.insert_direct(pc, at as u32);
            // A block this cache has not seen: have spare cores build what can follow.
            if self.entries.len() > known
                && let (Some(ahead), Some((page, _)), Some((last, last_pc))) =
                    (self.shared.ahead(), watched, last)
            {
                ahead.offer_successors(last, last_pc, (page << 12) | (last_pc & 0xfff));
            }
        }
        self.record_chain(at as u32);
        Ok(self.entries[at].block.run(cpu))
    }
}

#[cfg(feature = "std")]
pub type HostCache = Cache<volt_compiler::target::HostExecMemory>;

#[cfg(feature = "std")]
pub type HostSharedBlocks = SharedBlocks<volt_compiler::target::HostExecMemory>;

#[cfg(feature = "std")]
pub fn new_shared(inline_memory: bool) -> HostSharedBlocks {
    SharedBlocks::new(volt_compiler::target::HostExecMemory, inline_memory)
}

#[cfg(feature = "std")]
pub fn enable_ahead(shared: &Arc<HostSharedBlocks>, reader: Arc<dyn CodeReader>, threads: usize) {
    if threads > 0 {
        let ahead = super::ahead::Ahead::start(shared, reader, threads);
        shared.attach_ahead(ahead);
    }
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::super::compile::Error;
    use super::super::cpu::Cpu;
    use super::Fetch;
    use alloc::sync::Arc;
    use alloc::vec;
    use alloc::vec::Vec;
    use volt_compiler::target::HostExecMemory;
    type Cache = super::Cache<HostExecMemory>;
    type SharedBlocks = super::SharedBlocks<HostExecMemory>;
    #[test]
    fn cached_code_is_refetched_and_permission_checked() {
        let mut cache = Cache::default();
        let mut cpu = Cpu::default();
        cpu.pc = 0x1000;
        cache
            .run_block(&mut cpu, |_, _, out| {
                out.copy_from_slice(&0xd4000001u32.to_le_bytes());
                Ok(4)
            })
            .unwrap();
        assert_eq!(cache.len(), 1);
        cpu.pc = 0x1000;
        let error = cache
            .run_block(&mut cpu, |_, at, _| {
                Err(Error::Memory(crate::memory::MemoryError::AccessFault {
                    address: at,
                    length: 4,
                }))
            })
            .unwrap_err();
        assert!(matches!(error, Error::Memory(_)));
        assert_eq!(cpu.pc, 0x1000);
        assert_eq!(cache.len(), 1);
    }
    #[test]
    fn mutated_code_gets_distinct_translation() {
        let mut cache = Cache::default();
        let mut cpu = Cpu::default();
        let svc = 0xd4000001u32.to_le_bytes();
        let brk = 0xd4200020u32.to_le_bytes();
        cache.get_or_compile(0, &svc).unwrap().run(&mut cpu);
        assert_eq!(cpu.trap, super::super::cpu::Trap::Svc);
        cache.get_or_compile(0, &brk).unwrap().run(&mut cpu);
        assert_eq!(cpu.trap, super::super::cpu::Trap::Brk);
        assert_eq!(cache.len(), 2);
    }
    #[test]
    fn fetch_limit_counts_exactly_sixty_four_instructions() {
        let mut cache = Cache::default();
        let mut cpu = Cpu::default();
        let mut calls = 0;
        let next = cache
            .run_block(&mut cpu, |_, at, out| {
                assert_eq!(at, calls * 4);
                calls += 1;
                out.copy_from_slice(&0xd503201fu32.to_le_bytes());
                Ok(4)
            })
            .unwrap();
        assert_eq!(calls, 64);
        assert_eq!(next, 256);
        assert_eq!(cpu.system.cntvct_el0, 64);
    }
    fn serve(
        code: &[u32],
        calls: &mut u32,
    ) -> impl FnMut(&Cpu, u64, &mut [u8]) -> Result<usize, Error> {
        let code = code.to_vec();
        let base = 0x1000u64;
        move |_, at, out| {
            *calls += 1;
            for (i, chunk) in out.chunks_exact_mut(4).enumerate() {
                let word = code[((at - base) / 4) as usize + i];
                chunk.copy_from_slice(&word.to_le_bytes());
            }
            Ok(out.len())
        }
    }
    #[test]
    fn hit_uses_one_fetch_and_detects_changed_code() {
        let mut cache = Cache::default();
        let mut cpu = Cpu::default();
        let svc = 0xd4000001u32;
        let brk = 0xd4200020u32;
        let nop = 0xd503201fu32;
        let mut calls = 0;
        cpu.pc = 0x1000;
        cache
            .run_block(&mut cpu, serve(&[nop, nop, svc], &mut calls))
            .unwrap();
        assert_eq!(calls, 3);
        calls = 0;
        cpu.pc = 0x1000;
        cache
            .run_block(&mut cpu, serve(&[nop, nop, svc], &mut calls))
            .unwrap();
        assert_eq!(calls, 1, "hit should be a single validating fetch");
        assert_eq!(cache.len(), 1);
        // Same pc, changed bytes: must recompile, not reuse the stale block.
        calls = 0;
        cpu.pc = 0x1000;
        cache
            .run_block(&mut cpu, serve(&[nop, nop, brk], &mut calls))
            .unwrap();
        assert_eq!(cpu.trap, super::super::cpu::Trap::Brk);
        assert_eq!(cache.len(), 2);
    }
    #[test]
    fn blocks_end_at_the_page_boundary_and_hit_the_fast_path() {
        let mut cache = Cache::default();
        let mut cpu = Cpu::default();
        let nop = 0xd503201fu32.to_le_bytes();
        let mut fetched = Vec::new();
        for _ in 0..2 {
            // Two nops reach the end of the page; the block must not read past it.
            cpu.pc = 0x1ff8;
            let next = cache
                .run_block(&mut cpu, |_, at, out| {
                    fetched.push(at);
                    out.chunks_exact_mut(4)
                        .for_each(|w| w.copy_from_slice(&nop));
                    Ok(out.len())
                })
                .unwrap();
            assert_eq!(next, 0x2000);
        }
        // First run scans two instructions; the second revalidates with one fetch.
        assert_eq!(fetched, [0x1ff8, 0x1ffc, 0x1ff8]);
        assert_eq!(cache.len(), 1);
    }
    /// Identity-mapped fetch over guest memory, counting byte fetches.
    struct Ram<M: crate::memory::GuestMemory> {
        memory: M,
        fetches: u32,
    }
    impl<M: crate::memory::GuestMemory> Fetch for Ram<M> {
        fn fetch(&mut self, _: &Cpu, at: u64, out: &mut [u8]) -> Result<usize, Error> {
            self.fetches += 1;
            self.memory.read(at, out).map_err(Error::Memory)?;
            Ok(out.len())
        }
        fn code_key(&mut self, _: &mut Cpu, pc: u64, watch: bool) -> Option<(u64, u32)> {
            let tracker = self.memory.code_tracker()?;
            let page = pc >> 12;
            Some((
                page,
                if watch {
                    tracker.watch(page)?
                } else {
                    tracker.version(page)?
                },
            ))
        }
    }
    fn ram() -> crate::memory::PhysicalMemory {
        use crate::memory::{PhysicalMemory, Region};
        PhysicalMemory::new(vec![Region::ram(0x1000, vec![0; 0x3000]).unwrap()]).unwrap()
    }
    fn words(memory: &mut impl crate::memory::GuestMemory, at: u64, code: &[u32]) {
        let bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
        memory.write(at, &bytes).unwrap();
    }
    const NOP: u32 = 0xd503201f;
    const SVC: u32 = 0xd4000001;
    const BRK: u32 = 0xd4200020;

    #[test]
    fn tracked_hit_does_no_fetch_and_code_writes_invalidate() {
        use crate::memory::GuestMemory;
        let mut source = Ram {
            memory: ram(),
            fetches: 0,
        };
        words(&mut source.memory, 0x1000, &[NOP, NOP, SVC]);
        let mut cache = Cache::default();
        let mut cpu = Cpu::default();
        let run = |cache: &mut Cache, cpu: &mut Cpu, source: &mut Ram<_>| {
            cpu.pc = 0x1000;
            source.fetches = 0;
            cache.run_block_with(cpu, source).unwrap();
            source.fetches
        };
        assert_eq!(run(&mut cache, &mut cpu, &mut source), 3, "miss scans");
        assert_eq!(
            run(&mut cache, &mut cpu, &mut source),
            0,
            "hit does not fetch"
        );
        // Write to a different page: still no fetch.
        source.memory.write(0x2000, &[1]).unwrap();
        assert_eq!(run(&mut cache, &mut cpu, &mut source), 0);
        // Data write to the same page, code bytes unchanged: one revalidation
        // fetch, same block, then back to zero.
        source.memory.write(0x1800, &[1]).unwrap();
        assert_eq!(run(&mut cache, &mut cpu, &mut source), 1);
        assert_eq!(cache.len(), 1);
        assert_eq!(run(&mut cache, &mut cpu, &mut source), 0);
        // Code write: must run the new code.
        words(&mut source.memory, 0x1008, &[BRK]);
        run(&mut cache, &mut cpu, &mut source);
        assert_eq!(cpu.trap, super::super::cpu::Trap::Brk);
        assert_eq!(cache.len(), 2);
    }
    #[test]
    fn writes_through_another_shared_handle_invalidate() {
        use crate::memory::{GuestMemory, SharedMemory};
        let shared = SharedMemory::new(ram());
        let mut writer = shared.clone();
        let mut source = Ram {
            memory: shared,
            fetches: 0,
        };
        writer.write(0x1000, &SVC.to_le_bytes()).unwrap();
        let mut cache = Cache::default();
        let mut cpu = Cpu::default();
        cpu.pc = 0x1000;
        cache.run_block_with(&mut cpu, &mut source).unwrap();
        assert_eq!(cpu.trap, super::super::cpu::Trap::Svc);
        // Another vCPU rewrites the code.
        writer.write(0x1000, &BRK.to_le_bytes()).unwrap();
        cpu.pc = 0x1000;
        cache.run_block_with(&mut cpu, &mut source).unwrap();
        assert_eq!(cpu.trap, super::super::cpu::Trap::Brk);
    }
    #[test]
    fn caches_sharing_blocks_compile_each_block_once() {
        let shared = Arc::new(SharedBlocks::new(HostExecMemory, false));
        let mut a = Cache::with_shared(shared.clone());
        let mut b = Cache::with_shared(shared.clone());
        let svc = 0xd4000001u32.to_le_bytes();
        let brk = 0xd4200020u32.to_le_bytes();
        let mut cpu = Cpu::default();
        a.get_or_compile(0x1000, &svc).unwrap().run(&mut cpu);
        assert_eq!(cpu.trap, super::super::cpu::Trap::Svc);
        b.get_or_compile(0x1000, &svc).unwrap().run(&mut cpu);
        assert_eq!(
            shared.compiled(),
            1,
            "second cache reuses the first's block"
        );
        // Different bytes at the same pc are a different block.
        b.get_or_compile(0x1000, &brk).unwrap().run(&mut cpu);
        assert_eq!(cpu.trap, super::super::cpu::Trap::Brk);
        assert_eq!(shared.compiled(), 2);
        // Each cache still counts its own entries.
        assert_eq!((a.len(), b.len()), (1, 2));
    }
    #[test]
    fn concurrent_requests_for_one_block_compile_it_once() {
        let shared = Arc::new(SharedBlocks::new(HostExecMemory, false));
        let svc = 0xd4000001u32.to_le_bytes();
        std::thread::scope(|scope| {
            for _ in 0..8 {
                let shared = shared.clone();
                scope.spawn(move || {
                    let mut cache = Cache::with_shared(shared);
                    let mut cpu = Cpu::default();
                    cache.get_or_compile(0x2000, &svc).unwrap().run(&mut cpu);
                    assert_eq!(cpu.trap, super::super::cpu::Trap::Svc);
                });
            }
        });
        assert_eq!(shared.compiled(), 1);
    }
}
