//! Zero-copy `#![no_std]` NVIDIA GSP CPU Sequencer (`RpcFunction::GspRunCpuSequencer`).
//!
//! During boot, GSP firmware sends a sequence of MMIO register operations and delays
//! for the host CPU to execute on its behalf (e.g., SEC2/GSP core reset, WPR handoff).

use volt_core::{ByteView, Error, Result};
use volt_hal::{Clock, MmioRegion};

/// Header of `RpcFunction::GspRunCpuSequencer` (`rpc_run_cpu_sequencer_v17_00`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CpuSequencerHeader {
    pub buffer_size_dwords: u32,
    pub cmd_index: u32,
    pub reg_save_area: [u32; 8],
}

impl CpuSequencerHeader {
    pub const SIZE: usize = 40;

    pub fn decode(view: &mut ByteView<'_>) -> Result<Self> {
        let buffer_size_dwords = view.read_u32_le()?;
        let cmd_index = view.read_u32_le()?;
        let mut reg_save_area = [0u32; 8];
        for slot in &mut reg_save_area {
            *slot = view.read_u32_le()?;
        }
        Ok(Self {
            buffer_size_dwords,
            cmd_index,
            reg_save_area,
        })
    }
}

/// Decoded zero-copy CPU sequencer command (`GSP_SEQ_BUF_OPCODE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeqCmd {
    /// Opcode 0: Write `val` to BAR0 register `addr`.
    RegWrite { addr: u32, val: u32 },
    /// Opcode 1: Read-modify-write `addr`: `(old & !mask) | (val & mask)`.
    RegModify { addr: u32, mask: u32, val: u32 },
    /// Opcode 2: Poll `addr` until `(read(addr) & mask) == val` or `timeout_us` elapses.
    RegPoll {
        addr: u32,
        mask: u32,
        val: u32,
        timeout_us: u32,
        error: u32,
    },
    /// Opcode 3: Delay for `val_us` microseconds.
    DelayUs { val_us: u32 },
    /// Opcode 4: Read `addr` and store into `reg_save_area[index]`.
    RegStore { addr: u32, index: u32 },
    /// Opcode 5: Reset GSP/SEC2 core.
    CoreReset,
    /// Opcode 6: Start GSP/SEC2 core.
    CoreStart,
    /// Opcode 7: Wait for core halt.
    CoreWaitForHalt,
    /// Opcode 8: Resume GSP/SEC2 core.
    CoreResume,
}

impl SeqCmd {
    /// Decodes one command from a `ByteView` over the sequencer command buffer.
    pub fn decode(view: &mut ByteView<'_>) -> Result<Self> {
        let opcode = view.read_u32_le()?;
        match opcode {
            0 => Ok(Self::RegWrite {
                addr: view.read_u32_le()?,
                val: view.read_u32_le()?,
            }),
            1 => Ok(Self::RegModify {
                addr: view.read_u32_le()?,
                mask: view.read_u32_le()?,
                val: view.read_u32_le()?,
            }),
            2 => Ok(Self::RegPoll {
                addr: view.read_u32_le()?,
                mask: view.read_u32_le()?,
                val: view.read_u32_le()?,
                timeout_us: view.read_u32_le()?,
                error: view.read_u32_le()?,
            }),
            3 => Ok(Self::DelayUs {
                val_us: view.read_u32_le()?,
            }),
            4 => Ok(Self::RegStore {
                addr: view.read_u32_le()?,
                index: view.read_u32_le()?,
            }),
            5 => Ok(Self::CoreReset),
            6 => Ok(Self::CoreStart),
            7 => Ok(Self::CoreWaitForHalt),
            8 => Ok(Self::CoreResume),
            _ => Err(Error::InvalidEncoding),
        }
    }
}

/// Executes a `GspRunCpuSequencer` payload stream directly against `bar0` and `clock`
/// with zero heap allocation and energy-efficient polling.
///
/// Returns the updated `CpuSequencerHeader` (including any `RegStore` results).
pub fn execute_cpu_sequencer<M: MmioRegion, C: Clock>(
    payload: &[u8],
    bar0: &M,
    clock: &C,
) -> Result<CpuSequencerHeader> {
    let mut view = ByteView::new(payload);
    let mut header = CpuSequencerHeader::decode(&mut view)?;
    if header.buffer_size_dwords == 0 || header.cmd_index >= header.buffer_size_dwords {
        return Err(Error::InvalidEncoding);
    }
    let cmd_bytes = (header.cmd_index as usize)
        .checked_mul(4)
        .ok_or(Error::InvalidEncoding)?;
    let cmd_slice = view.read_bytes(cmd_bytes)?;
    let mut cmd_view = ByteView::new(cmd_slice);

    while !cmd_view.is_empty() {
        match SeqCmd::decode(&mut cmd_view)? {
            SeqCmd::RegWrite { addr, val } => {
                bar0.write32(addr as usize, val)?;
            }
            SeqCmd::RegModify { addr, mask, val } => {
                let cur = bar0.read32(addr as usize)?;
                let next = (cur & !mask) | (val & mask);
                bar0.write32(addr as usize, next)?;
            }
            SeqCmd::RegPoll {
                addr,
                mask,
                val,
                timeout_us,
                error: _,
            } => {
                let deadline = clock
                    .now_ns()
                    .saturating_add(u64::from(timeout_us).saturating_mul(1_000));
                let mut backoff_us = 5u32;
                loop {
                    let cur = bar0.read32(addr as usize)?;
                    if (cur & mask) == (val & mask) {
                        break;
                    }
                    if clock.now_ns() >= deadline {
                        return Err(Error::TimedOut);
                    }
                    if backoff_us <= 20 {
                        clock.delay_us(backoff_us);
                    } else {
                        clock.sleep_us(backoff_us);
                    }
                    backoff_us = (backoff_us * 2).min(500);
                }
            }
            SeqCmd::DelayUs { val_us } => {
                if val_us <= 50 {
                    clock.delay_us(val_us);
                } else {
                    clock.sleep_us(val_us);
                }
            }
            SeqCmd::RegStore { addr, index } => {
                let idx = index as usize;
                if idx >= header.reg_save_area.len() {
                    return Err(Error::InvalidEncoding);
                }
                header.reg_save_area[idx] = bar0.read32(addr as usize)?;
            }
            SeqCmd::CoreReset
            | SeqCmd::CoreStart
            | SeqCmd::CoreWaitForHalt
            | SeqCmd::CoreResume => {
                // Handled by chipset-specific Falcon/RISC-V booter hooks in subsequent steps.
            }
        }
    }

    Ok(header)
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::cell::Cell;
    use volt_core::ByteWriter;

    struct MockBar0 {
        reg0: Cell<u32>,
    }

    impl MmioRegion for MockBar0 {
        fn len(&self) -> usize {
            0x1000
        }
        fn read32(&self, offset: usize) -> Result<u32> {
            match offset {
                0x100 => Ok(self.reg0.get()),
                _ => Ok(0),
            }
        }
        fn write32(&self, offset: usize, value: u32) -> Result<()> {
            if offset == 0x100 {
                self.reg0.set(value);
            }
            Ok(())
        }
        fn read64(&self, _offset: usize) -> Result<u64> {
            Err(Error::Unsupported)
        }
        fn write64(&self, _offset: usize, _value: u64) -> Result<()> {
            Err(Error::Unsupported)
        }
    }

    struct MockClock {
        now_ns: Cell<u64>,
    }
    impl Clock for MockClock {
        fn now_ns(&self) -> u64 {
            self.now_ns.get()
        }
        fn delay_us(&self, us: u32) {
            self.now_ns.set(self.now_ns.get() + u64::from(us) * 1_000);
        }
        fn sleep_us(&self, us: u32) {
            self.now_ns.set(self.now_ns.get() + u64::from(us) * 1_000);
        }
    }

    #[test]
    fn execute_sequencer_write_modify_delay_store() {
        let mut payload = [0u8; 128];
        let mut w = ByteWriter::new(&mut payload);
        // Header: buffer_size_dwords includes the header itself (13 = 1 + 12),
        // cmd_index = dwords of commands to execute (12):
        //   RegWrite (3) + RegModify (4) + DelayUs (2) + RegStore (3) = 12
        w.write_u32_le(13).unwrap();
        w.write_u32_le(12).unwrap();
        for _ in 0..8 {
            w.write_u32_le(0).unwrap();
        }
        // RegWrite 0x100 = 0x1234_0000
        w.write_u32_le(0).unwrap();
        w.write_u32_le(0x100).unwrap();
        w.write_u32_le(0x1234_0000).unwrap();
        // RegModify 0x100 mask=0x0000_00FF val=0x0000_00AB -> 0x1234_00AB
        w.write_u32_le(1).unwrap();
        w.write_u32_le(0x100).unwrap();
        w.write_u32_le(0x0000_00FF).unwrap();
        w.write_u32_le(0x0000_00AB).unwrap();
        // DelayUs 100
        w.write_u32_le(3).unwrap();
        w.write_u32_le(100).unwrap();
        // RegStore 0x100 -> save_area[2]
        w.write_u32_le(4).unwrap();
        w.write_u32_le(0x100).unwrap();
        w.write_u32_le(2).unwrap();

        let bar0 = MockBar0 { reg0: Cell::new(0) };
        let clock = MockClock {
            now_ns: Cell::new(0),
        };
        let hdr = execute_cpu_sequencer(w.as_written(), &bar0, &clock).unwrap();
        assert_eq!(bar0.reg0.get(), 0x1234_00AB);
        assert_eq!(hdr.reg_save_area[2], 0x1234_00AB);
        assert_eq!(clock.now_ns.get(), 100_000);
    }
}
