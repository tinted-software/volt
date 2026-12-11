//! OS-agnostic `#![no_std]` NVIDIA Kernel Mode Driver core.
//!
//! Parameterized over `volt_hal::PlatformHal` and implements `volt_gpu::GpuKmd`,
//! so the exact same driver logic runs in:
//! - Linux kernel modules (`volt-nv-linux` via `kbuild`)
//! - Custom OSDev kernels
//! - Userspace unit tests and `volt-emu-devices` virtual GSP harnesses

#![no_std]

use volt_core::{PowerProfile, Result};
use volt_gpu::{GpuCaps, GpuKmd, GpuVendor};
use volt_hal::{MmioRegion, PlatformHal, PowerDomain, PowerState};
use volt_nv_gsp::{GspController, GspRingQueue, GspRpcHeader, GspState, RpcFunction};
use volt_nv_hw::chipset::Chipset;
use volt_nv_hw::regs::pmc;

/// OS-agnostic NVIDIA GPU device controller.
#[derive(Debug)]
pub struct NvDevice<H: PlatformHal> {
    hal: H,
    pci_device_id: u16,
    chipset: Chipset,
    gsp: GspController,
    power_profile: PowerProfile,
}

impl<H: PlatformHal> NvDevice<H> {
    /// Probes BAR0 `NV_PMC_BOOT_0` / `NV_PMC_BOOT_42` registers and identifies the GSP-capable chipset.
    pub fn probe(hal: H, pci_device_id: u16) -> Result<Self> {
        let boot0 = hal.bar0().read32(pmc::NV_PMC_BOOT_0)?;
        let boot42 = hal.bar0().read32(pmc::NV_PMC_BOOT_42)?;
        let chipset = Chipset::from_boot_regs(boot0, boot42)?;
        Ok(Self {
            hal,
            pci_device_id,
            chipset,
            gsp: GspController::new(),
            power_profile: PowerProfile::Balanced,
        })
    }

    #[inline]
    pub const fn chipset(&self) -> Chipset {
        self.chipset
    }

    #[inline]
    pub const fn gsp_state(&self) -> GspState {
        self.gsp.state()
    }

    #[inline]
    pub const fn power_profile(&self) -> PowerProfile {
        self.power_profile
    }

    /// Waits for the GSP RISC-V core to become active with energy-efficient backoff.
    pub fn wait_gsp_riscv_active(&mut self, timeout_us: u64) -> Result<()> {
        self.gsp
            .wait_riscv_active(self.hal.bar0(), self.hal.clock(), timeout_us)
    }

    /// Submits a GSP-RM RPC on `cmdq` and rings the BAR0 doorbell.
    pub fn send_gsp_rpc(
        &mut self,
        cmdq: &mut GspRingQueue<'_>,
        function: RpcFunction,
        payload: &[u8],
    ) -> Result<u32> {
        self.gsp.send_rpc(self.hal.bar0(), cmdq, function, payload)
    }

    /// Polls `msgq` for an incoming GSP-RM message or async event.
    pub fn poll_gsp_message(
        &mut self,
        msgq: &mut GspRingQueue<'_>,
        payload_out: &mut [u8],
    ) -> Result<Option<(GspRpcHeader, usize)>> {
        self.gsp.poll_message(msgq, payload_out)
    }
}

impl<H: PlatformHal> GpuKmd for NvDevice<H> {
    fn caps(&self) -> GpuCaps {
        GpuCaps {
            vendor: GpuVendor::Nvidia,
            pci_device_id: self.pci_device_id,
            vram_bytes: 0,
            supports_compute: true,
            supports_graphics: true,
            supports_mesh_shaders: true,
        }
    }

    fn set_power_profile(&mut self, profile: PowerProfile) -> Result<()> {
        self.hal.power().set_power_profile(profile)?;
        self.power_profile = profile;
        Ok(())
    }

    fn suspend(&mut self, target: PowerState) -> Result<()> {
        self.hal.power().request_state(target)?;
        match target {
            PowerState::D3Cold => self.gsp.mark_suspended(true),
            PowerState::D3Hot => self.gsp.mark_suspended(false),
            PowerState::Idle | PowerState::Active => {}
        }
        Ok(())
    }

    fn resume(&mut self) -> Result<()> {
        self.hal.power().request_state(PowerState::Active)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::cell::Cell;
    use volt_core::Error;
    use volt_hal::{Clock, DmaAddr, DmaAllocator, DmaBuffer};
    use volt_nv_gsp::GSP_PAGE_SIZE;
    use volt_nv_hw::chipset::Architecture;
    use volt_nv_hw::regs::gsp;

    struct MockMmio {
        boot42: u32,
        riscv_cpuctl: Cell<u32>,
        doorbell_head0: Cell<u32>,
    }

    impl MmioRegion for MockMmio {
        fn len(&self) -> usize {
            0x20_0000
        }

        fn read32(&self, offset: usize) -> Result<u32> {
            match offset {
                pmc::NV_PMC_BOOT_0 => Ok(0),
                pmc::NV_PMC_BOOT_42 => Ok(self.boot42),
                x if x == gsp::reg(gsp::RISCV_CPUCTL) => Ok(self.riscv_cpuctl.get()),
                x if x == gsp::reg(gsp::QUEUE_HEAD_0) => Ok(self.doorbell_head0.get()),
                _ => Ok(0),
            }
        }

        fn write32(&self, offset: usize, value: u32) -> Result<()> {
            if offset == gsp::reg(gsp::QUEUE_HEAD_0) {
                self.doorbell_head0.set(value);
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

    struct DummyDmaBuf;
    impl DmaBuffer for DummyDmaBuf {
        fn dma_addr(&self) -> DmaAddr {
            DmaAddr(0)
        }
        fn len(&self) -> usize {
            0
        }
        fn as_slice(&self) -> &[u8] {
            &[]
        }
        fn as_mut_slice(&mut self) -> &mut [u8] {
            &mut []
        }
    }

    struct DummyDma;
    impl DmaAllocator for DummyDma {
        type Buffer = DummyDmaBuf;
        fn alloc_coherent(&self, _size: usize, _align: usize) -> Result<Self::Buffer> {
            Ok(DummyDmaBuf)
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

    struct MockPower {
        state: PowerState,
        profile: PowerProfile,
    }
    impl PowerDomain for MockPower {
        fn current_state(&self) -> PowerState {
            self.state
        }
        fn request_state(&mut self, target: PowerState) -> Result<()> {
            self.state = target;
            Ok(())
        }
        fn set_power_profile(&mut self, profile: PowerProfile) -> Result<()> {
            self.profile = profile;
            Ok(())
        }
    }

    struct MockHal {
        mmio: MockMmio,
        dma: DummyDma,
        clock: MockClock,
        power: MockPower,
    }

    impl PlatformHal for MockHal {
        type Mmio = MockMmio;
        type Dma = DummyDma;
        type Clock = MockClock;
        type Power = MockPower;

        fn bar0(&self) -> &Self::Mmio {
            &self.mmio
        }
        fn dma(&self) -> &Self::Dma {
            &self.dma
        }
        fn clock(&self) -> &Self::Clock {
            &self.clock
        }
        fn power(&mut self) -> &mut Self::Power {
            &mut self.power
        }
    }

    #[test]
    fn kmd_probe_gsp_boot_rpc_and_d3cold() {
        let hal = MockHal {
            mmio: MockMmio {
                // Ada AD102
                boot42: (0x19 << 24) | (0x2 << 20),
                riscv_cpuctl: Cell::new(gsp::RISCV_CPUCTL_ACTIVE_STAT),
                doorbell_head0: Cell::new(0),
            },
            dma: DummyDma,
            clock: MockClock {
                now_ns: Cell::new(0),
            },
            power: MockPower {
                state: PowerState::Active,
                profile: PowerProfile::Balanced,
            },
        };

        let mut dev = NvDevice::probe(hal, 0x2684).unwrap();
        assert_eq!(dev.chipset().arch, Architecture::Ada);
        assert_eq!(dev.caps().vendor, GpuVendor::Nvidia);

        dev.wait_gsp_riscv_active(10_000).unwrap();
        assert_eq!(dev.gsp_state(), GspState::WaitingInitDone);

        let mut cmdq_mem = [0u8; 4 * GSP_PAGE_SIZE];
        let mut msgq_mem = [0u8; 4 * GSP_PAGE_SIZE];
        let mut cmdq = GspRingQueue::new(&mut cmdq_mem).unwrap();
        let mut msgq = GspRingQueue::new(&mut msgq_mem).unwrap();
        cmdq.reset();
        msgq.reset();

        // Host sends GSP_SET_SYSTEM_INFO -> rings doorbell QUEUE_HEAD_0 to 1.
        let seq = dev
            .send_gsp_rpc(&mut cmdq, RpcFunction::GspSetSystemInfo, &[1, 2, 3, 4])
            .unwrap();
        assert_eq!(seq, 1);
        assert_eq!(
            dev.hal.bar0().read32(gsp::reg(gsp::QUEUE_HEAD_0)).unwrap(),
            1
        );

        // Simulated GSP firmware posts GSP_INIT_DONE on msgq.
        msgq.push_rpc(RpcFunction::GspInitDone, 0, &[]).unwrap();
        let mut rx_buf = [0u8; 64];
        let (hdr, len) = dev
            .poll_gsp_message(&mut msgq, &mut rx_buf)
            .unwrap()
            .unwrap();
        assert_eq!(hdr.rpc_function, RpcFunction::GspInitDone as u32);
        assert_eq!(len, 0);
        assert_eq!(dev.gsp_state(), GspState::Ready);

        // Battery saver + D3cold suspend.
        dev.set_power_profile(PowerProfile::BatterySaver).unwrap();
        dev.suspend(PowerState::D3Cold).unwrap();
        assert_eq!(dev.gsp_state(), GspState::SuspendedD3Cold);
    }
}
