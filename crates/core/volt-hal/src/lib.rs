//! OS-agnostic Hardware Abstraction Layer (`#![no_std]`).
//!
//! Implementing these traits allows the kernel-mode driver (`volt-nv-kmd`) and
//! low-level subsystems to run unchanged on:
//! - Linux kernel modules (via `volt-nv-linux` / `kbuild`)
//! - Custom OSDev kernels
//! - Emulated / mock hardware harnesses in userspace tests

#![no_std]

use volt_core::{PowerProfile, Result};

/// Physical address in host or bus address space.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(transparent)]
pub struct PhysAddr(pub u64);

/// Virtual address in kernel or device address space.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(transparent)]
pub struct VirtAddr(pub u64);

/// Device-visible DMA address (IOVA or bus physical address).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(transparent)]
pub struct DmaAddr(pub u64);

/// Runtime power states modeled after PCIe / ACPI device power states.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PowerState {
    /// Device fully powered and clocked (D0 active).
    #[default]
    Active,
    /// Device awake but clock-gated / low P-state (D0 idle).
    Idle,
    /// Device context preserved in low-power state (D3hot).
    D3Hot,
    /// Main power rail removed; requires GSP re-boot on resume (D3cold).
    D3Cold,
}

/// Memory-Mapped I/O register space abstraction.
pub trait MmioRegion {
    /// Size of the mapped MMIO window in bytes.
    fn len(&self) -> usize;

    #[inline]
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Reads a 32-bit little-endian MMIO register at `offset`.
    fn read32(&self, offset: usize) -> Result<u32>;

    /// Writes a 32-bit little-endian MMIO register at `offset`.
    fn write32(&self, offset: usize, value: u32) -> Result<()>;

    /// Reads a 64-bit little-endian MMIO register at `offset`.
    fn read64(&self, offset: usize) -> Result<u64>;

    /// Writes a 64-bit little-endian MMIO register at `offset`.
    fn write64(&self, offset: usize, value: u64) -> Result<()>;
}

/// Coherent DMA memory allocation shared between CPU and device.
pub trait DmaBuffer {
    fn dma_addr(&self) -> DmaAddr;
    fn len(&self) -> usize;

    #[inline]
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn as_slice(&self) -> &[u8];
    fn as_mut_slice(&mut self) -> &mut [u8];
}

/// Allocator for device-accessible coherent DMA buffers.
pub trait DmaAllocator {
    type Buffer: DmaBuffer;

    /// Allocates a zeroed, page-aligned coherent DMA buffer of at least `size` bytes.
    fn alloc_coherent(&self, size: usize, align: usize) -> Result<Self::Buffer>;
}

/// Monotonic time and energy-aware sleep/yield primitives.
pub trait Clock {
    /// Returns monotonic nanoseconds since an arbitrary epoch.
    fn now_ns(&self) -> u64;

    /// Short busy-wait for hardware register settle times (sub-microsecond / few microseconds).
    fn delay_us(&self, us: u32);

    /// Energy-efficient sleep/yield that allows the CPU core to enter low-power idle states.
    fn sleep_us(&self, us: u32);
}

/// Runtime power management hooks for battery efficiency.
pub trait PowerDomain {
    fn current_state(&self) -> PowerState;
    fn request_state(&mut self, target: PowerState) -> Result<()>;
    fn set_power_profile(&mut self, profile: PowerProfile) -> Result<()>;
}

/// Platform HAL bundle implemented by each target OS (Linux kbuild, OSDev kernel, or test harness).
pub trait PlatformHal {
    type Mmio: MmioRegion;
    type Dma: DmaAllocator;
    type Clock: Clock;
    type Power: PowerDomain;

    fn bar0(&self) -> &Self::Mmio;
    fn dma(&self) -> &Self::Dma;
    fn clock(&self) -> &Self::Clock;
    fn power(&mut self) -> &mut Self::Power;
}
