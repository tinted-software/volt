//! NVIDIA BAR0 MMIO register definitions for PMC, GSP Falcon/RISC-V, and WPR2.

/// PMC (Master Control) identification registers.
pub mod pmc {
    /// Legacy boot ID register (`NV_PMC_BOOT_0`).
    pub const NV_PMC_BOOT_0: usize = 0x0000_0000;
    /// Extended boot ID register on Ampere+ (`NV_PMC_BOOT_42`).
    pub const NV_PMC_BOOT_42: usize = 0x0000_0A00;
}

/// FB / MMU Write-Protected Region 2 (WPR2) registers used by GSP-RM.
pub mod mmu {
    pub const NV_PFB_PRI_MMU_WPR2_ADDR_LO: usize = 0x001F_A824;
    pub const NV_PFB_PRI_MMU_WPR2_ADDR_HI: usize = 0x001F_A828;
    /// Local VRAM range register on Turing/Ampere/Ada (`NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE`).
    pub const NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE_LEGACY: usize = 0x0010_0CE0;
    /// Local VRAM range register on Hopper/Blackwell+ (`NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE`).
    pub const NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE_BLACKWELL: usize = 0x001F_A3E0;
}

/// GSP (GPU System Processor) engine base and Falcon/RISC-V register offsets.
pub mod gsp {
    /// BAR0 base offset of the GSP engine (`NV_PGSP`).
    pub const NV_PGSP_BASE: usize = 0x0011_0000;

    /// Falcon compatibility registers relative to `NV_PGSP_BASE`.
    pub const FALCON_IRQSSET: usize = 0x0000;
    pub const FALCON_IRQSCLR: usize = 0x0004;
    pub const FALCON_IRQSTAT: usize = 0x0008;
    pub const FALCON_MAILBOX0: usize = 0x0040;
    pub const FALCON_MAILBOX1: usize = 0x0044;
    pub const FALCON_HWCFG2: usize = 0x00F4;
    pub const FALCON_CPUCTL: usize = 0x0100;
    pub const FALCON_DMACTL: usize = 0x010C;
    pub const FALCON_DMATRFBASE: usize = 0x0110;
    pub const FALCON_DMATRFMOFFS: usize = 0x0114;
    pub const FALCON_DMATRFCMD: usize = 0x0118;
    pub const FALCON_DMATRFFBOFFS: usize = 0x011C;

    /// GSP command/message queue doorbell registers relative to `NV_PGSP_BASE`.
    /// Host writes `QUEUE_HEAD(0)` to ring the GSP command queue doorbell,
    /// and reads `QUEUE_TAIL(0)` / `QUEUE_HEAD(1)` for GSP->CPU messages.
    pub const QUEUE_HEAD_0: usize = 0x0C00;
    pub const QUEUE_TAIL_0: usize = 0x0C80;
    pub const QUEUE_HEAD_1: usize = 0x0C04;
    pub const QUEUE_TAIL_1: usize = 0x0C84;

    /// RISC-V subsystem registers relative to `NV_PGSP_BASE`.
    pub const RISCV_CPUCTL: usize = 0x1388;
    pub const RISCV_BCR_CTRL: usize = 0x1668;
    pub const RISCV_BR_RETCODE: usize = 0x165C;

    /// `RISCV_CPUCTL` status bits.
    pub const RISCV_CPUCTL_ACTIVE_STAT: u32 = 1 << 7;
    pub const RISCV_CPUCTL_HALTED: u32 = 1 << 4;

    /// `RISCV_BCR_CTRL` bits for selecting RISC-V core and valid boot config.
    pub const RISCV_BCR_CTRL_VALID: u32 = 1 << 0;
    pub const RISCV_BCR_CTRL_CORE_SELECT_RISCV: u32 = 1 << 4;

    /// Helper to compute absolute BAR0 offset for a GSP register.
    #[inline]
    pub const fn reg(offset: usize) -> usize {
        NV_PGSP_BASE + offset
    }
}
