//! NVIDIA BAR0 MMIO register definitions for PMC, GSP Falcon/RISC-V, and WPR2.

/// PMC (Master Control) identification registers.
pub mod pmc {
    /// Legacy boot ID register (`NV_PMC_BOOT_0`).
    pub const NV_PMC_BOOT_0: usize = 0x0000_0000;
    /// Extended boot ID register on Ampere+ (`NV_PMC_BOOT_42`).
    pub const NV_PMC_BOOT_42: usize = 0x0000_0A00;
}

/// FB / MMU Write-Protected Region 2 (WPR2), BAR0 VRAM window, FB flush, and TLB invalidate registers.
pub mod mmu {
    pub const NV_PFB_PRI_MMU_WPR2_ADDR_LO: usize = 0x001F_A824;
    pub const NV_PFB_PRI_MMU_WPR2_ADDR_HI: usize = 0x001F_A828;
    /// Local VRAM range register on Turing/Ampere/Ada (`NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE`).
    pub const NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE_LEGACY: usize = 0x0010_0CE0;
    /// Local VRAM range register on Hopper/Blackwell+ (`NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE`).
    pub const NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE_BLACKWELL: usize = 0x001F_A3E0;

    /// Legacy BAR0 1 MiB VRAM window base register (`NV_PBUS_BAR0_WINDOW`, Turing/Ampere/Ada).
    pub const NV_PBUS_BAR0_WINDOW: usize = 0x0000_1700;
    /// Hopper/Blackwell BAR0 1 MiB VRAM window register (`NV_XAL_EP_BAR0_WINDOW`, 64 KiB granularity).
    pub const NV_XAL_EP_BAR0_WINDOW: usize = 0x0010_FD40;
    /// BAR0 PRAMIN aperture base (1 MiB window into VRAM).
    pub const NV_PRAMIN_BASE: usize = 0x0070_0000;
    /// BAR0 PRAMIN aperture size (1 MiB).
    pub const NV_PRAMIN_SIZE: usize = 0x0010_0000;

    /// `NV_UFLUSH_FB_FLUSH`: write `1`, poll `(val & 3) == 0` to drain posted VRAM writes.
    pub const NV_UFLUSH_FB_FLUSH: usize = 0x0007_0000;

    /// Virtual Function MMU TLB invalidate registers (`NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE_*`).
    pub const NV_VF_MMU_INVALIDATE_PDB: usize = 0x00B8_30A0;
    pub const NV_VF_MMU_INVALIDATE_UPPER_PDB: usize = 0x00B8_30A4;
    pub const NV_VF_MMU_INVALIDATE: usize = 0x00B8_30B0;
    pub const NV_VF_MMU_INVALIDATE_TRIGGER_ALL_VA: u32 = 0x8000_0001;
    pub const NV_VF_MMU_INVALIDATE_ALL_PDBS: u32 = 1 << 1;
    pub const NV_VF_MMU_INVALIDATE_BUSY: u32 = 1 << 31;

    /// `NV_VIRTUAL_FUNCTION_DOORBELL` base page (`0x30090` lies within `[0x30000..0x40000)`).
    pub const NV_VF_DOORBELL_PAGE: u64 = 0x0003_0000;
    /// Offset of `NV_VIRTUAL_FUNCTION_DOORBELL` inside `NV_VF_DOORBELL_PAGE`.
    pub const NV_VF_DOORBELL_OFFSET: usize = 0x0090;
    /// Size of the VF doorbell page mapping placed in the final 2 MiB slot of BAR1 on MMU V3.
    pub const NV_BAR1_DOORBELL_BYTES: u64 = 0x0001_0000;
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
    pub const FALCON_ENGINE: usize = 0x03C0;

    /// `FALCON_ENGINE` reset control and FSM status bits (Hopper/Blackwell).
    pub const FALCON_ENGINE_RESET_DEASSERT: u32 = 0;
    pub const FALCON_ENGINE_RESET_ASSERT: u32 = 1;
    pub const FALCON_ENGINE_RESET_STATUS_MASK: u32 = 0x7 << 8;
    pub const FALCON_ENGINE_RESET_STATUS_ASSERTED: u32 = 0x0 << 8;
    pub const FALCON_ENGINE_RESET_STATUS_DEASSERTED: u32 = 0x2 << 8;

    /// GSP command/message queue doorbell registers relative to `NV_PGSP_BASE`.
    /// Host writes `QUEUE_HEAD(0)` to ring the GSP command queue doorbell,
    /// and reads `QUEUE_TAIL(0)` / `QUEUE_HEAD(1)` for GSP->CPU messages.
    pub const QUEUE_HEAD_0: usize = 0x0C00;
    pub const QUEUE_TAIL_0: usize = 0x0C80;
    pub const QUEUE_HEAD_1: usize = 0x0C04;
    pub const QUEUE_TAIL_1: usize = 0x0C84;

    /// RISC-V subsystem registers relative to `NV_PGSP_BASE`.
    pub const RISCV_CPUCTL: usize = 0x1388;
    pub const RISCV_BR_RETCODE: usize = 0x165C;
    pub const RISCV_BCR_CTRL: usize = 0x1668;
    pub const RISCV_BCR_DMACFG: usize = 0x166C;
    pub const RISCV_BCR_DMAADDR_PKCPARAM_LO: usize = 0x1670;
    pub const RISCV_BCR_DMAADDR_PKCPARAM_HI: usize = 0x1674;
    pub const RISCV_BCR_DMAADDR_FMCCODE_LO: usize = 0x1678;
    pub const RISCV_BCR_DMAADDR_FMCCODE_HI: usize = 0x167C;
    pub const RISCV_BCR_DMAADDR_FMCDATA_LO: usize = 0x1680;
    pub const RISCV_BCR_DMAADDR_FMCDATA_HI: usize = 0x1684;

    /// `RISCV_CPUCTL` control & status bits.
    pub const RISCV_CPUCTL_STARTCPU: u32 = 1 << 0;
    pub const RISCV_CPUCTL_HALTED: u32 = 1 << 4;
    pub const RISCV_CPUCTL_ACTIVE_STAT: u32 = 1 << 7;

    /// `RISCV_BCR_CTRL` bits for selecting RISC-V core and valid boot config.
    pub const RISCV_BCR_CTRL_VALID: u32 = 1 << 0;
    pub const RISCV_BCR_CTRL_CORE_SELECT_RISCV: u32 = 1 << 4;

    /// `RISCV_BCR_DMACFG` bits.
    pub const RISCV_BCR_DMACFG_TARGET_LOCAL_FB: u32 = 0;
    pub const RISCV_BCR_DMACFG_TARGET_COHERENT_SYSMEM: u32 = 1;
    pub const RISCV_BCR_DMACFG_TARGET_NONCOHERENT_SYSMEM: u32 = 2;
    pub const RISCV_BCR_DMACFG_LOCK: u32 = 1 << 31;

    /// `RISCV_BR_RETCODE` BootROM result field (`[1:0]`): `3` = PASS.
    pub const RISCV_BR_RETCODE_RESULT_MASK: u32 = 0x3;
    pub const RISCV_BR_RETCODE_RESULT_PASS: u32 = 0x3;

    /// Helper to compute absolute BAR0 offset for a GSP register.
    #[inline]
    pub const fn reg(offset: usize) -> usize {
        NV_PGSP_BASE + offset
    }
}

/// FSP (Firmware Security Processor) EMEM, Queue, and Boot Complete registers (Hopper/Blackwell).
pub mod fsp {
    /// GB20x FSP boot-complete scratch register (`NV_THERM_I2CS_SCRATCH`).
    /// FSP writes `0x0000_00FF` here once secure boot & devinit complete.
    pub const NV_THERM_I2CS_SCRATCH: usize = 0x00AD_00BC;
    pub const FSP_BOOT_COMPLETE_SUCCESS: u32 = 0x0000_00FF;

    /// FSP EMEM control/data channel 0 (`NV_PFSP_EMEMC(0)` / `NV_PFSP_EMEMD(0)`).
    pub const NV_PFSP_EMEMC_0: usize = 0x008F_2AC0;
    pub const NV_PFSP_EMEMD_0: usize = 0x008F_2AC4;
    pub const EMEMC_AINCW: u32 = 1 << 24;
    pub const EMEMC_AINCR: u32 = 1 << 25;

    /// FSP command queue (CPU -> FSP) channel 0 head/tail.
    pub const NV_PFSP_QUEUE_HEAD_0: usize = 0x008F_2C00;
    pub const NV_PFSP_QUEUE_TAIL_0: usize = 0x008F_2C04;

    /// FSP message queue (FSP -> CPU) channel 0 head/tail.
    pub const NV_PFSP_MSGQ_HEAD_0: usize = 0x008F_2C80;
    pub const NV_PFSP_MSGQ_TAIL_0: usize = 0x008F_2C84;
}
