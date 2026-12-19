//! NVIDIA GPU architecture and chipset identification from `NV_PMC_BOOT_0` / `NV_PMC_BOOT_42`.

use volt_core::{Error, Result};

/// NVIDIA GPU microarchitecture generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Architecture {
    Turing,
    Ampere,
    Ada,
    Hopper,
    Blackwell,
}

/// Identified NVIDIA GPU chipset (GSP-capable generations).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Chipset {
    pub arch: Architecture,
    /// Raw architecture code (e.g., `0x16` = Turing, `0x17` = Ampere, `0x19` = Ada, `0x1B` = Blackwell).
    pub arch_id: u8,
    /// Implementation ID within the architecture (e.g., `0x2` for TU102/GA102/AD102).
    pub impl_id: u8,
    pub major_rev: u8,
    pub minor_rev: u8,
}

impl Chipset {
    /// Decodes chipset identity from `NV_PMC_BOOT_0` and `NV_PMC_BOOT_42`.
    ///
    /// On Turing (`0x16x`) and Ampere (`0x17x`), `NV_PMC_BOOT_0` encodes the chipset directly,
    /// while Ampere+ also populates `NV_PMC_BOOT_42` (required on Ada/Hopper/Blackwell where
    /// `NV_PMC_BOOT_0` is deprecated/zeroed in the architecture field).
    pub fn from_boot_regs(boot0: u32, boot42: u32) -> Result<Self> {
        let boot42_valid =
            boot42 != 0 && boot42 != u32::MAX && (boot42 & 0xFFFF_0000) != 0xBADF_0000;
        let (arch_id, impl_id, major_rev, minor_rev) = if boot42_valid {
            let arch_id = ((boot42 >> 24) & 0x1F) as u8;
            let impl_id = ((boot42 >> 20) & 0x0F) as u8;
            let major_rev = ((boot42 >> 16) & 0x0F) as u8;
            let minor_rev = ((boot42 >> 12) & 0x0F) as u8;
            (arch_id, impl_id, major_rev, minor_rev)
        } else {
            if boot0 == 0 || boot0 == u32::MAX || (boot0 & 0xFFFF_0000) == 0xBADF_0000 {
                return Err(Error::DeviceError(boot0));
            }
            let arch_id = ((boot0 >> 24) & 0x1F) as u8;
            let impl_id = ((boot0 >> 20) & 0x0F) as u8;
            let major_rev = ((boot0 >> 4) & 0x0F) as u8;
            let minor_rev = (boot0 & 0x0F) as u8;
            (arch_id, impl_id, major_rev, minor_rev)
        };

        let arch = match arch_id {
            0x16 => Architecture::Turing,
            0x17 => Architecture::Ampere,
            0x18 => Architecture::Hopper,
            0x19 => Architecture::Ada,
            0x1A | 0x1B => Architecture::Blackwell,
            _ => return Err(Error::Unsupported),
        };

        Ok(Self {
            arch,
            arch_id,
            impl_id,
            major_rev,
            minor_rev,
        })
    }

    /// Returns whether this chipset uses the GSP RISC-V core (Turing+).
    #[inline]
    pub const fn supports_gsp(self) -> bool {
        true
    }

    /// Returns whether this chipset uses the newer Hopper/Blackwell GSP booter flow.
    #[inline]
    pub const fn uses_hopper_gsp_boot(self) -> bool {
        matches!(self.arch, Architecture::Hopper | Architecture::Blackwell)
    }

    /// Returns whether this chipset is a Blackwell GB20x consumer/workstation GPU (e.g., GB207 / RTX 5050).
    #[inline]
    pub const fn is_blackwell_gb20x(self) -> bool {
        matches!(self.arch, Architecture::Blackwell) && matches!(self.impl_id, 0x2..=0x7)
    }
}

/// Decodes total local VRAM size in bytes from `NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE`.
///
/// Format (Turing through Blackwell):
/// - `lower_mag` = bits `[27:4]` (24-bit magnitude)
/// - `lower_scale` = bits `[3:0]` (4-bit power-of-two shift over 1 MiB)
/// - `ecc_mode` = bit `30` (reduces usable size by 1/16th when set)
#[inline]
pub const fn decode_vram_size_bytes(local_mem_range: u32) -> u64 {
    if local_mem_range == 0
        || local_mem_range == u32::MAX
        || (local_mem_range & 0xFFFF_0000) == 0xBADF_0000
    {
        return 0;
    }
    let lower_scale = local_mem_range & 0x0F;
    let lower_mag = ((local_mem_range >> 4) & 0x00FF_FFFF) as u64;
    let raw_bytes = lower_mag << (lower_scale + 20);
    if (local_mem_range & (1 << 30)) != 0 {
        raw_bytes / 16 * 15
    } else {
        raw_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_turing_and_gb207_from_boot0() -> Result<()> {
        // TU102 A1: 0x162000a1
        let chip = Chipset::from_boot_regs(0x1620_00A1, 0)?;
        assert_eq!(chip.arch, Architecture::Turing);
        assert_eq!(chip.arch_id, 0x16);
        assert_eq!(chip.impl_id, 0x2);
        assert!(!chip.uses_hopper_gsp_boot());

        // Real RTX 5050 Mobile (GB207M A1): BOOT_0 = 0x1b7000a1, with BADF sentinel on boot42
        let gb207 = Chipset::from_boot_regs(0x1B70_00A1, 0xBADF_5040)?;
        assert_eq!(gb207.arch, Architecture::Blackwell);
        assert_eq!(gb207.arch_id, 0x1B);
        assert_eq!(gb207.impl_id, 0x7);
        assert_eq!(gb207.major_rev, 0xA);
        assert_eq!(gb207.minor_rev, 0x1);
        assert!(gb207.is_blackwell_gb20x());
        Ok(())
    }

    #[test]
    fn decode_ada_and_blackwell_from_boot42() -> Result<()> {
        // AD102 (Ada: arch=0x19, impl=0x2)
        let ad102_boot42 = (0x19 << 24) | (0x2 << 20) | (0xA << 16) | (0x1 << 12);
        let ada = Chipset::from_boot_regs(0, ad102_boot42)?;
        assert_eq!(ada.arch, Architecture::Ada);
        assert_eq!(ada.impl_id, 0x2);

        // GB207 (Blackwell RTX 5050: arch=0x1B, impl=0x7)
        let gb207_boot42 = (0x1B << 24) | (0x7 << 20);
        let bw = Chipset::from_boot_regs(0, gb207_boot42)?;
        assert_eq!(bw.arch, Architecture::Blackwell);
        assert!(bw.uses_hopper_gsp_boot());
        assert!(bw.is_blackwell_gb20x());
        Ok(())
    }

    #[test]
    fn decode_vram_8gib() {
        // 8 GiB: mag=8, scale=10 -> 8 << (10 + 20) = 8 GiB
        let reg = (8 << 4) | 10;
        assert_eq!(decode_vram_size_bytes(reg), 8 * 1024 * 1024 * 1024);
    }
}
