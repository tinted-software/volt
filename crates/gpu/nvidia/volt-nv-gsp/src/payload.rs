//! Zero-copy `#![no_std]` NVIDIA GSP-RM RPC payload structures.
//!
//! Covers:
//! - `GspSystemInfo` (`RpcFunction::GspSetSystemInfo`)
//! - `PackedRegistryTable` (`RpcFunction::SetRegistry`) for runtime PM / D3cold keys
//! - `RmAllocParams`, `RmControlParams`, `RmFreeParams` (`GspRmAlloc`, `GspRmControl`, `Free`)

use volt_core::{ByteView, ByteWriter, Error, Result};

/// Payload for `RpcFunction::GspSetSystemInfo` (`GspSystemInfo`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct GspSystemInfo {
    /// Physical address of BAR0 (MMIO registers).
    pub gpu_phys_addr: u64,
    /// Physical address of BAR1 (VRAM aperture).
    pub gpu_phys_fb_addr: u64,
    /// Physical address of BAR2/3 (instance memory / RAMIN).
    pub gpu_phys_inst_addr: u64,
    /// Physical address of BAR I/O window (if any).
    pub gpu_phys_io_addr: u64,
    /// Packed PCI address: `(domain << 16) | (bus << 8) | (dev << 3) | func`.
    pub nv_domain_bus_device_func: u64,
    pub sim_env: u64,
    pub is_secondary: u8,
    pub b_is_passthrough: u8,
    pub _pad0: [u8; 2],
    pub pci_vendor_id: u16,
    pub pci_device_id: u16,
    pub pci_sub_vendor_id: u16,
    pub pci_sub_device_id: u16,
    pub max_user_va: u64,
    pub pci_config_mirror_base: u32,
    pub pci_config_mirror_size: u32,
    pub pcie_atomics_op_mask: u32,
    pub pcie_atomics_cplt_mask: u32,
}

impl GspSystemInfo {
    pub const SIZE: usize = 6 * 8 + 4 + 4 * 2 + 8 + 4 * 4;

    /// Packs PCI `(domain, bus, device, function)` into `nv_domain_bus_device_func`.
    #[inline]
    pub const fn pack_bdf(domain: u32, bus: u8, device: u8, function: u8) -> u64 {
        ((domain as u64) << 16)
            | ((bus as u64) << 8)
            | (((device as u64) & 0x1F) << 3)
            | ((function as u64) & 0x07)
    }

    pub fn encode(&self, writer: &mut ByteWriter<'_>) -> Result<()> {
        writer.write_u64_le(self.gpu_phys_addr)?;
        writer.write_u64_le(self.gpu_phys_fb_addr)?;
        writer.write_u64_le(self.gpu_phys_inst_addr)?;
        writer.write_u64_le(self.gpu_phys_io_addr)?;
        writer.write_u64_le(self.nv_domain_bus_device_func)?;
        writer.write_u64_le(self.sim_env)?;
        writer.write_bytes(&[self.is_secondary, self.b_is_passthrough])?;
        writer.write_bytes(&self._pad0)?;
        writer.write_bytes(&self.pci_vendor_id.to_le_bytes())?;
        writer.write_bytes(&self.pci_device_id.to_le_bytes())?;
        writer.write_bytes(&self.pci_sub_vendor_id.to_le_bytes())?;
        writer.write_bytes(&self.pci_sub_device_id.to_le_bytes())?;
        writer.write_u64_le(self.max_user_va)?;
        writer.write_u32_le(self.pci_config_mirror_base)?;
        writer.write_u32_le(self.pci_config_mirror_size)?;
        writer.write_u32_le(self.pcie_atomics_op_mask)?;
        writer.write_u32_le(self.pcie_atomics_cplt_mask)
    }

    pub fn decode(view: &mut ByteView<'_>) -> Result<Self> {
        let gpu_phys_addr = view.read_u64_le()?;
        let gpu_phys_fb_addr = view.read_u64_le()?;
        let gpu_phys_inst_addr = view.read_u64_le()?;
        let gpu_phys_io_addr = view.read_u64_le()?;
        let nv_domain_bus_device_func = view.read_u64_le()?;
        let sim_env = view.read_u64_le()?;
        let is_secondary = view.read_u8()?;
        let b_is_passthrough = view.read_u8()?;
        let mut _pad0 = [0u8; 2];
        _pad0.copy_from_slice(view.read_bytes(2)?);
        let pci_vendor_id = view.read_u16_le()?;
        let pci_device_id = view.read_u16_le()?;
        let pci_sub_vendor_id = view.read_u16_le()?;
        let pci_sub_device_id = view.read_u16_le()?;
        let max_user_va = view.read_u64_le()?;
        let pci_config_mirror_base = view.read_u32_le()?;
        let pci_config_mirror_size = view.read_u32_le()?;
        let pcie_atomics_op_mask = view.read_u32_le()?;
        let pcie_atomics_cplt_mask = view.read_u32_le()?;
        Ok(Self {
            gpu_phys_addr,
            gpu_phys_fb_addr,
            gpu_phys_inst_addr,
            gpu_phys_io_addr,
            nv_domain_bus_device_func,
            sim_env,
            is_secondary,
            b_is_passthrough,
            _pad0,
            pci_vendor_id,
            pci_device_id,
            pci_sub_vendor_id,
            pci_sub_device_id,
            max_user_va,
            pci_config_mirror_base,
            pci_config_mirror_size,
            pcie_atomics_op_mask,
            pcie_atomics_cplt_mask,
        })
    }
}

/// Registry value type for `RpcFunction::SetRegistry` (`PACKED_REGISTRY_ENTRY`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum RegistryType {
    Dword = 1,
    Binary = 2,
    String = 3,
}

/// Borrowed registry key-value entry encoded into a `PACKED_REGISTRY_TABLE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegistryEntry<'a> {
    pub name: &'a str,
    pub value: RegistryValue<'a>,
}

/// Registry entry value (zero-copy).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegistryValue<'a> {
    Dword(u32),
    Binary(&'a [u8]),
    String(&'a str),
}

/// Encodes a slice of `RegistryEntry` into NVIDIA's `PACKED_REGISTRY_TABLE` wire format
/// with zero heap allocation.
///
/// Format:
/// - `size: u32` (total bytes)
/// - `num_entries: u32`
/// - `entries[num_entries]`: `(name_offset: u32, entry_type: u8, pad[3], data: u32, length: u32)` (16 bytes each)
/// - Trailing NUL-terminated key names and variable-length binary/string payloads.
pub fn encode_registry_table(
    entries: &[RegistryEntry<'_>],
    writer: &mut ByteWriter<'_>,
) -> Result<usize> {
    let header_size = 8usize;
    let entry_table_size = entries.len().checked_mul(16).ok_or(Error::BufferTooSmall)?;
    let mut data_offset = header_size
        .checked_add(entry_table_size)
        .ok_or(Error::BufferTooSmall)?;

    // First pass: calculate total serialized size.
    let mut total_size = data_offset;
    for entry in entries {
        total_size = total_size
            .checked_add(entry.name.len() + 1)
            .ok_or(Error::BufferTooSmall)?;
        match entry.value {
            RegistryValue::Dword(_) => {}
            RegistryValue::Binary(b) => {
                total_size = total_size
                    .checked_add(b.len())
                    .ok_or(Error::BufferTooSmall)?;
            }
            RegistryValue::String(s) => {
                total_size = total_size
                    .checked_add(s.len() + 1)
                    .ok_or(Error::BufferTooSmall)?;
            }
        }
    }

    if total_size > writer.remaining() {
        return Err(Error::BufferTooSmall);
    }

    writer.write_u32_le(total_size as u32)?;
    writer.write_u32_le(entries.len() as u32)?;

    // Second pass: write entry descriptors.
    for entry in entries {
        let name_off = data_offset as u32;
        data_offset += entry.name.len() + 1;
        let (ty, data, len) = match entry.value {
            RegistryValue::Dword(v) => (RegistryType::Dword as u8, v, 4u32),
            RegistryValue::Binary(b) => {
                let off = data_offset as u32;
                data_offset += b.len();
                (RegistryType::Binary as u8, off, b.len() as u32)
            }
            RegistryValue::String(s) => {
                let off = data_offset as u32;
                data_offset += s.len() + 1;
                (RegistryType::String as u8, off, (s.len() + 1) as u32)
            }
        };
        writer.write_u32_le(name_off)?;
        writer.write_bytes(&[ty, 0, 0, 0])?;
        writer.write_u32_le(data)?;
        writer.write_u32_le(len)?;
    }

    // Third pass: write trailing strings and binary blobs.
    for entry in entries {
        writer.write_bytes(entry.name.as_bytes())?;
        writer.write_bytes(&[0])?;
        match entry.value {
            RegistryValue::Dword(_) => {}
            RegistryValue::Binary(b) => writer.write_bytes(b)?,
            RegistryValue::String(s) => {
                writer.write_bytes(s.as_bytes())?;
                writer.write_bytes(&[0])?;
            }
        }
    }

    Ok(total_size)
}

/// Exact 32-byte header for `RpcFunction::GspRmAlloc` (`rpc_gsp_rm_alloc_v03_00`,
/// matching `g_rpc-structures.h` in 620.70.10).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct RmAllocHeader {
    pub h_client: u32,
    pub h_parent: u32,
    pub h_object: u32,
    pub h_class: u32,
    pub status: u32,
    pub params_size: u32,
    pub flags: u32,
    pub reserved: [u8; 4],
}

const _: () = assert!(core::mem::size_of::<RmAllocHeader>() == 32);

impl RmAllocHeader {
    pub const SIZE: usize = 32;

    pub fn encode(&self, writer: &mut ByteWriter<'_>) -> Result<()> {
        writer.write_u32_le(self.h_client)?;
        writer.write_u32_le(self.h_parent)?;
        writer.write_u32_le(self.h_object)?;
        writer.write_u32_le(self.h_class)?;
        writer.write_u32_le(self.status)?;
        writer.write_u32_le(self.params_size)?;
        writer.write_u32_le(self.flags)?;
        writer.write_bytes(&self.reserved)
    }

    pub fn decode(view: &mut ByteView<'_>) -> Result<Self> {
        let h_client = view.read_u32_le()?;
        let h_parent = view.read_u32_le()?;
        let h_object = view.read_u32_le()?;
        let h_class = view.read_u32_le()?;
        let status = view.read_u32_le()?;
        let params_size = view.read_u32_le()?;
        let flags = view.read_u32_le()?;
        let mut reserved = [0u8; 4];
        reserved.copy_from_slice(view.read_bytes(4)?);
        Ok(Self {
            h_client,
            h_parent,
            h_object,
            h_class,
            status,
            params_size,
            flags,
            reserved,
        })
    }
}

/// Exact 40-byte header for `RpcFunction::GspRmControl` (`rpc_gsp_rm_control_v03_00`,
/// matching `g_rpc-structures.h` in 620.70.10).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct RmControlHeader {
    pub h_client: u32,
    pub h_object: u32,
    pub cmd: u32,
    pub status: u32,
    pub params_size: u32,
    pub rmapi_rpc_flags: u32,
    pub rmctrl_flags: u32,
    pub rmctrl_access_right: u32,
    pub reserved0: u64,
}

const _: () = assert!(core::mem::size_of::<RmControlHeader>() == 40);

impl RmControlHeader {
    pub const SIZE: usize = 40;

    pub fn encode(&self, writer: &mut ByteWriter<'_>) -> Result<()> {
        writer.write_u32_le(self.h_client)?;
        writer.write_u32_le(self.h_object)?;
        writer.write_u32_le(self.cmd)?;
        writer.write_u32_le(self.status)?;
        writer.write_u32_le(self.params_size)?;
        writer.write_u32_le(self.rmapi_rpc_flags)?;
        writer.write_u32_le(self.rmctrl_flags)?;
        writer.write_u32_le(self.rmctrl_access_right)?;
        writer.write_u64_le(self.reserved0)
    }

    pub fn decode(view: &mut ByteView<'_>) -> Result<Self> {
        Ok(Self {
            h_client: view.read_u32_le()?,
            h_object: view.read_u32_le()?,
            cmd: view.read_u32_le()?,
            status: view.read_u32_le()?,
            params_size: view.read_u32_le()?,
            rmapi_rpc_flags: view.read_u32_le()?,
            rmctrl_flags: view.read_u32_le()?,
            rmctrl_access_right: view.read_u32_le()?,
            reserved0: view.read_u64_le()?,
        })
    }
}

/// Payload for `RpcFunction::Free` (`rpc_free_v03_00`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct RmFreeParams {
    pub h_root: u32,
    pub h_object_parent: u32,
    pub h_object_old: u32,
    pub status: u32,
}

impl RmFreeParams {
    pub const SIZE: usize = 16;

    pub fn encode(&self, writer: &mut ByteWriter<'_>) -> Result<()> {
        writer.write_u32_le(self.h_root)?;
        writer.write_u32_le(self.h_object_parent)?;
        writer.write_u32_le(self.h_object_old)?;
        writer.write_u32_le(self.status)
    }

    pub fn decode(view: &mut ByteView<'_>) -> Result<Self> {
        Ok(Self {
            h_root: view.read_u32_le()?,
            h_object_parent: view.read_u32_le()?,
            h_object_old: view.read_u32_le()?,
            status: view.read_u32_le()?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gsp_system_info_roundtrip() {
        let info = GspSystemInfo {
            gpu_phys_addr: 0xA200_0000,
            gpu_phys_fb_addr: 0x60_0000_0000,
            gpu_phys_inst_addr: 0x62_0000_0000,
            gpu_phys_io_addr: 0,
            nv_domain_bus_device_func: GspSystemInfo::pack_bdf(0, 1, 0, 0),
            sim_env: 0,
            is_secondary: 1,
            b_is_passthrough: 0,
            _pad0: [0; 2],
            pci_vendor_id: 0x10DE,
            pci_device_id: 0x2D83,
            pci_sub_vendor_id: 0x10DE,
            pci_sub_device_id: 0x0000,
            max_user_va: 0x0000_7FFF_FFFF_F000,
            pci_config_mirror_base: 0x0008_8000,
            pci_config_mirror_size: 0x1000,
            pcie_atomics_op_mask: 0,
            pcie_atomics_cplt_mask: 0,
        };
        let mut buf = [0u8; GspSystemInfo::SIZE];
        let mut w = ByteWriter::new(&mut buf);
        info.encode(&mut w).unwrap();
        assert_eq!(w.written(), GspSystemInfo::SIZE);
        assert_eq!(
            GspSystemInfo::decode(&mut ByteView::new(&buf)).unwrap(),
            info
        );
    }

    #[test]
    fn encode_registry_table_pm_keys() {
        let entries = [
            RegistryEntry {
                name: "EnableDynamicPowerManagement",
                value: RegistryValue::Dword(2),
            },
            RegistryEntry {
                name: "RMForcePcieGen",
                value: RegistryValue::Dword(4),
            },
        ];
        let mut buf = [0u8; 256];
        let mut w = ByteWriter::new(&mut buf);
        let written = encode_registry_table(&entries, &mut w).unwrap();
        assert_eq!(written, w.written());

        let mut v = ByteView::new(&buf[..written]);
        assert_eq!(v.read_u32_le().unwrap(), written as u32);
        assert_eq!(v.read_u32_le().unwrap(), 2);
    }

    #[test]
    fn rm_headers_roundtrip() {
        let alloc = RmAllocHeader {
            h_client: 0xC1D0_0001,
            h_parent: 0xC1D0_0001,
            h_object: 0x0000_0080,
            h_class: 0x0000_0080,
            status: 0,
            params_size: 64,
            flags: 0,
            reserved: [0; 4],
        };
        let mut abuf = [0u8; RmAllocHeader::SIZE];
        alloc.encode(&mut ByteWriter::new(&mut abuf)).unwrap();
        assert_eq!(
            RmAllocHeader::decode(&mut ByteView::new(&abuf)).unwrap(),
            alloc
        );

        let ctrl = RmControlHeader {
            h_client: 0xC1D0_0001,
            h_object: 0x0000_0080,
            cmd: 0x2080_0101,
            status: 0,
            params_size: 16,
            rmapi_rpc_flags: 0,
            rmctrl_flags: 0,
            rmctrl_access_right: 0,
            reserved0: 0,
        };
        let mut cbuf = [0u8; RmControlHeader::SIZE];
        ctrl.encode(&mut ByteWriter::new(&mut cbuf)).unwrap();
        assert_eq!(
            RmControlHeader::decode(&mut ByteView::new(&cbuf)).unwrap(),
            ctrl
        );

        let free = RmFreeParams {
            h_root: 0xC1D0_0001,
            h_object_parent: 0xC1D0_0001,
            h_object_old: 0x0000_0080,
            status: 0,
        };
        let mut fbuf = [0u8; RmFreeParams::SIZE];
        free.encode(&mut ByteWriter::new(&mut fbuf)).unwrap();
        assert_eq!(
            RmFreeParams::decode(&mut ByteView::new(&fbuf)).unwrap(),
            free
        );
    }
}
