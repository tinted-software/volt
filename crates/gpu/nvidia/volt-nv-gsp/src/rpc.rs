//! Zero-copy NVIDIA GSP-RM RPC wire framing (`NV_VGPU_MSG_*`).

use volt_core::{ByteView, ByteWriter, Error, Result};

/// ASCII `"VRPC"` signature in little-endian (`0x43505256`).
pub const GSP_RPC_SIGNATURE: u32 = 0x4350_5256;

/// GSP-RM v3 RPC header version (`(3 << 24)`).
pub const GSP_RPC_HEADER_VERSION: u32 = 0x0300_0000;

/// Core GSP-RM R620 RPC function IDs (`NV_VGPU_MSG_FUNCTION_*` & `NV_VGPU_MSG_EVENT_*`,
/// matching `rpc_global_enums.h` in open-gpu-kernel-modules 620.70.10).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum RpcFunction {
    Nop = 0,
    SetGuestSystemInfo = 1,
    AllocRoot = 2,
    AllocDevice = 3,
    AllocMemory = 4,
    AllocCtxDma = 5,
    AllocChannelDma = 6,
    Free = 10,
    UnloadingGuestDriver = 19,
    ContinuationRecord = 71,
    GspRmControl = 76,
    GspRmAlloc = 103,
    /// Async event sent by GSP firmware once initialization completes (`0x1001`).
    GspInitDone = 0x1001,
    /// Async event requesting the host CPU to execute a register sequencer script (`0x1002`).
    GspRunCpuSequencer = 0x1002,
}

impl RpcFunction {
    pub const fn from_u32(val: u32) -> Option<Self> {
        match val {
            0 => Some(Self::Nop),
            1 => Some(Self::SetGuestSystemInfo),
            2 => Some(Self::AllocRoot),
            3 => Some(Self::AllocDevice),
            4 => Some(Self::AllocMemory),
            5 => Some(Self::AllocCtxDma),
            6 => Some(Self::AllocChannelDma),
            10 => Some(Self::Free),
            19 => Some(Self::UnloadingGuestDriver),
            71 => Some(Self::ContinuationRecord),
            76 => Some(Self::GspRmControl),
            103 => Some(Self::GspRmAlloc),
            0x1001 => Some(Self::GspInitDone),
            0x1002 => Some(Self::GspRunCpuSequencer),
            _ => None,
        }
    }
}

/// Fixed 32-byte GSP RPC message header (`rpc_message_header_v03_00`, matching
/// `g_rpc-message-header.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct GspRpcHeader {
    /// `+0x00`: `(3 << 24)` (`0x0300_0000`).
    pub header_version: u32,
    /// `+0x04`: `"VRPC"` (`0x4350_5256`).
    pub signature: u32,
    /// `+0x08`: Total length in bytes including this 32-byte header and payload.
    pub length: u32,
    /// `+0x0C`: `NV_VGPU_MSG_FUNCTION_*` or `NV_VGPU_MSG_EVENT_*`.
    pub rpc_function: u32,
    /// `+0x10`: `NV_STATUS` returned by GSP-RM (`0xFFFF` sentinel on request).
    pub rpc_result: u32,
    /// `+0x14`: Private result (`0xFFFF` sentinel on request).
    pub rpc_result_private: u32,
    /// `+0x18`: Monotonic RPC sequence number.
    pub sequence: u32,
    /// `+0x1C`: `rpc_message_rpc_union_field_v` (`spare` / `cpuRmGfid`).
    pub cpu_rm_gfid: u32,
}

impl GspRpcHeader {
    pub const SIZE: usize = 32;
    pub const RESULT_SENTINEL: u32 = 0xFFFF;

    /// Constructs a new outbound GSP RPC header for `function` with `payload_len` bytes of payload.
    #[inline]
    pub const fn new(function: RpcFunction, sequence: u32, payload_len: usize) -> Self {
        Self {
            header_version: GSP_RPC_HEADER_VERSION,
            signature: GSP_RPC_SIGNATURE,
            length: (Self::SIZE + payload_len) as u32,
            rpc_function: function as u32,
            rpc_result: Self::RESULT_SENTINEL,
            rpc_result_private: Self::RESULT_SENTINEL,
            sequence,
            cpu_rm_gfid: 0,
        }
    }

    /// Returns the payload byte length (excluding this 32-byte header).
    #[inline]
    pub const fn payload_len(&self) -> Result<usize> {
        let total = self.length as usize;
        if total < Self::SIZE {
            Err(Error::InvalidEncoding)
        } else {
            Ok(total - Self::SIZE)
        }
    }

    pub fn decode(view: &mut ByteView<'_>) -> Result<Self> {
        let hdr = Self {
            header_version: view.read_u32_le()?,
            signature: view.read_u32_le()?,
            length: view.read_u32_le()?,
            rpc_function: view.read_u32_le()?,
            rpc_result: view.read_u32_le()?,
            rpc_result_private: view.read_u32_le()?,
            sequence: view.read_u32_le()?,
            cpu_rm_gfid: view.read_u32_le()?,
        };
        if hdr.header_version != GSP_RPC_HEADER_VERSION
            || hdr.signature != GSP_RPC_SIGNATURE
            || hdr.length < Self::SIZE as u32
        {
            return Err(Error::InvalidEncoding);
        }
        Ok(hdr)
    }

    pub fn encode(&self, writer: &mut ByteWriter<'_>) -> Result<()> {
        writer.write_u32_le(self.header_version)?;
        writer.write_u32_le(self.signature)?;
        writer.write_u32_le(self.length)?;
        writer.write_u32_le(self.rpc_function)?;
        writer.write_u32_le(self.rpc_result)?;
        writer.write_u32_le(self.rpc_result_private)?;
        writer.write_u32_le(self.sequence)?;
        writer.write_u32_le(self.cpu_rm_gfid)
    }
}
