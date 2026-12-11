//! Zero-copy NVIDIA GSP-RM RPC wire framing (`NV_VGPU_MSG_*`).

use volt_core::{ByteView, ByteWriter, Error, Result};

/// ASCII `"VRPC"` signature in little-endian (`0x43505256`).
pub const GSP_RPC_SIGNATURE: u32 = 0x4350_5256;

/// GSP-RM v3 RPC header version (`(3 << 24)`).
pub const GSP_RPC_HEADER_VERSION: u32 = 0x0300_0000;

/// Core GSP-RM RPC function IDs (`NV_VGPU_MSG_FUNCTION_*` & `NV_VGPU_MSG_EVENT_*`).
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
    GspRmAlloc = 72,
    GspRmControl = 73,
    GspSetSystemInfo = 76,
    SetRegistry = 77,
    GspInitPostObjGpu = 78,
    UnloadingGuestDriver = 19,
    /// Async event sent by GSP firmware once initialization completes.
    GspInitDone = 4096,
    /// Async event requesting the host CPU to execute a register sequencer script.
    GspRunCpuSequencer = 4097,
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
            72 => Some(Self::GspRmAlloc),
            73 => Some(Self::GspRmControl),
            76 => Some(Self::GspSetSystemInfo),
            77 => Some(Self::SetRegistry),
            78 => Some(Self::GspInitPostObjGpu),
            4096 => Some(Self::GspInitDone),
            4097 => Some(Self::GspRunCpuSequencer),
            _ => None,
        }
    }
}

/// Fixed 32-byte GSP RPC message header (`rpc_message_header_v`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct GspRpcHeader {
    pub signature: u32,
    pub header_version: u32,
    pub rpc_function: u32,
    /// Total length in bytes including this 32-byte header and the payload.
    pub length: u32,
    pub rpc_result: u32,
    pub rpc_result_private: u32,
    pub sequence: u32,
    pub flags: u32,
}

impl GspRpcHeader {
    pub const SIZE: usize = 32;

    /// Constructs a new outbound GSP RPC header for `function` with `payload_len` bytes of payload.
    #[inline]
    pub const fn new(function: RpcFunction, sequence: u32, payload_len: usize) -> Self {
        Self {
            signature: GSP_RPC_SIGNATURE,
            header_version: GSP_RPC_HEADER_VERSION,
            rpc_function: function as u32,
            length: (Self::SIZE + payload_len) as u32,
            rpc_result: 0,
            rpc_result_private: 0,
            sequence,
            flags: 0,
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
            signature: view.read_u32_le()?,
            header_version: view.read_u32_le()?,
            rpc_function: view.read_u32_le()?,
            length: view.read_u32_le()?,
            rpc_result: view.read_u32_le()?,
            rpc_result_private: view.read_u32_le()?,
            sequence: view.read_u32_le()?,
            flags: view.read_u32_le()?,
        };
        if hdr.signature != GSP_RPC_SIGNATURE || hdr.length < Self::SIZE as u32 {
            return Err(Error::InvalidEncoding);
        }
        Ok(hdr)
    }

    pub fn encode(&self, writer: &mut ByteWriter<'_>) -> Result<()> {
        writer.write_u32_le(self.signature)?;
        writer.write_u32_le(self.header_version)?;
        writer.write_u32_le(self.rpc_function)?;
        writer.write_u32_le(self.length)?;
        writer.write_u32_le(self.rpc_result)?;
        writer.write_u32_le(self.rpc_result_private)?;
        writer.write_u32_le(self.sequence)?;
        writer.write_u32_le(self.flags)
    }
}
