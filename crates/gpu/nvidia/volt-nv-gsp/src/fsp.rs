//! Zero-copy `#![no_std]` Blackwell/Hopper FSP (Firmware Security Processor) Chain-of-Trust (CoT).
//!
//! Encodes the MCTP + NVDM CoT packet (`NVDM_PAYLOAD_COT` v2) from `fmc-*.bin` sections
//! (`hash`, `publickey`, `signature`, `image`) and transmits it via FSP EMEM channel 0 so
//! FSP authenticates FMC, lifts the `0xBADF4100` PRI fence on `NV_PGSP`, and launches GSP-RM.

use volt_core::{ByteWriter, Error, Result};
use volt_hal::{Clock, MmioRegion};
use volt_nv_hw::regs::fsp;

/// Single-packet MCTP transport header (`SOM=1 | EOM=1`).
pub const MCTP_HEADER_SINGLE_PACKET: u32 = (1 << 31) | (1 << 30);

/// MCTP vendor-PCI + NVIDIA vendor ID (`0x10DE`) + `NVDM_TYPE_COT` (`0x14`).
pub const MCTP_MSG_HEADER_COT: u32 = (0x14 << 24) | (0x10DE << 8) | 0x7E;

/// Exact packed wire size of `NVDM_PAYLOAD_COT` (860 bytes).
pub const NVDM_PAYLOAD_COT_SIZE: usize = 860;

/// Exact total CoT packet size including 8-byte MCTP/NVDM header (868 bytes = 217 DWORDs).
pub const FSP_COT_PACKET_SIZE: usize = 8 + NVDM_PAYLOAD_COT_SIZE;

/// Zero-copy builder parameters for Blackwell `NVDM_PAYLOAD_COT` (version 2).
#[derive(Debug, Clone, Copy)]
pub struct FspCotParams<'a> {
    pub version: u16,
    /// Coherent DMA address of `fmc-*.bin`'s `image` section.
    pub gsp_fmc_sysmem_offset: u64,
    /// FRTS offset from the end of VRAM (typically `frts_size + vga_workspace_size = 0x120000`).
    pub frts_vidmem_offset: u64,
    /// FRTS size in VRAM (typically 1 MiB = `0x10_0000`).
    pub frts_vidmem_size: u32,
    /// 48-byte SHA-384 hash from `fmc-*.bin` `hash` section.
    pub hash384: &'a [u8],
    /// Public key bytes from `fmc-*.bin` `publickey` section (zero-padded to 384 bytes).
    pub public_key: &'a [u8],
    /// Signature bytes from `fmc-*.bin` `signature` section (zero-padded to 384 bytes).
    pub signature: &'a [u8],
    /// Coherent DMA address of `GspFmcBootParams`.
    pub gsp_boot_args_sysmem_offset: u64,
}

/// Encodes the full 868-byte MCTP + NVDM CoT packet into `out` with zero heap allocation.
pub fn encode_fsp_cot_packet(params: &FspCotParams<'_>, out: &mut [u8]) -> Result<usize> {
    if out.len() < FSP_COT_PACKET_SIZE {
        return Err(Error::BufferTooSmall);
    }
    if params.hash384.len() > 48 || params.public_key.len() > 384 || params.signature.len() > 384 {
        return Err(Error::InvalidEncoding);
    }

    let mut w = ByteWriter::new(out);
    // 8-byte MCTP transport + NVDM message header.
    w.write_u32_le(MCTP_HEADER_SINGLE_PACKET)?;
    w.write_u32_le(MCTP_MSG_HEADER_COT)?;

    // Packed `NVDM_PAYLOAD_COT` (860 bytes).
    w.write_bytes(&params.version.to_le_bytes())?;
    w.write_bytes(&(NVDM_PAYLOAD_COT_SIZE as u16).to_le_bytes())?;
    w.write_u64_le(params.gsp_fmc_sysmem_offset)?;
    w.write_u64_le(0)?; // frtsSysmemOffset
    w.write_u32_le(0)?; // frtsSysmemSize
    w.write_u64_le(params.frts_vidmem_offset)?;
    w.write_u32_le(params.frts_vidmem_size)?;

    write_padded(&mut w, params.hash384, 48)?;
    write_padded(&mut w, params.public_key, 384)?;
    write_padded(&mut w, params.signature, 384)?;

    w.write_u64_le(params.gsp_boot_args_sysmem_offset)?;
    Ok(w.written())
}

fn write_padded(w: &mut ByteWriter<'_>, src: &[u8], total: usize) -> Result<()> {
    w.write_bytes(src)?;
    let pad = total - src.len();
    let zeros = [0u8; 64];
    let mut rem = pad;
    while rem > 0 {
        let n = rem.min(zeros.len());
        w.write_bytes(&zeros[..n])?;
        rem -= n;
    }
    Ok(())
}

/// Polls `NV_THERM_I2CS_SCRATCH` until Blackwell FSP reports `0xFF` (`FSP_BOOT_COMPLETE_SUCCESS`).
pub fn wait_fsp_secure_boot<M: MmioRegion, C: Clock>(
    bar0: &M,
    clock: &C,
    timeout_us: u64,
) -> Result<u32> {
    let deadline = clock
        .now_ns()
        .saturating_add(timeout_us.saturating_mul(1_000));
    loop {
        let val = bar0.read32(fsp::NV_THERM_I2CS_SCRATCH)?;
        if val == fsp::FSP_BOOT_COMPLETE_SUCCESS {
            return Ok(val);
        }
        if clock.now_ns() >= deadline {
            return Err(Error::TimedOut);
        }
        clock.sleep_us(2_000);
    }
}

/// Parsed 5-DWORD FSP `NVDM_PAYLOAD_COMMAND_RESPONSE` message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FspCmdResponse {
    pub mctp_hdr: u32,
    pub nvdm_hdr: u32,
    pub task_id: u32,
    pub command_nvdm_type: u32,
    pub error_code: u32,
}

/// Sends an encoded MCTP/NVDM packet over FSP EMEM channel 0 and polls for FSP's response.
pub fn send_fsp_emem_packet<M: MmioRegion, C: Clock>(
    bar0: &M,
    clock: &C,
    packet: &[u8],
    timeout_us: u64,
) -> Result<FspCmdResponse> {
    if packet.is_empty() || packet.len() % 4 != 0 {
        return Err(Error::Misaligned);
    }

    // Wait for FSP command queue channel 0 to be empty (HEAD == TAIL).
    let deadline = clock
        .now_ns()
        .saturating_add(timeout_us.saturating_mul(1_000));
    while bar0.read32(fsp::NV_PFSP_QUEUE_HEAD_0)? != bar0.read32(fsp::NV_PFSP_QUEUE_TAIL_0)? {
        if clock.now_ns() >= deadline {
            return Err(Error::TimedOut);
        }
        clock.sleep_us(1_000);
    }

    // Write packet DWORDs into FSP EMEM starting at offset 0 with auto-increment.
    bar0.write32(fsp::NV_PFSP_EMEMC_0, fsp::EMEMC_AINCW)?;
    for chunk in packet.chunks_exact(4) {
        let word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        bar0.write32(fsp::NV_PFSP_EMEMD_0, word)?;
    }

    // Update TAIL = last dword offset, then HEAD = 0 to notify FSP.
    let tail_offset = (packet.len() - 4) as u32;
    bar0.write32(fsp::NV_PFSP_QUEUE_TAIL_0, tail_offset)?;
    bar0.write32(fsp::NV_PFSP_QUEUE_HEAD_0, 0)?;

    // Wait for FSP to post a response in MSGQ (HEAD != TAIL).
    let resp_deadline = clock
        .now_ns()
        .saturating_add(timeout_us.saturating_mul(1_000));
    loop {
        let msg_head = bar0.read32(fsp::NV_PFSP_MSGQ_HEAD_0)?;
        let msg_tail = bar0.read32(fsp::NV_PFSP_MSGQ_TAIL_0)?;
        if msg_head != msg_tail {
            // Read all 5 DWORDs of `NVDM_PAYLOAD_COMMAND_RESPONSE` from EMEM.
            bar0.write32(fsp::NV_PFSP_EMEMC_0, fsp::EMEMC_AINCR)?;
            let resp = FspCmdResponse {
                mctp_hdr: bar0.read32(fsp::NV_PFSP_EMEMD_0)?,
                nvdm_hdr: bar0.read32(fsp::NV_PFSP_EMEMD_0)?,
                task_id: bar0.read32(fsp::NV_PFSP_EMEMD_0)?,
                command_nvdm_type: bar0.read32(fsp::NV_PFSP_EMEMD_0)?,
                error_code: bar0.read32(fsp::NV_PFSP_EMEMD_0)?,
            };
            // Acknowledge MSGQ by setting HEAD = TAIL.
            bar0.write32(fsp::NV_PFSP_MSGQ_HEAD_0, msg_tail)?;
            return Ok(resp);
        }
        if clock.now_ns() >= resp_deadline {
            return Err(Error::TimedOut);
        }
        clock.sleep_us(2_000);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_cot_packet_exact_868_bytes() {
        let hash = [0xAAu8; 48];
        let pubkey = [0xBBu8; 97];
        let sig = [0xCCu8; 96];
        let params = FspCotParams {
            version: 2,
            gsp_fmc_sysmem_offset: 0x1_0000_0000,
            frts_vidmem_offset: 0x12_0000,
            frts_vidmem_size: 0x10_0000,
            hash384: &hash,
            public_key: &pubkey,
            signature: &sig,
            gsp_boot_args_sysmem_offset: 0x2_0000_0000,
        };
        let mut buf = [0u8; FSP_COT_PACKET_SIZE];
        let n = encode_fsp_cot_packet(&params, &mut buf).unwrap();
        assert_eq!(n, FSP_COT_PACKET_SIZE);
        assert_eq!(
            u32::from_le_bytes(buf[0..4].try_into().unwrap()),
            MCTP_HEADER_SINGLE_PACKET
        );
        assert_eq!(
            u32::from_le_bytes(buf[4..8].try_into().unwrap()),
            MCTP_MSG_HEADER_COT
        );
        assert_eq!(u16::from_le_bytes(buf[8..10].try_into().unwrap()), 2);
        assert_eq!(
            u16::from_le_bytes(buf[10..12].try_into().unwrap()),
            NVDM_PAYLOAD_COT_SIZE as u16
        );
    }
}
