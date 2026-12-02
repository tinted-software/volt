//! GFX10 PM4 command stream packet definitions and allocation-free encoder.
#![allow(dead_code)]

pub const PKT3_NOP: u32 = 0x10;
pub const PKT3_SET_BASE: u32 = 0x11;
pub const PKT3_CLEAR_STATE: u32 = 0x12;
pub const PKT3_DISPATCH_DIRECT: u32 = 0x15;
pub const PKT3_DISPATCH_INDIRECT: u32 = 0x16;
pub const PKT3_DRAW_INDEX_2: u32 = 0x27;
pub const PKT3_CONTEXT_CONTROL: u32 = 0x28;
pub const PKT3_INDEX_TYPE: u32 = 0x2A;
pub const PKT3_DRAW_INDEX_AUTO: u32 = 0x2D;
pub const PKT3_NUM_INSTANCES: u32 = 0x2F;
pub const PKT3_EVENT_WRITE: u32 = 0x46;
pub const PKT3_RELEASE_MEM: u32 = 0x49;
pub const PKT3_ACQUIRE_MEM: u32 = 0x58;
pub const PKT3_SET_CONFIG_REG: u32 = 0x68;
pub const PKT3_SET_CONTEXT_REG: u32 = 0x69;
pub const PKT3_SET_SH_REG: u32 = 0x76;
pub const PKT3_SET_UCONFIG_REG: u32 = 0x79;
pub const PKT3_SET_UCONFIG_REG_INDEX: u32 = 0x7A;

/// `EVENT_WRITE` event types (values of `VGT_EVENT_TYPE`).
///
/// The payload encoding is `EVENT_TYPE(x) | EVENT_INDEX(i << 8)`; index 0 is
/// the plain "flush, no timestamp destination" form.
pub const EVENT_CACHE_FLUSH_AND_INV_TS: u32 = 20;
pub const EVENT_FLUSH_AND_INV_CB_DATA: u32 = 45;

pub const SI_CONFIG_REG_OFFSET: u32 = 0x08000;
pub const SI_CONTEXT_REG_OFFSET: u32 = 0x28000;
pub const SI_SH_REG_OFFSET: u32 = 0x0B000;
pub const SI_UCONFIG_REG_OFFSET: u32 = 0x30000;

/// GFX10 header-only NOP; count 0x3fff is special (Mesa `PKT3_NOP_PAD`).
pub const PM4_NOP_1DW: u32 = packet3(PKT3_NOP, 0x3fff);

#[inline(always)]
pub const fn packet3(op: u32, count_minus_one: u32) -> u32 {
    (3 << 30) | ((count_minus_one & 0x3FFF) << 16) | ((op & 0xFF) << 8)
}

/// Static-dispatch dword sink for encoding PM4 packets into either a kernel
/// ring buffer (`Pm4Slice`) or a userspace `Vec<u32>` command buffer.
pub trait Pm4Sink {
    fn push_dw(&mut self, dw: u32);
    fn len_dwords(&self) -> usize;

    fn extend_dwords(&mut self, words: &[u32]) {
        for &w in words {
            self.push_dw(w);
        }
    }

    fn set_context_reg(&mut self, reg_byte_addr: u32, val: u32) {
        debug_assert!(reg_byte_addr >= SI_CONTEXT_REG_OFFSET);
        let reg_dw = (reg_byte_addr - SI_CONTEXT_REG_OFFSET) >> 2;
        self.push_dw(packet3(PKT3_SET_CONTEXT_REG, 1));
        self.push_dw(reg_dw);
        self.push_dw(val);
    }

    fn set_context_reg_seq(&mut self, start_byte_addr: u32, vals: &[u32]) {
        debug_assert!(start_byte_addr >= SI_CONTEXT_REG_OFFSET);
        let reg_dw = (start_byte_addr - SI_CONTEXT_REG_OFFSET) >> 2;
        self.push_dw(packet3(PKT3_SET_CONTEXT_REG, vals.len() as u32));
        self.push_dw(reg_dw);
        self.extend_dwords(vals);
    }

    fn set_context_reg_idx(&mut self, reg_byte_addr: u32, idx: u32, val: u32) {
        debug_assert!(reg_byte_addr >= SI_CONTEXT_REG_OFFSET);
        let reg_dw = (reg_byte_addr - SI_CONTEXT_REG_OFFSET) >> 2;
        self.push_dw(packet3(PKT3_SET_CONTEXT_REG, 1));
        self.push_dw(reg_dw | ((idx & 0xF) << 28));
        self.push_dw(val);
    }

    fn set_sh_reg(&mut self, reg_byte_addr: u32, val: u32) {
        debug_assert!(reg_byte_addr >= SI_SH_REG_OFFSET);
        let reg_dw = (reg_byte_addr - SI_SH_REG_OFFSET) >> 2;
        self.push_dw(packet3(PKT3_SET_SH_REG, 1));
        self.push_dw(reg_dw);
        self.push_dw(val);
    }

    fn set_sh_reg_seq(&mut self, start_byte_addr: u32, vals: &[u32]) {
        debug_assert!(start_byte_addr >= SI_SH_REG_OFFSET);
        let reg_dw = (start_byte_addr - SI_SH_REG_OFFSET) >> 2;
        self.push_dw(packet3(PKT3_SET_SH_REG, vals.len() as u32));
        self.push_dw(reg_dw);
        self.extend_dwords(vals);
    }

    fn set_uconfig_reg(&mut self, reg_byte_addr: u32, val: u32) {
        debug_assert!(reg_byte_addr >= SI_UCONFIG_REG_OFFSET);
        let reg_dw = (reg_byte_addr - SI_UCONFIG_REG_OFFSET) >> 2;
        self.push_dw(packet3(PKT3_SET_UCONFIG_REG, 1));
        self.push_dw(reg_dw);
        self.push_dw(val);
    }

    fn set_uconfig_reg_idx(&mut self, reg_byte_addr: u32, idx: u32, val: u32) {
        debug_assert!(reg_byte_addr >= SI_UCONFIG_REG_OFFSET);
        let reg_dw = (reg_byte_addr - SI_UCONFIG_REG_OFFSET) >> 2;
        self.push_dw(packet3(PKT3_SET_UCONFIG_REG_INDEX, 1));
        self.push_dw(reg_dw | ((idx & 0xF) << 28));
        self.push_dw(val);
    }

    fn context_control(&mut self) {
        self.push_dw(packet3(PKT3_CONTEXT_CONTROL, 1));
        self.push_dw(0x8000_0000); // S_281_UPDATE_LOAD_ENABLES(1)
        self.push_dw(0x8000_0000); // S_282_UPDATE_SHADOW_ENABLES(1)
    }

    fn clear_state(&mut self) {
        self.push_dw(packet3(PKT3_CLEAR_STATE, 0));
        self.push_dw(0);
    }

    fn num_instances(&mut self, count: u32) {
        self.push_dw(packet3(PKT3_NUM_INSTANCES, 0));
        self.push_dw(count);
    }

    /// `DRAW_INDEX_AUTO(count, DI_SRC_SEL_AUTO_INDEX)`.
    fn draw_index_auto(&mut self, count: u32) {
        self.push_dw(packet3(PKT3_DRAW_INDEX_AUTO, 1));
        self.push_dw(count);
        self.push_dw(0x0000_0002); // V_0287F0_DI_SRC_SEL_AUTO_INDEX
    }

    /// `DRAW_INDEX_2(max_size, va_lo, va_hi, count, DI_SRC_SEL_DMA)`.
    fn draw_index_2(&mut self, max_size: u32, va: u64, count: u32) {
        self.push_dw(packet3(PKT3_DRAW_INDEX_2, 4));
        self.push_dw(max_size);
        self.push_dw(va as u32);
        self.push_dw((va >> 32) as u32);
        self.push_dw(count);
        self.push_dw(0x0000_0000); // V_0287F0_DI_SRC_SEL_DMA
    }

    /// `EVENT_WRITE(event_type, index)`.
    fn event_write(&mut self, event_type: u32, index: u32) {
        self.push_dw(packet3(PKT3_EVENT_WRITE, 0));
        self.push_dw((event_type & 0xFF) | ((index & 0xF) << 8));
    }

    /// `RELEASE_MEM` with EOP fence and cache flush/invalidation (7 dwords).
    fn release_mem(
        &mut self,
        event_type: u32,
        event_index: u32,
        gcr_cntl: u32,
        dst_sel: u32,
        int_sel: u32,
        data_sel: u32,
        gpu_va: u64,
        data: u32,
    ) {
        self.push_dw(packet3(PKT3_RELEASE_MEM, 6));
        let w0 = (event_type & 0xff) | ((event_index & 0xf) << 8) | ((gcr_cntl & 0xfffff) << 12);
        let w1 = (dst_sel & 0x3) << 16 | (int_sel & 0x7) << 24 | (data_sel & 0x7) << 29;
        self.push_dw(w0);
        self.push_dw(w1);
        self.push_dw(gpu_va as u32);
        self.push_dw((gpu_va >> 32) as u32);
        self.push_dw(data);
        self.push_dw(0); // immediate data hi
        self.push_dw(0); // unused
    }

    /// Pad to a multiple of `align_dwords` using standard header-only NOPs.
    fn pad_to(&mut self, align_dwords: usize) {
        let rem = self.len_dwords() % align_dwords;
        if rem == 0 {
            return;
        }
        let pad = align_dwords - rem;
        for _ in 0..pad {
            self.push_dw(PM4_NOP_1DW);
        }
    }
}

/// Fixed-capacity, allocation-free PM4 encoder writing into a caller-supplied
/// slice (e.g. a kernel ring buffer or DMA indirect buffer).
pub struct Pm4Slice<'a> {
    buf: &'a mut [u32],
    pos: usize,
    overflowed: bool,
}

impl<'a> Pm4Slice<'a> {
    pub fn new(buf: &'a mut [u32]) -> Self {
        Self {
            buf,
            pos: 0,
            overflowed: false,
        }
    }

    pub fn written(&self) -> &[u32] {
        &self.buf[..self.pos]
    }

    pub fn overflowed(&self) -> bool {
        self.overflowed
    }
}

impl Pm4Sink for Pm4Slice<'_> {
    fn push_dw(&mut self, dw: u32) {
        if self.pos < self.buf.len() {
            self.buf[self.pos] = dw;
            self.pos += 1;
        } else {
            self.overflowed = true;
        }
    }

    fn len_dwords(&self) -> usize {
        self.pos
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slice_padding_uses_header_only_nops() {
        let mut storage = [0u32; 64];
        let mut pm4 = Pm4Slice::new(&mut storage);
        pm4.num_instances(1);
        pm4.pad_to(32);
        assert!(!pm4.overflowed());
        assert_eq!(pm4.written().len(), 32);
        assert!(pm4.written()[2..].iter().all(|&dw| dw == 0xffff_1000));
    }
}
