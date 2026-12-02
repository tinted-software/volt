//! GFX10 PM4 `Vec<u32>` command buffer backed by `volt_hw::amdgpu::pm4`.
#![allow(dead_code)]

use alloc::vec::Vec;
pub use volt_hw::amdgpu::pm4::*;

/// Dynamic buffer of PM4 dwords implementing [`Pm4Sink`].
#[derive(Default, Debug, Clone)]
pub struct Pm4 {
    pub dwords: Vec<u32>,
}

impl Pm4 {
    pub fn new() -> Self {
        Self { dwords: Vec::new() }
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self {
            dwords: Vec::with_capacity(cap),
        }
    }

    pub fn clear(&mut self) {
        self.dwords.clear();
    }

    pub fn len(&self) -> usize {
        self.dwords.len()
    }

    pub fn is_empty(&self) -> bool {
        self.dwords.is_empty()
    }

    pub fn push(&mut self, dw: u32) {
        self.dwords.push(dw);
    }

    pub fn extend(&mut self, words: &[u32]) {
        self.dwords.extend_from_slice(words);
    }
}

impl Pm4Sink for Pm4 {
    fn push_dw(&mut self, dw: u32) {
        self.dwords.push(dw);
    }

    fn len_dwords(&self) -> usize {
        self.dwords.len()
    }

    fn extend_dwords(&mut self, words: &[u32]) {
        self.dwords.extend_from_slice(words);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn padding_uses_header_only_nops() {
        let mut pm4 = Pm4::new();
        pm4.num_instances(1);
        pm4.pad_to(32);
        assert_eq!(pm4.len(), 32);
        assert!(pm4.dwords[2..].iter().all(|&dw| dw == 0xffff_1000));
    }
}
