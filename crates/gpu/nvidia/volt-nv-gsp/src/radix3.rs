//! Zero-copy `#![no_std]` NVIDIA GSP Radix-3 page-table builder.
//!
//! GSP-RM consumes large sysmem allocations (such as the ~60 MiB `.fwimage` ELF) via a
//! 3-level 4 KiB page table (512 `u64` DMA addresses per page):
//! - Level 0 (root): 1 page pointing to Level 1 pages
//! - Level 1 (mid): `ceil(l2_pages / 512)` pages pointing to Level 2 pages
//! - Level 2 (leaf): `ceil(data_pages / 512)` pages pointing to 4 KiB data pages

use crate::queue::GSP_PAGE_SIZE;
use volt_core::{Error, Result};

/// Number of 64-bit DMA address entries per 4 KiB Radix-3 page (`4096 / 8 = 512`).
pub const RADIX3_ENTRIES_PER_PAGE: usize = GSP_PAGE_SIZE / 8;

/// Computed page counts and byte offsets for a 3-level Radix-3 page table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Radix3Layout {
    pub data_pages: usize,
    pub l2_pages: usize,
    pub l1_pages: usize,
    pub l0_pages: usize,
    pub total_table_pages: usize,
}

impl Radix3Layout {
    /// Computes the exact Radix-3 page table dimensions for a buffer of `data_size` bytes.
    pub fn compute(data_size: usize) -> Result<Self> {
        if data_size == 0 {
            return Err(Error::InvalidEncoding);
        }
        let data_pages = data_size.div_ceil(GSP_PAGE_SIZE);
        let l2_pages = data_pages.div_ceil(RADIX3_ENTRIES_PER_PAGE);
        let l1_pages = l2_pages.div_ceil(RADIX3_ENTRIES_PER_PAGE);
        if l1_pages > RADIX3_ENTRIES_PER_PAGE {
            // Exceeds 3-level Radix-3 capacity (512^3 * 4 KiB = 512 GiB).
            return Err(Error::OutOfMemory);
        }
        let l0_pages = 1;
        let total_table_pages = l0_pages + l1_pages + l2_pages;
        Ok(Self {
            data_pages,
            l2_pages,
            l1_pages,
            l0_pages,
            total_table_pages,
        })
    }

    /// Total byte size required for the Radix-3 page table buffer (all 3 levels).
    #[inline]
    pub const fn table_bytes(&self) -> usize {
        self.total_table_pages * GSP_PAGE_SIZE
    }

    /// Byte offset of Level 1 pages within the Radix-3 table buffer.
    #[inline]
    pub const fn l1_offset(&self) -> usize {
        self.l0_pages * GSP_PAGE_SIZE
    }

    /// Byte offset of Level 2 pages within the Radix-3 table buffer.
    #[inline]
    pub const fn l2_offset(&self) -> usize {
        (self.l0_pages + self.l1_pages) * GSP_PAGE_SIZE
    }
}

/// Populates a 3-level Radix-3 page table in `table_buf` for a contiguous DMA buffer
/// starting at `data_dma_base` of `data_size` bytes, with zero heap allocation.
pub fn build_radix3_contiguous(
    table_buf: &mut [u8],
    table_dma_base: u64,
    data_dma_base: u64,
    data_size: usize,
) -> Result<Radix3Layout> {
    let layout = Radix3Layout::compute(data_size)?;
    if table_buf.len() < layout.table_bytes() {
        return Err(Error::BufferTooSmall);
    }

    // Zero the table area before populating entries.
    table_buf
        .get_mut(..layout.table_bytes())
        .ok_or(Error::BufferTooSmall)?
        .fill(0);

    let l1_off = layout.l1_offset();
    let l2_off = layout.l2_offset();

    // Level 0 (root): points to each Level 1 page.
    for i in 0..layout.l1_pages {
        let addr = table_dma_base + (l1_off + i * GSP_PAGE_SIZE) as u64;
        write_u64_le(table_buf, i * 8, addr)?;
    }

    // Level 1 (mid): points to each Level 2 page.
    for i in 0..layout.l2_pages {
        let addr = table_dma_base + (l2_off + i * GSP_PAGE_SIZE) as u64;
        write_u64_le(table_buf, l1_off + i * 8, addr)?;
    }

    // Level 2 (leaf): points to each 4 KiB data page.
    for i in 0..layout.data_pages {
        let addr = data_dma_base + (i * GSP_PAGE_SIZE) as u64;
        write_u64_le(table_buf, l2_off + i * 8, addr)?;
    }

    Ok(layout)
}

/// Populates a 3-level Radix-3 page table in `table_buf` from a slice of non-contiguous
/// 4 KiB DMA page addresses (`page_dma_addrs`), with zero heap allocation.
///
/// This is the standard path for mapping large (~60 MiB) GSP firmware images without
/// requiring 60 MiB of physically contiguous kernel memory.
pub fn build_radix3_scatter(
    table_buf: &mut [u8],
    table_dma_base: u64,
    page_dma_addrs: &[u64],
) -> Result<Radix3Layout> {
    if page_dma_addrs.is_empty() {
        return Err(Error::InvalidEncoding);
    }
    let data_size = page_dma_addrs
        .len()
        .checked_mul(GSP_PAGE_SIZE)
        .ok_or(Error::OutOfMemory)?;
    let layout = Radix3Layout::compute(data_size)?;
    table_buf
        .get_mut(..layout.table_bytes())
        .ok_or(Error::BufferTooSmall)?
        .fill(0);

    let l1_off = layout.l1_offset();
    let l2_off = layout.l2_offset();

    for i in 0..layout.l1_pages {
        let addr = table_dma_base + (l1_off + i * GSP_PAGE_SIZE) as u64;
        write_u64_le(table_buf, i * 8, addr)?;
    }
    for i in 0..layout.l2_pages {
        let addr = table_dma_base + (l2_off + i * GSP_PAGE_SIZE) as u64;
        write_u64_le(table_buf, l1_off + i * 8, addr)?;
    }
    for (i, &page_dma) in page_dma_addrs.iter().enumerate() {
        write_u64_le(table_buf, l2_off + i * 8, page_dma)?;
    }

    Ok(layout)
}

#[inline]
fn write_u64_le(buf: &mut [u8], offset: usize, val: u64) -> Result<()> {
    let end = offset.checked_add(8).ok_or(Error::BufferTooSmall)?;
    buf.get_mut(offset..end)
        .ok_or(Error::BufferTooSmall)?
        .copy_from_slice(&val.to_le_bytes());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use volt_core::ByteView;

    #[test]
    fn radix3_layout_for_63mib_gsp_fw() -> Result<()> {
        // Real GB207 gsp-570.144.bin .fwimage is 0x3c99000 = 63,541,248 bytes (15,513 pages).
        let layout = Radix3Layout::compute(0x03C9_9000)?;
        assert_eq!(layout.data_pages, 15_513);
        assert_eq!(layout.l2_pages, 31); // ceil(15513 / 512) = 31
        assert_eq!(layout.l1_pages, 1);
        assert_eq!(layout.l0_pages, 1);
        assert_eq!(layout.total_table_pages, 33);
        assert_eq!(layout.table_bytes(), 33 * 4096);
        Ok(())
    }

    #[test]
    fn build_radix3_contiguous_entries() -> Result<()> {
        // 3 data pages (12 KiB) -> L0=1, L1=1, L2=1 => 3 table pages.
        let mut table = [0u8; 3 * GSP_PAGE_SIZE];
        let table_dma = 0x1_0000_0000u64;
        let data_dma = 0x2_0000_0000u64;

        let layout = build_radix3_contiguous(&mut table, table_dma, data_dma, 3 * GSP_PAGE_SIZE)?;
        assert_eq!(layout.total_table_pages, 3);

        // L0[0] -> L1 page DMA address
        let l0_0 = ByteView::new(&table).read_u64_le()?;
        assert_eq!(l0_0, table_dma + GSP_PAGE_SIZE as u64);

        // L1[0] -> L2 page DMA address
        let l1_0 =
            ByteView::new(table.get(GSP_PAGE_SIZE..).ok_or(Error::UnexpectedEof)?).read_u64_le()?;
        assert_eq!(l1_0, table_dma + 2 * GSP_PAGE_SIZE as u64);

        // L2[0..3] -> data page DMA addresses
        let mut l2 = ByteView::new(table.get(2 * GSP_PAGE_SIZE..).ok_or(Error::UnexpectedEof)?);
        for i in 0..3 {
            assert_eq!(l2.read_u64_le()?, data_dma + (i * GSP_PAGE_SIZE) as u64);
        }
        Ok(())
    }
}
