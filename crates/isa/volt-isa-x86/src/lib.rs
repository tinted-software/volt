//! Zero-copy `#![no_std]` x86 / x86_64 decoder and encoder.

#![no_std]

pub mod decode;
pub mod encode;
pub mod insn;
pub mod reg;

pub use decode::*;
pub use encode::*;
pub use insn::*;
pub use reg::*;

#[cfg(test)]
mod tests;
