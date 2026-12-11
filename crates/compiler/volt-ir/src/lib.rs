//! Unified `#![no_std]` SSA/CFG Intermediate Representation for CPU and GPU/SIMT targets.
//!
//! Uses compact `volt_core::Id<T>` handles for cache-friendly, pointer-free SoA storage.

#![no_std]

use volt_core::Id;

/// Marker type for SSA value handles.
#[derive(Debug)]
pub struct ValueTag;
/// Marker type for basic block handles.
#[derive(Debug)]
pub struct BlockTag;
/// Marker type for IR instruction handles.
#[derive(Debug)]
pub struct InstTag;

pub type ValueId = Id<ValueTag>;
pub type BlockId = Id<BlockTag>;
pub type InstId = Id<InstTag>;

/// Fundamental scalar/vector IR types shared by CPU lifting and GPU shader lowering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Type {
    Void,
    Bool,
    I8,
    I16,
    I32,
    I64,
    F16,
    F32,
    F64,
    Ptr,
}

/// Execution model of a compiled IR function.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExecutionModel {
    /// Standard scalar/vector CPU function (or lifted basic block / trace).
    Cpu,
    /// SIMT GPU shader/kernel (explicit uniform vs. divergent lane semantics).
    GpuSimt,
}
