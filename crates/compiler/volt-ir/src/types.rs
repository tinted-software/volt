//! Core `#![no_std]` IR types, handles, calling conventions, linkage, and descriptors.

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
/// Marker type for function handles.
#[derive(Debug)]
pub struct FuncTag;
/// Marker type for global data object handles.
#[derive(Debug)]
pub struct DataTag;
/// Marker type for function stack slot handles.
#[derive(Debug)]
pub struct StackSlotTag;

pub type ValueId = Id<ValueTag>;
pub type BlockId = Id<BlockTag>;
pub type InstId = Id<InstTag>;
pub type FuncId = Id<FuncTag>;
pub type DataId = Id<DataTag>;
pub type StackSlotId = Id<StackSlotTag>;

/// Fundamental scalar/pointer IR types shared by CPU AOT/JIT and GPU/SIMT lowering.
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

impl Type {
    /// Returns the in-memory size of the type in bytes.
    #[inline]
    pub const fn size_bytes(self) -> u32 {
        match self {
            Self::Void => 0,
            Self::Bool | Self::I8 => 1,
            Self::I16 | Self::F16 => 2,
            Self::I32 | Self::F32 => 4,
            Self::I64 | Self::F64 | Self::Ptr => 8,
        }
    }

    /// Returns the natural ABI alignment of the type in bytes.
    #[inline]
    pub const fn align_bytes(self) -> u32 {
        match self {
            Self::Void | Self::Bool | Self::I8 => 1,
            Self::I16 | Self::F16 => 2,
            Self::I32 | Self::F32 => 4,
            Self::I64 | Self::F64 | Self::Ptr => 8,
        }
    }

    /// Returns `true` if the type is a fixed-width integer (`I8..I64`).
    #[inline]
    pub const fn is_int(self) -> bool {
        matches!(self, Self::I8 | Self::I16 | Self::I32 | Self::I64)
    }

    /// Returns `true` if the type is `Bool` or a fixed-width integer (`I8..I64`).
    #[inline]
    pub const fn is_int_or_bool(self) -> bool {
        matches!(
            self,
            Self::Bool | Self::I8 | Self::I16 | Self::I32 | Self::I64
        )
    }

    /// Returns `true` if the type is an IEEE-754 floating-point type (`F16..F64`).
    #[inline]
    pub const fn is_float(self) -> bool {
        matches!(self, Self::F16 | Self::F32 | Self::F64)
    }

    /// Returns `true` if the type is an opaque pointer (`Ptr`).
    #[inline]
    pub const fn is_ptr(self) -> bool {
        matches!(self, Self::Ptr)
    }

    /// Returns the semantic bit width of the type (`Void = 0`, `Bool = 1`, `Ptr = 64`).
    #[inline]
    pub const fn bit_width(self) -> u32 {
        match self {
            Self::Void => 0,
            Self::Bool => 1,
            Self::I8 => 8,
            Self::I16 | Self::F16 => 16,
            Self::I32 | Self::F32 => 32,
            Self::I64 | Self::F64 | Self::Ptr => 64,
        }
    }
}

/// Execution model of a compiled IR function.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExecutionModel {
    /// Standard scalar/vector CPU function (or lifted basic block / trace).
    Cpu,
    /// SIMT GPU shader/kernel (explicit uniform vs. divergent lane semantics).
    GpuSimt,
}

/// Function calling convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CallConv {
    /// System V AMD64 ABI (default on x86_64 Linux).
    #[default]
    SysV64,
    /// Internal fast calling convention.
    Fast,
}

/// Symbol linkage for functions and global data objects.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Linkage {
    /// Internal / static linkage (not exported from the object).
    Local,
    /// Globally exported definition.
    Export,
    /// External undefined declaration.
    Import,
    /// Weak global definition.
    Weak,
}

/// Storage kind of a global data object.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DataKind {
    /// Immutable read-only data (`.rodata`).
    ReadOnly,
    /// Mutable initialized data (`.data`).
    Writable,
    /// Zero-initialized data (`.bss`).
    ZeroInit,
}

/// Integer comparison condition codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IntCC {
    Eq,
    Ne,
    Slt,
    Sle,
    Sgt,
    Sge,
    Ult,
    Ule,
    Ugt,
    Uge,
}

impl IntCC {
    /// Returns the logically negated condition code (`!(lhs cc rhs)`).
    #[inline]
    pub const fn invert(self) -> Self {
        match self {
            Self::Eq => Self::Ne,
            Self::Ne => Self::Eq,
            Self::Slt => Self::Sge,
            Self::Sge => Self::Slt,
            Self::Sle => Self::Sgt,
            Self::Sgt => Self::Sle,
            Self::Ult => Self::Uge,
            Self::Uge => Self::Ult,
            Self::Ule => Self::Ugt,
            Self::Ugt => Self::Ule,
        }
    }

    /// Returns the condition code for swapped operands (`rhs cc' lhs == lhs cc rhs`).
    #[inline]
    pub const fn swap_operands(self) -> Self {
        match self {
            Self::Eq => Self::Eq,
            Self::Ne => Self::Ne,
            Self::Slt => Self::Sgt,
            Self::Sgt => Self::Slt,
            Self::Sle => Self::Sge,
            Self::Sge => Self::Sle,
            Self::Ult => Self::Ugt,
            Self::Ugt => Self::Ult,
            Self::Ule => Self::Uge,
            Self::Uge => Self::Ule,
        }
    }
}

/// Floating-point ordered comparison condition codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FloatCC {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl FloatCC {
    /// Returns the condition code for swapped operands (`rhs cc' lhs == lhs cc rhs`).
    #[inline]
    pub const fn swap_operands(self) -> Self {
        match self {
            Self::Eq => Self::Eq,
            Self::Ne => Self::Ne,
            Self::Lt => Self::Gt,
            Self::Gt => Self::Lt,
            Self::Le => Self::Ge,
            Self::Ge => Self::Le,
        }
    }
}

/// Compact index range into a `Function`'s `value_pool`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ValueRange {
    pub start: u32,
    pub len: u16,
}

impl ValueRange {
    /// An empty value range.
    pub const EMPTY: Self = Self { start: 0, len: 0 };

    /// Returns `true` if the range contains zero elements.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }

    /// Returns the number of elements in the range.
    #[inline]
    pub const fn len(self) -> usize {
        self.len as usize
    }
}

/// Relocation target symbol.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SymbolTarget {
    Func(FuncId),
    Data(DataId),
}

/// Stack allocation slot within a function frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StackSlot {
    pub size: u32,
    pub align: u32,
}

/// Relocation entry within a global data object.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DataReloc {
    pub offset: u64,
    pub target: SymbolTarget,
    pub addend: i64,
}
