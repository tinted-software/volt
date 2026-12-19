//! SoA module, function, basic block, and global data arenas (`alloc`-gated).

use alloc::string::String;
use alloc::vec::Vec;
use volt_core::{Error, Id, Result};

use crate::inst::{InstData, Terminator, ValueDef};
use crate::types::{
    BlockId, CallConv, DataId, DataKind, DataReloc, ExecutionModel, FuncId, InstId, Linkage,
    StackSlot, StackSlotId, SymbolTarget, Type, ValueId, ValueRange,
};

/// Global static or external data object in a module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DataObject {
    pub name: String,
    pub linkage: Linkage,
    pub kind: DataKind,
    pub align: u32,
    pub bytes: Vec<u8>,
    pub zero_size: usize,
    pub relocs: Vec<DataReloc>,
}

/// Basic block in SSA/block-argument form.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BasicBlock {
    pub params: Vec<ValueId>,
    pub insts: Vec<InstId>,
    pub term: Terminator,
}

impl BasicBlock {
    /// Creates an empty basic block terminated by `Terminator::Unreachable`.
    #[inline]
    pub fn new() -> Self {
        Self {
            params: Vec::new(),
            insts: Vec::new(),
            term: Terminator::Unreachable,
        }
    }
}

impl Default for BasicBlock {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

/// Pointer-free, SoA SSA/CFG function representation.
///
/// Defined functions (`Linkage::Local | Export | Weak`) store their entry block at
/// `blocks[0]`. External declarations (`Linkage::Import`) have empty `blocks`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Function {
    pub name: String,
    pub linkage: Linkage,
    pub call_conv: CallConv,
    pub exec_model: ExecutionModel,
    pub params: Vec<Type>,
    pub ret: Type,
    pub stack_slots: Vec<StackSlot>,
    pub blocks: Vec<BasicBlock>,
    pub insts: Vec<InstData>,
    pub values: Vec<ValueDef>,
    pub value_pool: Vec<ValueId>,
}

impl Function {
    /// Creates a new function with empty arenas.
    pub fn new(
        name: impl Into<String>,
        linkage: Linkage,
        call_conv: CallConv,
        exec_model: ExecutionModel,
        params: Vec<Type>,
        ret: Type,
    ) -> Self {
        Self {
            name: name.into(),
            linkage,
            call_conv,
            exec_model,
            params,
            ret,
            stack_slots: Vec::new(),
            blocks: Vec::new(),
            insts: Vec::new(),
            values: Vec::new(),
            value_pool: Vec::new(),
        }
    }

    /// Returns a reference to basic block `id`, or `None` if out of bounds.
    #[inline]
    pub fn block(&self, id: BlockId) -> Option<&BasicBlock> {
        self.blocks.get(id.index())
    }

    /// Returns a mutable reference to basic block `id`, or `None` if out of bounds.
    #[inline]
    pub fn block_mut(&mut self, id: BlockId) -> Option<&mut BasicBlock> {
        self.blocks.get_mut(id.index())
    }

    /// Returns a reference to instruction `id`, or `None` if out of bounds.
    #[inline]
    pub fn inst(&self, id: InstId) -> Option<&InstData> {
        self.insts.get(id.index())
    }

    /// Returns a mutable reference to instruction `id`, or `None` if out of bounds.
    #[inline]
    pub fn inst_mut(&mut self, id: InstId) -> Option<&mut InstData> {
        self.insts.get_mut(id.index())
    }

    /// Returns the definition metadata for `id`, or `None` if out of bounds.
    #[inline]
    pub fn value(&self, id: ValueId) -> Option<&ValueDef> {
        self.values.get(id.index())
    }

    /// Returns the type of SSA value `id`, or `None` if out of bounds.
    #[inline]
    pub fn value_type(&self, id: ValueId) -> Option<Type> {
        self.values.get(id.index()).map(|v| v.ty)
    }

    /// Returns the stack slot descriptor for `id`, or `None` if out of bounds.
    #[inline]
    pub fn stack_slot(&self, id: StackSlotId) -> Option<&StackSlot> {
        self.stack_slots.get(id.index())
    }

    /// Returns the slice of `ValueId`s referenced by `range`.
    #[inline]
    pub fn value_range(&self, range: ValueRange) -> &[ValueId] {
        let start = range.start as usize;
        let end = start.saturating_add(range.len as usize);
        self.value_pool.get(start..end).unwrap_or(&[])
    }

    /// Appends `vals` into `value_pool` and returns its compact `ValueRange`.
    pub fn push_value_range(&mut self, vals: &[ValueId]) -> Result<ValueRange> {
        if vals.is_empty() {
            return Ok(ValueRange::EMPTY);
        }
        let len = u16::try_from(vals.len()).map_err(|_| Error::OutOfMemory)?;
        let start_usize = self.value_pool.len();
        let start = u32::try_from(start_usize).map_err(|_| Error::OutOfMemory)?;
        let end = start_usize
            .checked_add(vals.len())
            .ok_or(Error::OutOfMemory)?;
        if u32::try_from(end).is_err() {
            return Err(Error::OutOfMemory);
        }
        self.value_pool.extend_from_slice(vals);
        Ok(ValueRange { start, len })
    }

    /// Returns `true` if this function has no body (external declaration).
    #[inline]
    pub fn is_declaration(&self) -> bool {
        self.blocks.is_empty()
    }

    /// Returns the entry block handle (`blocks[0]`), or `None` for declarations.
    #[inline]
    pub fn entry_block(&self) -> Option<BlockId> {
        if self.blocks.is_empty() {
            None
        } else {
            BlockId::from_index(0)
        }
    }
}

/// Top-level compilation unit holding functions and global data objects.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Module {
    pub funcs: Vec<Function>,
    pub data: Vec<DataObject>,
}

#[inline]
fn next_id<T>(len: usize) -> Result<Id<T>> {
    let idx = u32::try_from(len).map_err(|_| Error::OutOfMemory)?;
    Id::from_index(idx).ok_or(Error::OutOfMemory)
}

impl Module {
    /// Creates an empty module.
    #[inline]
    pub fn new() -> Self {
        Self {
            funcs: Vec::new(),
            data: Vec::new(),
        }
    }

    /// Declares an external function (`Linkage::Import`).
    pub fn declare_func(
        &mut self,
        name: impl Into<String>,
        call_conv: CallConv,
        exec_model: ExecutionModel,
        params: Vec<Type>,
        ret: Type,
    ) -> Result<FuncId> {
        let id = next_id(self.funcs.len())?;
        self.funcs.push(Function::new(
            name,
            Linkage::Import,
            call_conv,
            exec_model,
            params,
            ret,
        ));
        Ok(id)
    }

    /// Adds a function definition slot (`Local`, `Export`, or `Weak`).
    ///
    /// Returns `Err(Error::InvalidEncoding)` if `linkage == Linkage::Import`.
    pub fn define_func(
        &mut self,
        name: impl Into<String>,
        linkage: Linkage,
        call_conv: CallConv,
        exec_model: ExecutionModel,
        params: Vec<Type>,
        ret: Type,
    ) -> Result<FuncId> {
        if linkage == Linkage::Import {
            return Err(Error::InvalidEncoding);
        }
        let id = next_id(self.funcs.len())?;
        self.funcs.push(Function::new(
            name, linkage, call_conv, exec_model, params, ret,
        ));
        Ok(id)
    }

    /// Defines an initialized (or zero-initialized if `kind == DataKind::ZeroInit`) data object.
    pub fn define_data(
        &mut self,
        name: impl Into<String>,
        linkage: Linkage,
        kind: DataKind,
        align: u32,
        bytes: Vec<u8>,
    ) -> Result<DataId> {
        if linkage == Linkage::Import || !align.is_power_of_two() {
            return Err(Error::InvalidEncoding);
        }
        let id = next_id(self.data.len())?;
        let (stored_bytes, zero_size) = if kind == DataKind::ZeroInit {
            let sz = bytes.len();
            (Vec::new(), sz)
        } else {
            (bytes, 0)
        };
        self.data.push(DataObject {
            name: name.into(),
            linkage,
            kind,
            align,
            bytes: stored_bytes,
            zero_size,
            relocs: Vec::new(),
        });
        Ok(id)
    }

    /// Defines a zero-initialized (`.bss`) data object of `zero_size` bytes.
    pub fn define_zero_data(
        &mut self,
        name: impl Into<String>,
        linkage: Linkage,
        align: u32,
        zero_size: usize,
    ) -> Result<DataId> {
        if linkage == Linkage::Import || !align.is_power_of_two() {
            return Err(Error::InvalidEncoding);
        }
        let id = next_id(self.data.len())?;
        self.data.push(DataObject {
            name: name.into(),
            linkage,
            kind: DataKind::ZeroInit,
            align,
            bytes: Vec::new(),
            zero_size,
            relocs: Vec::new(),
        });
        Ok(id)
    }

    /// Declares an external global data object (`Linkage::Import`).
    pub fn declare_data(&mut self, name: impl Into<String>, align: u32) -> Result<DataId> {
        if !align.is_power_of_two() {
            return Err(Error::InvalidEncoding);
        }
        let id = next_id(self.data.len())?;
        self.data.push(DataObject {
            name: name.into(),
            linkage: Linkage::Import,
            kind: DataKind::ReadOnly,
            align,
            bytes: Vec::new(),
            zero_size: 0,
            relocs: Vec::new(),
        });
        Ok(id)
    }

    /// Attaches a relocation entry to `data_id`.
    pub fn add_data_reloc(
        &mut self,
        data_id: DataId,
        offset: u64,
        target: SymbolTarget,
        addend: i64,
    ) -> Result<()> {
        let obj = self
            .data
            .get_mut(data_id.index())
            .ok_or(Error::InvalidEncoding)?;
        obj.relocs.push(DataReloc {
            offset,
            target,
            addend,
        });
        Ok(())
    }

    /// Looks up a function by handle.
    #[inline]
    pub fn func(&self, id: FuncId) -> Option<&Function> {
        self.funcs.get(id.index())
    }

    /// Looks up a mutable function by handle.
    #[inline]
    pub fn func_mut(&mut self, id: FuncId) -> Option<&mut Function> {
        self.funcs.get_mut(id.index())
    }

    /// Looks up a global data object by handle.
    #[inline]
    pub fn data(&self, id: DataId) -> Option<&DataObject> {
        self.data.get(id.index())
    }

    /// Looks up a mutable global data object by handle.
    #[inline]
    pub fn data_mut(&mut self, id: DataId) -> Option<&mut DataObject> {
        self.data.get_mut(id.index())
    }
}
