//! Textual IR formatting (`core::fmt::Display`).

use core::fmt;

use crate::types::{CallConv, DataKind, ExecutionModel, FloatCC, IntCC, Linkage, Type};

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Self::Void => "void",
            Self::Bool => "bool",
            Self::I8 => "i8",
            Self::I16 => "i16",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::F16 => "f16",
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::Ptr => "ptr",
        };
        f.write_str(s)
    }
}

impl fmt::Display for IntCC {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Self::Eq => "eq",
            Self::Ne => "ne",
            Self::Slt => "slt",
            Self::Sle => "sle",
            Self::Sgt => "sgt",
            Self::Sge => "sge",
            Self::Ult => "ult",
            Self::Ule => "ule",
            Self::Ugt => "ugt",
            Self::Uge => "uge",
        };
        f.write_str(s)
    }
}

impl fmt::Display for FloatCC {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Self::Eq => "eq",
            Self::Ne => "ne",
            Self::Lt => "lt",
            Self::Le => "le",
            Self::Gt => "gt",
            Self::Ge => "ge",
        };
        f.write_str(s)
    }
}

impl fmt::Display for Linkage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Self::Local => "local",
            Self::Export => "export",
            Self::Import => "import",
            Self::Weak => "weak",
        };
        f.write_str(s)
    }
}

impl fmt::Display for CallConv {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Self::SysV64 => "sysv64",
            Self::Fast => "fast",
        };
        f.write_str(s)
    }
}

impl fmt::Display for ExecutionModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Self::Cpu => "cpu",
            Self::GpuSimt => "gpu_simt",
        };
        f.write_str(s)
    }
}

impl fmt::Display for DataKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Self::ReadOnly => "rodata",
            Self::Writable => "data",
            Self::ZeroInit => "bss",
        };
        f.write_str(s)
    }
}

#[cfg(any(feature = "alloc", test))]
mod alloc_fmt {
    use core::fmt;

    use crate::inst::{InstData, InstOp, Terminator};
    use crate::module::{DataObject, Function, Module};
    use crate::types::{BlockId, DataId, FuncId, Linkage, SymbolTarget, ValueId, ValueRange};

    #[inline]
    fn fmt_val(f: &mut fmt::Formatter<'_>, val: ValueId) -> fmt::Result {
        write!(f, "v{}", val.index())
    }

    #[inline]
    fn fmt_bb(f: &mut fmt::Formatter<'_>, bb: BlockId) -> fmt::Result {
        write!(f, "bb{}", bb.index())
    }

    fn fmt_func_ref(
        f: &mut fmt::Formatter<'_>,
        module: Option<&Module>,
        id: FuncId,
    ) -> fmt::Result {
        if let Some(func) = module.and_then(|m| m.func(id)) {
            write!(f, "@{}", func.name)
        } else {
            write!(f, "fn{}", id.index())
        }
    }

    fn fmt_data_ref(
        f: &mut fmt::Formatter<'_>,
        module: Option<&Module>,
        id: DataId,
    ) -> fmt::Result {
        if let Some(obj) = module.and_then(|m| m.data(id)) {
            write!(f, "@{}", obj.name)
        } else {
            write!(f, "data{}", id.index())
        }
    }

    fn fmt_val_list(f: &mut fmt::Formatter<'_>, func: &Function, range: ValueRange) -> fmt::Result {
        let vals = func.value_range(range);
        for (i, &v) in vals.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            fmt_val(f, v)?;
        }
        Ok(())
    }

    fn fmt_inst(
        f: &mut fmt::Formatter<'_>,
        module: Option<&Module>,
        func: &Function,
        inst: &InstData,
    ) -> fmt::Result {
        f.write_str("  ")?;
        if let Some(res) = inst.result {
            fmt_val(f, res)?;
            write!(f, ": {} = ", inst.ty)?;
        }
        match inst.op {
            InstOp::ConstInt { value } => write!(f, "const_int {value}"),
            InstOp::ConstFloat { bits } => write!(f, "const_float 0x{bits:x}"),
            InstOp::GlobalAddr(d) => {
                f.write_str("global_addr ")?;
                fmt_data_ref(f, module, d)
            }
            InstOp::FuncAddr(fn_id) => {
                f.write_str("func_addr ")?;
                fmt_func_ref(f, module, fn_id)
            }
            InstOp::StackAddr(slot) => write!(f, "stack_addr ss{}", slot.index()),

            InstOp::Add(a, b) => fmt_binop(f, "add", a, b),
            InstOp::Sub(a, b) => fmt_binop(f, "sub", a, b),
            InstOp::Mul(a, b) => fmt_binop(f, "mul", a, b),
            InstOp::SDiv(a, b) => fmt_binop(f, "sdiv", a, b),
            InstOp::UDiv(a, b) => fmt_binop(f, "udiv", a, b),
            InstOp::SRem(a, b) => fmt_binop(f, "srem", a, b),
            InstOp::URem(a, b) => fmt_binop(f, "urem", a, b),
            InstOp::And(a, b) => fmt_binop(f, "and", a, b),
            InstOp::Or(a, b) => fmt_binop(f, "or", a, b),
            InstOp::Xor(a, b) => fmt_binop(f, "xor", a, b),
            InstOp::Shl(a, b) => fmt_binop(f, "shl", a, b),
            InstOp::LShr(a, b) => fmt_binop(f, "lshr", a, b),
            InstOp::AShr(a, b) => fmt_binop(f, "ashr", a, b),
            InstOp::Neg(v) => fmt_unop(f, "neg", v),
            InstOp::Not(v) => fmt_unop(f, "not", v),

            InstOp::FAdd(a, b) => fmt_binop(f, "fadd", a, b),
            InstOp::FSub(a, b) => fmt_binop(f, "fsub", a, b),
            InstOp::FMul(a, b) => fmt_binop(f, "fmul", a, b),
            InstOp::FDiv(a, b) => fmt_binop(f, "fdiv", a, b),
            InstOp::FNeg(v) => fmt_unop(f, "fneg", v),

            InstOp::ICmp { cc, lhs, rhs } => {
                write!(f, "icmp.{cc} ")?;
                fmt_val(f, lhs)?;
                f.write_str(", ")?;
                fmt_val(f, rhs)
            }
            InstOp::FCmp { cc, lhs, rhs } => {
                write!(f, "fcmp.{cc} ")?;
                fmt_val(f, lhs)?;
                f.write_str(", ")?;
                fmt_val(f, rhs)
            }
            InstOp::Select {
                cond,
                then_val,
                else_val,
            } => {
                f.write_str("select ")?;
                fmt_val(f, cond)?;
                f.write_str(", ")?;
                fmt_val(f, then_val)?;
                f.write_str(", ")?;
                fmt_val(f, else_val)
            }

            InstOp::ZExt(v) => fmt_unop(f, "zext", v),
            InstOp::SExt(v) => fmt_unop(f, "sext", v),
            InstOp::Trunc(v) => fmt_unop(f, "trunc", v),
            InstOp::IntToPtr(v) => fmt_unop(f, "int_to_ptr", v),
            InstOp::PtrToInt(v) => fmt_unop(f, "ptr_to_int", v),
            InstOp::Bitcast(v) => fmt_unop(f, "bitcast", v),
            InstOp::SIToFP(v) => fmt_unop(f, "sitofp", v),
            InstOp::FPToSI(v) => fmt_unop(f, "fptosi", v),
            InstOp::FPExt(v) => fmt_unop(f, "fpext", v),
            InstOp::FPTrunc(v) => fmt_unop(f, "fptrunc", v),

            InstOp::Load { ptr, offset } => {
                f.write_str("load ")?;
                fmt_val(f, ptr)?;
                if offset != 0 {
                    write!(f, " + {offset}")?;
                }
                Ok(())
            }
            InstOp::Store { ptr, offset, val } => {
                f.write_str("store ")?;
                fmt_val(f, ptr)?;
                if offset != 0 {
                    write!(f, " + {offset}")?;
                }
                f.write_str(", ")?;
                fmt_val(f, val)
            }
            InstOp::PtrAdd { base, offset } => fmt_binop(f, "ptr_add", base, offset),

            InstOp::Call { callee, args } => {
                f.write_str("call ")?;
                fmt_func_ref(f, module, callee)?;
                f.write_str("(")?;
                fmt_val_list(f, func, args)?;
                f.write_str(")")
            }
            InstOp::CallIndirect { callee, args } => {
                f.write_str("call_indirect ")?;
                fmt_val(f, callee)?;
                f.write_str("(")?;
                fmt_val_list(f, func, args)?;
                f.write_str(")")
            }
            InstOp::Copy(v) => fmt_unop(f, "copy", v),
        }
    }

    #[inline]
    fn fmt_unop(f: &mut fmt::Formatter<'_>, name: &str, v: ValueId) -> fmt::Result {
        write!(f, "{name} ")?;
        fmt_val(f, v)
    }

    #[inline]
    fn fmt_binop(f: &mut fmt::Formatter<'_>, name: &str, a: ValueId, b: ValueId) -> fmt::Result {
        write!(f, "{name} ")?;
        fmt_val(f, a)?;
        f.write_str(", ")?;
        fmt_val(f, b)
    }

    fn fmt_term(f: &mut fmt::Formatter<'_>, func: &Function, term: &Terminator) -> fmt::Result {
        f.write_str("  ")?;
        match *term {
            Terminator::Unreachable => f.write_str("unreachable"),
            Terminator::Return(None) => f.write_str("ret"),
            Terminator::Return(Some(v)) => {
                f.write_str("ret ")?;
                fmt_val(f, v)
            }
            Terminator::Jump { target, args } => {
                f.write_str("jump ")?;
                fmt_bb(f, target)?;
                if !args.is_empty() {
                    f.write_str("(")?;
                    fmt_val_list(f, func, args)?;
                    f.write_str(")")?;
                }
                Ok(())
            }
            Terminator::Branch {
                cond,
                then_bb,
                then_args,
                else_bb,
                else_args,
            } => {
                f.write_str("br ")?;
                fmt_val(f, cond)?;
                f.write_str(", ")?;
                fmt_bb(f, then_bb)?;
                if !then_args.is_empty() {
                    f.write_str("(")?;
                    fmt_val_list(f, func, then_args)?;
                    f.write_str(")")?;
                }
                f.write_str(", ")?;
                fmt_bb(f, else_bb)?;
                if !else_args.is_empty() {
                    f.write_str("(")?;
                    fmt_val_list(f, func, else_args)?;
                    f.write_str(")")?;
                }
                Ok(())
            }
        }
    }

    fn fmt_function(
        f: &mut fmt::Formatter<'_>,
        module: Option<&Module>,
        func: &Function,
    ) -> fmt::Result {
        write!(
            f,
            "{} {} {} fn @{}(",
            func.linkage, func.call_conv, func.exec_model, func.name
        )?;
        if let Some(entry) = func.blocks.first() {
            for (i, (&val, &ty)) in entry.params.iter().zip(func.params.iter()).enumerate() {
                if i > 0 {
                    f.write_str(", ")?;
                }
                fmt_val(f, val)?;
                write!(f, ": {ty}")?;
            }
        } else {
            for (i, &ty) in func.params.iter().enumerate() {
                if i > 0 {
                    f.write_str(", ")?;
                }
                write!(f, "{ty}")?;
            }
        }
        write!(f, ") -> {}", func.ret)?;

        if func.linkage == Linkage::Import || func.blocks.is_empty() {
            return Ok(());
        }

        f.write_str(" {\n")?;
        for (s_idx, slot) in func.stack_slots.iter().enumerate() {
            writeln!(
                f,
                "  stack_slot ss{s_idx}: size={}, align={}",
                slot.size, slot.align
            )?;
        }
        for (b_idx, block) in func.blocks.iter().enumerate() {
            write!(f, "bb{b_idx}")?;
            if !block.params.is_empty() {
                f.write_str("(")?;
                for (p_idx, &val) in block.params.iter().enumerate() {
                    if p_idx > 0 {
                        f.write_str(", ")?;
                    }
                    fmt_val(f, val)?;
                    let ty = func.value_type(val).unwrap_or(crate::types::Type::Void);
                    write!(f, ": {ty}")?;
                }
                f.write_str(")")?;
            }
            f.write_str(":\n")?;
            for &inst_id in &block.insts {
                if let Some(inst) = func.inst(inst_id) {
                    fmt_inst(f, module, func, inst)?;
                    f.write_str("\n")?;
                }
            }
            fmt_term(f, func, &block.term)?;
            f.write_str("\n")?;
        }
        f.write_str("}")
    }

    fn fmt_data(f: &mut fmt::Formatter<'_>, module: &Module, obj: &DataObject) -> fmt::Result {
        write!(
            f,
            "{} {} align {} @{}",
            obj.linkage, obj.kind, obj.align, obj.name
        )?;
        if obj.linkage == Linkage::Import {
            return Ok(());
        }
        match obj.kind {
            crate::types::DataKind::ZeroInit => write!(f, " = zero({})", obj.zero_size)?,
            _ => write!(f, " = bytes({})", obj.bytes.len())?,
        }
        if !obj.relocs.is_empty() {
            f.write_str(" [")?;
            for (i, reloc) in obj.relocs.iter().enumerate() {
                if i > 0 {
                    f.write_str(", ")?;
                }
                write!(f, "+{}: ", reloc.offset)?;
                match reloc.target {
                    SymbolTarget::Func(id) => fmt_func_ref(f, Some(module), id)?,
                    SymbolTarget::Data(id) => fmt_data_ref(f, Some(module), id)?,
                }
                if reloc.addend != 0 {
                    write!(f, " + {}", reloc.addend)?;
                }
            }
            f.write_str("]")?;
        }
        Ok(())
    }

    impl fmt::Display for Function {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            fmt_function(f, None, self)
        }
    }

    impl fmt::Display for Module {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            let mut first = true;
            for obj in &self.data {
                if !first {
                    f.write_str("\n")?;
                }
                first = false;
                fmt_data(f, self, obj)?;
            }
            for func in &self.funcs {
                if !first {
                    f.write_str("\n\n")?;
                }
                first = false;
                fmt_function(f, Some(self), func)?;
            }
            Ok(())
        }
    }
}
