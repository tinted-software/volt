//! x86_64 register, operand size, condition code, and memory operand definitions.

/// 64-bit general-purpose register encoding (`0..=15`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Gpr {
    Rax = 0,
    Rcx = 1,
    Rdx = 2,
    Rbx = 3,
    Rsp = 4,
    Rbp = 5,
    Rsi = 6,
    Rdi = 7,
    R8 = 8,
    R9 = 9,
    R10 = 10,
    R11 = 11,
    R12 = 12,
    R13 = 13,
    R14 = 14,
    R15 = 15,
}

impl Gpr {
    /// Returns the 4-bit hardware encoding (`0..=15`).
    #[inline]
    pub const fn enc(self) -> u8 {
        self as u8
    }

    /// Returns the low 3 bits used in ModRM, SIB, or `+rd` opcode fields.
    #[inline]
    pub const fn low3(self) -> u8 {
        (self as u8) & 0x07
    }

    /// Returns `true` if this register requires a REX prefix bit (`R8..=R15`).
    #[inline]
    pub const fn needs_rex(self) -> bool {
        (self as u8) >= 8
    }

    /// Returns `true` if this register (`Rsp..=Rdi`, encodings `4..=7`) requires
    /// a REX prefix when addressed as an 8-bit register (`SPL`, `BPL`, `SIL`, `DIL`)
    /// so it is not decoded as `AH`, `CH`, `DH`, `BH`.
    #[inline]
    pub const fn needs_byte_rex(self) -> bool {
        let v = self as u8;
        v >= 4 && v <= 7
    }

    /// Converts a 4-bit encoding (`0..=15`) into a [`Gpr`].
    #[inline]
    pub const fn from_u8(val: u8) -> Option<Self> {
        match val {
            0 => Some(Self::Rax),
            1 => Some(Self::Rcx),
            2 => Some(Self::Rdx),
            3 => Some(Self::Rbx),
            4 => Some(Self::Rsp),
            5 => Some(Self::Rbp),
            6 => Some(Self::Rsi),
            7 => Some(Self::Rdi),
            8 => Some(Self::R8),
            9 => Some(Self::R9),
            10 => Some(Self::R10),
            11 => Some(Self::R11),
            12 => Some(Self::R12),
            13 => Some(Self::R13),
            14 => Some(Self::R14),
            15 => Some(Self::R15),
            _ => None,
        }
    }
}

/// 128-bit SSE/XMM register encoding (`0..=15`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Xmm {
    Xmm0 = 0,
    Xmm1 = 1,
    Xmm2 = 2,
    Xmm3 = 3,
    Xmm4 = 4,
    Xmm5 = 5,
    Xmm6 = 6,
    Xmm7 = 7,
    Xmm8 = 8,
    Xmm9 = 9,
    Xmm10 = 10,
    Xmm11 = 11,
    Xmm12 = 12,
    Xmm13 = 13,
    Xmm14 = 14,
    Xmm15 = 15,
}

impl Xmm {
    /// Returns the 4-bit hardware encoding (`0..=15`).
    #[inline]
    pub const fn enc(self) -> u8 {
        self as u8
    }

    /// Returns the low 3 bits used in ModRM fields.
    #[inline]
    pub const fn low3(self) -> u8 {
        (self as u8) & 0x07
    }

    /// Returns `true` if this register requires a REX prefix bit (`Xmm8..=Xmm15`).
    #[inline]
    pub const fn needs_rex(self) -> bool {
        (self as u8) >= 8
    }

    /// Converts a 4-bit encoding (`0..=15`) into an [`Xmm`].
    #[inline]
    pub const fn from_u8(val: u8) -> Option<Self> {
        match val {
            0 => Some(Self::Xmm0),
            1 => Some(Self::Xmm1),
            2 => Some(Self::Xmm2),
            3 => Some(Self::Xmm3),
            4 => Some(Self::Xmm4),
            5 => Some(Self::Xmm5),
            6 => Some(Self::Xmm6),
            7 => Some(Self::Xmm7),
            8 => Some(Self::Xmm8),
            9 => Some(Self::Xmm9),
            10 => Some(Self::Xmm10),
            11 => Some(Self::Xmm11),
            12 => Some(Self::Xmm12),
            13 => Some(Self::Xmm13),
            14 => Some(Self::Xmm14),
            15 => Some(Self::Xmm15),
            _ => None,
        }
    }
}

/// Integer operand width.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OpSize {
    B8,
    B16,
    B32,
    B64,
}

/// SIB index scaling factor.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Scale {
    X1 = 0,
    X2 = 1,
    X4 = 2,
    X8 = 3,
}

impl Scale {
    /// Returns the 2-bit SIB scale encoding (`0..=3`).
    #[inline]
    pub const fn bits(self) -> u8 {
        self as u8
    }

    /// Converts a 2-bit SIB scale value (`0..=3`) into a [`Scale`].
    #[inline]
    pub const fn from_u8(val: u8) -> Option<Self> {
        match val {
            0 => Some(Self::X1),
            1 => Some(Self::X2),
            2 => Some(Self::X4),
            3 => Some(Self::X8),
            _ => None,
        }
    }
}

/// x86 condition code (`0..=15`) for `jcc`, `cmovcc`, and `setcc`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CondCode {
    O = 0,
    No = 1,
    B = 2,
    Ae = 3,
    E = 4,
    Ne = 5,
    Be = 6,
    A = 7,
    S = 8,
    Ns = 9,
    P = 10,
    Np = 11,
    L = 12,
    Ge = 13,
    Le = 14,
    G = 15,
}

impl CondCode {
    /// Returns the 4-bit condition code (`0..=15`).
    #[inline]
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// Returns the logically inverted condition code.
    #[inline]
    pub const fn invert(self) -> Self {
        match self {
            Self::O => Self::No,
            Self::No => Self::O,
            Self::B => Self::Ae,
            Self::Ae => Self::B,
            Self::E => Self::Ne,
            Self::Ne => Self::E,
            Self::Be => Self::A,
            Self::A => Self::Be,
            Self::S => Self::Ns,
            Self::Ns => Self::S,
            Self::P => Self::Np,
            Self::Np => Self::P,
            Self::L => Self::Ge,
            Self::Ge => Self::L,
            Self::Le => Self::G,
            Self::G => Self::Le,
        }
    }

    /// Converts a 4-bit condition code (`0..=15`) into a [`CondCode`].
    #[inline]
    pub const fn from_u8(val: u8) -> Option<Self> {
        match val {
            0 => Some(Self::O),
            1 => Some(Self::No),
            2 => Some(Self::B),
            3 => Some(Self::Ae),
            4 => Some(Self::E),
            5 => Some(Self::Ne),
            6 => Some(Self::Be),
            7 => Some(Self::A),
            8 => Some(Self::S),
            9 => Some(Self::Ns),
            10 => Some(Self::P),
            11 => Some(Self::Np),
            12 => Some(Self::L),
            13 => Some(Self::Ge),
            14 => Some(Self::Le),
            15 => Some(Self::G),
            _ => None,
        }
    }
}

/// x86_64 memory addressing mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Mem {
    /// `[base + disp]`
    BaseDisp { base: Gpr, disp: i32 },
    /// `[base + index * scale + disp]` (`index == Gpr::Rsp` is invalid in x86 SIB)
    BaseIndexDisp {
        base: Gpr,
        index: Gpr,
        scale: Scale,
        disp: i32,
    },
    /// `[rip + disp]` (ModRM `mod=00, rm=5, disp32`)
    RipRel { disp: i32 },
}

/// Binary integer ALU operation with its ModRM `/ext` opcode extension (`0..=7`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AluOp {
    Add = 0,
    Or = 1,
    Adc = 2,
    Sbb = 3,
    And = 4,
    Sub = 5,
    Xor = 6,
    Cmp = 7,
}

impl AluOp {
    /// Returns the ModRM opcode extension (`/0..7`).
    #[inline]
    pub const fn ext(self) -> u8 {
        self as u8
    }

    /// Converts a ModRM `/ext` value (`0..=7`) into an [`AluOp`].
    #[inline]
    pub const fn from_ext(val: u8) -> Option<Self> {
        match val {
            0 => Some(Self::Add),
            1 => Some(Self::Or),
            2 => Some(Self::Adc),
            3 => Some(Self::Sbb),
            4 => Some(Self::And),
            5 => Some(Self::Sub),
            6 => Some(Self::Xor),
            7 => Some(Self::Cmp),
            _ => None,
        }
    }
}

/// Integer shift operation with its ModRM `/ext` opcode extension.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShiftOp {
    Shl = 4,
    Shr = 5,
    Sar = 7,
}

impl ShiftOp {
    /// Returns the ModRM opcode extension (`/4`, `/5`, or `/7`).
    #[inline]
    pub const fn ext(self) -> u8 {
        self as u8
    }

    /// Converts a ModRM `/ext` value into a [`ShiftOp`].
    #[inline]
    pub const fn from_ext(val: u8) -> Option<Self> {
        match val {
            4 => Some(Self::Shl),
            5 => Some(Self::Shr),
            7 => Some(Self::Sar),
            _ => None,
        }
    }
}

/// Scalar SSE2 floating-point binary arithmetic operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SseAluOp {
    Add,
    Sub,
    Mul,
    Div,
}

/// Scalar IEEE-754 floating-point width.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FloatWidth {
    F32,
    F64,
}
