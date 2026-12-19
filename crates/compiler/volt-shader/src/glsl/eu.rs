use alloc::{vec, vec::Vec};

use super::{Diagnostic, Position, ShaderStage};

// One scalar is a full SIMD8 vector across pixels/vertices, not one lane.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Operand {
    Immediate(u32),
    Attribute(u8, bool),
    Varying(u8, bool),
    Temp(usize, bool),
}

impl Operand {
    pub const ZERO: Self = Self::Immediate(0);

    pub fn float(value: f32) -> Self {
        Self::Immediate(value.to_bits())
    }

    pub fn negated(self) -> Self {
        match self {
            Self::Immediate(bits) => Self::Immediate(bits ^ (1 << 31)),
            Self::Attribute(reg, neg) => Self::Attribute(reg, !neg),
            Self::Varying(channel, neg) => Self::Varying(channel, !neg),
            Self::Temp(id, neg) => Self::Temp(id, !neg),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum Binary {
    Add,
    Sub,
    Mul,
    Div,
}

pub(super) struct Node {
    pub op: Binary,
    pub lhs: Operand,
    pub rhs: Operand,
    pub pos: Position,
}

pub(super) struct Kernel {
    pub words: Vec<u32>,
    pub attributes: u8,
    pub varying_mask: u8,
}

const EOT_BASE: u8 = 112; // An EOT SEND must source its whole payload from g112–g127.
const FIRST_ATTRIBUTE: u8 = 2;
const FIRST_INTERPOLATED: u8 = 6;
const URB_HEADER: u8 = 14;
const FLOAT: u32 = 7;
const UD: u32 = 0;
const GRF: u32 = 1;
const IMM: u32 = 3;
const SIMD8_REGION: u32 = (4 << 5) | (3 << 2) | 1; // <8;8,1>

// Gen9 Align1, 128-bit uncompressed instructions. Reference stage ABI and
// SEND/PLN encoding are adapted from mesa.v's hardware-tested Gen9 kernels.
struct Inst([u32; 4]);

impl Inst {
    fn simd8(opcode: u32, dst_file: u32, dst: u8, ty: u32) -> Self {
        Self([
            (3 << 21) | opcode,
            (1 << 29) | (u32::from(dst) << 21) | (ty << 5) | (dst_file << 3),
            0,
            0,
        ])
    }

    fn src0_reg(&mut self, ty: u32, reg: u8, byte: u8, region: u32, neg: bool) {
        self.0[1] |= (ty << 11) | (GRF << 9);
        self.0[2] |=
            (region << 16) | (u32::from(neg) << 14) | (u32::from(reg) << 5) | u32::from(byte);
    }

    fn src1_reg(&mut self, ty: u32, reg: u8, neg: bool) {
        self.0[2] |= (ty << 27) | (GRF << 25);
        self.0[3] = (SIMD8_REGION << 16) | (u32::from(neg) << 14) | (u32::from(reg) << 5);
    }

    fn mov_reg(ty: u32, dst: u8, src: u8, neg: bool) -> Self {
        let mut inst = Self::simd8(1, GRF, dst, ty);
        inst.src0_reg(ty, src, 0, SIMD8_REGION, neg);
        inst
    }

    fn mov_float(dst: u8, src: Source) -> Self {
        match src {
            Source::Reg(reg, neg) => Self::mov_reg(FLOAT, dst, reg, neg),
            Source::Immediate(bits) => {
                let mut inst = Self::simd8(1, GRF, dst, FLOAT);
                inst.0[1] |= (FLOAT << 11) | (IMM << 9);
                inst.0[3] = bits;
                inst
            }
        }
    }

    fn alu(opcode: u32, dst: u8, reg: u8, neg: bool, src1: Source) -> Self {
        let mut inst = Self::simd8(opcode, GRF, dst, FLOAT);
        inst.src0_reg(FLOAT, reg, 0, SIMD8_REGION, neg);
        match src1 {
            Source::Reg(reg, neg) => inst.src1_reg(FLOAT, reg, neg),
            Source::Immediate(bits) => {
                inst.0[2] |= (FLOAT << 27) | (IMM << 25);
                inst.0[3] = bits;
            }
        }
        inst
    }

    fn inv(dst: u8, src: Source) -> Self {
        let mut inst = Self::mov_float(dst, src);
        inst.0[0] = (1 << 24) | (3 << 21) | 56; // MATH.INV
        inst.0[2] |= FLOAT << 27; // src1 is null:F for unary MATH.
        inst
    }

    fn pln(channel: u8) -> Self {
        let mut inst = Self::simd8(90, GRF, FIRST_INTERPOLATED + channel, FLOAT);
        inst.src0_reg(FLOAT, 4 + channel / 2, 16 * (channel % 2), 0, false);
        inst.src1_reg(FLOAT, 2, false);
        inst
    }

    fn send(sfid: u32, src: u8, desc: u32) -> Self {
        let mut inst = Self::simd8(49, 0, 0, UD); // null destination
        inst.0[0] |= sfid << 24;
        inst.src0_reg(UD, src, 0, SIMD8_REGION, false);
        inst.0[2] |= IMM << 25;
        inst.0[3] = desc;
        inst
    }

    fn append(self, words: &mut Vec<u32>) {
        words.extend_from_slice(&self.0);
    }
}

#[derive(Clone, Copy)]
enum Source {
    Reg(u8, bool),
    Immediate(u32),
}

impl Source {
    #[allow(
        clippy::indexing_slicing,
        reason = "temporary IDs index the node table and its parallel register table"
    )]
    fn resolve(operand: Operand, regs: &[u8]) -> Self {
        match operand {
            Operand::Immediate(bits) => Self::Immediate(bits),
            Operand::Attribute(reg, neg) => Self::Reg(reg, neg),
            Operand::Varying(channel, neg) => Self::Reg(FIRST_INTERPOLATED + channel, neg),
            Operand::Temp(id, neg) => Self::Reg(regs[id], neg),
        }
    }
}

struct Usage {
    last: Vec<usize>,
    attributes: u8,
    interpolated: u8,
}

impl Usage {
    fn record(&mut self, operand: Operand, at: usize) {
        match operand {
            Operand::Temp(id, _) => {
                #[allow(
                    clippy::indexing_slicing,
                    reason = "there is one last-use entry per temporary node"
                )]
                let last = &mut self.last[id];
                *last = (*last).max(at);
            }
            Operand::Attribute(reg, _) => self.attributes |= 1 << ((reg - FIRST_ATTRIBUTE) / 4),
            Operand::Varying(channel, _) => self.interpolated |= 1 << channel,
            Operand::Immediate(_) => (),
        }
    }
}

pub(super) fn lower(
    stage: ShaderStage,
    nodes: &[Node],
    output: [Operand; 4],
    varying: [Option<Operand>; 4],
) -> Result<Kernel, Diagnostic> {
    let vertex = stage == ShaderStage::Vertex;
    let mut usage = Usage {
        last: vec![0; nodes.len()],
        attributes: 0,
        interpolated: 0,
    };
    let mut written = 0;
    let end = nodes.len() + 1;
    for (channel, (out, var)) in output.into_iter().zip(varying).enumerate() {
        usage.record(out, end);
        if let Some(var) = var {
            usage.record(var, end);
            written |= 1 << channel;
        }
    }
    // Mark only ALU nodes reachable from the final stage outputs, then emit
    // them in dependency order and release each register after its last use.
    for (i, node) in nodes.iter().enumerate().rev() {
        #[allow(
            clippy::indexing_slicing,
            reason = "last-use entries are parallel to the node table"
        )]
        let live = usage.last[i] != 0;
        if live {
            usage.record(node.lhs, i + 1);
            usage.record(node.rhs, i + 1);
        }
    }

    let mut words = Vec::new();
    for channel in 0..4 {
        if usage.interpolated & (1 << channel) != 0 {
            Inst::pln(channel).append(&mut words);
        }
    }
    // Protect all input registers, the VS's first SEND payload, and g112+.
    let first = if vertex {
        URB_HEADER + 9
    } else {
        FIRST_INTERPOLATED + 4
    };
    let mut free = (1u128 << EOT_BASE) - (1u128 << first);
    let mut regs = vec![0; nodes.len()];
    for (i, (node, &last)) in nodes.iter().zip(&usage.last).enumerate() {
        if last == 0 {
            continue;
        }
        if free == 0 {
            return Err(Diagnostic::at(
                node.pos,
                "shader exceeds available SIMD8 Gen9 registers",
            ));
        }
        let dst = free.trailing_zeros() as u8;
        free &= free - 1;
        let lhs = Source::resolve(node.lhs, &regs);
        let rhs = Source::resolve(
            if matches!(node.op, Binary::Sub) {
                node.rhs.negated()
            } else {
                node.rhs
            },
            &regs,
        );
        match node.op {
            Binary::Add | Binary::Sub | Binary::Mul => {
                let opcode = if matches!(node.op, Binary::Mul) {
                    65
                } else {
                    64
                };
                // ADD/MUL accept only a second-source inline immediate.
                match (lhs, rhs) {
                    (Source::Reg(reg, neg), rhs) | (rhs, Source::Reg(reg, neg)) => {
                        Inst::alu(opcode, dst, reg, neg, rhs).append(&mut words)
                    }
                    (Source::Immediate(_), Source::Immediate(_)) => {
                        unreachable!("constant ALU nodes are folded by the frontend")
                    }
                }
            }
            Binary::Div => {
                Inst::inv(dst, rhs).append(&mut words);
                Inst::alu(65, dst, dst, false, lhs).append(&mut words);
            }
        }
        for operand in [node.lhs, node.rhs] {
            #[allow(
                clippy::indexing_slicing,
                reason = "temporary IDs index both parallel node tables"
            )]
            if let Operand::Temp(id, _) = operand
                && usage.last[id] == i + 1
            {
                free |= 1u128 << regs[id];
            }
        }
        #[allow(
            clippy::indexing_slicing,
            reason = "register entries are parallel to the node table"
        )]
        let reg = &mut regs[i];
        *reg = dst;
    }

    let mov = |words: &mut Vec<u32>, dst: u8, operand: Operand| {
        Inst::mov_float(dst, Source::resolve(operand, &regs)).append(words);
    };
    if vertex {
        const URB_WRITE: u32 = (9 << 25) | (1 << 19) | 7; // Header + eight data GRFs.
        Inst::mov_reg(UD, URB_HEADER, 1, false).append(&mut words);
        for channel in 0..4 {
            mov(&mut words, URB_HEADER + 1 + channel, Operand::ZERO);
        }
        for (channel, value) in (0..4).zip(output) {
            mov(&mut words, URB_HEADER + 5 + channel, value);
        }
        Inst::send(6, URB_HEADER, URB_WRITE).append(&mut words);

        Inst::mov_reg(UD, EOT_BASE, 1, false).append(&mut words);
        for (channel, value) in (0..4).zip(varying) {
            mov(
                &mut words,
                EOT_BASE + 1 + channel,
                value.unwrap_or(Operand::ZERO),
            );
        }
        for channel in 0..4 {
            mov(&mut words, EOT_BASE + 5 + channel, Operand::ZERO);
        }
        Inst::send(6, EOT_BASE, (1 << 31) | URB_WRITE | (2 << 4)).append(&mut words);
    } else {
        for (channel, value) in (0..4).zip(output) {
            mov(&mut words, EOT_BASE + channel, value);
        }
        // BTI 0, SIMD8 low, last render-target write, four channel GRFs, EOT.
        Inst::send(
            5,
            EOT_BASE,
            (1 << 31) | (4 << 25) | (12 << 14) | (1 << 12) | (4 << 8),
        )
        .append(&mut words);
    }
    Ok(Kernel {
        words,
        attributes: usage.attributes,
        varying_mask: if vertex { written } else { usage.interpolated },
    })
}
