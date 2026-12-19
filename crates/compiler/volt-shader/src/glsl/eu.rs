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

#[derive(Clone, Copy)]
pub(super) enum Compare {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl Compare {
    fn condition(self) -> u32 {
        match self {
            Self::Eq => 1,
            Self::Ne => 2,
            Self::Gt => 3,
            Self::Ge => 4,
            Self::Lt => 5,
            Self::Le => 6,
        }
    }

    fn swapped(self) -> Self {
        match self {
            Self::Eq | Self::Ne => self,
            Self::Lt => Self::Gt,
            Self::Le => Self::Ge,
            Self::Gt => Self::Lt,
            Self::Ge => Self::Le,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum Op {
    Binary(Binary, Operand, Operand),
    Compare(Compare, Operand, Operand),
    Slot(Operand),
    Load(Operand),
    Store(usize, Operand),
    If(Operand, bool),
    Else,
    EndIf,
    Loop,
    While(usize),
    Break,
    Continue,
}

impl Op {
    fn produces_value(self) -> bool {
        matches!(
            self,
            Self::Binary(..) | Self::Compare(..) | Self::Slot(_) | Self::Load(_)
        )
    }

    fn operands(self) -> [Operand; 2] {
        match self {
            Self::Binary(_, lhs, rhs) | Self::Compare(_, lhs, rhs) => [lhs, rhs],
            Self::Store(slot, value) => [Operand::Temp(slot, false), value],
            Self::Slot(value) | Self::Load(value) | Self::If(value, _) => [value, Operand::ZERO],
            Self::Else
            | Self::EndIf
            | Self::Loop
            | Self::While(_)
            | Self::Break
            | Self::Continue => [Operand::ZERO; 2],
        }
    }
}

pub(super) struct Node {
    pub op: Op,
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
const D: u32 = 1;
const UD: u32 = 0;
const ARF: u32 = 0;
const GRF: u32 = 1;
const IMM: u32 = 3;
const SIMD8_REGION: u32 = (4 << 5) | (3 << 2) | 1; // <8;8,1>
const IF: u32 = 34;
const ELSE: u32 = 36;
const ENDIF: u32 = 37;
const WHILE: u32 = 39;
const BREAK: u32 = 40;
const CONTINUE: u32 = 41;
const NOP: u32 = 126;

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

    fn float_sources(mut self, reg: u8, neg: bool, src1: Source) -> Self {
        self.src0_reg(FLOAT, reg, 0, SIMD8_REGION, neg);
        match src1 {
            Source::Reg(reg, neg) => self.src1_reg(FLOAT, reg, neg),
            Source::Immediate(bits) => {
                self.0[2] |= (FLOAT << 27) | (IMM << 25);
                self.0[3] = bits;
            }
        }
        self
    }

    fn alu(opcode: u32, dst: u8, reg: u8, neg: bool, src1: Source) -> Self {
        Self::simd8(opcode, GRF, dst, FLOAT).float_sources(reg, neg, src1)
    }

    fn compare(words: &mut Vec<u32>, op: Compare, lhs: Source, rhs: Source, scratch: u8) {
        // CMP, like ADD, only accepts an immediate as its second source.
        let (op, reg, neg, rhs) = match (lhs, rhs) {
            (Source::Reg(reg, neg), rhs) => (op, reg, neg, rhs),
            (lhs, Source::Reg(reg, neg)) => (op.swapped(), reg, neg, lhs),
            (lhs, rhs) => {
                Self::mov_float(scratch, lhs).append(words);
                (op, scratch, false, rhs)
            }
        };
        let mut inst = Self::simd8(16, ARF, 0, FLOAT).float_sources(reg, neg, rhs);
        inst.0[0] |= op.condition() << 24;
        inst.append(words);
    }

    fn predicated(mut self, invert: bool) -> Self {
        self.0[0] |= (1 << 16) | (u32::from(invert) << 20); // (±f0.0)
        self
    }

    fn branch(opcode: u32) -> Self {
        let mut inst = match opcode {
            ENDIF => Self([(3 << 21) | opcode, 0, 0, 0]),
            CONTINUE => Self::simd8(opcode, ARF, 0xa0, UD), // ip:UD
            _ => Self::simd8(opcode, ARF, 0, D),            // null:D
        };
        inst.0[1] |= (D << 11) | (IMM << 9);
        inst.0[2] = D << 27; // Ignored for branches that write UIP.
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

enum Block {
    If { at: usize, otherwise: Option<usize> },
    Loop { at: usize, uips: usize },
}

struct Scope {
    block: Block,
    jips: usize,
}

#[derive(Default)]
struct Flow {
    scopes: Vec<Scope>,
    jips: Vec<usize>,
    uips: Vec<usize>,
}

impl Flow {
    fn enter(&mut self, block: Block) {
        self.scopes.push(Scope {
            block,
            jips: self.jips.len(),
        });
    }

    #[allow(
        clippy::indexing_slicing,
        reason = "branch sites are word offsets of complete emitted instructions"
    )]
    fn target(words: &mut [u32], at: usize, field: usize, target: usize) {
        // Gen9 JIP (dword 3) and UIP (dword 2) are signed byte deltas.
        words[at + field] = (target as u32).wrapping_sub(at as u32).wrapping_mul(4);
    }

    fn end_arm(&mut self, words: &mut [u32], from: usize, target: usize) {
        for at in self.jips.drain(from..) {
            Self::target(words, at, 3, target);
        }
    }

    fn otherwise(&mut self, words: &mut Vec<u32>) {
        let Some(Scope {
            block: Block::If { otherwise, .. },
            jips: from,
        }) = self.scopes.last_mut()
        else {
            unreachable!("ELSE closes an IF arm")
        };
        let at = words.len();
        *otherwise = Some(at);
        let from = *from;
        let mut inst = Inst::branch(ELSE);
        inst.0[0] |= 1 << 28; // Branch control for Wa_220160235.
        inst.append(words);
        self.end_arm(words, from, at);
    }

    fn end_if(&mut self, words: &mut Vec<u32>) {
        let Some(Scope {
            block: Block::If { at, otherwise },
            jips,
        }) = self.scopes.pop()
        else {
            unreachable!("ENDIF closes an IF")
        };
        if otherwise.is_some() {
            // With branch control, ELSE's join target must precede ENDIF
            // so the EU does not skip mask reconvergence (Wa_220160235).
            Inst([NOP, 0, 0, 0]).append(words);
        }
        let end = words.len();
        Inst::branch(ENDIF).append(words);
        self.end_arm(words, jips, end);
        Self::target(words, at, 2, end);
        if let Some(otherwise) = otherwise {
            Self::target(words, at, 3, otherwise + 4);
            Self::target(words, otherwise, 2, end);
            Self::target(words, otherwise, 3, end - 4);
        } else {
            Self::target(words, at, 3, end);
        }
        if self.scopes.is_empty() {
            Self::target(words, end, 3, end + 4);
        } else {
            self.jips.push(end);
        }
    }

    fn end_loop(&mut self, words: &mut Vec<u32>) {
        let Some(Scope {
            block: Block::Loop { at, uips },
            jips,
        }) = self.scopes.pop()
        else {
            unreachable!("WHILE closes a loop")
        };
        if at == words.len() {
            // Even an empty or dead-code-eliminated body needs a backedge.
            Inst([NOP, 0, 0, 0]).append(words);
        }
        let end = words.len();
        Inst::branch(WHILE).append(words);
        Self::target(words, end, 3, at);
        self.end_arm(words, jips, end);
        for at in self.uips.drain(uips..) {
            Self::target(words, at, 2, end);
        }
    }

    fn loop_jump(&mut self, words: &mut Vec<u32>, opcode: u32) {
        let at = words.len();
        Inst::branch(opcode).append(words);
        // JIP is the end of our own innermost arm or loop, never the
        // terminator of a subsequent sibling block. UIP is always WHILE.
        self.jips.push(at);
        self.uips.push(at);
    }
}

struct Usage {
    last: Vec<usize>,
    attributes: u8,
    interpolated: u8,
}

impl Usage {
    fn record(&mut self, operand: Operand, at: usize, loops: &[(usize, usize)]) {
        match operand {
            Operand::Temp(id, _) => {
                // A backedge can read the register again before its definition
                // executes. Keep it through the outermost such backedge.
                let at = loops
                    .iter()
                    .find(|&&(head, _)| id < head)
                    .map_or(at, |&(_, tail)| tail);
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

fn binary(words: &mut Vec<u32>, op: Binary, dst: u8, lhs: Source, rhs: Source) {
    match op {
        Binary::Add | Binary::Sub | Binary::Mul => {
            let opcode = if matches!(op, Binary::Mul) { 65 } else { 64 };
            // ADD/MUL accept only a second-source inline immediate.
            match (lhs, rhs) {
                (Source::Reg(reg, neg), rhs) | (rhs, Source::Reg(reg, neg)) => {
                    Inst::alu(opcode, dst, reg, neg, rhs).append(words);
                }
                (Source::Immediate(_), Source::Immediate(_)) => {
                    unreachable!("constant ALU nodes are folded by the frontend")
                }
            }
        }
        Binary::Div => {
            Inst::inv(dst, rhs).append(words);
            Inst::alu(65, dst, dst, false, lhs).append(words);
        }
    }
}

#[allow(
    clippy::indexing_slicing,
    reason = "node IDs index the parallel last-use and register tables"
)]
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
        usage.record(out, end, &[]);
        if let Some(var) = var {
            usage.record(var, end, &[]);
            written |= 1 << channel;
        }
    }
    // Mark only values reachable from stage outputs and side effects.
    let mut loops = Vec::new();
    for (i, node) in nodes.iter().enumerate().rev() {
        match node.op {
            Op::While(head) => loops.push((head, i + 1)),
            Op::Loop => {
                loops.pop();
            }
            op if usage.last[i] != 0 || !op.produces_value() => {
                for operand in op.operands() {
                    usage.record(operand, i + 1, &loops);
                }
            }
            _ => (),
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
    let mut carried = Vec::new();
    let mut flow = Flow::default();
    for (i, (node, &last)) in nodes.iter().zip(&usage.last).enumerate() {
        let op = node.op;
        let dst = if op.produces_value() {
            if last == 0 {
                continue;
            }
            if free == 0 {
                return Err(Diagnostic::at(
                    node.pos,
                    "shader exceeds available SIMD8 Gen9 registers",
                ));
            }
            let reg = free.trailing_zeros() as u8;
            free &= free - 1;
            regs[i] = reg;
            if nodes
                .get(last - 1)
                .is_some_and(|node| matches!(node.op, Op::While(_)))
            {
                carried.push((last, reg));
            }
            reg
        } else {
            0
        };

        let resolve = |operand| Source::resolve(operand, &regs);
        match op {
            Op::Binary(op, lhs, rhs) => {
                let rhs = if matches!(op, Binary::Sub) {
                    rhs.negated()
                } else {
                    rhs
                };
                binary(&mut words, op, dst, resolve(lhs), resolve(rhs));
            }
            Op::Compare(op, lhs, rhs) => {
                Inst::compare(&mut words, op, resolve(lhs), resolve(rhs), dst);
                Inst::mov_float(dst, Source::Immediate(0)).append(&mut words);
                Inst::mov_float(dst, Source::Immediate(1.0f32.to_bits()))
                    .predicated(false)
                    .append(&mut words);
            }
            Op::Slot(value) | Op::Load(value) => {
                Inst::mov_float(dst, resolve(value)).append(&mut words);
            }
            Op::Store(slot, value) => {
                Inst::mov_float(regs[slot], resolve(value)).append(&mut words);
            }
            Op::If(value, invert) => {
                // An immediate predicate can use g112 as scratch, before
                // the EOT payload is populated.
                Inst::compare(
                    &mut words,
                    Compare::Ne,
                    resolve(value),
                    Source::Immediate(0),
                    EOT_BASE,
                );
                flow.enter(Block::If {
                    at: words.len(),
                    otherwise: None,
                });
                Inst::branch(IF).predicated(invert).append(&mut words);
            }
            Op::Else => flow.otherwise(&mut words),
            Op::EndIf => flow.end_if(&mut words),
            Op::Loop => flow.enter(Block::Loop {
                at: words.len(),
                uips: flow.uips.len(),
            }),
            Op::While(_) => {
                flow.end_loop(&mut words);
                carried.retain(|&(last, reg)| {
                    if last == i + 1 {
                        free |= 1u128 << reg;
                    }
                    last != i + 1
                });
            }
            Op::Break => flow.loop_jump(&mut words, BREAK),
            Op::Continue => flow.loop_jump(&mut words, CONTINUE),
        }
        for operand in op.operands() {
            if let Operand::Temp(id, _) = operand
                && usage.last[id] == i + 1
            {
                free |= 1u128 << regs[id];
            }
        }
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
