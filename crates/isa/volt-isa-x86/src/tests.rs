//! Golden byte-vector, relocation offset, roundtrip, and error tests for `volt-isa-x86`.

use volt_core::{ByteView, ByteWriter, Error, Result};
use volt_isa::{Decoder, Encoder};

use crate::{
    AluOp, CondCode, FloatWidth, Gpr, Mem, OpSize, Scale, ShiftOp, SseAluOp, X86Decoder,
    X86Encoder, X86Op, Xmm, encode_op, encode_op_with_reloc_offset,
};

fn assert_encode_eq(op: X86Op, expected: &[u8]) -> Result<()> {
    let mut buf = [0u8; 32];
    let mut writer = ByteWriter::new(&mut buf);
    let len = encode_op(op, &mut writer)?;
    assert_eq!(len, expected.len(), "length mismatch for {op:?}");
    assert_eq!(writer.as_written(), expected, "bytes mismatch for {op:?}");

    // Also verify Encoder trait impl matches.
    let mut buf2 = [0u8; 32];
    let mut writer2 = ByteWriter::new(&mut buf2);
    X86Encoder.encode_one(&op, &mut writer2)?;
    assert_eq!(writer2.as_written(), expected);

    // Also verify decode roundtrip.
    let mut view = ByteView::new(writer.as_written());
    let decoded = X86Decoder.decode_one(0x1000, &mut view)?;
    assert_eq!(decoded.pc, 0x1000);
    assert_eq!(usize::from(decoded.len), expected.len());
    assert_eq!(decoded.op, op, "roundtrip mismatch for {op:?}");
    assert!(view.is_empty());
    Ok(())
}

fn assert_roundtrip(op: X86Op) -> Result<()> {
    let mut buf = [0u8; 32];
    let mut writer = ByteWriter::new(&mut buf);
    let len = encode_op(op, &mut writer)?;
    let mut view = ByteView::new(writer.as_written());
    let decoded = X86Decoder.decode_one(0x40_0000, &mut view)?;
    assert_eq!(decoded.pc, 0x40_0000);
    assert_eq!(usize::from(decoded.len), len);
    assert_eq!(decoded.op, op, "roundtrip mismatch for {op:?}");
    assert!(view.is_empty());
    Ok(())
}

#[test]
fn golden_vectors() -> Result<()> {
    // push rbp
    assert_encode_eq(X86Op::PushR(Gpr::Rbp), &[0x55])?;
    // mov rbp, rsp
    assert_encode_eq(
        X86Op::MovRR {
            size: OpSize::B64,
            dst: Gpr::Rbp,
            src: Gpr::Rsp,
        },
        &[0x48, 0x89, 0xE5],
    )?;
    // sub rsp, 32
    assert_encode_eq(
        X86Op::AluRI {
            op: AluOp::Sub,
            size: OpSize::B64,
            dst: Gpr::Rsp,
            imm: 32,
        },
        &[0x48, 0x83, 0xEC, 0x20],
    )?;
    // mov rax, r15
    assert_encode_eq(
        X86Op::MovRR {
            size: OpSize::B64,
            dst: Gpr::Rax,
            src: Gpr::R15,
        },
        &[0x4C, 0x89, 0xF8],
    )?;
    // mov sil, dil
    assert_encode_eq(
        X86Op::MovRR {
            size: OpSize::B8,
            dst: Gpr::Rsi,
            src: Gpr::Rdi,
        },
        &[0x40, 0x88, 0xFE],
    )?;
    // lea rax, [rip + 0]
    assert_encode_eq(
        X86Op::Lea {
            size: OpSize::B64,
            dst: Gpr::Rax,
            mem: Mem::RipRel { disp: 0 },
        },
        &[0x48, 0x8D, 0x05, 0x00, 0x00, 0x00, 0x00],
    )?;
    // mov rax, [rbp]
    assert_encode_eq(
        X86Op::MovRM {
            size: OpSize::B64,
            dst: Gpr::Rax,
            mem: Mem::BaseDisp {
                base: Gpr::Rbp,
                disp: 0,
            },
        },
        &[0x48, 0x8B, 0x45, 0x00],
    )?;
    // mov rax, [r13]
    assert_encode_eq(
        X86Op::MovRM {
            size: OpSize::B64,
            dst: Gpr::Rax,
            mem: Mem::BaseDisp {
                base: Gpr::R13,
                disp: 0,
            },
        },
        &[0x49, 0x8B, 0x45, 0x00],
    )?;
    // mov rax, [rsp + 8]
    assert_encode_eq(
        X86Op::MovRM {
            size: OpSize::B64,
            dst: Gpr::Rax,
            mem: Mem::BaseDisp {
                base: Gpr::Rsp,
                disp: 8,
            },
        },
        &[0x48, 0x8B, 0x44, 0x24, 0x08],
    )?;
    // mov rax, [r12 + r14*8 - 16]
    assert_encode_eq(
        X86Op::MovRM {
            size: OpSize::B64,
            dst: Gpr::Rax,
            mem: Mem::BaseIndexDisp {
                base: Gpr::R12,
                index: Gpr::R14,
                scale: Scale::X8,
                disp: -16,
            },
        },
        &[0x4B, 0x8B, 0x44, 0xF4, 0xF0],
    )?;
    // movabs r11, 0x0123456789ABCDEF
    assert_encode_eq(
        X86Op::MovRI64 {
            dst: Gpr::R11,
            imm: 0x0123_4567_89AB_CDEF,
        },
        &[0x49, 0xBB, 0xEF, 0xCD, 0xAB, 0x89, 0x67, 0x45, 0x23, 0x01],
    )?;
    // imul r10, r11
    assert_encode_eq(
        X86Op::ImulRR {
            size: OpSize::B64,
            dst: Gpr::R10,
            src: Gpr::R11,
        },
        &[0x4D, 0x0F, 0xAF, 0xD3],
    )?;
    // idiv rcx (64-bit)
    assert_encode_eq(
        X86Op::Idiv {
            size: OpSize::B64,
            divisor: Gpr::Rcx,
        },
        &[0x48, 0xF7, 0xF9],
    )?;
    // cqo
    assert_encode_eq(X86Op::Cqo, &[0x48, 0x99])?;
    // setl dil
    assert_encode_eq(
        X86Op::Setcc {
            cc: CondCode::L,
            dst: Gpr::Rdi,
        },
        &[0x40, 0x0F, 0x9C, 0xC7],
    )?;
    // cmovge rax, rbx
    assert_encode_eq(
        X86Op::Cmovcc {
            cc: CondCode::Ge,
            size: OpSize::B64,
            dst: Gpr::Rax,
            src: Gpr::Rbx,
        },
        &[0x48, 0x0F, 0x4D, 0xC3],
    )?;
    // addsd xmm0, xmm8
    assert_encode_eq(
        X86Op::SseAluRR {
            op: SseAluOp::Add,
            width: FloatWidth::F64,
            dst: Xmm::Xmm0,
            src: Xmm::Xmm8,
        },
        &[0xF2, 0x41, 0x0F, 0x58, 0xC0],
    )?;
    // cvtsi2sd xmm1, rax
    assert_encode_eq(
        X86Op::Cvtsi2s {
            width: FloatWidth::F64,
            src_size: OpSize::B64,
            dst: Xmm::Xmm1,
            src: Gpr::Rax,
        },
        &[0xF2, 0x48, 0x0F, 0x2A, 0xC8],
    )?;
    // call rel32
    assert_encode_eq(
        X86Op::CallRel32(0x1122_3344),
        &[0xE8, 0x44, 0x33, 0x22, 0x11],
    )?;
    // jcc rel32 (jne -4)
    assert_encode_eq(
        X86Op::JccRel32 {
            cc: CondCode::Ne,
            disp: -4,
        },
        &[0x0F, 0x85, 0xFC, 0xFF, 0xFF, 0xFF],
    )?;
    // ret
    assert_encode_eq(X86Op::Ret, &[0xC3])?;
    // ud2
    assert_encode_eq(X86Op::Ud2, &[0x0F, 0x0B])?;

    Ok(())
}

#[test]
fn prefix_ordering_and_byte_rex_cases() -> Result<()> {
    // 16-bit prefix 0x66 precedes REX
    assert_encode_eq(
        X86Op::MovRR {
            size: OpSize::B16,
            dst: Gpr::R8,
            src: Gpr::R9,
        },
        &[0x66, 0x45, 0x89, 0xC8],
    )?;
    assert_encode_eq(
        X86Op::MovRI32 {
            size: OpSize::B16,
            dst: Gpr::R12,
            imm: 0x1234,
        },
        &[0x66, 0x41, 0xBC, 0x34, 0x12],
    )?;
    // 8-bit MovRI32 with SPL
    assert_encode_eq(
        X86Op::MovRI32 {
            size: OpSize::B8,
            dst: Gpr::Rsp,
            imm: 0x7F,
        },
        &[0x40, 0xB4, 0x7F],
    )?;
    // 64-bit MovRI32 uses C7 /0
    assert_encode_eq(
        X86Op::MovRI32 {
            size: OpSize::B64,
            dst: Gpr::R10,
            imm: -1,
        },
        &[0x49, 0xC7, 0xC2, 0xFF, 0xFF, 0xFF, 0xFF],
    )?;
    // Movzx 8->32 with SIL needs REX 0x40
    assert_encode_eq(
        X86Op::MovzxRR {
            dst_size: OpSize::B32,
            src_size: OpSize::B8,
            dst: Gpr::Rax,
            src: Gpr::Rsi,
        },
        &[0x40, 0x0F, 0xB6, 0xC6],
    )?;
    // Movsx 32->64 (movsxd)
    assert_encode_eq(
        X86Op::MovsxRR {
            dst_size: OpSize::B64,
            src_size: OpSize::B32,
            dst: Gpr::R8,
            src: Gpr::Rcx,
        },
        &[0x4C, 0x63, 0xC1],
    )?;
    // SSE mandatory prefix precedes REX
    assert_encode_eq(
        X86Op::MovGprToXmm {
            size: OpSize::B64,
            dst: Xmm::Xmm9,
            src: Gpr::R12,
        },
        &[0x66, 0x4D, 0x0F, 0x6E, 0xCC],
    )?;
    assert_encode_eq(
        X86Op::MovXmmToGpr {
            size: OpSize::B32,
            dst: Gpr::R11,
            src: Xmm::Xmm10,
        },
        &[0x66, 0x45, 0x0F, 0x7E, 0xD3],
    )?;

    Ok(())
}

#[test]
fn reloc_offsets() -> Result<()> {
    let cases = [
        (X86Op::CallRel32(0), 5usize, Some(1usize)),
        (X86Op::JmpRel32(0), 5, Some(1)),
        (
            X86Op::JccRel32 {
                cc: CondCode::E,
                disp: 0,
            },
            6,
            Some(2),
        ),
        (
            X86Op::Lea {
                size: OpSize::B64,
                dst: Gpr::Rax,
                mem: Mem::RipRel { disp: 0 },
            },
            7,
            Some(3),
        ),
        (
            X86Op::Lea {
                size: OpSize::B32,
                dst: Gpr::Rax,
                mem: Mem::RipRel { disp: 0 },
            },
            6,
            Some(2),
        ),
        (
            X86Op::MovRM {
                size: OpSize::B64,
                dst: Gpr::R15,
                mem: Mem::RipRel { disp: 0x1234_5678 },
            },
            7,
            Some(3),
        ),
        (
            X86Op::MovMI32 {
                size: OpSize::B64,
                mem: Mem::RipRel { disp: 0x1122_3344 },
                imm: 0x5566_7788,
            },
            11,
            Some(3),
        ),
        (
            X86Op::MovSseRM {
                width: FloatWidth::F64,
                dst: Xmm::Xmm8,
                mem: Mem::RipRel { disp: 0 },
            },
            9,
            Some(5),
        ),
        (X86Op::Ret, 1, None),
    ];

    for (op, expected_len, expected_reloc) in cases {
        let mut buf = [0u8; 64];
        let mut writer = ByteWriter::new(&mut buf);
        // Write a prefix pad byte to ensure reloc_offset is relative to instruction start.
        writer.write_u8(0x90)?;
        let (len, reloc) = encode_op_with_reloc_offset(op, &mut writer)?;
        assert_eq!(len, expected_len, "len mismatch for {op:?}");
        assert_eq!(reloc, expected_reloc, "reloc mismatch for {op:?}");
        if let Some(off) = reloc {
            let abs = 1 + off;
            let disp_slice = writer.as_written().get(abs..abs + 4);
            assert!(disp_slice.is_some());
        }
    }

    Ok(())
}

#[test]
fn roundtrip_exhaustive_classes() -> Result<()> {
    let mems = [
        Mem::BaseDisp {
            base: Gpr::Rax,
            disp: 0,
        },
        Mem::BaseDisp {
            base: Gpr::Rbp,
            disp: 0,
        },
        Mem::BaseDisp {
            base: Gpr::R13,
            disp: 0,
        },
        Mem::BaseDisp {
            base: Gpr::Rsp,
            disp: 0,
        },
        Mem::BaseDisp {
            base: Gpr::R12,
            disp: 0,
        },
        Mem::BaseDisp {
            base: Gpr::Rsp,
            disp: 127,
        },
        Mem::BaseDisp {
            base: Gpr::R12,
            disp: -128,
        },
        Mem::BaseDisp {
            base: Gpr::Rdi,
            disp: 0x1234_5678,
        },
        Mem::BaseIndexDisp {
            base: Gpr::Rbx,
            index: Gpr::Rcx,
            scale: Scale::X1,
            disp: 0,
        },
        Mem::BaseIndexDisp {
            base: Gpr::Rbp,
            index: Gpr::R12,
            scale: Scale::X4,
            disp: 0,
        },
        Mem::BaseIndexDisp {
            base: Gpr::R13,
            index: Gpr::R15,
            scale: Scale::X8,
            disp: -1024,
        },
        Mem::RipRel { disp: -42 },
    ];

    for &mem in &mems {
        for size in [OpSize::B8, OpSize::B16, OpSize::B32, OpSize::B64] {
            assert_roundtrip(X86Op::MovRM {
                size,
                dst: Gpr::R11,
                mem,
            })?;
            assert_roundtrip(X86Op::MovMR {
                size,
                mem,
                src: Gpr::Rsi,
            })?;
            let imm = match size {
                OpSize::B8 => -12,
                OpSize::B16 => -300,
                OpSize::B32 | OpSize::B64 => 0x0102_0304,
            };
            assert_roundtrip(X86Op::MovMI32 { size, mem, imm })?;
        }
        assert_roundtrip(X86Op::Lea {
            size: OpSize::B64,
            dst: Gpr::R14,
            mem,
        })?;
        assert_roundtrip(X86Op::MovSseRM {
            width: FloatWidth::F32,
            dst: Xmm::Xmm9,
            mem,
        })?;
        assert_roundtrip(X86Op::MovSseMR {
            width: FloatWidth::F64,
            mem,
            src: Xmm::Xmm15,
        })?;
    }

    for cc_val in 0..16u8 {
        let cc = CondCode::from_u8(cc_val).ok_or(Error::InvalidEncoding)?;
        assert_roundtrip(X86Op::JccRel32 { cc, disp: 0x1234 })?;
        assert_roundtrip(X86Op::Setcc { cc, dst: Gpr::Rsp })?;
        assert_roundtrip(X86Op::Setcc { cc, dst: Gpr::R14 })?;
        assert_roundtrip(X86Op::Cmovcc {
            cc,
            size: OpSize::B64,
            dst: Gpr::R9,
            src: Gpr::R10,
        })?;
    }

    for ext in 0..8u8 {
        let op = AluOp::from_ext(ext).ok_or(Error::InvalidEncoding)?;
        for size in [OpSize::B8, OpSize::B16, OpSize::B32, OpSize::B64] {
            assert_roundtrip(X86Op::AluRR {
                op,
                size,
                dst: Gpr::Rdi,
                src: Gpr::R13,
            })?;
            assert_roundtrip(X86Op::AluRI {
                op,
                size,
                dst: Gpr::Rbp,
                imm: -5,
            })?;
            if size != OpSize::B8 {
                assert_roundtrip(X86Op::AluRI {
                    op,
                    size,
                    dst: Gpr::R12,
                    imm: 1000,
                })?;
            }
        }
    }

    for op in [ShiftOp::Shl, ShiftOp::Shr, ShiftOp::Sar] {
        for size in [OpSize::B8, OpSize::B16, OpSize::B32, OpSize::B64] {
            assert_roundtrip(X86Op::ShiftCl {
                op,
                size,
                dst: Gpr::Rsi,
            })?;
            assert_roundtrip(X86Op::ShiftImm {
                op,
                size,
                dst: Gpr::R15,
                imm: 1,
            })?;
            assert_roundtrip(X86Op::ShiftImm {
                op,
                size,
                dst: Gpr::Rsp,
                imm: 5,
            })?;
        }
    }

    for op in [SseAluOp::Add, SseAluOp::Sub, SseAluOp::Mul, SseAluOp::Div] {
        for width in [FloatWidth::F32, FloatWidth::F64] {
            assert_roundtrip(X86Op::SseAluRR {
                op,
                width,
                dst: Xmm::Xmm12,
                src: Xmm::Xmm3,
            })?;
        }
    }

    for op in [
        X86Op::MovRI32 {
            size: OpSize::B8,
            dst: Gpr::Rdi,
            imm: -7,
        },
        X86Op::MovRI32 {
            size: OpSize::B16,
            dst: Gpr::R10,
            imm: -1024,
        },
        X86Op::MovRI32 {
            size: OpSize::B32,
            dst: Gpr::R11,
            imm: 0x7654_3210,
        },
        X86Op::MovRI32 {
            size: OpSize::B64,
            dst: Gpr::R12,
            imm: -0x1234_5678,
        },
        X86Op::MovRI64 {
            dst: Gpr::Rax,
            imm: 0xDEAD_BEEF_CAFE_BABE,
        },
        X86Op::MovzxRR {
            dst_size: OpSize::B16,
            src_size: OpSize::B8,
            dst: Gpr::R8,
            src: Gpr::Rsp,
        },
        X86Op::MovzxRM {
            dst_size: OpSize::B64,
            src_size: OpSize::B16,
            dst: Gpr::R9,
            mem: Mem::RipRel { disp: 16 },
        },
        X86Op::MovsxRR {
            dst_size: OpSize::B64,
            src_size: OpSize::B8,
            dst: Gpr::R10,
            src: Gpr::Rbp,
        },
        X86Op::MovsxRM {
            dst_size: OpSize::B64,
            src_size: OpSize::B32,
            dst: Gpr::R11,
            mem: Mem::BaseDisp {
                base: Gpr::Rsp,
                disp: 24,
            },
        },
        X86Op::TestRR {
            size: OpSize::B8,
            lhs: Gpr::Rsi,
            rhs: Gpr::R15,
        },
        X86Op::Neg {
            size: OpSize::B64,
            dst: Gpr::R13,
        },
        X86Op::Not {
            size: OpSize::B8,
            dst: Gpr::Rdi,
        },
        X86Op::ImulRRI {
            size: OpSize::B64,
            dst: Gpr::R14,
            src: Gpr::R9,
            imm: -100_000,
        },
        X86Op::ImulRRI {
            size: OpSize::B32,
            dst: Gpr::Rax,
            src: Gpr::R8,
            imm: 7,
        },
        X86Op::Cdq,
        X86Op::Cqo,
        X86Op::Div {
            size: OpSize::B64,
            divisor: Gpr::R12,
        },
        X86Op::Idiv {
            size: OpSize::B32,
            divisor: Gpr::Rbx,
        },
        X86Op::JmpRel32(-128),
        X86Op::CallR(Gpr::R11),
        X86Op::JmpR(Gpr::Rax),
        X86Op::PopR(Gpr::R15),
        X86Op::Nop,
        X86Op::Int3,
        X86Op::MovSseRR {
            width: FloatWidth::F32,
            dst: Xmm::Xmm14,
            src: Xmm::Xmm2,
        },
        X86Op::Ucomis {
            width: FloatWidth::F32,
            lhs: Xmm::Xmm0,
            rhs: Xmm::Xmm15,
        },
        X86Op::Ucomis {
            width: FloatWidth::F64,
            lhs: Xmm::Xmm11,
            rhs: Xmm::Xmm4,
        },
        X86Op::Cvtsi2s {
            width: FloatWidth::F32,
            src_size: OpSize::B32,
            dst: Xmm::Xmm8,
            src: Gpr::R15,
        },
        X86Op::Cvtts2si {
            width: FloatWidth::F64,
            dst_size: OpSize::B64,
            dst: Gpr::R12,
            src: Xmm::Xmm13,
        },
        X86Op::Cvtss2sd {
            dst: Xmm::Xmm1,
            src: Xmm::Xmm10,
        },
        X86Op::Cvtsd2ss {
            dst: Xmm::Xmm9,
            src: Xmm::Xmm0,
        },
        X86Op::Xorps {
            dst: Xmm::Xmm0,
            src: Xmm::Xmm0,
        },
        X86Op::Xorpd {
            dst: Xmm::Xmm15,
            src: Xmm::Xmm8,
        },
    ] {
        assert_roundtrip(op)?;
    }

    Ok(())
}

#[test]
fn invalid_encodings_and_buffer_errors() {
    let mut buf = [0u8; 32];

    // BaseIndexDisp with index == Rsp is invalid in x86 SIB
    {
        let mut writer = ByteWriter::new(&mut buf);
        let res = encode_op(
            X86Op::MovRM {
                size: OpSize::B64,
                dst: Gpr::Rax,
                mem: Mem::BaseIndexDisp {
                    base: Gpr::Rbx,
                    index: Gpr::Rsp,
                    scale: Scale::X1,
                    disp: 0,
                },
            },
            &mut writer,
        );
        assert_eq!(res, Err(Error::InvalidEncoding));
    }

    // Invalid sizes for specialized instructions
    for bad_op in [
        X86Op::Lea {
            size: OpSize::B8,
            dst: Gpr::Rax,
            mem: Mem::RipRel { disp: 0 },
        },
        X86Op::Cmovcc {
            cc: CondCode::E,
            size: OpSize::B8,
            dst: Gpr::Rax,
            src: Gpr::Rbx,
        },
        X86Op::ImulRR {
            size: OpSize::B8,
            dst: Gpr::Rax,
            src: Gpr::Rbx,
        },
        X86Op::MovzxRR {
            dst_size: OpSize::B64,
            src_size: OpSize::B32,
            dst: Gpr::Rax,
            src: Gpr::Rbx,
        },
        X86Op::MovsxRR {
            dst_size: OpSize::B16,
            src_size: OpSize::B32,
            dst: Gpr::Rax,
            src: Gpr::Rbx,
        },
        X86Op::MovGprToXmm {
            size: OpSize::B16,
            dst: Xmm::Xmm0,
            src: Gpr::Rax,
        },
    ] {
        let mut writer = ByteWriter::new(&mut buf);
        assert_eq!(encode_op(bad_op, &mut writer), Err(Error::InvalidEncoding));
    }

    // BufferTooSmall
    {
        let mut tiny = [0u8; 2];
        let mut writer = ByteWriter::new(&mut tiny);
        let res = encode_op(
            X86Op::MovRI64 {
                dst: Gpr::Rax,
                imm: 1,
            },
            &mut writer,
        );
        assert_eq!(res, Err(Error::BufferTooSmall));
    }

    // Truncated instruction -> UnexpectedEof
    {
        let mut view = ByteView::new(&[0x48, 0x8B]);
        assert_eq!(
            X86Decoder.decode_one(0, &mut view),
            Err(Error::UnexpectedEof)
        );
    }
}

#[test]
fn register_and_condcode_helpers() {
    assert_eq!(CondCode::E.invert(), CondCode::Ne);
    assert_eq!(CondCode::L.invert(), CondCode::Ge);
    assert_eq!(CondCode::Le.invert(), CondCode::G);
    assert!(Gpr::Rsp.needs_byte_rex());
    assert!(Gpr::Rdi.needs_byte_rex());
    assert!(!Gpr::Rax.needs_byte_rex());
    assert!(!Gpr::R8.needs_byte_rex());
    assert!(Gpr::R8.needs_rex());
    assert!(!Gpr::Rdi.needs_rex());
    assert_eq!(Gpr::from_u8(16), None);
    assert_eq!(Xmm::from_u8(16), None);
    assert_eq!(CondCode::from_u8(16), None);
}
