//! GLSL 1.20 vertex and fragment shaders for the Intel Gen9 SIMD8 pipeline.

mod eu;
mod lex;
mod parser;
mod pp;

use alloc::{format, string::String, sync::Arc, vec::Vec};
use core::fmt;

use crate::ShaderStage;

#[derive(Clone, Copy, Debug)]
struct Position {
    line: usize,
    column: usize,
}

/// A GLSL syntax, semantic, or link error.
#[derive(Debug)]
pub struct Diagnostic {
    position: Option<Position>,
    message: String,
}

impl Diagnostic {
    fn new(message: impl Into<String>) -> Self {
        Self {
            position: None,
            message: message.into(),
        }
    }

    fn at(position: Position, message: impl Into<String>) -> Self {
        Self {
            position: Some(position),
            message: message.into(),
        }
    }
}

impl fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(Position { line, column }) = self.position {
            write!(f, "{line}:{column}: ")?;
        }
        f.write_str(&self.message)
    }
}

#[derive(Debug)]
struct Compiled {
    stage: ShaderStage,
    words: Vec<u32>,
    attributes: [Option<String>; 2],
    varying: Option<String>,
    // For VS, components assigned; for FS, components read by the kernel.
    varying_mask: u8,
}

/// A compiled graphics shader, not yet checked against the other stage.
#[derive(Debug)]
pub struct Shader(Arc<Compiled>);

/// A linked pair of Gen9 graphics kernels and their vertex input locations.
#[derive(Debug)]
pub struct Program {
    vertex: Arc<Compiled>,
    fragment: Arc<Compiled>,
}

impl Program {
    /// Native, uncompressed Gen9 SIMD8 vertex instructions, four dwords per instruction.
    pub fn vertex(&self) -> &[u32] {
        &self.vertex.words
    }

    /// Native, uncompressed Gen9 SIMD8 pixel instructions, four dwords per instruction.
    pub fn fragment(&self) -> &[u32] {
        &self.fragment.words
    }

    /// Hardware input slot for a vertex attribute used by the linked program.
    pub fn attrib_location(&self, name: &str) -> Option<u32> {
        self.vertex
            .attributes
            .iter()
            .position(|attr| attr.as_deref() == Some(name))
            .map(|i| i as u32)
    }
}

/// Compiles a vertex or fragment shader using the supported GLSL 1.20 subset.
///
/// The Gen9 payload supports up to two floating-point scalar/vector attributes
/// and one `vec4` varying. Supports scalar Boolean expressions, `if`/`else`,
/// `for`, `while` and `do`/`while`, including `break`, `continue`, and early
/// returns from inlined functions. Runtime `int` values use float arithmetic.
pub fn compile(stage: ShaderStage, src: &str) -> Result<Shader, Diagnostic> {
    if !matches!(stage, ShaderStage::Vertex | ShaderStage::Fragment) {
        return Err(Diagnostic::new(
            "Gen9 GLSL supports only vertex and fragment shaders",
        ));
    }
    Ok(Shader(Arc::new(parser::compile(stage, src)?)))
}

/// Links a vertex and fragment shader, checking their varying interface.
pub fn link(vertex: &Shader, fragment: &Shader) -> Result<Program, Diagnostic> {
    let (vs, fs) = (&vertex.0, &fragment.0);
    if (vs.stage, fs.stage) != (ShaderStage::Vertex, ShaderStage::Fragment) {
        return Err(Diagnostic::new(
            "link requires a vertex shader followed by a fragment shader",
        ));
    }
    if let Some(name) = fs.varying.as_deref().filter(|_| fs.varying_mask != 0) {
        if vs.varying.as_deref() != Some(name) {
            return Err(Diagnostic::new(format!(
                "fragment varying `{name}` has no matching vertex varying"
            )));
        }
        if fs.varying_mask & !vs.varying_mask != 0 {
            return Err(Diagnostic::new(format!(
                "vertex shader does not write all components read from varying `{name}`"
            )));
        }
    }
    Ok(Program {
        vertex: Arc::clone(vs),
        fragment: Arc::clone(fs),
    })
}

#[cfg(test)]
mod tests {
    use alloc::string::ToString;

    use super::*;

    fn shader(stage: ShaderStage, source: &str) -> Shader {
        match compile(stage, source) {
            Ok(shader) => shader,
            Err(error) => panic!("{error}"),
        }
    }

    fn error<T>(result: Result<T, Diagnostic>) -> String {
        match result {
            Ok(_) => panic!("expected a diagnostic"),
            Err(error) => error.to_string(),
        }
    }

    fn instructions(words: &[u32]) -> &[[u32; 4]] {
        let (instructions, []) = words.as_chunks() else {
            panic!("partial native instruction");
        };
        instructions
    }

    fn dst(inst: &[u32; 4]) -> u32 {
        (inst[1] >> 21) & 0xff
    }

    #[test]
    fn emits_native_vertex_and_pixel_payloads() -> Result<(), Diagnostic> {
        let vs = shader(
            ShaderStage::Vertex,
            "#version 120\n\
            attribute vec2 position; attribute vec4 color; varying vec4 v_color;
            void main(){ gl_Position = vec4(position * 0.5, 0.0, 1.0); v_color = color; }",
        );
        let fs = shader(
            ShaderStage::Fragment,
            "#version 120\n\
            varying vec4 v_color;
            void main(){ gl_FragColor = v_color * vec4(0.5, 1.0, 1.0, 1.0); }",
        );
        let program = link(&vs, &fs)?;
        assert_eq!(program.attrib_location("position"), Some(0));
        assert_eq!(program.attrib_location("color"), Some(1));
        assert_eq!(program.attrib_location("missing"), None);
        let mut vs_words = instructions(program.vertex()).iter();
        // MUL(8) temp:F, g2<8;8,1>:F, 0.5:F (scale position.x).
        let Some(mul) = vs_words.next() else {
            panic!("missing vertex arithmetic")
        };
        let temp = dst(mul);
        assert!((23..112).contains(&temp));
        assert_eq!(
            mul,
            &[
                0x0060_0041,
                0x2000_3ae8 | (temp << 21),
                0x3e8d_0040,
                0x3f00_0000
            ]
        );
        let vs_sends: Vec<_> = vs_words.filter(|inst| inst[0] == 0x0660_0031).collect();
        assert_eq!(
            vs_sends,
            [
                &[0x0660_0031, 0x2000_0200, 0x068d_01c0, 0x1208_0007],
                &[0x0660_0031, 0x2000_0200, 0x068d_0e00, 0x9208_0027],
            ]
        );

        let mut fs_words = instructions(program.fragment()).iter();
        // PLN(8) g6:F, g4.0<0;1,0>:F, g2<8;8,1>:F (interpolate red).
        assert_eq!(
            fs_words.next(),
            Some(&[0x0060_005a, 0x20c0_3ae8, 0x3a00_0080, 0x008d_0040])
        );
        // MUL(8) temp:F, g6<8;8,1>:F, 0.5:F (modify red).
        let Some(mul) = fs_words.nth(3) else {
            panic!("missing pixel arithmetic")
        };
        let temp = dst(mul);
        assert!((10..112).contains(&temp));
        assert_eq!(
            mul,
            &[
                0x0060_0041,
                0x2000_3ae8 | (temp << 21),
                0x3e8d_00c0,
                0x3f00_0000
            ]
        );
        assert_eq!(
            fs_words.last(),
            Some(&[0x0560_0031, 0x2000_0200, 0x068d_0e00, 0x8803_1400])
        );
        Ok(())
    }

    #[test]
    fn constructors_and_swizzle_assignment_preserve_component_order() {
        let vs = shader(
            ShaderStage::Vertex,
            "/* vertex */ attribute float unused;
            attribute vec3 position;
            void main(void) {
                vec4 p;
                p.yx = position.xy;
                p.z = float(position.zyx);
                { const float w = 1e0F; p.w = w; }
                gl_Position = p;
            }",
        );
        let fs = shader(
            ShaderStage::Fragment,
            "void main(){gl_FragColor = vec4(.5, 1., 0x1, 01);}",
        );
        let Ok(program) = link(&vs, &fs) else {
            panic!("valid shaders must link")
        };
        assert_eq!(program.attrib_location("position"), Some(1));
        assert_eq!(program.attrib_location("unused"), None);
        // Swizzled position x,y,z come from attribute-1 g7,g6,g8.
        let position_regs: Vec<_> = instructions(program.vertex())
            .iter()
            .skip(5)
            .take(3)
            .map(|inst| (inst[2] >> 5) & 0xff)
            .collect();
        assert_eq!(position_regs, [7, 6, 8]);
    }

    #[test]
    fn arithmetic_uses_native_add_negate_and_reciprocal() {
        let fs = shader(
            ShaderStage::Fragment,
            "varying vec4 c;
            void main() { float red = (c.r - c.g) / c.b; gl_FragColor = vec4(red); }",
        );
        let [_, _, _, add, inv, mul, ..] = instructions(&fs.0.words) else {
            panic!("missing pixel arithmetic");
        };
        let sum = dst(add);
        let reciprocal = dst(inv);
        let quotient = dst(mul);
        assert_ne!(sum, reciprocal);
        assert_eq!(
            add,
            &[
                0x0060_0040,
                0x2000_3ae8 | (sum << 21),
                0x3a8d_00c0,
                0x008d_40e0
            ]
        );
        // MATH.INV(8) reciprocal:F, g8<8;8,1>:F, null:F.
        assert_eq!(
            inv,
            &[
                0x0160_0038,
                0x2000_3ae8 | (reciprocal << 21),
                0x388d_0100,
                0
            ]
        );
        // MUL(8) quotient:F, reciprocal<8;8,1>:F, sum<8;8,1>:F.
        assert_eq!(
            mul,
            &[
                0x0060_0041,
                0x2000_3ae8 | (quotient << 21),
                0x3a8d_0000 | (reciprocal << 5),
                0x008d_0000 | (sum << 5)
            ]
        );
    }

    #[test]
    fn inlines_functions_with_parameters_and_returns() -> Result<(), Diagnostic> {
        let fs = shader(
            ShaderStage::Fragment,
            "float scale(float x) { return x * 2.0; }
            float twice(float x) { float y = scale(x); return y + 0.5; }
            void main() { gl_FragColor = vec4(twice(0.25)); }",
        );
        // Both calls fold to 1.0, which reaches all four render target channels.
        let [r, g, b, a, _] = instructions(&fs.0.words) else {
            panic!("expected four constant payload writes and EOT");
        };
        for (channel, mov) in [r, g, b, a].into_iter().enumerate() {
            assert_eq!(dst(mov), 112 + channel as u32);
            assert_eq!(mov[3], 1.0f32.to_bits());
        }
        Ok(())
    }

    #[test]
    fn rejects_recursion_and_bad_returns() {
        let recursion = error(compile(
            ShaderStage::Fragment,
            "float f(float x) { return f(x); } void main() { gl_FragColor = vec4(f(1.0)); }",
        ));
        assert!(recursion.contains("recursive"), "{recursion}");
        let missing = error(compile(
            ShaderStage::Fragment,
            "float f() { } void main() { gl_FragColor = vec4(f()); }",
        ));
        assert!(missing.contains("without returning"), "{missing}");
        let value_from_void = error(compile(
            ShaderStage::Fragment,
            "void f() { return 1.0; } void main() { f(); }",
        ));
        assert!(
            value_from_void.contains("cannot return a value"),
            "{value_from_void}"
        );
        let no_value = error(compile(
            ShaderStage::Fragment,
            "float f() { return; } void main() { gl_FragColor = vec4(f()); }",
        ));
        assert!(no_value.contains("must return a value"), "{no_value}");
    }

    #[test]
    fn gen9_control_targets_use_byte_offsets_and_reconverge() {
        let fs = shader(
            ShaderStage::Fragment,
            "varying vec4 c;
            void main() {
                float x = c.x;
                int i = 0;
                while (i < 4) {
                    ++i;
                    if (x > 0.5) { x -= 0.25; continue; }
                    else { x += 0.125; }
                    if (x > 0.75) break;
                }
                gl_FragColor = vec4(x);
            }",
        );
        let code = instructions(&fs.0.words);
        let opcode = |inst: &[u32; 4]| inst[0] & 0x7f;
        let target = |i: usize, delta: u32| -> usize {
            let bytes = delta.cast_signed();
            assert_eq!(bytes % 16, 0);
            let Some(target) = i.checked_add_signed((bytes / 16) as isize) else {
                panic!("branch before code");
            };
            target
        };
        let Some((loop_end, backedge)) =
            code.iter().enumerate().find(|(_, inst)| opcode(inst) == 39)
        else {
            panic!("missing WHILE");
        };
        let loop_head = target(loop_end, backedge[3]);
        assert!(loop_head < loop_end);
        let Some((skip, cont)) = code.iter().enumerate().find(|(_, inst)| opcode(inst) == 41)
        else {
            panic!("missing CONTINUE");
        };
        let Some((else_at, otherwise)) =
            code.iter().enumerate().find(|(_, inst)| opcode(inst) == 36)
        else {
            panic!("missing ELSE");
        };
        assert!(loop_head < skip && skip < else_at && else_at < loop_end);
        assert_eq!(target(skip, cont[2]), loop_end);
        assert_eq!(target(skip, cont[3]), else_at);
        assert_ne!(otherwise[0] & (1 << 28), 0);
        let join = target(else_at, otherwise[3]);
        let reconverge = target(else_at, otherwise[2]);
        assert_eq!(join + 1, reconverge);
        assert_eq!(code.get(join).map(opcode), Some(126));
        assert_eq!(code.get(reconverge).map(opcode), Some(37));
    }

    #[test]
    fn control_flow_scope_and_initialization_diagnostics() {
        let cases = [
            ("void main() { break; }", "enclosing loop"),
            ("void main() { continue; }", "enclosing loop"),
            ("void main() { if (1.0) {} }", "scalar bool"),
            (
                "void main() { for (int i = 0; i < 2; i++) {} gl_FragColor = vec4(i); }",
                "undefined variable",
            ),
            (
                "varying vec4 c; void main() { float x; if (c.x > 0.0) x = 1.0; gl_FragColor = vec4(x); }",
                "uninitialized",
            ),
            (
                "void helper() { break; }
                void main() { while (false) { helper(); } }",
                "enclosing loop",
            ),
        ];
        for (source, expected) in cases {
            let diagnostic = error(compile(ShaderStage::Fragment, source));
            assert!(diagnostic.contains(expected), "{source}: {diagnostic}");
        }
    }

    #[test]
    fn diagnoses_invalid_source() {
        let cases = [
            ("void main(){gl_FragColor = missing;}", "undefined variable"),
            ("#version 120\nvoid main(){gl_FragColor = vec4(1e-);}", "2:"),
            (
                "void main(){vec4 x; x.xy = vec2(0.); gl_FragColor = x;}",
                "uninitialized",
            ),
            (
                "void main(){gl_FragColor.xx = vec2(0.);}",
                "repeated component",
            ),
            ("void main(){gl_FragColor = vec4(1.0).xgba;}", "naming set"),
            (
                "void main(){gl_FragColor = vec4(vec4(1.), 0.);}",
                "too many constructor arguments",
            ),
            (
                "void main(){gl_FragColor = vec4(1., 0.);}",
                "too few components",
            ),
            (
                "attribute vec4 color; void main(){gl_FragColor = color;}",
                "only in vertex",
            ),
            (
                "varying vec3 color; void main(){gl_FragColor = vec4(color, 1.);}",
                "varying must have type vec4",
            ),
            ("void main(){discard;}", "unsupported statement"),
        ];
        for (source, message) in cases {
            let error = error(compile(ShaderStage::Fragment, source));
            assert!(
                error.contains(message),
                "wrong diagnostic for {source}: {error}"
            );
        }
    }

    #[test]
    fn links_only_matching_written_varying_components() {
        let vs = shader(
            ShaderStage::Vertex,
            "varying vec4 c;
            void main(){ gl_Position = vec4(0.); c.rgb = vec3(1.); }",
        );
        let mismatched = shader(
            ShaderStage::Fragment,
            "varying vec4 other;
            void main(){ gl_FragColor = other; }",
        );
        let missing = shader(
            ShaderStage::Fragment,
            "varying vec4 c;
            void main(){ gl_FragColor = c; }",
        );
        let matching = shader(
            ShaderStage::Fragment,
            "varying vec4 c;
            void main(){ gl_FragColor = vec4(c.rgb, 1.); }",
        );
        assert!(error(link(&vs, &mismatched)).contains("no matching vertex varying"));
        assert!(error(link(&vs, &missing)).contains("does not write all components"));
        assert!(
            error(link(&mismatched, &vs)).contains("vertex shader followed by a fragment shader")
        );
        assert!(link(&vs, &matching).is_ok());
    }
}
