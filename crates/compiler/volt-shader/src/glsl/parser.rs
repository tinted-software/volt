use alloc::{format, string::String, vec, vec::Vec};

use super::{
    Compiled, Diagnostic, Position, ShaderStage,
    eu::{self, Binary, Node, Operand},
    lex::{Kind, Lexer, Token},
};

const MAX_NESTING: usize = 64;
const XYZW: [usize; 4] = [0, 1, 2, 3];

#[derive(Clone, Copy)]
struct Components {
    lanes: [Option<Operand>; 4],
    width: usize,
}

impl Components {
    fn empty(width: usize) -> Self {
        Self {
            lanes: [None; 4],
            width,
        }
    }

    fn scalar(value: Operand) -> Self {
        Self {
            lanes: [Some(value), None, None, None],
            width: 1,
        }
    }

    fn select(self, selection: Selection) -> Self {
        let mut result = Self::empty(selection.width);
        for (dest, source) in result.lanes.iter_mut().zip(selection.iter()) {
            #[allow(
                clippy::indexing_slicing,
                reason = "the selection is bounded by the source width"
            )]
            let value = self.lanes[source];
            *dest = value;
        }
        result
    }

    #[allow(
        clippy::indexing_slicing,
        reason = "callers select a scalar or an in-range vector lane"
    )]
    fn read(self, index: usize, pos: Position) -> Result<Operand, Diagnostic> {
        read_lane(self.lanes[index], pos)
    }

    fn initialized(self, pos: Position) -> Result<Self, Diagnostic> {
        for &value in self.lanes.iter().take(self.width) {
            read_lane(value, pos)?;
        }
        Ok(self)
    }
}

fn read_lane(value: Option<Operand>, pos: Position) -> Result<Operand, Diagnostic> {
    value.ok_or_else(|| Diagnostic::at(pos, "read of an uninitialized component"))
}

#[derive(Clone, Copy)]
enum Value {
    Int(i32),
    Float(Components),
}

impl Value {
    fn components(self) -> Components {
        match self {
            Value::Int(value) => Components::scalar(Operand::float(value as f32)),
            Value::Float(components) => components,
        }
    }
}

struct Expr {
    value: Value,
    constant: bool,
    pos: Position,
}

impl Expr {
    fn assign(self, width: usize) -> Result<Components, Diagnostic> {
        let components = self.value.components();
        if components.width != width {
            return Err(Diagnostic::at(
                self.pos,
                "assignment requires matching scalar or vector types",
            ));
        }
        components.initialized(self.pos)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Storage {
    Variable,
    Const,
    Attribute,
    Varying,
}

struct Binding<'a> {
    name: &'a str,
    value: Components,
    storage: Storage,
}

struct Parser<'a> {
    lex: Lexer<'a>,
    token: Token<'a>,
    stage: ShaderStage,
    variables: Vec<Binding<'a>>,
    attributes: [Option<&'a str>; 2],
    varying: Option<usize>,
    nodes: Vec<Node>,
}

#[derive(Clone, Copy)]
struct Selection {
    lanes: [usize; 4],
    width: usize,
}

impl Selection {
    fn whole(width: usize) -> Self {
        Self { lanes: XYZW, width }
    }

    fn iter(self) -> impl Iterator<Item = usize> {
        self.lanes.into_iter().take(self.width)
    }

    fn swizzle(token: Token<'_>, width: usize) -> Result<Self, Diagnostic> {
        let Kind::Ident(name) = token.kind else {
            return Err(token.error("expected a vector swizzle"));
        };
        if width == 1 || name.len() > 4 {
            return Err(token.error("invalid swizzle for this vector type"));
        }
        let Some(first) = name.as_bytes().first() else {
            return Err(token.error("invalid vector swizzle"));
        };
        let Some(set) = [b"xyzw", b"rgba", b"stpq"]
            .into_iter()
            .find(|set| set.contains(first))
        else {
            return Err(token.error("invalid vector swizzle"));
        };
        let mut selection = Self::whole(name.len());
        for (dest, byte) in selection.lanes.iter_mut().zip(name.bytes()) {
            let Some(lane) = set.iter().position(|&component| component == byte) else {
                return Err(token.error("a swizzle must use one component naming set"));
            };
            if lane >= width {
                return Err(token.error("swizzle component is outside the vector type"));
            }
            *dest = lane;
        }
        Ok(selection)
    }
}

fn width(token: Token<'_>) -> Option<usize> {
    match token.kind {
        Kind::Ident("float") => Some(1),
        Kind::Ident("vec2") => Some(2),
        Kind::Ident("vec3") => Some(3),
        Kind::Ident("vec4") => Some(4),
        _ => None,
    }
}

fn keyword(name: &str) -> bool {
    const RESERVED: &str = "attribute const uniform varying centroid break continue do for while if else \
        in out inout float int void bool true false invariant discard return mat2 mat3 mat4 \
        mat2x2 mat2x3 mat2x4 mat3x2 mat3x3 mat3x4 mat4x2 mat4x3 mat4x4 \
        vec2 vec3 vec4 ivec2 ivec3 ivec4 bvec2 bvec3 bvec4 sampler1D sampler2D sampler3D samplerCube \
        sampler1DShadow sampler2DShadow struct asm class union enum typedef template this packed \
        goto switch default inline noinline volatile public static extern external interface long short \
        double half fixed unsigned lowp mediump highp precision input output hvec2 hvec3 hvec4 dvec2 \
        dvec3 dvec4 fvec2 fvec3 fvec4 sampler2DRect sampler3DRect sampler2DRectShadow sizeof cast namespace using";
    RESERVED.split_ascii_whitespace().any(|word| word == name)
}

fn integer(token: Token<'_>, text: &str) -> Result<i32, Diagnostic> {
    let (digits, radix) =
        if let Some(hex) = text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")) {
            (hex, 16)
        } else if text.starts_with('0') {
            (text, 8)
        } else {
            (text, 10)
        };
    i32::from_str_radix(digits, radix)
        .map_err(|_| token.error("invalid or out-of-range integer literal"))
}

impl<'a> Parser<'a> {
    fn next(&mut self) -> Result<Token<'a>, Diagnostic> {
        let token = self.token;
        self.token = self.lex.next()?;
        Ok(token)
    }

    fn eat(&mut self, spelling: &str) -> Result<bool, Diagnostic> {
        if self.token.is(spelling) {
            self.next()?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn expect(&mut self, spelling: &str) -> Result<Token<'a>, Diagnostic> {
        if self.token.is(spelling) {
            self.next()
        } else {
            Err(self.token.error(format!("expected `{spelling}`")))
        }
    }

    fn version(&mut self) -> Result<(), Diagnostic> {
        if !self.token.is("#") {
            return Ok(());
        }
        let directive = self.next()?;
        if !self.token.is("version") || self.token.pos.line != directive.pos.line {
            return Err(
                directive.error("only the `#version 120` preprocessor directive is supported")
            );
        }
        self.next()?;
        if self.token.pos.line != directive.pos.line
            || !matches!(self.token.kind, Kind::Integer("120"))
        {
            return Err(self.token.error("expected GLSL version 120"));
        }
        self.next()?;
        if self.token.pos.line == directive.pos.line && !matches!(self.token.kind, Kind::End) {
            return Err(self.token.error("unexpected token after `#version 120`"));
        }
        Ok(())
    }

    fn binding(&self, token: Token<'a>, name: &str) -> Result<(usize, &Binding<'a>), Diagnostic> {
        self.variables
            .iter()
            .enumerate()
            .rfind(|(_, binding)| binding.name == name)
            .ok_or_else(|| {
                if name.starts_with("gl_") {
                    token.error(format!(
                        "built-in `{name}` is unsupported in this shader stage"
                    ))
                } else {
                    token.error(format!("undefined variable `{name}`"))
                }
            })
    }

    fn declaration(&mut self, scope: Option<usize>) -> Result<(), Diagnostic> {
        let start = self.token;
        let storage = match start.kind {
            Kind::Ident("attribute") => Storage::Attribute,
            Kind::Ident("varying") => Storage::Varying,
            Kind::Ident("const") => Storage::Const,
            _ => Storage::Variable,
        };
        if storage != Storage::Variable {
            self.next()?;
        }
        let attribute = storage == Storage::Attribute;
        let varying = storage == Storage::Varying;
        if (attribute || varying) && scope.is_some() {
            return Err(start.error("attribute and varying declarations require global scope"));
        }
        if attribute && self.stage != ShaderStage::Vertex {
            return Err(start.error("attributes are supported only in vertex shaders"));
        }
        let ty = self.next()?;
        let width = width(ty).ok_or_else(|| {
            ty.error("expected a supported declaration type (float, vec2, vec3 or vec4)")
        })?;
        if varying && width != 4 {
            return Err(ty.error("Gen9 shader varying must have type vec4"));
        }
        loop {
            let token = self.next()?;
            let Kind::Ident(name) = token.kind else {
                return Err(token.error("expected a variable name"));
            };
            if name.starts_with("gl_")
                || name.contains("__")
                || keyword(name)
                || (scope.is_none() && name == "main")
            {
                return Err(token.error(format!("reserved variable name `{name}`")));
            }
            if self
                .variables
                .iter()
                .skip(scope.unwrap_or(0))
                .any(|binding| binding.name == name)
            {
                return Err(token.error(format!("duplicate declaration of `{name}`")));
            }
            if self.token.is("(") {
                return Err(token.error("only the main function is supported"));
            }

            let mut value = Components::empty(width);
            if self.eat("=")? {
                if attribute || varying {
                    return Err(token.error("attributes and varyings cannot have initializers"));
                }
                let init = self.expression(1, 0)?;
                if (scope.is_none() || storage == Storage::Const) && !init.constant {
                    return Err(Diagnostic::at(
                        init.pos,
                        "this initializer must be a constant expression",
                    ));
                }
                value = init.assign(width)?;
            } else if storage == Storage::Const {
                return Err(token.error("a const declaration needs an initializer"));
            }
            if attribute {
                let Some((slot, attribute)) = self
                    .attributes
                    .iter_mut()
                    .enumerate()
                    .find(|(_, attribute)| attribute.is_none())
                else {
                    return Err(token.error("Gen9 shaders support at most two attributes"));
                };
                *attribute = Some(name);
                for (channel, lane) in value.lanes.iter_mut().take(width).enumerate() {
                    *lane = Some(Operand::Attribute(
                        2 + 4 * slot as u8 + channel as u8,
                        false,
                    ));
                }
            }
            if varying {
                if self.varying.replace(self.variables.len()).is_some() {
                    return Err(token.error("Gen9 shaders support at most one varying"));
                }
                if self.stage == ShaderStage::Fragment {
                    value.lanes = core::array::from_fn(|channel| {
                        Some(Operand::Varying(channel as u8, false))
                    });
                }
            }
            self.variables.push(Binding {
                name,
                value,
                storage,
            });
            if !self.eat(",")? {
                self.expect(";")?;
                return Ok(());
            }
        }
    }

    fn block(&mut self, depth: usize) -> Result<Token<'a>, Diagnostic> {
        if depth == MAX_NESTING {
            return Err(self.token.error("statement nesting limit exceeded"));
        }
        self.expect("{")?;
        let scope = self.variables.len();
        while !self.token.is("}") {
            if self.eat(";")? {
                continue;
            }
            if self.token.is("{") {
                self.block(depth + 1)?;
            } else if width(self.token).is_some()
                || matches!(
                    self.token.kind,
                    Kind::Ident("const" | "attribute" | "varying")
                )
            {
                self.declaration(Some(scope))?;
            } else if matches!(self.token.kind, Kind::Ident(name) if !keyword(name)) {
                self.assignment()?;
            } else if matches!(self.token.kind, Kind::End) {
                return Err(self.token.error("expected `}` to end the block"));
            } else {
                return Err(self
                    .token
                    .error("unsupported statement; expected a declaration, assignment or block"));
            }
        }
        self.variables.truncate(scope);
        self.next()
    }

    fn assignment(&mut self) -> Result<(), Diagnostic> {
        let name_token = self.next()?;
        let Kind::Ident(name) = name_token.kind else {
            return Err(name_token.error("expected an assignment destination"));
        };
        if self.token.is("(") {
            return Err(name_token.error("function calls are unsupported"));
        }
        let (index, binding) = self.binding(name_token, name)?;
        if matches!(binding.storage, Storage::Attribute | Storage::Const)
            || (binding.storage == Storage::Varying && self.stage == ShaderStage::Fragment)
        {
            return Err(name_token.error(format!("cannot write to read-only variable `{name}`")));
        }
        let before = binding.value;
        let mut selection = Selection::whole(before.width);
        while self.eat(".")? {
            let swizzle = self.next()?;
            let relative = Selection::swizzle(swizzle, selection.width)?;
            let mut next = relative;
            let mut seen = 0u8;
            for (dest, lane) in next.lanes.iter_mut().zip(relative.iter()) {
                #[allow(
                    clippy::indexing_slicing,
                    reason = "the relative swizzle was checked against selection.width"
                )]
                let lane = selection.lanes[lane];
                if seen & (1 << lane) != 0 {
                    return Err(swizzle.error("assignment swizzle contains a repeated component"));
                }
                seen |= 1 << lane;
                *dest = lane;
            }
            selection = next;
        }
        let op = self.next()?;
        let binary = match op.kind {
            Kind::Punct("=") => None,
            Kind::Punct("+=") => Some(Binary::Add),
            Kind::Punct("-=") => Some(Binary::Sub),
            Kind::Punct("*=") => Some(Binary::Mul),
            Kind::Punct("/=") => Some(Binary::Div),
            _ => return Err(op.error("expected an assignment operator")),
        };
        let mut rhs = self.expression(1, 0)?;
        if let Some(binary) = binary {
            let lhs = Expr {
                value: Value::Float(before.select(selection)),
                constant: false,
                pos: name_token.pos,
            };
            rhs = self.binary(op, binary, lhs, rhs)?;
        }
        let value = rhs.assign(selection.width)?;
        self.expect(";")?;
        #[allow(
            clippy::indexing_slicing,
            reason = "expression parsing does not change the binding table"
        )]
        let lanes = &mut self.variables[index].value.lanes;
        for (dest, source) in selection.iter().zip(value.lanes) {
            #[allow(
                clippy::indexing_slicing,
                reason = "the assignment swizzle is bounded by the destination width"
            )]
            let lane = &mut lanes[dest];
            *lane = source;
        }
        Ok(())
    }

    fn expression(&mut self, precedence: u8, depth: usize) -> Result<Expr, Diagnostic> {
        let mut lhs = self.unary(depth)?;
        loop {
            let (p, op) = match self.token.kind {
                Kind::Punct("+") => (1, Binary::Add),
                Kind::Punct("-") => (1, Binary::Sub),
                Kind::Punct("*") => (2, Binary::Mul),
                Kind::Punct("/") => (2, Binary::Div),
                _ => return Ok(lhs),
            };
            if p < precedence {
                return Ok(lhs);
            }
            let token = self.next()?;
            let rhs = self.expression(p + 1, depth)?;
            lhs = self.binary(token, op, lhs, rhs)?;
        }
    }

    fn unary(&mut self, depth: usize) -> Result<Expr, Diagnostic> {
        if depth == MAX_NESTING {
            return Err(self.token.error("expression nesting limit exceeded"));
        }
        if self.token.is("-") || self.token.is("+") {
            let op = self.next()?;
            let mut expr = self.unary(depth + 1)?;
            if op.is("-") {
                match &mut expr.value {
                    Value::Int(value) => *value = value.wrapping_neg(),
                    Value::Float(value) => {
                        value.initialized(expr.pos)?;
                        for operand in value.lanes.iter_mut().flatten() {
                            *operand = operand.negated();
                        }
                    }
                }
            } else if let Value::Float(value) = expr.value {
                value.initialized(expr.pos)?;
            }
            return Ok(expr);
        }
        let mut expr = self.primary(depth)?;
        while self.eat(".")? {
            let token = self.next()?;
            let vector = expr.value.components();
            let selection = Selection::swizzle(token, vector.width)?;
            expr.value = Value::Float(vector.select(selection));
        }
        Ok(expr)
    }

    fn primary(&mut self, depth: usize) -> Result<Expr, Diagnostic> {
        let token = self.next()?;
        let value = match token.kind {
            Kind::Punct("(") => {
                let grouped = self.expression(1, depth + 1)?;
                self.expect(")")?;
                return Ok(grouped);
            }
            Kind::Integer(text) => Value::Int(integer(token, text)?),
            Kind::Float(text) => {
                let value = text
                    .parse::<f32>()
                    .ok()
                    .filter(|value| value.is_finite())
                    .ok_or_else(|| token.error("invalid or out-of-range floating-point literal"))?;
                Value::Float(Components::scalar(Operand::float(value)))
            }
            Kind::Ident(name) => {
                if self.eat("(")? {
                    if let Some(width) = width(token) {
                        return self.constructor(token, width, depth + 1);
                    }
                    return Err(
                        token.error(format!("unsupported function or constructor `{name}`"))
                    );
                }
                if keyword(name) {
                    return Err(token.error(format!("unsupported expression `{name}`")));
                }
                let (_, binding) = self.binding(token, name)?;
                return Ok(Expr {
                    value: Value::Float(binding.value),
                    constant: binding.storage == Storage::Const,
                    pos: token.pos,
                });
            }
            _ => return Err(token.error("expected an expression")),
        };
        Ok(Expr {
            value,
            constant: true,
            pos: token.pos,
        })
    }

    fn constructor(
        &mut self,
        token: Token<'a>,
        width: usize,
        depth: usize,
    ) -> Result<Expr, Diagnostic> {
        let mut result = Components::empty(width);
        let mut constant = true;
        let mut written = 0;
        if self.token.is(")") {
            return Err(token.error("constructor needs an argument"));
        }
        loop {
            let expr = self.expression(1, depth)?;
            let components = expr.value.components();
            constant &= expr.constant;
            if written == width {
                return Err(Diagnostic::at(expr.pos, "too many constructor arguments"));
            }
            let remaining = result.lanes.iter_mut().take(width).skip(written);
            if written == 0 && components.width == 1 && self.token.is(")") {
                let value = components.read(0, expr.pos)?;
                for lane in remaining {
                    *lane = Some(value);
                }
                written = width;
            } else {
                let sources = components.lanes.into_iter().take(components.width);
                for (lane, source) in remaining.zip(sources) {
                    *lane = Some(read_lane(source, expr.pos)?);
                    written += 1;
                }
            }
            if !self.eat(",")? {
                break;
            }
        }
        self.expect(")")?;
        if written != width {
            return Err(token.error("too few components for this constructor"));
        }
        Ok(Expr {
            value: Value::Float(result),
            constant,
            pos: token.pos,
        })
    }

    fn binary(
        &mut self,
        token: Token<'a>,
        op: Binary,
        lhs: Expr,
        rhs: Expr,
    ) -> Result<Expr, Diagnostic> {
        let constant = lhs.constant && rhs.constant;
        let value = if let (Value::Int(a), Value::Int(b)) = (lhs.value, rhs.value) {
            let value = match op {
                Binary::Add => a.wrapping_add(b),
                Binary::Sub => a.wrapping_sub(b),
                Binary::Mul => a.wrapping_mul(b),
                Binary::Div if b != 0 => a.wrapping_div(b),
                Binary::Div => return Err(token.error("integer constant division by zero")),
            };
            Value::Int(value)
        } else {
            let a = lhs.value.components();
            let b = rhs.value.components();
            if a.width != b.width && a.width != 1 && b.width != 1 {
                return Err(
                    token.error("arithmetic needs vectors of the same width or a scalar operand")
                );
            }
            let mut result = Components::empty(a.width.max(b.width));
            for (i, lane) in result.lanes.iter_mut().take(result.width).enumerate() {
                let left = a.read(if a.width == 1 { 0 } else { i }, lhs.pos)?;
                let right = b.read(if b.width == 1 { 0 } else { i }, rhs.pos)?;
                let value = match (left, right) {
                    (Operand::Immediate(x), Operand::Immediate(y)) => {
                        let (x, y) = (f32::from_bits(x), f32::from_bits(y));
                        #[allow(
                            clippy::float_arithmetic,
                            reason = "fold GLSL float constants at f32 precision"
                        )]
                        let folded = match op {
                            Binary::Add => x + y,
                            Binary::Sub => x - y,
                            Binary::Mul => x * y,
                            Binary::Div => x / y,
                        };
                        Operand::float(folded)
                    }
                    _ => {
                        let id = self.nodes.len();
                        self.nodes.push(Node {
                            op,
                            lhs: left,
                            rhs: right,
                            pos: token.pos,
                        });
                        Operand::Temp(id, false)
                    }
                };
                *lane = Some(value);
            }
            Value::Float(result)
        };
        Ok(Expr {
            value,
            constant,
            pos: token.pos,
        })
    }
}

pub(super) fn compile(stage: ShaderStage, src: &str) -> Result<Compiled, Diagnostic> {
    let mut lex = Lexer::new(src);
    let initial = lex.next()?;
    let output_name = if stage == ShaderStage::Vertex {
        "gl_Position"
    } else {
        "gl_FragColor"
    };
    let mut p = Parser {
        lex,
        token: initial,
        stage,
        variables: vec![Binding {
            name: output_name,
            value: Components::empty(4),
            storage: Storage::Variable,
        }],
        attributes: [None; 2],
        varying: None,
        nodes: Vec::new(),
    };
    p.version()?;
    let mut end_main = None;
    while !matches!(p.token.kind, Kind::End) {
        if p.token.is("void") {
            p.next()?;
            let main = p.expect("main")?;
            if end_main.is_some() {
                return Err(main.error("duplicate definition of main"));
            }
            p.expect("(")?;
            p.eat("void")?;
            p.expect(")")?;
            end_main = Some(p.block(0)?);
        } else if matches!(p.token.kind, Kind::Ident("attribute" | "varying" | "const"))
            || width(p.token).is_some()
        {
            p.declaration(None)?;
        } else {
            return Err(p.token.error("unsupported global declaration; expected an attribute, varying, variable or `void main()`"));
        }
    }
    let end = end_main.ok_or_else(|| p.token.error("missing `void main()` definition"))?;
    let Some([Some(x), Some(y), Some(z), Some(w)]) =
        p.variables.first().map(|binding| binding.value.lanes)
    else {
        return Err(end.error(format!(
            "shader must write all four components of `{output_name}`"
        )));
    };
    #[allow(
        clippy::indexing_slicing,
        reason = "varyings are global bindings and are never truncated"
    )]
    let varying = p.varying.map(|i| &p.variables[i]);
    let vertex_varying = varying
        .filter(|_| stage == ShaderStage::Vertex)
        .map_or([None; 4], |binding| binding.value.lanes);
    let kernel = eu::lower(stage, &p.nodes, [x, y, z, w], vertex_varying)?;
    #[allow(
        clippy::indexing_slicing,
        reason = "input and output attribute arrays have the same length"
    )]
    let attributes = core::array::from_fn(|slot| {
        p.attributes[slot]
            .filter(|_| kernel.attributes & (1 << slot) != 0)
            .map(String::from)
    });
    Ok(Compiled {
        stage,
        words: kernel.words,
        attributes,
        varying: varying.map(|binding| String::from(binding.name)),
        varying_mask: kernel.varying_mask,
    })
}
