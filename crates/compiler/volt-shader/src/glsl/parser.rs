use alloc::{format, string::String, vec, vec::Vec};

mod flow;

use super::{
    Compiled, Diagnostic, Position, ShaderStage,
    eu::{self, Binary, Compare, Node, Op, Operand},
    lex::{Kind, Lexer, Token},
};

const MAX_NESTING: usize = 64;
const XYZW: [usize; 4] = [0, 1, 2, 3];

#[derive(Clone, Copy)]
struct Components {
    lanes: [Option<Operand>; 4],
    width: usize,
    boolean: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Type {
    width: usize,
    boolean: bool,
}

impl Components {
    fn empty(width: usize) -> Self {
        Self {
            lanes: [None; 4],
            width,
            boolean: false,
        }
    }

    fn scalar(value: Operand) -> Self {
        Self {
            lanes: [Some(value), None, None, None],
            width: 1,
            boolean: false,
        }
    }

    fn typed(ty: Type) -> Self {
        Self {
            boolean: ty.boolean,
            ..Self::empty(ty.width)
        }
    }

    fn ty(self) -> Type {
        Type {
            width: self.width,
            boolean: self.boolean,
        }
    }

    fn boolean(value: Operand) -> Self {
        Self {
            boolean: true,
            ..Self::scalar(value)
        }
    }

    fn select(self, selection: Selection) -> Self {
        let mut result = Self::typed(Type {
            width: selection.width,
            boolean: self.boolean,
        });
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

    fn intersect(&mut self, other: Self) {
        for (current, previous) in self.lanes.iter_mut().zip(other.lanes) {
            if previous.is_none() {
                *current = None;
            }
        }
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
    fn assign(self, ty: Type) -> Result<Components, Diagnostic> {
        let components = self.value.components();
        if components.ty() != ty {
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
    slots: [Option<usize>; 4],
}

#[derive(Clone, Copy)]
struct ReturnState {
    active: usize,
    value: Option<Components>,
}

struct TailLoop {
    exit: usize,
    bottom_test: bool,
    breaks: Option<Vec<Components>>,
    continues: Option<Vec<Components>>,
}

#[derive(Clone, Copy)]
enum Infix {
    Arithmetic(Binary),
    Compare(Compare),
    And,
    Or,
    Xor,
}

type LexState = (usize, Position);

/// A user function body, captured as its first token plus the lexer state after it.
#[derive(Clone, Copy)]
struct Body<'a> {
    first: Token<'a>,
    rest: LexState,
}

/// A defined function. Bodies are inlined at each call site, so recursion is
/// rejected rather than generating Gen9 CALL instructions and a stack.
#[derive(Clone)]
struct Function<'a> {
    name: &'a str,
    /// `None` for `void` functions.
    result: Option<Type>,
    parameters: Vec<(&'a str, Type)>,
    body: Body<'a>,
}

struct Parser<'a> {
    lex: Lexer<'a>,
    token: Token<'a>,
    stage: ShaderStage,
    variables: Vec<Binding<'a>>,
    attributes: [Option<&'a str>; 2],
    varying: Option<usize>,
    varying_written: u8,
    nodes: Vec<Node>,
    functions: Vec<Function<'a>>,
    /// Names of functions being inlined, to reject recursion.
    active: Vec<&'a str>,
    result: Option<Type>,
    return_value: Option<Components>,
    returned: bool,
    return_state: Option<ReturnState>,
    returns: usize,
    flow_depth: usize,
    loops: Vec<Option<TailLoop>>,
    globals: usize,
    locals: usize,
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

fn ty(token: Token<'_>) -> Option<Type> {
    let width = match token.kind {
        // Runtime integers in this subset use the existing float representation.
        Kind::Ident("float" | "int" | "bool") => 1,
        Kind::Ident("vec2") => 2,
        Kind::Ident("vec3") => 3,
        Kind::Ident("vec4") => 4,
        _ => return None,
    };
    Some(Type {
        width,
        boolean: token.is("bool"),
    })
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

    fn binding(&self, token: Token<'a>, name: &str) -> Result<(usize, &Binding<'a>), Diagnostic> {
        self.variables
            .iter()
            .enumerate()
            .rfind(|(i, binding)| (*i < self.globals || *i >= self.locals) && binding.name == name)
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
        let token = self.next()?;
        let ty = ty(token).ok_or_else(|| token.error("expected a supported declaration type"))?;
        let width = ty.width;
        if varying && width != 4 {
            return Err(token.error("Gen9 shader varying must have type vec4"));
        }
        if attribute && ty.boolean {
            return Err(token.error("Gen9 shader attributes must be numeric"));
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

            let mut value = Components::typed(ty);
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
                value = init.assign(ty)?;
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
                slots: [None; 4],
            });
            if !self.eat(",")? {
                self.expect(";")?;
                return Ok(());
            }
        }
    }

    fn block(&mut self, depth: usize) -> Result<Token<'a>, Diagnostic> {
        self.expect("{")?;
        let scope = self.variables.len();
        self.statements(depth, scope)?;
        self.variables.truncate(scope);
        self.next()
    }

    /// Parses one statement. `scope` is the variable-table index at which the
    /// enclosing block began, so declarations inside it are removed on exit.
    fn statement(&mut self, depth: usize, scope: usize) -> Result<(), Diagnostic> {
        if depth >= MAX_NESTING {
            return Err(self.token.error("statement nesting limit exceeded"));
        }
        if self.eat(";")? {
            return Ok(());
        }
        if self.token.is("return") {
            return self.return_statement();
        }
        match self.token.kind {
            Kind::Punct("{") => return self.block(depth + 1).map(|_| ()),
            Kind::Ident("if") => return self.if_statement(depth),
            Kind::Ident("for" | "while" | "do") => return self.loop_statement(depth),
            Kind::Ident("break" | "continue") => return self.loop_jump(),
            Kind::Punct("++" | "--") => {
                self.assignment()?;
                return self.expect(";").map(|_| ());
            }
            _ => (),
        }
        if ty(self.token).is_some()
            || matches!(
                self.token.kind,
                Kind::Ident("const" | "attribute" | "varying")
            )
        {
            return self.declaration(Some(scope));
        }
        if matches!(self.token.kind, Kind::Ident(name) if !keyword(name)) {
            let saved = self.lex.state();
            let name_token = self.next()?;
            if self.token.is("(") {
                let Kind::Ident(name) = name_token.kind else {
                    unreachable!("checked above")
                };
                self.call_statement(name_token, name)?;
                return Ok(());
            }
            // Only assignments can start with an identifier otherwise.
            self.lex.resume(saved);
            self.token = name_token;
            self.assignment()?;
            return self.expect(";").map(|_| ());
        }
        if matches!(self.token.kind, Kind::End) {
            return Err(self.token.error("expected `}` to end the block"));
        }
        Err(self
            .token
            .error("unsupported statement; expected a declaration, assignment or block"))
    }

    fn skip_to_block_end(&mut self) -> Result<(), Diagnostic> {
        let mut depth = 1usize;
        while depth > 0 {
            match self.token.kind {
                Kind::Punct("{") => depth += 1,
                Kind::Punct("}") => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                Kind::End => return Err(self.token.error("expected `}` to end the block")),
                _ => {}
            }
            self.next()?;
        }
        Ok(())
    }

    fn return_statement(&mut self) -> Result<(), Diagnostic> {
        let token = self.next()?;
        let value = match self.result {
            Some(ty) => {
                if self.token.is(";") {
                    return Err(token.error("a non-void function must return a value"));
                }
                Some(self.expression(1, 0)?.assign(ty)?)
            }
            None if !self.token.is(";") => {
                return Err(token.error("a void function cannot return a value"));
            }
            None => None,
        };
        self.expect(";")?;
        if let Some(state) = self
            .return_state
            .filter(|_| self.flow_depth != 0 || self.returns != 0)
        {
            if let (Some(target), Some(value)) = (state.value, value) {
                for (dst, src) in target
                    .lanes
                    .into_iter()
                    .flatten()
                    .zip(value.lanes.into_iter().flatten())
                {
                    let Operand::Temp(id, false) = dst else {
                        unreachable!("return components use mutable slots");
                    };
                    self.emit(Op::Store(id, src), token.pos);
                }
            }
            self.emit(Op::Store(state.active, Operand::ZERO), token.pos);
            self.returns += 1;
        } else {
            self.return_value = value;
        }
        self.returned = true;
        Ok(())
    }

    /// Parses a call as a statement; the function must return `void`.
    fn call_statement(&mut self, name_token: Token<'a>, name: &str) -> Result<(), Diagnostic> {
        // `invoke` takes over after the opening parenthesis.
        self.expect("(")?;
        let (result, _) = self.invoke(name_token, name, 1)?;
        if result.is_some() {
            return Err(name_token.error(format!(
                "result of `{name}` must be used; only void functions can be called as statements"
            )));
        }
        Ok(())
    }

    /// Parses arguments and inlines a call. Returns the result width and value.
    fn invoke(
        &mut self,
        name_token: Token<'a>,
        name: &str,
        depth: usize,
    ) -> Result<(Option<Type>, Option<Components>), Diagnostic> {
        if depth == MAX_NESTING || self.active.len() == MAX_NESTING {
            return Err(name_token.error("function nesting limit exceeded"));
        }
        let Some(function) = self
            .functions
            .iter()
            .rev()
            .find(|function| function.name == name)
            .cloned()
        else {
            return Err(name_token.error(format!("unsupported function or constructor `{name}`")));
        };
        if self.active.contains(&function.name) {
            return Err(name_token.error(format!("recursive call to `{name}` is unsupported")));
        }
        let mut arguments = Vec::new();
        if !self.eat(")")? {
            loop {
                let argument = self.expression(1, depth)?;
                let value = argument.value.components().initialized(argument.pos)?;
                arguments.push((value, argument.pos));
                if !self.eat(",")? {
                    break;
                }
            }
            self.expect(")")?;
        }
        if arguments.len() != function.parameters.len() {
            return Err(name_token.error(format!(
                "`{name}` expects {} arguments",
                function.parameters.len()
            )));
        }
        let scope = self.variables.len();
        for ((parameter, ty), (value, pos)) in function.parameters.iter().zip(&arguments) {
            if value.ty() != *ty {
                return Err(Diagnostic::at(*pos, "argument has the wrong type"));
            }
            self.variables.push(Binding {
                name: parameter,
                value: *value,
                storage: Storage::Variable,
                slots: [None; 4],
            });
        }

        let outer_token = self.token;
        let outer_lex = self.lex.state();
        let outer_result = self.result;
        let outer_return = self.return_value.take();
        let outer_returned = core::mem::replace(&mut self.returned, false);
        let outer_flow = core::mem::take(&mut self.flow_depth);
        let outer_loops = core::mem::take(&mut self.loops);
        let outer_locals = core::mem::replace(&mut self.locals, scope);
        let outer_state = self.return_state.take();
        let outer_returns = core::mem::take(&mut self.returns);
        self.result = function.result;
        self.lex.resume(function.body.rest);
        self.token = function.body.first;
        self.active.push(function.name);

        // The captured body starts after its `{`, so parse the statement list
        // directly: a local `return` only exits this function, and locals must
        // not leak into the caller's scope.
        let parsed = self.statements(0, scope);
        let produced = if self.returned && self.returns != 0 {
            self.return_state.and_then(|state| state.value)
        } else {
            self.return_value.take()
        };

        self.active.pop();
        self.variables.truncate(scope);
        self.token = outer_token;
        self.lex.resume(outer_lex);
        self.result = outer_result;
        self.return_value = outer_return;
        self.returned = outer_returned;
        self.flow_depth = outer_flow;
        self.loops = outer_loops;
        self.locals = outer_locals;
        self.return_state = outer_state;
        self.returns = outer_returns;
        parsed?;
        match function.result {
            Some(ty) => {
                let produced = produced.ok_or_else(|| {
                    name_token.error(format!("`{name}` may complete without returning a value"))
                })?;
                Ok((Some(ty), Some(produced)))
            }
            None => Ok((None, None)),
        }
    }

    /// Parses the parameter list of `main`, which must be empty or `(void)`.
    fn main_parameters(
        &mut self,
        name_token: Token<'a>,
        result: Option<Type>,
    ) -> Result<(), Diagnostic> {
        if result.is_some() {
            return Err(name_token.error("main must return void"));
        }
        self.expect("(")?;
        self.eat("void")?;
        self.expect(")")?;
        Ok(())
    }

    /// Parses a user function definition (or prototype) after its name.
    fn function(
        &mut self,
        result: Option<Type>,
        name_token: Token<'a>,
        name: &'a str,
    ) -> Result<(), Diagnostic> {
        if self.functions.iter().any(|function| function.name == name) {
            return Err(name_token.error(format!("duplicate definition of `{name}`")));
        }
        self.expect("(")?;
        let mut parameters = Vec::new();
        if !self.eat(")")? {
            loop {
                if self.token.is("void") {
                    self.next()?;
                    break;
                }
                // `in` is the default parameter qualifier.
                self.eat("in")?;
                let token = self.next()?;
                let ty =
                    ty(token).ok_or_else(|| token.error("expected a supported parameter type"))?;
                let token = self.next()?;
                let Kind::Ident(parameter) = token.kind else {
                    return Err(token.error("expected a parameter name"));
                };
                if parameters
                    .iter()
                    .any(|(existing, _)| *existing == parameter)
                {
                    return Err(token.error(format!("duplicate parameter `{parameter}`")));
                }
                parameters.push((parameter, ty));
                if !self.eat(",")? {
                    break;
                }
            }
            self.expect(")")?;
        }
        if self.eat(";")? {
            // Prototypes add no code.
            return Ok(());
        }
        let open = self.token;
        if !open.is("{") {
            return Err(open.error("expected `{` to begin the function body"));
        }
        self.next()?;
        self.functions.push(Function {
            name,
            result,
            parameters,
            body: Body {
                first: self.token,
                rest: self.lex.state(),
            },
        });
        // The body was captured for inlining; skip it so top-level parsing
        // resumes after its closing brace.
        let mut depth = 1usize;
        while depth > 0 {
            match self.token.kind {
                Kind::Punct("{") => depth += 1,
                Kind::Punct("}") => depth -= 1,
                Kind::End => return Err(self.token.error("expected `}` to end the function")),
                _ => {}
            }
            self.next()?;
        }
        Ok(())
    }

    fn assignment(&mut self) -> Result<(), Diagnostic> {
        let prefix = if self.token.is("++") || self.token.is("--") {
            Some(self.next()?)
        } else {
            None
        };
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
        let slots = binding.slots;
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
        let op = if let Some(prefix) = prefix {
            prefix
        } else {
            self.next()?
        };
        let (binary, unit) = match op.kind {
            Kind::Punct("=") => (None, false),
            Kind::Punct("+=") => (Some(Binary::Add), false),
            Kind::Punct("-=") => (Some(Binary::Sub), false),
            Kind::Punct("*=") => (Some(Binary::Mul), false),
            Kind::Punct("/=") => (Some(Binary::Div), false),
            Kind::Punct("++") => (Some(Binary::Add), true),
            Kind::Punct("--") => (Some(Binary::Sub), true),
            _ => return Err(op.error("expected an assignment operator")),
        };
        let lhs = binary.map(|_| {
            let before = self.snapshot(before, slots, name_token.pos);
            Expr {
                value: Value::Float(before.select(selection)),
                constant: false,
                pos: name_token.pos,
            }
        });
        let mut rhs = if unit {
            Expr {
                value: Value::Int(1),
                constant: true,
                pos: op.pos,
            }
        } else {
            self.expression(1, 0)?
        };
        if let (Some(binary), Some(lhs)) = (binary, lhs) {
            rhs = self.binary(op, binary, lhs, rhs)?;
        }
        let value = rhs.assign(Type {
            width: selection.width,
            boolean: before.boolean,
        })?;
        // The RHS may call a helper that pins globals. Use the current slots.
        #[allow(
            clippy::indexing_slicing,
            reason = "binding and swizzle indices were resolved above"
        )]
        for (dest, source) in selection.iter().zip(value.lanes.into_iter().flatten()) {
            let source = if let Some(id) = self.variables[index].slots[dest] {
                self.emit(Op::Store(id, source), op.pos);
                Operand::Temp(id, false)
            } else {
                source
            };
            self.variables[index].value.lanes[dest] = Some(source);
            if self.varying == Some(index) {
                self.varying_written |= 1 << dest;
            }
        }
        Ok(())
    }

    fn expression(&mut self, precedence: u8, depth: usize) -> Result<Expr, Diagnostic> {
        let mut lhs = self.unary(depth)?;
        loop {
            let (p, op) = match self.token.kind {
                Kind::Punct("||") => (1, Infix::Or),
                Kind::Punct("^^") => (2, Infix::Xor),
                Kind::Punct("&&") => (3, Infix::And),
                Kind::Punct("==") => (4, Infix::Compare(Compare::Eq)),
                Kind::Punct("!=") => (4, Infix::Compare(Compare::Ne)),
                Kind::Punct("<") => (5, Infix::Compare(Compare::Lt)),
                Kind::Punct("<=") => (5, Infix::Compare(Compare::Le)),
                Kind::Punct(">") => (5, Infix::Compare(Compare::Gt)),
                Kind::Punct(">=") => (5, Infix::Compare(Compare::Ge)),
                Kind::Punct("+") => (6, Infix::Arithmetic(Binary::Add)),
                Kind::Punct("-") => (6, Infix::Arithmetic(Binary::Sub)),
                Kind::Punct("*") => (7, Infix::Arithmetic(Binary::Mul)),
                Kind::Punct("/") => (7, Infix::Arithmetic(Binary::Div)),
                _ => return Ok(lhs),
            };
            if p < precedence {
                return Ok(lhs);
            }
            let token = self.next()?;
            lhs = match op {
                Infix::And | Infix::Or => self.short_circuit(token, op, lhs, p + 1, depth)?,
                Infix::Arithmetic(op) => {
                    let rhs = self.expression(p + 1, depth)?;
                    self.binary(token, op, lhs, rhs)?
                }
                Infix::Compare(op) => {
                    let rhs = self.expression(p + 1, depth)?;
                    self.comparison(token, op, lhs, rhs)?
                }
                Infix::Xor => {
                    let rhs = self.expression(p + 1, depth)?;
                    let constant = lhs.constant && rhs.constant;
                    let left = Self::boolean_operand(lhs)?;
                    let right = Self::boolean_operand(rhs)?;
                    self.compare(token, Compare::Ne, left, right, constant)
                }
            };
        }
    }

    fn unary(&mut self, depth: usize) -> Result<Expr, Diagnostic> {
        if depth == MAX_NESTING {
            return Err(self.token.error("expression nesting limit exceeded"));
        }
        if self.token.is("!") {
            let token = self.next()?;
            let expr = self.unary(depth + 1)?;
            let constant = expr.constant;
            let value = Self::boolean_operand(expr)?;
            return Ok(self.compare(token, Compare::Eq, value, Operand::ZERO, constant));
        }
        if self.token.is("-") || self.token.is("+") {
            let op = self.next()?;
            let mut expr = self.unary(depth + 1)?;
            if expr.value.components().boolean {
                return Err(op.error("unary arithmetic requires a numeric operand"));
            }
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
            Kind::Ident("true" | "false") => {
                Value::Float(Components::boolean(Operand::float(if token.is("true") {
                    1.0
                } else {
                    0.0
                })))
            }
            Kind::Ident(name) => {
                if self.eat("(")? {
                    if let Some(ty) = ty(token) {
                        return self.constructor(token, ty, depth + 1);
                    }
                    let (_width, value) = self.invoke(token, name, depth + 1)?;
                    let Some(value) = value else {
                        return Err(token.error(format!("`{name}` returns no value")));
                    };
                    return Ok(Expr {
                        value: Value::Float(value),
                        constant: false,
                        pos: token.pos,
                    });
                }
                if keyword(name) {
                    return Err(token.error(format!("unsupported expression `{name}`")));
                }
                let (_, binding) = self.binding(token, name)?;
                let constant = binding.storage == Storage::Const;
                let value = self.snapshot(binding.value, binding.slots, token.pos);
                return Ok(Expr {
                    value: Value::Float(value),
                    constant,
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
        ty: Type,
        depth: usize,
    ) -> Result<Expr, Diagnostic> {
        let width = ty.width;
        let mut result = Components::typed(ty);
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
        let value = if ty.boolean {
            return Ok(self.compare(
                token,
                Compare::Ne,
                result.read(0, token.pos)?,
                Operand::ZERO,
                constant,
            ));
        } else {
            Value::Float(result)
        };
        Ok(Expr {
            value,
            constant,
            pos: token.pos,
        })
    }

    fn comparison(
        &mut self,
        token: Token<'a>,
        op: Compare,
        lhs: Expr,
        rhs: Expr,
    ) -> Result<Expr, Diagnostic> {
        let (left, right) = (lhs.value.components(), rhs.value.components());
        if left.width != 1
            || right.width != 1
            || left.boolean != right.boolean
            || (left.boolean && !matches!(op, Compare::Eq | Compare::Ne))
        {
            return Err(token.error("comparison needs matching scalar operands"));
        }
        if let (Value::Int(a), Value::Int(b)) = (lhs.value, rhs.value) {
            let value = match op {
                Compare::Eq => a == b,
                Compare::Ne => a != b,
                Compare::Lt => a < b,
                Compare::Le => a <= b,
                Compare::Gt => a > b,
                Compare::Ge => a >= b,
            };
            return Ok(Expr {
                value: Value::Float(Components::boolean(Operand::float(if value {
                    1.0
                } else {
                    0.0
                }))),
                constant: true,
                pos: token.pos,
            });
        }
        Ok(self.compare(
            token,
            op,
            left.read(0, lhs.pos)?,
            right.read(0, rhs.pos)?,
            lhs.constant && rhs.constant,
        ))
    }

    #[allow(clippy::float_cmp, reason = "GLSL comparison uses exact IEEE equality")]
    fn compare(
        &mut self,
        token: Token<'a>,
        op: Compare,
        left: Operand,
        right: Operand,
        constant: bool,
    ) -> Expr {
        let value = if let (Operand::Immediate(a), Operand::Immediate(b)) = (left, right) {
            let (a, b) = (f32::from_bits(a), f32::from_bits(b));
            let truth = match op {
                Compare::Eq => a == b,
                Compare::Ne => a != b,
                Compare::Lt => a < b,
                Compare::Le => a <= b,
                Compare::Gt => a > b,
                Compare::Ge => a >= b,
            };
            Operand::float(if truth { 1.0 } else { 0.0 })
        } else {
            Operand::Temp(self.emit(Op::Compare(op, left, right), token.pos), false)
        };
        Expr {
            value: Value::Float(Components::boolean(value)),
            constant,
            pos: token.pos,
        }
    }

    fn short_circuit(
        &mut self,
        token: Token<'a>,
        op: Infix,
        lhs: Expr,
        precedence: u8,
        depth: usize,
    ) -> Result<Expr, Diagnostic> {
        let pos = token.pos;
        let lhs_constant = lhs.constant;
        let left = Self::boolean_operand(lhs)?;
        let invert = matches!(op, Infix::Or);
        let rhs_start = self.nodes.len();
        let incoming = self.values();
        self.pin_bindings(pos);
        let result = self.emit(Op::Slot(left), pos);
        self.emit(Op::If(left, invert), pos);
        let rhs = self.expression(precedence, depth)?;
        let constant = lhs_constant && rhs.constant;
        let right = Self::boolean_operand(rhs)?;
        let operand = if let (Operand::Immediate(left), Operand::Immediate(right)) = (left, right)
            && constant
        {
            // Restore SSA bindings as well as their values: the constant RHS
            // cannot touch a variable, but entering its region pinned them.
            self.unpin_since(rhs_start, &incoming);
            let lhs = left != 0;
            let rhs = right != 0;
            let truth = if invert { lhs || rhs } else { lhs && rhs };
            Operand::float(if truth { 1.0 } else { 0.0 })
        } else {
            self.emit(Op::Store(result, right), pos);
            self.emit(Op::EndIf, pos);
            self.intersect_values(&incoming);
            Operand::Temp(result, false)
        };
        Ok(Expr {
            value: Value::Float(Components::boolean(operand)),
            constant,
            pos,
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
            if a.boolean || b.boolean {
                return Err(token.error("arithmetic requires numeric operands"));
            }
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
                    _ => Operand::Temp(self.emit(Op::Binary(op, left, right), token.pos), false),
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

fn binding_outputs(binding: &Binding<'_>, mask: u8) -> [Option<Operand>; 4] {
    let mut values = binding.value.lanes;
    for (channel, (value, slot)) in values.iter_mut().zip(binding.slots).enumerate() {
        if mask & (1 << channel) != 0 {
            *value = slot.map(|id| Operand::Temp(id, false)).or(*value);
        }
    }
    values
}

pub(super) fn compile(stage: ShaderStage, src: &str) -> Result<Compiled, Diagnostic> {
    let (src, _version) = super::pp::preprocess(src)?;
    let mut lex = Lexer::new(&src);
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
            slots: [None; 4],
        }],
        attributes: [None; 2],
        varying: None,
        varying_written: 0,
        nodes: Vec::new(),
        functions: Vec::new(),
        active: Vec::new(),
        result: None,
        return_value: None,
        returned: false,
        return_state: None,
        returns: 0,
        flow_depth: 0,
        loops: Vec::new(),
        globals: 1,
        locals: 1,
    };
    let mut end_main = None;
    while !matches!(p.token.kind, Kind::End) {
        let type_token = p.token;
        let result = ty(type_token);
        if type_token.is("void") || result.is_some() {
            // State just after the type, restored if this is a declaration.
            let saved = p.lex.state();
            p.next()?;
            let name_token = p.next()?;
            let Kind::Ident(name) = name_token.kind else {
                return Err(name_token.error("expected a name"));
            };
            if p.token.is("(") {
                if name == "main" {
                    if end_main.is_some() {
                        return Err(name_token.error("duplicate definition of main"));
                    }
                    p.main_parameters(name_token, result)?;
                    p.globals = p.variables.len();
                    p.locals = p.globals;
                    end_main = Some(p.block(0)?);
                } else {
                    p.function(result, name_token, name)?;
                }
            } else {
                // A global variable declaration such as `int x = 1;`.
                p.lex.resume(saved);
                p.token = type_token;
                p.declaration(None)?;
            }
        } else if matches!(p.token.kind, Kind::Ident("attribute" | "varying" | "const")) {
            p.declaration(None)?;
        } else {
            return Err(p.token.error("unsupported global declaration; expected an attribute, varying, variable or `void main()`"));
        }
    }
    end_main.ok_or_else(|| p.token.error("missing `void main()` definition"))?;
    // Writing only some components is legal; unwritten ones are undefined.
    // Supply zero for them so the kernel always has a source register.
    let output = p
        .variables
        .first()
        .map(|binding| binding_outputs(binding, 0xf))
        .unwrap_or([None; 4]);
    let [x, y, z, w] = output.map(|lane| lane.unwrap_or(Operand::ZERO));
    #[allow(
        clippy::indexing_slicing,
        reason = "varyings are global bindings and are never truncated"
    )]
    let varying = p.varying.map(|i| &p.variables[i]);
    let vertex_varying = varying
        .filter(|_| stage == ShaderStage::Vertex)
        .map_or([None; 4], |binding| {
            binding_outputs(binding, p.varying_written)
        });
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
