//! The GLSL 1.10/1.20 preprocessor: comments, directives, macros, and conditional groups.
//!
//! Output preserves line structure by replacing directive and inactive lines with
//! empty lines and separating macro expansions with spaces, so diagnostics still
//! point at the original source line. Line continuations are not supported, as in
//! GLSL 1.10.

use alloc::{
    collections::BTreeMap,
    format,
    string::{String, ToString},
    vec,
    vec::Vec,
};

use super::{Diagnostic, Position};

const MAX_EXPANSIONS: usize = 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
struct Token {
    text: String,
    /// Byte offset in the cleaned line; used to require `name(` adjacency in definitions.
    start: usize,
}

impl Token {
    fn is(&self, spelling: &str) -> bool {
        self.text == spelling
    }

    fn ident(&self) -> Option<&str> {
        let mut bytes = self.text.bytes();
        let first = bytes.next()?;
        if (first.is_ascii_alphabetic() || first == b'_')
            && bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
        {
            Some(&self.text)
        } else {
            None
        }
    }
}

#[derive(Clone, Debug)]
struct Macro {
    /// `None` for object-like macros; `Some` for function-like macros.
    parameters: Option<Vec<String>>,
    body: Vec<Token>,
}

struct Group {
    /// Whether the enclosing group is active.
    parent: bool,
    /// Whether any branch of this group has been selected.
    taken: bool,
    /// Whether this group's `#else` has already been seen.
    else_seen: bool,
}

struct Preprocessor<'a> {
    src: &'a str,
    macros: BTreeMap<String, Macro>,
    version: u32,
    version_seen: bool,
    content_seen: bool,
    expansions: usize,
}

pub(super) fn preprocess(src: &str) -> Result<(String, u32), Diagnostic> {
    Preprocessor {
        src,
        macros: BTreeMap::new(),
        version: 110,
        version_seen: false,
        content_seen: false,
        expansions: 0,
    }
    .run()
}

/// Replaces comments with spaces while tracking block comments across lines.
fn strip_comments(line: &str, in_block: &mut bool) -> String {
    let mut out = String::with_capacity(line.len());
    let mut rest = line;
    loop {
        if *in_block {
            match rest.find("*/") {
                Some(end) => {
                    rest = &rest[end + 2..];
                    *in_block = false;
                    out.push(' ');
                }
                None => return out,
            }
            continue;
        }
        let block = rest.find("/*");
        let single = rest.find("//");
        match (block, single) {
            (Some(b), Some(s)) if s < b => {
                out.push_str(&rest[..s]);
                return out;
            }
            (Some(b), _) => {
                out.push_str(&rest[..b]);
                out.push(' ');
                rest = &rest[b + 2..];
                *in_block = true;
            }
            (None, Some(s)) => {
                out.push_str(&rest[..s]);
                return out;
            }
            (None, None) => {
                out.push_str(rest);
                return out;
            }
        }
    }
}

const PUNCTUATORS: [&str; 37] = [
    "<<=", ">>=", "...", "++", "--", "<<", ">>", "<=", ">=", "==", "!=", "&&", "||", "^^", "+=",
    "-=", "*=", "/=", "%=", "&=", "|=", "^=", "##", "(", ")", "[", "]", "{", "}", ".", ",", ";",
    ":", "?", "+", "-", "*",
];

fn tokenize(line: &str) -> Vec<Token> {
    let mut tokens = Vec::new();
    let mut offset = 0;
    let bytes = line.as_bytes();
    while let Some(&first) = bytes.get(offset) {
        let rest = &line[offset..];
        if first.is_ascii_whitespace() {
            offset += 1;
            continue;
        }
        let start = offset;
        if first.is_ascii_alphabetic() || first == b'_' {
            let len = rest
                .bytes()
                .take_while(|b| b.is_ascii_alphanumeric() || *b == b'_')
                .count();
            offset += len;
        } else if first.is_ascii_digit()
            || (first == b'.' && rest.as_bytes().get(1).is_some_and(u8::is_ascii_digit))
        {
            // Keep `1e-5` together: the GLSL lexer would reject `1e` on its own.
            let bytes = rest.as_bytes();
            let mut len = 0;
            while let Some(&byte) = bytes.get(len) {
                let exponent_sign = matches!(byte, b'+' | b'-')
                    && matches!(bytes.get(len.wrapping_sub(1)), Some(b'e' | b'E'));
                if !(byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_') || exponent_sign) {
                    break;
                }
                len += 1;
            }
            offset += len;
        } else if let Some(punct) = PUNCTUATORS
            .iter()
            .chain(["=", "!", "<", ">", "&", "|", "^", "~", "#", "/", "%"].iter())
            .find(|p| rest.starts_with(**p))
        {
            offset += punct.len();
        } else {
            // Unknown characters are passed through for the GLSL lexer to reject.
            offset += rest.chars().next().map_or(1, char::len_utf8);
        }
        tokens.push(Token {
            text: line[start..offset].to_string(),
            start,
        });
    }
    tokens
}

impl Preprocessor<'_> {
    fn run(&mut self) -> Result<(String, u32), Diagnostic> {
        let mut output = String::new();
        let mut active = true;
        let mut groups: Vec<Group> = Vec::new();
        let mut in_block = false;
        for (index, raw) in self.src.split_terminator('\n').enumerate() {
            let line_number = index + 1;
            let raw = raw.strip_suffix('\r').unwrap_or(raw);
            let cleaned = strip_comments(raw, &mut in_block);
            let tokens = tokenize(&cleaned);
            let position = Position {
                line: line_number,
                column: 1,
            };
            if tokens.first().is_some_and(|token| token.is("#")) {
                let name = tokens.get(1..).unwrap_or_default();
                self.directive(name, &mut groups, &mut active, position)?;
                output.push('\n');
            } else if tokens.is_empty() {
                output.push('\n');
            } else if active {
                self.content_seen = true;
                let mut expanded = Vec::new();
                let mut disabled = Vec::new();
                self.expand(&tokens, &mut expanded, &mut disabled, line_number, position)?;
                let mut first = true;
                for token in expanded {
                    if !first {
                        output.push(' ');
                    }
                    first = false;
                    output.push_str(&token.text);
                }
                output.push('\n');
            } else {
                output.push('\n');
            }
        }
        if !groups.is_empty() {
            return Err(Diagnostic::at(
                Position {
                    line: self.src.lines().count().max(1),
                    column: 1,
                },
                "unterminated preprocessor conditional",
            ));
        }
        if in_block {
            return Err(Diagnostic::at(
                Position {
                    line: self.src.lines().count().max(1),
                    column: 1,
                },
                "unterminated block comment",
            ));
        }
        Ok((output, self.version))
    }

    fn directive(
        &mut self,
        tokens: &[Token],
        groups: &mut Vec<Group>,
        active: &mut bool,
        position: Position,
    ) -> Result<(), Diagnostic> {
        let Some(name) = tokens.first().and_then(Token::ident) else {
            // A null directive (`#` alone) is allowed.
            return if tokens.is_empty() {
                Ok(())
            } else {
                Err(Diagnostic::at(
                    position,
                    "expected a preprocessor directive name",
                ))
            };
        };
        let arguments = tokens.get(1..).unwrap_or_default();
        match name {
            "version" => {
                if self.version_seen {
                    return Err(Diagnostic::at(position, "duplicate `#version` directive"));
                }
                if self.content_seen || !self.macros.is_empty() {
                    return Err(Diagnostic::at(
                        position,
                        "`#version` must occur before anything else",
                    ));
                }
                let [Token { text, .. }] = arguments else {
                    return Err(Diagnostic::at(
                        position,
                        "expected `#version 110` or `#version 120`",
                    ));
                };
                self.version = match text.as_str() {
                    "110" => 110,
                    "120" => 120,
                    _ => {
                        return Err(Diagnostic::at(
                            position,
                            "unsupported GLSL version; expected 110 or 120",
                        ));
                    }
                };
                self.version_seen = true;
                self.content_seen = true;
            }
            "define" if *active => self.define(arguments, position)?,
            "undef" if *active => match arguments {
                [Token { text, .. }] if !text.is_empty() => {
                    self.macros.remove(text);
                }
                _ => return Err(Diagnostic::at(position, "`#undef` needs a macro name")),
            },
            "ifdef" | "ifndef" if *active => {
                let condition = defined(arguments, position)?;
                let condition = if name == "ifdef" {
                    condition
                } else {
                    !condition
                };
                let parent = *active;
                *active = parent && condition;
                groups.push(Group {
                    parent,
                    taken: condition,
                    else_seen: false,
                });
            }
            "if" if *active => {
                let condition = self.condition(arguments, position)?;
                let parent = *active;
                *active = parent && condition;
                groups.push(Group {
                    parent,
                    taken: condition,
                    else_seen: false,
                });
            }
            "elif" | "else" | "endif" => {
                let Some(group) = groups.last_mut() else {
                    return Err(Diagnostic::at(position, format!("`#{name}` without `#if`")));
                };
                match name {
                    "endif" => {
                        let Some(group) = groups.pop() else {
                            return Err(Diagnostic::at(position, "`#endif` without `#if`"));
                        };
                        *active = group.parent;
                    }
                    "else" | "elif" if group.else_seen => {
                        return Err(Diagnostic::at(position, format!("`#{name}` after `#else`")));
                    }
                    _ => {
                        if group.taken {
                            *active = false;
                        } else if name == "else" {
                            *active = group.parent;
                            group.taken = true;
                            group.else_seen = true;
                        } else {
                            let condition = self.condition(arguments, position)?;
                            *active = group.parent && condition;
                            group.taken = condition;
                        }
                    }
                }
            }
            "error" if *active => {
                let message: Vec<&str> =
                    arguments.iter().map(|token| token.text.as_str()).collect();
                return Err(Diagnostic::at(
                    position,
                    format!("#error {}", message.join(" ")),
                ));
            }
            "extension" if *active => {
                // No optional extensions are supported, so `require` of any
                // extension must fail while `enable`, `warn` and `disable` do not.
                let behavior = arguments
                    .iter()
                    .position(|token| token.is(":"))
                    .and_then(|colon| arguments.get(colon + 1))
                    .map(|token| token.text.as_str());
                if behavior == Some("require") {
                    let extension = arguments
                        .first()
                        .map(|token| token.text.as_str())
                        .unwrap_or_default();
                    return Err(Diagnostic::at(
                        position,
                        format!("extension `{extension}` is not supported"),
                    ));
                }
                if !matches!(behavior, Some("enable" | "warn" | "disable")) {
                    return Err(Diagnostic::at(position, "invalid `#extension` directive"));
                }
            }
            // `#pragma` and `#line`: accepted but not implemented yet.
            "pragma" | "line" if *active => {}
            // Directives in inactive groups are skipped, including malformed ones.
            _ if !*active => {}
            _ => {
                return Err(Diagnostic::at(
                    position,
                    format!("unsupported directive `#{name}`"),
                ));
            }
        }
        Ok(())
    }

    fn define(&mut self, tokens: &[Token], position: Position) -> Result<(), Diagnostic> {
        let Some((name, rest)) = tokens
            .split_first()
            .and_then(|(name, rest)| name.ident().map(|name| (name.to_string(), rest)))
        else {
            return Err(Diagnostic::at(position, "`#define` needs a macro name"));
        };
        if name.starts_with("GL_") || name.starts_with("__") || name == "defined" {
            return Err(Diagnostic::at(
                position,
                format!("invalid macro name `{name}`"),
            ));
        }
        let mut parameters = None;
        let mut body = rest;
        if let Some(((open, after), name_token)) = rest.split_first().zip(tokens.first()) {
            let adjacent = open.is("(") && open.start == name_token.start + name_token.text.len();
            if adjacent {
                let mut names = Vec::new();
                let mut closed = false;
                for (index, token) in after.iter().enumerate() {
                    match token.text.as_str() {
                        ")" => {
                            body = after.get(index + 1..).unwrap_or_default();
                            closed = true;
                            break;
                        }
                        "," => {}
                        _ => match token.ident() {
                            Some(param) => names.push(param.to_string()),
                            None => {
                                return Err(Diagnostic::at(
                                    position,
                                    "expected a macro parameter name",
                                ));
                            }
                        },
                    }
                }
                if !closed {
                    return Err(Diagnostic::at(
                        position,
                        "unterminated macro parameter list",
                    ));
                }
                parameters = Some(names);
            }
        }
        let body = body.to_vec();
        if let Some(old) = self.macros.get(&name) {
            let same_parameters = match (&old.parameters, &parameters) {
                (None, None) => true,
                (Some(a), Some(b)) => a == b,
                _ => false,
            };
            if !same_parameters || old.body != body {
                return Err(Diagnostic::at(
                    position,
                    format!("macro `{name}` redefined"),
                ));
            }
        }
        self.macros.insert(name, Macro { parameters, body });
        Ok(())
    }

    fn condition(&mut self, tokens: &[Token], position: Position) -> Result<bool, Diagnostic> {
        // `defined NAME` and `defined(NAME)` are resolved before macro expansion.
        let mut resolved = Vec::new();
        let mut iter = tokens.iter();
        while let Some(token) = iter.next() {
            if !token.is("defined") {
                resolved.push(token.clone());
                continue;
            }
            let mut name = iter.next().cloned();
            let mut close = None;
            if name.as_ref().is_some_and(|token| token.is("(")) {
                name = iter.next().cloned();
                close = iter.next().cloned();
            }
            let Some(name) = name.and_then(|token| token.ident().map(str::to_string)) else {
                return Err(Diagnostic::at(
                    position,
                    "expected a macro name after `defined`",
                ));
            };
            if let Some(close) = close
                && !close.is(")")
            {
                return Err(Diagnostic::at(position, "expected `)` after `defined(`"));
            }
            let defined = self.macros.contains_key(&name)
                || matches!(name.as_str(), "__VERSION__" | "__LINE__" | "__FILE__");
            resolved.push(Token {
                text: u8::from(defined).to_string(),
                start: 0,
            });
        }
        let mut expanded = Vec::new();
        let mut disabled = Vec::new();
        self.expand(
            &resolved,
            &mut expanded,
            &mut disabled,
            position.line,
            position,
        )?;
        evaluate(&expanded, position)
    }

    fn expand(
        &mut self,
        tokens: &[Token],
        out: &mut Vec<Token>,
        disabled: &mut Vec<String>,
        line: usize,
        position: Position,
    ) -> Result<(), Diagnostic> {
        let mut index = 0;
        while let Some(token) = tokens.get(index) {
            index += 1;
            let Some(name) = token.ident() else {
                out.push(token.clone());
                continue;
            };
            if name == "__LINE__" {
                out.push(Token {
                    text: line.to_string(),
                    start: 0,
                });
                continue;
            }
            if name == "__VERSION__" {
                out.push(Token {
                    text: self.version.to_string(),
                    start: 0,
                });
                continue;
            }
            if name == "__FILE__" {
                out.push(Token {
                    text: "0".to_string(),
                    start: 0,
                });
                continue;
            }
            let Some(definition) = self.macros.get(name).cloned() else {
                out.push(token.clone());
                continue;
            };
            if disabled.iter().any(|active| active == name) {
                out.push(token.clone());
                continue;
            }
            self.expansions += 1;
            if self.expansions > MAX_EXPANSIONS {
                return Err(Diagnostic::at(position, "macro expansion limit exceeded"));
            }
            let name = name.to_string();
            let substituted = match definition.parameters {
                None => definition.body,
                Some(parameters) => {
                    let Some(open) = tokens.get(index).filter(|token| token.is("(")) else {
                        // A function-like macro name without `(` is left alone.
                        out.push(token.clone());
                        continue;
                    };
                    let _ = open;
                    index += 1;
                    let mut arguments: Vec<Vec<Token>> = vec![Vec::new()];
                    let mut depth = 0usize;
                    let mut closed = false;
                    while let Some(argument) = tokens.get(index) {
                        index += 1;
                        match argument.text.as_str() {
                            "(" => depth += 1,
                            ")" if depth == 0 => {
                                closed = true;
                                break;
                            }
                            ")" => depth -= 1,
                            "," if depth == 0 => {
                                arguments.push(Vec::new());
                                continue;
                            }
                            _ => {}
                        }
                        let Some(current) = arguments.last_mut() else {
                            return Err(Diagnostic::at(position, "missing macro argument"));
                        };
                        current.push(argument.clone());
                    }
                    if !closed {
                        return Err(Diagnostic::at(
                            position,
                            format!("unterminated invocation of `{name}`"),
                        ));
                    }
                    if parameters.is_empty()
                        && arguments.first().is_some_and(Vec::is_empty)
                        && arguments.len() == 1
                    {
                        arguments.clear();
                    }
                    if arguments.len() != parameters.len() {
                        return Err(Diagnostic::at(
                            position,
                            format!("macro `{name}` expects {} arguments", parameters.len()),
                        ));
                    }
                    let mut expanded_arguments = Vec::with_capacity(arguments.len());
                    for argument in &arguments {
                        let mut expanded = Vec::new();
                        self.expand(argument, &mut expanded, disabled, line, position)?;
                        expanded_arguments.push(expanded);
                    }
                    let mut body = Vec::new();
                    let mut parts = definition.body.iter();
                    while let Some(part) = parts.next() {
                        if part.is("#") {
                            let Some(parameter) = parts.next().and_then(Token::ident) else {
                                return Err(Diagnostic::at(
                                    position,
                                    "`#` must precede a macro parameter",
                                ));
                            };
                            let Some(slot) = parameters.iter().position(|p| p == parameter) else {
                                return Err(Diagnostic::at(
                                    position,
                                    "`#` must precede a macro parameter",
                                ));
                            };
                            let text: Vec<&str> = arguments
                                .get(slot)
                                .into_iter()
                                .flatten()
                                .map(|token| token.text.as_str())
                                .collect();
                            body.push(Token {
                                text: format!("\"{}\"", text.join(" ")),
                                start: 0,
                            });
                            continue;
                        }
                        if let Some(slot) = part
                            .ident()
                            .and_then(|word| parameters.iter().position(|p| p == word))
                        {
                            if let Some(argument) = expanded_arguments.get(slot) {
                                body.extend(argument.iter().cloned());
                            }
                        } else {
                            body.push(part.clone());
                        }
                    }
                    body
                }
            };
            disabled.push(name.clone());
            let result = self.expand(&substituted, out, disabled, line, position);
            disabled.pop();
            result?;
        }
        Ok(())
    }
}

fn defined(tokens: &[Token], position: Position) -> Result<bool, Diagnostic> {
    match tokens {
        [Token { text, .. }] if !text.is_empty() => Ok(false),
        _ => Err(Diagnostic::at(position, "expected a macro name")),
    }
}

/// Evaluates a `#if`/`#elif` expression after macro expansion.
fn evaluate(tokens: &[Token], position: Position) -> Result<bool, Diagnostic> {
    struct Evaluator<'a> {
        tokens: &'a [Token],
        index: usize,
        position: Position,
    }
    impl Evaluator<'_> {
        fn fail<T>(&self, message: &str) -> Result<T, Diagnostic> {
            Err(Diagnostic::at(
                self.position,
                format!("invalid preprocessor expression: {message}"),
            ))
        }
        fn peek(&self) -> Option<&str> {
            self.tokens.get(self.index).map(|token| token.text.as_str())
        }
        fn eat(&mut self, op: &str) -> bool {
            if self.peek() == Some(op) {
                self.index += 1;
                true
            } else {
                false
            }
        }
        fn primary(&mut self) -> Result<i64, Diagnostic> {
            if self.eat("(") {
                let value = self.conditional()?;
                if !self.eat(")") {
                    return self.fail("expected `)`");
                }
                return Ok(value);
            }
            if self.eat("!") {
                return Ok((self.primary()? == 0) as i64);
            }
            if self.eat("~") {
                return Ok(!self.primary()?);
            }
            if self.eat("-") {
                return Ok(self.primary()?.wrapping_neg());
            }
            if self.eat("+") {
                return self.primary();
            }
            let Some(token) = self.peek() else {
                return self.fail("expected a value");
            };
            let token = token.to_string();
            self.index += 1;
            if token.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_') {
                // Undefined identifiers evaluate to zero in a preprocessor condition.
                return Ok(0);
            }
            let digits = token.trim_end_matches(['u', 'U', 'l', 'L']);
            if let Some(hex) = digits
                .strip_prefix("0x")
                .or_else(|| digits.strip_prefix("0X"))
            {
                i64::from_str_radix(hex, 16).or_else(|_| self.fail("invalid hexadecimal literal"))
            } else if digits.len() > 1 && digits.starts_with('0') {
                i64::from_str_radix(&digits[1..], 8).or_else(|_| self.fail("invalid octal literal"))
            } else {
                digits
                    .parse()
                    .or_else(|_| self.fail("invalid integer literal"))
            }
        }
        fn binary(&mut self, min: u8) -> Result<i64, Diagnostic> {
            let mut lhs = self.primary()?;
            loop {
                const OPS: [(&str, u8); 18] = [
                    ("||", 1),
                    ("&&", 2),
                    ("|", 3),
                    ("^", 4),
                    ("&", 5),
                    ("==", 6),
                    ("!=", 6),
                    ("<=", 7),
                    (">=", 7),
                    ("<", 7),
                    (">", 7),
                    ("<<", 8),
                    (">>", 8),
                    ("+", 9),
                    ("-", 9),
                    ("*", 10),
                    ("/", 10),
                    ("%", 10),
                ];
                let Some((op, precedence)) =
                    OPS.into_iter().find(|(op, _)| self.peek() == Some(*op))
                else {
                    return Ok(lhs);
                };
                if precedence < min {
                    return Ok(lhs);
                }
                self.index += 1;
                let rhs = self.binary(precedence + 1)?;
                lhs = match op {
                    "||" => i64::from(lhs != 0 || rhs != 0),
                    "&&" => i64::from(lhs != 0 && rhs != 0),
                    "|" => lhs | rhs,
                    "^" => lhs ^ rhs,
                    "&" => lhs & rhs,
                    "==" => i64::from(lhs == rhs),
                    "!=" => i64::from(lhs != rhs),
                    "<=" => i64::from(lhs <= rhs),
                    ">=" => i64::from(lhs >= rhs),
                    "<" => i64::from(lhs < rhs),
                    ">" => i64::from(lhs > rhs),
                    "<<" => lhs.wrapping_shl(rhs as u32),
                    ">>" => lhs.wrapping_shr(rhs as u32),
                    "+" => lhs.wrapping_add(rhs),
                    "-" => lhs.wrapping_sub(rhs),
                    "*" => lhs.wrapping_mul(rhs),
                    "/" if rhs != 0 => lhs.wrapping_div(rhs),
                    "%" if rhs != 0 => lhs.wrapping_rem(rhs),
                    "/" | "%" => return self.fail("division by zero"),
                    _ => unreachable!(),
                };
            }
        }
        fn conditional(&mut self) -> Result<i64, Diagnostic> {
            let condition = self.binary(1)?;
            if self.eat("?") {
                let then = self.conditional()?;
                if !self.eat(":") {
                    return self.fail("expected `:`");
                }
                let otherwise = self.conditional()?;
                return Ok(if condition != 0 { then } else { otherwise });
            }
            Ok(condition)
        }
        fn all(&mut self) -> Result<i64, Diagnostic> {
            let value = self.conditional()?;
            if self.index != self.tokens.len() {
                return self.fail("trailing tokens");
            }
            Ok(value)
        }
    }
    let mut evaluator = Evaluator {
        tokens,
        index: 0,
        position,
    };
    Ok(evaluator.all()? != 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pp(source: &str) -> Result<(String, u32), Diagnostic> {
        preprocess(source)
    }

    fn error(source: &str) -> Option<String> {
        pp(source).err().map(|error| error.to_string())
    }

    #[test]
    fn expands_object_and_function_macros_without_recursing() -> Result<(), Diagnostic> {
        let (out, version) = pp("#version 120\n\
             #define A 1\n\
             #define B A + A\n\
             #define F(x) (x * 2)\n\
             #define SELF SELF + 1\n\
             B F(B) SELF __VERSION__\n")?;
        assert_eq!(version, 120);
        assert_eq!(out.lines().nth(5), Some("1 + 1 ( 1 + 1 * 2 ) SELF + 1 120"));
        Ok(())
    }

    #[test]
    fn conditional_groups_skip_inactive_branches_and_reject_bad_nesting() -> Result<(), Diagnostic>
    {
        let (out, _) =
            pp("#if 0\n#error ignored\n#elif 2 - 2\n#define X 1\n#else\n#define X 2\n#endif\nX\n")?;
        assert_eq!(out.lines().last(), Some("2"));
        assert!(error("#if 1\n").is_some_and(|error| error.contains("unterminated")));
        assert!(error("#endif\n").is_some_and(|error| error.contains("without `#if`")));
        Ok(())
    }

    #[test]
    fn reports_errors_in_active_lines_only() {
        assert!(pp("#ifdef NOPE\n#error hidden\n#endif\nvoid main(){}\n").is_ok());
        assert!(
            error("#define A 1\n#define A 2\n").is_some_and(|error| error.contains("redefined"))
        );
        assert!(pp("#define A 1\n#define A 1 \n").is_ok());
        assert!(error("#error boom\n").is_some_and(|error| error.contains("boom")));
    }

    #[test]
    fn block_comments_do_not_remove_lines() -> Result<(), Diagnostic> {
        let (out, _) = pp("a /* one\ntwo */ b\n")?;
        assert_eq!(out, "a\nb\n");
        Ok(())
    }
}
