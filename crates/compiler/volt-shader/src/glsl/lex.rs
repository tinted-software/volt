use super::{Diagnostic, Position};

#[derive(Clone, Copy)]
pub(super) enum Kind<'a> {
    Ident(&'a str),
    Integer(&'a str),
    Float(&'a str),
    Punct(&'a str),
    End,
}

#[derive(Clone, Copy)]
pub(super) struct Token<'a> {
    pub kind: Kind<'a>,
    pub pos: Position,
}

impl Token<'_> {
    pub fn is(self, spelling: &str) -> bool {
        matches!(self.kind, Kind::Ident(text) | Kind::Punct(text) if text == spelling)
    }

    pub fn error(self, message: impl Into<alloc::string::String>) -> Diagnostic {
        Diagnostic::at(self.pos, message)
    }
}

pub(super) struct Lexer<'a> {
    src: &'a str,
    offset: usize,
    pos: Position,
}

fn ident_start(byte: u8) -> bool {
    byte.is_ascii_alphabetic() || byte == b'_'
}

impl<'a> Lexer<'a> {
    /// Saves the read position so another region can be lexed and then resumed.
    pub fn state(&self) -> (usize, Position) {
        (self.offset, self.pos)
    }

    pub fn resume(&mut self, (offset, pos): (usize, Position)) {
        self.offset = offset;
        self.pos = pos;
    }

    pub fn new(src: &'a str) -> Self {
        Self {
            src,
            offset: 0,
            pos: Position { line: 1, column: 1 },
        }
    }

    fn byte(&self, ahead: usize) -> Option<u8> {
        self.src.as_bytes().get(self.offset + ahead).copied()
    }

    fn advance(&mut self, bytes: usize) {
        self.offset += bytes;
        self.pos.column += bytes;
    }

    fn newline(&mut self, first: u8) {
        self.offset += if matches!(
            (first, self.byte(1)),
            (b'\r', Some(b'\n')) | (b'\n', Some(b'\r'))
        ) {
            2
        } else {
            1
        };
        self.pos.line += 1;
        self.pos.column = 1;
    }

    fn trivia(&mut self) -> Result<(), Diagnostic> {
        loop {
            match (self.byte(0), self.byte(1)) {
                (Some(b' ' | b'\t' | 0x0b | 0x0c), _) => self.advance(1),
                (Some(n @ (b'\r' | b'\n')), _) => self.newline(n),
                (Some(b'/'), Some(b'/')) => {
                    self.advance(2);
                    while matches!(self.byte(0), Some(b) if !matches!(b, b'\r' | b'\n')) {
                        self.advance(1);
                    }
                }
                (Some(b'/'), Some(b'*')) => {
                    let start = self.pos;
                    self.advance(2);
                    loop {
                        match (self.byte(0), self.byte(1)) {
                            (Some(b'*'), Some(b'/')) => {
                                self.advance(2);
                                break;
                            }
                            (Some(n @ (b'\r' | b'\n')), _) => self.newline(n),
                            (Some(_), _) => self.advance(1),
                            (None, _) => {
                                return Err(Diagnostic::at(start, "unterminated block comment"));
                            }
                        }
                    }
                }
                _ => return Ok(()),
            }
        }
    }

    fn take_while(&mut self, accept: impl Fn(u8) -> bool) {
        while self.byte(0).is_some_and(&accept) {
            self.advance(1);
        }
    }

    fn number(&mut self, start: usize, pos: Position) -> Result<Kind<'a>, Diagnostic> {
        let mut float = false;
        if matches!(
            (self.byte(0), self.byte(1)),
            (Some(b'0'), Some(b'x' | b'X'))
        ) {
            self.advance(2);
            let digits = self.offset;
            self.take_while(|b| b.is_ascii_hexdigit());
            if self.offset == digits {
                return Err(Diagnostic::at(
                    pos,
                    "expected digits in hexadecimal literal",
                ));
            }
        } else {
            self.take_while(|b| b.is_ascii_digit());
            if self.byte(0) == Some(b'.') {
                float = true;
                self.advance(1);
                self.take_while(|b| b.is_ascii_digit());
            }
            if matches!(self.byte(0), Some(b'e' | b'E')) {
                float = true;
                self.advance(1);
                if matches!(self.byte(0), Some(b'+' | b'-')) {
                    self.advance(1);
                }
                let digits = self.offset;
                self.take_while(|b| b.is_ascii_digit());
                if self.offset == digits {
                    return Err(Diagnostic::at(
                        pos,
                        "expected digits in floating-point exponent",
                    ));
                }
            }
        }
        let text = &self.src[start..self.offset];
        if float && matches!(self.byte(0), Some(b'f' | b'F')) {
            self.advance(1);
        }
        if self.byte(0).is_some_and(ident_start) {
            return Err(Diagnostic::at(pos, "invalid numeric literal suffix"));
        }
        Ok(if float {
            Kind::Float(text)
        } else {
            Kind::Integer(text)
        })
    }

    pub fn next(&mut self) -> Result<Token<'a>, Diagnostic> {
        self.trivia()?;
        let pos = self.pos;
        let start = self.offset;
        let kind = match (self.byte(0), self.byte(1)) {
            (None, _) => Kind::End,
            (Some(b), _) if ident_start(b) => {
                self.take_while(|b| ident_start(b) || b.is_ascii_digit());
                Kind::Ident(&self.src[start..self.offset])
            }
            (Some(b'0'..=b'9'), _) | (Some(b'.'), Some(b'0'..=b'9')) => self.number(start, pos)?,
            (
                Some(
                    b';' | b',' | b'.' | b'(' | b')' | b'{' | b'}' | b'[' | b']' | b'?' | b':'
                    | b'#' | b'~',
                ),
                _,
            ) => {
                self.advance(1);
                Kind::Punct(&self.src[start..self.offset])
            }
            (
                Some(
                    b @ (b'+' | b'-' | b'*' | b'/' | b'%' | b'=' | b'!' | b'<' | b'>' | b'&' | b'^'
                    | b'|'),
                ),
                next,
            ) => {
                if b == b'='
                    || b == b'!'
                    || next != Some(b)
                    || !matches!(b, b'+' | b'-' | b'<' | b'>' | b'&' | b'^' | b'|')
                {
                    self.advance(if next == Some(b'=') { 2 } else { 1 });
                } else {
                    self.advance(if matches!(b, b'<' | b'>') && self.byte(2) == Some(b'=') {
                        3
                    } else {
                        2
                    });
                }
                Kind::Punct(&self.src[start..self.offset])
            }
            _ => return Err(Diagnostic::at(pos, "invalid character in GLSL source")),
        };
        Ok(Token { kind, pos })
    }
}
