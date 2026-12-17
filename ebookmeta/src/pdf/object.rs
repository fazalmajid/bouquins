//! PDF object syntax.

#[derive(Debug, Clone, PartialEq)]
pub enum Obj {
    Null,
    Bool(bool),
    Int(i64),
    Real,
    Str(Vec<u8>),
    Name(Vec<u8>),
    Array(Vec<Obj>),
    Dict(Dict),
    Ref(u32),
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Dict(pub Vec<(Vec<u8>, Obj)>);

impl Dict {
    pub fn get(&self, key: &str) -> Option<&Obj> {
        self.0.iter().find(|(k, _)| k == key.as_bytes()).map(|(_, v)| v)
    }

    pub fn int(&self, key: &str) -> Option<i64> {
        self.get(key)?.int()
    }
}

impl Obj {
    pub fn int(&self) -> Option<i64> {
        match self {
            Obj::Int(n) => Some(*n),
            _ => None,
        }
    }

    pub fn is_name(&self, n: &str) -> bool {
        matches!(self, Obj::Name(v) if v == n.as_bytes())
    }
}

const MAX_DEPTH: u32 = 64;

fn is_space(c: u8) -> bool {
    matches!(c, 0 | 9 | 10 | 12 | 13 | 32)
}

fn is_delim(c: u8) -> bool {
    matches!(c, b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%')
}

pub struct Parser<'a> {
    pub buf: &'a [u8],
    pub pos: usize,
}

impl<'a> Parser<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        Parser { buf, pos: 0 }
    }

    fn peek(&self) -> Option<u8> {
        self.buf.get(self.pos).copied()
    }

    fn rest(&self) -> &'a [u8] {
        self.buf.get(self.pos..).unwrap_or(&[])
    }

    pub fn skip_space(&mut self) {
        while let Some(c) = self.peek() {
            if c == b'%' {
                while self.peek().is_some_and(|c| c != b'\n' && c != b'\r') {
                    self.pos += 1;
                }
            } else if is_space(c) {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    /// Consume a run of regular characters.
    fn word(&mut self) -> &'a [u8] {
        self.skip_space();
        let start = self.pos;
        while self.peek().is_some_and(|c| !is_space(c) && !is_delim(c)) {
            self.pos += 1;
        }
        &self.buf[start..self.pos]
    }

    /// Consume `kw` if it is next.
    pub fn keyword(&mut self, kw: &[u8]) -> bool {
        self.skip_space();
        let found = self.rest().starts_with(kw);
        if found {
            self.pos += kw.len();
        }
        found
    }

    /// Consume an unsigned integer, or leave the position unchanged.
    pub fn uint(&mut self) -> Option<u64> {
        let save = self.pos;
        let w = self.word();
        let n = std::str::from_utf8(w).ok().filter(|s| s.bytes().all(|c| c.is_ascii_digit()));
        let n = n.and_then(|s| s.parse().ok());
        if n.is_none() {
            self.pos = save;
        }
        n
    }

    pub fn object(&mut self) -> Option<Obj> {
        self.object_at(0)
    }

    fn object_at(&mut self, depth: u32) -> Option<Obj> {
        if depth > MAX_DEPTH {
            return None;
        }
        self.skip_space();
        match self.peek()? {
            b'/' => {
                self.pos += 1;
                Some(Obj::Name(self.name()))
            }
            b'(' => self.literal().map(Obj::Str),
            b'<' if self.rest().starts_with(b"<<") => {
                self.pos += 2;
                self.dict(depth).map(Obj::Dict)
            }
            b'<' => self.hex().map(Obj::Str),
            b'[' => {
                self.pos += 1;
                let mut v = Vec::new();
                loop {
                    self.skip_space();
                    if self.peek()? == b']' {
                        self.pos += 1;
                        return Some(Obj::Array(v));
                    }
                    v.push(self.object_at(depth + 1)?);
                }
            }
            _ => self.atom(),
        }
    }

    fn atom(&mut self) -> Option<Obj> {
        if let Some(n) = self.uint() {
            let save = self.pos;
            if self.uint().is_some() && self.word() == b"R" {
                return u32::try_from(n).ok().map(Obj::Ref);
            }
            self.pos = save;
            return i64::try_from(n).ok().map(Obj::Int);
        }
        match self.word() {
            b"true" => Some(Obj::Bool(true)),
            b"false" => Some(Obj::Bool(false)),
            b"null" => Some(Obj::Null),
            w => {
                let s = std::str::from_utf8(w).ok()?;
                if let Ok(n) = s.parse() {
                    Some(Obj::Int(n))
                } else {
                    s.parse::<f64>().ok().map(|_| Obj::Real)
                }
            }
        }
    }

    fn name(&mut self) -> Vec<u8> {
        let mut v = Vec::new();
        while let Some(c) = self.peek() {
            if is_space(c) || is_delim(c) {
                break;
            }
            self.pos += 1;
            if c == b'#' {
                if let [h, l, ..] = *self.rest() {
                    if let (Some(h), Some(l)) = ((h as char).to_digit(16), (l as char).to_digit(16)) {
                        v.push((h * 16 + l) as u8);
                        self.pos += 2;
                        continue;
                    }
                }
            }
            v.push(c);
        }
        v
    }

    fn dict(&mut self, depth: u32) -> Option<Dict> {
        let mut d = Dict::default();
        loop {
            self.skip_space();
            if self.rest().starts_with(b">>") {
                self.pos += 2;
                return Some(d);
            }
            if self.peek()? != b'/' {
                // Illegal keys such as "/Universal PDF(...)" leave stray
                // values behind; discard them.
                if matches!(self.peek()?, b'(' | b'<' | b'[') {
                    self.object_at(depth + 1)?;
                } else {
                    self.skip_junk()?;
                }
                continue;
            }
            self.pos += 1;
            let key = self.name();
            self.skip_space();
            // Tolerate a key without a value at the end of the dictionary.
            if self.rest().starts_with(b">>") {
                continue;
            }
            let start = self.pos;
            match self.object_at(depth + 1) {
                Some(val) => d.0.push((key, val)),
                None => {
                    self.pos = start;
                    self.skip_junk()?;
                }
            }
        }
    }

    /// Skip one stray word or delimiter. Never retries a composite object, as
    /// nested retries would take exponential time.
    fn skip_junk(&mut self) -> Option<()> {
        match self.peek()? {
            b'(' | b'<' | b'[' | b'/' => None,
            c if is_delim(c) => {
                self.pos += 1;
                Some(())
            }
            _ => match self.word() {
                b"obj" | b"endobj" | b"stream" | b"endstream" | b"xref" | b"trailer" => None,
                _ => Some(()),
            },
        }
    }

    fn hex(&mut self) -> Option<Vec<u8>> {
        self.pos += 1;
        let mut v = Vec::new();
        let mut high = None;
        loop {
            let c = self.peek()?;
            self.pos += 1;
            if c == b'>' {
                break;
            }
            let Some(d) = (c as char).to_digit(16) else { continue };
            match high.take() {
                Some(h) => v.push((h * 16 + d) as u8),
                None => high = Some(d),
            }
        }
        if let Some(h) = high {
            v.push((h * 16) as u8);
        }
        Some(v)
    }

    fn literal(&mut self) -> Option<Vec<u8>> {
        self.pos += 1;
        let mut v = Vec::new();
        let mut depth = 1;
        loop {
            let c = self.peek()?;
            self.pos += 1;
            match c {
                b'(' => depth += 1,
                b')' => {
                    depth -= 1;
                    if depth == 0 {
                        return Some(v);
                    }
                }
                b'\\' => {
                    let e = self.peek()?;
                    self.pos += 1;
                    match e {
                        b'n' => v.push(b'\n'),
                        b'r' => v.push(b'\r'),
                        b't' => v.push(b'\t'),
                        b'b' => v.push(8),
                        b'f' => v.push(12),
                        b'\r' => {
                            if self.peek() == Some(b'\n') {
                                self.pos += 1;
                            }
                        }
                        b'\n' => {}
                        b'0'..=b'7' => {
                            let mut n = (e - b'0') as u32;
                            for _ in 0..2 {
                                match self.peek() {
                                    Some(d @ b'0'..=b'7') => {
                                        n = n * 8 + (d - b'0') as u32;
                                        self.pos += 1;
                                    }
                                    _ => break,
                                }
                            }
                            v.push(n as u8);
                        }
                        e => v.push(e),
                    }
                    continue;
                }
                _ => {}
            }
            v.push(c);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(s: &[u8]) -> Option<Obj> {
        Parser::new(s).object()
    }

    #[test]
    fn objects() {
        assert_eq!(parse(b"(a\\(b(c)\\051\\n)"), Some(Obj::Str(b"a(b(c))\n".to_vec())));
        assert_eq!(parse(b"<48 656C6c6F>"), Some(Obj::Str(b"Hello".to_vec())));
        assert_eq!(parse(b"-12 "), Some(Obj::Int(-12)));
        let Some(Obj::Dict(d)) = parse(b"<</A 1 0 R/B[1 2 3.5 true]/C#20D/x %c\n/E null>>") else {
            panic!()
        };
        assert_eq!(d.get("A"), Some(&Obj::Ref(1)));
        assert_eq!(
            d.get("B"),
            Some(&Obj::Array(vec![Obj::Int(1), Obj::Int(2), Obj::Real, Obj::Bool(true)]))
        );
        assert!(d.get("C D").unwrap().is_name("x"));
    }

    #[test]
    fn malformed_dictionary_entries() {
        let src = b"<</Universal PDF(x)/Author(A)/co, LLC(http)/Title(T)>>";
        let Some(Obj::Dict(d)) = parse(src) else { panic!() };
        assert_eq!(d.get("Author"), Some(&Obj::Str(b"A".to_vec())));
        assert_eq!(d.get("Title"), Some(&Obj::Str(b"T".to_vec())));
        assert_eq!(parse(b"<</A(x) endobj 2 0 obj <</B 1>>"), None);
        assert_eq!(parse(&b"<</A".repeat(50_000)), None);
        assert_eq!(parse(&b"<</A[".repeat(60)), None);
    }

    #[test]
    fn malformed() {
        for s in [&b"<<"[..], b"(", b"[", b"<4", b"<</A", b"/", b"\\", b")", b"(\\", b"<</A (", b"}"] {
            let _ = parse(s);
        }
        assert_eq!(parse(&[b'['; 100_000]), None);
    }
}
