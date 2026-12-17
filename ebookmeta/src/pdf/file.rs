//! PDF file structure: cross-references, streams and indirect objects.
//!
//! Only the parts of the file that are needed are read. If the
//! cross-reference data is damaged the file is scanned for objects instead.

use super::crypt::Crypt;
use super::object::{Dict, Obj, Parser};
use miniz_oxide::inflate::decompress_to_vec_zlib_with_limit;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

/// Bounds on memory used per file, for damaged or hostile input.
const MAX_WINDOW: usize = 16 << 20;
const MAX_STREAM: usize = 32 << 20;
const MAX_OBJECTS: usize = 2_000_000;
const MAX_OBJSTMS: usize = 4096;
const MAX_NESTING: u32 = 16;

#[derive(Clone, Copy)]
enum Loc {
    Free,
    Offset(u64),
    InStream(u32),
}

struct Indirect {
    num: u32,
    gen: u16,
    obj: Obj,
    /// File offset of the stream data, if this is a stream.
    stream: Option<u64>,
}

struct ObjStm {
    num: u32,
    data: Vec<u8>,
    /// (object number, position in `data`)
    index: Vec<(u32, usize)>,
}

enum Security {
    Open,
    Decrypt(Crypt),
    /// Needs a password, or uses an unsupported scheme.
    Locked,
}

pub struct Pdf {
    file: File,
    len: u64,
    /// Offset of the %PDF header; xref offsets are relative to it.
    base: u64,
    xref: HashMap<u32, Loc>,
    pub trailer: Dict,
    cached: Option<ObjStm>,
    security: Security,
}

fn rfind(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).rposition(|w| w == needle)
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

impl Pdf {
    pub fn open(path: &Path) -> Result<Pdf, String> {
        let file = File::open(path).map_err(|e| e.to_string())?;
        let len = file.metadata().map_err(|e| e.to_string())?.len();
        let mut pdf = Pdf {
            file,
            len,
            base: 0,
            xref: HashMap::new(),
            trailer: Dict::default(),
            cached: None,
            security: Security::Open,
        };
        let head = pdf.read_at(0, 1024).map_err(|e| e.to_string())?;
        pdf.base = find(&head, b"%PDF-").ok_or("not a PDF file")? as u64;
        let loaded = pdf.load_xref().is_some();
        if loaded {
            pdf.setup_security();
        }
        // Scanning a locked file cannot reveal more than its xref does.
        if !loaded || (!pdf.usable() && !pdf.locked()) {
            pdf.rebuild().map_err(|e| e.to_string())?;
            if pdf.root().is_none() && !pdf.locked() {
                return Err("damaged PDF (no document catalog)".into());
            }
        }
        Ok(pdf)
    }

    pub fn locked(&self) -> bool {
        matches!(self.security, Security::Locked)
    }

    /// Must run once the trailer is known, before any encrypted object is read.
    fn setup_security(&mut self) {
        self.security = Security::Open;
        let Some(o) = self.trailer.get("Encrypt").cloned() else { return };
        self.security = match self.resolve(&o) {
            Some(Obj::Null) => Security::Open,
            Some(Obj::Dict(mut d)) => {
                // Values may be indirect; these dictionaries are small.
                for (_, v) in &mut d.0 {
                    *v = self.resolve(v).unwrap_or(Obj::Null);
                }
                let id = self.trailer.get("ID").cloned().and_then(|o| self.resolve(&o));
                let id = match id {
                    Some(Obj::Array(v)) => match v.first().and_then(|o| self.resolve(o)) {
                        Some(Obj::Str(s)) => s,
                        _ => Vec::new(),
                    },
                    _ => Vec::new(),
                };
                Crypt::new(&d, &id).map_or(Security::Locked, Security::Decrypt)
            }
            _ => Security::Locked,
        };
        self.cached = None;
    }

    pub fn root(&mut self) -> Option<Dict> {
        self.dict_of("Root")
    }

    /// A trailer entry as a dictionary.
    pub fn dict_of(&mut self, key: &str) -> Option<Dict> {
        let o = self.trailer.get(key)?.clone();
        match self.resolve(&o)? {
            Obj::Dict(d) => Some(d),
            _ => None,
        }
    }

    fn usable(&mut self) -> bool {
        let Some(root) = self.root() else { return false };
        if root.get("Pages").is_none() {
            return false;
        }
        // A dangling Info is fine, one at the wrong offset is not.
        match self.trailer.get("Info").cloned() {
            Some(o) => matches!(self.resolve(&o), Some(Obj::Dict(_) | Obj::Null)),
            None => true,
        }
    }

    /// Read up to `n` bytes; short only at end of file.
    fn read_at(&self, off: u64, n: usize) -> std::io::Result<Vec<u8>> {
        let n = (self.len.saturating_sub(off)).min(n as u64) as usize;
        let mut buf = vec![0; n];
        self.file.read_exact_at(&mut buf, off)?;
        Ok(buf)
    }

    /// Run `f` on a window at `off`, enlarging it until `f` succeeds without
    /// touching the end. `f` returns the parsed value and the end position.
    fn parse_at<T>(&self, off: u64, f: impl Fn(&[u8]) -> Option<(T, usize)>) -> Option<T> {
        if off >= self.len {
            return None;
        }
        let mut size = 4096;
        loop {
            let buf = self.read_at(off, size).ok()?;
            let eof = off + buf.len() as u64 >= self.len;
            match f(&buf) {
                Some((v, end)) if eof || end + 32 < buf.len() => return Some(v),
                _ if eof || size >= MAX_WINDOW => return None,
                _ => size *= 8,
            }
        }
    }

    fn indirect_at(&self, off: u64) -> Option<Indirect> {
        self.parse_at(off, |b| {
            let mut p = Parser::new(b);
            let num = u32::try_from(p.uint()?).ok()?;
            let gen = p.uint()? as u16;
            if !p.keyword(b"obj") {
                return None;
            }
            let obj = p.object()?;
            let mut stream = None;
            if matches!(obj, Obj::Dict(_)) && p.keyword(b"stream") {
                match b.get(p.pos..) {
                    Some([b'\r', b'\n', ..]) => p.pos += 2,
                    Some([b'\r' | b'\n', ..]) => p.pos += 1,
                    _ => {}
                }
                stream = Some(off + p.pos as u64);
            }
            Some((Indirect { num, gen, obj, stream }, p.pos))
        })
    }

    /// Follow references. None if an object is damaged; Null if it is absent.
    pub fn resolve(&mut self, o: &Obj) -> Option<Obj> {
        self.resolve_depth(o, 0)
    }

    fn resolve_depth(&mut self, o: &Obj, depth: u32) -> Option<Obj> {
        let Obj::Ref(n) = *o else { return Some(o.clone()) };
        if depth > MAX_NESTING {
            return None;
        }
        let found = match self.xref.get(&n).copied() {
            None | Some(Loc::Free) => return Some(Obj::Null),
            Some(Loc::Offset(off)) => {
                let mut i = self.indirect_at(off)?;
                if i.num != n {
                    return None;
                }
                if let Security::Decrypt(c) = &self.security {
                    c.object(&mut i.obj, i.num, i.gen);
                }
                i.obj
            }
            Some(Loc::InStream(stm)) => {
                self.load_objstm(stm, depth + 1)?;
                let c = self.cached.as_ref()?;
                let at = c.index.iter().find(|(k, _)| *k == n)?.1;
                Parser::new(c.data.get(at..)?).object()?
            }
        };
        match found {
            Obj::Ref(_) => self.resolve_depth(&found, depth + 1),
            o => Some(o),
        }
    }

    fn load_objstm(&mut self, num: u32, depth: u32) -> Option<()> {
        if self.cached.as_ref().is_some_and(|c| c.num == num) {
            return Some(());
        }
        // Object streams cannot themselves be in object streams.
        let Some(Loc::Offset(off)) = self.xref.get(&num).copied() else { return None };
        let ind = self.indirect_at(off)?;
        if ind.num != num {
            return None;
        }
        let Obj::Dict(d) = &ind.obj else { return None };
        let count = d.int("N")?;
        let first = usize::try_from(d.int("First")?).ok()?;
        let data = self.stream_data(d, ind.stream?, Some((num, ind.gen)), depth)?;
        let mut p = Parser::new(&data);
        let mut index = Vec::new();
        for _ in 0..count {
            let (Some(n), Some(o)) = (p.uint(), p.uint()) else { break };
            let (Ok(n), Ok(o)) = (u32::try_from(n), usize::try_from(o)) else { break };
            index.push((n, first.saturating_add(o)));
        }
        self.cached = Some(ObjStm { num, data, index });
        Some(())
    }

    /// Decoded contents of the stream `num` refers to.
    pub fn stream(&mut self, o: &Obj) -> Option<Vec<u8>> {
        let Obj::Ref(n) = *o else { return None };
        let Some(Loc::Offset(off)) = self.xref.get(&n).copied() else { return None };
        let ind = self.indirect_at(off)?;
        match &ind.obj {
            Obj::Dict(d) if ind.num == n => self.stream_data(d, ind.stream?, Some((n, ind.gen)), 0),
            _ => None,
        }
    }

    fn raw_stream(&mut self, d: &Dict, off: u64, depth: u32) -> Option<Vec<u8>> {
        let len = d.get("Length").cloned().unwrap_or(Obj::Null);
        let len = self.resolve_depth(&len, depth + 1).and_then(|o| o.int());
        if let Some(len) = len.and_then(|n| usize::try_from(n).ok()) {
            let end = off.checked_add(len as u64)?;
            if len <= MAX_STREAM && end <= self.len {
                let tail = self.read_at(end, 32).ok()?;
                if Parser::new(&tail).keyword(b"endstream") {
                    return self.read_at(off, len).ok();
                }
            }
        }
        // Missing or wrong length.
        let mut buf = self.read_at(off, MAX_WINDOW).ok()?;
        let end = find(&buf, b"endstream")?;
        buf.truncate(end);
        Some(buf)
    }

    /// `id` is the object to decrypt as; None for streams that never are.
    fn stream_data(&mut self, d: &Dict, off: u64, id: Option<(u32, u16)>, depth: u32) -> Option<Vec<u8>> {
        // An explicit Crypt filter is used to leave metadata in the clear.
        let mut clear = false;
        let mut resolved = |key: &str| {
            let o = d.get(key).cloned().unwrap_or(Obj::Null);
            match self.resolve_depth(&o, depth + 1)? {
                Obj::Array(mut v) if key == "Filter" && v.first().is_some_and(|f| f.is_name("Crypt")) => {
                    clear = true;
                    v.remove(0);
                    match v.len() {
                        0 => Some(Obj::Null),
                        1 => self.resolve_depth(&v[0], depth + 1),
                        _ => None,
                    }
                }
                // Parameters of [Crypt, filter]
                Obj::Array(v) if key == "DecodeParms" && v.len() == 2 => {
                    self.resolve_depth(&v[1], depth + 1)
                }
                Obj::Array(v) if v.len() == 1 => self.resolve_depth(&v[0], depth + 1),
                Obj::Array(v) if v.is_empty() => Some(Obj::Null),
                o => Some(o),
            }
        };
        let filter = resolved("Filter")?;
        let parms = resolved("DecodeParms")?;
        let mut raw = self.raw_stream(d, off, depth)?;
        clear |= filter.is_name("Crypt");
        if let (Security::Decrypt(c), Some((num, gen)), false) = (&self.security, id, clear) {
            let plain_xmp = !c.encrypt_metadata && d.get("Type").is_some_and(|t| t.is_name("Metadata"));
            if !plain_xmp {
                raw = c.stream(&raw, num, gen);
            }
        }
        let data = match filter {
            Obj::Null => return Some(raw),
            f if f.is_name("Crypt") => return Some(raw),
            f if f.is_name("FlateDecode") || f.is_name("Fl") => {
                match decompress_to_vec_zlib_with_limit(&raw, MAX_STREAM) {
                    Ok(v) => v,
                    // Salvage what precedes the damage.
                    Err(e) if !e.output.is_empty() => e.output,
                    Err(_) => return None,
                }
            }
            _ => return None,
        };
        match parms {
            Obj::Dict(p) => unpredict(data, &p),
            _ => Some(data),
        }
    }

    // ---- cross-reference loading -------------------------------------

    fn load_xref(&mut self) -> Option<()> {
        let tail_at = self.len.saturating_sub(2048);
        let tail = self.read_at(tail_at, 2048).ok()?;
        let at = rfind(&tail, b"startxref")?;
        let mut p = Parser::new(&tail[at + 9..]);
        let mut next = Some(p.uint()?);
        let mut seen = HashSet::new();
        while let Some(off) = next {
            if !seen.insert(off) {
                break;
            }
            let t = self.load_section(off)?;
            // Hybrid files: the stream supplements this table.
            if let Some(s) = t.int("XRefStm").and_then(|n| u64::try_from(n).ok()) {
                if seen.insert(s) {
                    self.load_section(s);
                }
            }
            next = t.int("Prev").and_then(|n| u64::try_from(n).ok()).filter(|n| *n > 0);
            self.merge_trailer(t);
        }
        Some(())
    }

    /// Sections are visited newest first, so existing keys win.
    fn merge_trailer(&mut self, t: Dict) {
        for (k, v) in t.0 {
            let wanted = matches!(&k[..], b"Root" | b"Info" | b"Encrypt" | b"ID");
            if wanted && self.trailer.get(&String::from_utf8_lossy(&k)).is_none() {
                self.trailer.0.push((k, v));
            }
        }
    }

    fn add(&mut self, num: u32, loc: Loc) {
        if self.xref.len() < MAX_OBJECTS {
            self.xref.entry(num).or_insert(loc);
        }
    }

    fn load_section(&mut self, off: u64) -> Option<Dict> {
        let off = off.checked_add(self.base)?;
        let head = self.read_at(off, 64).ok()?;
        if !Parser::new(&head).keyword(b"xref") {
            return self.load_xref_stream(off);
        }
        let base = self.base;
        let (entries, trailer) = self.parse_at(off, |b| {
            let mut p = Parser::new(b);
            p.keyword(b"xref");
            let mut entries = Vec::new();
            while !p.keyword(b"trailer") {
                let (first, count) = (p.uint()?, p.uint()?);
                for i in 0..count {
                    let (pos, _gen) = (p.uint()?, p.uint()?);
                    let num = u32::try_from(first.checked_add(i)?).ok()?;
                    if p.keyword(b"n") && pos > 0 {
                        entries.push((num, Loc::Offset(pos.checked_add(base)?)));
                    } else {
                        // "f", or "n" with a meaningless offset
                        p.keyword(b"f");
                        entries.push((num, Loc::Free));
                    }
                }
            }
            match p.object()? {
                Obj::Dict(d) => Some(((entries, d), p.pos)),
                _ => None,
            }
        })?;
        // Hybrid files list objects hidden in XRefStm as free here.
        let hybrid = trailer.get("XRefStm").is_some();
        for (num, loc) in entries {
            if !(hybrid && matches!(loc, Loc::Free)) {
                self.add(num, loc);
            }
        }
        Some(trailer)
    }

    fn load_xref_stream(&mut self, off: u64) -> Option<Dict> {
        let ind = self.indirect_at(off)?;
        let Obj::Dict(d) = ind.obj else { return None };
        if !d.get("Type")?.is_name("XRef") {
            return None;
        }
        let Obj::Array(w) = d.get("W")? else { return None };
        let w: Vec<usize> = w
            .iter()
            .map(|o| o.int().and_then(|n| usize::try_from(n).ok()).filter(|n| *n <= 8))
            .collect::<Option<_>>()?;
        let [w0, w1, w2] = w[..] else { return None };
        let row = w0 + w1 + w2;
        if row == 0 {
            return None;
        }
        let index: Vec<i64> = match d.get("Index") {
            Some(Obj::Array(v)) => v.iter().map(Obj::int).collect::<Option<_>>()?,
            _ => vec![0, d.int("Size")?],
        };
        let data = self.stream_data(&d, ind.stream?, None, 0)?;
        let mut rows = data.chunks_exact(row);
        let be = |b: &[u8]| b.iter().fold(0u64, |n, &c| n << 8 | c as u64);
        'all: for pair in index.as_chunks::<2>().0 {
            for i in 0..pair[1] {
                let Some(r) = rows.next() else { break 'all };
                let Some(num) = pair[0].checked_add(i).and_then(|n| u32::try_from(n).ok()) else {
                    break 'all;
                };
                let kind = if w0 == 0 { 1 } else { be(&r[..w0]) };
                let field = be(&r[w0..w0 + w1]);
                let loc = match kind {
                    1 => field.checked_add(self.base).map(Loc::Offset),
                    2 => u32::try_from(field).ok().map(Loc::InStream),
                    _ => Some(Loc::Free),
                };
                self.add(num, loc.unwrap_or(Loc::Free));
            }
        }
        Some(d)
    }

    /// Scan the whole file, in chunks, for objects and trailers.
    fn rebuild(&mut self) -> std::io::Result<()> {
        const CHUNK: usize = 1 << 20;
        const OVERLAP: usize = 64;
        self.xref.clear();
        self.trailer = Dict::default();
        self.cached = None;
        self.security = Security::Open;
        let mut current: Option<(u32, u64)> = None;
        let mut trailers: Vec<u64> = Vec::new();
        let mut xref_streams: Vec<u64> = Vec::new();
        let mut objstms: Vec<u32> = Vec::new();
        let mut start = 0u64;
        while start < self.len {
            let buf = self.read_at(start, CHUNK + OVERLAP)?;
            let last = start + buf.len() as u64 >= self.len;
            // Matches in the overlap belong to the next chunk, except that
            // "obj" needs OVERLAP / 2 bytes of context before it.
            let from = if start == 0 { 0 } else { OVERLAP / 2 };
            let to = if last { buf.len() } else { CHUNK + OVERLAP / 2 };
            for i in from..to {
                let s = &buf[i..];
                match s[0] {
                    b'o' if s.starts_with(b"obj") => {
                        if let Some((num, at)) = object_header(&buf[..i]) {
                            let off = start + at as u64;
                            current = Some((num, off));
                            if self.xref.len() < MAX_OBJECTS {
                                self.xref.insert(num, Loc::Offset(off)); // latest wins
                            }
                        }
                    }
                    b't' if s.starts_with(b"trailer") => trailers.push(start + i as u64),
                    b'/' if s.starts_with(b"/XRef") => {
                        if let Some((_, off)) = current {
                            xref_streams.push(off);
                        }
                    }
                    b'/' if s.starts_with(b"/ObjStm") && objstms.len() < MAX_OBJSTMS => {
                        objstms.extend(current.map(|c| c.0));
                    }
                    _ => {}
                }
            }
            if last {
                break;
            }
            start += CHUNK as u64;
        }
        for off in trailers.into_iter().rev().take(64) {
            let t = self.parse_at(off, |b| {
                let mut p = Parser::new(b);
                p.keyword(b"trailer");
                match p.object()? {
                    Obj::Dict(d) => Some((d, p.pos)),
                    _ => None,
                }
            });
            if let Some(t) = t {
                self.merge_trailer(t);
            }
        }
        for off in xref_streams.into_iter().rev().take(64) {
            if let Some(Indirect { obj: Obj::Dict(d), .. }) = self.indirect_at(off) {
                if d.get("Type").is_some_and(|t| t.is_name("XRef")) {
                    self.merge_trailer(d);
                }
            }
        }
        // Object streams may be encrypted, so the trailer comes first.
        self.setup_security();
        for num in objstms {
            if self.load_objstm(num, 0).is_some() {
                let found = self.cached.take().map(|c| c.index).unwrap_or_default();
                for (n, _) in found {
                    self.add(n, Loc::InStream(num));
                }
            }
        }
        Ok(())
    }
}

/// Parse "N G " at the end of `b`, returning N and where it starts.
fn object_header(b: &[u8]) -> Option<(u32, usize)> {
    let space = |c: &u8| c.is_ascii_whitespace() || *c == 0;
    let trim = |b: &[u8]| b.iter().rposition(|c| !space(c)).map_or(0, |i| i + 1);
    let digits = |b: &[u8]| b.iter().rposition(|c| !c.is_ascii_digit()).map_or(0, |i| i + 1);
    let b = &b[..trim(b)];
    let g = digits(b);
    let n_end = trim(&b[..g]);
    if g == b.len() || n_end == g {
        return None;
    }
    let n = digits(&b[..n_end]);
    let num = std::str::from_utf8(&b[n..n_end]).ok()?.parse().ok()?;
    Some((num, n))
}

/// Undo PNG predictors.
fn unpredict(data: Vec<u8>, p: &Dict) -> Option<Vec<u8>> {
    match p.int("Predictor").unwrap_or(1) {
        1 => return Some(data),
        10..=15 => {}
        _ => return None,
    }
    let param = |k, default| usize::try_from(p.int(k).unwrap_or(default)).ok().filter(|n| *n < 1 << 20);
    let bits = param("Colors", 1)?.checked_mul(param("BitsPerComponent", 8)?)?;
    let bpp = bits.div_ceil(8).max(1);
    let row = bits.checked_mul(param("Columns", 1)?)?.div_ceil(8);
    if row == 0 || row > MAX_STREAM {
        return None;
    }
    let mut out = Vec::with_capacity(data.len());
    let mut prev = vec![0u8; row];
    for line in data.chunks(row + 1) {
        let (kind, src) = (line[0], &line[1..]);
        let mut cur = vec![0u8; row];
        for (i, &x) in src.iter().enumerate() {
            let a = if i >= bpp { cur[i - bpp] } else { 0 };
            let b = prev[i];
            let c = if i >= bpp { prev[i - bpp] } else { 0 };
            let pred = match kind {
                1 => a,
                2 => b,
                3 => ((a as u16 + b as u16) / 2) as u8,
                4 => paeth(a, b, c),
                _ => 0,
            };
            cur[i] = x.wrapping_add(pred);
        }
        out.extend_from_slice(&cur[..src.len()]);
        prev = cur;
    }
    Some(out)
}

fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let (ia, ib, ic) = (a as i32, b as i32, c as i32);
    let p = ia + ib - ic;
    let (pa, pb, pc) = ((p - ia).abs(), (p - ib).abs(), (p - ic).abs());
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headers() {
        assert_eq!(object_header(b"junk\n12 0 "), Some((12, 5)));
        assert_eq!(object_header(b"7 0"), Some((7, 0)));
        assert_eq!(object_header(b"end"), None);
        assert_eq!(object_header(b" 0 "), None);
    }

    #[test]
    fn png_up() {
        let d = Dict(vec![
            (b"Predictor".to_vec(), Obj::Int(12)),
            (b"Columns".to_vec(), Obj::Int(2)),
        ]);
        assert_eq!(unpredict(vec![2, 1, 2, 2, 1, 1], &d), Some(vec![1, 2, 2, 3]));
    }
}
