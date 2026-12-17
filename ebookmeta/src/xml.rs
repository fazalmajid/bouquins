//! A small, forgiving, non-validating XML tokenizer. External entities are
//! never resolved and internal ones never expanded.

use crate::text;

#[derive(Debug, PartialEq)]
pub enum Event {
    Start { name: String, attrs: Vec<(String, String)>, empty: bool },
    End(String),
    Text(String),
}

/// Name without its namespace prefix.
pub fn local(name: &str) -> &str {
    name.rsplit(':').next().unwrap_or(name)
}

/// Attribute value by qualified name.
pub fn attr<'a>(attrs: &'a [(String, String)], name: &str) -> Option<&'a str> {
    attrs.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str())
}

/// Decode a document using its BOM or XML declaration; UTF-8 by default.
pub fn decode(b: &[u8]) -> String {
    match b {
        [0xfe, 0xff, rest @ ..] => return text::utf16(rest, true),
        [0xff, 0xfe, rest @ ..] => return text::utf16(rest, false),
        [0, b'<', ..] => return text::utf16(b, true),
        [b'<', 0, ..] => return text::utf16(b, false),
        _ => {}
    }
    let b = b.strip_prefix(b"\xef\xbb\xbf").unwrap_or(b);
    if let Ok(s) = std::str::from_utf8(b) {
        return s.to_owned();
    }
    let head = String::from_utf8_lossy(&b[..b.len().min(200)]).to_ascii_lowercase();
    let decl = head.split("?>").next().unwrap_or("");
    if decl.contains("iso-8859-1") || decl.contains("windows-1252") {
        text::cp1252(b)
    } else {
        String::from_utf8_lossy(b).into_owned()
    }
}

pub struct Reader<'a> {
    rest: &'a str,
}

impl<'a> Reader<'a> {
    pub fn new(s: &'a str) -> Self {
        Reader { rest: s }
    }

    /// Skip past `end`, or to the end of input; returns what was skipped.
    fn until(&mut self, skip: usize, end: &str) -> &'a str {
        let body = &self.rest[skip..];
        match body.find(end) {
            Some(i) => {
                self.rest = &body[i + end.len()..];
                &body[..i]
            }
            None => {
                self.rest = "";
                body
            }
        }
    }

    fn skip_doctype(&mut self) {
        let (mut depth, mut quote) = (0i32, None);
        for (i, c) in self.rest.char_indices() {
            match (quote, c) {
                (Some(q), c) if c == q => quote = None,
                (Some(_), _) => {}
                (None, '"' | '\'') => quote = Some(c),
                (None, '[') => depth += 1,
                (None, ']') => depth -= 1,
                (None, '>') if depth <= 0 => {
                    self.rest = &self.rest[i + 1..];
                    return;
                }
                _ => {}
            }
        }
        self.rest = "";
    }

    fn start_tag(&mut self) -> Event {
        let s = &self.rest[1..];
        let stop = |c: char| c.is_whitespace() || matches!(c, '>' | '/' | '=');
        let n = s.find(stop).unwrap_or(s.len());
        let name = s[..n].to_owned();
        let mut s = &s[n..];
        let mut attrs = Vec::new();
        let mut empty = false;
        loop {
            s = s.trim_start();
            let Some(c) = s.chars().next() else { break };
            if c == '>' {
                s = &s[1..];
                break;
            }
            if c == '/' || c == '=' {
                empty = c == '/' && s[1..].trim_start().starts_with('>');
                s = &s[1..];
                continue;
            }
            let n = s.find(stop).unwrap_or(s.len());
            let key = s[..n].to_owned();
            s = s[n..].trim_start();
            let Some(v) = s.strip_prefix('=') else { continue };
            s = v.trim_start();
            let val = match s.chars().next() {
                Some(q @ ('"' | '\'')) => {
                    s = &s[1..];
                    let n = s.find(q).unwrap_or(s.len());
                    let v = &s[..n];
                    s = s.get(n + 1..).unwrap_or("");
                    v
                }
                _ => {
                    let n = s.find(|c: char| c.is_whitespace() || c == '>').unwrap_or(s.len());
                    let v = &s[..n];
                    s = &s[n..];
                    v
                }
            };
            attrs.push((key, unescape(val)));
        }
        self.rest = s;
        Event::Start { name, attrs, empty }
    }
}

impl Iterator for Reader<'_> {
    type Item = Event;

    fn next(&mut self) -> Option<Event> {
        loop {
            let s = self.rest;
            if s.is_empty() {
                return None;
            } else if s.starts_with("<!--") {
                self.until(4, "-->");
            } else if s.starts_with("<![CDATA[") {
                return Some(Event::Text(self.until(9, "]]>").to_owned()));
            } else if s.starts_with("<?") {
                self.until(2, "?>");
            } else if s.starts_with("<!") {
                self.skip_doctype();
            } else if s.starts_with("</") {
                return Some(Event::End(self.until(2, ">").trim().to_owned()));
            } else if s.starts_with('<') {
                return Some(self.start_tag());
            } else {
                let n = s.find('<').unwrap_or(s.len());
                self.rest = &s[n..];
                return Some(Event::Text(unescape(&s[..n])));
            }
        }
    }
}

fn unescape(s: &str) -> String {
    let mut o = String::with_capacity(s.len());
    let mut s = s;
    while let Some(i) = s.find('&') {
        o.push_str(&s[..i]);
        s = &s[i..];
        // Entity names are short and ASCII, so search a bounded byte range.
        let end = s.bytes().take(12).position(|b| b == b';');
        match end.and_then(|e| Some((entity(&s[1..e])?, e))) {
            Some((c, e)) => {
                o.push(c);
                s = &s[e + 1..];
            }
            None => {
                o.push('&');
                s = &s[1..];
            }
        }
    }
    o.push_str(s);
    o
}

fn entity(e: &str) -> Option<char> {
    Some(match e {
        "amp" => '&',
        "lt" => '<',
        "gt" => '>',
        "quot" => '"',
        "apos" => '\'',
        "nbsp" => '\u{a0}',
        _ => {
            let n = e.strip_prefix('#')?;
            let code = match n.strip_prefix(['x', 'X']) {
                Some(h) => u32::from_str_radix(h, 16).ok()?,
                None => n.parse().ok()?,
            };
            char::from_u32(code)?
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokens() {
        let src = "<?xml version='1.0'?><!DOCTYPE a [<!ENTITY x \"]>\">]><a b='1 &amp; 2' c=\"d\"><!-- <z> -->x &lt;&#233;&#x41; & y<br/><![CDATA[<&>]]></a>";
        let ev: Vec<Event> = Reader::new(src).collect();
        assert_eq!(ev.len(), 5);
        assert_eq!(
            ev[0],
            Event::Start {
                name: "a".into(),
                attrs: vec![("b".into(), "1 & 2".into()), ("c".into(), "d".into())],
                empty: false
            }
        );
        assert_eq!(ev[1], Event::Text("x <éA & y".into()));
        assert_eq!(ev[3], Event::Text("<&>".into()));
        assert_eq!(ev[4], Event::End("a".into()));
    }

    #[test]
    fn malformed_input_terminates() {
        for s in ["<", "<a", "<a b", "<a b=", "<a b='", "</", "<!", "<!--", "<?", "&", "&é;", "<a/ é='1'>", "<é =>"] {
            let _ = Reader::new(s).count();
        }
    }

    #[test]
    fn encodings() {
        assert_eq!(decode(b"\xff\xfe<\0a\0"), "<a");
        assert_eq!(decode(b"<?xml encoding='ISO-8859-1'?>\xe9"), "<?xml encoding='ISO-8859-1'?>é");
    }
}
