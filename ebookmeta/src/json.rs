//! Minimal JSON output.

use crate::Book;
use std::io::{self, Write};

pub fn write(out: &mut impl Write, books: &[Book]) -> io::Result<()> {
    out.write_all(b"[")?;
    for (i, b) in books.iter().enumerate() {
        out.write_all(if i > 0 { b",\n" } else { b"\n" })?;
        let m = b.meta.as_ref().cloned().unwrap_or_default();
        write!(
            out,
            "  {{\n    \"path\": {},\n    \"format\": {},\n    \"title\": {},\n    \"authors\": {},\n    \"publisher\": {},\n    \"categories\": {}",
            quote(&b.path.to_string_lossy()),
            quote(b.format.name()),
            opt(&m.title),
            list(&m.authors),
            opt(&m.publisher),
            list(&m.categories),
        )?;
        if let Some(n) = &m.note {
            write!(out, ",\n    \"note\": {}", quote(n))?;
        }
        if let Err(e) = &b.meta {
            write!(out, ",\n    \"error\": {}", quote(e))?;
        }
        out.write_all(b"\n  }")?;
    }
    out.write_all(if books.is_empty() { b"]\n" } else { b"\n]\n" })
}

fn opt(s: &Option<String>) -> String {
    s.as_deref().map_or_else(|| "null".into(), quote)
}

fn list(v: &[String]) -> String {
    let items: Vec<String> = v.iter().map(|s| quote(s)).collect();
    format!("[{}]", items.join(", "))
}

fn quote(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if c.is_control() => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

#[cfg(test)]
mod tests {
    #[test]
    fn quoting() {
        assert_eq!(super::quote("a\"b\\c\n\u{1}é"), "\"a\\\"b\\\\c\\n\\u0001é\"");
    }
}
