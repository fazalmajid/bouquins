//! Character decoding and clean-up shared by the format readers.

/// Collapse whitespace and drop control characters; None if nothing is left.
pub fn clean(s: &str) -> Option<String> {
    let mut o = String::new();
    for word in s.split(|c: char| c.is_whitespace() || c == '\0') {
        let word: String = word
            .chars()
            .filter(|c| !c.is_control() && *c != '\u{feff}')
            .collect();
        if !word.is_empty() {
            if !o.is_empty() {
                o.push(' ');
            }
            o.push_str(&word);
        }
    }
    (!o.is_empty()).then_some(o)
}

/// Append the cleaned string unless it is empty or already present.
pub fn push_unique(v: &mut Vec<String>, s: &str) {
    if let Some(s) = clean(s) {
        if !v.contains(&s) {
            v.push(s);
        }
    }
}

pub fn utf16(b: &[u8], big_endian: bool) -> String {
    let units = b.as_chunks().0.iter().map(|&c| {
        if big_endian {
            u16::from_be_bytes(c)
        } else {
            u16::from_le_bytes(c)
        }
    });
    char::decode_utf16(units).map(|r| r.unwrap_or('\u{fffd}')).collect()
}

const CP1252_80: [char; 32] = [
    '€', '\u{81}', '‚', 'ƒ', '„', '…', '†', '‡', 'ˆ', '‰', 'Š', '‹', 'Œ', '\u{8d}', 'Ž', '\u{8f}',
    '\u{90}', '‘', '’', '“', '”', '•', '–', '—', '˜', '™', 'š', '›', 'œ', '\u{9d}', 'ž', 'Ÿ',
];

pub fn cp1252(b: &[u8]) -> String {
    b.iter()
        .map(|&c| match c {
            0x80..=0x9f => CP1252_80[c as usize - 0x80],
            _ => c as char,
        })
        .collect()
}

const PDFDOC_18: [char; 8] = ['˘', 'ˇ', 'ˆ', '˙', '˝', '˛', '˚', '˜'];
const PDFDOC_80: [char; 33] = [
    '•', '†', '‡', '…', '—', '–', 'ƒ', '⁄', '‹', '›', '−', '‰', '„', '“', '”', '‘', '’', '‚', '™',
    'ﬁ', 'ﬂ', 'Ł', 'Œ', 'Š', 'Ÿ', 'Ž', 'ı', 'ł', 'œ', 'š', 'ž', '\u{fffd}', '€',
];

/// Decode a PDF text string.
pub fn pdf_string(b: &[u8]) -> String {
    match b {
        [0xfe, 0xff, rest @ ..] => return utf16(rest, true),
        [0xff, 0xfe, rest @ ..] => return utf16(rest, false),
        [0xef, 0xbb, 0xbf, rest @ ..] => return String::from_utf8_lossy(rest).into_owned(),
        _ => {}
    }
    // Not allowed by the specification without a BOM, but common in practice.
    if !b.is_ascii() {
        if let Ok(s) = std::str::from_utf8(b) {
            return s.to_owned();
        }
    }
    b.iter()
        .map(|&c| match c {
            0x18..=0x1f => PDFDOC_18[c as usize - 0x18],
            0x80..=0xa0 => PDFDOC_80[c as usize - 0x80],
            _ => c as char,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cleaning() {
        assert_eq!(clean("  a\n\t b\u{1b}[31m\0").as_deref(), Some("a b[31m"));
        assert_eq!(clean(" \0 "), None);
    }

    #[test]
    fn pdf_strings() {
        assert_eq!(pdf_string(b"\xfe\xff\x00A\x20\x19"), "A’");
        assert_eq!(pdf_string(b"caf\xe9 \x84 \xa0"), "café — €");
        assert_eq!(pdf_string("naïve".as_bytes()), "naïve");
    }
}
