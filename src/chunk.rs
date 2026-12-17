//! Split text into overlapping passages measured in model tokens.

use tokenizers::Tokenizer;

/// Tokens per passage. With the "passage: " prefix and the two special
/// tokens this stays under the model's 512.
pub const WINDOW: usize = 400;
/// Tokens shared by consecutive passages.
pub const OVERLAP: usize = 64;
/// Passages shorter than this are dropped as noise (page numbers, headers).
pub const MIN_TOKENS: usize = 24;

/// Passages of `text`. Each ends at a sentence or paragraph break when one
/// falls in its last quarter, and starts at a sentence when one begins in
/// the overlap, otherwise at a word.
pub fn split(tok: &Tokenizer, text: &str) -> Result<Vec<String>, String> {
    let enc = tok.encode(text, false).map_err(|e| e.to_string())?;
    // Byte offsets into `text`, one per token.
    let offs: Vec<(usize, usize)> = enc
        .get_offsets()
        .iter()
        .map(|&(a, b)| (floor_boundary(text, a), floor_boundary(text, b)))
        .collect();
    Ok(windows(text, &offs, WINDOW, OVERLAP, MIN_TOKENS))
}

fn floor_boundary(s: &str, mut i: usize) -> usize {
    i = i.min(s.len());
    while !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

fn windows(
    text: &str,
    offs: &[(usize, usize)],
    window: usize,
    overlap: usize,
    min: usize,
) -> Vec<String> {
    let n = offs.len();
    let mut out = Vec::new();
    // Text between tokens i-1 and i, plus the start of token i.
    let gap = |i: usize| -> &str {
        let from = offs[i - 1].1.min(offs[i].0);
        text.get(from..offs[i].0).unwrap_or("")
    };
    let word_start = |i: usize| {
        i == 0
            || gap(i).chars().any(char::is_whitespace)
            || text.get(offs[i].0..).is_some_and(|t| t.starts_with(char::is_whitespace))
    };
    let sentence_break = |i: usize| {
        let g = gap(i);
        let before = text.get(..offs[i - 1].1).unwrap_or("").trim_end();
        g.contains('\n')
            || (g.chars().any(char::is_whitespace)
                && before.ends_with(['.', '!', '?', '…', ':', ';', '"', '»', '\u{201d}']))
    };

    let mut start = 0;
    while start < n {
        let mut end = (start + window).min(n);
        if end < n {
            let earliest = start + window * 3 / 4;
            if let Some(i) = (earliest.max(start + 1)..end).rev().find(|&i| sentence_break(i)) {
                end = i;
            }
        }
        if end - start >= min {
            if let Some(s) = text.get(offs[start].0..offs[end - 1].1) {
                let s = s.trim();
                if !s.is_empty() {
                    out.push(s.to_owned());
                }
            }
        }
        if end == n {
            break;
        }
        let mut next = end.saturating_sub(overlap).max(start + 1);
        // Start at a sentence if one begins early enough to keep some
        // overlap; otherwise at a word.
        let latest = end.saturating_sub(overlap / 4).max(next);
        if let Some(i) = (next..latest).find(|&i| i > 0 && sentence_break(i)) {
            next = i;
        } else {
            while next < end && !word_start(next) {
                next += 1;
            }
        }
        start = next;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whitespace "tokenizer": one token per word, with byte offsets.
    fn words(text: &str) -> Vec<(usize, usize)> {
        let mut v = Vec::new();
        let mut start = None;
        for (i, c) in text.char_indices() {
            match (c.is_whitespace(), start) {
                (false, None) => start = Some(i),
                (true, Some(s)) => {
                    v.push((s, i));
                    start = None;
                }
                _ => {}
            }
        }
        if let Some(s) = start {
            v.push((s, text.len()));
        }
        v
    }

    #[test]
    fn short_text_is_one_passage() {
        let t = "one two three four five";
        assert_eq!(windows(t, &words(t), 10, 2, 1), [t]);
        assert!(windows(t, &words(t), 10, 2, 6).is_empty());
        assert!(windows("", &[], 10, 2, 1).is_empty());
    }

    #[test]
    fn overlapping_windows_cover_everything() {
        let t: String = (0..100).map(|i| format!("w{i} ")).collect();
        let w = windows(&t, &words(&t), 20, 5, 1);
        assert_eq!(w[0].split(' ').count(), 20);
        assert!(w[0].ends_with("w19") && w[1].starts_with("w15"));
        assert!(w.last().unwrap().ends_with("w99"));
        // Every window but the last advances by window - overlap.
        assert_eq!(w.len(), 7);
    }

    #[test]
    fn prefers_sentence_breaks() {
        let t = "a b c d e f g h i j k l m n o. p q r s t u v w x y z";
        let w = windows(t, &words(t), 18, 2, 1);
        assert!(w[0].ends_with("o."), "{w:?}");
        assert!(w[1].starts_with("n o. p"), "{w:?}");
    }

    #[test]
    fn multibyte_offsets() {
        let t = "été déjà là";
        assert_eq!(floor_boundary(t, 1), 0);
        assert_eq!(windows(t, &words(t), 2, 0, 1), ["été déjà", "là"]);
    }

    #[test]
    fn with_real_tokenizer() {
        let Some(dir) = std::env::var_os("BOUQUINS_MODEL") else { return };
        let tok = crate::embed::load_tokenizer(std::path::Path::new(&dir)).unwrap();
        let para = "Le protocole TCP retransmet les segments perdus. ".repeat(80);
        let parts = split(&tok, &para).unwrap();
        assert!(parts.len() >= 2);
        for p in &parts {
            let n = tok.encode(p.as_str(), false).unwrap().get_ids().len();
            assert!(n <= WINDOW, "{n}");
            assert!(p.starts_with("Le "), "{p}");
        }
    }
}
