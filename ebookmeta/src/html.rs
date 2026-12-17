//! Plain text from XHTML and HTML content documents.

use crate::text::clean;
use crate::xml::{self, attr, local, Event};

/// Elements whose content is never text.
const SKIP: [&str; 6] = ["head", "script", "style", "svg", "math", "template"];

/// Elements that start or end a paragraph.
const BLOCK: [&str; 30] = [
    "p", "div", "h1", "h2", "h3", "h4", "h5", "h6", "li", "ul", "ol", "dl", "dt", "dd",
    "blockquote", "pre", "section", "article", "aside", "header", "footer", "nav", "table", "tr",
    "td", "th", "figure", "figcaption", "body", "hr",
];

/// The document's text, one paragraph per block element, paragraphs
/// separated by a blank line. Whitespace inside a paragraph is collapsed.
pub fn text(src: &str) -> String {
    let mut out = String::new();
    let mut para = String::new();
    let mut skip: Option<(String, u32)> = None;
    let flush = |para: &mut String, out: &mut String| {
        if let Some(p) = clean(&entities(para)) {
            if !out.is_empty() {
                out.push_str("\n\n");
            }
            out.push_str(&p);
        }
        para.clear();
    };
    for ev in xml::Reader::new(src) {
        match ev {
            Event::Start { name, empty, .. } => {
                let l = local(&name).to_ascii_lowercase();
                if let Some((s, depth)) = &mut skip {
                    if *s == l && !empty {
                        *depth += 1;
                    }
                } else if SKIP.contains(&l.as_str()) {
                    if !empty {
                        skip = Some((l, 0));
                    }
                } else if l == "br" {
                    para.push(' ');
                } else if BLOCK.contains(&l.as_str()) {
                    flush(&mut para, &mut out);
                }
            }
            Event::End(name) => {
                let l = local(&name).to_ascii_lowercase();
                match &mut skip {
                    Some((s, 0)) if *s == l => skip = None,
                    Some((s, depth)) if *s == l => *depth -= 1,
                    Some(_) => {}
                    None if BLOCK.contains(&l.as_str()) => flush(&mut para, &mut out),
                    None => {}
                }
            }
            Event::Text(t) if skip.is_none() => para.push_str(&t),
            Event::Text(_) => {}
        }
    }
    flush(&mut para, &mut out);
    out
}

/// `src` of the first `<img>`, or the link of the first SVG `<image>`.
pub fn first_image(src: &str) -> Option<String> {
    xml::Reader::new(src).find_map(|ev| {
        let Event::Start { name, attrs, .. } = ev else { return None };
        match local(&name).to_ascii_lowercase().as_str() {
            "img" => attr(&attrs, "src").map(str::to_owned),
            "image" => attrs
                .iter()
                .find(|(k, _)| local(k) == "href")
                .map(|(_, v)| v.clone()),
            _ => None,
        }
    })
}

/// Expand HTML named entities that the XML reader leaves alone. Soft
/// hyphens are dropped so hyphenated words are whole.
fn entities(s: &str) -> String {
    if !s.contains('&') && !s.contains('\u{ad}') {
        return s.to_owned();
    }
    let mut o = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find('&') {
        o.push_str(&rest[..i]);
        rest = &rest[i..];
        let end = rest.bytes().take(10).position(|b| b == b';');
        match end.and_then(|e| Some((named(&rest[1..e])?, e))) {
            Some((c, e)) => {
                o.push_str(c);
                rest = &rest[e + 1..];
            }
            None => {
                o.push('&');
                rest = &rest[1..];
            }
        }
    }
    o.push_str(rest);
    o.replace('\u{ad}', "")
}

fn named(e: &str) -> Option<&'static str> {
    Some(match e {
        "shy" => "",
        "ensp" | "emsp" | "thinsp" | "hairsp" => " ",
        "rsquo" => "\u{2019}",
        "lsquo" => "\u{2018}",
        "rdquo" => "\u{201d}",
        "ldquo" => "\u{201c}",
        "sbquo" => "\u{201a}",
        "bdquo" => "\u{201e}",
        "laquo" => "«",
        "raquo" => "»",
        "lsaquo" => "‹",
        "rsaquo" => "›",
        "mdash" => "—",
        "ndash" => "–",
        "hellip" => "…",
        "bull" => "•",
        "middot" => "·",
        "deg" => "°",
        "times" => "×",
        "divide" => "÷",
        "minus" => "−",
        "plusmn" => "±",
        "copy" => "©",
        "reg" => "®",
        "trade" => "™",
        "sect" => "§",
        "para" => "¶",
        "dagger" => "†",
        "Dagger" => "‡",
        "prime" => "′",
        "Prime" => "″",
        "euro" => "€",
        "pound" => "£",
        "yen" => "¥",
        "cent" => "¢",
        "iexcl" => "¡",
        "iquest" => "¿",
        "frac12" => "½",
        "frac14" => "¼",
        "frac34" => "¾",
        "aacute" => "á",
        "Aacute" => "Á",
        "agrave" => "à",
        "Agrave" => "À",
        "acirc" => "â",
        "Acirc" => "Â",
        "auml" => "ä",
        "Auml" => "Ä",
        "atilde" => "ã",
        "aring" => "å",
        "aelig" => "æ",
        "AElig" => "Æ",
        "ccedil" => "ç",
        "Ccedil" => "Ç",
        "eacute" => "é",
        "Eacute" => "É",
        "egrave" => "è",
        "Egrave" => "È",
        "ecirc" => "ê",
        "Ecirc" => "Ê",
        "euml" => "ë",
        "iacute" => "í",
        "igrave" => "ì",
        "icirc" => "î",
        "Icirc" => "Î",
        "iuml" => "ï",
        "ntilde" => "ñ",
        "Ntilde" => "Ñ",
        "oacute" => "ó",
        "Oacute" => "Ó",
        "ograve" => "ò",
        "ocirc" => "ô",
        "Ocirc" => "Ô",
        "ouml" => "ö",
        "Ouml" => "Ö",
        "otilde" => "õ",
        "oslash" => "ø",
        "Oslash" => "Ø",
        "oelig" => "œ",
        "OElig" => "Œ",
        "szlig" => "ß",
        "uacute" => "ú",
        "Uacute" => "Ú",
        "ugrave" => "ù",
        "Ugrave" => "Ù",
        "ucirc" => "û",
        "uuml" => "ü",
        "Uuml" => "Ü",
        "yacute" => "ý",
        "yuml" => "ÿ",
        "alpha" => "α",
        "beta" => "β",
        "gamma" => "γ",
        "delta" => "δ",
        "lambda" => "λ",
        "mu" => "μ",
        "pi" => "π",
        "sigma" => "σ",
        "omega" => "ω",
        "larr" => "←",
        "rarr" => "→",
        "le" => "≤",
        "ge" => "≥",
        "ne" => "≠",
        "infin" => "∞",
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paragraphs_and_skipping() {
        let src = r#"<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml"><head><title>T</title><style>p{}</style></head>
            <body><h1>Chapter&nbsp;1</h1><p>L&rsquo;&eacute;t&eacute;   was
            <em>hot</em>.<br/>Next</p><script>var x = "<p>no</p>";</script>
            <svg><text>no</text></svg><div><p>Co&shy;operation &amp; more</p></div>
            <table><tr><td>a</td><td>b</td></tr></table></body></html>"#;
        assert_eq!(
            text(src),
            "Chapter 1\n\nL\u{2019}été was hot. Next\n\nCooperation & more\n\na\n\nb"
        );
    }

    #[test]
    fn unknown_entities_kept() {
        assert_eq!(text("<p>&bogus; &amp;c</p>"), "&bogus; &c");
    }

    #[test]
    fn images() {
        assert_eq!(first_image("<div><img src='../i/c.jpg'/></div>").as_deref(), Some("../i/c.jpg"));
        assert_eq!(
            first_image(r#"<svg><image xlink:href="cover.png"/></svg>"#).as_deref(),
            Some("cover.png")
        );
        assert_eq!(first_image("<p>none</p>"), None);
    }
}
