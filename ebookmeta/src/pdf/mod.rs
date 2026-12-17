//! PDF metadata from the XMP packet and the document information dictionary.

mod crypt;
mod file;
mod object;

use crate::text::{clean, pdf_string, push_unique};
use crate::xml::{self, attr, Event};
use crate::Meta;
use file::Pdf;
use object::{Dict, Obj};
use std::collections::HashMap;
use std::path::Path;

pub fn read(path: &Path) -> Result<Meta, String> {
    let mut pdf = Pdf::open(path)?;
    // Strings in a locked file are unreadable. XMP may be left in the clear,
    // so it is still tried; ciphertext parses to nothing.
    let locked = pdf.locked();

    let mut meta = Meta::default();
    let root = pdf.root();
    if let Some(o) = root.as_ref().and_then(|r| r.get("Metadata")).cloned() {
        if let Some(data) = pdf.stream(&o) {
            meta = parse_xmp(&xml::decode(&data));
        }
    }
    if !locked {
        if let Some(info) = pdf.dict_of("Info") {
            fill_from_info(&mut pdf, &info, &mut meta);
        }
    } else if meta == Meta::default() {
        meta.note = Some("encrypted PDF, password required or scheme unsupported".into());
    }
    Ok(meta)
}

fn fill_from_info(pdf: &mut Pdf, info: &Dict, meta: &mut Meta) {
    let mut get = |key: &str| -> Option<String> {
        let o = info.get(key)?.clone();
        match pdf.resolve(&o)? {
            Obj::Str(s) => clean(&pdf_string(&s)),
            _ => None,
        }
    };
    // Producers often put the source file name in XMP.
    if meta.title.as_deref().is_none_or(is_file_name) {
        if let Some(t) = get("Title").filter(|t| meta.title.is_none() || !is_file_name(t)) {
            meta.title = Some(t);
        }
    }
    if meta.authors.is_empty() {
        if let Some(a) = get("Author") {
            // Commas are ambiguous ("Last, First"), so they do not separate.
            for part in a.split(';').flat_map(|p| p.split(" & ")) {
                push_unique(&mut meta.authors, part);
            }
        }
    }
    if meta.publisher.is_none() {
        meta.publisher = get("Publisher").or_else(|| get("EBX_PUBLISHER"));
    }
    if meta.categories.is_empty() {
        if let Some(k) = get("Keywords") {
            let sep = if k.contains(';') { ';' } else { ',' };
            for part in k.split(sep) {
                push_unique(&mut meta.categories, part);
            }
        }
    }
}

fn is_file_name(title: &str) -> bool {
    const EXTENSIONS: [&str; 13] = [
        "pdf", "indd", "doc", "docx", "qxd", "qxp", "fm", "ps", "eps", "tex", "dvi", "rtf", "odt",
    ];
    title.rsplit_once('.').is_some_and(|(stem, ext)| {
        !stem.is_empty() && EXTENSIONS.iter().any(|e| ext.eq_ignore_ascii_case(e))
    })
}

/// XML namespace bindings seen so far. Scoping is not tracked: XMP packets
/// do not rebind prefixes in practice.
#[derive(Default)]
struct Namespaces(HashMap<String, String>);

impl Namespaces {
    fn declare(&mut self, attrs: &[(String, String)]) {
        for (k, v) in attrs {
            if k == "xmlns" {
                self.0.insert(String::new(), v.clone());
            } else if let Some(p) = k.strip_prefix("xmlns:") {
                self.0.insert(p.to_owned(), v.clone());
            }
        }
    }

    /// Local part of `name` if its namespace starts with `uri`, or if its
    /// prefix is undeclared but is the `usual` one.
    fn local<'a>(&self, name: &'a str, uri: &str, usual: &str) -> Option<&'a str> {
        let (prefix, local) = name.split_once(':').unwrap_or(("", name));
        let matches = match self.0.get(prefix) {
            Some(bound) => bound.starts_with(uri),
            None => prefix == usual,
        };
        matches.then_some(local)
    }

    fn property(&self, name: &str) -> Option<&'static str> {
        match self.local(name, "http://purl.org/dc/", "dc")? {
            "title" => Some("title"),
            "creator" => Some("creator"),
            "publisher" => Some("publisher"),
            "subject" => Some("subject"),
            _ => None,
        }
    }

    fn is_rdf(&self, name: &str, local: &str) -> bool {
        self.local(name, "http://www.w3.org/1999/02/22-rdf-syntax-ns#", "rdf") == Some(local)
    }
}

/// Values of a Dublin Core property, each with its language if given.
fn parse_xmp(src: &str) -> Meta {
    let mut titles: Vec<(bool, String)> = Vec::new(); // (is x-default, value)
    let (mut creators, mut publishers, mut subjects) = (Vec::new(), Vec::new(), Vec::new());
    let mut prop: Option<&'static str> = None;
    let mut text = String::new();
    let mut is_default = false;

    let mut ns = Namespaces::default();
    let mut store = |prop: &str, default: bool, value: &str| match prop {
        "title" => {
            if let Some(v) = clean(value) {
                titles.push((default, v));
            }
        }
        "creator" => push_unique(&mut creators, value),
        "publisher" => push_unique(&mut publishers, value),
        _ => push_unique(&mut subjects, value),
    };

    for ev in xml::Reader::new(src) {
        match ev {
            Event::Start { name, attrs, empty } => {
                ns.declare(&attrs);
                if ns.is_rdf(&name, "Description") {
                    // Abbreviated form: properties as attributes.
                    for (k, v) in &attrs {
                        // Unprefixed attributes have no namespace.
                        if let Some(p) = ns.property(k).filter(|_| k.contains(':')) {
                            store(p, false, v);
                        }
                    }
                } else if let Some(p) = ns.property(&name).filter(|_| !empty) {
                    prop = Some(p);
                    text.clear();
                    is_default = false;
                } else if ns.is_rdf(&name, "li") {
                    text.clear();
                    is_default = attr(&attrs, "xml:lang") == Some("x-default");
                }
            }
            Event::Text(t) => {
                if prop.is_some() {
                    text.push_str(&t);
                }
            }
            Event::End(name) => {
                let Some(p) = prop else { continue };
                let closes = ns.property(&name) == Some(p);
                if ns.is_rdf(&name, "li") || closes {
                    store(p, is_default, &text);
                    text.clear();
                }
                if closes {
                    prop = None;
                }
            }
        }
    }
    let title = titles
        .iter()
        .find(|t| t.0)
        .or_else(|| titles.first())
        .map(|t| t.1.clone());
    Meta {
        title,
        authors: creators,
        publisher: publishers.into_iter().next(),
        categories: subjects,
        note: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xmp() {
        let m = parse_xmp(
            r#"<x:xmpmeta><rdf:RDF><rdf:Description>
            <dc:title><rdf:Alt><rdf:li xml:lang="fr">Titre</rdf:li><rdf:li xml:lang="x-default">Title</rdf:li></rdf:Alt></dc:title>
            <dc:creator><rdf:Seq><rdf:li>A</rdf:li><rdf:li>B</rdf:li></rdf:Seq></dc:creator>
            <dc:publisher><rdf:Bag><rdf:li>P</rdf:li></rdf:Bag></dc:publisher>
            <dc:subject><rdf:Bag><rdf:li>S</rdf:li></rdf:Bag></dc:subject>
            <xmpMM:History><rdf:Seq><rdf:li>zzz</rdf:li></rdf:Seq></xmpMM:History>
            </rdf:Description></rdf:RDF></x:xmpmeta>"#,
        );
        assert_eq!(m.title.as_deref(), Some("Title"));
        assert_eq!(m.authors, ["A", "B"]);
        assert_eq!(m.publisher.as_deref(), Some("P"));
        assert_eq!(m.categories, ["S"]);
    }

    #[test]
    fn xmp_unusual_prefixes() {
        let m = parse_xmp(
            r#"<r:RDF xmlns:r="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><r:Description xmlns:d="http://purl.org/dc/elements/1.1/">
            <d:publisher><r:Bag><r:li>P</r:li></r:Bag></d:publisher>
            <z:title xmlns:z="http://example.com/">no</z:title></r:Description></r:RDF>"#,
        );
        assert_eq!(m.publisher.as_deref(), Some("P"));
        assert_eq!(m.title, None);
    }

    #[test]
    fn file_names() {
        assert!(is_file_name("431731_Print.indd") && is_file_name("x.PDF"));
        assert!(!is_file_name("ASP.NET") && !is_file_name("Vol. 2") && !is_file_name("PDF"));
    }

    #[test]
    fn xmp_plain_and_attributes() {
        let m = parse_xmp(r#"<rdf:Description dc:title="T"><dc:creator>A</dc:creator></rdf:Description>"#);
        assert_eq!(m.title.as_deref(), Some("T"));
        assert_eq!(m.authors, ["A"]);
    }
}
