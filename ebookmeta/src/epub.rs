//! ePub 2 and 3 metadata, cover image and chapter text.

use crate::html;
use crate::text::{clean, push_unique};
use crate::xml::{self, attr, local, Event};
use crate::zip::Archive;
use crate::Meta;
use std::path::Path;

pub fn read(path: &Path) -> Result<Meta, String> {
    Ok(Epub::open(path)?.meta())
}

/// An open ePub: its archive and package document.
pub struct Epub {
    zip: Archive,
    /// Directory of the package document inside the archive, with a
    /// trailing slash, or empty.
    base: String,
    opf: String,
}

/// One spine item's text.
pub struct Chapter {
    /// Archive path of the content document.
    pub href: String,
    /// Paragraphs separated by blank lines.
    pub text: String,
}

struct Item {
    id: String,
    /// Resolved archive path.
    href: String,
    media_type: String,
    properties: String,
}

impl Epub {
    pub fn open(path: &Path) -> Result<Epub, String> {
        let zip = Archive::open(path)?;
        let opf = match zip.read("META-INF/container.xml") {
            Ok(c) => rootfile(&xml::decode(&c)),
            Err(_) => None,
        };
        let opf = opf
            .or_else(|| zip.find(|n| n.to_ascii_lowercase().ends_with(".opf")).map(str::to_owned))
            .ok_or("no package document")?;
        let data = zip.read(&opf).or_else(|e| zip.read(&percent_decode(&opf)).map_err(|_| e))?;
        let base = opf.rfind('/').map_or(String::new(), |i| opf[..=i].to_owned());
        Ok(Epub { zip, base, opf: xml::decode(&data) })
    }

    pub fn meta(&self) -> Meta {
        parse_opf(&self.opf)
    }

    /// The cover image and its MIME type, recognised by content, not by name.
    pub fn cover(&self) -> Option<(Vec<u8>, &'static str)> {
        let items = manifest(&self.opf, &self.base);
        let image = |i: &&Item| i.media_type.starts_with("image/");
        let load = |href: &str| {
            let data = self.zip.read(href).ok()?;
            image_type(&data).map(|t| (data, t))
        };
        // EPUB 3
        if let Some(c) = items
            .iter()
            .find(|i| i.properties.split_whitespace().any(|p| p == "cover-image"))
            .and_then(|i| load(&i.href))
        {
            return Some(c);
        }
        // EPUB 2: <meta name="cover" content="ID">; some tools put an href there.
        let cover_meta = metadata_elements(&self.opf).into_iter().find_map(|e| {
            (e.name == "meta" && e.attr("name").is_some_and(|n| n.eq_ignore_ascii_case("cover")))
                .then(|| e.attr("content").map(str::to_owned))
                .flatten()
        });
        if let Some(id) = cover_meta {
            let href = resolve(&self.base, &id);
            if let Some(c) = items
                .iter()
                .find(|i| i.id == id || i.href == href)
                .and_then(|i| load(&i.href))
            {
                return Some(c);
            }
        }
        // The guide's cover page: its first image.
        for (kind, href) in guide(&self.opf, &self.base) {
            if !kind.eq_ignore_ascii_case("cover") {
                continue;
            }
            let Ok(page) = self.zip.read(&href) else { continue };
            let dir = href.rfind('/').map_or(String::new(), |i| href[..=i].to_owned());
            if let Some(c) = html::first_image(&xml::decode(&page))
                .and_then(|src| load(&resolve(&dir, &src)))
            {
                return Some(c);
            }
        }
        items
            .iter()
            .filter(image)
            .find(|i| {
                i.id.to_ascii_lowercase().contains("cover")
                    || i.href.to_ascii_lowercase().contains("cover")
            })
            .and_then(|i| load(&i.href))
    }

    /// Text of the spine's content documents in reading order. Unreadable
    /// documents and those without text are left out.
    pub fn chapters(&self) -> Vec<Chapter> {
        let items = manifest(&self.opf, &self.base);
        let mut out = Vec::new();
        for idref in spine(&self.opf) {
            let Some(item) = items.iter().find(|i| i.id == idref) else { continue };
            let is_html = matches!(
                item.media_type.as_str(),
                "application/xhtml+xml" | "text/html" | "application/xml" | "text/xml"
            );
            if !is_html || item.properties.split_whitespace().any(|p| p == "nav") {
                continue;
            }
            let Ok(data) = self.zip.read(&item.href) else { continue };
            let text = html::text(&xml::decode(&data));
            if !text.is_empty() {
                out.push(Chapter { href: item.href.clone(), text });
            }
        }
        out
    }
}

/// MIME type from an image's magic number.
pub fn image_type(b: &[u8]) -> Option<&'static str> {
    if b.starts_with(b"\xff\xd8\xff") {
        Some("image/jpeg")
    } else if b.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("image/png")
    } else if b.starts_with(b"GIF8") {
        Some("image/gif")
    } else if b.len() > 12 && b.starts_with(b"RIFF") && &b[8..12] == b"WEBP" {
        Some("image/webp")
    } else {
        None
    }
}

/// Resolve `href` against archive directory `base`: drop the fragment,
/// percent-decode, and fold `.` and `..` segments.
fn resolve(base: &str, href: &str) -> String {
    let href = href.split('#').next().unwrap_or("");
    let href = percent_decode(href);
    let joined = if let Some(abs) = href.strip_prefix('/') {
        abs.to_owned()
    } else {
        format!("{base}{href}")
    };
    let mut parts: Vec<&str> = Vec::new();
    for seg in joined.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            s => parts.push(s),
        }
    }
    parts.join("/")
}

/// Start tags (name, attributes) of the direct children of `<section>`.
fn section_children(opf: &str, section: &str) -> Vec<(String, Vec<(String, String)>)> {
    let mut out = Vec::new();
    let mut inside = false;
    for ev in xml::Reader::new(opf) {
        match ev {
            Event::Start { name, attrs, .. } => {
                let l = local(&name).to_ascii_lowercase();
                if l == section {
                    inside = true;
                } else if inside {
                    out.push((l, attrs));
                }
            }
            Event::End(name) if inside && local(&name).eq_ignore_ascii_case(section) => break,
            _ => {}
        }
    }
    out
}

fn manifest(opf: &str, base: &str) -> Vec<Item> {
    section_children(opf, "manifest")
        .into_iter()
        .filter(|(n, _)| n == "item")
        .filter_map(|(_, a)| {
            Some(Item {
                id: attr(&a, "id")?.to_owned(),
                href: resolve(base, attr(&a, "href")?),
                media_type: attr(&a, "media-type").unwrap_or("").trim().to_ascii_lowercase(),
                properties: attr(&a, "properties").unwrap_or("").to_owned(),
            })
        })
        .collect()
}

fn spine(opf: &str) -> Vec<String> {
    section_children(opf, "spine")
        .into_iter()
        .filter(|(n, _)| n == "itemref")
        .filter_map(|(_, a)| attr(&a, "idref").map(str::to_owned))
        .collect()
}

/// (type, resolved href) of the guide's references.
fn guide(opf: &str, base: &str) -> Vec<(String, String)> {
    section_children(opf, "guide")
        .into_iter()
        .filter(|(n, _)| n == "reference")
        .filter_map(|(_, a)| Some((attr(&a, "type")?.to_owned(), resolve(base, attr(&a, "href")?))))
        .collect()
}

fn rootfile(container: &str) -> Option<String> {
    let mut first = None;
    for ev in xml::Reader::new(container) {
        let Event::Start { name, attrs, .. } = ev else { continue };
        if local(&name) != "rootfile" {
            continue;
        }
        let Some(p) = attr(&attrs, "full-path") else { continue };
        let p = p.trim_start_matches('/').to_owned();
        if attr(&attrs, "media-type") == Some("application/oebps-package+xml") {
            return Some(p);
        }
        first.get_or_insert(p);
    }
    first
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut o = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        let hex = |c: u8| (c as char).to_digit(16);
        if b[i] == b'%' && i + 2 < b.len() {
            if let (Some(h), Some(l)) = (hex(b[i + 1]), hex(b[i + 2])) {
                o.push((h * 16 + l) as u8);
                i += 3;
                continue;
            }
        }
        o.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&o).into_owned()
}

struct Element {
    name: String,
    attrs: Vec<(String, String)>,
    text: String,
}

impl Element {
    fn attr(&self, name: &str) -> Option<&str> {
        attr(&self.attrs, name)
    }
}

/// The leaf elements of <metadata> with their text.
fn metadata_elements(opf: &str) -> Vec<Element> {
    let mut out: Vec<Element> = Vec::new();
    let mut inside = false;
    let mut open: Option<(Element, u32)> = None;
    for ev in xml::Reader::new(opf) {
        match ev {
            Event::Start { name, attrs, empty } => {
                let l = local(&name).to_ascii_lowercase();
                if let Some((_, depth)) = &mut open {
                    // Markup inside a value: keep its text.
                    if !empty {
                        *depth += 1;
                    }
                } else if l == "metadata" {
                    inside = true;
                } else if inside && !matches!(l.as_str(), "dc-metadata" | "x-metadata") {
                    let e = Element { name: l, attrs, text: String::new() };
                    if empty {
                        out.push(e);
                    } else {
                        open = Some((e, 0));
                    }
                }
            }
            Event::Text(t) => {
                if let Some((e, _)) = &mut open {
                    e.text.push_str(&t);
                }
            }
            Event::End(name) => match open.take() {
                Some((e, 0)) => out.push(e),
                Some((e, d)) => open = Some((e, d - 1)),
                None if local(&name).eq_ignore_ascii_case("metadata") => break,
                None => {}
            },
        }
    }
    out
}

fn parse_opf(opf: &str) -> Meta {
    let els = metadata_elements(opf);
    // EPUB 3: <meta refines="#id" property="prop">value</meta>
    let refined = |e: &Element, prop: &str| -> Option<String> {
        let id = e.attr("id")?;
        els.iter()
            .find(|m| {
                m.name == "meta"
                    && m.attr("property") == Some(prop)
                    && m.attr("refines").and_then(|r| r.strip_prefix('#')) == Some(id)
            })
            .and_then(|m| clean(&m.text))
    };
    let named = |n: &'static str| els.iter().filter(move |e| e.name == n);

    let title = named("title")
        .find(|e| refined(e, "title-type").as_deref() == Some("main"))
        .and_then(|e| clean(&e.text))
        .or_else(|| named("title").find_map(|e| clean(&e.text)));

    // Prefer real authors over illustrators, translators and the like.
    let (mut authors, mut everyone) = (Vec::new(), Vec::new());
    for e in named("creator") {
        let role = e
            .attrs
            .iter()
            .find(|(k, _)| local(k) == "role")
            .map(|(_, v)| v.clone())
            .or_else(|| refined(e, "role"));
        push_unique(&mut everyone, &e.text);
        if role.is_none_or(|r| r.trim().is_empty() || r.trim().eq_ignore_ascii_case("aut")) {
            push_unique(&mut authors, &e.text);
        }
    }
    if authors.is_empty() {
        authors = everyone;
    }

    let publisher = named("publisher").find_map(|e| clean(&e.text));
    let mut categories = Vec::new();
    for e in named("subject") {
        push_unique(&mut categories, &e.text);
    }
    Meta { title, authors, publisher, categories, note: None }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn epub2() {
        let m = parse_opf(
            r#"<package><metadata xmlns:opf="x"><dc-metadata>
            <dc:title>A &amp; B</dc:title>
            <dc:creator opf:role="ill">Artist</dc:creator>
            <dc:creator opf:role="aut">Jane  Doe</dc:creator>
            <dc:publisher>Pub</dc:publisher>
            <dc:subject>X</dc:subject><dc:subject>Y</dc:subject><dc:subject>X</dc:subject>
            <dc:description/></dc-metadata></metadata>
            <manifest><title>no</title></manifest></package>"#,
        );
        assert_eq!(m.title.as_deref(), Some("A & B"));
        assert_eq!(m.authors, ["Jane Doe"]);
        assert_eq!(m.publisher.as_deref(), Some("Pub"));
        assert_eq!(m.categories, ["X", "Y"]);
    }

    #[test]
    fn epub3_refinements() {
        let m = parse_opf(
            r##"<metadata><dc:title id="s">Sub</dc:title><dc:title id="t">Main</dc:title>
            <meta refines="#t" property="title-type">main</meta>
            <dc:creator id="c">Tr</dc:creator><meta refines="#c" property="role">trl</meta>
            <dc:creator>Au</dc:creator></metadata>"##,
        );
        assert_eq!(m.title.as_deref(), Some("Main"));
        assert_eq!(m.authors, ["Au"]);
    }

    #[test]
    fn hrefs() {
        assert_eq!(resolve("OEBPS/", "Text/c%201.xhtml#p3"), "OEBPS/Text/c 1.xhtml");
        assert_eq!(resolve("OEBPS/Text/", "../Images/./c.jpg"), "OEBPS/Images/c.jpg");
        assert_eq!(resolve("OEBPS/", "/x.jpg"), "x.jpg");
        assert_eq!(resolve("", "a.jpg"), "a.jpg");
    }

    #[test]
    fn package_sections() {
        let opf = r#"<package><metadata><meta name="cover" content="ci"/></metadata>
            <manifest><item id="ci" href="img/c.jpg" media-type="image/jpeg"/>
            <item id="n" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>
            <item id="c1" href="t/1.xhtml" media-type="application/xhtml+xml"/></manifest>
            <spine toc="ncx"><itemref idref="n"/><itemref idref="c1" linear="yes"/></spine>
            <guide><reference type="cover" href="t/cover.xhtml#x"/></guide></package>"#;
        let items = manifest(opf, "O/");
        assert_eq!(items.len(), 3);
        assert_eq!(items[0].href, "O/img/c.jpg");
        assert_eq!(items[1].properties, "nav");
        assert_eq!(spine(opf), ["n", "c1"]);
        assert_eq!(guide(opf, "O/"), [("cover".to_owned(), "O/t/cover.xhtml".to_owned())]);
        // The metadata parser is unaffected by the other sections.
        assert_eq!(parse_opf(opf).title, None);
    }

    #[test]
    fn image_magic() {
        assert_eq!(image_type(b"\xff\xd8\xff\xe0rest"), Some("image/jpeg"));
        assert_eq!(image_type(b"\x89PNG\r\n\x1a\nrest"), Some("image/png"));
        assert_eq!(image_type(b"<svg/>"), None);
    }

    #[test]
    fn container() {
        assert_eq!(
            rootfile("<container><rootfiles><rootfile full-path='x.pdf' media-type='application/pdf'/><rootfile full-path='O/c.opf' media-type='application/oebps-package+xml'/></rootfiles></container>"),
            Some("O/c.opf".into())
        );
        assert_eq!(percent_decode("a%20b%"), "a b%");
    }
}
