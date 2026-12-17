//! Drop PDFs that duplicate an ePub.

use crate::{Book, Format, Meta};
use std::collections::{BTreeSet, HashSet};
use std::path::{Path, PathBuf};

/// Remove each PDF for which a readable ePub either has the same name in the
/// same directory, or has the same title and authors.
pub fn prefer_epub(books: &mut Vec<Book>) {
    let mut names = HashSet::new();
    let mut works = HashSet::new();
    for b in books.iter().filter(|b| b.format == Format::Epub) {
        // An unreadable ePub is no substitute for a PDF.
        if let Ok(m) = &b.meta {
            names.insert(name_key(&b.path));
            works.extend(work_key(m));
        }
    }
    books.retain(|b| {
        b.format != Format::Pdf
            || !(names.contains(&name_key(&b.path))
                || b.meta.as_ref().ok().and_then(work_key).is_some_and(|k| works.contains(&k)))
    });
}

fn name_key(p: &Path) -> (Option<PathBuf>, String) {
    let stem = p.file_stem().unwrap_or_default().to_string_lossy().to_lowercase();
    (p.parent().map(Path::to_path_buf), stem)
}

fn words(s: &str) -> impl Iterator<Item = String> + '_ {
    s.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(str::to_lowercase)
}

/// Title and the set of author words, so "Doe, Jane" equals "Jane Doe". None
/// when either is missing or a placeholder, as unrelated books would match.
fn work_key(m: &Meta) -> Option<(String, BTreeSet<String>)> {
    let title = words(m.title.as_deref()?).collect::<Vec<_>>();
    let authors: BTreeSet<String> = m.authors.iter().flat_map(|a| words(a)).collect();
    let placeholder = |s: &str| matches!(s, "unknown" | "untitled");
    if title.is_empty()
        || authors.is_empty()
        || title.iter().all(|w| placeholder(w))
        || authors.iter().all(|w| placeholder(w))
        || title.iter().all(|w| authors.contains(w))
    {
        return None;
    }
    Some((title.join(" "), authors))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn book(path: &str, title: &str, author: &str) -> Book {
        let format = if path.ends_with("pdf") { Format::Pdf } else { Format::Epub };
        let meta = Meta {
            title: Some(title.into()),
            authors: vec![author.into()],
            ..Meta::default()
        };
        Book { path: path.into(), format, meta: Ok(meta) }
    }

    fn kept(mut v: Vec<Book>) -> Vec<String> {
        prefer_epub(&mut v);
        v.iter().map(|b| b.path.to_string_lossy().into_owned()).collect()
    }

    #[test]
    fn by_name_and_by_work() {
        let v = vec![
            book("a/x.epub", "One", "Jane Doe"),
            book("a/X.pdf", "different", "Other"),
            book("b/x.pdf", "different", "Other"),
            book("c/y.pdf", "ONE", "Doe, Jane"),
            book("c/z.pdf", "One", "John Roe"),
        ];
        assert_eq!(kept(v), ["a/x.epub", "b/x.pdf", "c/z.pdf"]);
    }

    #[test]
    fn placeholders_and_broken_epubs_do_not_match() {
        let mut bad = book("a/x.epub", "T", "A");
        bad.meta = Err("broken".into());
        let v = vec![
            bad,
            book("a/x.pdf", "T", "A"),
            book("b/1.epub", "Unknown", "Jane"),
            book("c/2.pdf", "Unknown", "Jane"),
            book("b/3.epub", "Jane Doe", "Jane Doe"),
            book("c/4.pdf", "Jane Doe", "Jane Doe"),
        ];
        assert_eq!(kept(v).len(), 6);
    }

    #[test]
    fn keeps_several_epubs() {
        let v = vec![book("a/x.epub", "T", "A"), book("b/y.epub", "T", "A")];
        assert_eq!(kept(v).len(), 2);
    }
}
