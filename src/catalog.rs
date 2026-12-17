//! The book catalog: what was found in the library and how far each book
//! was indexed. Kept in memory and saved as `DATA/books.json`.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    /// Found but not yet indexed.
    Pending,
    Indexed,
    /// Readable, but with no extractable text, such as a scan or a comic.
    NoText,
    Error,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Entry {
    pub id: String,
    pub path: PathBuf,
    /// "epub" or "pdf".
    pub format: String,
    pub title: Option<String>,
    pub authors: Vec<String>,
    pub publisher: Option<String>,
    pub categories: Vec<String>,
    pub size: u64,
    /// Modification time, seconds since the epoch.
    pub mtime: i64,
    pub status: Status,
    pub error: Option<String>,
    /// File name in `DATA/covers`.
    pub cover: Option<String>,
    pub chunks: u32,
}

impl Entry {
    pub fn display_title(&self) -> String {
        self.title.clone().unwrap_or_else(|| {
            self.path.file_stem().map_or("(untitled)".into(), |s| s.to_string_lossy().into_owned())
        })
    }
}

#[derive(Default)]
pub struct Catalog {
    pub books: BTreeMap<String, Entry>,
}

/// Stable book id: 64-bit FNV-1a of the path, in hex.
pub fn book_id(path: &Path) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in path.as_os_str().as_encoded_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    format!("{h:016x}")
}

impl Catalog {
    pub fn load(file: &Path) -> Result<Catalog, String> {
        match fs::read(file) {
            Ok(data) => {
                let list: Vec<Entry> = serde_json::from_slice(&data)
                    .map_err(|e| format!("{}: {e}", file.display()))?;
                Ok(Catalog { books: list.into_iter().map(|e| (e.id.clone(), e)).collect() })
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Catalog::default()),
            Err(e) => Err(format!("{}: {e}", file.display())),
        }
    }

    /// Write atomically: to a temporary file, synced, then renamed.
    pub fn save(&self, file: &Path) -> Result<(), String> {
        let tmp = file.with_extension("json.tmp");
        let list: Vec<&Entry> = self.books.values().collect();
        let data = serde_json::to_vec_pretty(&list).map_err(|e| e.to_string())?;
        let write = || -> std::io::Result<()> {
            let mut f = fs::File::create(&tmp)?;
            f.write_all(&data)?;
            f.sync_all()?;
            fs::rename(&tmp, file)
        };
        write().map_err(|e| format!("{}: {e}", file.display()))
    }

    pub fn count(&self, status: Status) -> usize {
        self.books.values().filter(|e| e.status == status).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_are_stable() {
        assert_eq!(book_id(Path::new("/a/b.epub")), book_id(Path::new("/a/b.epub")));
        assert_ne!(book_id(Path::new("/a/b.epub")), book_id(Path::new("/a/c.epub")));
        assert_eq!(book_id(Path::new("")), "cbf29ce484222325");
    }

    #[test]
    fn save_and_load() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("books.json");
        assert!(Catalog::load(&file).unwrap().books.is_empty());
        let mut c = Catalog::default();
        let e = Entry {
            id: "x".into(),
            path: "/b/é.pdf".into(),
            format: "pdf".into(),
            title: None,
            authors: vec!["A".into()],
            publisher: None,
            categories: vec![],
            size: 3,
            mtime: 4,
            status: Status::NoText,
            error: None,
            cover: Some("x.jpg".into()),
            chunks: 0,
        };
        c.books.insert("x".into(), e);
        c.save(&file).unwrap();
        let c = Catalog::load(&file).unwrap();
        assert_eq!(c.books["x"].status, Status::NoText);
        assert_eq!(c.books["x"].display_title(), "é");
        assert!(!dir.path().join("books.json.tmp").exists());
    }
}
