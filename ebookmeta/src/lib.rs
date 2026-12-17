//! ePub and PDF metadata, cover and text extraction, shared by the
//! `ebooklist` command and other programs.

pub mod dedup;
pub mod epub;
pub mod html;
pub mod json;
pub mod pdf;
pub mod text;
pub mod walk;
pub mod xml;
pub mod zip;

use std::path::PathBuf;

/// Metadata extracted from one book.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct Meta {
    pub title: Option<String>,
    pub authors: Vec<String>,
    pub publisher: Option<String>,
    pub categories: Vec<String>,
    /// Why metadata is missing although the file itself was readable.
    pub note: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Format {
    Epub,
    Pdf,
}

impl Format {
    pub fn name(self) -> &'static str {
        match self {
            Format::Epub => "epub",
            Format::Pdf => "pdf",
        }
    }
}

pub struct Book {
    pub path: PathBuf,
    pub format: Format,
    pub meta: Result<Meta, String>,
}
