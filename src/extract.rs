//! Book text: ePub chapters through `ebookmeta`, PDF pages through poppler's
//! `pdftotext`.

use ebookmeta::epub::Epub;
use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// A located piece of text: a PDF page or an ePub content document.
pub struct Section {
    /// "p.N" for PDF page N, or the archive path of an ePub document.
    pub loc: String,
    pub text: String,
}

/// Below this many characters per PDF page, or in a whole ePub, a book is
/// treated as having no text (a scan, a comic).
const MIN_PDF_CHARS_PER_PAGE: usize = 200;
const MIN_EPUB_CHARS: usize = 1000;

const PDFTOTEXT_TIMEOUT: Duration = Duration::from_secs(300);
const PDFTOTEXT_MAX_OUTPUT: usize = 256 << 20;

pub fn epub(path: &Path) -> Result<Vec<Section>, String> {
    let book = Epub::open(path)?;
    Ok(book
        .chapters()
        .into_iter()
        .map(|c| Section { loc: c.href, text: c.text })
        .collect())
}

pub fn pdf(path: &Path) -> Result<(Vec<Section>, usize), String> {
    let mut cmd = Command::new("nice");
    cmd.args(["-n", "10", "pdftotext", "-q", "-enc", "UTF-8", "-eol", "unix"])
        .arg(path)
        .arg("-");
    let out = run(cmd, PDFTOTEXT_TIMEOUT, PDFTOTEXT_MAX_OUTPUT)?;
    let text = String::from_utf8_lossy(&out);
    let pages: Vec<&str> = text.split('\x0c').collect();
    // pdftotext ends every page, the last included, with a form feed.
    let count = pages.len().saturating_sub(1).max(1);
    let sections = pages
        .iter()
        .enumerate()
        .filter_map(|(i, p)| {
            let t = join_lines(p);
            (!t.is_empty()).then(|| Section { loc: format!("p.{}", i + 1), text: t })
        })
        .collect();
    Ok((sections, count))
}

/// Whether the extracted text is worth indexing.
pub fn has_text(sections: &[Section], pdf_pages: Option<usize>) -> bool {
    let chars: usize = sections.iter().map(|s| s.text.chars().count()).sum();
    match pdf_pages {
        Some(pages) => chars >= MIN_PDF_CHARS_PER_PAGE * pages.max(1),
        None => chars >= MIN_EPUB_CHARS,
    }
}

/// Undo hard line wrapping: lines of a paragraph are joined, words split
/// by a hyphen at a line end are rejoined, and paragraphs (separated by
/// blank lines) are kept apart.
fn join_lines(page: &str) -> String {
    let mut out = String::new();
    for para in page.split("\n\n") {
        let mut p = String::new();
        for line in para.lines().map(str::trim).filter(|l| !l.is_empty()) {
            if p.ends_with('-')
                && p[..p.len() - 1].ends_with(char::is_alphabetic)
                && line.starts_with(char::is_lowercase)
            {
                p.pop();
            } else if !p.is_empty() {
                p.push(' ');
            }
            p.push_str(line);
        }
        if !p.is_empty() {
            if !out.is_empty() {
                out.push_str("\n\n");
            }
            out.push_str(&p);
        }
    }
    out
}

/// Run `cmd`, returning its standard output. It is killed after `timeout`;
/// output past `max` bytes is an error.
pub fn run(mut cmd: Command, timeout: Duration, max: usize) -> Result<Vec<u8>, String> {
    let name = cmd.get_program().to_string_lossy().into_owned();
    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("{name}: {e}"))?;
    let stdout = child.stdout.take().expect("piped");
    let reader = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let r = stdout.take(max as u64 + 1).read_to_end(&mut buf);
        r.map(|_| buf)
    });
    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(s)) => break s,
            Ok(None) if Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = reader.join();
                return Err(format!("{name}: timed out after {}s", timeout.as_secs()));
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(50)),
            Err(e) => return Err(format!("{name}: {e}")),
        }
    };
    let buf = reader
        .join()
        .map_err(|_| format!("{name}: reader failed"))?
        .map_err(|e| format!("{name}: {e}"))?;
    if buf.len() > max {
        let _ = child.kill();
        return Err(format!("{name}: output over {max} bytes"));
    }
    if !status.success() {
        return Err(format!("{name}: {status}"));
    }
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_joining() {
        assert_eq!(
            join_lines("  Title\n\nThe proto-\ncol works. Non-\nLinear\nend\n\n\n"),
            "Title\n\nThe protocol works. Non- Linear end"
        );
        assert_eq!(join_lines("\n \n"), "");
    }

    #[test]
    fn text_threshold() {
        let s = |n| vec![Section { loc: "p.1".into(), text: "x".repeat(n) }];
        assert!(has_text(&s(400), Some(2)));
        assert!(!has_text(&s(399), Some(2)));
        assert!(has_text(&s(1000), None));
        assert!(!has_text(&[], None));
    }

    #[test]
    fn subprocess_limits() {
        let mut c = Command::new("sh");
        c.args(["-c", "printf abc"]);
        assert_eq!(run(c, Duration::from_secs(5), 10).unwrap(), b"abc");
        let mut c = Command::new("sh");
        c.args(["-c", "printf abcdef"]);
        assert!(run(c, Duration::from_secs(5), 3).unwrap_err().contains("output over"));
        let mut c = Command::new("sleep");
        c.arg("10");
        assert!(run(c, Duration::from_millis(200), 3).unwrap_err().contains("timed out"));
        let mut c = Command::new("false");
        c.arg("x");
        assert!(run(c, Duration::from_secs(5), 3).is_err());
    }
}
