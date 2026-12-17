//! Cover images: an ePub's own cover, or the first page of a PDF rendered
//! by Ghostscript. Stored as `DATA/covers/ID.EXT`.

use crate::extract::run;
use ebookmeta::epub::{image_type, Epub};
use std::fs;
use std::path::Path;
use std::process::Command;
use std::time::Duration;

const GS_TIMEOUT: Duration = Duration::from_secs(60);
/// Smaller files are taken to be failed renders.
const MIN_IMAGE: usize = 256;

pub fn extension(mime: &str) -> &'static str {
    match mime {
        "image/png" => "png",
        "image/gif" => "gif",
        "image/webp" => "webp",
        _ => "jpg",
    }
}

/// Make the cover of book `id`; returns its file name in `dir`.
pub fn make(id: &str, path: &Path, format: &str, dir: &Path) -> Result<Option<String>, String> {
    fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let data = match format {
        "epub" => match Epub::open(path)?.cover() {
            Some((data, _)) => data,
            None => return Ok(None),
        },
        _ => match render_pdf(path) {
            Ok(data) => data,
            // Locked or broken PDFs: no cover, but not a book error.
            Err(_) => return Ok(None),
        },
    };
    let Some(mime) = image_type(&data).filter(|_| data.len() >= MIN_IMAGE) else {
        return Ok(None);
    };
    let name = format!("{id}.{}", extension(mime));
    let tmp = dir.join(format!(".{name}.tmp"));
    fs::write(&tmp, &data)
        .and_then(|_| fs::rename(&tmp, dir.join(&name)))
        .map_err(|e| format!("cover {name}: {e}"))?;
    Ok(Some(name))
}

/// First page as a JPEG at 50 dpi: about 300x450 for a 6x9 inch book.
fn render_pdf(path: &Path) -> Result<Vec<u8>, String> {
    let mut cmd = Command::new("nice");
    cmd.args([
        "-n",
        "10",
        "gs",
        "-dSAFER",
        "-dBATCH",
        "-dNOPAUSE",
        "-dQUIET",
        "-sDEVICE=jpeg",
        "-dJPEGQ=80",
        "-r50",
        "-dUseCropBox",
        "-dFirstPage=1",
        "-dLastPage=1",
        "-dTextAlphaBits=4",
        "-dGraphicsAlphaBits=4",
        "-sOutputFile=-",
    ])
    .arg(path);
    run(cmd, GS_TIMEOUT, 16 << 20)
}

pub fn remove(dir: &Path, name: &str) {
    let _ = fs::remove_file(dir.join(name));
}
