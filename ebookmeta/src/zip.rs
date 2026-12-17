//! Just enough of the ZIP format to read named members of an ePub.

use miniz_oxide::inflate::decompress_to_vec_with_limit;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

const MAX_DIRECTORY: u64 = 32 << 20;
/// Package documents are small; this bounds memory on hostile input.
const MAX_MEMBER: usize = 16 << 20;

struct Entry {
    name: String,
    method: u16,
    encrypted: bool,
    size: u64,
    offset: u64,
}

pub struct Archive {
    file: File,
    entries: Vec<Entry>,
}

fn le16(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

fn le32(b: &[u8], at: usize) -> u64 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]) as u64
}

impl Archive {
    pub fn open(path: &Path) -> Result<Archive, String> {
        let file = File::open(path).map_err(|e| e.to_string())?;
        let len = file.metadata().map_err(|e| e.to_string())?.len();
        let tail_len = len.min(22 + 65535);
        let mut tail = vec![0; tail_len as usize];
        file.read_exact_at(&mut tail, len - tail_len).map_err(|e| e.to_string())?;

        let not_zip = "not a valid ePub (no ZIP directory)";
        let at = (0..=tail.len().checked_sub(22).ok_or(not_zip)?)
            .rev()
            .find(|&i| tail[i..].starts_with(b"PK\x05\x06"))
            .ok_or(not_zip)?;
        let (size, offset) = (le32(&tail, at + 12), le32(&tail, at + 16));
        if offset == u32::MAX as u64 {
            return Err("ZIP64 archives are not supported".into());
        }
        if size > MAX_DIRECTORY {
            return Err("ZIP directory too large".into());
        }
        let eocd = len - tail_len + at as u64;
        let start = eocd.checked_sub(size).ok_or("corrupt ZIP directory")?;
        // Non-zero when something was prepended to the archive.
        let base = start.checked_sub(offset).ok_or("corrupt ZIP directory")?;
        let mut dir = vec![0; size as usize];
        file.read_exact_at(&mut dir, start).map_err(|e| e.to_string())?;

        let mut entries = Vec::new();
        let mut d = &dir[..];
        while d.len() >= 46 && d.starts_with(b"PK\x01\x02") {
            let n = le16(d, 28) as usize;
            let total = 46 + n + le16(d, 30) as usize + le16(d, 32) as usize;
            if total > d.len() {
                return Err("truncated ZIP directory".into());
            }
            entries.push(Entry {
                name: String::from_utf8_lossy(&d[46..46 + n]).into_owned(),
                method: le16(d, 10),
                encrypted: le16(d, 8) & 1 != 0,
                size: le32(d, 20),
                offset: base + le32(d, 42),
            });
            d = &d[total..];
        }
        Ok(Archive { file, entries })
    }

    /// First member whose name satisfies `pred`.
    pub fn find(&self, pred: impl Fn(&str) -> bool) -> Option<&str> {
        self.entries.iter().map(|e| e.name.as_str()).find(|n| pred(n))
    }

    /// Read a member by name, falling back to a case-insensitive match.
    pub fn read(&self, name: &str) -> Result<Vec<u8>, String> {
        let e = self
            .entries
            .iter()
            .find(|e| e.name == name)
            .or_else(|| self.entries.iter().find(|e| e.name.eq_ignore_ascii_case(name)))
            .ok_or_else(|| format!("missing {name}"))?;
        if e.encrypted {
            return Err(format!("{name} is encrypted"));
        }
        if e.size > MAX_MEMBER as u64 {
            return Err(format!("{name} is too large"));
        }
        let mut h = [0; 30];
        self.file.read_exact_at(&mut h, e.offset).map_err(|e| e.to_string())?;
        if !h.starts_with(b"PK\x03\x04") {
            return Err("corrupt ZIP member header".into());
        }
        let start = e.offset + 30 + le16(&h, 26) as u64 + le16(&h, 28) as u64;
        let mut raw = vec![0; e.size as usize];
        self.file.read_exact_at(&mut raw, start).map_err(|e| e.to_string())?;
        match e.method {
            0 => Ok(raw),
            8 => decompress_to_vec_with_limit(&raw, MAX_MEMBER)
                .map_err(|_| format!("{name}: decompression failed")),
            m => Err(format!("{name}: unsupported compression method {m}")),
        }
    }
}
