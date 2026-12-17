//! Parallel directory walk and metadata extraction over one shared work stack.

use crate::{epub, pdf, Book, Format};
use std::fs;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::{Condvar, Mutex};
use std::thread;

enum Task {
    Dir(PathBuf),
    File(PathBuf, Format),
}

struct State {
    stack: Vec<Task>,
    /// Tasks queued or running; the scan is complete when this reaches zero.
    pending: usize,
}

struct Queue {
    state: Mutex<State>,
    wake: Condvar,
}

impl Queue {
    fn next(&self) -> Option<Task> {
        let mut st = self.state.lock().unwrap();
        loop {
            if let Some(t) = st.stack.pop() {
                return Some(t);
            }
            if st.pending == 0 {
                return None;
            }
            st = self.wake.wait(st).unwrap();
        }
    }

    /// Queue `new` tasks and mark the current one finished.
    fn finish(&self, new: Vec<Task>) {
        let mut st = self.state.lock().unwrap();
        st.pending = st.pending + new.len() - 1;
        let wake = !new.is_empty() || st.pending == 0;
        st.stack.extend(new);
        if wake {
            self.wake.notify_all();
        }
    }
}

#[derive(Default)]
pub struct Scan {
    pub books: Vec<Book>,
    pub errors: Vec<String>,
}

pub fn scan(root: PathBuf, threads: usize) -> Scan {
    let queue = Queue {
        state: Mutex::new(State { stack: vec![Task::Dir(root)], pending: 1 }),
        wake: Condvar::new(),
    };
    let mut total = Scan::default();
    thread::scope(|s| {
        let workers: Vec<_> = (0..threads).map(|_| s.spawn(|| worker(&queue))).collect();
        for w in workers {
            match w.join() {
                Ok(part) => {
                    total.books.extend(part.books);
                    total.errors.extend(part.errors);
                }
                Err(_) => total.errors.push("a worker thread failed".into()),
            }
        }
    });
    total
}

fn worker(queue: &Queue) -> Scan {
    let mut res = Scan::default();
    while let Some(task) = queue.next() {
        let mut new = Vec::new();
        match task {
            Task::Dir(p) => list_dir(&p, &mut new, &mut res.errors),
            Task::File(path, format) => {
                let meta = catch_unwind(AssertUnwindSafe(|| match format {
                    Format::Epub => epub::read(&path),
                    Format::Pdf => pdf::read(&path),
                }))
                .unwrap_or_else(|_| Err("internal error: parser panicked".into()));
                res.books.push(Book { path, format, meta });
            }
        }
        queue.finish(new);
    }
    res
}

fn list_dir(dir: &Path, new: &mut Vec<Task>, errors: &mut Vec<String>) {
    let entries = match fs::read_dir(dir) {
        Ok(e) => e,
        Err(e) => return errors.push(format!("{}: {e}", dir.display())),
    };
    let mut files = Vec::new();
    for entry in entries {
        let entry = match entry {
            Ok(e) => e,
            Err(e) => {
                errors.push(format!("{}: {e}", dir.display()));
                continue;
            }
        };
        let path = entry.path();
        let Ok(ft) = entry.file_type() else { continue };
        if ft.is_dir() {
            new.push(Task::Dir(path));
        } else if let Some(f) = format_of(&path) {
            // Symlinks must lead to a regular file; FIFOs and devices are skipped.
            if ft.is_file() || (ft.is_symlink() && path.is_file()) {
                files.push(Task::File(path, f));
            }
        }
    }
    // Files go on top of the LIFO stack so they drain before we go deeper.
    new.append(&mut files);
}

fn format_of(path: &Path) -> Option<Format> {
    let ext = path.extension()?.to_str()?;
    if ext.eq_ignore_ascii_case("epub") {
        Some(Format::Epub)
    } else if ext.eq_ignore_ascii_case("pdf") {
        Some(Format::Pdf)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extensions() {
        assert_eq!(format_of(Path::new("a.EPUB")), Some(Format::Epub));
        assert_eq!(format_of(Path::new("a.Pdf")), Some(Format::Pdf));
        assert_eq!(format_of(Path::new("a.pdf.bak")), None);
        assert_eq!(format_of(Path::new("pdf")), None);
    }
}
