//! Background indexing: scan the library, compare with the catalog, and
//! extract, chunk, embed and store new or changed books.
//!
//! Extraction runs on a pool of CPU threads; embedding and storage run on
//! the indexer thread, which owns the GPU work. Unfinished books stay
//! `Pending` in the catalog and are redone at the next pass.

use crate::catalog::{book_id, Catalog, Entry, Status};
use crate::chunk;
use crate::covers;
use crate::embed::Embedder;
use crate::extract;
use crate::store::{Chunk, Store};
use ebookmeta::walk;
use std::collections::HashMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{sync_channel, Receiver};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant, UNIX_EPOCH};
use tokenizers::Tokenizer;
use tokio::runtime::Handle;

/// Passages embedded and stored per step. Search queries wait for the GPU
/// for at most one step.
const EMBED_STEP: usize = 256;
const SAVE_EVERY: Duration = Duration::from_secs(30);

pub struct Config {
    pub library: PathBuf,
    pub data: PathBuf,
    pub threads: usize,
}

impl Config {
    pub fn catalog_file(&self) -> PathBuf {
        self.data.join("books.json")
    }
    pub fn covers_dir(&self) -> PathBuf {
        self.data.join("covers")
    }
}

#[derive(Default, Clone)]
pub struct Progress {
    pub running: bool,
    pub phase: &'static str,
    pub total: usize,
    pub done: usize,
    pub chunks: u64,
    pub current: String,
    pub started: Option<Instant>,
    pub last_error: Option<String>,
}

pub struct Shared {
    pub config: Config,
    pub catalog: RwLock<Catalog>,
    pub progress: Mutex<Progress>,
    pub embedder: Mutex<Embedder>,
    pub tokenizer: Tokenizer,
    pub store: Store,
    pub stop: AtomicBool,
}

impl Shared {
    pub fn save_catalog(&self) {
        let cat = self.catalog.read().unwrap();
        if let Err(e) = cat.save(&self.config.catalog_file()) {
            eprintln!("bouquins: saving catalog: {e}");
        }
    }

    fn set_progress(&self, f: impl FnOnce(&mut Progress)) {
        f(&mut self.progress.lock().unwrap());
    }

    fn stopping(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
    }
}

/// Run a pass now if `initial`, then one per message on `requests`, until
/// the channel closes or a stop is requested.
pub fn run(shared: Arc<Shared>, rt: Handle, requests: Receiver<()>, initial: bool) {
    if initial {
        pass(&shared, &rt);
    }
    while requests.recv().is_ok() {
        if shared.stopping() {
            break;
        }
        // Requests that piled up during a pass are served by one pass.
        while requests.try_recv().is_ok() {}
        pass(&shared, &rt);
    }
}

fn pass(shared: &Shared, rt: &Handle) {
    shared.set_progress(|p| {
        *p = Progress {
            running: true,
            phase: "scanning",
            started: Some(Instant::now()),
            ..Default::default()
        }
    });
    let started = Instant::now();
    let todo = match sync_catalog(shared, rt) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("bouquins: scan failed: {e}");
            shared.set_progress(|p| {
                p.running = false;
                p.last_error = Some(e);
            });
            return;
        }
    };
    let total = todo.len();
    eprintln!("bouquins: {total} books to index");
    shared.set_progress(|p| {
        p.phase = "indexing";
        p.total = total;
    });
    index(shared, rt, todo);
    shared.save_catalog();
    shared.set_progress(|p| {
        p.running = false;
        p.phase = "idle";
    });
    eprintln!("bouquins: pass finished in {:.0?}", started.elapsed());
}

fn mtime(m: &std::fs::Metadata) -> i64 {
    m.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs() as i64)
}

/// Bring the catalog in line with the library. Returns the books to index.
fn sync_catalog(shared: &Shared, rt: &Handle) -> Result<Vec<(String, PathBuf, String)>, String> {
    let lib = &shared.config.library;
    if !lib.is_dir() {
        return Err(format!("{}: not a directory", lib.display()));
    }
    let scan = walk::scan(lib.clone(), shared.config.threads);
    for e in &scan.errors {
        eprintln!("bouquins: {e}");
    }
    let mut found: HashMap<String, Entry> = HashMap::new();
    for b in scan.books {
        let Ok(md) = std::fs::metadata(&b.path) else { continue };
        let id = book_id(&b.path);
        let (meta, error) = match b.meta {
            Ok(m) => (m, None),
            Err(e) => (Default::default(), Some(e)),
        };
        found.insert(
            id.clone(),
            Entry {
                id,
                path: b.path,
                format: b.format.name().to_owned(),
                title: meta.title,
                authors: meta.authors,
                publisher: meta.publisher,
                categories: meta.categories,
                size: md.len(),
                mtime: mtime(&md),
                status: if error.is_some() { Status::Error } else { Status::Pending },
                error,
                cover: None,
                chunks: 0,
            },
        );
    }

    let mut removed = Vec::new();
    let mut todo = Vec::new();
    {
        let mut cat = shared.catalog.write().unwrap();
        cat.books.retain(|id, e| {
            let keep = found.contains_key(id);
            if !keep {
                removed.push((id.clone(), e.cover.clone()));
            }
            keep
        });
        for (id, new) in found {
            match cat.books.get_mut(&id) {
                Some(old) if old.size == new.size && old.mtime == new.mtime => {
                    // Unchanged file; metadata may come from a newer reader.
                    old.title = new.title;
                    old.authors = new.authors;
                    old.publisher = new.publisher;
                    old.categories = new.categories;
                }
                _ => {
                    cat.books.insert(id, new);
                }
            }
        }
        for e in cat.books.values() {
            if e.status == Status::Pending {
                todo.push((e.id.clone(), e.path.clone(), e.format.clone()));
            }
        }
    }
    for (id, cover) in &removed {
        if let Err(e) = rt.block_on(shared.store.delete_book(id)) {
            eprintln!("bouquins: removing {id}: {e}");
        }
        if let Some(c) = cover {
            covers::remove(&shared.config.covers_dir(), c);
        }
    }
    if !removed.is_empty() {
        eprintln!("bouquins: removed {} books no longer in the library", removed.len());
    }
    shared.save_catalog();
    // ePubs first: they are cheaper and give results sooner.
    todo.sort_by(|a, b| a.2.cmp(&b.2).then(a.1.cmp(&b.1)));
    Ok(todo)
}

/// A book ready for the GPU.
struct Prepared {
    id: String,
    title: String,
    cover: Option<String>,
    outcome: Result<Option<Vec<Chunk>>, String>,
    /// Time spent on cover, extraction and chunking.
    took: Duration,
}

/// Where a book's GPU-side time went.
#[derive(Default)]
struct Timing {
    delete: Duration,
    embed: Duration,
    store: Duration,
}

fn prepare(shared: &Shared, id: &str, path: &std::path::Path, format: &str) -> Prepared {
    let t0 = Instant::now();
    let title = path.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned());
    let cover = match covers::make(id, path, format, &shared.config.covers_dir()) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("bouquins: {}: {e}", path.display());
            None
        }
    };
    let outcome = (|| {
        let (sections, pages) = if format == "pdf" {
            let (s, n) = extract::pdf(path)?;
            (s, Some(n))
        } else {
            (extract::epub(path)?, None)
        };
        if !extract::has_text(&sections, pages) {
            return Ok(None);
        }
        let mut chunks = Vec::new();
        for s in sections {
            for text in chunk::split(&shared.tokenizer, &s.text)? {
                let ord = chunks.len() as i64;
                chunks.push(Chunk {
                    id: format!("{id}:{ord}"),
                    book: id.to_owned(),
                    loc: s.loc.clone(),
                    ord,
                    text,
                });
            }
        }
        Ok((!chunks.is_empty()).then_some(chunks))
    })();
    Prepared { id: id.to_owned(), title, cover, outcome, took: t0.elapsed() }
}

fn index(shared: &Shared, rt: &Handle, todo: Vec<(String, PathBuf, String)>) {
    let queue = Mutex::new(todo.into_iter().rev().collect::<Vec<_>>());
    let workers = shared.config.threads.max(1);
    let (tx, rx) = sync_channel::<Prepared>(workers * 2);
    std::thread::scope(|s| {
        for _ in 0..workers {
            let tx = tx.clone();
            let queue = &queue;
            s.spawn(move || loop {
                if shared.stopping() {
                    break;
                }
                let Some((id, path, format)) = queue.lock().unwrap().pop() else { break };
                let p = catch_unwind(AssertUnwindSafe(|| prepare(shared, &id, &path, &format)))
                    .unwrap_or_else(|_| Prepared {
                        id: id.clone(),
                        title: path.display().to_string(),
                        cover: None,
                        outcome: Err("internal error: extraction panicked".into()),
                        took: Duration::ZERO,
                    });
                if tx.send(p).is_err() {
                    break;
                }
            });
        }
        drop(tx);

        let mut last_save = Instant::now();
        for p in rx {
            if shared.stopping() {
                // Leave the rest Pending; the workers see the flag and the
                // closed channel.
                break;
            }
            shared.set_progress(|pr| pr.current = p.title.clone());
            let mut t = Timing::default();
            let stored = store_book(shared, rt, &p, &mut t);
            if stored.is_err() && shared.stopping() {
                // Interrupted: stays Pending and is redone next time.
                break;
            }
            if let Ok(n) = stored {
                eprintln!(
                    "bouquins: {}: {n} passages; prepare {:.1}s, embed {:.1}s, store {:.1}s, delete {:.1}s",
                    p.title,
                    p.took.as_secs_f64(),
                    t.embed.as_secs_f64(),
                    t.store.as_secs_f64(),
                    t.delete.as_secs_f64(),
                );
            }
            let (status, error, count) = match stored {
                Ok(n) if n > 0 => (Status::Indexed, None, n),
                Ok(_) => (Status::NoText, None, 0),
                Err(e) => {
                    eprintln!("bouquins: {}: {e}", p.title);
                    shared.set_progress(|pr| pr.last_error = Some(format!("{}: {e}", p.title)));
                    (Status::Error, Some(e), 0)
                }
            };
            if let Some(e) = shared.catalog.write().unwrap().books.get_mut(&p.id) {
                e.status = status;
                e.error = error;
                e.chunks = count as u32;
                e.cover = p.cover.clone();
            }
            shared.set_progress(|pr| {
                pr.done += 1;
                pr.chunks += count as u64;
            });
            if last_save.elapsed() >= SAVE_EVERY {
                shared.save_catalog();
                last_save = Instant::now();
            }
        }
    });
}

/// Replace the book's chunks in the store. Returns the number stored.
fn store_book(shared: &Shared, rt: &Handle, p: &Prepared, t: &mut Timing) -> Result<usize, String> {
    let t0 = Instant::now();
    rt.block_on(shared.store.delete_book(&p.id))?;
    t.delete = t0.elapsed();
    let chunks = match &p.outcome {
        Err(e) => return Err(e.clone()),
        Ok(None) => return Ok(0),
        Ok(Some(c)) => c,
    };
    for step in chunks.chunks(EMBED_STEP) {
        if shared.stopping() {
            return Err("interrupted".into());
        }
        let texts: Vec<String> = step.iter().map(|c| c.text.clone()).collect();
        let t0 = Instant::now();
        let vectors = shared.embedder.lock().unwrap().passages(&texts)?;
        t.embed += t0.elapsed();
        let t0 = Instant::now();
        rt.block_on(shared.store.upsert(step, vectors))?;
        t.store += t0.elapsed();
    }
    Ok(chunks.len())
}
