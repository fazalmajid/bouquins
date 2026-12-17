//! bouquins: semantic and full-text search over an ePub and PDF library.

mod catalog;
mod chunk;
mod covers;
mod embed;
mod extract;
mod fts5;
mod indexer;
mod store;
mod web;
mod xlmr;

use catalog::Catalog;
use indexer::{Config, Progress, Shared};
use std::ffi::OsString;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use tokio::signal::unix::{signal, SignalKind};

const USAGE: &str = "\
Usage: bouquins serve --library DIR --data DIR [OPTIONS]

Index the ePub and PDF books under the library directory and serve a
semantic and full-text search interface over HTTP. The data directory holds the model
(DATA/model, see scripts/fetch-model.sh), the vector database, the catalog
and the covers.

Options:
  --library DIR      books to index (searched recursively)
  --data DIR         bouquins' own data
  --listen ADDR      address to serve on (default 127.0.0.1:8080)
  --threads N        extraction threads (default 8)
  --no-index         serve without scanning the library at startup
  -h, --help         show this help
  -V, --version      show the version

Requires pdftotext (poppler) and gs (Ghostscript) on PATH. Stops cleanly on
SIGTERM or SIGINT.
";

struct Args {
    library: PathBuf,
    data: PathBuf,
    listen: String,
    threads: usize,
    index: bool,
}

fn parse_args(args: impl Iterator<Item = OsString>) -> Result<Option<Args>, String> {
    let mut args = args;
    match args.next().as_ref().and_then(|a| a.to_str()) {
        Some("serve") => {}
        Some("-h" | "--help") => {
            print!("{USAGE}");
            return Ok(None);
        }
        Some("-V" | "--version") => {
            println!("bouquins {}", env!("CARGO_PKG_VERSION"));
            return Ok(None);
        }
        Some(c) => return Err(format!("unknown command: {c}")),
        None => return Err("missing command".into()),
    }
    let (mut library, mut data) = (None, None);
    let (mut listen, mut threads, mut index) = ("127.0.0.1:8080".to_owned(), 8, true);
    while let Some(a) = args.next() {
        let a = a.to_string_lossy().into_owned();
        let mut value = || args.next().ok_or(format!("{a} requires a value"));
        match a.as_str() {
            "--library" => library = Some(PathBuf::from(value()?)),
            "--data" => data = Some(PathBuf::from(value()?)),
            "--listen" => listen = value()?.to_string_lossy().into_owned(),
            "--threads" => {
                let v = value()?.to_string_lossy().into_owned();
                threads = match v.parse() {
                    Ok(n) if (1..=256).contains(&n) => n,
                    _ => return Err(format!("invalid thread count: {v}")),
                };
            }
            "--no-index" => index = false,
            "-h" | "--help" => {
                print!("{USAGE}");
                return Ok(None);
            }
            _ => return Err(format!("unknown option: {a}")),
        }
    }
    let library = library.ok_or("--library is required")?;
    let data = data.ok_or("--data is required")?;
    // Absolute paths: they are stored in the catalog and passed to tools.
    let library = std::fs::canonicalize(&library)
        .map_err(|e| format!("{}: {e}", library.display()))?;
    std::fs::create_dir_all(&data).map_err(|e| format!("{}: {e}", data.display()))?;
    let data = std::fs::canonicalize(&data).map_err(|e| format!("{}: {e}", data.display()))?;
    Ok(Some(Args { library, data, listen, threads, index }))
}

fn main() -> ExitCode {
    let args = match parse_args(std::env::args_os().skip(1)) {
        Ok(Some(a)) => a,
        Ok(None) => return ExitCode::SUCCESS,
        Err(e) => {
            eprint!("bouquins: {e}\n\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    let rt = match tokio::runtime::Builder::new_multi_thread().enable_all().build() {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("bouquins: {e}");
            return ExitCode::FAILURE;
        }
    };
    match rt.block_on(serve(args)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("bouquins: {e}");
            ExitCode::FAILURE
        }
    }
}

async fn serve(args: Args) -> Result<(), String> {
    let model_dir = args.data.join("model");
    let embedder = tokio::task::spawn_blocking(move || embed::Embedder::load(&model_dir))
        .await
        .map_err(|e| e.to_string())??;
    eprintln!("bouquins: embedding model loaded on {}", embedder.device_name());
    let tokenizer = embed::load_tokenizer(&args.data.join("model"))?;
    let store = store::Store::open(&args.data.join("chroma")).await?;
    let config = Config { library: args.library, data: args.data, threads: args.threads };
    let catalog = Catalog::load(&config.catalog_file())?;
    eprintln!("bouquins: catalog has {} books", catalog.books.len());

    let shared = Arc::new(Shared {
        config,
        catalog: RwLock::new(catalog),
        progress: Mutex::new(Progress { phase: "idle", ..Default::default() }),
        embedder: Mutex::new(embedder),
        tokenizer,
        store,
        stop: AtomicBool::new(false),
    });

    let (tx, rx) = std::sync::mpsc::sync_channel::<()>(1);
    let indexer = {
        let shared = shared.clone();
        let rt = tokio::runtime::Handle::current();
        let initial = args.index;
        std::thread::Builder::new()
            .name("indexer".into())
            .spawn(move || indexer::run(shared, rt, rx, initial))
            .map_err(|e| e.to_string())?
    };

    let listener = tokio::net::TcpListener::bind(&args.listen)
        .await
        .map_err(|e| format!("{}: {e}", args.listen))?;
    eprintln!("bouquins: listening on http://{}", args.listen);
    let app = web::router(web::App { shared: shared.clone(), reindex: tx });
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .map_err(|e| e.to_string())?;

    eprintln!("bouquins: stopping");
    shared.stop.store(true, Ordering::Relaxed);
    // The router, and with it the request sender, is gone; the indexer
    // finishes its current book step and returns.
    let _ = tokio::task::spawn_blocking(move || indexer.join()).await;
    shared.save_catalog();
    shared.store.shutdown().await;
    eprintln!("bouquins: stopped");
    Ok(())
}

async fn shutdown_signal() {
    let mut term = signal(SignalKind::terminate()).expect("SIGTERM handler");
    let mut int = signal(SignalKind::interrupt()).expect("SIGINT handler");
    tokio::select! {
        _ = term.recv() => {}
        _ = int.recv() => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(a: &[&str]) -> Result<Option<Args>, String> {
        parse_args(a.iter().map(OsString::from))
    }

    #[test]
    fn arguments() {
        let dir = tempfile::tempdir().unwrap();
        let d = dir.path().to_str().unwrap();
        let a = parse(&["serve", "--library", d, "--data", d, "--threads", "3", "--no-index"])
            .unwrap()
            .unwrap();
        assert_eq!(a.threads, 3);
        assert!(!a.index);
        assert!(a.library.is_absolute());
        assert_eq!(a.listen, "127.0.0.1:8080");
        for bad in [
            &[][..],
            &["index"],
            &["serve", "--data", d],
            &["serve", "--library", d],
            &["serve", "--library", d, "--data", d, "--threads", "0"],
            &["serve", "--library", d, "--data", d, "--bogus"],
            &["serve", "--library"],
        ] {
            assert!(parse(bad).is_err(), "{bad:?}");
        }
    }
}
