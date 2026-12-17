# bouquins

Semantic and full-text search over a library of ePub and PDF books, on your own machine.

bouquins scans a directory tree of books, extracts their full text, splits
it into passages, embeds each passage with a multilingual model and stores
the vectors in an embedded copy of [Chroma](https://github.com/chroma-core/chroma).
You then search by meaning rather than by keyword, in English, French or any
of the model's ~100 languages, from a small web UI. Full-text search using
a Google-like syntax is also available. Results are the best matching
passages grouped by book, with covers and a link that opens the book at the
right page.

Everything runs locally in one process: no external database, no cloud
service, no API keys. The only network access is the one-time download of
the embedding model.

**An NVIDIA or Apple Silicon GPU is required.** Embedding runs either on an
NVIDIA GPU of the Ampere generation or newer (compute capability 8.0+), with
CUDA and flash attention, or on the GPU of an Apple Silicon Mac, with Metal.
AMD (ROCm) and Intel GPUs are not supported. bouquins also builds without
GPU support and then runs the model on the CPU, but that is only practical
for development and tests; indexing a real library on the CPU is
unrealistic.

## What it does

- **Semantic search.** A query like "why did the Roman republic
  fall" finds passages that discuss it, whatever words they use. Queries
  and books can be in different languages.
- **Full-text search.** Choose "Full text" next to the search field to find
  exact text instead: `word`, `"a phrase"`, `AND`, `OR`, `NOT` and
  parentheses. It ignores case, matches inside words, and needs words of at
  least 3 characters. Matches are highlighted.
- **Results by book.** Up to 20 books, each with its best three passages,
  the page (PDF) or chapter (ePub) they come from, and a relevance score.
  PDF results link to `/file/ID#page=N`, which opens the PDF at that page in
  the browser.
- **Covers.** ePub covers come from the book itself. PDFs get a thumbnail of
  their first page.
- **Incremental indexing.** The first scan indexes everything in the
  background, and search works on whatever is already indexed. Later scans
  (**Rescan** in the page header, or a restart) pick up added, changed and
  removed books and redo only those.
- **Scans and comics are flagged.** Books with almost no extractable text
  (scanned PDFs, comics) are listed as "without text". They keep their
  metadata and covers but are not searchable.

## How it works

```
 library/ ──scan──> catalog ──extract──> text ──chunk──> passages ──embed──> Chroma
  (ePub, PDF)       books.json  pdftotext /      ~400 tokens     e5-base,    SQLite +
                                ePub spine                       GPU         HNSW
```

| Stage | Implementation |
|---|---|
| Scan and metadata | `ebookmeta` (this repo): walks the tree, reads ePub OPF and PDF Info metadata, deduplicates |
| ePub text and covers | `ebookmeta`: spine documents in reading order, XHTML to text; cover from the EPUB3 `cover-image`, EPUB2 `<meta name="cover">`, the guide's cover page, or an image named "cover" |
| PDF text | `pdftotext` from poppler, one page at a time (form feeds) |
| PDF thumbnails | Ghostscript, first page as a JPEG at 50 dpi |
| Chunking | the model's own tokenizer: windows of about 400 tokens that end at sentence or paragraph breaks and overlap by up to 64 tokens |
| Embeddings | [`intfloat/multilingual-e5-base`](https://huggingface.co/intfloat/multilingual-e5-base) (XLM-RoBERTa, 768 dimensions) with [candle](https://github.com/huggingface/candle), in f16 on an NVIDIA GPU with CUDA or an Apple GPU with Metal |
| Vector store | Chroma's Rust crates, linked in-process: SQLite for metadata and documents, HNSW for the vectors |
| Web UI | [axum](https://github.com/tokio-rs/axum) with server-rendered HTML and [htmx](https://four.htmx.org/) 4.0.0; no JavaScript build step, no CDN |

Some details:

- **Chroma is linked in, not run as a server.** bouquins builds Chroma's
  `Frontend` the same way Chroma's Python bindings do for its local mode,
  with a SQLite system database and log, the local executor and the local
  HNSW segment manager. Only the Chroma crates this needs are vendored in
  `chroma/`, and the S3/GCS storage, Kubernetes and OpenTelemetry export
  code was removed from them (see `chroma/NOTICE`).
- **A custom encoder for speed.** `src/xlmr.rs` is bouquins' own
  XLM-RoBERTa encoder. It packs each batch's passages end to end without
  padding. On CUDA it uses variable-length flash attention, which is several
  times faster than candle's stock implementation, which pads and masks. On
  Metal it calls candle's fused attention kernel once per passage. A test
  checks that the encoder produces the same vectors as candle's.
- **One GPU consumer, many CPU workers.** Text extraction, cover generation
  and chunking run on a pool of worker threads (`--threads`, default 8,
  with `pdftotext` and Ghostscript under `nice`). A single thread embeds and
  stores passages, so the GPU is never shared.
- **Search.** The query is embedded with the model's `query:` prefix
  (passages use `passage:`), the 80 nearest passages are fetched from
  Chroma, and they are grouped by book. Full-text queries skip the model
  and go straight to the SQLite FTS5 trigram index that Chroma maintains,
  ranked by BM25.
- **The catalog** (`books.json`) records each book's path, metadata, size
  and modification time, index status, cover and passage count. A book's
  ID is a hash of its path. The catalog is rewritten atomically, and a
  book interrupted by a shutdown stays pending and is redone next time.

### Performance

On one library of 6,500 books (2,900 ePubs, 3,600 PDFs), with an NVIDIA
RTX A2000 (12 GB):

- The first full index took about 13 hours, roughly **8 books per
  minute**. It produced 3.5 million passages, embedding about 130
  passages per second.
- The process used up to 12 GB of RAM while indexing.
- The data directory takes 37 GB for Chroma plus 1.3 GB of covers.
- Searches take 40 to 80 ms.

Embedding is the bottleneck, so indexing time scales with the GPU and
with the amount of text: a large encyclopedia alone took 43 minutes.

Embedding throughput by GPU, in passages per second:

| GPU | While indexing | Benchmark (~500-token passages) |
|---|---|---|
| NVIDIA RTX A2000 (12 GB), CUDA | 130 | |
| Apple M1 Ultra (48 GPU cores), Metal | 55 | 44 |

The M1 Ultra indexing figure is from a single generated ePub of about 3,000
passages, not from a full library. The benchmark is the ignored `bench`
test.

## Building

Requirements:

- Rust: the version is pinned in `rust-toolchain.toml` (1.100.1), which
  rustup installs automatically.
- `protoc` (the protobuf compiler), used by Chroma's types crate.
- A C++ compiler (for hnswlib).
- A GPU: either an NVIDIA GPU of the Ampere generation or newer (compute
  capability 8.0+, which flash attention needs) with the CUDA toolkit
  (cudarc 0.19 supports CUDA up to 13.4), or an Apple Silicon Mac.

The `cuda` and `metal` features are mutually exclusive.

### Apple Silicon (Metal)

Build with the `metal` feature:

    cargo build --release --features metal

### NVIDIA (CUDA)

Build with the `cuda` feature:

    PATH=/usr/local/cuda-13.4/bin:$PATH CUDA_COMPUTE_CAP=86 CUDAFORGE_THREADS=6 \
        cargo build --release --features cuda

- `CUDA_COMPUTE_CAP` is your GPU's compute capability without the dot
  (86 for the RTX A2000 and RTX 30xx, 89 for the RTX 40xx).
- The build fetches NVIDIA CUTLASS from GitHub for the flash-attention
  kernel.
- Each `nvcc` process needs several GB of RAM. `CUDAFORGE_THREADS` caps
  how many run at once; the default is half the cores, which can exhaust
  memory. Raising it speeds up the build if you have the memory.

### Without a GPU

The binary is `target/release/bouquins` in all cases.

Without `--features cuda` or `--features metal`, `cargo build` produces a
CPU-only binary. It is useful for development and for running the tests on
machines without a GPU, but too slow to index a real library.

## Running

Runtime requirements:

- `pdftotext` (poppler-utils) and `gs` (Ghostscript) on `PATH`.
- With CUDA, the CUDA runtime libraries on `LD_LIBRARY_PATH` (for example
  `/usr/local/cuda-13.4/lib64`).

Download the embedding model once (about 1.1 GB) into a data directory:

    scripts/fetch-model.sh ~/var/bouquins

Then start the server:

    target/release/bouquins serve --library ~/Documents/eBooks --data ~/var/bouquins

and open <http://127.0.0.1:8080>.

Options:

| Option | Meaning |
|---|---|
| `--library DIR` | the book collection (required) |
| `--data DIR` | the data directory (required) |
| `--listen ADDR` | address to listen on (default `127.0.0.1:8080`) |
| `--threads N` | text extraction threads (default 8) |
| `--no-index` | serve without scanning the library at startup |

bouquins logs to stderr and runs in the foreground, so it can be run under
any process supervisor. On SIGTERM or SIGINT it stops serving, finishes the
current embedding step, saves the catalog and shuts Chroma down cleanly.

### Data directory

    model/        config.json, tokenizer.json, model.safetensors
    chroma/       Chroma's SQLite database and HNSW index
    covers/       cover images, ID.jpg / .png / .gif / .webp
    books.json    the catalog

Moving a book changes its ID, so it is reindexed. Deleting the data
directory, except `model/`, starts over from scratch.

### Security

The server listens on localhost by default and has no authentication; put
it behind a reverse proxy with authentication if you expose it. It only
serves files listed in the catalog, never paths taken from a request.
`POST /reindex` requires htmx's `HX-Request` header, which a cross-site form
cannot send.

## Repository layout

| Path | Contents |
|---|---|
| `src/` | the bouquins server: CLI, indexer, extraction, chunking, encoder, Chroma store, web UI |
| `static/` | htmx and the stylesheet, embedded in the binary |
| `scripts/fetch-model.sh` | downloads the embedding model |
| `ebookmeta/` | ePub/PDF metadata, cover and text library, vendored from [ebooklist](https://github.com/fazalmajid/ebooklist); also builds the `ebooklist` command |
| `chroma/` | the Chroma crates bouquins links, trimmed to local use (Apache-2.0, see below) |

Tests: `cargo test` runs the unit tests. The embedding tests need the model
and are skipped unless `BOUQUINS_MODEL` points to the model directory.

## License

bouquins is licensed under the GNU Affero General Public License, version
3 only (AGPL-3.0-only); see [LICENSE](LICENSE). If you run a modified
version as a network service, the AGPL requires you to offer its source to
its users.

The `chroma/` directory contains code from Chroma, which is licensed under
the Apache License, Version 2.0; see [chroma/LICENSE](chroma/LICENSE). Those
files keep their Apache-2.0 license, and [chroma/NOTICE](chroma/NOTICE)
lists where they come from and what bouquins changed.

htmx 4.0.0 (`static/htmx.min.js`) is distributed under its own Zero-Clause
BSD license (0BSD).
