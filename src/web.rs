//! HTTP interface: full pages and HTMX fragments, rendered as strings.

use crate::catalog::{Entry, Status};
use crate::indexer::Shared;
use crate::store::Hit;
use axum::body::Body;
use axum::extract::{Path, Query, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use ebookmeta::epub::image_type;
use serde::Deserialize;
use std::fmt::Write;
use std::ops::Range;
use std::sync::mpsc::SyncSender;
use std::sync::Arc;

const HTMX: &str = include_str!("../static/htmx.min.js");
const CSS: &str = include_str!("../static/style.css");

/// Chunks fetched per query, books shown, and passages shown per book.
const QUERY_CHUNKS: u32 = 80;
const MAX_BOOKS: usize = 20;
const PASSAGES_PER_BOOK: usize = 3;
/// Characters of a passage shown before "more".
const SNIPPET: usize = 320;
/// Context shown before a match that is too far into the passage.
const LEAD: usize = 100;

#[derive(Clone)]
pub struct App {
    pub shared: Arc<Shared>,
    pub reindex: SyncSender<()>,
}

pub fn router(app: App) -> Router {
    Router::new()
        .route("/", get(index))
        .route("/search", get(search))
        .route("/status", get(status))
        .route("/reindex", post(reindex))
        .route("/book/{id}", get(book))
        .route("/cover/{id}", get(cover))
        .route("/file/{id}", get(file))
        .route("/static/htmx.min.js", get(|| async { static_file(HTMX, "text/javascript") }))
        .route("/static/style.css", get(|| async { static_file(CSS, "text/css") }))
        .with_state(app)
}

fn static_file(body: &'static str, mime: &'static str) -> Response {
    (
        [(header::CONTENT_TYPE, mime), (header::CACHE_CONTROL, "public, max-age=86400")],
        body,
    )
        .into_response()
}

/// Escape text for HTML element content and quoted attributes.
pub fn esc(s: &str) -> String {
    let mut o = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => o.push_str("&amp;"),
            '<' => o.push_str("&lt;"),
            '>' => o.push_str("&gt;"),
            '"' => o.push_str("&quot;"),
            '\'' => o.push_str("&#39;"),
            c => o.push(c),
        }
    }
    o
}

fn page(title: &str, body: &str) -> Html<String> {
    Html(format!(
        r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{}</title>
<link rel="stylesheet" href="/static/style.css">
<script src="/static/htmx.min.js"></script>
</head>
<body>
<header><h1><a href="/">bouquins</a></h1>
<div id="status" hx-get="/status" hx-trigger="load" hx-swap="outerHTML"></div></header>
<main>{body}</main>
</body>
</html>"#,
        esc(title),
    ))
}

#[derive(Clone, Copy, Default, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
enum Mode {
    #[default]
    Semantic,
    Fulltext,
}

#[derive(Deserialize)]
struct SearchParams {
    #[serde(default)]
    q: String,
    #[serde(default)]
    mode: Mode,
}

/// The search page. With `?q=` it includes the results, so a search URL can
/// be reloaded or bookmarked, works without JavaScript, and serves htmx's
/// history restore, which re-fetches the URL on Back.
async fn index(State(app): State<App>, Query(p): Query<SearchParams>) -> Html<String> {
    let q = p.q.trim();
    let results = if q.is_empty() {
        String::new()
    } else {
        results_html(&app, q, p.mode).await
    };
    let body = format!(
        r##"<form class="search" action="/" hx-get="/search" hx-target="#results"
      hx-trigger="submit, input changed delay:500ms from:input[name=q], change from:select[name=mode]" hx-indicator="#spin">
  <input type="search" name="q" value="{q}" placeholder="Search the library…" autofocus autocomplete="off">
  <select name="mode" aria-label="Search mode" autocomplete="off">
    <option value="semantic" title="By meaning, in any language">Semantic</option>
    <option value="fulltext"{fulltext} title="Exact words, &quot;phrases&quot;, AND, OR, NOT, ( )">Full text</option>
  </select>
  <button type="submit">Search</button>
  <span id="spin" class="htmx-indicator">searching…</span>
</form>
<div id="results" class="results">{results}</div>"##,
        q = esc(q),
        fulltext = if p.mode == Mode::Fulltext { " selected" } else { "" },
    );
    page(if q.is_empty() { "bouquins" } else { q }, &body)
}

fn urlencode(s: &str) -> String {
    let mut o = String::new();
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) {
            o.push(b as char);
        } else {
            let _ = write!(o, "%{b:02X}");
        }
    }
    o
}

/// Results fragment for the search form. `HX-Push-Url` puts the full page's
/// URL (`/?q=…`), not this fragment's, in the address bar and history.
async fn search(State(app): State<App>, Query(p): Query<SearchParams>) -> Response {
    let q = p.q.trim();
    let (url, html) = if q.is_empty() {
        ("/".to_owned(), String::new())
    } else {
        let mode = if p.mode == Mode::Fulltext { "&mode=fulltext" } else { "" };
        (format!("/?q={}{mode}", urlencode(q)), results_html(&app, q, p.mode).await)
    };
    ([("HX-Push-Url", url)], Html(html)).into_response()
}

async fn results_html(app: &App, q: &str, mode: Mode) -> String {
    if mode == Mode::Fulltext {
        return match app.shared.store.fulltext(q, QUERY_CHUNKS).await {
            Ok(hits) if hits.is_empty() => {
                r#"<p class="empty">Nothing found. Words need at least 3 characters.</p>"#.into()
            }
            Ok(hits) => render_results(app, hits),
            Err(e) => error_fragment(&e),
        };
    }
    let shared = app.shared.clone();
    let q = q.to_owned();
    let embedding =
        tokio::task::spawn_blocking(move || shared.embedder.lock().unwrap().query(&q)).await;
    let embedding = match embedding {
        Ok(Ok(e)) => e,
        Ok(Err(e)) => return error_fragment(&e),
        Err(e) => return error_fragment(&e.to_string()),
    };
    match app.shared.store.query(embedding, QUERY_CHUNKS).await {
        Ok(hits) => render_results(app, hits),
        Err(e) => error_fragment(&e),
    }
}

fn error_fragment(e: &str) -> String {
    eprintln!("bouquins: search: {e}");
    format!(r#"<p class="empty">Search failed: {}</p>"#, esc(e))
}

/// Group hits by book, keeping the order of each book's best hit.
fn group(hits: Vec<Hit>) -> Vec<(String, Vec<Hit>)> {
    let mut groups: Vec<(String, Vec<Hit>)> = Vec::new();
    for h in hits {
        match groups.iter_mut().find(|(b, _)| *b == h.book) {
            Some((_, v)) => v.push(h),
            None => groups.push((h.book.clone(), vec![h])),
        }
    }
    groups
}

fn render_results(app: &App, hits: Vec<Hit>) -> String {
    let groups = group(hits);
    if groups.is_empty() {
        return r#"<p class="empty">Nothing found. Is the library indexed yet?</p>"#.into();
    }
    let cat = app.shared.catalog.read().unwrap();
    let mut out = String::new();
    for (book, hits) in groups.into_iter().take(MAX_BOOKS) {
        let Some(e) = cat.books.get(&book) else { continue };
        let _ = write!(
            out,
            r#"<article class="book"><a href="/book/{id}"><img class="cover" loading="lazy" src="/cover/{id}" alt=""></a><div>
<h2><a href="/book/{id}">{title}</a></h2><div class="byline">{byline}</div>"#,
            id = esc(&e.id),
            title = esc(&e.display_title()),
            byline = esc(&byline(e)),
        );
        for h in hits.iter().take(PASSAGES_PER_BOOK) {
            out.push_str(&passage(e, h));
        }
        out.push_str("</div></article>\n");
    }
    out
}

fn byline(e: &Entry) -> String {
    let mut parts = Vec::new();
    if !e.authors.is_empty() {
        parts.push(e.authors.join(", "));
    }
    if let Some(p) = &e.publisher {
        parts.push(p.clone());
    }
    parts.push(e.format.to_uppercase());
    parts.join(" · ")
}

/// "page 12" for PDFs; the document's file name for ePubs.
fn location(loc: &str) -> String {
    match loc.strip_prefix("p.") {
        Some(n) => format!("page {n}"),
        None => loc.rsplit('/').next().unwrap_or(loc).to_owned(),
    }
}

/// The part of a long passage to show: its beginning, or the surroundings of
/// the first match if that would be cut off. Breaks at spaces if possible.
fn excerpt(text: &str, first: Option<&Range<usize>>) -> Range<usize> {
    // Last space in `from..=to`, or else the last character boundary.
    let break_at = |from: usize, to: usize| {
        let to = (from..=to.min(text.len())).rev().find(|&i| text.is_char_boundary(i)).unwrap_or(from);
        text[from..to].rfind(char::is_whitespace).filter(|&i| i > 0).map_or(to, |i| from + i)
    };
    let end = break_at(0, SNIPPET);
    match first {
        Some(m) if m.end > end => {
            let start = break_at(0, m.start.saturating_sub(LEAD));
            start..break_at(start, start + SNIPPET).max(m.end)
        }
        _ => 0..end,
    }
}

/// Escape `text[range]`, with the parts inside `marks` highlighted.
fn mark_html(text: &str, marks: &[Range<usize>], range: Range<usize>) -> String {
    let mut out = String::new();
    let mut pos = range.start;
    for m in marks {
        let (a, b) = (m.start.max(pos), m.end.min(range.end));
        if a < b {
            let _ = write!(out, "{}<mark>{}</mark>", esc(&text[pos..a]), esc(&text[a..b]));
            pos = b;
        }
    }
    out.push_str(&esc(&text[pos..range.end]));
    out
}

fn passage(e: &Entry, h: &Hit) -> String {
    let mut where_ = location(&h.loc);
    if let Some(d) = h.distance {
        let _ = write!(where_, " · {:.0}%", (1.0 - d / 2.0).clamp(0.0, 1.0) * 100.0);
    }
    let link = if e.format == "pdf" {
        // PDF viewers honour #page=N.
        format!(
            r#" <a href="/file/{}#page={}" target="_blank">open</a>"#,
            esc(&e.id),
            esc(h.loc.trim_start_matches("p."))
        )
    } else {
        String::new()
    };
    let text = &h.text;
    let html = |r: Range<usize>| mark_html(text, &h.marks, r);
    let body = if text.chars().count() > SNIPPET {
        let Range { start, end } = excerpt(text, h.marks.first());
        let before = if start > 0 {
            format!(
                r#"<span class="before">{}</span><span class="more">… </span>"#,
                html(0..start)
            )
        } else {
            String::new()
        };
        format!(
            r#"<details><summary>{before}{}<span class="more">… more</span></summary>{}</details>"#,
            html(start..end),
            html(end..text.len())
        )
    } else {
        html(0..text.len())
    };
    format!(
        r#"<div class="passage"><div class="where">{}{link}</div>{body}</div>"#,
        esc(&where_)
    )
}

async fn status(State(app): State<App>) -> Html<String> {
    Html(render_status(&app))
}

fn render_status(app: &App) -> String {
    let p = app.shared.progress.lock().unwrap().clone();
    if p.running {
        let detail = if p.phase == "indexing" {
            let rate = p
                .started
                .map(|s| s.elapsed().as_secs_f64())
                .filter(|&s| s > 0.0)
                .map_or(String::new(), |s| format!(" · {:.1} books/min", p.done as f64 * 60.0 / s));
            format!(
                r#"<progress max="{}" value="{}"></progress> {}/{} books · {} passages{rate} · <span title="{}">{}</span>"#,
                p.total.max(1),
                p.done,
                p.done,
                p.total,
                p.chunks,
                esc(&p.current),
                esc(&truncate(&p.current, 40)),
            )
        } else {
            esc(p.phase)
        };
        return format!(
            r#"<div id="status" hx-get="/status" hx-trigger="every 3s" hx-swap="outerHTML">Indexing: {detail}</div>"#
        );
    }
    let cat = app.shared.catalog.read().unwrap();
    let mut s = format!(
        "{} books · {} indexed · {} without text",
        cat.books.len(),
        cat.count(Status::Indexed),
        cat.count(Status::NoText)
    );
    let errors = cat.count(Status::Error);
    if errors > 0 {
        let _ = write!(s, " · {errors} unreadable");
    }
    format!(
        r##"<div id="status">{} <button hx-post="/reindex" hx-target="#status" hx-swap="outerHTML">Rescan</button></div>"##,
        esc(&s)
    )
}

fn truncate(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_owned()
    } else {
        s.chars().take(n - 1).chain(['…']).collect()
    }
}

async fn reindex(State(app): State<App>, headers: HeaderMap) -> Response {
    // Only htmx sends this header; a cross-site form cannot.
    if !headers.contains_key("hx-request") {
        return StatusCode::FORBIDDEN.into_response();
    }
    {
        let mut p = app.shared.progress.lock().unwrap();
        if !p.running {
            p.running = true;
            p.phase = "queued";
        }
    }
    let _ = app.reindex.try_send(());
    Html(render_status(&app)).into_response()
}

fn not_found() -> Response {
    (StatusCode::NOT_FOUND, page("Not found", r#"<p class="empty">No such book.</p>"#)).into_response()
}

async fn book(State(app): State<App>, Path(id): Path<String>) -> Response {
    let Some(e) = app.shared.catalog.read().unwrap().books.get(&id).cloned() else {
        return not_found();
    };
    let status = match e.status {
        Status::Indexed => format!("indexed, {} passages", e.chunks),
        Status::NoText => "no extractable text (scan or images)".into(),
        Status::Pending => "waiting to be indexed".into(),
        Status::Error => format!("unreadable: {}", e.error.as_deref().unwrap_or("unknown error")),
    };
    let mut dl = String::new();
    let mut row = |k: &str, v: &str| {
        if !v.is_empty() {
            let _ = write!(dl, "<dt>{}</dt><dd>{}</dd>", esc(k), esc(v));
        }
    };
    row("Authors", &e.authors.join(", "));
    row("Publisher", e.publisher.as_deref().unwrap_or(""));
    row("Subjects", &e.categories.join(", "));
    row("Format", &e.format.to_uppercase());
    row("Size", &format!("{:.1} MB", e.size as f64 / 1e6));
    row("File", &e.path.to_string_lossy());
    row("Index", &status);
    let body = format!(
        r#"<div class="detail"><div><img class="cover" src="/cover/{id}" alt=""></div><div>
<h2>{title}</h2><dl>{dl}</dl><p><a href="/file/{id}" target="_blank">Open the book</a></p></div></div>"#,
        id = esc(&e.id),
        title = esc(&e.display_title()),
    );
    page(&e.display_title(), &body).into_response()
}

async fn cover(State(app): State<App>, Path(id): Path<String>) -> Response {
    let entry = app.shared.catalog.read().unwrap().books.get(&id).cloned();
    let Some(e) = entry else { return StatusCode::NOT_FOUND.into_response() };
    if let Some(name) = &e.cover {
        // Names are generated by `covers::make`, never taken from a request.
        if let Ok(data) = tokio::fs::read(app.shared.config.covers_dir().join(name)).await {
            if let Some(mime) = image_type(&data) {
                return (
                    [(header::CONTENT_TYPE, mime), (header::CACHE_CONTROL, "public, max-age=3600")],
                    data,
                )
                    .into_response();
            }
        }
    }
    (
        [(header::CONTENT_TYPE, "image/svg+xml"), (header::CACHE_CONTROL, "public, max-age=600")],
        placeholder(&e.display_title()),
    )
        .into_response()
}

/// A plain cover with the title, for books without one.
fn placeholder(title: &str) -> String {
    let mut lines = Vec::new();
    let mut line = String::new();
    for w in title.split_whitespace() {
        if !line.is_empty() && line.chars().count() + w.chars().count() > 14 {
            lines.push(std::mem::take(&mut line));
        }
        if !line.is_empty() {
            line.push(' ');
        }
        line.push_str(w);
    }
    if !line.is_empty() {
        lines.push(line);
    }
    lines.truncate(6);
    let text: String = lines
        .iter()
        .enumerate()
        .map(|(i, l)| {
            format!(r#"<tspan x="100" y="{}">{}</tspan>"#, 110 + i * 24, esc(&truncate(l, 18)))
        })
        .collect();
    format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 300"><rect width="200" height="300" fill="#8a4b2a"/><rect x="12" y="12" width="176" height="276" fill="none" stroke="#f3e7c9" stroke-width="1.5"/><text font-family="Georgia, serif" font-size="18" fill="#f3e7c9" text-anchor="middle">{text}</text></svg>"##
    )
}

async fn file(State(app): State<App>, Path(id): Path<String>) -> Response {
    let entry = app.shared.catalog.read().unwrap().books.get(&id).cloned();
    let Some(e) = entry else { return not_found() };
    // Only catalog paths are served.
    let f = match tokio::fs::File::open(&e.path).await {
        Ok(f) => f,
        Err(_) => return not_found(),
    };
    let mime = if e.format == "pdf" { "application/pdf" } else { "application/epub+zip" };
    let name = e.path.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned());
    let disposition = format!("inline; filename*=UTF-8''{}", urlencode(&name));
    let body = Body::from_stream(tokio_util::io::ReaderStream::new(f));
    let mut r = Response::new(body);
    let h = r.headers_mut();
    h.insert(header::CONTENT_TYPE, mime.parse().unwrap());
    if let Ok(v) = disposition.parse() {
        h.insert(header::CONTENT_DISPOSITION, v);
    }
    h.insert(header::CONTENT_LENGTH, e.size.into());
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escaping() {
        assert_eq!(esc(r#"<a href="x">'&'</a>"#), "&lt;a href=&quot;x&quot;&gt;&#39;&amp;&#39;&lt;/a&gt;");
        assert_eq!(urlencode("é a/b"), "%C3%A9%20a%2Fb");
    }

    #[test]
    fn grouping_keeps_best_order() {
        let h = |b: &str, d: f32| Hit { book: b.into(), loc: "p.1".into(), text: String::new(), distance: Some(d), marks: Vec::new() };
        let g = group(vec![h("x", 0.1), h("y", 0.2), h("x", 0.3)]);
        assert_eq!(g.len(), 2);
        assert_eq!(g[0].0, "x");
        assert_eq!(g[0].1.len(), 2);
    }

    #[test]
    fn excerpts() {
        // Multibyte text, so that byte offsets fall inside characters.
        let text = "été à Rome <b> ".repeat(60);
        for at in text.match_indices("Rome").map(|(i, _)| i) {
            let m = at..at + 4;
            let r = excerpt(&text, Some(&m));
            assert!(r.start <= m.start && m.end <= r.end, "{m:?} {r:?}");
            assert!(r.len() <= SNIPPET);
            let html = |r| mark_html(&text, std::slice::from_ref(&m), r);
            assert!(html(r.clone()).contains("<mark>Rome</mark>"));
            // Opened, the passage reads in full.
            let all = html(0..r.start) + &html(r.clone()) + &html(r.end..text.len());
            assert_eq!(all.replace("<mark>", "").replace("</mark>", ""), esc(&text));
        }
        assert_eq!(excerpt(&text, None).start, 0);
        let unbroken = "é".repeat(900);
        let r = excerpt(&unbroken, Some(&(1000..1800)));
        assert!(r.start <= 1000 && r.end == 1800);
    }

    #[test]
    fn locations_and_placeholder() {
        assert_eq!(location("p.12"), "page 12");
        assert_eq!(location("OEBPS/Text/ch03.xhtml"), "ch03.xhtml");
        let svg = placeholder("A <Very> Long Title About Distributed Systems");
        assert!(svg.contains("&lt;Very&gt;") && !svg.contains("<Very>"));
    }
}
