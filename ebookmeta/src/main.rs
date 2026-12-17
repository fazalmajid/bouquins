//! ebooklist: recursively list ePub and PDF metadata.

use ebookmeta::{dedup, json, walk, Book, Meta};
use std::ffi::OsString;
use std::io::{self, BufWriter, Write};
use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "\
Usage: ebooklist [OPTIONS] DIRECTORY

Recursively list the title, author, publisher and categories of the ePub and
PDF files under DIRECTORY. Symbolic links to directories are not followed.

Options:
  -d, --dedup        omit PDFs that duplicate an ePub (same name in the same
                     directory, or same title and authors)
  -j, --json         write a JSON array instead of text
  -t, --threads N    number of worker threads (default: all available cores)
  -h, --help         show this help
  -V, --version      show the version

Exit status: 0 success, 1 some directory could not be read or output failed,
2 usage error. Unreadable books are listed with an error and do not affect
the exit status.
";

struct Args {
    dir: PathBuf,
    json: bool,
    dedup: bool,
    threads: Option<usize>,
}

enum Parsed {
    Run(Args),
    Help,
    Version,
}

fn parse_args(args: impl Iterator<Item = OsString>) -> Result<Parsed, String> {
    let mut args = args;
    let (mut dir, mut json, mut dedup) = (None, false, false);
    let (mut threads, mut only_paths) = (None, false);
    while let Some(arg) = args.next() {
        let s = arg.to_string_lossy().into_owned();
        if !only_paths && s.starts_with('-') && s != "-" {
            match s.as_str() {
                "--" => only_paths = true,
                "-d" | "--dedup" | "--dedp" => dedup = true,
                "-j" | "--json" => json = true,
                "-h" | "--help" => return Ok(Parsed::Help),
                "-V" | "--version" => return Ok(Parsed::Version),
                "-t" | "--threads" => {
                    let v = args.next().ok_or("--threads requires a value")?;
                    threads = Some(parse_threads(&v.to_string_lossy())?);
                }
                _ => match s.strip_prefix("--threads=") {
                    Some(v) => threads = Some(parse_threads(v)?),
                    None => return Err(format!("unknown option: {s}")),
                },
            }
        } else if dir.replace(PathBuf::from(arg)).is_some() {
            return Err("only one directory may be given".into());
        }
    }
    let dir = dir.ok_or("missing directory")?;
    Ok(Parsed::Run(Args { dir, json, dedup, threads }))
}

fn parse_threads(s: &str) -> Result<usize, String> {
    match s.parse::<usize>() {
        Ok(n) if (1..=1024).contains(&n) => Ok(n),
        _ => Err(format!("invalid thread count: {s}")),
    }
}

/// Make a string safe for a terminal: file names may contain escape codes.
fn printable(s: &str) -> String {
    s.chars().map(|c| if c.is_control() { '?' } else { c }).collect()
}

fn write_text(out: &mut impl Write, books: &[Book]) -> io::Result<()> {
    for (i, b) in books.iter().enumerate() {
        if i > 0 {
            writeln!(out)?;
        }
        let empty = Meta::default();
        let m = b.meta.as_ref().unwrap_or(&empty);
        writeln!(out, "{}", m.title.as_deref().unwrap_or("(no title)"))?;
        writeln!(out, "  Author:     {}", or_dash(&m.authors.join("; ")))?;
        writeln!(out, "  Publisher:  {}", or_dash(m.publisher.as_deref().unwrap_or("")))?;
        if !m.categories.is_empty() {
            writeln!(out, "  Categories: {}", m.categories.join("; "))?;
        }
        writeln!(out, "  File:       {}", printable(&b.path.to_string_lossy()))?;
        if let Some(n) = &m.note {
            writeln!(out, "  Note:       {}", printable(n))?;
        }
        if let Err(e) = &b.meta {
            writeln!(out, "  Error:      {}", printable(e))?;
        }
    }
    Ok(())
}

fn or_dash(s: &str) -> &str {
    if s.is_empty() {
        "-"
    } else {
        s
    }
}

fn main() -> ExitCode {
    let args = match parse_args(std::env::args_os().skip(1)) {
        Ok(Parsed::Run(a)) => a,
        Ok(Parsed::Help) => {
            let _ = io::stdout().write_all(USAGE.as_bytes());
            return ExitCode::SUCCESS;
        }
        Ok(Parsed::Version) => {
            let _ = writeln!(io::stdout(), "ebooklist {}", env!("CARGO_PKG_VERSION"));
            return ExitCode::SUCCESS;
        }
        Err(e) => {
            eprint!("ebooklist: {e}\n\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    if !args.dir.is_dir() {
        eprintln!("ebooklist: {}: not a directory", args.dir.display());
        return ExitCode::from(2);
    }
    // available_parallelism honours CPU affinity and cgroup quotas.
    let threads = args
        .threads
        .or_else(|| std::thread::available_parallelism().ok().map(|n| n.get()))
        .unwrap_or(1);

    // A malformed book must not abort the scan; panics are reported per file.
    std::panic::set_hook(Box::new(|_| {}));
    let mut scan = walk::scan(args.dir, threads);
    let _ = std::panic::take_hook();

    if args.dedup {
        dedup::prefer_epub(&mut scan.books);
    }
    scan.books.sort_by(|a, b| a.path.cmp(&b.path));
    for e in &scan.errors {
        eprintln!("ebooklist: {}", printable(e));
    }

    let mut out = BufWriter::new(io::stdout().lock());
    let written = if args.json {
        json::write(&mut out, &scan.books)
    } else {
        write_text(&mut out, &scan.books)
    };
    match written.and_then(|_| out.flush()) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::BrokenPipe => {}
        Err(e) => {
            eprintln!("ebooklist: write error: {e}");
            return ExitCode::FAILURE;
        }
    }
    if scan.errors.is_empty() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(a: &[&str]) -> Result<Parsed, String> {
        parse_args(a.iter().map(OsString::from))
    }

    #[test]
    fn arguments() {
        match run(&["--json", "-t", "4", "x"]) {
            Ok(Parsed::Run(a)) => {
                assert!(a.json);
                assert_eq!(a.threads, Some(4));
                assert_eq!(a.dir, PathBuf::from("x"));
            }
            _ => panic!(),
        }
        for (args, want) in [(&["-d", "x"][..], true), (&["--dedup", "x"], true), (&["--dedp", "x"], true), (&["x"], false)] {
            assert!(matches!(run(args), Ok(Parsed::Run(a)) if a.dedup == want), "{args:?}");
        }
        assert!(matches!(run(&["--", "-dir"]), Ok(Parsed::Run(_))));
        for bad in [&[][..], &["a", "b"], &["--bogus", "a"], &["-t", "0", "a"], &["a", "-t"]] {
            assert!(run(bad).is_err(), "{bad:?}");
        }
    }
}
