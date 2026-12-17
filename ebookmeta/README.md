# ebooklist

Recursively scans a directory for ePub and PDF eBooks and lists each one's
title, authors, publisher and, if available, categories, as text or JSON. Work
is spread across all available CPU cores.

## Building

Requires Rust 1.88 or later (developed with 1.100) and a Unix-like
system.

    cargo build --release

The binary is `target/release/ebooklist`. The only direct dependency is
[miniz_oxide](https://crates.io/crates/miniz_oxide), a pure Rust inflate
implementation. ZIP, XML, PDF, decryption and JSON are handled in-tree.

## Usage

    ebooklist [OPTIONS] DIRECTORY

| Option | Meaning |
|---|---|
| `-d`, `--dedup` | omit PDFs that duplicate an ePub |
| `-j`, `--json` | write a JSON array instead of text |
| `-t`, `--threads N` | number of worker threads (default: all available cores) |
| `-h`, `--help` | show help |
| `-V`, `--version` | show the version |

Files are recognized by extension, ignoring case. Output is sorted by path.
Symbolic links to directories below `DIRECTORY` are not followed.

Text output:

    Example Title
      Author:     Jane Doe; John Roe
      Publisher:  Example Press
      Categories: Fiction; Science Fiction
      File:       books/example.epub

JSON output:

    [
      {
        "path": "books/example.epub",
        "format": "epub",
        "title": "Example Title",
        "authors": ["Jane Doe", "John Roe"],
        "publisher": "Example Press",
        "categories": ["Fiction", "Science Fiction"]
      }
    ]

Missing titles and publishers are `null`. A `note` is added to PDFs that could
not be decrypted, and an `error` to books that could not be read.

Exit status: 0 on success, 1 if a directory could not be read or output
failed, 2 for usage errors. Unreadable books do not affect it.

### Deduplication

With `--dedup`, a PDF is omitted if a readable ePub has either

- the same file name, ignoring case and extension, in the same directory; or
- the same title and the same set of author words, so that "Doe, Jane" matches
  "Jane Doe". Missing and placeholder values never match.

No files are deleted. Editions with identical metadata are not told apart.

## Where metadata comes from

- **ePub 2 and 3:** the package document. Authors are preferred over other
  creators, such as translators and illustrators.
- **PDF:** XMP metadata, then the document information dictionary. An XMP
  title that looks like a file name gives way to the dictionary's title.
  Without XMP subjects, the keywords are used as categories.

If a PDF's cross-reference data is damaged, the file is scanned for objects
instead. PDFs that open without a password are decrypted (RC4, AES-128 and
AES-256).

## Limitations

- PDFs that need a password to open are listed with a note.
- ZIP64 ePubs are not supported.
- XMP and the information dictionary sometimes disagree; XMP normally wins.
- In the information dictionary, authors are separated only by `;` and ` & `,
  as commas are ambiguous.

## License

GNU Affero General Public License, version 3. See [LICENSE](LICENSE).
