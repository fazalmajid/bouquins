//! Cover and text extraction statistics for ePubs listed on stdin, one path
//! per line. Prints one tab-separated line per book.

use ebookmeta::epub::Epub;
use std::io::{self, BufRead};
use std::path::Path;

fn main() {
    std::panic::set_hook(Box::new(|_| {}));
    for line in io::stdin().lock().lines().map_while(Result::ok) {
        let path = Path::new(&line);
        let row = std::panic::catch_unwind(|| match Epub::open(path) {
            Err(e) => format!("ERR\t{e}"),
            Ok(b) => {
                let cover = b.cover().map_or("-".to_owned(), |(d, t)| format!("{t}:{}", d.len()));
                let ch = b.chapters();
                let chars: usize = ch.iter().map(|c| c.text.chars().count()).sum();
                format!("OK\t{cover}\t{}\t{chars}", ch.len())
            }
        })
        .unwrap_or_else(|_| "PANIC".into());
        println!("{row}\t{line}");
    }
}
