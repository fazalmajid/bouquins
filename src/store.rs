//! In-process Chroma: the same single-node setup as Chroma's Python
//! bindings (`rust/python_bindings/src/bindings.rs`, `Bindings::py_new`),
//! with SQLite for the system database and log, and local HNSW segments.

use chroma_cache::{CacheConfig, FoyerCacheConfig};
use chroma_config::{registry::Registry, Configurable};
use chroma_frontend::{
    config::default_min_records_for_invocation,
    executor::config::{ExecutorConfig, LocalExecutorConfig},
    get_collection_with_segments_provider::{
        CacheInvalidationRetryConfig, CollectionsWithSegmentsProviderConfig,
    },
    Frontend, FrontendConfig,
};
use chroma_log::config::{LogConfig, SqliteLogConfig};
use chroma_segment::local_segment_manager::LocalSegmentManagerConfig;
use chroma_sqlite::{config::SqliteDBConfig, db::SqliteDb};
use chroma_sysdb::{SqliteSysDbConfig, SysDbConfig};
use chroma_system::System;
use chroma_types::{
    CollectionConfiguration, CollectionUuid, CreateCollectionRequest, DatabaseName,
    DeleteCollectionRecordsRequest, IncludeList, InternalCollectionConfiguration, KnnIndex,
    MetadataValue, QueryRequest, RawWhereFields, UpdateMetadata, UpdateMetadataValue,
    UpsertCollectionRecordsRequest,
};
use crate::fts5::fts5_term;
use std::ops::Range;
use std::path::Path;

const TENANT: &str = "default_tenant";
const DATABASE: &str = "default_database";
const COLLECTION: &str = "chunks";

/// Number of HNSW indexes kept in memory; there is one per collection.
const HNSW_CACHE: usize = 64;

/// Chroma keeps every document in this FTS5 table (trigram tokenizer), with
/// `embeddings.id` as the rowid. Its own API only offers LIKE and REGEXP on
/// it, so query it directly for MATCH and BM25 ranking. Matches are
/// delimited by the control characters that `split_marks` removes.
const FULLTEXT_SQL: &str = "
SELECT b.string_value, coalesce(l.string_value, ''), f.text
FROM (SELECT rowid, rank,
             highlight(embedding_fulltext_search, 0, char(2), char(3)) AS text
      FROM embedding_fulltext_search
      WHERE embedding_fulltext_search MATCH ? ORDER BY rank LIMIT ?) f
JOIN embedding_metadata b ON b.id = f.rowid AND b.key = 'book'
LEFT JOIN embedding_metadata l ON l.id = f.rowid AND l.key = 'loc'
ORDER BY f.rank";

#[derive(Clone)]
pub struct Store {
    frontend: Frontend,
    system: System,
    db: SqliteDb,
    collection: CollectionUuid,
    max_batch: usize,
}

/// One passage of a book.
pub struct Chunk {
    pub id: String,
    pub book: String,
    pub loc: String,
    pub ord: i64,
    pub text: String,
}

/// A search result.
pub struct Hit {
    pub book: String,
    pub loc: String,
    pub text: String,
    /// Squared L2 distance; the embeddings are unit vectors, so
    /// cosine similarity is 1 - distance / 2. None for full-text hits.
    pub distance: Option<f32>,
    /// Byte ranges of `text` that match a full-text query, in order.
    pub marks: Vec<Range<usize>>,
}

/// Remove the match delimiters from `highlight()` output, and return the
/// text with the ranges they enclosed.
fn split_marks(s: &str) -> (String, Vec<Range<usize>>) {
    let mut text = String::with_capacity(s.len());
    let mut marks = Vec::new();
    let mut start = None;
    for c in s.chars() {
        match c {
            '\u{2}' => start = Some(text.len()),
            '\u{3}' => marks.extend(start.take().map(|b| b..text.len())),
            c => text.push(c),
        }
    }
    (text, marks)
}

fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

impl Store {
    /// Open or create the database under `dir`. Must be called inside a
    /// multi-thread tokio runtime.
    pub async fn open(dir: &Path) -> Result<Store, String> {
        std::fs::create_dir_all(dir).map_err(err)?;
        let dir_str = dir.to_str().ok_or("data directory is not valid UTF-8")?.to_owned();
        let system = System::new();
        let registry = Registry::new();
        let config = FrontendConfig {
            allow_reset: false,
            segment_manager: Some(LocalSegmentManagerConfig {
                hnsw_index_pool_cache_config: CacheConfig::Memory(FoyerCacheConfig {
                    capacity: HNSW_CACHE,
                    ..Default::default()
                }),
                persist_path: Some(dir_str.clone()),
            }),
            sqlitedb: Some(SqliteDBConfig {
                url: Some(format!("{dir_str}/chroma.sqlite3")),
                ..Default::default()
            }),
            sysdb: SysDbConfig::Sqlite(SqliteSysDbConfig {
                log_topic_namespace: "default".into(),
                log_tenant: "default".into(),
            }),
            mcmr_sysdb: None,
            collections_with_segments_provider: CollectionsWithSegmentsProviderConfig {
                // No retry to sysdb on local chroma
                cache_invalidation_retry_policy: CacheInvalidationRetryConfig::new(0, 0),
                permitted_parallelism: 32,
                cache: CacheConfig::Nop,
                cache_ttl_secs: 60,
            },
            log: LogConfig::Sqlite(SqliteLogConfig {
                tenant_id: "default".into(),
                topic_namespace: "default".into(),
            }),
            executor: ExecutorConfig::Local(LocalExecutorConfig {}),
            default_knn_index: KnnIndex::Hnsw,
            tenants_to_migrate_immediately: vec![],
            tenants_to_migrate_immediately_threshold: None,
            enable_schema: true,
            min_records_for_invocation: default_min_records_for_invocation(),
            tenants_with_quantization_enabled: vec![],
            tenants_with_maxscore_enabled: vec![],
            enable_log_scouting: false,
        };
        let mut frontend = Frontend::try_from_config(&(config, system.clone()), &registry)
            .await
            .map_err(err)?;

        let db = registry.get::<SqliteDb>().map_err(err)?;

        let configuration = InternalCollectionConfiguration::try_from_config(
            CollectionConfiguration { hnsw: None, spann: None, embedding_function: None },
            frontend.get_default_knn_index(),
            None,
        )
        .map_err(err)?;
        let database = DatabaseName::new(DATABASE).ok_or("bad database name")?;
        let request = CreateCollectionRequest::try_new(
            TENANT.into(),
            database,
            COLLECTION.into(),
            None,
            Some(configuration),
            None,
            true,
        )
        .map_err(err)?;
        let collection = frontend.create_collection(request).await.map_err(err)?;
        let max_batch = frontend.get_max_batch_size() as usize;
        Ok(Store { frontend, system, db, collection: collection.collection_id, max_batch })
    }

    /// Insert or replace chunks with their embeddings.
    pub async fn upsert(&self, chunks: &[Chunk], embeddings: Vec<Vec<f32>>) -> Result<(), String> {
        assert_eq!(chunks.len(), embeddings.len());
        let mut embeddings = embeddings.into_iter();
        for part in chunks.chunks(self.max_batch.max(1)) {
            let vectors: Vec<Vec<f32>> = embeddings.by_ref().take(part.len()).collect();
            let metas = part
                .iter()
                .map(|c| {
                    let mut m = UpdateMetadata::new();
                    m.insert("book".into(), UpdateMetadataValue::Str(c.book.clone()));
                    m.insert("loc".into(), UpdateMetadataValue::Str(c.loc.clone()));
                    m.insert("ord".into(), UpdateMetadataValue::Int(c.ord));
                    Some(m)
                })
                .collect();
            let request = UpsertCollectionRecordsRequest::try_new(
                TENANT.into(),
                DATABASE.into(),
                self.collection,
                part.iter().map(|c| c.id.clone()).collect(),
                vectors,
                Some(part.iter().map(|c| Some(c.text.clone())).collect()),
                None,
                Some(metas),
            )
            .map_err(err)?;
            self.frontend.clone().upsert(request).await.map_err(err)?;
        }
        Ok(())
    }

    /// Delete every chunk of `book`.
    pub async fn delete_book(&self, book: &str) -> Result<(), String> {
        let filter = serde_json::json!({ "book": book }).to_string();
        let filter = RawWhereFields::from_json_str(Some(&filter), None)
            .map_err(err)?
            .parse()
            .map_err(err)?;
        let request = DeleteCollectionRecordsRequest::try_new(
            TENANT.into(),
            DATABASE.into(),
            self.collection,
            None,
            filter,
            None,
        )
        .map_err(err)?;
        Box::pin(self.frontend.clone().delete(request, String::new()))
            .await
            .map_err(err)?;
        Ok(())
    }

    /// The `n` chunks nearest to `embedding`.
    pub async fn query(&self, embedding: Vec<f32>, n: u32) -> Result<Vec<Hit>, String> {
        let request = QueryRequest::try_new(
            TENANT.into(),
            DATABASE.into(),
            self.collection,
            None,
            None,
            vec![embedding],
            n,
            IncludeList::default_query(),
        )
        .map_err(err)?;
        let r = self.frontend.clone().query(request).await.map_err(err)?;
        let ids = r.ids.into_iter().next().unwrap_or_default();
        let mut docs = r.documents.and_then(|d| d.into_iter().next()).unwrap_or_default().into_iter();
        let mut metas = r.metadatas.and_then(|m| m.into_iter().next()).unwrap_or_default().into_iter();
        let mut dists = r.distances.and_then(|d| d.into_iter().next()).unwrap_or_default().into_iter();
        let mut hits = Vec::with_capacity(ids.len());
        for _ in ids {
            let text = docs.next().flatten().unwrap_or_default();
            let meta = metas.next().flatten().unwrap_or_default();
            let distance = Some(dists.next().flatten().unwrap_or(f32::MAX));
            let s = |k: &str| match meta.get(k) {
                Some(MetadataValue::Str(s)) => s.clone(),
                _ => String::new(),
            };
            hits.push(Hit { book: s("book"), loc: s("loc"), text, distance, marks: Vec::new() });
        }
        Ok(hits)
    }

    /// The `n` best chunks for a full-text query, in the syntax of
    /// `fts5_term`.
    pub async fn fulltext(&self, query: &str, n: u32) -> Result<Vec<Hit>, String> {
        let rows: Vec<(String, String, String)> = sqlx::query_as(FULLTEXT_SQL)
            .bind(fts5_term(query))
            .bind(n)
            .fetch_all(self.db.get_conn())
            .await
            .map_err(err)?;
        Ok(rows
            .into_iter()
            .map(|(book, loc, text)| {
                let (text, marks) = split_marks(&text);
                Hit { book, loc, text, distance: None, marks }
            })
            .collect())
    }

    pub async fn shutdown(&self) {
        self.system.stop().await;
        self.system.join().await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test(flavor = "multi_thread")]
    async fn roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).await.unwrap();
        let unit = |i: usize| {
            let mut v = vec![0.0f32; 8];
            v[i] = 1.0;
            v
        };
        let chunk = |id: &str, book: &str| Chunk {
            id: id.into(),
            book: book.into(),
            loc: "p.1".into(),
            ord: 0,
            text: format!("text of {id}"),
        };
        let chunks = [chunk("a:0", "a"), chunk("a:1", "a"), chunk("b:0", "b")];
        store.upsert(&chunks, vec![unit(0), unit(1), unit(2)]).await.unwrap();

        let hits = store.query(unit(2), 3).await.unwrap();
        assert_eq!(hits.len(), 3);
        assert_eq!(hits[0].book, "b");
        assert_eq!(hits[0].text, "text of b:0");
        assert!(hits[0].distance.unwrap().abs() < 1e-5);

        store.delete_book("a").await.unwrap();
        let hits = store.query(unit(0), 3).await.unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].book, "b");

        // Reopening finds the same collection and data.
        store.shutdown().await;
        drop(store);
        let store = Store::open(dir.path()).await.unwrap();
        assert_eq!(store.query(unit(2), 3).await.unwrap().len(), 1);
        store.shutdown().await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn fulltext() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).await.unwrap();
        let chunk = |book: &str, text: &str| Chunk {
            id: format!("{book}:0"),
            book: book.into(),
            loc: "p.7".into(),
            ord: 0,
            text: text.into(),
        };
        let chunks = [
            chunk("a", "The fall of the Roman republic"),
            chunk("b", "The republic did not fall; l'empire came later"),
            chunk("c", "A note on title:page syntax"),
        ];
        store.upsert(&chunks, vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![0.6, 0.8]]).await.unwrap();

        // No semantic query first: the index must be current after upsert.
        for (q, expected) in [
            ("republic", &["a", "b"][..]),
            ("REPUBLIC fall", &["a", "b"]),
            ("\"fall of the\"", &["a"]),
            ("republic NOT roman", &["b"]),
            ("(roman OR title:page) NOT later", &["a", "c"]),
            ("l'empire", &["b"]),
            ("fall of roman", &["a"]),
            ("republic AND", &[]),
            ("absent", &[]),
        ] {
            let mut books: Vec<String> =
                store.fulltext(q, 10).await.unwrap().into_iter().map(|h| h.book).collect();
            books.sort();
            assert_eq!(books, expected, "{q}");
        }
        let hits = store.fulltext("roman", 10).await.unwrap();
        assert_eq!((hits[0].loc.as_str(), hits[0].distance), ("p.7", None));
        assert_eq!(hits[0].text, "The fall of the Roman republic");
        assert_eq!(hits[0].marks, [16..21]);
        let hits = store.fulltext("\"fall of the\" republic", 10).await.unwrap();
        assert_eq!(hits[0].marks, [4..15, 22..30]);
        assert_eq!(store.fulltext("republic", 1).await.unwrap().len(), 1);
        assert!(store.fulltext("(republic", 10).await.is_err());

        store.delete_book("a").await.unwrap();
        assert!(store.fulltext("roman", 10).await.unwrap().is_empty());
        store.shutdown().await;
    }
}
