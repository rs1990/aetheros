//! The persistent semantic store.
//!
//! Entries are named `namespace/path` and hold any bytes. Text entries are
//! split into pieces along their paragraphs, each piece is embedded by the model behind the alias
//! `embed`, and a search compares the query with every piece. Everything
//! is kept in one SQLite file, so it survives restarts and power loss; the
//! search index is rebuilt in memory from the stored vectors at start.
//!
//! Vectors from different models cannot be compared, so each is stored
//! with the model that made it and searches use one model, the *active*
//! one. When `embed` is pointed at another model, the pieces are embedded
//! again in the background at low priority while searches go on with the
//! old model; once every piece is done the new model becomes active and
//! the old vectors are deleted.
//!
//! The store has a size limit. When a write would pass it, the entries
//! unused for longest are removed until the store is at 85% of the limit;
//! pinned entries are never removed.
//!
//! The HTTP interface is implemented once, in [`Store::handle`], and used
//! by both the control-plane API and the agents' proxy.

use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard, RwLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use aether_core::scheduler::TaskPriority;
use aether_usdf::chunk;
use aether_usdf::index::{self, Index};
use rusqlite::{params, Connection, OptionalExtension};
use serde_json::{json, Value};

use crate::events::EventBus;
use crate::infer::Inference;

/// Largest single entry.
pub const MAX_ENTRY_BYTES: usize = 4 << 20;
/// Largest piece of text embedded as one. About 250 tokens of English,
/// within the limits of small embedding models.
const CHUNK_BYTES: usize = 1000;
/// Pieces shorter than this (headings, list items) are joined with what
/// follows them.
const CHUNK_MIN_BYTES: usize = 200;
/// Pieces sent to the model in one request.
const EMBED_BATCH: usize = 16;
const DEFAULT_LIMIT_BYTES: i64 = 256 << 20;
/// Eviction stops when the store is down to this share of its limit.
const LOW_WATER: f64 = 0.85;
/// The alias whose first model embeds for the store.
const EMBED_ALIAS: &str = "embed";
const MAX_RESULTS: usize = 50;
const MAX_LIST: usize = 1000;
/// Most text of the matching piece returned with a search result.
const SNIPPET_BYTES: usize = 300;
/// How often the background indexer looks for work when idle.
const IDLE_CHECK: Duration = Duration::from_secs(5);
/// Longest pause between attempts while the embedding model is failing.
const MAX_BACKOFF: Duration = Duration::from_secs(600);

const SCHEMA: &str = "
PRAGMA journal_mode = WAL;
PRAGMA synchronous = FULL;
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS entries(
    id INTEGER PRIMARY KEY,
    ns TEXT NOT NULL,
    path TEXT NOT NULL,
    content BLOB NOT NULL,
    bytes INTEGER NOT NULL,
    text INTEGER NOT NULL,
    created_ms INTEGER NOT NULL,
    updated_ms INTEGER NOT NULL,
    accessed_ms INTEGER NOT NULL,
    hits INTEGER NOT NULL DEFAULT 0,
    pinned INTEGER NOT NULL DEFAULT 0,
    UNIQUE(ns, path));
CREATE TABLE IF NOT EXISTS chunks(
    id INTEGER PRIMARY KEY,
    entry INTEGER NOT NULL REFERENCES entries(id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    start INTEGER NOT NULL,
    len INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS chunks_entry ON chunks(entry);
CREATE TABLE IF NOT EXISTS vectors(
    chunk INTEGER NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    model TEXT NOT NULL,
    vec BLOB NOT NULL,
    PRIMARY KEY(chunk, model)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL) WITHOUT ROWID;
";

/// Namespaces an agent may read and write, from its manifest.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Access {
    pub read: Vec<String>,
    pub write: Vec<String>,
}

/// An HTTP answer, independent of the server that sends it.
pub struct Reply {
    pub status: u16,
    pub content_type: &'static str,
    pub body: Vec<u8>,
}

impl Reply {
    fn json(value: Value) -> Self {
        Self { status: 200, content_type: "application/json", body: value.to_string().into() }
    }
}

/// A refused request: HTTP status and what to tell the caller.
type Refused = (u16, String);

fn sql<T>(result: rusqlite::Result<T>) -> Result<T, Refused> {
    result.map_err(|e| (500, format!("store: {e}")))
}

fn now_ms() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as i64)
}

/// 1 to 32 of `a-z 0-9 _ -`.
pub fn valid_namespace(name: &str) -> bool {
    (1..=32).contains(&name.len())
        && name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
}

/// A relative path of up to 512 bytes with no empty, `.` or `..` part and
/// no control characters.
pub fn valid_path(path: &str) -> bool {
    (1..=512).contains(&path.len())
        && !path.chars().any(char::is_control)
        && path.split('/').all(|part| !part.is_empty() && part != "." && part != "..")
}

/// Undo `%XX` escapes; `None` if malformed or not UTF-8.
fn percent_decode(text: &str) -> Option<String> {
    let mut out = Vec::with_capacity(text.len());
    let mut bytes = text.bytes();
    while let Some(b) = bytes.next() {
        if b == b'%' {
            let hex = [bytes.next()?, bytes.next()?];
            out.push(u8::from_str_radix(std::str::from_utf8(&hex).ok()?, 16).ok()?);
        } else {
            out.push(b);
        }
    }
    String::from_utf8(out).ok()
}

fn meta(db: &Connection, key: &str) -> Option<String> {
    db.query_row("SELECT value FROM meta WHERE key = ?1", [key], |r| r.get(0)).ok()
}

fn set_meta(db: &Connection, key: &str, value: &str) -> rusqlite::Result<()> {
    db.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?1, ?2)", [key, value]).map(|_| ())
}

fn limit_of(db: &Connection) -> i64 {
    meta(db, "limit_bytes").and_then(|v| v.parse().ok()).unwrap_or(DEFAULT_LIMIT_BYTES)
}

/// An entry removed to make room: id, namespace, path, size.
type Evicted = (i64, String, String, i64);

/// Delete the unpinned entries unused for longest, other than `keep`,
/// until `total` bytes are down to `target` or none are left.
fn evict(
    db: &Connection,
    mut total: i64,
    target: i64,
    keep: Option<i64>,
) -> rusqlite::Result<Vec<Evicted>> {
    let mut gone = Vec::new();
    let mut query = db.prepare(
        "SELECT id, ns, path, bytes FROM entries WHERE pinned = 0 AND id IS NOT ?1
         ORDER BY accessed_ms, id",
    )?;
    let candidates: Vec<Evicted> = query
        .query_map([keep], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?
        .collect::<rusqlite::Result<_>>()?;
    for candidate in candidates {
        if total <= target {
            break;
        }
        db.execute("DELETE FROM entries WHERE id = ?1", [candidate.0])?;
        total -= candidate.3;
        gone.push(candidate);
    }
    Ok(gone)
}

/// One piece of text to embed.
struct Piece {
    chunk: i64,
    entry: i64,
    ns: String,
    text: String,
}

pub struct Store {
    db: Mutex<Connection>,
    /// Vectors of the active model. Never held while taking `db`.
    index: RwLock<Index>,
    infer: Arc<Inference>,
    bus: Arc<EventBus>,
    /// Wakes the background indexer.
    wake: tokio::sync::Notify,
}

impl Store {
    pub fn open(
        path: &Path,
        infer: Arc<Inference>,
        bus: Arc<EventBus>,
    ) -> Result<Arc<Self>, String> {
        let db = Connection::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        db.execute_batch(SCHEMA).map_err(|e| format!("{}: {e}", path.display()))?;
        let store = Arc::new(Self {
            db: Mutex::new(db),
            index: RwLock::new(Index::new()),
            infer,
            bus,
            wake: tokio::sync::Notify::new(),
        });
        store.load_index();
        Ok(store)
    }

    fn db(&self) -> MutexGuard<'_, Connection> {
        self.db.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Fill the in-memory index from the active model's stored vectors.
    fn load_index(&self) {
        let mut fresh = Index::new();
        let db = self.db();
        if let Some(model) = meta(&db, "active_model") {
            let rows = db
                .prepare(
                    "SELECT v.chunk, c.entry, e.ns, v.vec FROM vectors v
                     JOIN chunks c ON c.id = v.chunk JOIN entries e ON e.id = c.entry
                     WHERE v.model = ?1",
                )
                .and_then(|mut query| {
                    query
                        .query_map([&model], |r| {
                            Ok((
                                r.get(0)?,
                                r.get(1)?,
                                r.get::<_, String>(2)?,
                                r.get::<_, Vec<u8>>(3)?,
                            ))
                        })?
                        .collect::<rusqlite::Result<Vec<(i64, i64, String, Vec<u8>)>>>()
                });
            for (chunk, entry, ns, vector) in rows.unwrap_or_default() {
                if let Some(vector) = index::decode(&vector) {
                    fresh.insert(chunk, entry, &ns, &vector);
                }
            }
        }
        *self.index.write().unwrap_or_else(|e| e.into_inner()) = fresh;
    }

    /// Make `model` the one searches use, dropping other models' vectors.
    fn activate(&self, model: &str) {
        {
            let db = self.db();
            let _ = set_meta(&db, "active_model", model);
            let _ = db.execute("DELETE FROM vectors WHERE model != ?1", [model]);
        }
        self.load_index();
    }

    /// The model searches use now, and the model `embed` asks for. With no
    /// usable active model, the wanted one is adopted at once.
    fn models(&self) -> (Option<String>, Option<String>) {
        let registry = self.infer.registry();
        let wanted = registry
            .resolve(EMBED_ALIAS)
            .and_then(|chain| chain.first().map(|target| target.model_id.clone()));
        let active = meta(&self.db(), "active_model");
        let usable = active.as_ref().is_some_and(|model| registry.models.contains_key(model));
        match &wanted {
            Some(model) if !usable => {
                self.activate(model);
                (wanted.clone(), wanted)
            }
            _ => (active, wanted),
        }
    }

    // --- writing ---------------------------------------------------------

    /// Store an entry, replacing one of the same name, and embed its text.
    pub async fn put(
        &self,
        agent: Option<&str>,
        ns: &str,
        path: &str,
        content: &[u8],
        priority: TaskPriority,
    ) -> Result<Value, Refused> {
        if content.len() > MAX_ENTRY_BYTES {
            let limit = MAX_ENTRY_BYTES >> 20;
            return Err((413, format!("an entry can hold at most {limit} MiB")));
        }
        let (entry, pieces, evicted) = self.write(ns, path, content)?;
        for (_, ns, path, bytes) in &evicted {
            self.bus.emit("store.evicted", None, json!({ "ns": ns, "path": path, "bytes": bytes }));
        }
        let chunks = pieces.len();
        let indexed = match self.models().0 {
            Some(model) if chunks > 0 => self.embed(&model, &pieces, priority).await.is_ok(),
            _ => false,
        };
        // Whatever was not embedded here is the background indexer's.
        self.wake.notify_one();
        let summary = json!({
            "ns": ns, "path": path, "bytes": content.len(), "chunks": chunks,
            "indexed": indexed, "evicted": evicted.len(),
        });
        self.bus.emit("store.put", agent, summary.clone());
        let _ = entry;
        Ok(summary)
    }

    /// The database part of `put`, in one transaction.
    fn write(
        &self,
        ns: &str,
        path: &str,
        content: &[u8],
    ) -> Result<(i64, Vec<Piece>, Vec<Evicted>), Refused> {
        let text = std::str::from_utf8(content).ok();
        let now = now_ms();
        let size = content.len() as i64;
        let mut db = self.db();
        let limit = limit_of(&db);
        let tx = sql(db.transaction())?;
        let old: Option<(i64, i64)> = sql(tx
            .query_row(
                "SELECT id, bytes FROM entries WHERE ns = ?1 AND path = ?2",
                [ns, path],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional())?;
        let total: i64 =
            sql(tx.query_row("SELECT COALESCE(SUM(bytes), 0) FROM entries", [], |r| r.get(0)))?;
        let after = total - old.map_or(0, |o| o.1) + size;
        let evicted = if after > limit {
            sql(evict(&tx, after, (limit as f64 * LOW_WATER) as i64, old.map(|o| o.0)))?
        } else {
            Vec::new()
        };
        if after - evicted.iter().map(|e| e.3).sum::<i64>() > limit {
            // Dropping the transaction undoes the evictions.
            let limit = limit >> 20;
            return Err((
                507,
                format!("the store is full ({limit} MiB limit; the rest is pinned)"),
            ));
        }
        let entry = match old {
            Some((id, _)) => {
                sql(tx.execute("DELETE FROM chunks WHERE entry = ?1", [id]))?;
                sql(tx.execute(
                    "UPDATE entries SET content = ?1, bytes = ?2, text = ?3, updated_ms = ?4,
                     accessed_ms = ?4 WHERE id = ?5",
                    params![content, size, text.is_some(), now, id],
                ))?;
                id
            }
            None => {
                sql(tx.execute(
                    "INSERT INTO entries(ns, path, content, bytes, text, created_ms, updated_ms,
                     accessed_ms) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?6, ?6)",
                    params![ns, path, content, size, text.is_some(), now],
                ))?;
                tx.last_insert_rowid()
            }
        };
        let mut pieces = Vec::new();
        for (seq, range) in
            chunk::split(text.unwrap_or(""), CHUNK_MIN_BYTES, CHUNK_BYTES).into_iter().enumerate()
        {
            sql(tx.execute(
                "INSERT INTO chunks(entry, seq, start, len) VALUES (?1, ?2, ?3, ?4)",
                params![entry, seq as i64, range.start as i64, range.len() as i64],
            ))?;
            let text = text.unwrap_or("")[range].to_owned();
            pieces.push(Piece { chunk: tx.last_insert_rowid(), entry, ns: ns.to_owned(), text });
        }
        sql(tx.commit())?;
        drop(db);
        let mut index = self.index.write().unwrap_or_else(|e| e.into_inner());
        index.remove_entry(entry);
        for gone in &evicted {
            index.remove_entry(gone.0);
        }
        Ok((entry, pieces, evicted))
    }

    /// Embed `pieces` with `model` and keep the vectors. Fails only when
    /// the model cannot be used at all; a piece that a working model
    /// refuses is recorded as having no vector, so it is not tried again.
    async fn embed(
        &self,
        model: &str,
        pieces: &[Piece],
        priority: TaskPriority,
    ) -> Result<(), String> {
        let mut works = false;
        for batch in pieces.chunks(EMBED_BATCH) {
            let texts: Vec<&str> = batch.iter().map(|piece| piece.text.as_str()).collect();
            if let Ok(vectors) = self.infer.embed(model, &texts, priority).await {
                works = true;
                self.keep(model, batch, &vectors);
                continue;
            }
            // Something in the batch failed: find out what, one at a time.
            for piece in batch {
                match self.infer.embed(model, &[&piece.text], priority).await {
                    Ok(vectors) => {
                        works = true;
                        self.keep(model, std::slice::from_ref(piece), &vectors);
                    }
                    Err(error) => {
                        // Is it the model or this text? Ask about a text
                        // that any working model accepts.
                        works = works || self.infer.embed(model, &["test"], priority).await.is_ok();
                        if !works {
                            return Err(error);
                        }
                        self.keep(model, std::slice::from_ref(piece), &[Vec::new()]);
                    }
                }
            }
        }
        Ok(())
    }

    /// Store one vector per piece; index those of the active model. An
    /// empty vector marks a piece that cannot be embedded.
    fn keep(&self, model: &str, pieces: &[Piece], vectors: &[Vec<f32>]) {
        let mut fresh = Vec::new();
        let active = {
            let db = self.db();
            for (piece, vector) in pieces.iter().zip(vectors) {
                // The piece may have been replaced or removed meanwhile, or
                // embedded by another task: then there is nothing to add.
                let added = db.execute(
                    "INSERT OR IGNORE INTO vectors(chunk, model, vec)
                     SELECT ?1, ?2, ?3 WHERE EXISTS (SELECT 1 FROM chunks WHERE id = ?1)",
                    params![piece.chunk, model, index::encode(vector)],
                );
                if added == Ok(1) {
                    fresh.push((piece, vector));
                }
            }
            meta(&db, "active_model").as_deref() == Some(model)
        };
        if active {
            let mut index = self.index.write().unwrap_or_else(|e| e.into_inner());
            for (piece, vector) in fresh {
                index.insert(piece.chunk, piece.entry, &piece.ns, vector);
            }
        }
    }

    /// Remove an entry; false if there was none.
    pub fn delete(&self, agent: Option<&str>, ns: &str, path: &str) -> Result<bool, Refused> {
        let gone: Option<i64> = sql(self
            .db()
            .query_row(
                "DELETE FROM entries WHERE ns = ?1 AND path = ?2 RETURNING id",
                [ns, path],
                |r| r.get(0),
            )
            .optional())?;
        if let Some(entry) = gone {
            self.index.write().unwrap_or_else(|e| e.into_inner()).remove_entry(entry);
            self.bus.emit("store.deleted", agent, json!({ "ns": ns, "path": path }));
        }
        Ok(gone.is_some())
    }

    /// Pin or unpin an entry; false if there is none.
    pub fn pin(&self, ns: &str, path: &str, pinned: bool) -> Result<bool, Refused> {
        let changed = sql(self.db().execute(
            "UPDATE entries SET pinned = ?3 WHERE ns = ?1 AND path = ?2",
            params![ns, path, pinned],
        ))?;
        Ok(changed == 1)
    }

    /// Set the size limit, and make room at once if the store is over it.
    pub fn set_limit(&self, bytes: i64) -> Result<(), Refused> {
        let evicted = {
            let db = self.db();
            sql(set_meta(&db, "limit_bytes", &bytes.to_string()))?;
            let total: i64 =
                sql(db.query_row("SELECT COALESCE(SUM(bytes), 0) FROM entries", [], |r| r.get(0)))?;
            if total > bytes {
                sql(evict(&db, total, (bytes as f64 * LOW_WATER) as i64, None))?
            } else {
                Vec::new()
            }
        };
        let mut index = self.index.write().unwrap_or_else(|e| e.into_inner());
        for (entry, ns, path, bytes) in &evicted {
            index.remove_entry(*entry);
            self.bus.emit("store.evicted", None, json!({ "ns": ns, "path": path, "bytes": bytes }));
        }
        Ok(())
    }

    // --- reading ---------------------------------------------------------

    /// An entry's content and whether it is text. Counts as a use.
    pub fn get(&self, ns: &str, path: &str) -> Result<Option<(Vec<u8>, bool)>, Refused> {
        sql(self
            .db()
            .query_row(
                "UPDATE entries SET accessed_ms = ?3, hits = hits + 1 WHERE ns = ?1 AND path = ?2
                 RETURNING content, text",
                params![ns, path, now_ms()],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional())
    }

    /// Entries of a namespace whose path starts with `prefix`, by path.
    pub fn list(&self, ns: &str, prefix: &str, limit: usize) -> Result<Vec<Value>, Refused> {
        let db = self.db();
        let mut query = sql(db.prepare(
            "SELECT path, bytes, text, updated_ms, pinned FROM entries
             WHERE ns = ?1 AND substr(path, 1, length(?2)) = ?2 ORDER BY path LIMIT ?3",
        ))?;
        let rows = sql(query.query_map(params![ns, prefix, limit.min(MAX_LIST) as i64], |r| {
            Ok(json!({
                "path": r.get::<_, String>(0)?, "bytes": r.get::<_, i64>(1)?,
                "text": r.get::<_, bool>(2)?, "updated_ms": r.get::<_, i64>(3)?,
                "pinned": r.get::<_, bool>(4)?,
            }))
        }))?;
        sql(rows.collect())
    }

    // The file view's queries. They do not count as use, except `touch`.

    pub fn namespaces(&self) -> Vec<String> {
        let db = self.db();
        db.prepare("SELECT DISTINCT ns FROM entries ORDER BY ns")
            .and_then(|mut query| query.query_map([], |r| r.get(0))?.collect())
            .unwrap_or_default()
    }

    /// What is directly inside the directory `dir` of a namespace (`""`
    /// for its top): name, whether it is a directory, size, modified time.
    /// A name that is both an entry and a directory is listed as the
    /// directory.
    pub fn children(&self, ns: &str, dir: &str) -> Vec<(String, bool, u64, i64)> {
        let prefix = if dir.is_empty() { String::new() } else { format!("{dir}/") };
        let rows: Vec<(String, u64, i64)> = {
            let db = self.db();
            db.prepare(
                "SELECT path, bytes, updated_ms FROM entries
                 WHERE ns = ?1 AND substr(path, 1, length(?2)) = ?2 ORDER BY path",
            )
            .and_then(|mut query| {
                query
                    .query_map([ns, prefix.as_str()], |r| {
                        Ok((r.get(0)?, r.get::<_, i64>(1)? as u64, r.get(2)?))
                    })?
                    .collect()
            })
            .unwrap_or_default()
        };
        let mut children: Vec<(String, bool, u64, i64)> = Vec::new();
        for (path, bytes, updated) in rows {
            let rest = &path[prefix.len()..];
            let (name, is_dir) = match rest.split_once('/') {
                Some((name, _)) => (name, true),
                None => (rest, false),
            };
            match children.iter_mut().find(|child| child.0 == name) {
                Some(child) => child.1 |= is_dir,
                None => children.push((name.to_owned(), is_dir, bytes, updated)),
            }
        }
        children
    }

    /// Size and modified time of an entry.
    pub fn stat(&self, ns: &str, path: &str) -> Option<(u64, i64)> {
        self.db()
            .query_row(
                "SELECT bytes, updated_ms FROM entries WHERE ns = ?1 AND path = ?2",
                [ns, path],
                |r| Ok((r.get::<_, i64>(0)? as u64, r.get(1)?)),
            )
            .ok()
    }

    /// Up to `len` bytes of an entry from `offset`.
    pub fn read_at(&self, ns: &str, path: &str, offset: u64, len: u32) -> Option<Vec<u8>> {
        self.db()
            .query_row(
                "SELECT substr(content, ?3, ?4) FROM entries WHERE ns = ?1 AND path = ?2",
                params![ns, path, offset as i64 + 1, len],
                |r| r.get(0),
            )
            .ok()
    }

    /// Record a use of an entry.
    pub fn touch(&self, ns: &str, path: &str) {
        let _ = self.db().execute(
            "UPDATE entries SET accessed_ms = ?3, hits = hits + 1 WHERE ns = ?1 AND path = ?2",
            params![ns, path, now_ms()],
        );
    }

    /// Entries most similar in meaning to `query`, best first. `spaces`
    /// limits the search to those namespaces; `None` searches all.
    pub async fn search(
        &self,
        query: &str,
        spaces: Option<&[String]>,
        limit: usize,
        priority: TaskPriority,
    ) -> Result<Value, Refused> {
        let Some(model) = self.models().0 else {
            let why = format!("no embedding model: point the alias `{EMBED_ALIAS}` at one");
            return Err((503, why));
        };
        let vector = match self.infer.embed(&model, &[query], priority).await {
            Ok(mut vectors) => vectors.remove(0),
            Err(error) => return Err((503, format!("cannot embed the query: {error}"))),
        };
        let allow = |ns: &str| spaces.is_none_or(|list| list.iter().any(|s| s == ns));
        let hits = self.index.read().unwrap_or_else(|e| e.into_inner()).search(
            &vector,
            allow,
            limit.clamp(1, MAX_RESULTS),
        );
        let db = self.db();
        let mut results = Vec::new();
        for hit in hits {
            let found: Option<(String, String, Vec<u8>)> = sql(db
                .query_row(
                    "SELECT e.ns, e.path, substr(e.content, c.start + 1, c.len) FROM chunks c
                     JOIN entries e ON e.id = c.entry WHERE c.id = ?1",
                    [hit.chunk],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
                )
                .optional())?;
            // Removed since the index was read: not a result.
            let Some((ns, path, text)) = found else { continue };
            let text = String::from_utf8_lossy(&text);
            let mut end = text.len().min(SNIPPET_BYTES);
            while !text.is_char_boundary(end) {
                end -= 1;
            }
            let score = (f64::from(hit.score) * 10_000.0).round() / 10_000.0;
            results.push(json!({ "ns": ns, "path": path, "score": score, "text": &text[..end] }));
        }
        Ok(json!({ "model": model, "results": results }))
    }

    /// Sizes, namespaces and the state of the index.
    pub fn status(&self) -> Result<Value, Refused> {
        let (active, wanted) = self.models();
        let vectors = self.index.read().unwrap_or_else(|e| e.into_inner()).len();
        let db = self.db();
        let mut query = sql(
            db.prepare("SELECT ns, COUNT(*), SUM(bytes) FROM entries GROUP BY ns ORDER BY ns")
        )?;
        let spaces: Vec<(String, i64, i64)> =
            sql(sql(query.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?))))?.collect())?;
        let pending: i64 = match wanted.as_ref().or(active.as_ref()) {
            Some(model) => sql(db.query_row(
                "SELECT COUNT(*) FROM chunks c WHERE NOT EXISTS
                 (SELECT 1 FROM vectors v WHERE v.chunk = c.id AND v.model = ?1)",
                [model],
                |r| r.get(0),
            ))?,
            None => 0,
        };
        Ok(json!({
            "entries": spaces.iter().map(|s| s.1).sum::<i64>(),
            "bytes": spaces.iter().map(|s| s.2).sum::<i64>(),
            "limit_bytes": limit_of(&db),
            "namespaces": spaces.iter().map(|(name, entries, bytes)| {
                json!({ "name": name, "entries": entries, "bytes": bytes })
            }).collect::<Vec<_>>(),
            "index": { "model": active, "wanted": wanted, "vectors": vectors, "pending": pending },
        }))
    }

    // --- background indexing ---------------------------------------------

    /// One step of background work: embed a batch of pieces that have no
    /// vector yet, or complete a change of model. `Ok(false)` means there
    /// was nothing to do.
    async fn index_step(&self) -> Result<bool, String> {
        let (active, wanted) = self.models();
        // The active model first: searches depend on it.
        for model in [&active, &wanted].into_iter().flatten() {
            let pieces: Vec<Piece> = {
                let db = self.db();
                let mut query = db
                    .prepare(
                        "SELECT c.id, c.entry, e.ns, substr(e.content, c.start + 1, c.len)
                         FROM chunks c JOIN entries e ON e.id = c.entry WHERE NOT EXISTS
                         (SELECT 1 FROM vectors v WHERE v.chunk = c.id AND v.model = ?1)
                         LIMIT ?2",
                    )
                    .map_err(|e| e.to_string())?;
                let rows = query
                    .query_map(params![model, EMBED_BATCH as i64], |r| {
                        let text: Vec<u8> = r.get(3)?;
                        Ok(Piece {
                            chunk: r.get(0)?,
                            entry: r.get(1)?,
                            ns: r.get(2)?,
                            text: String::from_utf8_lossy(&text).into_owned(),
                        })
                    })
                    .map_err(|e| e.to_string())?;
                rows.collect::<rusqlite::Result<_>>().map_err(|e| e.to_string())?
            };
            if !pieces.is_empty() {
                self.embed(model, &pieces, TaskPriority::Background).await?;
                return Ok(true);
            }
        }
        match (active, wanted) {
            (Some(old), Some(new)) if old != new => {
                // Every piece has a vector from the new model.
                self.activate(&new);
                let vectors = self.index.read().unwrap_or_else(|e| e.into_inner()).len();
                let data = json!({ "model": new, "previous": old, "vectors": vectors });
                self.bus.emit("store.reindexed", None, data);
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    /// Run the background indexer until the process ends.
    pub fn start(self: &Arc<Self>) {
        let store = self.clone();
        tokio::spawn(async move {
            let mut pause = IDLE_CHECK;
            loop {
                match store.index_step().await {
                    Ok(true) => {
                        pause = IDLE_CHECK;
                        continue;
                    }
                    Ok(false) => pause = IDLE_CHECK,
                    // The model is failing: try again, less and less often.
                    Err(_) => pause = (pause * 2).min(MAX_BACKOFF),
                }
                let _ = tokio::time::timeout(pause, store.wake.notified()).await;
            }
        });
    }

    // --- HTTP ------------------------------------------------------------

    /// Answer a request under `/v1/store`; `target` is what follows that
    /// prefix, query included. `agent` is the calling agent and its
    /// permissions, or `None` for the operator.
    ///
    ///   GET    (empty)                 sizes and index state (operator)
    ///   PUT    /limit                  body {"mb": N} (operator)
    ///   POST   /search                 body {"query", "namespaces"?, "limit"?}
    ///   GET    /entries/{ns}           list; ?prefix=&limit=
    ///   GET    /entries/{ns}/{path}    content
    ///   PUT    /entries/{ns}/{path}    store the body
    ///   DELETE /entries/{ns}/{path}
    ///   PUT    /pins/{ns}/{path}       never evict; DELETE undoes it
    pub async fn handle(
        &self,
        agent: Option<(&str, &Access)>,
        method: &str,
        target: &str,
        body: &[u8],
        priority: TaskPriority,
    ) -> Reply {
        match self.route(agent, method, target, body, priority).await {
            Ok(reply) => reply,
            Err((status, message)) => {
                if status == 403 {
                    let data =
                        json!({ "request": format!("{method} {target}"), "reason": message });
                    self.bus.emit("store.denied", agent.map(|a| a.0), data);
                }
                Reply { status, ..Reply::json(json!({ "error": message })) }
            }
        }
    }

    async fn route(
        &self,
        agent: Option<(&str, &Access)>,
        method: &str,
        target: &str,
        body: &[u8],
        priority: TaskPriority,
    ) -> Result<Reply, Refused> {
        let (path, query) = target.split_once('?').unwrap_or((target, ""));
        let path = percent_decode(path).ok_or((400, "the path is not valid".to_owned()))?;
        let mut parts = path.trim_start_matches('/').splitn(3, '/');
        let area = parts.next().unwrap_or("");
        let (ns, name) = (parts.next(), parts.next());
        let who = agent.map(|a| a.0);

        // May the caller read (or write) this namespace?
        let may = |ns: &str, write: bool| -> Result<(), Refused> {
            if !valid_namespace(ns) {
                return Err((400, format!("'{ns}' is not a namespace name")));
            }
            let Some((_, access)) = agent else { return Ok(()) };
            let (list, verb) =
                if write { (&access.write, "write") } else { (&access.read, "read") };
            if list.iter().any(|allowed| allowed == ns) {
                return Ok(());
            }
            Err((403, format!("this agent may not {verb} the namespace '{ns}'")))
        };
        let operator = || match agent {
            None => Ok(()),
            Some(_) => Err((403, "only the operator may do this".to_owned())),
        };
        let named = |name: Option<&str>| -> Result<String, Refused> {
            let name = name.unwrap_or("");
            if !valid_path(name) {
                return Err((400, format!("'{name}' is not an entry path")));
            }
            Ok(name.to_owned())
        };
        let missing = |ns: &str, name: &str| (404, format!("no entry '{ns}/{name}'"));

        match (method, area, ns, name) {
            ("GET", "", None, None) => {
                operator()?;
                Ok(Reply::json(self.status()?))
            }
            ("PUT", "limit", None, None) => {
                operator()?;
                let megabytes = serde_json::from_slice::<Value>(body)
                    .ok()
                    .and_then(|v| v["mb"].as_i64())
                    .filter(|mb| (1..=1 << 20).contains(mb))
                    .ok_or((400, "body must be {\"mb\": N} with N from 1 to 1048576".to_owned()))?;
                self.set_limit(megabytes << 20)?;
                Ok(Reply::json(json!({ "limit_bytes": megabytes << 20 })))
            }
            ("POST", "search", None, None) => {
                let request: Value = serde_json::from_slice(body)
                    .map_err(|e| (400, format!("request body: {e}")))?;
                let query = request["query"].as_str().map(str::trim).filter(|q| !q.is_empty());
                let query =
                    query.ok_or((400, "\"query\" must be a non-empty string".to_owned()))?;
                let spaces: Option<Vec<String>> = match &request["namespaces"] {
                    Value::Null => agent.map(|(_, access)| access.read.clone()),
                    Value::Array(list) => {
                        let mut spaces = Vec::new();
                        for ns in list {
                            let ns = ns.as_str().unwrap_or("");
                            may(ns, false)?;
                            spaces.push(ns.to_owned());
                        }
                        Some(spaces)
                    }
                    _ => return Err((400, "\"namespaces\" must be a list of names".to_owned())),
                };
                if agent.is_some() && spaces.as_ref().is_some_and(Vec::is_empty) {
                    return Err((403, "this agent may not read any namespace".to_owned()));
                }
                let limit = request["limit"].as_u64().unwrap_or(10) as usize;
                Ok(Reply::json(self.search(query, spaces.as_deref(), limit, priority).await?))
            }
            ("GET", "entries", Some(ns), None) => {
                may(ns, false)?;
                let mut prefix = String::new();
                let mut limit = MAX_LIST;
                for (key, value) in query.split('&').filter_map(|pair| pair.split_once('=')) {
                    let value = percent_decode(value).ok_or((400, "bad query".to_owned()))?;
                    match key {
                        "prefix" => prefix = value,
                        "limit" => {
                            limit = value.parse().map_err(|_| (400, "bad limit".to_owned()))?
                        }
                        _ => {}
                    }
                }
                Ok(Reply::json(json!({ "ns": ns, "entries": self.list(ns, &prefix, limit)? })))
            }
            ("GET", "entries", Some(ns), name) => {
                may(ns, false)?;
                let name = named(name)?;
                let (content, text) = self.get(ns, &name)?.ok_or_else(|| missing(ns, &name))?;
                let kind =
                    if text { "text/plain; charset=utf-8" } else { "application/octet-stream" };
                Ok(Reply { status: 200, content_type: kind, body: content })
            }
            ("PUT", "entries", Some(ns), name) => {
                may(ns, true)?;
                let name = named(name)?;
                Ok(Reply::json(self.put(who, ns, &name, body, priority).await?))
            }
            ("DELETE", "entries", Some(ns), name) => {
                may(ns, true)?;
                let name = named(name)?;
                match self.delete(who, ns, &name)? {
                    true => Ok(Reply::json(json!({ "deleted": format!("{ns}/{name}") }))),
                    false => Err(missing(ns, &name)),
                }
            }
            ("PUT" | "DELETE", "pins", Some(ns), name) => {
                may(ns, true)?;
                let name = named(name)?;
                match self.pin(ns, &name, method == "PUT")? {
                    true => Ok(Reply::json(json!({ "pinned": method == "PUT" }))),
                    false => Err(missing(ns, &name)),
                }
            }
            (_, "" | "limit" | "search" | "entries" | "pins", ..) => {
                Err((405, format!("{method} is not supported here")))
            }
            _ => Err((404, "no such store resource".to_owned())),
        }
    }
}

#[cfg(test)]
mod tests;
