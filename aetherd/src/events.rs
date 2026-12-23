//! The event bus: one ordered stream of everything that happens.
//!
//! Every agent start and exit, network decision and (later) message, tool
//! call and inference emits exactly one event here. Metrics, evaluation and
//! the live agent view all read this stream; nothing else is instrumented.
//!
//! Costs are bounded: a fixed-size in-memory ring serves recent history, a
//! broadcast channel feeds live subscribers, and a single writer thread
//! appends to a size-capped log on disk. Emitting never blocks on I/O; if
//! the disk falls behind, log lines are dropped and counted rather than
//! queued without limit.

use std::collections::VecDeque;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::{broadcast, mpsc};

/// Events kept in memory for `since` queries.
pub const RING_CAPACITY: usize = 4096;
/// Events buffered between emitters and the disk writer.
const LOG_QUEUE: usize = 4096;
/// The log is rotated to `events.1.jsonl` at this size; one old file is kept.
const LOG_MAX_BYTES: u64 = 8 << 20;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Event {
    /// Strictly increasing, without gaps, across restarts.
    pub seq: u64,
    /// Milliseconds since the Unix epoch.
    pub ts_ms: u64,
    /// Dotted name, e.g. `agent.started`.
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent: Option<String>,
    #[serde(default)]
    pub data: Value,
}

/// Milliseconds since the Unix epoch.
pub fn now_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64)
}

struct Inner {
    ring: VecDeque<Arc<Event>>,
    next_seq: u64,
}

pub struct EventBus {
    inner: Mutex<Inner>,
    live: broadcast::Sender<Arc<Event>>,
    log: Mutex<Option<mpsc::Sender<Arc<Event>>>>,
    dropped: AtomicU64,
    writer: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl EventBus {
    /// A bus that keeps events in memory only.
    #[cfg(test)]
    pub fn in_memory() -> Self {
        Self::build(1, None, None)
    }

    /// A bus that also appends to `dir/events.jsonl`, continuing the
    /// sequence from what is already there.
    pub fn with_log(dir: &Path) -> std::io::Result<Self> {
        fs::create_dir_all(dir)?;
        let path = dir.join("events.jsonl");
        let next_seq = last_seq(&path).map_or(1, |s| s + 1);
        let mut file = OpenOptions::new().create(true).append(true).open(&path)?;
        if !ends_with_newline(&path) {
            // A crash left a partial last line; end it so the next event
            // starts on a line of its own.
            file.write_all(b"\n")?;
        }
        let (tx, rx) = mpsc::channel(LOG_QUEUE);
        let writer = std::thread::Builder::new()
            .name("event-log".into())
            .spawn(move || write_log(rx, file, path))?;
        Ok(Self::build(next_seq, Some(tx), Some(writer)))
    }

    fn build(
        next_seq: u64,
        log: Option<mpsc::Sender<Arc<Event>>>,
        writer: Option<std::thread::JoinHandle<()>>,
    ) -> Self {
        Self {
            inner: Mutex::new(Inner { ring: VecDeque::with_capacity(RING_CAPACITY), next_seq }),
            live: broadcast::channel(1024).0,
            log: Mutex::new(log),
            dropped: AtomicU64::new(0),
            writer: Mutex::new(writer),
        }
    }

    /// Record an event and return its sequence number.
    pub fn emit(&self, kind: &str, agent: Option<&str>, data: Value) -> u64 {
        let ts_ms = now_ms();
        // Sequence assignment, ring insertion and hand-off happen under one
        // lock so that every consumer sees events in sequence order.
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let seq = inner.next_seq;
        inner.next_seq += 1;
        let event = Arc::new(Event {
            seq,
            ts_ms,
            kind: kind.to_owned(),
            agent: agent.map(str::to_owned),
            data,
        });
        if inner.ring.len() == RING_CAPACITY {
            inner.ring.pop_front();
        }
        inner.ring.push_back(event.clone());
        if let Some(log) = &*self.log.lock().unwrap_or_else(|e| e.into_inner()) {
            if log.try_send(event.clone()).is_err() {
                self.dropped.fetch_add(1, Ordering::Relaxed);
            }
        }
        // No subscribers is not an error.
        let _ = self.live.send(event);
        seq
    }

    /// Up to `limit` events with `seq > after`, oldest first, from memory.
    pub fn since(&self, after: u64, limit: usize) -> Vec<Arc<Event>> {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        // The ring is contiguous in seq, so the start index is arithmetic.
        let first = inner.ring.front().map_or(0, |e| e.seq);
        let skip = (after + 1).saturating_sub(first) as usize;
        inner.ring.iter().skip(skip).take(limit).cloned().collect()
    }

    /// Sequence number of the newest event, or 0 if there is none yet.
    pub fn last_seq(&self) -> u64 {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).next_seq - 1
    }

    /// Oldest sequence number still held in memory, or 0 if empty.
    pub fn oldest_seq(&self) -> u64 {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.ring.front().map_or(0, |e| e.seq)
    }

    /// Events that could not be written to disk because the writer fell behind.
    pub fn dropped_log_lines(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }

    pub fn subscribe(&self) -> broadcast::Receiver<Arc<Event>> {
        self.live.subscribe()
    }

    /// Stop accepting log writes and wait until everything queued is on disk.
    pub fn close(&self) {
        *self.log.lock().unwrap_or_else(|e| e.into_inner()) = None;
        if let Some(writer) = self.writer.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = writer.join();
        }
    }
}

/// Append events to the log until every sender is gone.
fn write_log(mut rx: mpsc::Receiver<Arc<Event>>, file: File, path: PathBuf) {
    let mut size = file.metadata().map_or(0, |m| m.len());
    let mut out = BufWriter::new(file);
    let mut batch = Vec::with_capacity(256);
    // Blocks until at least one event is available, then takes whatever else
    // is queued, so bursts become one write and one flush.
    while rx.blocking_recv_many(&mut batch, 256) > 0 {
        for event in batch.drain(..) {
            let Ok(mut line) = serde_json::to_vec(&*event) else { continue };
            line.push(b'\n');
            if out.write_all(&line).is_ok() {
                size += line.len() as u64;
            }
        }
        let _ = out.flush();
        if size >= LOG_MAX_BYTES {
            let _ = fs::rename(&path, path.with_file_name("events.1.jsonl"));
            if let Ok(file) = OpenOptions::new().create(true).append(true).open(&path) {
                out = BufWriter::new(file);
                size = 0;
            }
        }
    }
    let _ = out.flush();
}

/// The last `max` bytes of a file.
pub fn read_tail(path: &Path, max: u64) -> Option<Vec<u8>> {
    let mut file = File::open(path).ok()?;
    let len = file.metadata().ok()?.len();
    let window = len.min(max);
    file.seek(SeekFrom::Start(len - window)).ok()?;
    let mut tail = Vec::with_capacity(window as usize);
    file.take(window).read_to_end(&mut tail).ok()?;
    Some(tail)
}

/// True for an empty or missing file, or one whose last byte is a newline.
fn ends_with_newline(path: &Path) -> bool {
    read_tail(path, 1).is_none_or(|t| t.last().is_none_or(|b| *b == b'\n'))
}

/// Sequence number of the last complete line in an event log.
fn last_seq(path: &Path) -> Option<u64> {
    // One event line is far smaller than this window. The window may begin
    // inside a line or a multi-byte character; that line fails to parse and
    // is skipped.
    let tail = read_tail(path, 256 * 1024)?;
    String::from_utf8_lossy(&tail)
        .lines()
        .rev()
        .find_map(|line| serde_json::from_str::<Event>(line).ok())
        .map(|e| e.seq)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("aether-events-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn sequence_starts_at_one_and_has_no_gaps() {
        let bus = EventBus::in_memory();
        assert_eq!(bus.last_seq(), 0);
        assert_eq!(bus.oldest_seq(), 0);
        assert_eq!(bus.emit("a", None, Value::Null), 1);
        assert_eq!(bus.emit("b", Some("x"), json!({"k": 1})), 2);
        let all = bus.since(0, 10);
        assert_eq!(all.iter().map(|e| e.seq).collect::<Vec<_>>(), [1, 2]);
        assert_eq!(all[1].agent.as_deref(), Some("x"));
        assert_eq!(all[1].data["k"], 1);
    }

    #[test]
    fn since_respects_cursor_and_limit() {
        let bus = EventBus::in_memory();
        for _ in 0..10 {
            bus.emit("e", None, Value::Null);
        }
        let seqs = |after, limit| bus.since(after, limit).iter().map(|e| e.seq).collect::<Vec<_>>();
        assert_eq!(seqs(7, 10), [8, 9, 10]);
        assert_eq!(seqs(0, 2), [1, 2]);
        assert!(seqs(10, 10).is_empty(), "nothing after the newest");
        assert!(seqs(99, 10).is_empty(), "cursor beyond the end");
        assert!(seqs(0, 0).is_empty());
    }

    #[test]
    fn ring_drops_oldest_at_capacity() {
        let bus = EventBus::in_memory();
        for _ in 0..RING_CAPACITY + 5 {
            bus.emit("e", None, Value::Null);
        }
        assert_eq!(bus.oldest_seq(), 6);
        assert_eq!(bus.last_seq(), RING_CAPACITY as u64 + 5);
        // A cursor older than the ring returns what is still held, in order.
        let got = bus.since(0, 3);
        assert_eq!(got.iter().map(|e| e.seq).collect::<Vec<_>>(), [6, 7, 8]);
        assert_eq!(bus.since(6, 1)[0].seq, 7);
    }

    #[test]
    fn subscribers_receive_in_order() {
        let bus = EventBus::in_memory();
        let mut rx = bus.subscribe();
        bus.emit("one", None, Value::Null);
        bus.emit("two", None, Value::Null);
        assert_eq!(rx.try_recv().unwrap().kind, "one");
        assert_eq!(rx.try_recv().unwrap().kind, "two");
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn log_persists_and_sequence_continues_after_restart() {
        let dir = temp_dir("restart");
        let bus = EventBus::with_log(&dir).unwrap();
        bus.emit("first", Some("a"), json!({"n": 1}));
        bus.emit("second", None, Value::Null);
        bus.close();
        assert_eq!(bus.dropped_log_lines(), 0);

        let text = fs::read_to_string(dir.join("events.jsonl")).unwrap();
        let lines: Vec<Event> = text.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        assert_eq!(lines.len(), 2);
        assert_eq!((lines[0].seq, lines[0].kind.as_str()), (1, "first"));
        assert_eq!(lines[1].seq, 2);

        let bus = EventBus::with_log(&dir).unwrap();
        assert_eq!(bus.emit("third", None, Value::Null), 3);
        bus.close();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn restart_ignores_a_torn_last_line() {
        let dir = temp_dir("torn");
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("events.jsonl"),
            "{\"seq\":41,\"ts_ms\":1,\"kind\":\"a\",\"data\":null}\n{\"seq\":42,\"ts_ms\":1,\"ki",
        )
        .unwrap();
        let bus = EventBus::with_log(&dir).unwrap();
        assert_eq!(bus.emit("next", None, Value::Null), 42);
        bus.close();
        let text = fs::read_to_string(dir.join("events.jsonl")).unwrap();
        let last: Event = serde_json::from_str(text.lines().last().unwrap()).unwrap();
        assert_eq!(last.kind, "next", "new event must not be glued to the torn line");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn empty_or_missing_log_starts_at_one() {
        let dir = temp_dir("empty");
        let bus = EventBus::with_log(&dir).unwrap();
        assert_eq!(bus.emit("e", None, Value::Null), 1);
        bus.close();
        let _ = fs::remove_dir_all(&dir);
    }
}
