//! Models that run on this machine.
//!
//! Each `local` provider owns at most one model server process
//! (`llama-server`), started when a request first needs it. Asking the same
//! provider for a different model starts a second server, waits until it is
//! ready, and only then lets go of the first; requests already running on
//! the old model finish there, and its process ends with the last of them.
//! A model nobody has used for a while is unloaded to free its memory.
//!
//! Model files live in one directory and are fetched with [`Local::pull`].

use std::collections::HashMap;
use std::path::PathBuf;
use std::pin::Pin;
use std::process::Stdio;
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use http_body::Body as HttpBody;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;

use super::registry::{self, Target};
use super::HttpClient;
use crate::events::EventBus;

/// How long a model may take to load before the attempt is abandoned.
const LOAD_TIMEOUT: Duration = Duration::from_secs(300);
/// Largest model file accepted by `pull`.
const MAX_MODEL_BYTES: u64 = 64 << 30;
/// A download that sends nothing for this long is abandoned.
const PULL_IDLE: Duration = Duration::from_secs(60);
const MAX_REDIRECTS: usize = 5;
/// The model server runs as this unprivileged user when aetherd is root.
#[cfg(target_os = "linux")]
const SERVER_UID: u32 = 65534;

pub struct Config {
    /// The `llama-server` executable.
    pub binary: PathBuf,
    pub models_dir: PathBuf,
    /// The model servers' output is appended here.
    pub log: PathBuf,
}

pub struct Local {
    config: Config,
    bus: Arc<EventBus>,
    client: HttpClient,
    slots: Mutex<HashMap<String, Arc<Slot>>>,
    pulling: tokio::sync::Mutex<()>,
}

/// One provider's model server.
#[derive(Default)]
struct Slot {
    current: Mutex<Option<Arc<Running>>>,
    /// Held while a model is being loaded, so only one load runs at a time.
    loading: tokio::sync::Mutex<()>,
}

/// A loaded model. Dropping the last reference stops its server.
pub struct Running {
    provider: String,
    model_id: String,
    file: String,
    parallel: u32,
    context: u32,
    idle: Duration,
    base_url: String,
    // Killed when dropped.
    child: Mutex<tokio::process::Child>,
    last_used: Mutex<Instant>,
    bus: Arc<EventBus>,
}

impl Running {
    fn serves(&self, target: &Target) -> bool {
        self.file == target.model.name
            && self.parallel == target.provider.max_concurrent
            && self.context == context_of(target)
    }

    fn alive(&self) -> bool {
        matches!(lock(&self.child).try_wait(), Ok(None))
    }

    fn touch(&self) {
        *lock(&self.last_used) = Instant::now();
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        self.bus.emit(
            "model.unloaded",
            None,
            json!({ "provider": self.provider, "model": self.model_id }),
        );
    }
}

/// Keeps a model loaded for the length of one request.
pub struct Lease(Arc<Running>);

impl Lease {
    pub fn base_url(&self) -> &str {
        &self.0.base_url
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        // Idle time counts from the end of the last request.
        self.0.touch();
    }
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

fn context_of(target: &Target) -> u32 {
    target.provider.context.unwrap_or(registry::DEFAULT_CONTEXT)
}

impl Local {
    pub fn new(config: Config, bus: Arc<EventBus>, client: HttpClient) -> Arc<Self> {
        let local = Arc::new(Self {
            config,
            bus,
            client,
            slots: Mutex::new(HashMap::new()),
            pulling: tokio::sync::Mutex::new(()),
        });
        if let Ok(runtime) = tokio::runtime::Handle::try_current() {
            runtime.spawn(unload_idle(Arc::downgrade(&local)));
        }
        local
    }

    /// The model `target` names, loaded and ready for a request.
    pub async fn ensure(&self, target: &Target) -> Result<Lease, String> {
        let slot = lock(&self.slots).entry(target.provider_id.clone()).or_default().clone();
        if let Some(running) = usable(&slot, target) {
            return Ok(Lease(running));
        }
        let _loading = slot.loading.lock().await;
        // Another request may have loaded it while this one waited.
        if let Some(running) = usable(&slot, target) {
            return Ok(Lease(running));
        }
        let running = self.start(target).await?;
        // The previous model, if any, is released only now. Requests still
        // using it hold their own references.
        let previous = lock(&slot.current).replace(running.clone());
        drop(previous);
        Ok(Lease(running))
    }

    async fn start(&self, target: &Target) -> Result<Arc<Running>, String> {
        let file = &target.model.name;
        if !registry::valid_model_file(file) {
            return Err(format!("'{file}' is not a model file name"));
        }
        let path = self.config.models_dir.join(file);
        if !path.is_file() {
            return Err(format!("model file '{file}' is not on this machine (aether model pull)"));
        }
        let parallel = target.provider.max_concurrent;
        let context = context_of(target);
        // Ask the system for a free port, then hand it to the server.
        let port = std::net::TcpListener::bind(("127.0.0.1", 0))
            .and_then(|l| l.local_addr())
            .map_err(|e| format!("no free port: {e}"))?
            .port();
        let log = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.config.log)
            .map_err(|e| format!("{}: {e}", self.config.log.display()))?;
        let log_err = log.try_clone().map_err(|e| format!("model server log: {e}"))?;

        let mut command = tokio::process::Command::new(&self.config.binary);
        command
            .arg("--model")
            .arg(&path)
            .args(["--host", "127.0.0.1", "--port", &port.to_string()])
            // The server divides its context between the parallel requests.
            .args(["--ctx-size", &(u64::from(context) * u64::from(parallel)).to_string()])
            .args(["--parallel", &parallel.to_string()])
            // Use the model's own chat template, which tool calls need.
            .arg("--jinja")
            .args(target.model.embedding.then_some("--embeddings"))
            .env_clear()
            .stdin(Stdio::null())
            .stdout(log)
            .stderr(log_err)
            .kill_on_drop(true);
        #[cfg(target_os = "linux")]
        // SAFETY: geteuid has no preconditions.
        if unsafe { libc::geteuid() } == 0 {
            command.uid(SERVER_UID).gid(SERVER_UID);
        }
        let started = Instant::now();
        let child = command
            .spawn()
            .map_err(|e| format!("cannot start {}: {e}", self.config.binary.display()))?;
        let running = Arc::new(Running {
            provider: target.provider_id.clone(),
            model_id: target.model_id.clone(),
            file: file.clone(),
            parallel,
            context,
            idle: Duration::from_secs(u64::from(
                target.provider.idle_unload_s.unwrap_or(registry::DEFAULT_IDLE_UNLOAD_S),
            )),
            base_url: format!("http://127.0.0.1:{port}/v1"),
            child: Mutex::new(child),
            last_used: Mutex::new(Instant::now()),
            bus: self.bus.clone(),
        });

        // Loading a model takes from under a second to minutes.
        let health = format!("http://127.0.0.1:{port}/health");
        loop {
            if let Ok(Some(status)) = lock(&running.child).try_wait() {
                return Err(format!(
                    "model server stopped while loading '{file}' ({status}); see {}",
                    self.config.log.display()
                ));
            }
            if started.elapsed() > LOAD_TIMEOUT {
                return Err(format!("model '{file}' did not load in time"));
            }
            let probe = Request::get(&health).body(Body::empty()).expect("static request");
            let answer =
                tokio::time::timeout(Duration::from_secs(2), self.client.request(probe)).await;
            if matches!(answer, Ok(Ok(response)) if response.status() == StatusCode::OK) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        running.touch();
        self.bus.emit(
            "model.loaded",
            None,
            json!({
                "provider": running.provider,
                "model": running.model_id,
                "file": file,
                "load_ms": started.elapsed().as_millis() as u64,
            }),
        );
        Ok(running)
    }

    /// Stop every model server (requests in flight on them fail).
    pub fn unload_all(&self) {
        for slot in lock(&self.slots).values() {
            if let Some(running) = lock(&slot.current).take() {
                let _ = lock(&running.child).start_kill();
            }
        }
    }

    /// Model files present and models loaded, for display.
    pub fn status(&self) -> Value {
        let mut files: Vec<Value> = std::fs::read_dir(&self.config.models_dir)
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|entry| {
                let name = entry.file_name().into_string().ok()?;
                let bytes = entry.metadata().ok()?.len();
                registry::valid_model_file(&name).then(|| json!({ "name": name, "bytes": bytes }))
            })
            .collect();
        files.sort_by(|a, b| a["name"].as_str().cmp(&b["name"].as_str()));
        let mut loaded: Vec<Value> = lock(&self.slots)
            .values()
            .filter_map(|slot| lock(&slot.current).clone())
            .filter(|running| running.alive())
            .map(|running| {
                json!({
                    "provider": running.provider,
                    "model": running.model_id,
                    "file": running.file,
                    "idle_s": lock(&running.last_used).elapsed().as_secs(),
                })
            })
            .collect();
        loaded.sort_by(|a, b| a["provider"].as_str().cmp(&b["provider"].as_str()));
        json!({ "files": files, "loaded": loaded })
    }

    /// Download a model file into the models directory.
    pub async fn pull(
        &self,
        url: &str,
        name: &str,
        sha256: Option<&str>,
    ) -> Result<Value, (StatusCode, String)> {
        let bad = |message: &str| (StatusCode::BAD_REQUEST, message.to_owned());
        if !registry::valid_model_file(name) {
            return Err(bad("name must be a .gguf file name (letters, digits, '-', '_', '.')"));
        }
        let expected = match sha256 {
            Some(hex) if hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()) => {
                Some(hex.to_ascii_lowercase())
            }
            Some(_) => return Err(bad("sha256 must be 64 hexadecimal characters")),
            None => None,
        };
        let Ok(_one_at_a_time) = self.pulling.try_lock() else {
            return Err((StatusCode::CONFLICT, "another download is in progress".into()));
        };
        self.bus.emit("model.pull_started", None, json!({ "name": name }));
        let part = self.config.models_dir.join(format!("{name}.part"));
        let result = self.download(url, &part, expected.as_deref()).await;
        match result {
            Ok((bytes, digest)) => {
                let done = std::fs::rename(&part, self.config.models_dir.join(name));
                if let Err(e) = done {
                    let _ = std::fs::remove_file(&part);
                    return Err((StatusCode::INTERNAL_SERVER_ERROR, format!("save model: {e}")));
                }
                let summary = json!({ "name": name, "bytes": bytes, "sha256": digest });
                self.bus.emit("model.pulled", None, summary.clone());
                Ok(summary)
            }
            Err(error) => {
                let _ = std::fs::remove_file(&part);
                self.bus.emit("model.pull_failed", None, json!({ "name": name, "error": error.1 }));
                Err(error)
            }
        }
    }

    /// Fetch `url` into `part`; returns its size and SHA-256.
    async fn download(
        &self,
        url: &str,
        part: &std::path::Path,
        expected: Option<&str>,
    ) -> Result<(u64, String), (StatusCode, String)> {
        let upstream = |message: String| (StatusCode::BAD_GATEWAY, message);
        let local =
            |e: std::io::Error| (StatusCode::INTERNAL_SERVER_ERROR, format!("save model: {e}"));

        let mut url = url.to_owned();
        let mut hops = 0;
        let response = loop {
            if !(url.starts_with("https://") || url.starts_with("http://"))
                || url.contains(|c: char| c.is_whitespace() || c.is_control())
            {
                return Err((StatusCode::BAD_REQUEST, "url must be http(s)://...".into()));
            }
            let request = Request::get(&url)
                .header(header::USER_AGENT, "aetherd")
                .body(Body::empty())
                .map_err(|_| (StatusCode::BAD_REQUEST, "url is not valid".to_owned()))?;
            let response = tokio::time::timeout(PULL_IDLE, self.client.request(request))
                .await
                .map_err(|_| upstream("the server did not answer in time".into()))?
                .map_err(|e| upstream(format!("cannot reach the server: {e}")))?;
            if !response.status().is_redirection() {
                break response;
            }
            hops += 1;
            let next = response.headers().get(header::LOCATION).and_then(|v| v.to_str().ok());
            url = match next {
                Some(_) if hops > MAX_REDIRECTS => {
                    return Err(upstream("too many redirects".into()))
                }
                Some(next) if next.starts_with('/') => {
                    // Relative to the same server.
                    let origin_end = url.find("://").map_or(0, |i| i + 3);
                    let path_at = url[origin_end..].find('/').map_or(url.len(), |i| origin_end + i);
                    format!("{}{next}", &url[..path_at])
                }
                Some(next) => next.to_owned(),
                None => return Err(upstream("redirect without a location".into())),
            };
        };
        if response.status() != StatusCode::OK {
            return Err(upstream(format!("the server answered {}", response.status())));
        }

        std::fs::create_dir_all(&self.config.models_dir).map_err(local)?;
        let mut file = tokio::fs::File::create(part).await.map_err(local)?;
        let mut body = response.into_body();
        let mut hasher = Sha256::new();
        let mut bytes = 0u64;
        let mut magic: Vec<u8> = Vec::with_capacity(4);
        loop {
            let frame = std::future::poll_fn(|cx| Pin::new(&mut body).poll_frame(cx));
            let frame = tokio::time::timeout(PULL_IDLE, frame)
                .await
                .map_err(|_| upstream("the download stalled".into()))?;
            let Some(frame) = frame else { break };
            let frame = frame.map_err(|e| upstream(format!("download interrupted: {e}")))?;
            let Some(data) = frame.data_ref() else { continue };
            bytes += data.len() as u64;
            if bytes > MAX_MODEL_BYTES {
                return Err(upstream("the file is larger than the 64 GiB limit".into()));
            }
            if magic.len() < 4 {
                magic.extend(data.iter().take(4 - magic.len()).copied());
            }
            hasher.update(data);
            file.write_all(data).await.map_err(local)?;
        }
        file.flush().await.map_err(local)?;
        drop(file);
        if magic != b"GGUF" {
            return Err(upstream("the file is not a GGUF model".into()));
        }
        let digest: String = hasher.finalize().iter().map(|b| format!("{b:02x}")).collect();
        if expected.is_some_and(|expected| expected != digest) {
            return Err(upstream(format!("checksum mismatch: the file's sha256 is {digest}")));
        }
        Ok((bytes, digest))
    }
}

/// The slot's model if it is the one wanted and its server is running.
fn usable(slot: &Slot, target: &Target) -> Option<Arc<Running>> {
    let mut current = lock(&slot.current);
    match current.as_ref() {
        Some(running) if !running.alive() => {
            *current = None; // crashed; the next request loads it again
            None
        }
        Some(running) if running.serves(target) => {
            running.touch();
            Some(running.clone())
        }
        _ => None,
    }
}

/// Unload models that no request has used for their provider's idle time.
async fn unload_idle(local: Weak<Local>) {
    let mut tick = tokio::time::interval(Duration::from_secs(1));
    loop {
        tick.tick().await;
        let Some(local) = local.upgrade() else { return };
        for slot in lock(&local.slots).values() {
            let mut current = lock(&slot.current);
            let idle = current.as_ref().is_some_and(|running| {
                !running.idle.is_zero()
                    // Only this slot holds it: no request is using it.
                    && Arc::strong_count(running) == 1
                    && lock(&running.last_used).elapsed() >= running.idle
            });
            if idle {
                *current = None;
            }
        }
    }
}
