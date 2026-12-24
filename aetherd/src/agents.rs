//! Agent supervisor: starts agents in sandboxes, tracks them, stops them.

use std::collections::HashMap;
use std::fs;
use std::os::fd::{AsFd, AsRawFd, OwnedFd};
use std::os::unix::fs::{chown, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use nix::fcntl::{fcntl, FcntlArg, FdFlag, OFlag};
use nix::sys::signal::{kill, Signal};
use nix::sys::socket::{socketpair, AddressFamily, SockFlag, SockType};
use nix::unistd::{pipe2, Pid};
use serde::Serialize;
use serde_json::json;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::unix::pipe;
use tokio::process::Command;
use tokio::task::JoinHandle;
use tokio::time::timeout;

use crate::cgroup::{self, Stats};
use crate::events::{now_ms, EventBus};
use crate::infer::{Access, Inference};
use crate::manifest::{Limits, Manifest};
use crate::peers::Peers;
use crate::proxy;
use crate::sandbox;
use crate::services::{Finished, MAX_OUTPUT_BYTES};
use crate::store::Store;

/// Agents run as users from this id upward, one per agent name.
const FIRST_UID: u32 = 100_000;
/// Time an agent gets to exit after SIGTERM before it is killed.
const STOP_GRACE: Duration = Duration::from_secs(2);
/// Time the launcher gets to build the sandbox.
const LAUNCH_TIMEOUT: Duration = Duration::from_secs(10);
/// Agent output is kept in `current` up to this size, plus one `previous`.
const LOG_MAX_BYTES: u64 = 1 << 20;

#[derive(Debug)]
pub enum AgentError {
    Invalid(String),
    Conflict(String),
    NotFound,
    Failed(String),
}

#[derive(Clone, Serialize)]
pub struct AgentInfo {
    pub name: String,
    /// `starting`, `running` or `exited`.
    pub state: &'static str,
    /// For exited agents: `exited`, `failed`, `stopped` or `oom`.
    pub reason: Option<&'static str>,
    pub exit_code: Option<i32>,
    pub pid: Option<u32>,
    pub uid: u32,
    pub started_ms: u64,
    /// Time from the run request until the agent program was executing.
    pub spawn_ms: u64,
    pub limits: Limits,
    pub stats: Stats,
    /// Tokens used through the model endpoint in this run, and the limit (0: none).
    pub tokens_used: u64,
    pub token_budget: u64,
}

struct Entry {
    manifest: Manifest,
    uid: u32,
    pid: Option<u32>,
    started_ms: u64,
    spawn_ms: u64,
    running: bool,
    starting: bool,
    stop_requested: bool,
    exit: Option<(Option<i32>, &'static str)>,
    final_stats: Stats,
    proxy: Option<JoinHandle<()>>,
    /// Model permissions and use for this run.
    access: Arc<Access>,
}

impl Entry {
    fn info(&self, name: &str) -> AgentInfo {
        AgentInfo {
            name: name.to_owned(),
            state: if self.starting {
                "starting"
            } else if self.running {
                "running"
            } else {
                "exited"
            },
            reason: self.exit.map(|(_, reason)| reason),
            exit_code: self.exit.and_then(|(code, _)| code),
            pid: self.pid,
            uid: self.uid,
            started_ms: self.started_ms,
            spawn_ms: self.spawn_ms,
            limits: self.manifest.limits,
            stats: if self.running { cgroup::stats(name) } else { self.final_stats },
            tokens_used: self.access.spent.load(std::sync::atomic::Ordering::Relaxed),
            token_budget: self.access.budget,
        }
    }
}

pub struct Agents {
    entries: Mutex<HashMap<String, Entry>>,
    bus: Arc<EventBus>,
    infer: Arc<Inference>,
    store: Arc<Store>,
    peers: Arc<Peers>,
    /// Persistent per-agent directories.
    data_dir: PathBuf,
    /// Mount points for sandbox roots.
    run_dir: PathBuf,
    /// Serialises launches: the launcher inherits two descriptors that must
    /// not leak into another agent's launcher started at the same moment.
    launch: tokio::sync::Mutex<()>,
}

impl Agents {
    pub fn new(
        bus: Arc<EventBus>,
        infer: Arc<Inference>,
        store: Arc<Store>,
        peers: Arc<Peers>,
        data_dir: PathBuf,
        run_dir: PathBuf,
    ) -> std::io::Result<Self> {
        fs::create_dir_all(&data_dir)?;
        fs::create_dir_all(&run_dir)?;
        cgroup::init()?;
        Ok(Self {
            entries: Mutex::new(HashMap::new()),
            bus,
            infer,
            store,
            peers,
            data_dir,
            run_dir,
            launch: tokio::sync::Mutex::new(()),
        })
    }

    fn entries(&self) -> std::sync::MutexGuard<'_, HashMap<String, Entry>> {
        self.entries.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn list(&self) -> Vec<AgentInfo> {
        let mut list: Vec<AgentInfo> =
            self.entries().iter().map(|(name, entry)| entry.info(name)).collect();
        list.sort_by(|a, b| a.name.cmp(&b.name));
        list
    }

    pub fn get(&self, name: &str) -> Option<AgentInfo> {
        self.entries().get(name).map(|entry| entry.info(name))
    }

    pub fn running_count(&self) -> usize {
        self.entries().values().filter(|e| e.running).count()
    }

    /// Start an agent from its manifest. An agent that has exited can be
    /// run again under the same name and keeps its `/work` directory.
    pub async fn run(self: &Arc<Self>, manifest: Manifest) -> Result<AgentInfo, AgentError> {
        let requested = Instant::now();
        let name = manifest.name.clone();
        let rules = manifest.host_rules().map_err(AgentError::Invalid)?;
        let access = Arc::new(Access {
            allow: manifest.models.allow.clone(),
            map: manifest.models.map.clone(),
            budget: manifest.models.token_budget,
            spent: Default::default(),
        });
        {
            let mut entries = self.entries();
            if entries.get(&name).is_some_and(|e| e.running || e.starting) {
                return Err(AgentError::Conflict(format!("agent '{name}' is already running")));
            }
            // Reserve the name so a concurrent request cannot start it too.
            entries.insert(
                name.clone(),
                Entry {
                    manifest: manifest.clone(),
                    uid: 0,
                    pid: None,
                    started_ms: now_ms(),
                    spawn_ms: 0,
                    running: false,
                    starting: true,
                    stop_requested: false,
                    exit: None,
                    final_stats: Stats::default(),
                    proxy: None,
                    access: access.clone(),
                },
            );
        }

        let launched = self.launch(&manifest).await;
        let (mut child, listener, uid, output) = match launched {
            Ok(parts) => parts,
            Err(error) => {
                self.entries().remove(&name);
                let cleanup = name.clone();
                let _ = tokio::task::spawn_blocking(move || {
                    cgroup::kill(&cleanup);
                    cgroup::remove(&cleanup);
                })
                .await;
                self.bus.emit("agent.failed", Some(&name), json!({ "error": error }));
                return Err(AgentError::Failed(error));
            }
        };

        let spawn_ms = requested.elapsed().as_millis() as u64;
        let pid = child.id();
        let output = tokio::spawn(pump(output, LogSink::new(self.log_dir(&name))));
        let services = Arc::new(proxy::Services {
            infer: self.infer.clone(),
            // Without allowed models the agent has no way to the router.
            models: (!access.allow.is_empty()).then_some(access),
            store: self.store.clone(),
            store_access: crate::store::Access {
                read: manifest.store.read.clone(),
                write: manifest.store.write.clone(),
            },
            peers: self.peers.clone(),
            peers_allow: manifest.peers.allow.clone(),
        });
        let proxy = tokio::spawn(proxy::serve(
            listener,
            rules,
            self.bus.clone(),
            name.clone(),
            Some(services),
        ));

        let info = {
            let mut entries = self.entries();
            let entry = entries.get_mut(&name).expect("entry was reserved above");
            entry.uid = uid;
            entry.pid = pid;
            entry.spawn_ms = spawn_ms;
            entry.starting = false;
            entry.running = true;
            entry.proxy = Some(proxy);
            entry.info(&name)
        };
        self.bus.emit(
            "agent.started",
            Some(&name),
            json!({ "pid": pid, "uid": uid, "spawn_ms": spawn_ms, "limits": manifest.limits,
                    "exec": manifest.exec, "network_allow": manifest.network.allow,
                    "models_allow": manifest.models.allow,
                    "store_read": manifest.store.read, "store_write": manifest.store.write,
                    "peers_allow": manifest.peers.allow,
                    "token_budget": manifest.models.token_budget }),
        );

        let agents = self.clone();
        tokio::spawn(async move {
            let status = child.wait().await;
            agents.on_exit(&name, status.ok(), output).await;
        });
        Ok(info)
    }

    /// Run an agent until it exits, stopping it after `limit`. Returns how
    /// it ended and what it wrote (at most the last `MAX_OUTPUT_BYTES`).
    pub async fn run_to_end(
        self: &Arc<Self>,
        manifest: Manifest,
        limit: Duration,
    ) -> Result<Finished, AgentError> {
        let name = manifest.name.clone();
        let log = self.log_dir(&name).join("current");
        let before = fs::metadata(&log).map_or(0, |m| m.len());
        let mut events = self.bus.subscribe();
        self.run(manifest).await?;
        let deadline = Instant::now() + limit;
        let mut timed_out = false;
        let info = loop {
            let info = self.get(&name).ok_or(AgentError::NotFound)?;
            if info.state == "exited" {
                break info;
            }
            if Instant::now() >= deadline {
                timed_out = true;
                self.stop(&name).await?;
                continue;
            }
            // Woken by the agent's exit event; the timer covers a missed one.
            let exited = async {
                loop {
                    match events.recv().await {
                        Ok(e) if e.kind == "agent.exited" && e.agent.as_deref() == Some(&name) => {
                            return
                        }
                        Ok(_) => {}
                        Err(_) => return tokio::time::sleep(Duration::from_millis(20)).await,
                    }
                }
            };
            let _ = timeout(Duration::from_millis(500), exited).await;
        };
        Ok(Finished {
            reason: if timed_out { "timeout" } else { info.reason.unwrap_or("failed") },
            exit_code: info.exit_code,
            output: output_since(&log, before),
        })
    }

    /// Prepare directories and limits, start the launcher, and wait until
    /// the agent program is executing. Returns the launcher process, the
    /// proxy listener from inside the agent's network namespace, the
    /// agent's user id, and the read end of its output pipe.
    async fn launch(
        &self,
        manifest: &Manifest,
    ) -> Result<(tokio::process::Child, tokio::net::TcpListener, u32, pipe::Receiver), String> {
        let name = manifest.name.clone();
        let (data_dir, root_dir) = (self.data_dir.clone(), self.run_dir.join(&name));
        let limits = manifest.limits;
        let prepare_name = name.clone();
        let prepare_root = root_dir.clone();
        let uid = tokio::task::spawn_blocking(move || -> Result<u32, String> {
            let dir = data_dir.join(&prepare_name);
            fs::create_dir_all(dir.join("work")).map_err(|e| format!("create work dir: {e}"))?;
            fs::create_dir_all(dir.join("logs")).map_err(|e| format!("create log dir: {e}"))?;
            let uid =
                agent_uid(&data_dir, &prepare_name).map_err(|e| format!("allocate user: {e}"))?;
            chown(dir.join("work"), Some(uid), Some(uid))
                .map_err(|e| format!("chown work dir: {e}"))?;
            // Only the agent's own user may enter its work directory.
            fs::set_permissions(dir.join("work"), fs::Permissions::from_mode(0o700))
                .map_err(|e| format!("protect work dir: {e}"))?;
            fs::create_dir_all(&prepare_root).map_err(|e| format!("create sandbox root: {e}"))?;
            // A group can be left over if aetherd was killed mid-run.
            cgroup::kill(&prepare_name);
            cgroup::remove(&prepare_name);
            cgroup::create(&prepare_name, &limits).map_err(|e| format!("create cgroup: {e}"))?;
            Ok(uid)
        })
        .await
        .map_err(|e| format!("prepare: {e}"))??;

        let mut env = manifest.env.clone();
        let proxy_url = format!("http://127.0.0.1:{}", proxy::PORT);
        for key in ["HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"] {
            env.insert(key.into(), proxy_url.clone());
        }
        // The machine's model endpoint, reached through the proxy. The
        // OpenAI-style names let existing clients work unchanged.
        let model_url = format!("http://{}/v1", proxy::MODEL_HOST);
        env.insert("AETHER_MODEL_URL".into(), model_url.clone());
        env.insert("AETHER_STORE_URL".into(), format!("{model_url}/store"));
        if !manifest.peers.allow.is_empty() {
            env.insert("AETHER_PEERS_URL".into(), format!("{model_url}/peers"));
        }
        env.entry("OPENAI_BASE_URL".into()).or_insert(model_url);
        env.entry("OPENAI_API_KEY".into()).or_insert_with(|| "not-needed".into());
        env.insert("PATH".into(), "/usr/local/bin:/usr/bin:/bin".into());
        env.insert("HOME".into(), "/work".into());
        env.insert("TMPDIR".into(), "/tmp".into());
        env.insert("AETHER_AGENT".into(), name.clone());
        let config = sandbox::Config {
            name: name.clone(),
            exec: manifest.exec.clone(),
            env,
            uid,
            root_dir: root_dir.to_string_lossy().into_owned(),
            work_dir: self.data_dir.join(&name).join("work").to_string_lossy().into_owned(),
            cgroup_procs: cgroup::path(&name).join("cgroup.procs").to_string_lossy().into_owned(),
            tmp_mb: manifest.limits.tmp_mb,
            proxy_port: proxy::PORT,
        };
        let config = serde_json::to_string(&config).map_err(|e| format!("encode config: {e}"))?;

        // Everything is created close-on-exec; only the launcher's two ends
        // are made inheritable, and only while the launch lock is held.
        let (status_read, control, child, output) = {
            let _guard = self.launch.lock().await;
            let cloexec = OFlag::O_CLOEXEC;
            let (status_read, status_write) = pipe2(cloexec).map_err(|e| format!("pipe: {e}"))?;
            let (control, control_child) =
                socketpair(AddressFamily::Unix, SockType::Stream, None, SockFlag::SOCK_CLOEXEC)
                    .map_err(|e| format!("socketpair: {e}"))?;
            for fd in [&status_write, &control_child] {
                fcntl(fd.as_raw_fd(), FcntlArg::F_SETFD(FdFlag::empty()))
                    .map_err(|e| format!("fcntl: {e}"))?;
            }
            // One pipe carries both output streams, so the log keeps the
            // order the agent wrote them in.
            let (output, output_write) =
                pipe2(cloexec | OFlag::O_NONBLOCK).map_err(|e| format!("pipe: {e}"))?;
            // Non-blocking is for aetherd's reading end only.
            fcntl(output_write.as_raw_fd(), FcntlArg::F_SETFL(OFlag::empty()))
                .map_err(|e| format!("fcntl: {e}"))?;
            let output_copy = output_write.try_clone().map_err(|e| format!("dup: {e}"))?;
            let child = Command::new("/proc/self/exe")
                .arg("sandbox-exec")
                .arg(status_write.as_raw_fd().to_string())
                .arg(control_child.as_raw_fd().to_string())
                .env_clear()
                .env(sandbox::CONFIG_ENV, config)
                .stdin(Stdio::null())
                .stdout(Stdio::from(output_write))
                .stderr(Stdio::from(output_copy))
                // A launch that is abandoned must not leave its launcher behind.
                .kill_on_drop(true)
                .spawn()
                .map_err(|e| format!("start launcher: {e}"))?;
            // Dropping the launcher's ends here closes aetherd's copies.
            (status_read, control, child, output)
        };

        let listener = timeout(
            LAUNCH_TIMEOUT,
            tokio::task::spawn_blocking(move || sandbox::receive_listener(control.as_fd())),
        )
        .await;
        let listener: Option<OwnedFd> = match listener {
            Ok(Ok(Ok(fd))) => Some(fd),
            _ => None,
        };

        // The pipe closes without data once the agent program is running;
        // anything written to it is the reason the launch failed.
        let mut status = tokio::fs::File::from_std(fs::File::from(status_read));
        let mut error = String::new();
        match timeout(LAUNCH_TIMEOUT, status.read_to_string(&mut error)).await {
            Ok(Ok(_)) if error.is_empty() => {}
            Ok(Ok(_)) => return Err(error),
            Ok(Err(e)) => return Err(format!("read launcher status: {e}")),
            Err(_) => return Err("launcher timed out".into()),
        }
        let listener = listener.ok_or("launcher did not hand over the proxy socket")?;
        let listener = std::net::TcpListener::from(listener);
        listener.set_nonblocking(true).map_err(|e| format!("proxy socket: {e}"))?;
        let listener = tokio::net::TcpListener::from_std(listener)
            .map_err(|e| format!("proxy socket: {e}"))?;
        let output =
            pipe::Receiver::from_owned_fd(output).map_err(|e| format!("output pipe: {e}"))?;
        Ok((child, listener, uid, output))
    }

    async fn on_exit(
        &self,
        name: &str,
        status: Option<std::process::ExitStatus>,
        output: JoinHandle<()>,
    ) {
        let owned = name.to_owned();
        let stats = tokio::task::spawn_blocking(move || {
            let stats = cgroup::stats(&owned);
            cgroup::kill(&owned); // anything the agent left running
            cgroup::remove(&owned);
            stats
        })
        .await
        .unwrap_or_default();
        // The agent counts as exited once its last output is in the log.
        // Nothing holds the pipe open now; the limit is for the unforeseen.
        let _ = timeout(Duration::from_secs(2), output).await;
        let _ = fs::remove_dir(self.run_dir.join(name));

        let code = status.and_then(|s| s.code());
        let (reason, runtime_ms) = {
            let mut entries = self.entries();
            let Some(entry) = entries.get_mut(name) else { return };
            let reason = if stats.oom_kills > 0 {
                "oom"
            } else if entry.stop_requested {
                "stopped"
            } else if code == Some(0) {
                "exited"
            } else {
                "failed"
            };
            if let Some(proxy) = entry.proxy.take() {
                proxy.abort();
            }
            entry.running = false;
            entry.pid = None;
            entry.exit = Some((code, reason));
            entry.final_stats = stats;
            (reason, now_ms().saturating_sub(entry.started_ms))
        };
        self.bus.emit(
            "agent.exited",
            Some(name),
            json!({ "reason": reason, "exit_code": code, "runtime_ms": runtime_ms, "stats": stats }),
        );
    }

    /// Ask an agent to stop and wait until it has. It gets `STOP_GRACE` to
    /// exit on SIGTERM, then everything in its cgroup is killed.
    pub async fn stop(&self, name: &str) -> Result<AgentInfo, AgentError> {
        {
            let mut entries = self.entries();
            let entry = entries.get_mut(name).ok_or(AgentError::NotFound)?;
            if !entry.running {
                return Ok(entry.info(name));
            }
            entry.stop_requested = true;
        }
        for pid in cgroup::pids(name) {
            let _ = kill(Pid::from_raw(pid), Signal::SIGTERM);
        }
        let deadline = Instant::now() + STOP_GRACE;
        let mut killed = false;
        loop {
            let info = self.get(name).ok_or(AgentError::NotFound)?;
            if info.state == "exited" {
                return Ok(info);
            }
            if !killed && Instant::now() >= deadline {
                cgroup::kill(name);
                killed = true;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    /// Kill every agent. Used when aetherd shuts down.
    pub fn kill_all(&self) {
        for (name, entry) in self.entries().iter_mut() {
            if entry.running {
                entry.stop_requested = true;
                cgroup::kill(name);
            }
        }
    }

    fn log_dir(&self, name: &str) -> PathBuf {
        self.data_dir.join(name).join("logs")
    }

    /// The last `max_bytes` of an agent's output.
    pub fn logs(&self, name: &str, max_bytes: u64) -> Result<Vec<u8>, AgentError> {
        if !self.entries().contains_key(name) {
            return Err(AgentError::NotFound);
        }
        Ok(crate::events::read_tail(&self.log_dir(name).join("current"), max_bytes)
            .unwrap_or_default())
    }
}

/// What was written to an agent's log after it was `before` bytes long.
fn output_since(log: &Path, before: u64) -> Vec<u8> {
    use std::io::{Read, Seek, SeekFrom};
    let Ok(mut file) = fs::File::open(log) else { return Vec::new() };
    let len = file.metadata().map_or(0, |m| m.len());
    // A shorter file is a new one: the log was rotated during the run.
    let start = if len < before { 0 } else { before };
    let start = start.max(len.saturating_sub(MAX_OUTPUT_BYTES as u64));
    let mut output = Vec::new();
    if file.seek(SeekFrom::Start(start)).is_ok() {
        let _ = file.read_to_end(&mut output);
    }
    output
}

/// The agent's user id: stable per name, allocated on first use.
fn agent_uid(data_dir: &Path, name: &str) -> std::io::Result<u32> {
    // Two agents starting at once must never be given the same id.
    static ALLOCATION: Mutex<()> = Mutex::new(());
    let _guard = ALLOCATION.lock().unwrap_or_else(|e| e.into_inner());
    let own = data_dir.join(name).join("uid");
    if let Some(uid) = fs::read_to_string(&own).ok().and_then(|s| s.trim().parse().ok()) {
        return Ok(uid);
    }
    let counter = data_dir.join(".next_uid");
    let uid =
        fs::read_to_string(&counter).ok().and_then(|s| s.trim().parse().ok()).unwrap_or(FIRST_UID);
    fs::write(&counter, (uid + 1).to_string())?;
    fs::write(&own, uid.to_string())?;
    Ok(uid)
}

/// Size-capped agent output: `current`, and one rotated `previous`.
struct LogSink {
    dir: PathBuf,
    file: Option<tokio::fs::File>,
    size: u64,
}

impl LogSink {
    fn new(dir: PathBuf) -> Self {
        Self { dir, file: None, size: 0 }
    }

    async fn write(&mut self, bytes: &[u8]) {
        if self.size + bytes.len() as u64 > LOG_MAX_BYTES {
            self.file = None;
            let _ = tokio::fs::rename(self.dir.join("current"), self.dir.join("previous")).await;
        }
        if self.file.is_none() {
            let path = self.dir.join("current");
            let Ok(file) =
                tokio::fs::OpenOptions::new().create(true).append(true).open(&path).await
            else {
                return;
            };
            self.size = file.metadata().await.map_or(0, |m| m.len());
            self.file = Some(file);
        }
        if let Some(file) = &mut self.file {
            if file.write_all(bytes).await.is_ok() {
                self.size += bytes.len() as u64;
            }
            // tokio files buffer writes; flush so `agent logs` is current.
            let _ = file.flush().await;
        }
    }
}

/// Copy an agent's output stream into its log until the stream closes.
async fn pump(mut stream: pipe::Receiver, mut log: LogSink) {
    let mut buf = vec![0u8; 8192];
    loop {
        match stream.read(&mut buf).await {
            Ok(0) | Err(_) => return,
            Ok(n) => log.write(&buf[..n]).await,
        }
    }
}
