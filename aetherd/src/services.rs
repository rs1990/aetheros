//! Services: agents kept on the machine that take a task and return a
//! result. They are what other systems reach through MCP and A2A, and
//! what `aether service ask` runs.
//!
//! A service is an agent manifest stored under its name. A task starts the
//! agent with the task's text in `AETHER_TASK` and ends when the agent
//! exits. The result is what the agent wrote; if a line starts with
//! `ANSWER: `, the result is what follows the last such line. A service
//! runs one task at a time, in arrival order, and keeps its `/work`
//! directory between tasks.
//!
//! Tasks are held in memory: the most recent `MAX_TASKS`, lost at restart.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::Serialize;
use serde_json::json;
use tokio::sync::Notify;

use crate::agents::{AgentError, Agents};
use crate::auth::write_private;
use crate::events::{now_ms, EventBus};
use crate::manifest::Manifest;

/// Longest text of one task. It travels in an environment variable.
pub const MAX_INPUT_BYTES: usize = 32 * 1024;
/// Most of an agent's output kept as a result (its end).
pub const MAX_OUTPUT_BYTES: usize = 64 * 1024;
/// Longest one task may run.
const TASK_LIMIT: Duration = Duration::from_secs(600);
/// Tasks that may wait for one service.
const MAX_WAITING: usize = 16;
const MAX_TASKS: usize = 256;

/// How an agent run ended.
pub struct Finished {
    /// `exited` (status 0), `failed`, `stopped`, `oom` or `timeout`.
    pub reason: &'static str,
    pub exit_code: Option<i32>,
    pub output: Vec<u8>,
}

type Pending<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// What runs a service's agent: the supervisor, or a stand-in in tests.
pub trait Runner: Send + Sync {
    /// Run the agent until it exits, stopping it after `limit`.
    fn run_to_end(
        &self,
        manifest: Manifest,
        limit: Duration,
    ) -> Pending<'_, Result<Finished, String>>;
    /// Stop the agent if it is running.
    fn stop<'a>(&'a self, name: &'a str) -> Pending<'a, ()>;
}

#[derive(Debug, PartialEq)]
pub enum ServiceError {
    NotFound,
    Invalid(String),
    Busy(String),
    Failed(String),
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ServiceInfo {
    pub name: String,
    pub description: String,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Task {
    pub id: String,
    pub service: String,
    /// `submitted` (waiting its turn), `working`, `completed`, `failed`
    /// or `canceled`.
    pub state: &'static str,
    /// The result, or for a failed task what went wrong.
    pub output: String,
    pub exit_code: Option<i32>,
    pub created_ms: u64,
    pub finished_ms: Option<u64>,
}

impl Task {
    pub fn finished(&self) -> bool {
        matches!(self.state, "completed" | "failed" | "canceled")
    }
}

/// Who asked for a task, for the event log.
pub struct Origin<'a> {
    /// `api`, `mcp` or `a2a`.
    pub via: &'static str,
    /// The peer's token label; `None` for the operator.
    pub peer: Option<&'a str>,
}

struct Definition {
    manifest: Manifest,
    /// Held by the task that is running.
    turn: tokio::sync::Mutex<()>,
    waiting: AtomicUsize,
}

#[derive(Default)]
struct Tasks {
    by_id: HashMap<String, Task>,
    order: VecDeque<String>,
}

pub struct Services {
    dir: PathBuf,
    runner: Arc<dyn Runner>,
    bus: Arc<EventBus>,
    definitions: Mutex<BTreeMap<String, Arc<Definition>>>,
    tasks: Mutex<Tasks>,
    /// Signalled whenever a task changes state.
    changed: Notify,
}

/// The result in an agent's output: what follows the last line that starts
/// with `ANSWER: `, or all of it.
fn result(output: &[u8]) -> String {
    let start = output.len().saturating_sub(MAX_OUTPUT_BYTES);
    let text = String::from_utf8_lossy(&output[start..]);
    const MARK: &str = "ANSWER: ";
    let answer = text
        .rmatch_indices(MARK)
        .find(|(at, _)| *at == 0 || text.as_bytes()[at - 1] == b'\n')
        .map(|(at, _)| &text[at + MARK.len()..]);
    answer.unwrap_or(&text).trim().to_owned()
}

fn task_id() -> Result<String, ServiceError> {
    let mut bytes = [0u8; 12];
    getrandom::getrandom(&mut bytes)
        .map_err(|e| ServiceError::Failed(format!("random source: {e}")))?;
    Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
}

impl Services {
    /// Load the services stored in `dir`. A file that is not a valid
    /// manifest is skipped and named in the returned list.
    pub fn load(
        dir: PathBuf,
        runner: Arc<dyn Runner>,
        bus: Arc<EventBus>,
    ) -> std::io::Result<(Arc<Self>, Vec<String>)> {
        std::fs::create_dir_all(&dir)?;
        let mut definitions = BTreeMap::new();
        let mut skipped = Vec::new();
        for entry in std::fs::read_dir(&dir)? {
            let path = entry?.path();
            if path.extension().is_none_or(|e| e != "toml") {
                continue;
            }
            let name = path.file_stem().unwrap_or_default().to_string_lossy().into_owned();
            let parsed = std::fs::read_to_string(&path)
                .map_err(|e| e.to_string())
                .and_then(|text| Manifest::parse(&text));
            match parsed {
                Ok(manifest) if manifest.name == name => {
                    definitions.insert(name, Arc::new(Definition::new(manifest)));
                }
                Ok(_) => skipped.push(format!("{}: the name inside differs", path.display())),
                Err(e) => skipped.push(format!("{}: {e}", path.display())),
            }
        }
        let services = Self {
            dir,
            runner,
            bus,
            definitions: Mutex::new(definitions),
            tasks: Mutex::default(),
            changed: Notify::new(),
        };
        Ok((Arc::new(services), skipped))
    }

    fn definitions(&self) -> std::sync::MutexGuard<'_, BTreeMap<String, Arc<Definition>>> {
        self.definitions.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn tasks(&self) -> std::sync::MutexGuard<'_, Tasks> {
        self.tasks.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn list(&self) -> Vec<ServiceInfo> {
        self.definitions().values().map(|d| d.info()).collect()
    }

    pub fn get(&self, name: &str) -> Option<ServiceInfo> {
        self.definitions().get(name).map(|d| d.info())
    }

    /// Store a service, replacing one of the same name. Tasks already
    /// accepted run with the manifest they were accepted under.
    pub fn install(&self, manifest_text: &str) -> Result<ServiceInfo, ServiceError> {
        let manifest = Manifest::parse(manifest_text)
            .map_err(|e| ServiceError::Invalid(format!("manifest: {e}")))?;
        if manifest.env.contains_key("AETHER_TASK") {
            return Err(ServiceError::Invalid("env: AETHER_TASK is set by each task".into()));
        }
        let path = self.dir.join(format!("{}.toml", manifest.name));
        write_private(&path, manifest_text.as_bytes())
            .map_err(|e| ServiceError::Failed(format!("save service: {e}")))?;
        let definition = Arc::new(Definition::new(manifest));
        let info = definition.info();
        self.definitions().insert(info.name.clone(), definition);
        self.bus.emit("service.installed", None, json!({ "service": info.name }));
        Ok(info)
    }

    pub fn remove(&self, name: &str) -> Result<(), ServiceError> {
        if self.definitions().remove(name).is_none() {
            return Err(ServiceError::NotFound);
        }
        std::fs::remove_file(self.dir.join(format!("{name}.toml")))
            .map_err(|e| ServiceError::Failed(format!("remove service: {e}")))?;
        self.bus.emit("service.removed", None, json!({ "service": name }));
        Ok(())
    }

    /// Accept a task for a service. It runs when the service is free.
    pub fn submit(
        self: &Arc<Self>,
        service: &str,
        input: &str,
        origin: Origin,
    ) -> Result<Task, ServiceError> {
        let definition = self.definitions().get(service).cloned().ok_or(ServiceError::NotFound)?;
        if input.len() > MAX_INPUT_BYTES {
            return Err(ServiceError::Invalid(format!(
                "the task is longer than {MAX_INPUT_BYTES} bytes"
            )));
        }
        if input.contains('\0') {
            return Err(ServiceError::Invalid("the task contains a NUL character".into()));
        }
        let task = Task {
            id: task_id()?,
            service: service.to_owned(),
            state: "submitted",
            output: String::new(),
            exit_code: None,
            created_ms: now_ms(),
            finished_ms: None,
        };
        if definition.waiting.fetch_add(1, Ordering::SeqCst) >= MAX_WAITING {
            definition.waiting.fetch_sub(1, Ordering::SeqCst);
            return Err(ServiceError::Busy(format!(
                "{MAX_WAITING} tasks are already waiting for '{service}'"
            )));
        }
        {
            let mut tasks = self.tasks();
            tasks.by_id.insert(task.id.clone(), task.clone());
            tasks.order.push_back(task.id.clone());
            // Forget the oldest finished tasks beyond the limit.
            let mut excess = tasks.order.len().saturating_sub(MAX_TASKS);
            let mut kept = VecDeque::with_capacity(tasks.order.len());
            while let Some(id) = tasks.order.pop_front() {
                if excess > 0 && tasks.by_id.get(&id).is_some_and(Task::finished) {
                    tasks.by_id.remove(&id);
                    excess -= 1;
                } else {
                    kept.push_back(id);
                }
            }
            tasks.order = kept;
        }
        self.bus.emit(
            "task.submitted",
            Some(service),
            json!({ "task": task.id, "via": origin.via, "peer": origin.peer, "bytes": input.len() }),
        );
        let (this, id, input) = (self.clone(), task.id.clone(), input.to_owned());
        tokio::spawn(async move { this.perform(definition, id, input).await });
        Ok(task)
    }

    /// Change a task and wake whoever waits for it.
    fn update(&self, id: &str, change: impl FnOnce(&mut Task)) -> Option<Task> {
        let task = {
            let mut tasks = self.tasks();
            let task = tasks.by_id.get_mut(id)?;
            change(task);
            task.clone()
        };
        self.changed.notify_waiters();
        Some(task)
    }

    async fn perform(self: Arc<Self>, definition: Arc<Definition>, id: String, input: String) {
        let _turn = definition.turn.lock().await;
        definition.waiting.fetch_sub(1, Ordering::SeqCst);
        let started = self.update(&id, |task| {
            if task.state == "submitted" {
                task.state = "working";
            }
        });
        if started.is_none_or(|task| task.state != "working") {
            return; // canceled while it waited
        }
        let name = definition.manifest.name.clone();
        let mut manifest = definition.manifest.clone();
        manifest.env.insert("AETHER_TASK".into(), input);
        let began = Instant::now();
        let run = self.runner.run_to_end(manifest, TASK_LIMIT);
        tokio::pin!(run);
        let end = loop {
            let changed = self.changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            let canceled = self.task(&id).is_none_or(|task| task.state == "canceled");
            if canceled {
                self.runner.stop(&name).await;
            }
            tokio::select! {
                end = &mut run => break end,
                _ = &mut changed => {}
                // The agent may not have been running yet when it was stopped.
                _ = tokio::time::sleep(Duration::from_millis(250)), if canceled => {}
            }
        };
        let task = self.update(&id, |task| {
            if task.state == "canceled" {
                return;
            }
            task.finished_ms = Some(now_ms());
            match end {
                Ok(finished) => {
                    task.exit_code = finished.exit_code;
                    task.output = result(&finished.output);
                    task.state = if finished.reason == "exited" { "completed" } else { "failed" };
                    if task.state == "failed" && task.output.is_empty() {
                        task.output = match finished.reason {
                            "timeout" => format!("stopped after {} s", TASK_LIMIT.as_secs()),
                            "oom" => "the agent ran out of memory".into(),
                            _ => format!("the agent ended with status {:?}", finished.exit_code),
                        };
                    }
                }
                Err(error) => {
                    task.state = "failed";
                    task.output = error;
                }
            }
        });
        // A canceled task was reported when it was canceled.
        if let Some(task) = task.filter(|task| task.state != "canceled") {
            self.bus.emit(
                "task.finished",
                Some(&name),
                json!({ "task": id, "state": task.state, "exit_code": task.exit_code,
                        "ms": began.elapsed().as_millis() as u64, "bytes": task.output.len() }),
            );
        }
    }

    pub fn task(&self, id: &str) -> Option<Task> {
        self.tasks().by_id.get(id).cloned()
    }

    /// The task once it has finished, or as it is after `limit`.
    pub async fn wait(&self, id: &str, limit: Duration) -> Option<Task> {
        let deadline = tokio::time::Instant::now() + limit;
        loop {
            let changed = self.changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            let task = self.task(id)?;
            if task.finished() || tokio::time::timeout_at(deadline, changed).await.is_err() {
                return Some(task);
            }
        }
    }

    /// Cancel a task: one that waits never runs, one that runs is stopped.
    /// A finished task is returned as it is.
    pub fn cancel(&self, id: &str) -> Option<Task> {
        let mut canceled = false;
        let task = self.update(id, |task| {
            if !task.finished() {
                task.state = "canceled";
                task.finished_ms = Some(now_ms());
                canceled = true;
            }
        })?;
        if canceled {
            self.bus.emit(
                "task.finished",
                Some(&task.service),
                json!({ "task": id, "state": "canceled" }),
            );
        }
        Some(task)
    }
}

impl Runner for Arc<Agents> {
    fn run_to_end(
        &self,
        manifest: Manifest,
        limit: Duration,
    ) -> Pending<'_, Result<Finished, String>> {
        Box::pin(async move {
            Agents::run_to_end(self, manifest, limit).await.map_err(|error| match error {
                AgentError::Invalid(m) | AgentError::Conflict(m) | AgentError::Failed(m) => m,
                AgentError::NotFound => "the agent is gone".into(),
            })
        })
    }

    fn stop<'a>(&'a self, name: &'a str) -> Pending<'a, ()> {
        Box::pin(async move {
            let _ = Agents::stop(self, name).await;
        })
    }
}

impl Definition {
    fn new(manifest: Manifest) -> Self {
        Self { manifest, turn: tokio::sync::Mutex::new(()), waiting: AtomicUsize::new(0) }
    }

    fn info(&self) -> ServiceInfo {
        ServiceInfo {
            name: self.manifest.name.clone(),
            description: self.manifest.description.clone(),
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Stands in for the supervisor: the "agent" answers from its task
    /// text. `sleep N` in the text makes it run N milliseconds; `fail`
    /// makes it exit with status 3.
    #[derive(Default)]
    pub(crate) struct FakeRunner {
        pub(crate) runs: Mutex<Vec<(String, String)>>,
        stops: Notify,
        running: AtomicUsize,
        pub(crate) most_at_once: AtomicUsize,
    }

    impl Runner for FakeRunner {
        fn run_to_end(
            &self,
            manifest: Manifest,
            _: Duration,
        ) -> Pending<'_, Result<Finished, String>> {
            Box::pin(async move {
                let task = manifest.env["AETHER_TASK"].clone();
                self.runs.lock().unwrap().push((manifest.name.clone(), task.clone()));
                let now = self.running.fetch_add(1, Ordering::SeqCst) + 1;
                self.most_at_once.fetch_max(now, Ordering::SeqCst);
                let ms = task.strip_prefix("sleep ").and_then(|n| n.parse().ok()).unwrap_or(0);
                let stopped = tokio::select! {
                    _ = tokio::time::sleep(Duration::from_millis(ms)) => false,
                    _ = self.stops.notified() => true,
                };
                self.running.fetch_sub(1, Ordering::SeqCst);
                Ok(match (stopped, task.as_str()) {
                    (true, _) => Finished { reason: "stopped", exit_code: None, output: vec![] },
                    (_, "fail") => Finished {
                        reason: "failed",
                        exit_code: Some(3),
                        output: b"it broke\n".into(),
                    },
                    (_, "silent failure") => {
                        Finished { reason: "failed", exit_code: Some(3), output: vec![] }
                    }
                    (_, "refuse") => return Err("agents can only run on Linux".into()),
                    _ => Finished {
                        reason: "exited",
                        exit_code: Some(0),
                        output: format!("[step 1] thinking\nANSWER: done: {task}\n").into_bytes(),
                    },
                })
            })
        }

        fn stop<'a>(&'a self, _: &'a str) -> Pending<'a, ()> {
            Box::pin(async {
                self.stops.notify_waiters();
            })
        }
    }

    pub(crate) fn manifest(name: &str) -> String {
        format!(
            "name = \"{name}\"\ndescription = \"Does {name} things.\"\nexec = [\"/bin/true\"]\n"
        )
    }

    pub(crate) fn services(tag: &str) -> (Arc<Services>, Arc<FakeRunner>, Arc<EventBus>, PathBuf) {
        let dir =
            std::env::temp_dir().join(format!("aether-services-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let runner = Arc::new(FakeRunner::default());
        let bus = Arc::new(EventBus::in_memory());
        let (services, skipped) = Services::load(dir.clone(), runner.clone(), bus.clone()).unwrap();
        assert!(skipped.is_empty());
        (services, runner, bus, dir)
    }

    const OPERATOR: Origin = Origin { via: "api", peer: None };
    const LONG: Duration = Duration::from_secs(10);

    #[test]
    fn result_is_what_follows_the_last_answer_line() {
        assert_eq!(result(b"plain output\n"), "plain output");
        assert_eq!(result(b""), "");
        assert_eq!(result(b"[step 1] x\nANSWER: 42\n"), "42");
        assert_eq!(result(b"ANSWER: first\nmore\nANSWER: second\nline two\n"), "second\nline two");
        assert_eq!(result(b"said ANSWER: no\n"), "said ANSWER: no", "only at the start of a line");
        let long = [vec![b'x'; MAX_OUTPUT_BYTES], b"\nend".to_vec()].concat();
        let kept = result(&long);
        assert!(kept.len() == MAX_OUTPUT_BYTES && kept.ends_with("x\nend"), "the end is kept");
        assert_eq!(result(&[0xff, b'o', b'k']), "\u{fffd}ok", "output need not be UTF-8");
    }

    #[tokio::test]
    async fn services_are_installed_listed_persisted_and_removed() {
        let (services, runner, bus, dir) = services("install");
        assert!(services.list().is_empty());
        assert!(matches!(services.install("name = 1"), Err(ServiceError::Invalid(_))));
        let with_task = format!("{}[env]\nAETHER_TASK = \"x\"\n", manifest("echo"));
        assert!(matches!(services.install(&with_task), Err(ServiceError::Invalid(_))));
        let info = services.install(&manifest("echo")).unwrap();
        assert_eq!((info.name.as_str(), info.description.as_str()), ("echo", "Does echo things."));
        services.install(&manifest("other")).unwrap();
        assert_eq!(services.list().len(), 2);
        assert_eq!(services.get("echo"), Some(info.clone()));

        // Stored for root only, and loaded again; a broken file is reported, not fatal.
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(dir.join("echo.toml")).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
        std::fs::write(dir.join("broken.toml"), "name = ").unwrap();
        std::fs::write(dir.join("renamed.toml"), manifest("echo")).unwrap();
        let (reloaded, skipped) = Services::load(dir.clone(), runner, bus.clone()).unwrap();
        assert_eq!(reloaded.list(), services.list());
        assert_eq!(skipped.len(), 2, "{skipped:?}");

        assert_eq!(reloaded.remove("other"), Ok(()));
        assert_eq!(reloaded.remove("other"), Err(ServiceError::NotFound));
        assert!(!dir.join("other.toml").exists());
        let kinds: Vec<String> = bus.since(0, 100).iter().map(|e| e.kind.clone()).collect();
        assert_eq!(kinds, ["service.installed", "service.installed", "service.removed"]);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_task_runs_the_agent_and_returns_its_answer() {
        let (services, runner, bus, dir) = services("task");
        services.install(&manifest("echo")).unwrap();
        assert_eq!(services.submit("nobody", "hi", OPERATOR).unwrap_err(), ServiceError::NotFound);
        let too_long = "x".repeat(MAX_INPUT_BYTES + 1);
        assert!(matches!(
            services.submit("echo", &too_long, OPERATOR),
            Err(ServiceError::Invalid(_))
        ));
        assert!(matches!(services.submit("echo", "a\0b", OPERATOR), Err(ServiceError::Invalid(_))));

        let origin = Origin { via: "mcp", peer: Some("laptop") };
        let task = services.submit("echo", "say hello", origin).unwrap();
        assert_eq!((task.state, task.id.len()), ("submitted", 24));
        let done = services.wait(&task.id, LONG).await.unwrap();
        assert_eq!((done.state, done.output.as_str()), ("completed", "done: say hello"));
        assert_eq!(done.exit_code, Some(0));
        assert!(done.finished_ms.is_some());
        assert_eq!(services.task(&task.id), Some(done));
        assert_eq!(*runner.runs.lock().unwrap(), [("echo".to_owned(), "say hello".to_owned())]);

        for (input, output) in [
            ("fail", "it broke"),
            ("silent failure", "the agent ended with status Some(3)"),
            ("refuse", "agents can only run on Linux"),
        ] {
            let task = services.submit("echo", input, OPERATOR).unwrap();
            let done = services.wait(&task.id, LONG).await.unwrap();
            assert_eq!((done.state, done.output.as_str()), ("failed", output));
        }
        assert!(services.wait("no-such-task", LONG).await.is_none());

        let events = bus.since(0, 100);
        let submitted = events.iter().find(|e| e.kind == "task.submitted").unwrap();
        assert_eq!(submitted.agent.as_deref(), Some("echo"));
        assert_eq!(submitted.data["via"], "mcp");
        assert_eq!(submitted.data["peer"], "laptop");
        assert!(!submitted.data.to_string().contains("say hello"), "task text is not logged");
        let finished = events.iter().find(|e| e.kind == "task.finished").unwrap();
        assert_eq!(finished.data["state"], "completed");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn a_service_runs_one_task_at_a_time_in_order() {
        let (services, runner, _, dir) = services("turns");
        services.install(&manifest("slow")).unwrap();
        services.install(&manifest("other")).unwrap();
        let ids: Vec<String> =
            (0..4).map(|_| services.submit("slow", "sleep 30", OPERATOR).unwrap().id).collect();
        let elsewhere = services.submit("other", "sleep 30", OPERATOR).unwrap();
        // A wait that ends before the task does returns it unfinished.
        let early = services.wait(&ids[3], Duration::from_millis(20)).await.unwrap();
        assert!(!early.finished());
        for id in &ids {
            assert_eq!(services.wait(id, LONG).await.unwrap().state, "completed");
        }
        assert_eq!(services.wait(&elsewhere.id, LONG).await.unwrap().state, "completed");
        // Two services ran side by side, but never two tasks of one service.
        assert_eq!(runner.most_at_once.load(Ordering::SeqCst), 2);
        let finished: Vec<u64> =
            ids.iter().map(|id| services.task(id).unwrap().finished_ms.unwrap()).collect();
        assert!(finished.windows(2).all(|pair| pair[0] <= pair[1]), "{finished:?}");

        // Only so many may wait.
        let accepted = (0..MAX_WAITING + 5)
            .filter(|_| services.submit("slow", "sleep 5", OPERATOR).is_ok())
            .count();
        assert!((MAX_WAITING..=MAX_WAITING + 1).contains(&accepted), "{accepted}");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn tasks_can_be_canceled_waiting_or_running() {
        let (services, runner, bus, dir) = services("cancel");
        services.install(&manifest("slow")).unwrap();
        let running = services.submit("slow", "sleep 60000", OPERATOR).unwrap();
        let waiting = services.submit("slow", "never runs", OPERATOR).unwrap();
        let after = services.submit("slow", "runs", OPERATOR).unwrap();
        while services.task(&running.id).unwrap().state != "working" {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(services.cancel(&waiting.id).unwrap().state, "canceled");
        assert_eq!(services.cancel(&running.id).unwrap().state, "canceled");
        assert!(services.cancel("no-such-task").is_none());
        // The stopped agent frees the service for the next task.
        let done = services.wait(&after.id, LONG).await.unwrap();
        assert_eq!((done.state, done.output.as_str()), ("completed", "done: runs"));
        assert_eq!(services.task(&running.id).unwrap().state, "canceled");
        let ran: Vec<String> = runner.runs.lock().unwrap().iter().map(|r| r.1.clone()).collect();
        assert_eq!(ran, ["sleep 60000", "runs"], "the canceled waiting task never ran");
        // Canceling a finished task changes nothing.
        assert_eq!(services.cancel(&after.id).unwrap().state, "completed");
        let canceled = bus
            .since(0, 100)
            .iter()
            .filter(|e| e.kind == "task.finished" && e.data["state"] == "canceled")
            .count();
        assert_eq!(canceled, 2);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn old_finished_tasks_are_forgotten() {
        let (services, _, _, dir) = services("forget");
        services.install(&manifest("echo")).unwrap();
        let first = services.submit("echo", "first", OPERATOR).unwrap();
        services.wait(&first.id, LONG).await.unwrap();
        let mut last = first.id.clone();
        for n in 0..MAX_TASKS {
            last = services.submit("echo", &n.to_string(), OPERATOR).unwrap().id;
            services.wait(&last, LONG).await.unwrap();
        }
        assert!(services.task(&first.id).is_none());
        assert!(services.task(&last).is_some());
        assert_eq!(services.tasks().by_id.len(), MAX_TASKS);
        let _ = std::fs::remove_dir_all(dir);
    }
}
