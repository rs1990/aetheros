//! HTTP API. The same routes are served on the local Unix socket (trusted
//! by file permission) and on the TLS listener (bearer token required).
//!
//!   GET    /v1/status
//!   GET    /v1/agents
//!   POST   /v1/agents            body: manifest (TOML)
//!   GET    /v1/agents/{name}
//!   DELETE /v1/agents/{name}     stop the agent
//!   GET    /v1/agents/{name}/logs?bytes=N
//!   GET    /v1/events?after=SEQ&limit=N
//!   GET    /v1/events/stream?after=SEQ      WebSocket, one event per message
//!
//! Services (agents that take a task and return a result):
//!   GET    /v1/services
//!   POST   /v1/services/{name}/tasks   body: {"input": "...", "wait_s"?: N}; the task,
//!                                      finished if it ended within `wait_s` (default 0)
//!   GET    /v1/tasks/{id}?wait_s=N
//!   DELETE /v1/tasks/{id}              cancel
//!   POST   /v1/services                body: manifest (TOML); local socket only
//!   DELETE /v1/services/{name}         local socket only
//!
//! For other AI systems (see `gateway`):
//!   POST   /mcp                        MCP server
//!   GET    /a2a                        A2A agent cards, one per service
//!   GET    /a2a/{name}/.well-known/agent-card.json
//!   POST   /a2a/{name}                 A2A JSON-RPC
//!
//! Inference (OpenAI-compatible, so other systems can use this machine as
//! a model backend):
//!   POST   /v1/chat/completions  `model` is an alias or a model name;
//!                                header `x-aether-priority`:
//!                                interactive | normal (default) | background
//!   POST   /v1/embeddings        OpenAI format; `model` defaults to the alias `embed`
//!   GET    /v1/models            aliases and models, in OpenAI list form
//!   GET    /v1/inference         providers, models and aliases
//!   PUT    /v1/inference/aliases/{alias}   body: {"models": ["...", ...]}
//!
//! Other systems this machine's agents may use (see `peers`):
//!   GET    /v1/peers
//!   GET    /v1/peers/{name}/tools      what the peer offers (asks the peer)
//!   PUT    /v1/peers/{name}            body: {"kind": "mcp"|"a2a", "url", "secret"?}; local only
//!   DELETE /v1/peers/{name}            local only
//!   POST   /v1/peers/{name}/call       body: {"tool", "arguments"}; local only
//!
//! Local socket only:
//!   PUT    /v1/inference/config            body: registry (TOML)
//!   PUT    /v1/inference/secrets/{name}    body: the provider key
//!   *      /v1/store...          the semantic store; routes in `Store::handle`
//!   GET    /v1/tokens
//!   POST   /v1/tokens            body: {"label": "...", "scopes"?: [...], "rate_per_min"?: N}
//!   DELETE /v1/tokens/{label}
//!
//! On the network listener a token's scopes decide which routes it may
//! use (`required_scope`), and its rate limit how often.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use axum::body::Bytes;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::DefaultBodyLimit;
use axum::extract::{Path, Query, Request, State};
use axum::http::HeaderMap;
use axum::http::{header, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{any, delete, get, post, put};
use axum::Extension;
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::broadcast::error::RecvError;

use crate::agents::{AgentError, Agents};
use crate::auth::{Auth, Peer};
use crate::events::EventBus;
use crate::gateway::Gateway;
use crate::infer::registry::Registry;
use crate::infer::{Caller, Inference, MAX_REQUEST_BYTES};
use crate::manifest::Manifest;
use crate::pairing::{Grant, Pairing, Refused};
use crate::peers::{PeerSpec, Peers};
use crate::services::{Origin, ServiceError, Services};
use crate::store::{Store, MAX_ENTRY_BYTES};
use aether_core::scheduler::TaskPriority;

/// Most events returned by one `/v1/events` call.
const MAX_EVENT_PAGE: usize = 1000;
/// Most log bytes returned by one logs call.
const MAX_LOG_BYTES: u64 = 1 << 20;

#[derive(Clone)]
pub struct App {
    pub agents: Arc<Agents>,
    pub bus: Arc<EventBus>,
    pub infer: Arc<Inference>,
    pub store: Arc<Store>,
    pub services: Arc<Services>,
    pub peers: Arc<Peers>,
    pub auth: Arc<Auth>,
    pub pairing: Arc<Pairing>,
    /// The port of the network listener, for pairing links.
    pub port: u16,
    pub started: Instant,
    pub tls_fingerprint: Arc<str>,
}

fn common_routes() -> Router<App> {
    Router::new()
        .route("/v1/status", get(status))
        .route("/v1/agents", get(list_agents).post(run_agent))
        .route("/v1/agents/{name}", get(get_agent).delete(stop_agent))
        .route("/v1/agents/{name}/logs", get(agent_logs))
        .route("/v1/services", get(list_services))
        .route("/v1/services/{name}/tasks", post(submit_task))
        .route("/v1/tasks/{id}", get(get_task).delete(cancel_task))
        .route("/mcp", post(mcp).layer(DefaultBodyLimit::max(MAX_ENTRY_BYTES + 4096)))
        .route("/a2a", get(a2a_cards))
        .route("/a2a/{name}/.well-known/agent-card.json", get(a2a_card))
        .route("/a2a/{name}", post(a2a))
        .route("/v1/peers", get(list_peers))
        .route("/v1/peers/{name}/tools", get(peer_tools))
        .route("/v1/events", get(events))
        .route("/v1/events/stream", get(event_stream))
        .route("/v1/chat/completions", post(chat).layer(DefaultBodyLimit::max(MAX_REQUEST_BYTES)))
        .route("/v1/embeddings", post(embeddings).layer(DefaultBodyLimit::max(MAX_REQUEST_BYTES)))
        .route("/v1/models", get(list_models))
        .route("/v1/inference", get(inference_config))
        .route("/v1/inference/local", get(local_models))
        .route("/v1/inference/aliases/{alias}", put(set_alias))
        .route("/v1/store", any(store))
        .route("/v1/store/{*rest}", any(store).layer(DefaultBodyLimit::max(MAX_ENTRY_BYTES)))
}

/// Routes for the local Unix socket: everything, no token.
pub fn local_router(app: App) -> Router {
    common_routes()
        .route("/v1/tokens", get(list_tokens).post(create_token))
        .route("/v1/tokens/{label}", delete(revoke_token))
        .route("/v1/pair/start", post(start_pairing))
        .route("/v1/services", post(install_service))
        .route("/v1/peers/{name}", put(set_peer).delete(remove_peer))
        .route("/v1/peers/{name}/call", post(call_peer))
        .route("/v1/services/{name}", delete(remove_service))
        .route("/v1/inference/config", put(set_inference_config))
        .route("/v1/inference/secrets/{name}", put(set_secret))
        .route("/v1/inference/models", post(pull_model))
        .with_state(app)
}

/// Routes for the network listener: a valid bearer token on every request,
/// and no token management. Without a token there is only the web app
/// (static files, which hold nothing about this machine) and the exchange
/// of a one-time pairing code.
pub fn remote_router(app: App) -> Router {
    common_routes()
        .layer(middleware::from_fn_with_state(app.clone(), require_token))
        .route("/v1/pair", post(pair).layer(DefaultBodyLimit::max(1024)))
        .merge(crate::webapp::routes())
        .with_state(app)
}

fn error(status: StatusCode, message: impl Into<String>) -> Response {
    (status, Json(json!({ "error": message.into() }))).into_response()
}

impl IntoResponse for AgentError {
    fn into_response(self) -> Response {
        match self {
            AgentError::Invalid(m) => error(StatusCode::BAD_REQUEST, m),
            AgentError::Conflict(m) => error(StatusCode::CONFLICT, m),
            AgentError::NotFound => error(StatusCode::NOT_FOUND, "no such agent"),
            AgentError::Failed(m) => error(StatusCode::INTERNAL_SERVER_ERROR, m),
        }
    }
}

/// The token from `Authorization: Bearer`, or, for the WebSocket route only
/// (browsers cannot set headers on WebSocket requests), from `?token=`.
fn presented_token(req: &Request) -> Option<String> {
    let from_header = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .map(str::to_owned);
    if from_header.is_some() || req.uri().path() != "/v1/events/stream" {
        return from_header;
    }
    req.uri()
        .query()?
        .split('&')
        .filter_map(|pair| pair.split_once('='))
        .find(|(key, _)| *key == "token")
        .map(|(_, value)| value.to_owned())
}

/// The scope a token needs for a request; `None` when any valid token will
/// do. Routes not named here change the machine and need `admin`.
fn required_scope(method: &str, path: &str) -> Option<&'static str> {
    let store_entry = path.starts_with("/v1/store/entries/");
    Some(match (method, path) {
        (_, "/v1/status") => return None,
        // Each MCP tool has its own scope.
        (_, "/mcp") => return None,
        _ if path == "/a2a" || path.starts_with("/a2a/") => "agents.run",
        ("GET", "/v1/agents" | "/v1/events" | "/v1/events/stream") => "agents.read",
        ("GET", _) if path.starts_with("/v1/agents/") => "agents.read",
        ("GET", "/v1/services") => "agents.read",
        ("POST", _) if path.starts_with("/v1/services/") && path.ends_with("/tasks") => {
            "agents.run"
        }
        ("GET" | "DELETE", _) if path.starts_with("/v1/tasks/") => "agents.run",
        ("POST", "/v1/chat/completions" | "/v1/embeddings") => "models",
        ("GET", "/v1/models" | "/v1/inference" | "/v1/inference/local") => "models",
        ("POST", "/v1/store/search") => "store.read",
        ("GET", _) if store_entry => "store.read",
        ("PUT" | "DELETE", _) if store_entry || path.starts_with("/v1/store/pins/") => {
            "store.write"
        }
        _ => "admin",
    })
}

/// Unknown tokens are reported at most this often, so that guessing
/// cannot fill the event log.
const UNKNOWN_TOKEN_REPORT_MS: u64 = 1000;

/// Record that a request from the network was refused.
fn report_denied(app: &App, peer: Option<&str>, request: &str, reason: &str) {
    static LAST_UNKNOWN_MS: AtomicU64 = AtomicU64::new(0);
    if peer.is_none() {
        let now = crate::events::now_ms();
        let last = LAST_UNKNOWN_MS.load(Ordering::Relaxed);
        if now.saturating_sub(last) < UNKNOWN_TOKEN_REPORT_MS
            || LAST_UNKNOWN_MS
                .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
                .is_err()
        {
            return;
        }
    }
    app.bus.emit(
        "peer.denied",
        None,
        json!({ "peer": peer, "request": request, "reason": reason }),
    );
}

async fn require_token(State(app): State<App>, mut req: Request, next: Next) -> Response {
    let request = format!("{} {}", req.method(), req.uri().path());
    let Some(peer) = presented_token(&req).and_then(|token| app.auth.verify(&token)) else {
        report_denied(&app, None, &request, "no valid token");
        return error(StatusCode::UNAUTHORIZED, "a valid bearer token is required");
    };
    if let Err(wait_s) = app.auth.admit(&peer) {
        report_denied(&app, Some(&peer.label), &request, "rate limit");
        let message = format!("rate limit of {} requests a minute reached", peer.rate_per_min);
        let mut refusal = error(StatusCode::TOO_MANY_REQUESTS, message);
        refusal.headers_mut().insert(header::RETRY_AFTER, wait_s.into());
        return refusal;
    }
    if let Some(scope) = required_scope(req.method().as_str(), req.uri().path()) {
        if !peer.allows(scope) {
            report_denied(&app, Some(&peer.label), &request, &format!("needs scope {scope}"));
            return error(StatusCode::FORBIDDEN, format!("this token lacks the scope '{scope}'"));
        }
    }
    req.extensions_mut().insert(peer);
    next.run(req).await
}

/// Resident memory of this process in kB, from `/proc/self/status`.
fn own_rss_kb() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .unwrap_or_default()
        .lines()
        .find_map(|l| l.strip_prefix("VmRSS:"))
        .and_then(|v| v.split_ascii_whitespace().next()?.parse().ok())
        .unwrap_or(0)
}

async fn status(State(app): State<App>, peer: Option<Extension<Peer>>) -> Json<Value> {
    let mut status = status_json(&app);
    // Over the network: whose token this is and what it allows, so that a
    // client can offer only what it may do.
    if let Some(Extension(peer)) = peer {
        status["token"] = json!({ "label": peer.label, "scopes": peer.scopes });
    }
    Json(status)
}

fn status_json(app: &App) -> Value {
    let hostname = std::fs::read_to_string("/proc/sys/kernel/hostname").unwrap_or_default();
    json!({
        "version": env!("CARGO_PKG_VERSION"),
        "hostname": hostname.trim(),
        "uptime_s": app.started.elapsed().as_secs(),
        "rss_kb": own_rss_kb(),
        "agents": { "known": app.agents.list().len(), "running": app.agents.running_count() },
        "events": {
            "last_seq": app.bus.last_seq(),
            "oldest_seq": app.bus.oldest_seq(),
            "dropped_log_lines": app.bus.dropped_log_lines(),
        },
        "tls_fingerprint_sha256": &*app.tls_fingerprint,
    })
}

/// A JSON-RPC reply; a notification is acknowledged without one.
fn rpc_response(reply: Option<Value>) -> Response {
    match reply {
        Some(reply) => Json(reply).into_response(),
        None => StatusCode::ACCEPTED.into_response(),
    }
}

async fn mcp(State(app): State<App>, peer: Option<Extension<Peer>>, body: Bytes) -> Response {
    let status = || status_json(&app);
    let gateway = Gateway {
        services: &app.services,
        store: &app.store,
        bus: &app.bus,
        peer: peer.as_deref(),
        status: &status,
    };
    rpc_response(gateway.mcp(&body).await)
}

/// This machine's address as the caller reached it.
fn base_url(headers: &HeaderMap) -> String {
    let host = headers.get(header::HOST).and_then(|v| v.to_str().ok()).unwrap_or("localhost");
    format!("https://{host}")
}

async fn a2a_cards(
    State(app): State<App>,
    peer: Option<Extension<Peer>>,
    headers: HeaderMap,
) -> Json<Value> {
    let status = || Value::Null;
    let gateway = Gateway {
        services: &app.services,
        store: &app.store,
        bus: &app.bus,
        peer: peer.as_deref(),
        status: &status,
    };
    Json(json!({ "agents": gateway.cards(&base_url(&headers)) }))
}

async fn a2a_card(
    State(app): State<App>,
    Path(name): Path<String>,
    peer: Option<Extension<Peer>>,
    headers: HeaderMap,
) -> Response {
    let status = || Value::Null;
    let gateway = Gateway {
        services: &app.services,
        store: &app.store,
        bus: &app.bus,
        peer: peer.as_deref(),
        status: &status,
    };
    match gateway.card(&name, &base_url(&headers)) {
        Some(card) => Json(card).into_response(),
        None => error(StatusCode::NOT_FOUND, "no such agent"),
    }
}

async fn a2a(
    State(app): State<App>,
    Path(name): Path<String>,
    peer: Option<Extension<Peer>>,
    body: Bytes,
) -> Response {
    let status = || Value::Null;
    let gateway = Gateway {
        services: &app.services,
        store: &app.store,
        bus: &app.bus,
        peer: peer.as_deref(),
        status: &status,
    };
    rpc_response(gateway.a2a(&name, &body).await)
}

async fn list_agents(State(app): State<App>) -> Json<Value> {
    Json(json!({ "agents": app.agents.list() }))
}

async fn run_agent(State(app): State<App>, body: String) -> Response {
    let manifest = match Manifest::parse(&body) {
        Ok(m) => m,
        Err(e) => return error(StatusCode::BAD_REQUEST, format!("manifest: {e}")),
    };
    match app.agents.run(manifest).await {
        Ok(info) => (StatusCode::CREATED, Json(info)).into_response(),
        Err(e) => e.into_response(),
    }
}

async fn get_agent(State(app): State<App>, Path(name): Path<String>) -> Response {
    match app.agents.get(&name) {
        Some(info) => Json(info).into_response(),
        None => AgentError::NotFound.into_response(),
    }
}

async fn stop_agent(State(app): State<App>, Path(name): Path<String>) -> Response {
    match app.agents.stop(&name).await {
        Ok(info) => Json(info).into_response(),
        Err(e) => e.into_response(),
    }
}

impl IntoResponse for ServiceError {
    fn into_response(self) -> Response {
        match self {
            ServiceError::NotFound => error(StatusCode::NOT_FOUND, "no such service"),
            ServiceError::Invalid(m) => error(StatusCode::BAD_REQUEST, m),
            ServiceError::Busy(m) => error(StatusCode::TOO_MANY_REQUESTS, m),
            ServiceError::Failed(m) => error(StatusCode::INTERNAL_SERVER_ERROR, m),
        }
    }
}

/// Longest a request may wait for a task to finish.
const MAX_TASK_WAIT_S: u64 = 300;

async fn list_services(State(app): State<App>) -> Json<Value> {
    Json(json!({ "services": app.services.list() }))
}

async fn install_service(State(app): State<App>, body: String) -> Response {
    match app.services.install(&body) {
        Ok(info) => Json(info).into_response(),
        Err(e) => e.into_response(),
    }
}

async fn remove_service(State(app): State<App>, Path(name): Path<String>) -> Response {
    match app.services.remove(&name) {
        Ok(()) => Json(json!({ "removed": name })).into_response(),
        Err(e) => e.into_response(),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NewTask {
    input: String,
    #[serde(default)]
    wait_s: u64,
}

async fn submit_task(
    State(app): State<App>,
    Path(name): Path<String>,
    peer: Option<Extension<Peer>>,
    Json(body): Json<NewTask>,
) -> Response {
    let origin = Origin { via: "api", peer: peer.as_ref().map(|p| p.label.as_str()) };
    let task = match app.services.submit(&name, &body.input, origin) {
        Ok(task) => task,
        Err(e) => return e.into_response(),
    };
    let wait = std::time::Duration::from_secs(body.wait_s.min(MAX_TASK_WAIT_S));
    let task = app.services.wait(&task.id, wait).await.unwrap_or(task);
    let status = if task.finished() { StatusCode::OK } else { StatusCode::ACCEPTED };
    (status, Json(task)).into_response()
}

#[derive(Deserialize)]
struct TaskQuery {
    #[serde(default)]
    wait_s: u64,
}

async fn get_task(
    State(app): State<App>,
    Path(id): Path<String>,
    Query(query): Query<TaskQuery>,
) -> Response {
    let wait = std::time::Duration::from_secs(query.wait_s.min(MAX_TASK_WAIT_S));
    match app.services.wait(&id, wait).await {
        Some(task) => Json(task).into_response(),
        None => error(StatusCode::NOT_FOUND, "no such task"),
    }
}

async fn cancel_task(State(app): State<App>, Path(id): Path<String>) -> Response {
    match app.services.cancel(&id) {
        Some(task) => Json(task).into_response(),
        None => error(StatusCode::NOT_FOUND, "no such task"),
    }
}

async fn list_peers(State(app): State<App>) -> Json<Value> {
    Json(json!({ "peers": app.peers.list() }))
}

async fn set_peer(
    State(app): State<App>,
    Path(name): Path<String>,
    Json(spec): Json<PeerSpec>,
) -> Response {
    match app.peers.set(&name, spec) {
        Ok(()) => Json(json!({ "peer": name })).into_response(),
        Err(e) => error(StatusCode::BAD_REQUEST, e),
    }
}

async fn remove_peer(State(app): State<App>, Path(name): Path<String>) -> Response {
    match app.peers.remove(&name) {
        Ok(true) => Json(json!({ "removed": name })).into_response(),
        Ok(false) => error(StatusCode::NOT_FOUND, "no such peer"),
        Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

async fn peer_tools(State(app): State<App>, Path(name): Path<String>) -> Response {
    match app.peers.tools(&name).await {
        Ok(tools) => {
            let tools: Vec<Value> = tools
                .into_iter()
                .map(|t| json!({ "name": t.name, "description": t.description, "parameters": t.parameters }))
                .collect();
            Json(json!({ "tools": tools })).into_response()
        }
        Err(e) => error(StatusCode::BAD_GATEWAY, e),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PeerCall {
    tool: String,
    #[serde(default)]
    arguments: Value,
}

async fn call_peer(
    State(app): State<App>,
    Path(name): Path<String>,
    Json(call): Json<PeerCall>,
) -> Response {
    match app.peers.call(&name, &call.tool, &call.arguments, None).await {
        Ok((text, is_error)) => Json(json!({ "text": text, "is_error": is_error })).into_response(),
        Err(e) => error(StatusCode::BAD_GATEWAY, e),
    }
}

#[derive(Deserialize)]
struct LogQuery {
    bytes: Option<u64>,
}

async fn agent_logs(
    State(app): State<App>,
    Path(name): Path<String>,
    Query(query): Query<LogQuery>,
) -> Response {
    let bytes = query.bytes.unwrap_or(64 * 1024).min(MAX_LOG_BYTES);
    match app.agents.logs(&name, bytes) {
        Ok(log) => ([(header::CONTENT_TYPE, "text/plain; charset=utf-8")], log).into_response(),
        Err(e) => e.into_response(),
    }
}

#[derive(Deserialize)]
struct EventQuery {
    after: Option<u64>,
    limit: Option<usize>,
}

async fn events(State(app): State<App>, Query(query): Query<EventQuery>) -> Json<Value> {
    let limit = query.limit.unwrap_or(100).min(MAX_EVENT_PAGE);
    let events = app.bus.since(query.after.unwrap_or(0), limit);
    Json(json!({
        "events": events.iter().map(|e| &**e).collect::<Vec<_>>(),
        "last_seq": app.bus.last_seq(),
        "oldest_seq": app.bus.oldest_seq(),
    }))
}

async fn event_stream(
    State(app): State<App>,
    Query(query): Query<EventQuery>,
    upgrade: WebSocketUpgrade,
) -> Response {
    upgrade.on_upgrade(move |socket| stream_events(socket, app, query.after))
}

/// Send history after `after` (if given), then live events, in order and
/// without duplicates. A subscriber too slow to keep up is told how many
/// events it missed and can re-read them from `/v1/events`.
async fn stream_events(mut socket: WebSocket, app: App, after: Option<u64>) {
    // Subscribe before reading history so nothing falls in between.
    let mut live = app.bus.subscribe();
    let mut sent = after.unwrap_or_else(|| app.bus.last_seq());
    loop {
        let page = app.bus.since(sent, MAX_EVENT_PAGE);
        if page.is_empty() {
            break;
        }
        for event in page {
            sent = event.seq;
            let Ok(text) = serde_json::to_string(&*event) else { continue };
            if socket.send(Message::Text(text.into())).await.is_err() {
                return;
            }
        }
    }
    loop {
        tokio::select! {
            received = live.recv() => match received {
                Ok(event) if event.seq > sent => {
                    sent = event.seq;
                    let Ok(text) = serde_json::to_string(&*event) else { continue };
                    if socket.send(Message::Text(text.into())).await.is_err() {
                        return;
                    }
                }
                Ok(_) => {} // already sent as history
                Err(RecvError::Lagged(missed)) => {
                    let note = json!({ "lagged": missed, "resume_after": sent }).to_string();
                    if socket.send(Message::Text(note.into())).await.is_err() {
                        return;
                    }
                }
                Err(RecvError::Closed) => return,
            },
            incoming = socket.recv() => match incoming {
                Some(Ok(Message::Close(_))) | Some(Err(_)) | None => return,
                Some(Ok(_)) => {} // clients have nothing to say on this stream
            },
        }
    }
}

/// Errors on the inference routes use the OpenAI error shape, which is
/// what clients of this endpoint expect.
fn openai_error(status: StatusCode, message: impl Into<String>) -> Response {
    let kind = if status.is_client_error() { "invalid_request_error" } else { "api_error" };
    (status, Json(json!({ "error": { "message": message.into(), "type": kind } }))).into_response()
}

/// The caller for a request to a model, from its priority header.
fn caller(headers: &HeaderMap) -> Result<Caller, Response> {
    let priority = match headers.get("x-aether-priority").map(|v| v.as_bytes()) {
        None | Some(b"normal") => TaskPriority::NpuInfer,
        Some(b"interactive") => TaskPriority::RealTime,
        Some(b"background") => TaskPriority::Background,
        Some(_) => {
            return Err(openai_error(
                StatusCode::BAD_REQUEST,
                "x-aether-priority must be interactive, normal or background",
            ))
        }
    };
    Ok(Caller { agent: None, priority, access: None })
}

async fn chat(State(app): State<App>, headers: HeaderMap, body: Bytes) -> Response {
    let caller = match caller(&headers) {
        Ok(caller) => caller,
        Err(refusal) => return refusal,
    };
    match app.infer.chat(caller, body).await {
        Ok(response) => response.into_response(),
        Err(e) => openai_error(e.status, e.message),
    }
}

/// Everything under `/v1/store`; see `Store::handle` for the routes.
async fn store(
    State(app): State<App>,
    method: axum::http::Method,
    uri: axum::http::Uri,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let caller = match caller(&headers) {
        Ok(caller) => caller,
        Err(refusal) => return refusal,
    };
    let target = uri.path_and_query().map_or("", |pq| pq.as_str());
    let target = target.strip_prefix("/v1/store").unwrap_or("");
    let reply = app.store.handle(None, method.as_str(), target, &body, caller.priority).await;
    let status = StatusCode::from_u16(reply.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    (status, [(axum::http::header::CONTENT_TYPE, reply.content_type)], reply.body).into_response()
}

async fn embeddings(State(app): State<App>, headers: HeaderMap, body: Bytes) -> Response {
    let caller = match caller(&headers) {
        Ok(caller) => caller,
        Err(refusal) => return refusal,
    };
    match app.infer.embeddings(caller, body).await {
        Ok(response) => response.into_response(),
        Err(e) => openai_error(e.status, e.message),
    }
}

async fn list_models(State(app): State<App>) -> Json<Value> {
    let registry = app.infer.registry();
    let entry =
        |id: &String, owner: &str| json!({ "id": id, "object": "model", "owned_by": owner });
    let data: Vec<Value> = registry
        .aliases
        .keys()
        .map(|id| entry(id, "alias"))
        .chain(registry.models.iter().map(|(id, model)| entry(id, &model.provider)))
        .collect();
    Json(json!({ "object": "list", "data": data }))
}

async fn inference_config(State(app): State<App>) -> Json<Value> {
    // Providers name their key file; key values are never part of the registry.
    Json(json!(*app.infer.registry()))
}

#[derive(Deserialize)]
struct AliasBody {
    models: Vec<String>,
}

async fn set_alias(
    State(app): State<App>,
    Path(alias): Path<String>,
    Json(body): Json<AliasBody>,
) -> Response {
    match app.infer.set_alias(&alias, body.models.clone()) {
        Ok(()) => Json(json!({ "alias": alias, "models": body.models })).into_response(),
        Err(e) => error(StatusCode::BAD_REQUEST, e),
    }
}

async fn set_inference_config(State(app): State<App>, body: String) -> Response {
    let registry = match Registry::parse(&body) {
        Ok(registry) => registry,
        Err(e) => return error(StatusCode::BAD_REQUEST, format!("configuration: {e}")),
    };
    match app.infer.set_registry(registry) {
        Ok(()) => {
            app.bus.emit("model.config_replaced", None, Value::Null);
            Json(json!(*app.infer.registry())).into_response()
        }
        Err(e) => error(StatusCode::BAD_REQUEST, e),
    }
}

async fn set_secret(State(app): State<App>, Path(name): Path<String>, body: String) -> Response {
    match app.infer.set_secret(&name, &body) {
        Ok(()) => {
            app.bus.emit("secret.set", None, json!({ "name": name }));
            Json(json!({ "stored": name })).into_response()
        }
        Err(e) => error(StatusCode::BAD_REQUEST, e),
    }
}

async fn local_models(State(app): State<App>) -> Json<Value> {
    Json(app.infer.local.status())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PullBody {
    url: String,
    /// File name to store it under; defaults to the last part of the URL.
    name: Option<String>,
    sha256: Option<String>,
}

async fn pull_model(State(app): State<App>, Json(body): Json<PullBody>) -> Response {
    let from_url = || {
        let path = body.url.split(['?', '#']).next().unwrap_or("");
        path.rsplit('/').next().unwrap_or("").to_owned()
    };
    let name = body.name.clone().unwrap_or_else(from_url);
    match app.infer.local.pull(&body.url, &name, body.sha256.as_deref()).await {
        Ok(summary) => Json(summary).into_response(),
        Err((status, message)) => error(status, message),
    }
}

async fn list_tokens(State(app): State<App>) -> Json<Value> {
    Json(json!({ "tokens": app.auth.list() }))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NewToken {
    label: String,
    /// Defaults to full control.
    scopes: Option<Vec<String>>,
    #[serde(default)]
    rate_per_min: u32,
}

async fn create_token(State(app): State<App>, Json(body): Json<NewToken>) -> Response {
    let scopes = body.scopes.unwrap_or_else(|| vec!["admin".to_owned()]);
    match app.auth.create(&body.label, &scopes, body.rate_per_min) {
        Ok(token) => {
            let details =
                json!({ "label": body.label, "scopes": scopes, "rate_per_min": body.rate_per_min });
            app.bus.emit("token.created", None, details);
            (StatusCode::CREATED, Json(json!({ "label": body.label, "token": token })))
                .into_response()
        }
        Err(e) => error(StatusCode::BAD_REQUEST, e),
    }
}

#[derive(Deserialize)]
struct NewPairing {
    label: Option<String>,
    scopes: Option<Vec<String>>,
}

/// Begin pairing a device: the reply carries the one-time code the device
/// exchanges for its token.
async fn start_pairing(State(app): State<App>, Json(body): Json<NewPairing>) -> Response {
    let label = match body.label {
        Some(label) => label,
        None => {
            let mut random = [0u8; 3];
            if let Err(e) = getrandom::getrandom(&mut random) {
                return error(StatusCode::INTERNAL_SERVER_ERROR, format!("random source: {e}"));
            }
            format!("device-{:02x}{:02x}{:02x}", random[0], random[1], random[2])
        }
    };
    let scopes = body.scopes.unwrap_or_else(|| vec!["admin".to_owned()]);
    if let Err(e) = app.auth.check_new(&label, &scopes) {
        return error(StatusCode::BAD_REQUEST, e);
    }
    let grant = Grant { label: label.clone(), scopes: scopes.clone() };
    match app.pairing.start(grant) {
        Ok(code) => {
            app.bus.emit("pair.started", None, json!({ "label": label, "scopes": scopes }));
            Json(json!({
                "code": code,
                "label": label,
                "scopes": scopes,
                "valid_s": crate::pairing::VALID_FOR.as_secs(),
                "port": app.port,
                "tls_fingerprint_sha256": &*app.tls_fingerprint,
            }))
            .into_response()
        }
        Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

#[derive(Deserialize)]
struct PairBody {
    code: String,
}

/// Exchange a pairing code for a token. The only request that changes
/// anything without a token; the code is its credential.
async fn pair(State(app): State<App>, Json(body): Json<PairBody>) -> Response {
    let grant = match app.pairing.redeem(&body.code) {
        Ok(grant) => grant,
        Err(refused) => {
            let reason = match refused {
                Refused::NotInProgress => "no pairing in progress",
                Refused::WrongCode => "wrong pairing code",
            };
            report_denied(&app, None, "POST /v1/pair", reason);
            return error(StatusCode::FORBIDDEN, "that pairing code is not valid");
        }
    };
    match app.auth.create(&grant.label, &grant.scopes, 0) {
        Ok(token) => {
            app.bus.emit(
                "pair.completed",
                None,
                json!({ "label": grant.label, "scopes": grant.scopes }),
            );
            Json(json!({ "label": grant.label, "token": token })).into_response()
        }
        Err(e) => error(StatusCode::CONFLICT, e),
    }
}

async fn revoke_token(State(app): State<App>, Path(label): Path<String>) -> Response {
    match app.auth.revoke(&label) {
        Ok(true) => {
            app.bus.emit("token.revoked", None, json!({ "label": label }));
            Json(json!({ "revoked": label })).into_response()
        }
        Ok(false) => error(StatusCode::NOT_FOUND, "no such token"),
        Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

#[cfg(test)]
mod tests {
    use super::required_scope;

    #[test]
    fn routes_map_to_scopes() {
        let cases = [
            ("GET", "/v1/status", None),
            ("GET", "/v1/agents", Some("agents.read")),
            ("GET", "/v1/agents/a/logs", Some("agents.read")),
            ("GET", "/v1/events/stream", Some("agents.read")),
            ("POST", "/v1/agents", Some("admin")),
            ("DELETE", "/v1/agents/a", Some("admin")),
            ("POST", "/v1/chat/completions", Some("models")),
            ("GET", "/v1/models", Some("models")),
            ("PUT", "/v1/inference/aliases/default", Some("admin")),
            ("POST", "/v1/store/search", Some("store.read")),
            ("GET", "/v1/store/entries/notes", Some("store.read")),
            ("GET", "/v1/store/entries/notes/a.txt", Some("store.read")),
            ("PUT", "/v1/store/entries/notes/a.txt", Some("store.write")),
            ("DELETE", "/v1/store/pins/notes/a.txt", Some("store.write")),
            ("GET", "/v1/store", Some("admin")),
            ("PUT", "/v1/store/limit", Some("admin")),
            ("GET", "/v1/services", Some("agents.read")),
            ("POST", "/v1/services/echo/tasks", Some("agents.run")),
            ("POST", "/v1/services", Some("admin")),
            ("DELETE", "/v1/services/echo", Some("admin")),
            ("GET", "/v1/tasks/abc", Some("agents.run")),
            ("DELETE", "/v1/tasks/abc", Some("agents.run")),
            ("POST", "/mcp", None),
            ("GET", "/a2a", Some("agents.run")),
            ("GET", "/a2a/echo/.well-known/agent-card.json", Some("agents.run")),
            ("POST", "/a2a/echo", Some("agents.run")),
            ("POST", "/a2ab", Some("admin")),
            ("POST", "/v1/anything/new", Some("admin")),
        ];
        for (method, path, scope) in cases {
            assert_eq!(required_scope(method, path), scope, "{method} {path}");
        }
    }
}
