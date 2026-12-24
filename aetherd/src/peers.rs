//! Other AI systems this machine's agents can use: MCP servers and A2A
//! agents, registered by the operator.
//!
//! ```toml
//! [peers.files]
//! kind = "mcp"
//! url = "https://tools.example.com/mcp"
//! secret = "files"                 # optional: a stored key, sent as a bearer token
//!
//! [peers.planner]
//! kind = "a2a"
//! url = "https://agents.example.com/planner"   # its card is at <url>/.well-known/agent-card.json
//! ```
//!
//! The control plane speaks the protocols. An agent whose manifest lists a
//! peer under `[peers] allow` sees the peer's tools as plain function
//! tools (an A2A agent is one tool, `ask`) and calls them through its
//! proxy; it never holds a credential and needs no network access.

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{header, HeaderValue, Method, Request, StatusCode, Uri};
use http_body::Body as HttpBody;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::auth::write_private;
use crate::events::EventBus;
use crate::infer::registry::valid_id;
use crate::infer::Inference;

/// MCP protocol version offered to servers.
const MCP_VERSION: &str = "2025-11-25";
/// Longest wait for a peer's answer to one request.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(120);
/// Longest an A2A task is followed before it is canceled.
const A2A_TASK_LIMIT: Duration = Duration::from_secs(300);
const MAX_REPLY_BYTES: usize = 4 << 20;
/// Function names a model can be given: `<peer>__<tool>`.
const MAX_TOOL_NAME: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Mcp,
    A2a,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PeerSpec {
    pub kind: Kind,
    pub url: String,
    /// Name of a stored key (`aether secret set`) sent as a bearer token.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub secret: Option<String>,
}

#[derive(Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Stored {
    #[serde(default)]
    peers: BTreeMap<String, PeerSpec>,
}

/// A tool a peer offers.
#[derive(Clone, Debug, PartialEq)]
pub struct PeerTool {
    pub name: String,
    pub description: String,
    /// JSON Schema of its arguments.
    pub parameters: Value,
}

/// What is remembered about a peer between requests.
#[derive(Clone)]
enum Session {
    Mcp {
        id: Option<String>,
        version: String,
    },
    /// Where the agent's JSON-RPC endpoint is, and its card.
    A2a {
        endpoint: String,
        card: Value,
    },
}

pub struct Peers {
    path: PathBuf,
    /// The HTTP client and the stored keys.
    infer: Arc<Inference>,
    bus: Arc<EventBus>,
    specs: RwLock<BTreeMap<String, PeerSpec>>,
    sessions: Mutex<HashMap<String, Session>>,
    next_id: AtomicU64,
}

pub fn valid_peer_name(name: &str) -> bool {
    (1..=24).contains(&name.len())
        && name.starts_with(|c: char| c.is_ascii_lowercase())
        && name.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
}

/// The reply to request `id` in a server-sent event stream, if it has arrived.
fn sse_reply(stream: &[u8], id: u64) -> Option<Value> {
    let text = String::from_utf8_lossy(stream).replace("\r\n", "\n");
    // Only complete events: each ends with a blank line.
    let complete = &text[..text.rfind("\n\n")?];
    complete.split("\n\n").find_map(|event| {
        let data: Vec<&str> = event
            .lines()
            .filter_map(|line| line.strip_prefix("data:"))
            .map(|data| data.strip_prefix(' ').unwrap_or(data))
            .collect();
        let message: Value = serde_json::from_str(&data.join("\n")).ok()?;
        let answers =
            message["id"] == id && (message.get("result").or(message.get("error"))).is_some();
        answers.then_some(message)
    })
}

/// The text of message or artifact parts.
fn parts_text(parts: &Value) -> String {
    let parts = parts.as_array().map(Vec::as_slice).unwrap_or_default();
    parts.iter().filter_map(|part| part["text"].as_str()).collect::<Vec<_>>().join("\n")
}

fn same_origin(a: &str, b: &str) -> bool {
    match (a.parse::<Uri>(), b.parse::<Uri>()) {
        (Ok(a), Ok(b)) => {
            a.scheme() == b.scheme() && a.authority().is_some() && a.authority() == b.authority()
        }
        _ => false,
    }
}

/// A function name a model accepts.
fn function_name(peer: &str, tool: &str) -> String {
    let safe = |c: char| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' };
    format!("{peer}__{}", tool.chars().map(safe).collect::<String>())
}

impl Peers {
    pub fn load(
        path: PathBuf,
        infer: Arc<Inference>,
        bus: Arc<EventBus>,
    ) -> Result<Arc<Self>, String> {
        let stored: Stored = match std::fs::read_to_string(&path) {
            Ok(text) => toml::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Stored::default(),
            Err(e) => return Err(format!("{}: {e}", path.display())),
        };
        Ok(Arc::new(Self {
            path,
            infer,
            bus,
            specs: RwLock::new(stored.peers),
            sessions: Mutex::default(),
            next_id: AtomicU64::new(1),
        }))
    }

    pub fn list(&self) -> BTreeMap<String, PeerSpec> {
        self.specs.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    fn spec(&self, name: &str) -> Result<PeerSpec, String> {
        self.list().remove(name).ok_or(format!("no peer named '{name}'"))
    }

    fn sessions(&self) -> std::sync::MutexGuard<'_, HashMap<String, Session>> {
        self.sessions.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn save(&self, peers: &BTreeMap<String, PeerSpec>) -> Result<(), String> {
        let text = toml::to_string(&Stored { peers: peers.clone() })
            .map_err(|e| format!("encode peers: {e}"))?;
        if let Some(dir) = self.path.parent() {
            std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        }
        write_private(&self.path, text.as_bytes()).map_err(|e| format!("save peers: {e}"))
    }

    /// Register a peer, replacing one of the same name.
    pub fn set(&self, name: &str, spec: PeerSpec) -> Result<(), String> {
        if !valid_peer_name(name) {
            return Err(
                "a peer name is 1-24 characters of a-z, 0-9 or '-', starting with a letter".into(),
            );
        }
        let uri = spec.url.parse::<Uri>().map_err(|_| "the URL is not valid".to_owned())?;
        if !matches!(uri.scheme_str(), Some("http" | "https")) || uri.authority().is_none() {
            return Err("the URL must start with http:// or https://".into());
        }
        if spec.secret.as_deref().is_some_and(|secret| !valid_id(secret)) {
            return Err("invalid secret name".into());
        }
        let mut specs = self.specs.write().unwrap_or_else(|e| e.into_inner());
        let mut next = specs.clone();
        next.insert(name.to_owned(), spec.clone());
        self.save(&next)?;
        *specs = next;
        self.sessions().remove(name);
        self.bus.emit(
            "peer.added",
            None,
            json!({ "peer": name, "kind": spec.kind, "url": spec.url }),
        );
        Ok(())
    }

    pub fn remove(&self, name: &str) -> Result<bool, String> {
        let mut specs = self.specs.write().unwrap_or_else(|e| e.into_inner());
        let mut next = specs.clone();
        if next.remove(name).is_none() {
            return Ok(false);
        }
        self.save(&next)?;
        *specs = next;
        self.sessions().remove(name);
        self.bus.emit("peer.removed", None, json!({ "peer": name }));
        Ok(true)
    }

    // --- HTTP ---------------------------------------------------------

    /// Send one request to a peer. Returns the status, the response's
    /// `Mcp-Session-Id` if any, and the body: for a POST, the JSON-RPC
    /// reply to request `id` (also out of an event stream); for a GET, the
    /// JSON document.
    async fn send(
        &self,
        spec: &PeerSpec,
        url: &str,
        body: Option<&Value>,
        headers: &[(&'static str, &str)],
        id: u64,
    ) -> Result<(StatusCode, Option<String>, Value), String> {
        let method = if body.is_some() { Method::POST } else { Method::GET };
        let mut builder = Request::builder().method(method).uri(url);
        if body.is_some() {
            builder = builder
                .header(header::CONTENT_TYPE, "application/json")
                .header(header::ACCEPT, "application/json, text/event-stream");
        }
        for (name, value) in headers {
            builder = builder.header(*name, *value);
        }
        if let Some(name) = &spec.secret {
            let mut value = HeaderValue::from_str(&format!("Bearer {}", self.infer.secret(name)?))
                .map_err(|_| format!("key '{name}' contains invalid characters"))?;
            value.set_sensitive(true);
            builder = builder.header(header::AUTHORIZATION, value);
        }
        let payload = body.map(|body| body.to_string()).unwrap_or_default();
        let request =
            builder.body(Body::from(payload)).map_err(|e| format!("build request: {e}"))?;
        let exchange = async {
            let response = self
                .infer
                .client()
                .request(request)
                .await
                .map_err(|e| format!("cannot reach the peer: {e}"))?;
            let status = response.status();
            let header_text = |name: &str| {
                response.headers().get(name).and_then(|v| v.to_str().ok()).map(str::to_owned)
            };
            let session = header_text("mcp-session-id");
            let event_stream = header_text("content-type")
                .is_some_and(|kind| kind.starts_with("text/event-stream"));
            let mut incoming = response.into_body();
            let mut received = Vec::new();
            // An event stream may stay open after the reply; stop at the reply.
            while let Some(frame) =
                std::future::poll_fn(|cx| Pin::new(&mut incoming).poll_frame(cx)).await
            {
                let frame = frame.map_err(|e| format!("read the peer's reply: {e}"))?;
                let Some(data) = frame.data_ref() else { continue };
                received.extend_from_slice(data);
                if received.len() > MAX_REPLY_BYTES {
                    return Err("the peer's reply is too large".to_owned());
                }
                if event_stream {
                    if let Some(reply) = sse_reply(&received, id) {
                        return Ok((status, session, reply));
                    }
                }
            }
            let reply = match event_stream {
                true => Value::Null, // ended without the reply
                false => serde_json::from_slice(&received).unwrap_or(Value::Null),
            };
            Ok((status, session, reply))
        };
        match tokio::time::timeout(REQUEST_TIMEOUT, exchange).await {
            Ok(outcome) => outcome,
            Err(_) => Err("the peer did not answer in time".into()),
        }
    }

    /// One JSON-RPC call: the result, or the peer's error as text.
    async fn rpc(
        &self,
        spec: &PeerSpec,
        url: &str,
        method: &str,
        params: Value,
        headers: &[(&'static str, &str)],
    ) -> Result<(StatusCode, Option<String>, Result<Value, String>), String> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let request = json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params });
        let (status, session, reply) = self.send(spec, url, Some(&request), headers, id).await?;
        // What the peer says went wrong, in JSON-RPC form or its own.
        let said = reply.get("error").map(|error| {
            let message = error["message"].as_str().or(error.as_str());
            message.unwrap_or("the peer reported an error").to_owned()
        });
        let outcome = match (status.is_success(), said, reply.get("result")) {
            (false, Some(said), _) => Err(format!("the peer answered {status}: {said}")),
            (false, None, _) => Err(format!("the peer answered {status}")),
            (true, Some(said), _) => Err(said),
            (true, None, Some(result)) => Ok(result.clone()),
            (true, None, None) => Err("the peer's reply is not a JSON-RPC result".into()),
        };
        Ok((status, session, outcome))
    }

    // --- MCP ----------------------------------------------------------

    async fn mcp_session(
        &self,
        name: &str,
        spec: &PeerSpec,
    ) -> Result<(Option<String>, String), String> {
        if let Some(Session::Mcp { id, version }) = self.sessions().get(name).cloned() {
            return Ok((id, version));
        }
        let params = json!({
            "protocolVersion": MCP_VERSION,
            "capabilities": {},
            "clientInfo": { "name": "aetheros", "version": env!("CARGO_PKG_VERSION") },
        });
        let (_, id, hello) = self.rpc(spec, &spec.url, "initialize", params, &[]).await?;
        let hello = hello.map_err(|e| format!("initialize: {e}"))?;
        let version = hello["protocolVersion"].as_str().unwrap_or(MCP_VERSION).to_owned();
        let ready = json!({ "jsonrpc": "2.0", "method": "notifications/initialized" });
        let mut headers = vec![("mcp-protocol-version", version.as_str())];
        if let Some(id) = &id {
            headers.push(("mcp-session-id", id));
        }
        self.send(spec, &spec.url, Some(&ready), &headers, 0).await?;
        let session = Session::Mcp { id: id.clone(), version: version.clone() };
        self.sessions().insert(name.to_owned(), session);
        Ok((id, version))
    }

    async fn mcp(
        &self,
        name: &str,
        spec: &PeerSpec,
        method: &str,
        params: Value,
    ) -> Result<Value, String> {
        let mut retried = false;
        loop {
            let (id, version) = self.mcp_session(name, spec).await?;
            let mut headers = vec![("mcp-protocol-version", version.as_str())];
            if let Some(id) = &id {
                headers.push(("mcp-session-id", id));
            }
            let (status, _, outcome) =
                self.rpc(spec, &spec.url, method, params.clone(), &headers).await?;
            // The server has forgotten the session: start a new one, once.
            if status == StatusCode::NOT_FOUND && id.is_some() && !retried {
                self.sessions().remove(name);
                retried = true;
                continue;
            }
            return outcome;
        }
    }

    async fn mcp_tools(&self, name: &str, spec: &PeerSpec) -> Result<Vec<PeerTool>, String> {
        let mut tools = Vec::new();
        let mut cursor = Value::Null;
        for _page in 0..20 {
            let params = match &cursor {
                Value::Null => json!({}),
                cursor => json!({ "cursor": cursor }),
            };
            let page = self.mcp(name, spec, "tools/list", params).await?;
            for tool in page["tools"].as_array().into_iter().flatten() {
                let Some(tool_name) = tool["name"].as_str() else { continue };
                tools.push(PeerTool {
                    name: tool_name.to_owned(),
                    description: tool["description"].as_str().unwrap_or("").to_owned(),
                    parameters: match &tool["inputSchema"] {
                        schema @ Value::Object(_) => schema.clone(),
                        _ => json!({ "type": "object", "properties": {} }),
                    },
                });
            }
            cursor = page["nextCursor"].clone();
            if cursor.is_null() {
                break;
            }
        }
        Ok(tools)
    }

    async fn mcp_call(
        &self,
        name: &str,
        spec: &PeerSpec,
        tool: &str,
        arguments: &Value,
    ) -> Result<(String, bool), String> {
        let arguments = if arguments.is_object() { arguments.clone() } else { json!({}) };
        let params = json!({ "name": tool, "arguments": arguments });
        let result = self.mcp(name, spec, "tools/call", params).await?;
        let items = result["content"].as_array().map(Vec::as_slice).unwrap_or_default();
        let mut texts: Vec<String> = items
            .iter()
            .map(|item| match item["text"].as_str() {
                Some(text) => text.to_owned(),
                None => format!("[{}]", item["type"].as_str().unwrap_or("content")),
            })
            .collect();
        if texts.is_empty() && !result["structuredContent"].is_null() {
            texts.push(result["structuredContent"].to_string());
        }
        Ok((texts.join("\n"), result["isError"] == true))
    }

    // --- A2A ----------------------------------------------------------

    /// The agent's JSON-RPC endpoint and card.
    async fn a2a_agent(&self, name: &str, spec: &PeerSpec) -> Result<(String, Value), String> {
        if let Some(Session::A2a { endpoint, card }) = self.sessions().get(name).cloned() {
            return Ok((endpoint, card));
        }
        let base = spec.url.trim_end_matches('/');
        let card_url = format!("{base}/.well-known/agent-card.json");
        let (status, _, card) = self.send(spec, &card_url, None, &[], 0).await?;
        if !status.is_success() || !card.is_object() {
            return Err(format!("no agent card at {card_url} ({status})"));
        }
        // The card names the endpoint. One on another host is not followed:
        // it would be sent this peer's key.
        let endpoint = match card["url"].as_str() {
            Some(url) if same_origin(url, &spec.url) => url.to_owned(),
            _ => base.to_owned(),
        };
        let session = Session::A2a { endpoint: endpoint.clone(), card: card.clone() };
        self.sessions().insert(name.to_owned(), session);
        Ok((endpoint, card))
    }

    async fn a2a_ask(
        &self,
        name: &str,
        spec: &PeerSpec,
        arguments: &Value,
    ) -> Result<(String, bool), String> {
        let Some(text) = arguments["message"].as_str() else {
            return Ok(("'message' must be a string".into(), true));
        };
        let (endpoint, _) = self.a2a_agent(name, spec).await?;
        let message_id = format!("aether-{}", self.next_id.fetch_add(1, Ordering::Relaxed));
        let params = json!({
            "message": { "kind": "message", "role": "user", "messageId": message_id,
                         "parts": [{ "kind": "text", "text": text }] },
            "configuration": { "blocking": true },
        });
        let (_, _, sent) = self.rpc(spec, &endpoint, "message/send", params, &[]).await?;
        let mut task = sent?;
        if task["kind"] == "message" {
            return Ok((parts_text(&task["parts"]), false));
        }
        let id = task["id"].as_str().unwrap_or_default().to_owned();
        let deadline = Instant::now() + A2A_TASK_LIMIT;
        let mut pause = Duration::from_millis(100);
        loop {
            let state = task["status"]["state"].as_str().unwrap_or("unknown").to_owned();
            let said = parts_text(&task["status"]["message"]["parts"]);
            match state.as_str() {
                "completed" => {
                    let artifacts =
                        task["artifacts"].as_array().map(Vec::as_slice).unwrap_or_default();
                    let texts: Vec<String> = artifacts
                        .iter()
                        .map(|a| parts_text(&a["parts"]))
                        .filter(|t| !t.is_empty())
                        .collect();
                    let answer = if texts.is_empty() { said } else { texts.join("\n") };
                    return Ok((answer, false));
                }
                "submitted" | "working" if Instant::now() < deadline => {
                    tokio::time::sleep(pause).await;
                    pause = (pause * 2).min(Duration::from_secs(2));
                    let (_, _, polled) =
                        self.rpc(spec, &endpoint, "tasks/get", json!({ "id": id }), &[]).await?;
                    task = polled?;
                }
                "submitted" | "working" => {
                    let _ =
                        self.rpc(spec, &endpoint, "tasks/cancel", json!({ "id": id }), &[]).await;
                    let limit = A2A_TASK_LIMIT.as_secs();
                    return Ok((format!("the peer did not finish within {limit} s"), true));
                }
                // failed, canceled, rejected, or asking for something a tool call cannot give
                _ if said.is_empty() => return Ok((format!("the peer's task is {state}"), true)),
                _ => return Ok((format!("the peer's task is {state}: {said}"), true)),
            }
        }
    }

    // --- For the operator and for agents --------------------------------

    /// The tools a peer offers.
    pub async fn tools(&self, name: &str) -> Result<Vec<PeerTool>, String> {
        let spec = self.spec(name)?;
        match spec.kind {
            Kind::Mcp => self.mcp_tools(name, &spec).await,
            Kind::A2a => {
                let (_, card) = self.a2a_agent(name, &spec).await?;
                let who = card["name"].as_str().unwrap_or(name);
                let what = card["description"].as_str().unwrap_or("");
                Ok(vec![PeerTool {
                    name: "ask".into(),
                    description: format!(
                        "Give a task to the agent '{who}' and get its answer. {what}"
                    )
                    .trim_end()
                    .to_owned(),
                    parameters: json!({
                        "type": "object",
                        "properties": { "message": { "type": "string",
                            "description": "What the agent should do, in plain words." } },
                        "required": ["message"],
                    }),
                }])
            }
        }
    }

    /// Call a peer's tool for `agent` (`None`: the operator). `Ok` carries
    /// the tool's text and whether the tool reported an error; `Err` means
    /// the peer could not be used at all.
    pub async fn call(
        &self,
        name: &str,
        tool: &str,
        arguments: &Value,
        agent: Option<&str>,
    ) -> Result<(String, bool), String> {
        let spec = self.spec(name)?;
        let began = Instant::now();
        let outcome = match spec.kind {
            Kind::Mcp => self.mcp_call(name, &spec, tool, arguments).await,
            Kind::A2a if tool == "ask" => self.a2a_ask(name, &spec, arguments).await,
            Kind::A2a => Err(format!("'{name}' has one tool, 'ask'")),
        };
        self.bus.emit(
            "peer.call",
            agent,
            json!({ "peer": name, "tool": tool, "ms": began.elapsed().as_millis() as u64,
                    "ok": matches!(outcome, Ok((_, false))),
                    "error": outcome.as_ref().err() }),
        );
        outcome
    }

    /// Record that an agent asked for a peer its manifest does not list.
    pub fn refused(&self, agent: &str, peer: &str, tool: &str) {
        let data = json!({ "peer": peer, "request": format!("call {tool}"),
                           "reason": "not in the agent's manifest" });
        self.bus.emit("peer.denied", Some(agent), data);
    }

    /// The tools of the peers in `allow`, as function tools for a model:
    /// `{"tools": [{name, peer, tool, description, parameters}], "errors": [...]}`.
    /// A peer that cannot be reached is reported and the rest still listed.
    pub async fn agent_tools(&self, allow: &[String]) -> Value {
        let (mut tools, mut errors) = (Vec::new(), Vec::new());
        for peer in allow {
            match self.tools(peer).await {
                Ok(offered) => {
                    for tool in offered {
                        let name = function_name(peer, &tool.name);
                        if name.len() > MAX_TOOL_NAME {
                            errors.push(json!({ "peer": peer,
                                "error": format!("tool '{}' has too long a name", tool.name) }));
                            continue;
                        }
                        tools.push(json!({ "name": name, "peer": peer, "tool": tool.name,
                            "description": tool.description, "parameters": tool.parameters }));
                    }
                }
                Err(error) => errors.push(json!({ "peer": peer, "error": error })),
            }
        }
        json!({ "tools": tools, "errors": errors })
    }
}

#[cfg(test)]
mod tests;
