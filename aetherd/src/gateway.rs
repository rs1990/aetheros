//! What other AI systems reach this machine through: an MCP server and an
//! A2A endpoint for each service. Both are JSON-RPC 2.0 over HTTP POST and
//! sit behind the same tokens as the rest of the API; a peer sees and can
//! use only what its token's scopes allow.
//!
//! MCP (Streamable HTTP, `POST /mcp`), stateless, no server-sent streams.
//! Tools:
//!   status                                   any token
//!   store_search, store_list, store_read     scope store.read
//!   store_write                              scope store.write
//!   agent_<service>, task_result             scope agents.run
//!
//! A2A 0.3, scope agents.run:
//!   GET  /a2a                                         the agent cards
//!   GET  /a2a/{service}/.well-known/agent-card.json
//!   POST /a2a/{service}      message/send, tasks/get, tasks/cancel
//! One message is one task; a task has no further turns and is not streamed.

use std::sync::Arc;
use std::time::{Duration, Instant};

use aether_core::scheduler::TaskPriority;
use serde_json::{json, Value};

use crate::auth::Peer;
use crate::events::EventBus;
use crate::services::{Origin, ServiceError, Services, Task};
use crate::store::Store;

/// MCP protocol versions this server speaks, newest first.
const MCP_VERSIONS: [&str; 3] = ["2025-11-25", "2025-06-18", "2025-03-26"];
/// Longest an MCP tool call waits for an agent; clients commonly give up
/// after a minute. A longer task is collected with `task_result`.
const TOOL_WAIT: Duration = Duration::from_secs(50);
/// Longest a blocking A2A `message/send` waits; then the client polls.
/// Well under the two minutes this system itself waits for a peer's reply.
const A2A_WAIT: Duration = Duration::from_secs(60);

// JSON-RPC and A2A error codes.
const PARSE_ERROR: i64 = -32700;
const INVALID_REQUEST: i64 = -32600;
const METHOD_NOT_FOUND: i64 = -32601;
const INVALID_PARAMS: i64 = -32602;
const TASK_NOT_FOUND: i64 = -32001;
const TASK_NOT_CANCELABLE: i64 = -32002;
const UNSUPPORTED_OPERATION: i64 = -32004;

/// One request from a peer (`None`: the operator, on the local socket).
pub struct Gateway<'a> {
    pub services: &'a Arc<Services>,
    pub store: &'a Store,
    pub bus: &'a EventBus,
    pub peer: Option<&'a Peer>,
    /// The machine's status, as `GET /v1/status` gives it.
    pub status: &'a (dyn Fn() -> Value + Sync),
}

fn rpc_result(id: &Value, result: Value) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "result": result })
}

fn rpc_error(id: &Value, code: i64, message: impl Into<String>) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": message.into() } })
}

/// A JSON-RPC message: its id (`None` for a notification), method and
/// parameters. Otherwise the error to reply with.
fn parse(body: &[u8]) -> Result<(Option<Value>, String, Value), Value> {
    let Ok(message) = serde_json::from_slice::<Value>(body) else {
        return Err(rpc_error(&Value::Null, PARSE_ERROR, "the body is not JSON"));
    };
    let id = message.get("id").cloned();
    let method = message["method"].as_str();
    match (message["jsonrpc"].as_str(), method) {
        (Some("2.0"), Some(method)) => Ok((id, method.to_owned(), message["params"].clone())),
        _ => Err(rpc_error(
            &id.unwrap_or(Value::Null),
            INVALID_REQUEST,
            "expected one JSON-RPC 2.0 request",
        )),
    }
}

/// Percent-encode for a path or query value; `/` is kept.
fn escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for byte in text.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' | b'/' => {
                out.push(byte as char)
            }
            _ => out.push_str(&format!("%{byte:02X}")),
        }
    }
    out
}

/// Milliseconds since the Unix epoch as an ISO 8601 UTC time.
fn iso_time(ms: u64) -> String {
    let (seconds, millis) = (ms / 1000, ms % 1000);
    let (days, rest) = ((seconds / 86_400) as i64, seconds % 86_400);
    // Days to a calendar date (Howard Hinnant's algorithm), years from March.
    let shifted = days + 719_468;
    let (era, day_of_era) = (shifted.div_euclid(146_097), shifted.rem_euclid(146_097));
    let year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let march_month = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * march_month + 2) / 5 + 1;
    let month = if march_month < 10 { march_month + 3 } else { march_month - 9 };
    let year = year_of_era + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{millis:03}Z",
        rest / 3600,
        rest % 3600 / 60,
        rest % 60
    )
}

struct Tool {
    name: String,
    description: String,
    schema: Value,
    scope: Option<&'static str>,
}

fn tool(
    name: &str,
    scope: Option<&'static str>,
    description: &str,
    properties: Value,
    required: &[&str],
) -> Tool {
    Tool {
        name: name.to_owned(),
        description: description.to_owned(),
        schema: json!({ "type": "object", "properties": properties, "required": required }),
        scope,
    }
}

/// A finished task as a tool result: its output, or an error.
fn task_text(task: Task) -> Result<String, String> {
    match task.state {
        "completed" => Ok(task.output),
        "failed" => Err(task.output),
        "canceled" => Err("the task was canceled".into()),
        _ => Ok(format!(
            "Still working. For the result, call task_result with task \"{}\".",
            task.id
        )),
    }
}

fn describe(error: ServiceError) -> String {
    match error {
        ServiceError::NotFound => "no such agent".into(),
        ServiceError::Invalid(m) | ServiceError::Busy(m) | ServiceError::Failed(m) => m,
    }
}

impl Gateway<'_> {
    fn allows(&self, scope: &str) -> bool {
        self.peer.is_none_or(|peer| peer.allows(scope))
    }

    fn label(&self) -> Option<&str> {
        self.peer.map(|peer| peer.label.as_str())
    }

    fn origin(&self, via: &'static str) -> Origin<'_> {
        Origin { via, peer: self.label() }
    }

    // --- MCP ----------------------------------------------------------

    fn tools(&self) -> Vec<Tool> {
        let text = |description: &str| json!({ "type": "string", "description": description });
        let mut tools = vec![
            tool(
                "status",
                None,
                "Status of this AetherOS machine: version, uptime, memory, agents.",
                json!({}),
                &[],
            ),
            tool(
                "store_search",
                Some("store.read"),
                "Search the machine's semantic store by meaning. Returns the closest entries, \
                 best first, each with its namespace, path, score and a snippet.",
                json!({
                    "query": text("What to look for, in plain words."),
                    "namespaces": { "type": "array", "items": { "type": "string" },
                                    "description": "Only search these namespaces." },
                    "limit": { "type": "integer", "description": "Most results (default 10)." },
                }),
                &["query"],
            ),
            tool(
                "store_list",
                Some("store.read"),
                "List the entries of one namespace of the semantic store.",
                json!({ "namespace": text("The namespace."),
                        "prefix": text("Only paths starting with this.") }),
                &["namespace"],
            ),
            tool(
                "store_read",
                Some("store.read"),
                "Read one entry of the semantic store.",
                json!({ "namespace": text("The namespace."), "path": text("The entry's path.") }),
                &["namespace", "path"],
            ),
            tool(
                "store_write",
                Some("store.write"),
                "Store text in the semantic store, replacing the entry if it exists.",
                json!({ "namespace": text("The namespace."), "path": text("The entry's path."),
                        "text": text("The content.") }),
                &["namespace", "path", "text"],
            ),
            tool(
                "task_result",
                Some("agents.run"),
                "Result of a task given to an agent earlier that was still working.",
                json!({ "task": text("The task id."),
                        "wait_s": { "type": "integer",
                                    "description": "Seconds to wait for it to finish (at most 50)." } }),
                &["task"],
            ),
        ];
        for service in self.services.list() {
            let description = match service.description.as_str() {
                "" => format!("Give a task to the agent '{}' and get its result.", service.name),
                described => format!("Give a task to the agent '{}'. {described}", service.name),
            };
            tools.push(tool(
                &format!("agent_{}", service.name),
                Some("agents.run"),
                &description,
                json!({ "task": text("What the agent should do, in plain words.") }),
                &["task"],
            ));
        }
        tools
    }

    /// One request under `/v1/store` as the operator; the scope was checked.
    async fn store(&self, method: &str, target: &str, body: &[u8]) -> Result<String, String> {
        let reply = self.store.handle(None, method, target, body, TaskPriority::NpuInfer).await;
        let text = String::from_utf8_lossy(&reply.body).into_owned();
        if reply.status < 300 {
            return Ok(text);
        }
        let parsed = serde_json::from_str::<Value>(&text).unwrap_or_default();
        Err(parsed["error"].as_str().map(str::to_owned).unwrap_or(text))
    }

    async fn run_tool(&self, name: &str, args: &Value) -> Result<String, String> {
        let text = |key: &str| args[key].as_str().ok_or(format!("'{key}' must be a string"));
        let entry = || -> Result<String, String> {
            Ok(format!("/entries/{}/{}", escape(text("namespace")?), escape(text("path")?)))
        };
        match name {
            "status" => Ok(format!("{:#}", (self.status)())),
            "store_search" => {
                let mut body = json!({ "query": text("query")? });
                for key in ["namespaces", "limit"] {
                    if !args[key].is_null() {
                        body[key] = args[key].clone();
                    }
                }
                self.store("POST", "/search", body.to_string().as_bytes()).await
            }
            "store_list" => {
                let prefix = args["prefix"].as_str().unwrap_or("");
                let target = format!(
                    "/entries/{}?limit=200&prefix={}",
                    escape(text("namespace")?),
                    escape(prefix)
                );
                self.store("GET", &target, b"").await
            }
            "store_read" => self.store("GET", &entry()?, b"").await,
            "store_write" => self.store("PUT", &entry()?, text("text")?.as_bytes()).await,
            "task_result" => {
                let wait = Duration::from_secs(args["wait_s"].as_u64().unwrap_or(0));
                match self.services.wait(text("task")?, wait.min(TOOL_WAIT)).await {
                    Some(task) => task_text(task),
                    None => Err("no such task".into()),
                }
            }
            _ => {
                let service = name.strip_prefix("agent_").unwrap_or_default();
                let task = self
                    .services
                    .submit(service, text("task")?, self.origin("mcp"))
                    .map_err(describe)?;
                let task = self.services.wait(&task.id, TOOL_WAIT).await.unwrap_or(task);
                task_text(task)
            }
        }
    }

    async fn call_tool(&self, id: &Value, params: &Value) -> Value {
        let name = params["name"].as_str().unwrap_or("");
        let Some(tool) = self.tools().into_iter().find(|tool| tool.name == name) else {
            return rpc_error(id, INVALID_PARAMS, format!("unknown tool '{name}'"));
        };
        if let Some(scope) = tool.scope.filter(|scope| !self.allows(scope)) {
            let data = json!({ "peer": self.label(), "request": format!("mcp tool {name}"),
                               "reason": format!("needs scope {scope}") });
            self.bus.emit("peer.denied", None, data);
            return rpc_error(id, INVALID_PARAMS, format!("this token lacks the scope '{scope}'"));
        }
        let began = Instant::now();
        let outcome = self.run_tool(name, &params["arguments"]).await;
        self.bus.emit(
            "mcp.call",
            None,
            json!({ "peer": self.label(), "tool": name, "ok": outcome.is_ok(),
                    "ms": began.elapsed().as_millis() as u64 }),
        );
        let (text, failed) = match outcome {
            Ok(text) => (text, false),
            Err(text) => (text, true),
        };
        rpc_result(id, json!({ "content": [{ "type": "text", "text": text }], "isError": failed }))
    }

    /// Answer an MCP message; `None` for a notification, which gets none.
    pub async fn mcp(&self, body: &[u8]) -> Option<Value> {
        let (id, method, params) = match parse(body) {
            Ok(message) => message,
            Err(reply) => return Some(reply),
        };
        let id = id?;
        Some(match method.as_str() {
            "initialize" => {
                let asked = params["protocolVersion"].as_str().unwrap_or("");
                let version =
                    MCP_VERSIONS.iter().find(|v| **v == asked).unwrap_or(&MCP_VERSIONS[0]);
                rpc_result(
                    &id,
                    json!({
                        "protocolVersion": version,
                        "capabilities": { "tools": {} },
                        "serverInfo": { "name": "aetheros", "version": env!("CARGO_PKG_VERSION") },
                        "instructions": "An AetherOS machine. Tools named agent_* give a task \
                            to an agent that runs sandboxed on the machine; store_* tools use \
                            its semantic store.",
                    }),
                )
            }
            "ping" => rpc_result(&id, json!({})),
            "tools/list" => {
                let visible = self
                    .tools()
                    .into_iter()
                    .filter(|tool| tool.scope.is_none_or(|scope| self.allows(scope)));
                let listed: Vec<Value> = visible
                    .map(|tool| {
                        json!({ "name": tool.name, "description": tool.description,
                                "inputSchema": tool.schema })
                    })
                    .collect();
                rpc_result(&id, json!({ "tools": listed }))
            }
            "tools/call" => self.call_tool(&id, &params).await,
            _ => rpc_error(&id, METHOD_NOT_FOUND, format!("method '{method}' is not supported")),
        })
    }

    // --- A2A ----------------------------------------------------------

    /// The agent card of a service. `base` is this machine's address as the
    /// peer reached it, e.g. `https://host:8443`.
    pub fn card(&self, service: &str, base: &str) -> Option<Value> {
        let info = self.services.get(service)?;
        Some(json!({
            "protocolVersion": "0.3.0",
            "name": info.name,
            "description": info.description,
            "url": format!("{base}/a2a/{}", info.name),
            "preferredTransport": "JSONRPC",
            "version": env!("CARGO_PKG_VERSION"),
            "capabilities": { "streaming": false, "pushNotifications": false },
            "defaultInputModes": ["text/plain"],
            "defaultOutputModes": ["text/plain"],
            "skills": [{ "id": info.name, "name": info.name,
                         "description": info.description, "tags": [] }],
            "securitySchemes": { "bearer": { "type": "http", "scheme": "bearer" } },
            "security": [{ "bearer": [] }],
        }))
    }

    pub fn cards(&self, base: &str) -> Vec<Value> {
        let services = self.services.list();
        services.iter().filter_map(|service| self.card(&service.name, base)).collect()
    }

    /// Answer an A2A message for a service; `None` for a notification.
    pub async fn a2a(&self, service: &str, body: &[u8]) -> Option<Value> {
        let (id, method, params) = match parse(body) {
            Ok(message) => message,
            Err(reply) => return Some(reply),
        };
        let id = id?;
        let own_task = |params: &Value| {
            let task = self.services.task(params["id"].as_str().unwrap_or(""));
            task.filter(|task| task.service == service)
                .ok_or_else(|| rpc_error(&id, TASK_NOT_FOUND, "no such task"))
        };
        let reply = match method.as_str() {
            "message/send" => {
                let message = &params["message"];
                if !message["taskId"].is_null() {
                    let reason = "a task takes one message; send a new one without taskId";
                    return Some(rpc_error(&id, UNSUPPORTED_OPERATION, reason));
                }
                let parts = message["parts"].as_array().map(Vec::as_slice).unwrap_or_default();
                let texts: Vec<&str> =
                    parts.iter().filter_map(|part| part["text"].as_str()).collect();
                if texts.is_empty() {
                    return Some(rpc_error(&id, INVALID_PARAMS, "the message has no text part"));
                }
                match self.services.submit(service, &texts.join("\n"), self.origin("a2a")) {
                    Ok(task) => {
                        let blocking = params["configuration"]["blocking"] == true;
                        let wait = if blocking { A2A_WAIT } else { Duration::ZERO };
                        Ok(self.services.wait(&task.id, wait).await.unwrap_or(task))
                    }
                    Err(ServiceError::NotFound) => {
                        Err(rpc_error(&id, METHOD_NOT_FOUND, "no such agent"))
                    }
                    Err(error) => Err(rpc_error(&id, INVALID_PARAMS, describe(error))),
                }
            }
            "tasks/get" => own_task(&params),
            "tasks/cancel" => own_task(&params).and_then(|task| match task.finished() {
                true => Err(rpc_error(&id, TASK_NOT_CANCELABLE, "the task has already ended")),
                false => Ok(self.services.cancel(&task.id).unwrap_or(task)),
            }),
            _ => {
                Err(rpc_error(&id, METHOD_NOT_FOUND, format!("method '{method}' is not supported")))
            }
        };
        Some(match reply {
            Ok(task) => rpc_result(&id, a2a_task(&task)),
            Err(error) => error,
        })
    }
}

/// A task in A2A form.
fn a2a_task(task: &Task) -> Value {
    let text = |text: &str| json!([{ "kind": "text", "text": text }]);
    let mut status = json!({
        "state": task.state,
        "timestamp": iso_time(task.finished_ms.unwrap_or(task.created_ms)),
    });
    let mut artifacts = json!([]);
    match task.state {
        "completed" => {
            artifacts = json!([{ "artifactId": "result", "name": "result",
                                 "parts": text(&task.output) }]);
        }
        "failed" => {
            status["message"] = json!({ "kind": "message", "role": "agent",
                "messageId": format!("{}-error", task.id), "parts": text(&task.output) });
        }
        _ => {}
    }
    json!({ "kind": "task", "id": task.id, "contextId": task.id,
            "status": status, "artifacts": artifacts })
}

#[cfg(test)]
mod tests;
