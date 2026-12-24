use std::sync::atomic::{AtomicBool, AtomicUsize};

use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;

use super::*;
use crate::infer::tests::{rig, Rig};

/// Stands in for another system: an MCP server at `/mcp` and an A2A agent
/// with its card under `/agent` and JSON-RPC at `/agent` and `/rpc`.
#[derive(Default)]
struct Remote {
    /// Answer MCP requests as an event stream instead of plain JSON.
    stream: AtomicBool,
    sessions: Mutex<Vec<String>>,
    initialized: AtomicUsize,
    /// (method, authorization, session id, protocol version) of each MCP request.
    seen: Mutex<Vec<(String, String, String, String)>>,
    /// Where the agent card says the endpoint is.
    card_url: Mutex<String>,
    /// Path of each A2A request and its authorization.
    a2a_seen: Mutex<Vec<(String, String)>>,
    polls: AtomicUsize,
}

fn header_of(headers: &HeaderMap, name: &str) -> String {
    headers.get(name).and_then(|v| v.to_str().ok()).unwrap_or("").to_owned()
}

async fn remote_mcp(
    State(remote): State<Arc<Remote>>,
    headers: HeaderMap,
    body: String,
) -> Response {
    let message: Value = serde_json::from_str(&body).unwrap();
    let method = message["method"].as_str().unwrap().to_owned();
    assert!(
        header_of(&headers, "accept").contains("text/event-stream"),
        "clients must accept both"
    );
    let session = header_of(&headers, "mcp-session-id");
    remote.seen.lock().unwrap().push((
        method.clone(),
        header_of(&headers, "authorization"),
        session.clone(),
        header_of(&headers, "mcp-protocol-version"),
    ));
    let id = message["id"].clone();
    let params = &message["params"];
    let result = match method.as_str() {
        "initialize" => {
            assert_eq!(params["protocolVersion"], MCP_VERSION);
            let n = remote.initialized.fetch_add(1, Ordering::SeqCst) + 1;
            let session = format!("session-{n}");
            remote.sessions.lock().unwrap().push(session.clone());
            let result = json!({ "protocolVersion": "2025-06-18", "capabilities": { "tools": {} },
                                 "serverInfo": { "name": "remote", "version": "1" } });
            let reply = json!({ "jsonrpc": "2.0", "id": id, "result": result });
            return ([("mcp-session-id", session)], axum::Json(reply)).into_response();
        }
        "notifications/initialized" => return StatusCode::ACCEPTED.into_response(),
        _ if header_of(&headers, "authorization") == "Bearer wrong" => {
            let refusal = axum::Json(json!({ "error": "that key is not valid" }));
            return (StatusCode::UNAUTHORIZED, refusal).into_response();
        }
        _ if !remote.sessions.lock().unwrap().contains(&session) => {
            return StatusCode::NOT_FOUND.into_response()
        }
        "tools/list" if params["cursor"].is_null() => json!({
            "tools": [
                { "name": "echo", "description": "Says it back.",
                  "inputSchema": { "type": "object", "properties": { "text": { "type": "string" } },
                                   "required": ["text"] } },
                { "name": "weird.name/x" },
            ],
            "nextCursor": "page-2",
        }),
        "tools/list" => {
            assert_eq!(params["cursor"], "page-2");
            json!({ "tools": [{ "name": "fail", "description": "Always fails." }] })
        }
        "tools/call" => match params["name"].as_str().unwrap() {
            "echo" => {
                json!({ "content": [{ "type": "text", "text": format!("echo: {}", params["arguments"]["text"].as_str().unwrap_or("?")) }] })
            }
            "fail" => json!({ "content": [{ "type": "text", "text": "nope" }], "isError": true }),
            "picture" => {
                json!({ "content": [{ "type": "text", "text": "here:" }, { "type": "image", "data": "", "mimeType": "image/png" }] })
            }
            "structured" => json!({ "content": [], "structuredContent": { "n": 3 } }),
            other => {
                let error = json!({ "code": -32602, "message": format!("unknown tool '{other}'") });
                return axum::Json(json!({ "jsonrpc": "2.0", "id": id, "error": error }))
                    .into_response();
            }
        },
        other => panic!("unexpected method {other}"),
    };
    let reply = json!({ "jsonrpc": "2.0", "id": id, "result": result });
    if remote.stream.load(Ordering::SeqCst) {
        // A notification first, then the reply split over two data lines.
        let progress =
            json!({ "jsonrpc": "2.0", "method": "notifications/progress", "params": {} });
        let text = reply.to_string();
        let (first, second) = text.split_at(text.find(',').unwrap() + 1);
        let stream =
            format!(": hello\r\n\r\nevent: message\r\ndata: {progress}\r\n\r\nevent: message\r\ndata: {first}\r\ndata: {second}\r\n\r\n");
        return ([("content-type", "text/event-stream")], stream).into_response();
    }
    axum::Json(reply).into_response()
}

async fn remote_card(State(remote): State<Arc<Remote>>, headers: HeaderMap) -> Response {
    let seen = ("card".to_owned(), header_of(&headers, "authorization"));
    remote.a2a_seen.lock().unwrap().push(seen);
    axum::Json(json!({
        "name": "planner",
        "description": "Plans things.",
        "url": *remote.card_url.lock().unwrap(),
        "protocolVersion": "0.3.0",
    }))
    .into_response()
}

async fn remote_a2a(
    State(remote): State<Arc<Remote>>,
    uri: axum::http::Uri,
    headers: HeaderMap,
    body: String,
) -> Response {
    let message: Value = serde_json::from_str(&body).unwrap();
    let seen = (uri.path().to_owned(), header_of(&headers, "authorization"));
    remote.a2a_seen.lock().unwrap().push(seen);
    let params = &message["params"];
    let task = |state: &str, extra: Value| {
        let mut task = json!({ "kind": "task", "id": "t-1", "contextId": "c-1",
                               "status": { "state": state } });
        for (key, value) in extra.as_object().unwrap() {
            task[key] = value.clone();
        }
        task
    };
    let text = |text: &str| json!([{ "kind": "text", "text": text }]);
    let result = match message["method"].as_str().unwrap() {
        "message/send" => {
            assert_eq!(params["message"]["role"], "user");
            assert_eq!(params["configuration"]["blocking"], true);
            let asked = params["message"]["parts"][0]["text"].as_str().unwrap();
            match asked {
                "quick" => json!({ "kind": "message", "role": "agent", "messageId": "m",
                                   "parts": text("a quick answer") }),
                "fail" => {
                    let mut failed = task("failed", json!({}));
                    failed["status"]["message"] =
                        json!({ "role": "agent", "parts": text("cannot plan that") });
                    failed
                }
                "ask back" => task("input-required", json!({})),
                _ => task("working", json!({})),
            }
        }
        "tasks/get" => {
            assert_eq!(params["id"], "t-1");
            match remote.polls.fetch_add(1, Ordering::SeqCst) {
                0 => task("working", json!({})),
                _ => task(
                    "completed",
                    json!({ "artifacts": [
                    { "artifactId": "a", "parts": text("step one") },
                    { "artifactId": "b", "parts": text("step two") }] }),
                ),
            }
        }
        other => panic!("unexpected method {other}"),
    };
    axum::Json(json!({ "jsonrpc": "2.0", "id": message["id"], "result": result })).into_response()
}

async fn start_remote() -> (Arc<Remote>, String) {
    let remote = Arc::new(Remote::default());
    let app = Router::new()
        .route("/mcp", post(remote_mcp))
        .route("/agent/.well-known/agent-card.json", get(remote_card))
        .route("/agent", post(remote_a2a))
        .route("/rpc", post(remote_a2a))
        .with_state(remote.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (remote, url)
}

fn peers(rig: &Rig) -> Arc<Peers> {
    Peers::load(rig.dir.join("etc/peers.toml"), rig.infer.clone(), rig.bus.clone()).unwrap()
}

fn spec(kind: Kind, url: &str, secret: Option<&str>) -> PeerSpec {
    PeerSpec { kind, url: url.to_owned(), secret: secret.map(str::to_owned) }
}

fn events(rig: &Rig, kind: &str) -> Vec<Arc<crate::events::Event>> {
    rig.bus.since(0, 1000).into_iter().filter(|e| e.kind == kind).collect()
}

#[test]
fn helpers() {
    assert!(valid_peer_name("files") && valid_peer_name("a-2"));
    for bad in ["", "Files", "2a", "a_b", "-a", &"a".repeat(25)] {
        assert!(!valid_peer_name(bad), "{bad}");
    }
    assert_eq!(function_name("files", "read_file"), "files__read_file");
    assert_eq!(function_name("files", "weird.name/x y"), "files__weird_name_x_y");
    assert!(same_origin("https://a.example/x", "https://a.example/y/z"));
    assert!(!same_origin("https://a.example/x", "http://a.example/x"));
    assert!(!same_origin("https://a.example/x", "https://b.example/x"));
    assert!(!same_origin("https://a.example/x", "https://a.example:8443/x"));
    assert!(!same_origin("/relative", "/relative"));

    let reply = json!({ "jsonrpc": "2.0", "id": 4, "result": { "ok": true } });
    let other = json!({ "jsonrpc": "2.0", "id": 9, "result": {} });
    let note = json!({ "jsonrpc": "2.0", "method": "notifications/message" });
    let stream = format!("data: {note}\n\ndata: {other}\n\nid: 1\ndata:{reply}\n\n");
    assert_eq!(sse_reply(stream.as_bytes(), 4), Some(reply.clone()));
    assert_eq!(sse_reply(stream.as_bytes(), 5), None);
    // An event still arriving is not read yet.
    let partial = format!("data: {reply}\n");
    assert_eq!(sse_reply(partial.as_bytes(), 4), None);
    assert_eq!(sse_reply(b"", 4), None);
    assert_eq!(parts_text(&json!([{ "text": "a" }, { "file": {} }, { "text": "b" }])), "a\nb");
    assert_eq!(parts_text(&Value::Null), "");
}

#[tokio::test]
async fn peers_are_registered_checked_and_persisted() {
    let rig = rig("peers-registry", "");
    let peers = peers(&rig);
    assert!(peers.list().is_empty());
    for (name, url, secret) in [
        ("Bad", "https://x.example/mcp", None),
        ("ok", "ftp://x.example/mcp", None),
        ("ok", "/mcp", None),
        ("ok", "not a url", None),
        ("ok", "https://x.example/mcp", Some("../etc")),
    ] {
        assert!(peers.set(name, spec(Kind::Mcp, url, secret)).is_err(), "{name} {url}");
    }
    peers.set("files", spec(Kind::Mcp, "https://x.example/mcp", Some("files-key"))).unwrap();
    peers.set("planner", spec(Kind::A2a, "http://10.0.0.5:9000/agent", None)).unwrap();
    peers.set("files", spec(Kind::Mcp, "https://y.example/mcp", None)).unwrap();

    let path = rig.dir.join("etc/peers.toml");
    use std::os::unix::fs::PermissionsExt;
    assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
    let reloaded = Peers::load(path.clone(), rig.infer.clone(), rig.bus.clone()).unwrap();
    assert_eq!(reloaded.list(), peers.list());
    assert_eq!(reloaded.list()["files"], spec(Kind::Mcp, "https://y.example/mcp", None));
    assert_eq!(reloaded.list()["planner"].kind, Kind::A2a);

    assert_eq!(reloaded.remove("files"), Ok(true));
    assert_eq!(reloaded.remove("files"), Ok(false));
    assert_eq!(
        Peers::load(path.clone(), rig.infer.clone(), rig.bus.clone()).unwrap().list().len(),
        1
    );
    assert_eq!(events(&rig, "peer.added").len(), 3);
    assert_eq!(events(&rig, "peer.removed").len(), 1);

    std::fs::write(&path, "[peers.x]\nkind = \"smtp\"\nurl = \"x\"\n").unwrap();
    assert!(Peers::load(path, rig.infer.clone(), rig.bus.clone()).is_err());
    assert!(peers.tools("nobody").await.unwrap_err().contains("no peer named"));
}

#[tokio::test]
async fn mcp_peer_tools_are_listed_and_called() {
    let (remote, url) = start_remote().await;
    let rig = rig("peers-mcp", "");
    rig.infer.set_secret("files-key", "s3cret").unwrap();
    let peers = peers(&rig);
    peers.set("files", spec(Kind::Mcp, &format!("{url}/mcp"), Some("files-key"))).unwrap();

    let tools = peers.tools("files").await.unwrap();
    let names: Vec<&str> = tools.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(names, ["echo", "weird.name/x", "fail"], "both pages");
    assert_eq!(tools[0].description, "Says it back.");
    assert_eq!(tools[0].parameters["required"], json!(["text"]));
    assert_eq!(tools[1].parameters, json!({ "type": "object", "properties": {} }));

    let call = |tool: &'static str, arguments: Value| {
        let peers = peers.clone();
        async move { peers.call("files", tool, &arguments, Some("worker")).await }
    };
    assert_eq!(call("echo", json!({ "text": "hi" })).await, Ok(("echo: hi".into(), false)));
    assert_eq!(call("fail", json!({})).await, Ok(("nope".into(), true)));
    assert_eq!(call("picture", Value::Null).await, Ok(("here:\n[image]".into(), false)));
    assert_eq!(call("structured", json!({})).await, Ok(("{\"n\":3}".into(), false)));
    assert_eq!(call("missing", json!({})).await, Err("unknown tool 'missing'".into()));

    // One session for all of it; every request carries the key, and after
    // the handshake the session and the agreed protocol version.
    assert_eq!(remote.initialized.load(Ordering::SeqCst), 1);
    let seen = remote.seen.lock().unwrap().clone();
    assert_eq!(seen[0], ("initialize".into(), "Bearer s3cret".into(), "".into(), "".into()));
    assert_eq!(seen[1].0, "notifications/initialized");
    for request in &seen[1..] {
        assert_eq!(
            (request.1.as_str(), request.2.as_str(), request.3.as_str()),
            ("Bearer s3cret", "session-1", "2025-06-18"),
            "{request:?}"
        );
    }

    // The server forgets the session: the client starts another and repeats the call.
    remote.sessions.lock().unwrap().clear();
    assert_eq!(call("echo", json!({ "text": "again" })).await, Ok(("echo: again".into(), false)));
    assert_eq!(remote.initialized.load(Ordering::SeqCst), 2);

    // Answers as an event stream are read the same way.
    remote.stream.store(true, Ordering::SeqCst);
    assert_eq!(
        call("echo", json!({ "text": "streamed" })).await,
        Ok(("echo: streamed".into(), false))
    );
    assert_eq!(peers.tools("files").await.unwrap().len(), 3);

    // A refusal by the peer is passed on with its status and reason.
    rig.infer.set_secret("files-key", "wrong").unwrap();
    assert_eq!(
        call("echo", json!({ "text": "x" })).await,
        Err("the peer answered 401 Unauthorized: that key is not valid".into())
    );

    let calls = events(&rig, "peer.call");
    assert_eq!(calls.len(), 8);
    assert_eq!(calls[0].agent.as_deref(), Some("worker"));
    assert_eq!(
        (&calls[0].data["peer"], &calls[0].data["tool"], &calls[0].data["ok"]),
        (&json!("files"), &json!("echo"), &json!(true))
    );
    assert_eq!(calls[1].data["ok"], false);
    assert_eq!(calls[4].data["error"], "unknown tool 'missing'");
    assert!(!format!("{:?}", calls).contains("s3cret"));
}

#[tokio::test]
async fn a2a_peer_is_one_tool() {
    let (remote, url) = start_remote().await;
    let rig = rig("peers-a2a", "");
    rig.infer.set_secret("planner-key", "k3y").unwrap();
    let peers = peers(&rig);
    // The card points at another host: not followed, the registered URL is used.
    *remote.card_url.lock().unwrap() = "http://elsewhere.example/rpc".into();
    peers.set("planner", spec(Kind::A2a, &format!("{url}/agent/"), Some("planner-key"))).unwrap();

    let tools = peers.tools("planner").await.unwrap();
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0].name, "ask");
    assert_eq!(
        tools[0].description,
        "Give a task to the agent 'planner' and get its answer. Plans things."
    );
    assert_eq!(tools[0].parameters["required"], json!(["message"]));

    let ask = |message: &'static str| {
        let peers = peers.clone();
        async move { peers.call("planner", "ask", &json!({ "message": message }), None).await }
    };
    assert_eq!(ask("quick").await, Ok(("a quick answer".into(), false)));
    // A task still working is polled until it ends; its artifacts are the answer.
    assert_eq!(ask("plan the week").await, Ok(("step one\nstep two".into(), false)));
    assert_eq!(remote.polls.load(Ordering::SeqCst), 2);
    assert_eq!(ask("fail").await, Ok(("the peer's task is failed: cannot plan that".into(), true)));
    assert_eq!(ask("ask back").await, Ok(("the peer's task is input-required".into(), true)));
    assert_eq!(
        peers.call("planner", "ask", &json!({}), None).await,
        Ok(("'message' must be a string".into(), true))
    );
    assert!(peers.call("planner", "other", &json!({}), None).await.is_err());

    let seen = remote.a2a_seen.lock().unwrap().clone();
    assert_eq!(seen[0], ("card".into(), "Bearer k3y".into()), "the card is read once");
    assert_eq!(seen.iter().filter(|s| s.0 == "card").count(), 1);
    assert!(
        seen[1..].iter().all(|s| s == &("/agent".to_owned(), "Bearer k3y".to_owned())),
        "{seen:?}"
    );

    // A card naming an endpoint on the same host is followed.
    *remote.card_url.lock().unwrap() = format!("{url}/rpc");
    peers.set("planner", spec(Kind::A2a, &format!("{url}/agent"), None)).unwrap();
    assert_eq!(ask("quick").await, Ok(("a quick answer".into(), false)));
    assert_eq!(
        remote.a2a_seen.lock().unwrap().last().unwrap(),
        &("/rpc".to_owned(), String::new())
    );
}

#[tokio::test]
async fn agents_get_the_tools_of_their_peers() {
    let (_remote, url) = start_remote().await;
    let rig = rig("peers-agent", "");
    let peers = peers(&rig);
    peers.set("files", spec(Kind::Mcp, &format!("{url}/mcp"), None)).unwrap();
    peers.set("planner", spec(Kind::A2a, &format!("{url}/agent"), None)).unwrap();
    peers.set("down", spec(Kind::Mcp, "http://127.0.0.1:1/mcp", None)).unwrap();
    peers.set("nokey", spec(Kind::Mcp, &format!("{url}/mcp"), Some("absent"))).unwrap();

    let allow: Vec<String> =
        ["files", "planner", "down", "nokey", "unknown"].map(String::from).into();
    let offered = peers.agent_tools(&allow).await;
    let names: Vec<&str> =
        offered["tools"].as_array().unwrap().iter().map(|t| t["name"].as_str().unwrap()).collect();
    assert_eq!(names, ["files__echo", "files__weird_name_x", "files__fail", "planner__ask"]);
    assert_eq!(
        offered["tools"][1]["tool"], "weird.name/x",
        "the peer's own name is kept for the call"
    );
    assert_eq!(offered["tools"][3]["peer"], "planner");
    assert_eq!(offered["tools"][0]["parameters"]["required"], json!(["text"]));
    let errors = offered["errors"].as_array().unwrap();
    assert_eq!(errors.len(), 3, "{errors:?}");
    assert!(errors[0]["error"].as_str().unwrap().contains("cannot reach the peer"), "{errors:?}");
    assert_eq!(errors[1], json!({ "peer": "nokey", "error": "no key stored for 'absent'" }));
    assert_eq!(errors[2], json!({ "peer": "unknown", "error": "no peer named 'unknown'" }));
    assert_eq!(peers.agent_tools(&[]).await, json!({ "tools": [], "errors": [] }));
}
