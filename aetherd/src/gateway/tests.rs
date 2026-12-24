use super::*;
use crate::infer::tests::{rig, start_fake, Rig};
use crate::services::tests::{manifest, services, FakeRunner};

struct Bench {
    services: Arc<Services>,
    runner: Arc<FakeRunner>,
    store: Arc<Store>,
    rig: Rig,
    /// The services report on a bus of their own here.
    service_bus: Arc<EventBus>,
    dir: std::path::PathBuf,
}

impl Drop for Bench {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// Services `echo` and `slow` with a stand-in runner, and a store with an
/// embedding model.
async fn bench(tag: &'static str) -> Bench {
    let (_fake, url) = start_fake("a").await;
    let config = format!(
        "[providers.p]\nkind = \"openai\"\nbase_url = \"{url}\"\n\
         [models.e]\nprovider = \"p\"\nname = \"embedder\"\n[aliases]\nembed = [\"e\"]\n"
    );
    let rig = rig(tag, &config);
    let store = Store::open(&rig.dir.join("store.db"), rig.infer.clone(), rig.bus.clone()).unwrap();
    let (services, runner, service_bus, dir) = services(tag);
    services.install(&manifest("echo")).unwrap();
    services
        .install(&manifest("slow").replace("description = \"Does slow things.\"\n", ""))
        .unwrap();
    Bench { services, runner, store, rig, service_bus, dir }
}

fn peer(scopes: &[&str]) -> Peer {
    Peer {
        label: "laptop".into(),
        scopes: scopes.iter().map(|s| s.to_string()).collect(),
        rate_per_min: 0,
    }
}

fn status() -> Value {
    json!({ "version": "test", "agents": { "running": 0 } })
}

impl Bench {
    fn gateway<'a>(&'a self, peer: Option<&'a Peer>) -> Gateway<'a> {
        Gateway {
            services: &self.services,
            store: &self.store,
            bus: &self.rig.bus,
            peer,
            status: &status,
        }
    }

    async fn mcp(&self, peer: Option<&Peer>, method: &str, params: Value) -> Value {
        let request = json!({ "jsonrpc": "2.0", "id": 7, "method": method, "params": params });
        let reply = self.gateway(peer).mcp(request.to_string().as_bytes()).await.unwrap();
        assert_eq!((&reply["jsonrpc"], &reply["id"]), (&json!("2.0"), &json!(7)));
        reply
    }

    /// Call a tool: its text and whether it reported an error.
    async fn tool(&self, peer: Option<&Peer>, name: &str, arguments: Value) -> (String, bool) {
        let reply =
            self.mcp(peer, "tools/call", json!({ "name": name, "arguments": arguments })).await;
        let result = &reply["result"];
        assert!(result.is_object(), "{reply}");
        (result["content"][0]["text"].as_str().unwrap().to_owned(), result["isError"] == true)
    }

    async fn a2a(&self, peer: Option<&Peer>, service: &str, method: &str, params: Value) -> Value {
        let request = json!({ "jsonrpc": "2.0", "id": "r1", "method": method, "params": params });
        self.gateway(peer).a2a(service, request.to_string().as_bytes()).await.unwrap()
    }

    fn events(&self, kind: &str) -> Vec<Value> {
        let mut events = self.rig.bus.since(0, 1000);
        events.extend(self.service_bus.since(0, 1000));
        events.iter().filter(|e| e.kind == kind).map(|e| e.data.clone()).collect()
    }
}

fn user_message(text: &str) -> Value {
    json!({ "message": { "kind": "message", "role": "user", "messageId": "m1",
                         "parts": [{ "kind": "text", "text": text }] } })
}

#[test]
fn helpers() {
    assert_eq!(iso_time(0), "1970-01-01T00:00:00.000Z");
    assert_eq!(iso_time(951_782_400_000), "2000-02-29T00:00:00.000Z");
    assert_eq!(iso_time(1_798_075_219_208), "2026-12-24T01:20:19.208Z");
    assert_eq!(iso_time(4_102_444_799_000), "2099-12-31T23:59:59.000Z");
    assert_eq!(escape("dir/a b?.txt"), "dir/a%20b%3F.txt");
    assert_eq!(escape("ü&x=1#"), "%C3%BC%26x%3D1%23");
}

#[tokio::test]
async fn mcp_handshake_and_malformed_messages() {
    let bench = bench("mcp-handshake").await;
    for (asked, answered) in
        [("2025-06-18", "2025-06-18"), ("2025-11-25", "2025-11-25"), ("1999-01-01", "2025-11-25")]
    {
        let params = json!({ "protocolVersion": asked, "capabilities": {},
                             "clientInfo": { "name": "t", "version": "1" } });
        let reply = bench.mcp(None, "initialize", params).await;
        assert_eq!(reply["result"]["protocolVersion"], answered);
        assert!(reply["result"]["capabilities"]["tools"].is_object());
        assert_eq!(reply["result"]["serverInfo"]["name"], "aetheros");
    }
    assert_eq!(bench.mcp(None, "ping", Value::Null).await["result"], json!({}));
    assert_eq!(bench.mcp(None, "resources/list", json!({})).await["error"]["code"], -32601);

    let gateway = bench.gateway(None);
    // Notifications get no reply.
    let note = json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }).to_string();
    assert!(gateway.mcp(note.as_bytes()).await.is_none());
    assert_eq!(gateway.mcp(b"{not json").await.unwrap()["error"]["code"], -32700);
    for bad in [r#"{"id":1,"method":"ping"}"#, r#"{"jsonrpc":"2.0","id":1}"#, r#"[]"#, r#""x""#] {
        let reply = gateway.mcp(bad.as_bytes()).await.unwrap();
        assert_eq!(reply["error"]["code"], -32600, "{bad}");
    }
}

#[tokio::test]
async fn mcp_tools_follow_the_tokens_scopes() {
    let bench = bench("mcp-scopes").await;
    let names = |reply: Value| -> Vec<String> {
        let tools = reply["result"]["tools"].as_array().unwrap().clone();
        tools.iter().map(|t| t["name"].as_str().unwrap().to_owned()).collect()
    };
    let all = bench.mcp(None, "tools/list", json!({})).await;
    for tool in all["result"]["tools"].as_array().unwrap() {
        assert_eq!(tool["inputSchema"]["type"], "object", "{tool}");
        assert!(tool["description"].as_str().is_some_and(|d| !d.is_empty()));
    }
    let echo =
        all["result"]["tools"].as_array().unwrap().iter().find(|t| t["name"] == "agent_echo");
    assert!(echo.unwrap()["description"].as_str().unwrap().contains("Does echo things."));
    assert_eq!(
        names(all),
        [
            "status",
            "store_search",
            "store_list",
            "store_read",
            "store_write",
            "task_result",
            "agent_echo",
            "agent_slow"
        ]
    );
    let reader = peer(&["store.read"]);
    assert_eq!(
        names(bench.mcp(Some(&reader), "tools/list", json!({})).await),
        ["status", "store_search", "store_list", "store_read"]
    );
    let nothing = peer(&["models"]);
    assert_eq!(names(bench.mcp(Some(&nothing), "tools/list", json!({})).await), ["status"]);
    let admin = peer(&["admin"]);
    assert_eq!(names(bench.mcp(Some(&admin), "tools/list", json!({})).await).len(), 8);

    // Calling a tool outside the scopes is refused and recorded; nothing runs.
    for (name, arguments) in [
        ("agent_echo", json!({ "task": "x" })),
        ("store_write", json!({ "namespace": "notes", "path": "a", "text": "x" })),
        ("task_result", json!({ "task": "x" })),
    ] {
        let params = json!({ "name": name, "arguments": arguments });
        let reply = bench.mcp(Some(&reader), "tools/call", params).await;
        assert_eq!(reply["error"]["code"], -32602, "{name}");
        assert!(reply["error"]["message"].as_str().unwrap().contains("scope"));
    }
    assert!(bench.runner.runs.lock().unwrap().is_empty());
    assert_eq!(bench.store.get("notes", "a").unwrap(), None);
    let denied = bench.events("peer.denied");
    assert_eq!(denied.len(), 3);
    assert_eq!(
        denied[0],
        json!({ "peer": "laptop", "request": "mcp tool agent_echo",
                                  "reason": "needs scope agents.run" })
    );
    let unknown = json!({ "name": "agent_nobody", "arguments": { "task": "x" } });
    assert_eq!(bench.mcp(None, "tools/call", unknown).await["error"]["code"], -32602);
    assert!(bench.events("mcp.call").is_empty());

    assert!(!bench.tool(Some(&nothing), "status", json!({})).await.1);
}

#[tokio::test]
async fn mcp_agent_and_store_tools() {
    let bench = bench("mcp-tools").await;
    let peer = peer(&["agents.run", "store.read", "store.write"]);
    let peer = Some(&peer);

    let (text, failed) = bench.tool(peer, "status", json!({})).await;
    assert!(!failed && text.contains("\"version\": \"test\""), "{text}");

    // An agent, by name.
    assert_eq!(
        bench.tool(peer, "agent_echo", json!({ "task": "say hi" })).await,
        ("done: say hi".into(), false)
    );
    assert_eq!(
        bench.tool(peer, "agent_echo", json!({ "task": "fail" })).await,
        ("it broke".into(), true)
    );
    assert_eq!(
        bench.tool(peer, "agent_echo", json!({})).await,
        ("'task' must be a string".into(), true)
    );
    let submitted = bench.events("task.submitted");
    assert_eq!((&submitted[0]["via"], &submitted[0]["peer"]), (&json!("mcp"), &json!("laptop")));

    // The store.
    let entry = json!({ "namespace": "notes", "path": "dir/a b.txt", "text": "the red fox" });
    let (text, failed) = bench.tool(peer, "store_write", entry).await;
    assert!(!failed && text.contains("\"bytes\":11"), "{text}");
    assert_eq!(
        bench.store.get("notes", "dir/a b.txt").unwrap(),
        Some((b"the red fox".to_vec(), true))
    );
    let read = json!({ "namespace": "notes", "path": "dir/a b.txt" });
    assert_eq!(bench.tool(peer, "store_read", read).await, ("the red fox".into(), false));
    let (text, failed) =
        bench.tool(peer, "store_list", json!({ "namespace": "notes", "prefix": "dir/" })).await;
    assert!(!failed && text.contains("dir/a b.txt"), "{text}");
    let (text, _) =
        bench.tool(peer, "store_list", json!({ "namespace": "notes", "prefix": "x" })).await;
    assert!(!text.contains("dir/a b.txt"), "{text}");
    let search = json!({ "query": "the red fox", "namespaces": ["notes"], "limit": 3 });
    let (text, failed) = bench.tool(peer, "store_search", search).await;
    let found: Value = serde_json::from_str(&text).unwrap();
    assert!(!failed && found["results"][0]["path"] == "dir/a b.txt", "{text}");
    // Errors from the store come back as tool errors with its message.
    let missing = json!({ "namespace": "notes", "path": "nope" });
    assert_eq!(
        bench.tool(peer, "store_read", missing).await,
        ("no entry 'notes/nope'".into(), true)
    );
    let (text, failed) =
        bench.tool(peer, "store_read", json!({ "namespace": "Bad", "path": "a" })).await;
    assert!(failed && text.contains("namespace"), "{text}");
    assert!(bench.tool(peer, "store_search", json!({})).await.1);

    let calls = bench.events("mcp.call");
    assert_eq!(calls.len(), 12, "one event for each call above");
    assert_eq!(
        (&calls[1]["tool"], &calls[1]["ok"], &calls[1]["peer"]),
        (&json!("agent_echo"), &json!(true), &json!("laptop"))
    );
    assert_eq!(calls[2]["ok"], false);
}

#[tokio::test]
async fn mcp_long_tasks_are_collected_later() {
    let bench = bench("mcp-long").await;
    // A task still running when the tool call returns is named in its reply.
    let task =
        bench.services.submit("slow", "sleep 300", Origin { via: "mcp", peer: None }).unwrap();
    let text = task_text(task.clone()).unwrap();
    assert_eq!(text.split('"').nth(1), Some(task.id.as_str()), "{text}");
    let (text, failed) = bench.tool(None, "task_result", json!({ "task": task.id })).await;
    assert!(!failed && text.starts_with("Still working."), "{text}");
    let waited = json!({ "task": task.id, "wait_s": 20 });
    assert_eq!(bench.tool(None, "task_result", waited).await, ("done: sleep 300".into(), false));
    assert_eq!(
        bench.tool(None, "task_result", json!({ "task": "nope" })).await,
        ("no such task".into(), true)
    );
    let canceled = bench.services.submit("slow", "sleep 60000", Origin { via: "mcp", peer: None });
    let canceled = bench.services.cancel(&canceled.unwrap().id).unwrap();
    assert_eq!(task_text(canceled), Err("the task was canceled".into()));
}

#[tokio::test]
async fn a2a_cards() {
    let bench = bench("a2a-cards").await;
    let gateway = bench.gateway(None);
    let card = gateway.card("echo", "https://box:8443").unwrap();
    assert_eq!(card["name"], "echo");
    assert_eq!(card["description"], "Does echo things.");
    assert_eq!(card["url"], "https://box:8443/a2a/echo");
    assert_eq!(card["protocolVersion"], "0.3.0");
    assert_eq!(card["preferredTransport"], "JSONRPC");
    assert_eq!(card["capabilities"]["streaming"], false);
    assert_eq!(card["skills"][0]["id"], "echo");
    assert_eq!(card["securitySchemes"]["bearer"]["scheme"], "bearer");
    assert!(gateway.card("nobody", "https://box:8443").is_none());
    let cards = gateway.cards("https://box:8443");
    assert_eq!(cards.len(), 2);
    assert_eq!(cards[1]["url"], "https://box:8443/a2a/slow");
}

#[tokio::test]
async fn a2a_task_round_trip() {
    let bench = bench("a2a-task").await;
    let peer = peer(&["agents.run"]);
    let peer = Some(&peer);

    // Blocking: the reply carries the finished task.
    let mut params = user_message("say hi");
    params["configuration"] = json!({ "blocking": true });
    let reply = bench.a2a(peer, "echo", "message/send", params.clone()).await;
    assert_eq!((&reply["jsonrpc"], &reply["id"]), (&json!("2.0"), &json!("r1")));
    let task = &reply["result"];
    assert_eq!((&task["kind"], &task["status"]["state"]), (&json!("task"), &json!("completed")));
    assert_eq!(task["artifacts"][0]["parts"][0], json!({ "kind": "text", "text": "done: say hi" }));
    assert_eq!(task["contextId"], task["id"]);
    assert!(task["status"]["timestamp"].as_str().unwrap().ends_with('Z'));
    let submitted = bench.events("task.submitted");
    assert_eq!((&submitted[0]["via"], &submitted[0]["peer"]), (&json!("a2a"), &json!("laptop")));

    // Not blocking: the task is returned at once and polled.
    let reply = bench.a2a(peer, "slow", "message/send", user_message("sleep 40")).await;
    let id = reply["result"]["id"].as_str().unwrap().to_owned();
    assert!(matches!(reply["result"]["status"]["state"].as_str(), Some("submitted" | "working")));
    assert_eq!(reply["result"]["artifacts"], json!([]));
    let state = loop {
        let reply = bench.a2a(peer, "slow", "tasks/get", json!({ "id": id })).await;
        let state = reply["result"]["status"]["state"].as_str().unwrap().to_owned();
        if state != "submitted" && state != "working" {
            break reply["result"].clone();
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    };
    assert_eq!(state["artifacts"][0]["parts"][0]["text"], "done: sleep 40");
    // A task is reachable only through its own agent.
    assert_eq!(
        bench.a2a(peer, "echo", "tasks/get", json!({ "id": id })).await["error"]["code"],
        -32001
    );
    assert_eq!(
        bench.a2a(peer, "slow", "tasks/get", json!({ "id": "x" })).await["error"]["code"],
        -32001
    );

    // Several text parts make one task text; a failure carries its reason.
    let mut params = user_message("ignored");
    params["message"]["parts"] = json!([{ "kind": "text", "text": "fail" }]);
    params["configuration"] = json!({ "blocking": true });
    let failed = bench.a2a(peer, "echo", "message/send", params).await;
    assert_eq!(failed["result"]["status"]["state"], "failed");
    assert_eq!(failed["result"]["status"]["message"]["parts"][0]["text"], "it broke");
    assert_eq!(failed["result"]["status"]["message"]["role"], "agent");
    let mut params = user_message("first");
    params["message"]["parts"]
        .as_array_mut()
        .unwrap()
        .push(json!({ "kind": "text", "text": "second" }));
    params["message"]["parts"].as_array_mut().unwrap().push(json!({ "kind": "file", "file": {} }));
    params["configuration"] = json!({ "blocking": true });
    let joined = bench.a2a(peer, "echo", "message/send", params).await;
    assert_eq!(joined["result"]["artifacts"][0]["parts"][0]["text"], "done: first\nsecond");
}

#[tokio::test]
async fn a2a_cancel_and_refusals() {
    let bench = bench("a2a-cancel").await;
    let reply = bench.a2a(None, "slow", "message/send", user_message("sleep 60000")).await;
    let id = reply["result"]["id"].as_str().unwrap().to_owned();
    let canceled = bench.a2a(None, "slow", "tasks/cancel", json!({ "id": id })).await;
    assert_eq!(canceled["result"]["status"]["state"], "canceled");
    let again = bench.a2a(None, "slow", "tasks/cancel", json!({ "id": id })).await;
    assert_eq!(again["error"]["code"], -32002);
    assert_eq!(
        bench.a2a(None, "slow", "tasks/cancel", json!({ "id": "x" })).await["error"]["code"],
        -32001
    );

    let no_text =
        json!({ "message": { "role": "user", "parts": [{ "kind": "file", "file": {} }] } });
    assert_eq!(bench.a2a(None, "echo", "message/send", no_text).await["error"]["code"], -32602);
    assert_eq!(bench.a2a(None, "echo", "message/send", json!({})).await["error"]["code"], -32602);
    let mut follow_up = user_message("more");
    follow_up["message"]["taskId"] = json!(id);
    assert_eq!(bench.a2a(None, "echo", "message/send", follow_up).await["error"]["code"], -32004);
    assert_eq!(
        bench.a2a(None, "nobody", "message/send", user_message("x")).await["error"]["code"],
        -32601
    );
    assert_eq!(
        bench.a2a(None, "echo", "message/stream", user_message("x")).await["error"]["code"],
        -32601
    );
    let gateway = bench.gateway(None);
    assert_eq!(gateway.a2a("echo", b"nope").await.unwrap()["error"]["code"], -32700);
    let note =
        json!({ "jsonrpc": "2.0", "method": "tasks/get", "params": { "id": id } }).to_string();
    assert!(gateway.a2a("echo", note.as_bytes()).await.is_none());
}
