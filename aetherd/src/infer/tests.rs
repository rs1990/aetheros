//! Router tests against in-process stand-ins for model providers.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use axum::extract::State;
use axum::routing::post;
use axum::Router;

use super::*;

/// A fake OpenAI-compatible provider.
#[derive(Default)]
struct Fake {
    name: &'static str,
    delay_ms: AtomicU64,
    /// Status to answer with instead of 200, if not 0.
    fail_with: AtomicU64,
    served: AtomicU64,
    in_flight: AtomicU64,
    max_in_flight: AtomicU64,
    /// (model, authorization header, first message) of each request, in order of arrival.
    seen: Mutex<Vec<(String, String, String)>>,
}

async fn fake_chat(
    State(fake): State<Arc<Fake>>,
    headers: axum::http::HeaderMap,
    body: Bytes,
) -> Response<Body> {
    let request: Value = serde_json::from_slice(&body).unwrap();
    let auth = headers.get("authorization").and_then(|v| v.to_str().ok()).unwrap_or("").to_owned();
    let said = request["messages"][0]["content"].as_str().unwrap_or("").to_owned();
    fake.seen.lock().unwrap().push((request["model"].as_str().unwrap().to_owned(), auth, said));
    let now = fake.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
    fake.max_in_flight.fetch_max(now, Ordering::SeqCst);
    tokio::time::sleep(Duration::from_millis(fake.delay_ms.load(Ordering::SeqCst))).await;
    fake.in_flight.fetch_sub(1, Ordering::SeqCst);
    fake.served.fetch_add(1, Ordering::SeqCst);

    let status = fake.fail_with.load(Ordering::SeqCst) as u16;
    if status != 0 {
        let body = json!({ "error": { "message": "provider says no" } }).to_string();
        return Response::builder().status(status).body(Body::from(body)).unwrap();
    }
    let usage = json!({ "prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12 });
    if request["stream"].as_bool() == Some(true) {
        assert_eq!(request["stream_options"]["include_usage"], true, "router asks for usage");
        let chunk = |delta: Value, usage: Value| {
            format!("data: {}\n\n", json!({ "choices": [{ "delta": delta }], "usage": usage }))
        };
        let sse = [
            chunk(json!({ "content": "from " }), Value::Null),
            chunk(json!({ "content": fake.name }), Value::Null),
            format!("data: {}\n\n", json!({ "choices": [], "usage": usage })),
            "data: [DONE]\n\n".to_owned(),
        ];
        let stream = async_stream(sse.into_iter().collect());
        return Response::builder()
            .header("content-type", "text/event-stream")
            .body(stream)
            .unwrap();
    }
    let body = json!({
        "choices": [{ "message": { "role": "assistant", "content": format!("from {}", fake.name) } }],
        "usage": usage,
    });
    Response::builder()
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

/// A body that delivers its parts one at a time with a pause between them.
fn async_stream(parts: Vec<String>) -> Body {
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(1);
    tokio::spawn(async move {
        for part in parts {
            tokio::time::sleep(Duration::from_millis(5)).await;
            if tx.send(Ok(Bytes::from(part))).await.is_err() {
                return;
            }
        }
    });
    Body::new(ChannelBody(rx))
}

struct ChannelBody(tokio::sync::mpsc::Receiver<Result<Bytes, std::io::Error>>);

impl HttpBody for ChannelBody {
    type Data = Bytes;
    type Error = std::io::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, std::io::Error>>> {
        self.0.poll_recv(cx).map(|part| part.map(|p| p.map(Frame::data)))
    }
}

async fn start_fake(name: &'static str) -> (Arc<Fake>, String) {
    let fake = Arc::new(Fake { name, ..Fake::default() });
    let app = Router::new().route("/v1/chat/completions", post(fake_chat)).with_state(fake.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (fake, url)
}

struct Rig {
    infer: Arc<Inference>,
    bus: Arc<EventBus>,
    dir: PathBuf,
}

impl Drop for Rig {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn rig(test: &str, config: &str) -> Rig {
    let dir = std::env::temp_dir().join(format!("aether-infer-{test}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("models.toml"), config).unwrap();
    let bus = Arc::new(EventBus::in_memory());
    let infer = Inference::load(
        bus.clone(),
        dir.join("models.toml"),
        dir.join("secrets"),
        "testnode".into(),
    )
    .unwrap();
    Rig { infer: Arc::new(infer), bus, dir }
}

fn two_providers(a: &str, b: &str, extra: &str) -> String {
    format!(
        r#"
        [providers.pa]
        kind = "openai"
        base_url = "{a}"
        [providers.pb]
        kind = "openai"
        base_url = "{b}"
        [models.ma]
        provider = "pa"
        name = "upstream-a"
        input_cost = 1.0
        output_cost = 2.0
        [models.mb]
        provider = "pb"
        name = "upstream-b"
        {extra}
        "#
    )
}

fn caller(priority: TaskPriority) -> Caller {
    Caller { agent: Some("tester".into()), priority }
}

/// Send a request and return (status, body text) once the body has ended.
async fn ask(infer: &Arc<Inference>, priority: TaskPriority, request: Value) -> (u16, String) {
    match infer.chat(caller(priority), Bytes::from(request.to_string())).await {
        Ok(response) => {
            let status = response.status().as_u16();
            let body = axum::body::to_bytes(response.into_body(), usize::MAX).await.unwrap();
            (status, String::from_utf8(body.to_vec()).unwrap())
        }
        Err(e) => (e.status.as_u16(), e.message),
    }
}

fn hello(model: &str) -> Value {
    json!({ "model": model, "messages": [{ "role": "user", "content": "hi" }] })
}

fn kinds(bus: &EventBus) -> Vec<String> {
    bus.since(0, 10_000).iter().map(|e| e.kind.clone()).collect()
}

#[tokio::test]
async fn routes_an_alias_and_records_one_event() {
    let (a, url_a) = start_fake("a").await;
    let (_b, url_b) = start_fake("b").await;
    let rig = rig("route", &two_providers(&url_a, &url_b, "[aliases]\ndefault = [\"ma\"]"));

    let (status, body) = ask(&rig.infer, TaskPriority::NpuInfer, hello("default")).await;
    assert_eq!(status, 200);
    assert!(body.contains("from a"), "{body}");
    // The provider saw its own model name, not the alias.
    assert_eq!(a.seen.lock().unwrap()[0].0, "upstream-a");

    let events = rig.bus.since(0, 10);
    assert_eq!(events.len(), 1);
    let (event, data) = (&events[0], &events[0].data);
    assert_eq!(event.kind, "inference.completed");
    assert_eq!(event.agent.as_deref(), Some("tester"));
    assert_eq!(data["alias"], "default");
    assert_eq!(data["model"], "ma");
    assert_eq!(data["provider"], "pa");
    assert_eq!(data["node"], "testnode");
    assert_eq!((data["input_tokens"].as_u64(), data["output_tokens"].as_u64()), (Some(5), Some(7)));
    assert!((data["cost_usd"].as_f64().unwrap() - 19e-6).abs() < 1e-12, "5*1 + 7*2 per million");
    assert!(
        data["total_ms"].is_u64() && data["queue_ms"].is_u64() && data["first_byte_ms"].is_u64()
    );

    // A model can also be named directly; a missing "model" means "default".
    assert!(ask(&rig.infer, TaskPriority::NpuInfer, hello("mb")).await.1.contains("from b"));
    let no_model = json!({ "messages": [] });
    assert!(ask(&rig.infer, TaskPriority::NpuInfer, no_model).await.1.contains("from a"));
}

#[tokio::test]
async fn bad_requests_are_refused_without_calling_a_provider() {
    let (a, url_a) = start_fake("a").await;
    let rig = rig("bad", &two_providers(&url_a, &url_a, ""));
    assert_eq!(ask(&rig.infer, TaskPriority::NpuInfer, hello("ghost")).await.0, 404);
    assert_eq!(ask(&rig.infer, TaskPriority::NpuInfer, json!([1, 2])).await.0, 400);
    let garbage = rig.infer.chat(caller(TaskPriority::NpuInfer), Bytes::from("not json")).await;
    assert_eq!(garbage.err().unwrap().status, 400);
    assert_eq!(a.served.load(Ordering::SeqCst), 0);
    assert!(kinds(&rig.bus).is_empty());
}

#[tokio::test]
async fn falls_back_when_a_model_is_down_but_not_on_request_errors() {
    let (a, url_a) = start_fake("a").await;
    let (b, url_b) = start_fake("b").await;
    // `dead` points at a port nothing listens on.
    let config = two_providers(&url_a, &url_b, "[aliases]\ndefault = [\"dead\", \"ma\", \"mb\"]")
        + "[providers.pd]\nkind = \"openai\"\nbase_url = \"http://127.0.0.1:1\"\n\
           [models.dead]\nprovider = \"pd\"\nname = \"x\"\n";
    let rig = rig("fallback", &config);

    // Unreachable -> next; overloaded (503) -> next; then success.
    a.fail_with.store(503, Ordering::SeqCst);
    let (status, body) = ask(&rig.infer, TaskPriority::NpuInfer, hello("default")).await;
    assert_eq!(status, 200);
    assert!(body.contains("from b"), "{body}");
    assert_eq!(kinds(&rig.bus), ["inference.failed", "inference.failed", "inference.completed"]);
    let events = rig.bus.since(0, 10);
    assert_eq!(events[0].data["model"], "dead");
    assert_eq!(events[1].data["error"], "status 503");
    assert_eq!(events[2].data["model"], "mb");

    // Rate limiting is also a reason to move on.
    a.fail_with.store(429, Ordering::SeqCst);
    assert!(ask(&rig.infer, TaskPriority::NpuInfer, hello("default")).await.1.contains("from b"));

    // A request the provider rejects (400) is returned as is, not retried.
    a.fail_with.store(400, Ordering::SeqCst);
    let before = b.served.load(Ordering::SeqCst);
    let (status, body) = ask(&rig.infer, TaskPriority::NpuInfer, hello("default")).await;
    assert_eq!(status, 400);
    assert!(body.contains("provider says no"), "{body}");
    assert_eq!(b.served.load(Ordering::SeqCst), before);
    assert_eq!(kinds(&rig.bus).last().unwrap(), "inference.failed");

    // Everything down: one clear error.
    a.fail_with.store(500, Ordering::SeqCst);
    b.fail_with.store(500, Ordering::SeqCst);
    let (status, message) = ask(&rig.infer, TaskPriority::NpuInfer, hello("default")).await;
    assert_eq!(status, 502);
    assert!(message.contains("mb"), "{message}");
}

#[tokio::test]
async fn streams_pass_through_and_are_measured() {
    let (_a, url_a) = start_fake("a").await;
    let rig = rig("stream", &two_providers(&url_a, &url_a, "[aliases]\ndefault = [\"ma\"]"));
    let mut request = hello("default");
    request["stream"] = json!(true);
    let response =
        rig.infer.chat(caller(TaskPriority::RealTime), Bytes::from(request.to_string())).await;
    let response = response.ok().unwrap();
    assert_eq!(response.headers()["content-type"], "text/event-stream");
    // Nothing is recorded until the stream has been delivered.
    assert!(kinds(&rig.bus).is_empty());
    let body = axum::body::to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let text = String::from_utf8(body.to_vec()).unwrap();
    assert_eq!(text.matches("data: ").count(), 4, "{text}");
    assert!(text.ends_with("data: [DONE]\n\n"));

    let events = rig.bus.since(0, 10);
    assert_eq!(events.len(), 1);
    let data = &events[0].data;
    assert_eq!(events[0].kind, "inference.completed");
    assert_eq!(data["stream"], true);
    assert_eq!(data["priority"], "realtime");
    assert_eq!(data["output_tokens"], 7);
    assert!(data["tokens_per_s"].as_f64().unwrap() > 0.0);
    assert!(data["first_byte_ms"].as_u64().unwrap() <= data["total_ms"].as_u64().unwrap());
}

#[tokio::test]
async fn a_client_that_leaves_frees_the_slot_and_is_recorded() {
    let (_a, url_a) = start_fake("a").await;
    let config = two_providers(&url_a, &url_a, "[aliases]\ndefault = [\"ma\"]")
        .replace("base_url = \"", "max_concurrent = 1\n base_url = \"");
    let rig = rig("leave", &config);
    let mut request = hello("default");
    request["stream"] = json!(true);
    let response =
        rig.infer.chat(caller(TaskPriority::NpuInfer), Bytes::from(request.to_string())).await;
    drop(response.ok().unwrap()); // client disconnects before reading
    let events = rig.bus.since(0, 10);
    assert_eq!(events[0].kind, "inference.failed");
    assert_eq!(events[0].data["error"], "client disconnected");
    // The provider's only slot is free again.
    let next = tokio::time::timeout(
        Duration::from_secs(5),
        ask(&rig.infer, TaskPriority::NpuInfer, hello("default")),
    );
    assert_eq!(next.await.unwrap().0, 200);
}

#[tokio::test]
async fn waiting_requests_are_served_in_priority_order_within_the_limit() {
    let (a, url_a) = start_fake("a").await;
    a.delay_ms.store(40, Ordering::SeqCst);
    let config = two_providers(&url_a, &url_a, "[aliases]\ndefault = [\"ma\"]")
        .replace("base_url = \"", "max_concurrent = 1\n base_url = \"");
    let rig = rig("priority", &config);

    let send = |label: &'static str, priority| {
        let infer = rig.infer.clone();
        let request =
            json!({ "model": "default", "messages": [{ "role": "user", "content": label }] });
        tokio::spawn(async move { ask(&infer, priority, request).await.0 })
    };
    let mut tasks = vec![send("first", TaskPriority::Background)];
    tokio::time::sleep(Duration::from_millis(10)).await; // "first" now holds the only slot
    for (label, priority) in [
        ("background", TaskPriority::Background),
        ("agent", TaskPriority::NpuInfer),
        ("interactive", TaskPriority::RealTime),
    ] {
        tasks.push(send(label, priority));
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    for task in tasks {
        assert_eq!(task.await.unwrap(), 200);
    }
    let order: Vec<String> = a.seen.lock().unwrap().iter().map(|s| s.2.clone()).collect();
    assert_eq!(order, ["first", "interactive", "agent", "background"]);
    assert_eq!(a.max_in_flight.load(Ordering::SeqCst), 1, "provider limit was exceeded");
    // The request that waited longest reports its time in the queue.
    let events = rig.bus.since(0, 10);
    assert!(events.last().unwrap().data["queue_ms"].as_u64().unwrap() >= 80);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn switching_the_default_model_under_load_fails_no_request() {
    let (a, url_a) = start_fake("a").await;
    let (b, url_b) = start_fake("b").await;
    a.delay_ms.store(3, Ordering::SeqCst);
    b.delay_ms.store(3, Ordering::SeqCst);
    let rig = rig("switch", &two_providers(&url_a, &url_b, "[aliases]\ndefault = [\"ma\"]"));

    let stop = Arc::new(AtomicBool::new(false));
    let switched = Arc::new(AtomicBool::new(false));
    let mut workers = Vec::new();
    for _ in 0..16 {
        let (infer, stop, switched) = (rig.infer.clone(), stop.clone(), switched.clone());
        workers.push(tokio::spawn(async move {
            let (mut ok, mut failed) = (0u32, Vec::new());
            while !stop.load(Ordering::SeqCst) {
                // Each request says whether it was sent before or after the switch.
                let label = if switched.load(Ordering::SeqCst) { "after" } else { "before" };
                let request = json!({ "model": "default", "messages": [{ "role": "user", "content": label }] });
                match ask(&infer, TaskPriority::NpuInfer, request).await {
                    (200, _) => ok += 1,
                    other => failed.push(other),
                }
            }
            (ok, failed)
        }));
    }
    tokio::time::sleep(Duration::from_millis(150)).await;
    assert!(a.served.load(Ordering::SeqCst) > 0 && b.served.load(Ordering::SeqCst) == 0);

    rig.infer.set_alias("default", vec!["mb".into()]).unwrap();
    switched.store(true, Ordering::SeqCst);
    tokio::time::sleep(Duration::from_millis(150)).await;
    stop.store(true, Ordering::SeqCst);

    let mut total = 0;
    for worker in workers {
        let (ok, failed) = worker.await.unwrap();
        assert!(failed.is_empty(), "requests failed during the switch: {failed:?}");
        total += ok;
    }
    // Requests already under way finished on the old model; nothing sent
    // after the switch reached it.
    let late = a.seen.lock().unwrap().iter().filter(|s| s.2 == "after").count();
    assert_eq!(late, 0, "requests sent after the switch still used the old model");
    assert!(b.seen.lock().unwrap().iter().filter(|s| s.2 == "after").count() > 0);
    assert_eq!(u64::from(total), a.served.load(Ordering::SeqCst) + b.served.load(Ordering::SeqCst));
    let all = kinds(&rig.bus);
    assert_eq!(all.iter().filter(|k| *k == "inference.failed").count(), 0);
    assert_eq!(all.iter().filter(|k| *k == "model.alias_changed").count(), 1);
    assert_eq!(all.iter().filter(|k| *k == "inference.completed").count(), total as usize);
}

#[tokio::test]
async fn configuration_changes_are_saved_and_survive_a_restart() {
    let (_a, url_a) = start_fake("a").await;
    let rig = rig("persist", &two_providers(&url_a, &url_a, ""));
    assert!(rig.infer.set_alias("default", vec!["ghost".into()]).is_err());
    assert!(rig.infer.registry().aliases.is_empty(), "a refused change must not apply");
    rig.infer.set_alias("default", vec!["mb".into(), "ma".into()]).unwrap();

    let reloaded = Inference::load(
        rig.bus.clone(),
        rig.dir.join("models.toml"),
        rig.dir.join("secrets"),
        "n".into(),
    )
    .unwrap();
    assert_eq!(reloaded.registry().aliases["default"], ["mb", "ma"]);

    let replaced =
        Registry::parse(&two_providers(&url_a, &url_a, "[aliases]\nfast = [\"ma\"]")).unwrap();
    rig.infer.set_registry(replaced).unwrap();
    assert!(rig.infer.registry().aliases.contains_key("fast"));
    assert!(!rig.infer.registry().aliases.contains_key("default"));
}

#[tokio::test]
async fn provider_keys_are_stored_privately_and_sent_as_bearer_tokens() {
    use std::os::unix::fs::PermissionsExt;
    let (a, url_a) = start_fake("a").await;
    let config = two_providers(&url_a, &url_a, "[aliases]\ndefault = [\"ma\"]").replacen(
        "kind = \"openai\"",
        "kind = \"openai\"\n secret = \"pa-key\"",
        1,
    );
    let rig = rig("secret", &config);

    // No key stored yet: the request fails without reaching the provider.
    let (status, message) = ask(&rig.infer, TaskPriority::NpuInfer, hello("default")).await;
    assert_eq!(status, 502);
    assert!(message.contains("no key stored for 'pa-key'"), "{message}");
    assert_eq!(a.served.load(Ordering::SeqCst), 0);

    for (name, value) in [("../x", "v"), ("ok", ""), ("ok", "two\nlines")] {
        assert!(rig.infer.set_secret(name, value).is_err(), "{name:?} {value:?}");
    }
    rig.infer.set_secret("pa-key", "sk-test-123\n").unwrap();
    let mode = |p: PathBuf| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode(rig.dir.join("secrets")), 0o700);
    assert_eq!(mode(rig.dir.join("secrets/pa-key")), 0o600);

    assert_eq!(ask(&rig.infer, TaskPriority::NpuInfer, hello("default")).await.0, 200);
    assert_eq!(a.seen.lock().unwrap()[0].1, "Bearer sk-test-123");
    // The key never appears in events.
    let dump = format!("{:?}", rig.bus.since(0, 100));
    assert!(!dump.contains("sk-test-123"));
}

#[test]
fn token_counts_are_read_from_the_end_of_a_response() {
    let plain =
        br#"{"choices":[],"usage":{"prompt_tokens":11,"completion_tokens":22,"total_tokens":33}}"#;
    assert_eq!(usage(plain), Some((11, 22)));
    let sse = b"data: {\"choices\":[{}],\"usage\":null}\n\ndata: {\"choices\":[],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":4}}\n\ndata: {\"choices\":[],\"usage\":null}\n\ndata: [DONE]\n\n";
    assert_eq!(usage(sse), Some((3, 4)), "last usage object wins over later nulls");
    assert_eq!(usage(b"{\"choices\":[]}"), None);
    assert_eq!(usage(b""), None);
    assert_eq!(usage(b"\"usage\":{\"prompt_tokens\":1}"), None, "incomplete counts");
    assert_eq!(usage(b"\"usage\":{\"prompt_tokens\":1,\"compl"), None, "cut off");
}

#[test]
fn only_provider_side_failures_trigger_fallback() {
    for code in [500, 502, 503, 529, 429] {
        assert!(retryable(StatusCode::from_u16(code).unwrap()), "{code}");
    }
    for code in [200, 400, 401, 403, 404, 422] {
        assert!(!retryable(StatusCode::from_u16(code).unwrap()), "{code}");
    }
}

/// A fake Anthropic Messages endpoint. Records (headers, body) of each request.
#[derive(Default)]
struct FakeAnthropic {
    fail_with: AtomicU64,
    seen: Mutex<Vec<(axum::http::HeaderMap, Value)>>,
}

async fn fake_messages(
    State(fake): State<Arc<FakeAnthropic>>,
    headers: axum::http::HeaderMap,
    body: Bytes,
) -> Response<Body> {
    let request: Value = serde_json::from_slice(&body).unwrap();
    fake.seen.lock().unwrap().push((headers, request.clone()));
    let status = fake.fail_with.load(Ordering::SeqCst) as u16;
    if status != 0 {
        let body = json!({ "type": "error", "request_id": "req_1",
            "error": { "type": "invalid_request_error", "message": "messages: bad shape" } });
        return Response::builder().status(status).body(Body::from(body.to_string())).unwrap();
    }
    if request["stream"] == true {
        let event = |v: Value| format!("event: {}\ndata: {v}\n\n", v["type"].as_str().unwrap());
        let sse = vec![
            event(
                json!({ "type": "message_start", "message": { "id": "msg_s", "model": "claude-x",
                "usage": { "input_tokens": 9, "output_tokens": 1 } } }),
            ),
            event(json!({ "type": "content_block_start", "index": 0,
                "content_block": { "type": "text", "text": "" } })),
            event(json!({ "type": "content_block_delta", "index": 0,
                "delta": { "type": "text_delta", "text": "from " } })),
            event(json!({ "type": "content_block_delta", "index": 0,
                "delta": { "type": "text_delta", "text": "claude" } })),
            event(json!({ "type": "message_delta", "delta": { "stop_reason": "end_turn" },
                "usage": { "output_tokens": 4 } })),
            event(json!({ "type": "message_stop" })),
        ];
        return Response::builder()
            .header("content-type", "text/event-stream")
            .body(async_stream(sse))
            .unwrap();
    }
    let body = json!({
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-x",
        "content": [{ "type": "text", "text": "from claude" }],
        "stop_reason": "end_turn",
        "usage": { "input_tokens": 9, "output_tokens": 4 },
    });
    Response::builder()
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

async fn start_fake_anthropic() -> (Arc<FakeAnthropic>, String) {
    let fake = Arc::new(FakeAnthropic::default());
    let app = Router::new().route("/v1/messages", post(fake_messages)).with_state(fake.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (fake, url)
}

/// Model `mc` on the Anthropic stand-in, `mo` on an OpenAI-compatible one.
fn anthropic_and_openai(anthropic: &str, openai: &str, aliases: &str) -> String {
    format!(
        r#"
        [providers.claude]
        kind = "anthropic"
        base_url = "{anthropic}"
        secret = "claude-key"
        [providers.other]
        kind = "openai"
        base_url = "{openai}"
        [models.mc]
        provider = "claude"
        name = "claude-x"
        input_cost = 4.0
        output_cost = 20.0
        [models.mo]
        provider = "other"
        name = "upstream-o"
        [aliases]
        {aliases}
        "#
    )
}

#[tokio::test]
async fn anthropic_provider_is_translated_both_ways() {
    let (claude, url) = start_fake_anthropic().await;
    let (_other, other_url) = start_fake("o").await;
    let rig = rig("anthropic", &anthropic_and_openai(&url, &other_url, "default = [\"mc\"]"));
    rig.infer.set_secret("claude-key", "sk-test-value").unwrap();

    let mut request = hello("default");
    request["temperature"] = json!(0.3);
    request["max_tokens"] = json!(64);
    let (status, body) = ask(&rig.infer, TaskPriority::NpuInfer, request).await;
    assert_eq!(status, 200, "{body}");
    let reply: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(reply["object"], "chat.completion");
    assert_eq!(reply["choices"][0]["message"]["content"], "from claude");
    assert_eq!(reply["choices"][0]["finish_reason"], "stop");
    assert_eq!(reply["usage"]["prompt_tokens"], 9);

    {
        let seen = claude.seen.lock().unwrap();
        let (headers, sent) = &seen[0];
        assert_eq!(headers["x-api-key"], "sk-test-value");
        assert_eq!(headers["anthropic-version"], anthropic::VERSION);
        assert!(headers.get("authorization").is_none());
        assert_eq!(
            sent,
            &json!({ "model": "claude-x", "max_tokens": 64,
                     "messages": [{ "role": "user", "content": [{ "type": "text", "text": "hi" }] }] })
        );
    }
    let events = rig.bus.since(0, 10);
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].kind, "inference.completed");
    let data = &events[0].data;
    assert_eq!((&data["input_tokens"], &data["output_tokens"]), (&json!(9), &json!(4)));
    let cost = data["cost_usd"].as_f64().unwrap();
    assert!((cost - (9.0 * 4.0 + 4.0 * 20.0) / 1e6).abs() < 1e-12, "{cost}");
    assert!(!events[0].data.to_string().contains("sk-test-value"));
}

#[tokio::test]
async fn anthropic_stream_is_translated() {
    let (claude, url) = start_fake_anthropic().await;
    let (_other, other_url) = start_fake("o").await;
    let rig =
        rig("anthropic-stream", &anthropic_and_openai(&url, &other_url, "default = [\"mc\"]"));
    rig.infer.set_secret("claude-key", "k").unwrap();

    let mut request = hello("default");
    request["stream"] = json!(true);
    let (status, body) = ask(&rig.infer, TaskPriority::NpuInfer, request).await;
    assert_eq!(status, 200);
    let chunks: Vec<&str> = body.split("\n\n").filter(|c| !c.is_empty()).collect();
    assert_eq!(*chunks.last().unwrap(), "data: [DONE]");
    let text: String = chunks[..chunks.len() - 1]
        .iter()
        .map(|c| serde_json::from_str::<Value>(c.strip_prefix("data: ").unwrap()).unwrap())
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str().map(str::to_owned))
        .collect();
    assert_eq!(text, "from claude");
    assert!(!body.contains("message_start"), "no provider events leak through");

    let sent = &claude.seen.lock().unwrap()[0].1;
    assert_eq!(sent["stream"], true);
    assert!(sent.get("stream_options").is_none());
    let events = rig.bus.since(0, 10);
    assert_eq!(events[0].kind, "inference.completed");
    assert_eq!(events[0].data["output_tokens"], 4);
    assert_eq!(events[0].data["stream"], true);
}

#[tokio::test]
async fn anthropic_errors_and_fallbacks() {
    let (claude, url) = start_fake_anthropic().await;
    let (other, other_url) = start_fake("o").await;
    let rig = rig(
        "anthropic-errors",
        &anthropic_and_openai(&url, &other_url, "default = [\"mc\", \"mo\"]\nonly = [\"mc\"]"),
    );
    rig.infer.set_secret("claude-key", "k").unwrap();

    // The provider's own 4xx comes back in the caller's format, even for a
    // streaming request, and is not retried elsewhere.
    claude.fail_with.store(400, Ordering::SeqCst);
    let mut streaming = hello("default");
    streaming["stream"] = json!(true);
    let (status, body) = ask(&rig.infer, TaskPriority::NpuInfer, streaming).await;
    assert_eq!(status, 400);
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap(),
        json!({ "error": { "message": "messages: bad shape", "type": "invalid_request_error",
                           "param": null, "code": null } })
    );
    assert_eq!(other.served.load(Ordering::SeqCst), 0);
    assert_eq!(kinds(&rig.bus), ["inference.failed"]);

    // Overloaded: the next model in the chain answers.
    claude.fail_with.store(529, Ordering::SeqCst);
    let (status, body) = ask(&rig.infer, TaskPriority::NpuInfer, hello("default")).await;
    assert_eq!(status, 200);
    assert!(body.contains("from o"), "{body}");

    // A request this provider cannot express never reaches it; the chain
    // continues, and with no other model the caller gets a 400.
    claude.fail_with.store(0, Ordering::SeqCst);
    let sent_before = claude.seen.lock().unwrap().len();
    let mut two = hello("default");
    two["n"] = json!(2);
    let (status, body) = ask(&rig.infer, TaskPriority::NpuInfer, two.clone()).await;
    assert_eq!(status, 200);
    assert!(body.contains("from o"), "{body}");
    two["model"] = json!("only");
    let (status, message) = ask(&rig.infer, TaskPriority::NpuInfer, two).await;
    assert_eq!(status, 400);
    assert!(message.contains("`n` other than 1"), "{message}");
    assert_eq!(claude.seen.lock().unwrap().len(), sent_before);
}
