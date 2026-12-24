//! Router tests against in-process stand-ins for model providers.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use axum::extract::State;
use axum::routing::post;
use axum::Router;

use super::*;

/// A fake OpenAI-compatible provider.
#[derive(Default)]
pub(crate) struct Fake {
    name: &'static str,
    delay_ms: AtomicU64,
    /// Status to answer with instead of 200, if not 0.
    pub(crate) fail_with: AtomicU64,
    pub(crate) served: AtomicU64,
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

/// A stand-in embedding: words hashed into 256 buckets, so texts sharing
/// words are close. `salt` makes different models disagree.
pub(crate) fn fake_embedding(text: &str, salt: u64) -> Vec<f32> {
    let mut v = vec![0f32; 256];
    for word in text.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty())
    {
        let hash = word.bytes().fold(salt.wrapping_add(1469598103934665603), |h, b| {
            (h ^ u64::from(b)).wrapping_mul(1099511628211)
        });
        // Mix, so that words differing in one letter land far apart.
        let mixed = (hash ^ (hash >> 33)).wrapping_mul(0xff51afd7ed558ccd);
        v[((mixed ^ (mixed >> 33)) % 256) as usize] += 1.0;
    }
    v
}

async fn fake_embeddings(State(fake): State<Arc<Fake>>, body: Bytes) -> Response<Body> {
    let request: Value = serde_json::from_slice(&body).unwrap();
    fake.served.fetch_add(1, Ordering::SeqCst);
    let status = fake.fail_with.load(Ordering::SeqCst) as u16;
    if status != 0 {
        let body = json!({ "error": { "message": "provider says no" } }).to_string();
        return Response::builder().status(status).body(Body::from(body)).unwrap();
    }
    let salt = fake.name.len() as u64;
    let inputs: Vec<&str> = match &request["input"] {
        Value::String(one) => vec![one.as_str()],
        many => many.as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect(),
    };
    let model = request["model"].as_str().unwrap().to_owned();
    fake.seen.lock().unwrap().push((model, String::new(), inputs.join("|")));
    if inputs.iter().any(|text| text.contains("UNEMBEDDABLE")) {
        let body = json!({ "error": { "message": "input is too large" } }).to_string();
        return Response::builder().status(400).body(Body::from(body)).unwrap();
    }
    let data: Vec<Value> = inputs
        .iter()
        .enumerate()
        .map(|(i, text)| json!({ "index": i, "embedding": fake_embedding(text, salt) }))
        .collect();
    let body = json!({ "data": data, "usage": { "prompt_tokens": 3 * inputs.len(), "total_tokens": 3 * inputs.len() } });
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

pub(crate) async fn start_fake(name: &'static str) -> (Arc<Fake>, String) {
    let fake = Arc::new(Fake { name, ..Fake::default() });
    let app = Router::new()
        .route("/v1/chat/completions", post(fake_chat))
        .route("/v1/embeddings", post(fake_embeddings))
        .with_state(fake.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (fake, url)
}

pub(crate) struct Rig {
    pub(crate) infer: Arc<Inference>,
    pub(crate) bus: Arc<EventBus>,
    pub(crate) dir: PathBuf,
}

impl Drop for Rig {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn local_config(dir: &std::path::Path) -> local::Config {
    local::Config {
        binary: dir.join("fake-llama-server"),
        models_dir: dir.join("models"),
        log: dir.join("llama-server.log"),
    }
}

pub(crate) fn rig(test: &str, config: &str) -> Rig {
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
        local_config(&dir),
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
    Caller { agent: Some("tester".into()), priority, access: None }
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
        local_config(&rig.dir),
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
    assert_eq!(usage(plain, false), Some((11, 22)));
    let sse = b"data: {\"choices\":[{}],\"usage\":null}\n\ndata: {\"choices\":[],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":4}}\n\ndata: {\"choices\":[],\"usage\":null}\n\ndata: [DONE]\n\n";
    assert_eq!(usage(sse, false), Some((3, 4)), "last usage object wins over later nulls");
    assert_eq!(usage(b"{\"choices\":[]}", false), None);
    assert_eq!(usage(b"", false), None);
    assert_eq!(usage(b"\"usage\":{\"prompt_tokens\":1}", false), None, "incomplete counts");
    assert_eq!(usage(b"\"usage\":{\"prompt_tokens\":1,\"compl", false), None, "cut off");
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

/// Stand-in for the model server: answers `/health` and chat requests,
/// naming the model file it was started with. The file's text sets its
/// behaviour: `delay_ms=N` slows each answer, `die_after_first` makes it
/// exit after one answer, `refuse_to_start` makes it exit at once.
const FAKE_LLAMA: &str = r#"
import json, os, sys, time, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
args = sys.argv[1:]
model = args[args.index("--model") + 1]
port = int(args[args.index("--port") + 1])
behaviour = open(model).read()
if "refuse_to_start" in behaviour:
    sys.exit(3)
delay = 0
for word in behaviour.split():
    if word.startswith("delay_ms="):
        delay = int(word.split("=")[1]) / 1000
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def reply(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
    def do_GET(self):
        self.reply({"status": "ok"})
    def do_POST(self):
        self.rfile.read(int(self.headers["content-length"]))
        time.sleep(delay)
        self.reply({"choices": [{"message": {"role": "assistant",
                    "content": "from " + os.path.basename(model)}}],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 2},
                    "argv": args})
        if "die_after_first" in behaviour:
            threading.Thread(target=lambda: (time.sleep(0.05), os._exit(0))).start()
ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
"#;

/// A rig with a `local` provider `here` (models `la` = a.gguf, `lb` = b.gguf)
/// and the stand-in model server installed.
fn local_rig(test: &str, provider_extra: &str, aliases: &str, files: &[(&str, &str)]) -> Rig {
    use std::os::unix::fs::PermissionsExt;
    let config = format!(
        "[providers.here]\nkind = \"local\"\n{provider_extra}\n\
         [models.la]\nprovider = \"here\"\nname = \"a.gguf\"\n\
         [models.lb]\nprovider = \"here\"\nname = \"b.gguf\"\n\
         [aliases]\n{aliases}\n"
    );
    let rig = rig(test, &config);
    let python = std::process::Command::new("sh")
        .args(["-c", "command -v python3"])
        .output()
        .expect("python3 is needed for this test");
    let python = String::from_utf8(python.stdout).unwrap();
    let script = rig.dir.join("fake-llama-server");
    std::fs::write(&script, format!("#!{}\n{FAKE_LLAMA}", python.trim())).unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
    std::fs::create_dir_all(rig.dir.join("models")).unwrap();
    for (name, behaviour) in files {
        std::fs::write(rig.dir.join("models").join(name), behaviour).unwrap();
    }
    rig
}

fn count(bus: &EventBus, kind: &str) -> usize {
    kinds(bus).iter().filter(|k| *k == kind).count()
}

#[tokio::test]
async fn local_model_loads_on_first_use_and_stays_loaded() {
    let rig = local_rig(
        "local-load",
        "max_concurrent = 2\ncontext = 1024",
        "default = [\"la\"]",
        &[("a.gguf", "")],
    );
    assert_eq!(rig.infer.local.status()["loaded"], json!([]));

    let (status, body) = ask(&rig.infer, TaskPriority::NpuInfer, hello("default")).await;
    assert_eq!(status, 200, "{body}");
    let reply: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(reply["choices"][0]["message"]["content"], "from a.gguf");
    // The server got the per-request context times the parallel requests.
    let argv: Vec<&str> =
        reply["argv"].as_array().unwrap().iter().map(|a| a.as_str().unwrap()).collect();
    let after = |flag: &str| argv[argv.iter().position(|a| *a == flag).unwrap() + 1];
    assert_eq!(
        (after("--ctx-size"), after("--parallel"), after("--host")),
        ("2048", "2", "127.0.0.1")
    );

    ask(&rig.infer, TaskPriority::NpuInfer, hello("default")).await;
    assert_eq!(kinds(&rig.bus), ["model.loaded", "inference.completed", "inference.completed"]);
    let status = rig.infer.local.status();
    assert_eq!(status["loaded"][0]["model"], "la");
    assert_eq!(status["files"], json!([{ "name": "a.gguf", "bytes": 0 }]));

    rig.infer.local.unload_all();
    assert_eq!(rig.infer.local.status()["loaded"], json!([]));
}

#[tokio::test]
async fn switching_local_models_lets_running_requests_finish() {
    let rig = local_rig(
        "local-switch",
        "",
        "default = [\"la\"]",
        &[("a.gguf", "delay_ms=1500"), ("b.gguf", "")],
    );
    let slow = {
        let infer = rig.infer.clone();
        tokio::spawn(async move { ask(&infer, TaskPriority::NpuInfer, hello("default")).await })
    };
    // Wait until the slow request is running on the first model.
    while count(&rig.bus, "model.loaded") == 0 {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    tokio::time::sleep(Duration::from_millis(50)).await;
    rig.infer.set_alias("default", vec!["lb".into()]).unwrap();
    let (status, body) = ask(&rig.infer, TaskPriority::NpuInfer, hello("default")).await;
    assert_eq!(status, 200);
    assert!(body.contains("from b.gguf"), "{body}");
    // The first model stays loaded for as long as its request is running.
    // (Checked only if that request is still running: loading the second
    // model can take longer than the request on a busy machine.)
    let unloaded = count(&rig.bus, "model.unloaded");
    if !slow.is_finished() {
        assert_eq!(unloaded, 0);
    }

    let (status, body) = slow.await.unwrap();
    assert_eq!(status, 200);
    assert!(body.contains("from a.gguf"), "{body}");
    assert_eq!(count(&rig.bus, "model.unloaded"), 1, "released once its last request ended");
    assert_eq!(rig.infer.local.status()["loaded"][0]["model"], "lb");
    assert_eq!(count(&rig.bus, "inference.failed"), 0);
}

#[tokio::test]
async fn idle_local_model_is_unloaded_and_loads_again() {
    let rig = local_rig("local-idle", "idle_unload_s = 1", "default = [\"la\"]", &[("a.gguf", "")]);
    ask(&rig.infer, TaskPriority::NpuInfer, hello("default")).await;
    assert_eq!(rig.infer.local.status()["loaded"].as_array().unwrap().len(), 1);
    tokio::time::sleep(Duration::from_millis(2600)).await;
    assert_eq!(rig.infer.local.status()["loaded"], json!([]));
    assert_eq!(count(&rig.bus, "model.unloaded"), 1);

    let (status, _) = ask(&rig.infer, TaskPriority::NpuInfer, hello("default")).await;
    assert_eq!(status, 200);
    assert_eq!(count(&rig.bus, "model.loaded"), 2);
}

#[tokio::test]
async fn local_model_failures_are_reported_and_recovered_from() {
    let rig = local_rig(
        "local-fail",
        "",
        "default = [\"la\"]\nbroken = [\"lb\"]",
        &[("a.gguf", "die_after_first")],
    );
    // No such file: nothing is started, and the caller is told what to do.
    let (status, message) = ask(&rig.infer, TaskPriority::NpuInfer, hello("broken")).await;
    assert_eq!(status, 502);
    assert!(message.contains("aether model pull"), "{message}");

    // A server that will not start is reported, not waited for.
    std::fs::write(rig.dir.join("models/b.gguf"), "refuse_to_start").unwrap();
    let (status, message) = ask(&rig.infer, TaskPriority::NpuInfer, hello("broken")).await;
    assert_eq!(status, 502);
    assert!(message.contains("stopped while loading"), "{message}");

    // A server that dies between requests is started again.
    for _ in 0..2 {
        let (status, body) = ask(&rig.infer, TaskPriority::NpuInfer, hello("default")).await;
        assert_eq!(status, 200, "{body}");
        tokio::time::sleep(Duration::from_millis(300)).await;
    }
    assert_eq!(count(&rig.bus, "model.loaded"), 2);
}

#[tokio::test]
async fn pull_downloads_checks_and_stores_a_model() {
    use axum::routing::get;
    let model = b"GGUF-pretend-model-bytes".to_vec();
    let digest: String = {
        use sha2::{Digest, Sha256};
        Sha256::digest(&model).iter().map(|b| format!("{b:02x}")).collect()
    };
    let served = model.clone();
    let app = Router::new()
        .route("/moved", get(|| async { (StatusCode::FOUND, [("location", "/files/real.gguf")]) }))
        .route("/files/real.gguf", get(move || async move { served.clone() }))
        .route("/not-a-model", get(|| async { "<html>sign in</html>" }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let rig = local_rig("pull", "", "default = [\"la\"]", &[]);
    let local = &rig.infer.local;
    let models = rig.dir.join("models");

    let summary = local.pull(&format!("{base}/moved"), "a.gguf", Some(&digest)).await.unwrap();
    assert_eq!(summary, json!({ "name": "a.gguf", "bytes": model.len(), "sha256": digest }));
    assert_eq!(std::fs::read(models.join("a.gguf")).unwrap(), model);

    let wrong = "0".repeat(64);
    let failures = [
        (format!("{base}/moved"), "b.gguf", Some(wrong.as_str()), "checksum mismatch"),
        (format!("{base}/not-a-model"), "b.gguf", None, "not a GGUF model"),
        (format!("{base}/missing"), "b.gguf", None, "answered 404"),
        (format!("{base}/moved"), "../b.gguf", None, "file name"),
        (format!("{base}/moved"), "b.bin", None, "file name"),
        (format!("{base}/moved"), "b.gguf", Some("abc"), "64 hexadecimal"),
        ("file:///etc/passwd".to_owned(), "b.gguf", None, "http(s)"),
    ];
    for (url, name, sha256, expected) in failures {
        let (_, message) = local.pull(&url, name, sha256).await.unwrap_err();
        assert!(message.contains(expected), "{url} {name}: {message}");
    }
    // Failed downloads leave nothing behind.
    let left: Vec<String> = std::fs::read_dir(&models)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    assert_eq!(left, ["a.gguf"]);
    assert_eq!(count(&rig.bus, "model.pulled"), 1);
}

#[tokio::test]
async fn speed_of_a_complete_reply_counts_the_time_it_took_to_generate() {
    let (a, url_a) = start_fake("a").await;
    let rig = rig("speed", &two_providers(&url_a, &url_a, "[aliases]\ndefault = [\"ma\"]"));
    a.delay_ms.store(50, Ordering::SeqCst);
    ask(&rig.infer, TaskPriority::NpuInfer, hello("default")).await;
    let rate = rig.bus.since(0, 10)[0].data["tokens_per_s"].as_f64().unwrap();
    // 7 tokens that took at least 50 ms: at most 140 per second.
    assert!(rate > 0.0 && rate <= 140.0, "{rate}");
}

fn access(allow: &[&str], map: &[(&str, &str)], budget: u64) -> Arc<Access> {
    Arc::new(Access {
        allow: allow.iter().map(|s| s.to_string()).collect(),
        map: map.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(),
        budget,
        spent: Default::default(),
    })
}

async fn ask_as(infer: &Arc<Inference>, access: &Arc<Access>, model: &str) -> (u16, String) {
    let caller = Caller {
        agent: Some("worker".into()),
        priority: TaskPriority::NpuInfer,
        access: Some(access.clone()),
    };
    match infer.chat(caller, Bytes::from(hello(model).to_string())).await {
        Ok(response) => {
            let status = response.status().as_u16();
            let body = axum::body::to_bytes(response.into_body(), usize::MAX).await.unwrap();
            (status, String::from_utf8(body.to_vec()).unwrap())
        }
        Err(e) => (e.status.as_u16(), e.message),
    }
}

#[tokio::test]
async fn agents_get_only_the_models_their_manifest_allows() {
    let (a, url_a) = start_fake("a").await;
    let (b, url_b) = start_fake("b").await;
    let rig = rig(
        "access",
        &two_providers(&url_a, &url_b, "[aliases]\ndefault = [\"ma\"]\nfast = [\"mb\"]"),
    );

    // Allowed alias; a model behind another alias is not reachable by name.
    let only_default = access(&["default"], &[], 0);
    assert_eq!(ask_as(&rig.infer, &only_default, "default").await.0, 200);
    let (status, message) = ask_as(&rig.infer, &only_default, "fast").await;
    assert_eq!((status, message.as_str()), (403, "this agent may not use model 'fast'"));
    assert_eq!(ask_as(&rig.infer, &only_default, "mb").await.0, 403);
    assert_eq!(b.served.load(Ordering::SeqCst), 0, "a refused request reaches no provider");

    // An override: the agent asks for `default` and gets `fast`.
    let remapped = access(&["fast"], &[("default", "fast")], 0);
    let (status, body) = ask_as(&rig.infer, &remapped, "default").await;
    assert_eq!(status, 200);
    assert!(body.contains("from b"), "{body}");

    // No permissions at all.
    assert_eq!(ask_as(&rig.infer, &access(&[], &[], 0), "default").await.0, 403);

    let denied: Vec<_> =
        rig.bus.since(0, 100).into_iter().filter(|e| e.kind == "inference.denied").collect();
    assert_eq!(denied.len(), 3);
    assert_eq!(denied[0].agent.as_deref(), Some("worker"));
    assert_eq!(a.served.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn token_budget_stops_an_agent_once_used_up() {
    let (a, url_a) = start_fake("a").await;
    let rig = rig("budget", &two_providers(&url_a, &url_a, "[aliases]\ndefault = [\"ma\"]"));
    // Each answer from the stand-in costs 5 + 7 = 12 tokens.
    let limited = access(&["default"], &[], 20);
    assert_eq!(ask_as(&rig.infer, &limited, "default").await.0, 200);
    assert_eq!(limited.spent.load(Ordering::SeqCst), 12);
    assert_eq!(
        ask_as(&rig.infer, &limited, "default").await.0,
        200,
        "12 of 20 used: still allowed"
    );
    assert_eq!(limited.spent.load(Ordering::SeqCst), 24);
    let (status, message) = ask_as(&rig.infer, &limited, "default").await;
    assert_eq!((status, message.as_str()), (429, "token budget used up (24 of 20)"));
    assert_eq!(a.served.load(Ordering::SeqCst), 2);

    // Another agent's budget is its own; no budget means no limit.
    let other = access(&["default"], &[], 0);
    for _ in 0..3 {
        assert_eq!(ask_as(&rig.infer, &other, "default").await.0, 200);
    }
    assert_eq!(other.spent.load(Ordering::SeqCst), 36);
}

/// Send raw bytes to an agent proxy and return everything it answers.
async fn through_proxy(rig: &Rig, models: Option<Arc<Access>>, request: String) -> String {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let store =
        crate::store::Store::open(&rig.dir.join("store.db"), rig.infer.clone(), rig.bus.clone())
            .unwrap();
    let services = Arc::new(crate::proxy::Services {
        infer: rig.infer.clone(),
        models,
        store,
        store_access: crate::store::Access {
            read: vec!["notes".into()],
            write: vec!["notes".into()],
        },
        peers: crate::peers::Peers::load(
            rig.dir.join("peers.toml"),
            rig.infer.clone(),
            rig.bus.clone(),
        )
        .unwrap(),
        peers_allow: Vec::new(),
    });
    let proxy = tokio::spawn(crate::proxy::serve(
        listener,
        Vec::new(),
        rig.bus.clone(),
        "worker".into(),
        Some(services),
    ));
    let mut client = tokio::net::TcpStream::connect(address).await.unwrap();
    client.write_all(request.as_bytes()).await.unwrap();
    let mut reply = String::new();
    client.read_to_string(&mut reply).await.unwrap();
    proxy.abort();
    reply
}

fn post_chat(body: &Value) -> String {
    let body = body.to_string();
    format!(
        "POST http://aether/v1/chat/completions HTTP/1.1\r\nHost: aether\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
}

#[tokio::test]
async fn agent_proxy_serves_the_model_endpoint() {
    let (a, url_a) = start_fake("a").await;
    let rig = rig("proxy-models", &two_providers(&url_a, &url_a, "[aliases]\ndefault = [\"ma\"]"));
    let allowed = access(&["default"], &[], 0);

    let reply = through_proxy(&rig, Some(allowed.clone()), post_chat(&hello("default"))).await;
    assert!(reply.starts_with("HTTP/1.1 200 OK\r\n"), "{reply}");
    assert!(reply.contains("Connection: close\r\n") && reply.contains("from a"), "{reply}");
    assert_eq!(allowed.spent.load(Ordering::SeqCst), 12);
    let event = rig.bus.since(0, 10).pop().unwrap();
    assert_eq!(
        (event.kind.as_str(), event.agent.as_deref()),
        ("inference.completed", Some("worker"))
    );

    // Streamed replies pass through as they come.
    let mut streaming = hello("default");
    streaming["stream"] = json!(true);
    let reply = through_proxy(&rig, Some(allowed.clone()), post_chat(&streaming)).await;
    assert!(
        reply.contains("text/event-stream") && reply.trim_end().ends_with("data: [DONE]"),
        "{reply}"
    );

    // The model list shows what the agent may ask for.
    let list = "GET http://aether/v1/models HTTP/1.1\r\nHost: aether\r\n\r\n".to_owned();
    let reply = through_proxy(&rig, Some(allowed.clone()), list).await;
    assert!(
        reply.starts_with("HTTP/1.1 200 OK") && reply.contains("\"id\":\"default\""),
        "{reply}"
    );

    // Refusals: a model that is not allowed, no access at all, bad requests.
    let reply = through_proxy(&rig, Some(allowed.clone()), post_chat(&hello("ma"))).await;
    assert!(
        reply.starts_with("HTTP/1.1 403 Forbidden") && reply.contains("may not use"),
        "{reply}"
    );
    let reply = through_proxy(&rig, None, post_chat(&hello("default"))).await;
    assert!(
        reply.starts_with("HTTP/1.1 403 Forbidden") && reply.contains("no model access"),
        "{reply}"
    );
    let no_length = "POST http://aether/v1/chat/completions HTTP/1.1\r\nHost: aether\r\n\r\n{}";
    let reply = through_proxy(&rig, Some(allowed.clone()), no_length.to_owned()).await;
    assert!(reply.starts_with("HTTP/1.1 411"), "{reply}");
    let elsewhere = "GET http://aether/v1/tokens HTTP/1.1\r\nHost: aether\r\n\r\n".to_owned();
    let reply = through_proxy(&rig, Some(allowed), elsewhere).await;
    assert!(reply.starts_with("HTTP/1.1 404"), "{reply}");
    assert_eq!(a.served.load(Ordering::SeqCst), 2);

    // The store is reached the same way, under the agent's namespaces,
    // with or without model access.
    let put = "PUT http://aether/v1/store/entries/notes/a.txt HTTP/1.1\r\nHost: aether\r\n\
               Content-Length: 5\r\n\r\nhello";
    let reply = through_proxy(&rig, None, put.to_owned()).await;
    assert!(reply.starts_with("HTTP/1.1 200 OK\r\n") && reply.contains("\"bytes\":5"), "{reply}");
    let get = "GET http://aether/v1/store/entries/notes/a.txt HTTP/1.1\r\nHost: aether\r\n\r\n";
    let reply = through_proxy(&rig, None, get.to_owned()).await;
    assert!(reply.contains("Content-Length: 5\r\n") && reply.ends_with("\r\n\r\nhello"), "{reply}");
    let reply = through_proxy(&rig, None, get.replace("notes", "secret")).await;
    assert!(
        reply.starts_with("HTTP/1.1 403 Forbidden") && reply.contains("may not read"),
        "{reply}"
    );
    let reply = through_proxy(&rig, None, put.replace("Content-Length: 5\r\n", "")).await;
    assert!(reply.starts_with("HTTP/1.1 411"), "{reply}");
    let status = "GET http://aether/v1/store HTTP/1.1\r\nHost: aether\r\n\r\n";
    let reply = through_proxy(&rig, None, status.to_owned()).await;
    assert!(reply.starts_with("HTTP/1.1 403"), "the store's status is the operator's: {reply}");
    let near = "GET http://aether/v1/storefront HTTP/1.1\r\nHost: aether\r\n\r\n";
    let reply = through_proxy(&rig, Some(access(&["default"], &[], 0)), near.to_owned()).await;
    assert!(reply.starts_with("HTTP/1.1 404"), "{reply}");
}

#[tokio::test]
async fn embeddings_are_routed_metered_and_refused_where_they_cannot_work() {
    let (a, url_a) = start_fake("a").await;
    let (_claude, url_c) = start_fake_anthropic().await;
    let config = format!(
        r#"
[providers.pa]
kind = "openai"
base_url = "{url_a}"
[providers.pc]
kind = "anthropic"
base_url = "{url_c}"
[providers.here]
kind = "local"
[models.ma]
provider = "pa"
name = "embedder-1"
[models.mc]
provider = "pc"
name = "claude-x"
[models.chatty]
provider = "here"
name = "chat.gguf"
[aliases]
embed = ["mc", "chatty", "ma"]
"#
    );
    let rig = rig("embeddings", &config);

    // The alias `embed` is the default; providers that cannot embed are
    // passed over.
    let caller = Caller { agent: None, priority: TaskPriority::NpuInfer, access: None };
    let body = json!({ "input": ["red apple", "green pear"] }).to_string();
    let response = rig.infer.embeddings(caller, body.into()).await.ok().unwrap();
    assert_eq!(response.status(), 200);
    let reply = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
    let reply: Value = serde_json::from_slice(&reply).unwrap();
    assert_eq!(reply["data"].as_array().unwrap().len(), 2);
    assert_eq!(a.seen.lock().unwrap()[0].0, "embedder-1");

    let events = rig.bus.since(0, 100);
    let done = events.iter().find(|e| e.kind == "inference.completed").unwrap();
    assert_eq!(done.data["endpoint"], "embeddings");
    assert_eq!(
        (done.data["input_tokens"].as_u64(), done.data["output_tokens"].as_u64()),
        (Some(6), Some(0))
    );
    let failed: Vec<&str> = events
        .iter()
        .filter(|e| e.kind == "inference.failed")
        .map(|e| e.data["error"].as_str().unwrap())
        .collect();
    assert_eq!(
        failed,
        [
            "this provider has no embeddings",
            "not declared as an embedding model (embedding = true)"
        ]
    );

    // The helper returns vectors in input order, from one model only.
    let vectors = rig
        .infer
        .embed("ma", &["red apple", "green pear"], TaskPriority::Background)
        .await
        .unwrap();
    assert_eq!(vectors, [fake_embedding("red apple", 1), fake_embedding("green pear", 1)]);
    let error = rig.infer.embed("mc", &["x"], TaskPriority::Background).await.unwrap_err();
    assert!(error.contains("no embeddings"), "{error}");
    a.fail_with.store(400, Ordering::SeqCst);
    let error = rig.infer.embed("ma", &["x"], TaskPriority::Background).await.unwrap_err();
    assert!(error.contains("400") && error.contains("provider says no"), "{error}");
}
