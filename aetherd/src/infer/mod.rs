//! Inference router: one OpenAI-compatible endpoint in front of every model.
//!
//! A request names an alias (or a model). The router resolves it against
//! the registry as it is at that moment, waits for a slot at the provider
//! in priority order, forwards the request, and streams the answer back.
//! If a model is unavailable the next one in the alias's chain is tried.
//!
//! Switching an alias swaps the registry atomically: requests already in
//! flight finish on the model they started with, the next request uses
//! the new one, and nothing is restarted.
//!
//! Each request ends with exactly one `inference.completed` or
//! `inference.failed` event carrying its timings, token counts and cost.

pub mod anthropic;
pub mod gate;
pub mod local;
pub mod registry;

use std::collections::HashMap;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::{Arc, Mutex, RwLock};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use aether_core::scheduler::TaskPriority;
use axum::body::{Body, Bytes};
use axum::http::{header, HeaderValue, Request, Response, StatusCode};
use http_body::{Body as HttpBody, Frame};
use hyper_rustls::HttpsConnector;
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::client::legacy::Client;
use hyper_util::rt::TokioExecutor;
use serde_json::{json, Value};

use crate::events::EventBus;
use anthropic::StreamTranslator;
use gate::{Gate, Permit};
use registry::{Kind, Registry, Target};

/// Largest request body accepted (images are sent inline as base64).
pub const MAX_REQUEST_BYTES: usize = 32 << 20;
/// How long a provider may take to start answering.
const RESPONSE_TIMEOUT: Duration = Duration::from_secs(300);
/// End of the response kept to read the token counts from.
const TAIL_BYTES: usize = 16 * 1024;
/// Largest complete (non-streamed) reply held in memory for translation.
const MAX_TRANSLATED_BYTES: usize = 32 << 20;
const CA_BUNDLE: &str = "/etc/ssl/certs/ca-certificates.crt";

pub type HttpClient = Client<HttpsConnector<HttpConnector>, Body>;

pub struct InferError {
    pub status: StatusCode,
    pub message: String,
}

impl InferError {
    fn new(status: StatusCode, message: impl Into<String>) -> Self {
        Self { status, message: message.into() }
    }
}

/// Which kind of request is being served.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Endpoint {
    Chat,
    Embeddings,
}

impl Endpoint {
    fn name(self) -> &'static str {
        match self {
            Self::Chat => "chat",
            Self::Embeddings => "embeddings",
        }
    }
}

/// Who is asking, for accounting and ordering.
pub struct Caller {
    pub agent: Option<String>,
    pub priority: TaskPriority,
    /// Limits on what the caller may use; `None` means no limits.
    pub access: Option<Arc<Access>>,
}

/// An agent's model permissions, from its manifest, and what it has used.
#[derive(Default)]
pub struct Access {
    /// Aliases or models the agent may use.
    pub allow: Vec<String>,
    /// Name the agent asks for -> the name used instead.
    pub map: std::collections::BTreeMap<String, String>,
    /// Tokens (input plus output) allowed in total; 0 means no limit.
    pub budget: u64,
    /// Tokens used so far. Counted when a request ends, so requests running
    /// at the same time can together overshoot the budget once.
    pub spent: std::sync::atomic::AtomicU64,
}

pub struct Inference {
    registry: RwLock<Arc<Registry>>,
    /// Serialises configuration changes (read, modify, save, swap).
    update: Mutex<()>,
    gates: Mutex<HashMap<String, (u32, Arc<Gate>)>>,
    client: HttpClient,
    /// Model servers on this machine.
    pub local: Arc<local::Local>,
    bus: Arc<EventBus>,
    config_path: PathBuf,
    secrets_dir: PathBuf,
    node: String,
}

impl Inference {
    /// Load the registry from `config_path` (missing means empty).
    pub fn load(
        bus: Arc<EventBus>,
        config_path: PathBuf,
        secrets_dir: PathBuf,
        node: String,
        local: local::Config,
    ) -> Result<Self, String> {
        let registry = match std::fs::read_to_string(&config_path) {
            Ok(text) => {
                Registry::parse(&text).map_err(|e| format!("{}: {e}", config_path.display()))?
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Registry::default(),
            Err(e) => return Err(format!("{}: {e}", config_path.display())),
        };
        let client = build_client()?;
        Ok(Self {
            registry: RwLock::new(Arc::new(registry)),
            update: Mutex::new(()),
            gates: Mutex::new(HashMap::new()),
            local: local::Local::new(local, bus.clone(), client.clone()),
            client,
            bus,
            config_path,
            secrets_dir,
            node,
        })
    }

    /// The registry as it is now. Callers keep using the copy they took.
    pub fn registry(&self) -> Arc<Registry> {
        self.registry.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Replace the whole registry.
    pub fn set_registry(&self, next: Registry) -> Result<(), String> {
        let _guard = self.update.lock().unwrap_or_else(|e| e.into_inner());
        self.commit(next)
    }

    /// Point an alias at a new chain of models.
    pub fn set_alias(&self, alias: &str, chain: Vec<String>) -> Result<(), String> {
        let _guard = self.update.lock().unwrap_or_else(|e| e.into_inner());
        let next = self.registry().with_alias(alias, chain.clone())?;
        self.commit(next)?;
        self.bus.emit("model.alias_changed", None, json!({ "alias": alias, "models": chain }));
        Ok(())
    }

    /// Save first, then swap: a change that cannot be saved does not apply.
    fn commit(&self, next: Registry) -> Result<(), String> {
        next.validate()?;
        if let Some(dir) = self.config_path.parent() {
            std::fs::create_dir_all(dir).map_err(|e| format!("save configuration: {e}"))?;
        }
        let tmp = self.config_path.with_extension("tmp");
        std::fs::write(&tmp, next.to_toml())
            .and_then(|()| std::fs::rename(&tmp, &self.config_path))
            .map_err(|e| format!("save configuration: {e}"))?;
        *self.registry.write().unwrap_or_else(|e| e.into_inner()) = Arc::new(next);
        Ok(())
    }

    /// Store a provider's API key. Only its name is ever reported back.
    pub fn set_secret(&self, name: &str, value: &str) -> Result<(), String> {
        let value = value.trim();
        if !registry::valid_id(name) {
            return Err("invalid secret name".into());
        }
        if value.is_empty() || value.contains(|c: char| c.is_control()) {
            return Err("secret must be one line of printable text".into());
        }
        crate::auth::write_private_dir(&self.secrets_dir)
            .and_then(|()| {
                crate::auth::write_private(&self.secrets_dir.join(name), value.as_bytes())
            })
            .map_err(|e| format!("save secret: {e}"))
    }

    /// The HTTP client, shared with everything else that calls out.
    pub fn client(&self) -> &HttpClient {
        &self.client
    }

    pub fn secret(&self, name: &str) -> Result<String, String> {
        std::fs::read_to_string(self.secrets_dir.join(name))
            .map(|s| s.trim().to_owned())
            .map_err(|_| format!("no key stored for '{name}'"))
    }

    fn gate(&self, target: &Target) -> Arc<Gate> {
        let mut gates = self.gates.lock().unwrap_or_else(|e| e.into_inner());
        let slots = target.provider.max_concurrent;
        match gates.get(&target.provider_id) {
            Some((size, gate)) if *size == slots => gate.clone(),
            // New provider, or its limit changed: requests already admitted
            // keep the old gate until they finish.
            _ => {
                let gate = Gate::new(slots);
                gates.insert(target.provider_id.clone(), (slots, gate.clone()));
                gate
            }
        }
    }

    /// Serve one chat-completion request.
    pub async fn chat(
        self: &Arc<Self>,
        caller: Caller,
        body: Bytes,
    ) -> Result<Response<Body>, InferError> {
        self.serve(Endpoint::Chat, caller, body).await
    }

    /// Serve one embeddings request (OpenAI format; `model` defaults to
    /// the alias `embed`).
    pub async fn embeddings(
        self: &Arc<Self>,
        caller: Caller,
        body: Bytes,
    ) -> Result<Response<Body>, InferError> {
        self.serve(Endpoint::Embeddings, caller, body).await
    }

    /// Embed `inputs` with one model (no fallback: vectors from different
    /// models cannot be compared). One vector per input, in order.
    pub async fn embed(
        self: &Arc<Self>,
        model: &str,
        inputs: &[&str],
        priority: TaskPriority,
    ) -> Result<Vec<Vec<f32>>, String> {
        let body = json!({ "model": model, "input": inputs }).to_string();
        let caller = Caller { agent: None, priority, access: None };
        let response = self.embeddings(caller, body.into()).await.map_err(|e| e.message)?;
        let status = response.status();
        let reply = axum::body::to_bytes(response.into_body(), MAX_TRANSLATED_BYTES)
            .await
            .map_err(|e| format!("embedding reply: {e}"))?;
        let reply: Value =
            serde_json::from_slice(&reply).map_err(|_| format!("embedding reply ({status})"))?;
        if !status.is_success() {
            let why = reply["error"]["message"].as_str().unwrap_or("no details");
            return Err(format!("model '{model}' answered {status}: {why}"));
        }
        let mut vectors = vec![Vec::new(); inputs.len()];
        for item in reply["data"].as_array().map(Vec::as_slice).unwrap_or_default() {
            let slot = item["index"].as_u64().and_then(|i| vectors.get_mut(i as usize));
            let values = item["embedding"].as_array();
            if let (Some(slot), Some(values)) = (slot, values) {
                *slot = values.iter().map(|v| v.as_f64().unwrap_or(0.0) as f32).collect();
            }
        }
        let dim = vectors.first().map_or(0, Vec::len);
        if dim == 0 || vectors.iter().any(|v| v.len() != dim) {
            return Err(format!("model '{model}' returned no usable embeddings"));
        }
        Ok(vectors)
    }

    async fn serve(
        self: &Arc<Self>,
        endpoint: Endpoint,
        caller: Caller,
        body: Bytes,
    ) -> Result<Response<Body>, InferError> {
        let mut request: Value = serde_json::from_slice(&body)
            .map_err(|e| InferError::new(StatusCode::BAD_REQUEST, format!("request body: {e}")))?;
        if !request.is_object() {
            return Err(InferError::new(StatusCode::BAD_REQUEST, "request body must be an object"));
        }
        let fallback = if endpoint == Endpoint::Chat { "default" } else { "embed" };
        let mut asked = request["model"].as_str().unwrap_or(fallback).to_owned();
        let stream = endpoint == Endpoint::Chat && request["stream"].as_bool().unwrap_or(false);
        if let Some(access) = &caller.access {
            if let Some(instead) = access.map.get(&asked) {
                asked = instead.clone();
            }
            let spent = access.spent.load(std::sync::atomic::Ordering::Relaxed);
            let denied = if !access.allow.contains(&asked) {
                Some((StatusCode::FORBIDDEN, format!("this agent may not use model '{asked}'")))
            } else if access.budget > 0 && spent >= access.budget {
                let message = format!("token budget used up ({spent} of {})", access.budget);
                Some((StatusCode::TOO_MANY_REQUESTS, message))
            } else {
                None
            };
            if let Some((status, message)) = denied {
                self.bus.emit(
                    "inference.denied",
                    caller.agent.as_deref(),
                    json!({ "alias": asked, "reason": message }),
                );
                return Err(InferError::new(status, message));
            }
        }
        let chain = self.registry().resolve(&asked).ok_or_else(|| {
            InferError::new(StatusCode::NOT_FOUND, format!("no model or alias named '{asked}'"))
        })?;
        if stream {
            // Ask for token counts at the end of the stream.
            request["stream_options"]["include_usage"] = Value::Bool(true);
        }

        let arrived = Instant::now();
        let mut last_error = InferError::new(StatusCode::BAD_GATEWAY, "no model available");
        for target in chain {
            let Some(permit) = self.gate(&target).acquire(caller.priority).await else {
                last_error =
                    InferError::new(StatusCode::TOO_MANY_REQUESTS, "too many requests waiting");
                continue;
            };
            let meter = Meter {
                bus: self.bus.clone(),
                agent: caller.agent.clone(),
                asked: asked.clone(),
                target: target.clone(),
                endpoint,
                node: self.node.clone(),
                access: caller.access.clone(),
                stream,
                priority: caller.priority,
                arrived,
                admitted: Instant::now(),
                first_byte: None,
                status: 0,
                tail: Vec::new(),
                done: false,
            };
            request["model"] = Value::String(target.model.name.clone());
            // A model server on this machine serves either chat or
            // embeddings, as its model is declared.
            let embeds = endpoint == Endpoint::Embeddings;
            let unfit = match target.provider.kind {
                Kind::Anthropic if embeds => Some("this provider has no embeddings"),
                Kind::Local if embeds && !target.model.embedding => {
                    Some("not declared as an embedding model (embedding = true)")
                }
                Kind::Local if !embeds && target.model.embedding => {
                    Some("an embedding model cannot chat")
                }
                _ => None,
            };
            if let Some(reason) = unfit {
                meter.fail(reason);
                last_error = InferError::new(
                    StatusCode::BAD_REQUEST,
                    format!("model '{}': {reason}", target.model_id),
                );
                continue;
            }
            // A local model is loaded first if it is not already.
            let lease = match target.provider.kind {
                Kind::Local => match self.local.ensure(&target).await {
                    Ok(lease) => Some(lease),
                    Err(error) => {
                        meter.fail(&error);
                        last_error = InferError::new(
                            StatusCode::BAD_GATEWAY,
                            format!("model '{}': {error}", target.model_id),
                        );
                        continue;
                    }
                },
                _ => None,
            };
            let base_url =
                lease.as_ref().map_or(target.provider.base_url.as_str(), |l| l.base_url());
            let outgoing = match target.provider.kind {
                Kind::Openai | Kind::Local => Ok(request.clone()),
                Kind::Anthropic => anthropic::request(&request, &target.model.name),
            };
            let outgoing = match outgoing {
                Ok(outgoing) => outgoing,
                Err(reason) => {
                    // This provider cannot express the request; another
                    // model in the chain may.
                    meter.fail(&reason);
                    last_error = InferError::new(
                        StatusCode::BAD_REQUEST,
                        format!("model '{}': {reason}", target.model_id),
                    );
                    continue;
                }
            };
            match self.send(&target, endpoint, base_url, &outgoing).await {
                Ok(response) if !retryable(response.status()) => {
                    return Ok(metered(response, meter, permit, lease));
                }
                Ok(response) => {
                    let status = response.status();
                    last_error = InferError::new(
                        StatusCode::BAD_GATEWAY,
                        format!("model '{}' answered {status}", target.model_id),
                    );
                    meter.fail(&format!("status {}", status.as_u16()));
                }
                Err(error) => {
                    meter.fail(&error);
                    last_error = InferError::new(
                        StatusCode::BAD_GATEWAY,
                        format!("model '{}': {error}", target.model_id),
                    );
                }
            }
        }
        Err(last_error)
    }

    async fn send(
        &self,
        target: &Target,
        endpoint: Endpoint,
        base_url: &str,
        request: &Value,
    ) -> Result<Response<hyper::body::Incoming>, String> {
        let body = serde_json::to_vec(request).map_err(|e| format!("encode request: {e}"))?;
        let (path, key_header, key_prefix) = match target.provider.kind {
            Kind::Openai | Kind::Local if endpoint == Endpoint::Embeddings => {
                ("embeddings", header::AUTHORIZATION, "Bearer ")
            }
            Kind::Openai | Kind::Local => ("chat/completions", header::AUTHORIZATION, "Bearer "),
            Kind::Anthropic => ("messages", header::HeaderName::from_static("x-api-key"), ""),
        };
        let mut builder = Request::post(format!("{base_url}/{path}"))
            .header(header::CONTENT_TYPE, "application/json");
        if target.provider.kind == Kind::Anthropic {
            builder = builder.header("anthropic-version", anthropic::VERSION);
        }
        if let Some(name) = &target.provider.secret {
            let mut value = HeaderValue::from_str(&format!("{key_prefix}{}", self.secret(name)?))
                .map_err(|_| format!("key '{name}' contains invalid characters"))?;
            value.set_sensitive(true);
            builder = builder.header(key_header, value);
        }
        let outgoing = builder.body(Body::from(body)).map_err(|e| format!("build request: {e}"))?;
        match tokio::time::timeout(RESPONSE_TIMEOUT, self.client.request(outgoing)).await {
            Ok(Ok(response)) => Ok(response),
            Ok(Err(e)) => Err(format!("cannot reach provider: {e}")),
            Err(_) => Err("provider did not answer in time".into()),
        }
    }
}

/// Failures worth trying the next model for: the provider is down,
/// overloaded or rate-limiting. Other errors are the request's own fault
/// and would fail the same way anywhere.
fn retryable(status: StatusCode) -> bool {
    status.is_server_error() || status == StatusCode::TOO_MANY_REQUESTS
}

fn build_client() -> Result<HttpClient, String> {
    use rustls::pki_types::pem::PemObject;
    use rustls::pki_types::CertificateDer;

    let mut roots = rustls::RootCertStore::empty();
    // Without the bundle, HTTPS providers fail with a certificate error;
    // plain-HTTP providers on the local network still work.
    if let Ok(certs) = CertificateDer::pem_file_iter(CA_BUNDLE) {
        roots.add_parsable_certificates(certs.flatten());
    }
    #[allow(deprecated)] // see auth::tls_config
    let provider = rustls::crypto::ring::default_provider();
    let tls = rustls::ClientConfig::builder_with_provider(Arc::new(provider))
        .with_safe_default_protocol_versions()
        .map_err(|e| format!("TLS versions: {e}"))?
        .with_root_certificates(roots)
        .with_no_client_auth();
    let connector = hyper_rustls::HttpsConnectorBuilder::new()
        .with_tls_config(tls)
        .https_or_http()
        .enable_http1()
        .build();
    Ok(Client::builder(TokioExecutor::new())
        .pool_idle_timeout(Duration::from_secs(60))
        .pool_max_idle_per_host(8)
        .build(connector))
}

/// Per-request measurements; emits the request's single event.
struct Meter {
    bus: Arc<EventBus>,
    agent: Option<String>,
    asked: String,
    target: Target,
    endpoint: Endpoint,
    node: String,
    access: Option<Arc<Access>>,
    stream: bool,
    priority: TaskPriority,
    arrived: Instant,
    admitted: Instant,
    first_byte: Option<Instant>,
    status: u16,
    tail: Vec<u8>,
    done: bool,
}

impl Meter {
    fn base(&self) -> Value {
        json!({
            "alias": self.asked,
            "model": self.target.model_id,
            "provider": self.target.provider_id,
            "endpoint": self.endpoint.name(),
            "node": self.node,
            "stream": self.stream,
            "priority": format!("{:?}", self.priority).to_lowercase(),
            "queue_ms": self.admitted.duration_since(self.arrived).as_millis() as u64,
        })
    }

    fn fail(mut self, error: &str) {
        self.done = true;
        let mut data = self.base();
        data["error"] = Value::String(error.to_owned());
        self.bus.emit("inference.failed", self.agent.as_deref(), data);
    }

    fn observe(&mut self, chunk: &[u8]) {
        self.first_byte.get_or_insert_with(Instant::now);
        self.tail.extend_from_slice(chunk);
        if self.tail.len() > 2 * TAIL_BYTES {
            let cut = self.tail.len() - TAIL_BYTES;
            self.tail.drain(..cut);
        }
    }

    /// `complete` is false when the client went away before the end.
    fn finish(&mut self, complete: bool) {
        if std::mem::replace(&mut self.done, true) {
            return;
        }
        let now = Instant::now();
        let mut data = self.base();
        data["status"] = json!(self.status);
        data["total_ms"] = json!(now.duration_since(self.arrived).as_millis() as u64);
        if let Some(first) = self.first_byte {
            data["first_byte_ms"] = json!(first.duration_since(self.admitted).as_millis() as u64);
        }
        if let Some((input, output)) = usage(&self.tail, self.endpoint == Endpoint::Embeddings) {
            if let Some(access) = &self.access {
                access.spent.fetch_add(input + output, std::sync::atomic::Ordering::Relaxed);
            }
            data["input_tokens"] = json!(input);
            data["output_tokens"] = json!(output);
            data["cost_usd"] = json!(self.target.model.cost(input, output));
            // A streamed reply is generated from its first byte on. A
            // complete reply arrives all at once after it was generated,
            // so its time runs from when the request was sent.
            let generating = match self.first_byte {
                Some(first) if self.stream => now.duration_since(first),
                _ => now.duration_since(self.admitted),
            };
            if output > 0 && generating > Duration::ZERO {
                let rate = output as f64 / generating.as_secs_f64();
                data["tokens_per_s"] = json!((rate * 10.0).round() / 10.0);
            }
        }
        let ok = complete && (200..300).contains(&self.status);
        if !complete {
            data["error"] = json!("client disconnected");
        }
        let kind = if ok { "inference.completed" } else { "inference.failed" };
        self.bus.emit(kind, self.agent.as_deref(), data);
    }
}

/// Input and output token counts from the last `"usage"` object in a
/// response (a JSON document or a server-sent event stream).
fn usage(tail: &[u8], embeddings: bool) -> Option<(u64, u64)> {
    const KEY: &[u8] = b"\"usage\":";
    let mut end = tail.len();
    // Later chunks of a stream may carry `"usage":null`; search backwards
    // for the last one that is an object.
    while let Some(at) = tail[..end].windows(KEY.len()).rposition(|w| w == KEY) {
        let mut values = serde_json::Deserializer::from_slice(&tail[at + KEY.len()..]).into_iter();
        if let Some(Ok(Value::Object(usage))) = values.next() {
            let count = |key: &str| usage.get(key).and_then(Value::as_u64);
            // Embedding replies have no output tokens.
            let output = count("completion_tokens").or(embeddings.then_some(0));
            return Some((count("prompt_tokens")?, output?));
        }
        end = at;
    }
    None
}

/// Wrap a provider's response so that its body is measured as it streams
/// through and the provider slot is held until it ends.
fn metered(
    response: Response<hyper::body::Incoming>,
    mut meter: Meter,
    permit: Permit,
    lease: Option<local::Lease>,
) -> Response<Body> {
    let (mut parts, body) = response.into_parts();
    meter.status = parts.status.as_u16();
    // The body is re-framed on the way out.
    for name in [header::CONNECTION, header::TRANSFER_ENCODING, header::CONTENT_LENGTH] {
        parts.headers.remove(name);
    }
    let translate = match meter.target.provider.kind {
        Kind::Openai | Kind::Local => Translate::No,
        Kind::Anthropic if meter.stream && parts.status.is_success() => {
            Translate::Stream(StreamTranslator::new(crate::events::now_ms() / 1000))
        }
        // Complete replies, and errors (never streamed), are translated whole.
        Kind::Anthropic => Translate::Whole(Vec::new()),
    };
    Response::from_parts(
        parts,
        Body::new(Metered { inner: body, meter, translate, _permit: permit, _lease: lease }),
    )
}

/// How a provider's reply becomes the chat-completions format.
enum Translate {
    /// Already in that format.
    No,
    Stream(StreamTranslator),
    /// Collected here, translated when it ends.
    Whole(Vec<u8>),
    /// The translated end of the reply has been sent.
    Done,
}

struct Metered {
    inner: hyper::body::Incoming,
    meter: Meter,
    translate: Translate,
    _permit: Permit,
    /// Keeps a local model loaded until the reply has been delivered.
    _lease: Option<local::Lease>,
}

/// A complete provider reply (or error) in the chat-completions format.
fn translate_whole(reply: &[u8], status: u16) -> Vec<u8> {
    let translated = if !(200..300).contains(&status) {
        anthropic::error(reply, status)
    } else {
        match serde_json::from_slice::<Value>(reply) {
            Ok(reply) => anthropic::response(&reply, crate::events::now_ms() / 1000),
            Err(_) => json!({ "error": {
                "message": "the provider's reply could not be read",
                "type": "api_error", "param": null, "code": null,
            }}),
        }
    };
    translated.to_string().into_bytes()
}

impl HttpBody for Metered {
    type Data = Bytes;
    type Error = hyper::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, hyper::Error>>> {
        let this = &mut *self;
        // Translation can consume a frame without producing one; keep
        // reading until there is something to hand on.
        loop {
            if matches!(this.translate, Translate::Done) {
                this.meter.finish(true);
                return Poll::Ready(None);
            }
            let out = match std::task::ready!(Pin::new(&mut this.inner).poll_frame(cx)) {
                Some(Err(e)) => {
                    this.meter.finish(false);
                    return Poll::Ready(Some(Err(e)));
                }
                Some(Ok(frame)) => match (&mut this.translate, frame.data_ref()) {
                    (Translate::No, data) => {
                        if let Some(data) = data {
                            this.meter.observe(data);
                        }
                        return Poll::Ready(Some(Ok(frame)));
                    }
                    (Translate::Stream(translator), Some(data)) => translator.feed(data),
                    (Translate::Whole(reply), Some(data)) => {
                        // Past the limit the reply is cut, fails to parse
                        // and is reported as unreadable.
                        let room = MAX_TRANSLATED_BYTES.saturating_sub(reply.len());
                        reply.extend_from_slice(&data[..data.len().min(room)]);
                        continue;
                    }
                    _ => continue, // trailers
                },
                None => match std::mem::replace(&mut this.translate, Translate::Done) {
                    Translate::Stream(mut translator) => translator.end(),
                    Translate::Whole(reply) => translate_whole(&reply, this.meter.status),
                    Translate::No | Translate::Done => Vec::new(),
                },
            };
            if !out.is_empty() {
                this.meter.observe(&out);
                return Poll::Ready(Some(Ok(Frame::data(Bytes::from(out)))));
            }
        }
    }
}

impl Drop for Metered {
    fn drop(&mut self) {
        // Reached without `finish` only if the client stopped reading.
        self.meter.finish(false);
    }
}

#[cfg(test)]
pub(crate) mod tests;
