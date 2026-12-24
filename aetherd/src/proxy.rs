//! Egress proxy: the only way out of an agent's network namespace.
//!
//! Each agent runs in a network namespace that contains nothing but a
//! loopback interface. A listening socket created inside that namespace is
//! handed to aetherd, which serves HTTP proxy requests on it and connects
//! onward from the host side only when the agent's manifest allows the
//! destination. There are no virtual interfaces and no firewall rules to
//! keep in step with the manifest.
//!
//! Supports `CONNECT host:port` (for TLS) and plain absolute-URI requests.
//!
//! One destination never leaves the machine: `http://aether/v1/...` is the
//! machine itself. Model requests are answered here by the inference router
//! under the agent's own model permissions and token budget, and requests
//! under `/v1/store` by the semantic store under its namespace permissions.

use std::sync::Arc;
use std::time::Duration;

use aether_core::scheduler::TaskPriority;
use axum::body::Bytes;
use http_body::Body as _;
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::Semaphore;
use tokio::time::timeout;

use crate::events::EventBus;
use crate::infer::{Access, Caller, Inference, MAX_REQUEST_BYTES};
use crate::manifest::{allows, split_host_port, HostRule};
use crate::peers::Peers;
use crate::store::{Store, MAX_ENTRY_BYTES};

/// Host name of the machine's own model endpoint, as agents see it.
pub const MODEL_HOST: &str = "aether";

/// The machine's own services as one agent may use them.
pub struct Services {
    pub infer: Arc<Inference>,
    /// Model permissions; `None` when the manifest allows no model.
    pub models: Option<Arc<Access>>,
    pub store: Arc<Store>,
    pub store_access: crate::store::Access,
    pub peers: Arc<Peers>,
    /// The peers the manifest lists.
    pub peers_allow: Vec<String>,
}

/// Port the proxy listens on inside every agent's namespace.
pub const PORT: u16 = 3128;
const MAX_HEAD: usize = 8192;
const MAX_CONNECTIONS: usize = 64;
const IO_TIMEOUT: Duration = Duration::from_secs(10);

#[derive(Debug, PartialEq, Eq)]
pub struct Target {
    pub host: String,
    pub port: u16,
    /// True for `CONNECT`: reply 200, then relay bytes untouched.
    pub tunnel: bool,
    /// For plain requests: the request head to send upstream.
    pub head: Vec<u8>,
}

/// Parse a proxy request head (everything up to and including the blank line).
pub fn parse_head(head: &[u8]) -> Result<Target, &'static str> {
    let text = std::str::from_utf8(head).map_err(|_| "request is not valid UTF-8")?;
    let (request_line, headers) = text.split_once("\r\n").ok_or("missing request line")?;
    let mut parts = request_line.split(' ');
    let (Some(method), Some(target), Some(version), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Err("malformed request line");
    };
    if !version.starts_with("HTTP/1.") {
        return Err("unsupported HTTP version");
    }
    if method.eq_ignore_ascii_case("CONNECT") {
        // No default port: CONNECT must name one.
        let (host, port) = split_host_port(target, 0).ok_or("malformed CONNECT target")?;
        if port == 0 {
            return Err("CONNECT target needs a port");
        }
        return Ok(Target { host, port, tunnel: true, head: Vec::new() });
    }
    let rest =
        target.strip_prefix("http://").ok_or("only http:// URLs can be proxied without CONNECT")?;
    let (authority, path) = match rest.find('/') {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, "/"),
    };
    // Credentials in the URL are not forwarded.
    let authority = authority.rsplit_once('@').map_or(authority, |(_, a)| a);
    let (host, port) = split_host_port(authority, 80).ok_or("malformed URL host")?;

    // Rewrite to origin form and make the connection single-use, so the
    // next request on it cannot reach a different host unchecked.
    let mut out = format!("{method} {path} HTTP/1.1\r\n");
    for line in headers.split("\r\n").filter(|l| !l.is_empty()) {
        let name = line.split(':').next().unwrap_or("").trim();
        let hop = ["connection", "proxy-connection", "proxy-authorization", "keep-alive"];
        if !hop.iter().any(|h| name.eq_ignore_ascii_case(h)) {
            out.push_str(line);
            out.push_str("\r\n");
        }
    }
    out.push_str("Connection: close\r\n\r\n");
    Ok(Target { host, port, tunnel: false, head: out.into_bytes() })
}

/// Serve proxy requests for one agent until the task is aborted.
pub async fn serve(
    listener: TcpListener,
    rules: Vec<HostRule>,
    bus: Arc<EventBus>,
    agent: String,
    services: Option<Arc<Services>>,
) {
    let rules = Arc::new(rules);
    let agent = Arc::new(agent);
    let slots = Arc::new(Semaphore::new(MAX_CONNECTIONS));
    loop {
        let Ok((client, _)) = listener.accept().await else {
            // Transient accept errors (fd exhaustion): back off, keep serving.
            tokio::time::sleep(Duration::from_millis(100)).await;
            continue;
        };
        let Ok(slot) = slots.clone().try_acquire_owned() else {
            continue; // over the per-agent connection limit: drop it
        };
        let (rules, bus, agent) = (rules.clone(), bus.clone(), agent.clone());
        let services = services.clone();
        tokio::spawn(async move {
            let _slot = slot;
            let _ = handle(client, &rules, &bus, &agent, services.as_deref()).await;
        });
    }
}

async fn handle(
    mut client: TcpStream,
    rules: &[HostRule],
    bus: &EventBus,
    agent: &str,
    services: Option<&Services>,
) -> std::io::Result<()> {
    let mut buf = Vec::with_capacity(1024);
    let head_end = loop {
        if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break i + 4;
        }
        if buf.len() >= MAX_HEAD {
            return respond(&mut client, "431 Request Header Fields Too Large", "").await;
        }
        match timeout(IO_TIMEOUT, client.read_buf(&mut buf)).await {
            Ok(Ok(n)) if n > 0 => {}
            _ => return Ok(()), // closed or idle before sending a request
        }
    };
    let target = match parse_head(&buf[..head_end]) {
        Ok(t) => t,
        Err(why) => return respond(&mut client, "400 Bad Request", why).await,
    };
    if !target.tunnel && target.host == MODEL_HOST && target.port == 80 {
        return serve_local(client, &target.head, &buf[head_end..], services, agent).await;
    }
    let dest = json!({ "host": target.host, "port": target.port });
    if !allows(rules, &target.host, target.port) {
        bus.emit("net.denied", Some(agent), dest);
        return respond(&mut client, "403 Forbidden", "destination not allowed by manifest").await;
    }
    let connect = TcpStream::connect((target.host.as_str(), target.port));
    let mut upstream = match timeout(IO_TIMEOUT, connect).await {
        Ok(Ok(stream)) => stream,
        _ => {
            bus.emit("net.failed", Some(agent), dest);
            return respond(&mut client, "502 Bad Gateway", "could not reach destination").await;
        }
    };
    bus.emit("net.allowed", Some(agent), dest);
    if target.tunnel {
        client.write_all(b"HTTP/1.1 200 Connection established\r\n\r\n").await?;
    } else {
        upstream.write_all(&target.head).await?;
    }
    // Bytes the client sent after the head (request body, TLS hello).
    upstream.write_all(&buf[head_end..]).await?;
    tokio::io::copy_bidirectional(&mut client, &mut upstream).await?;
    Ok(())
}

/// Answer a request to the machine's own services. `head` is the
/// rewritten request head; `already` is what was read of the body with it.
async fn serve_local(
    mut client: TcpStream,
    head: &[u8],
    already: &[u8],
    services: Option<&Services>,
    agent: &str,
) -> std::io::Result<()> {
    let text = std::str::from_utf8(head).unwrap_or_default();
    let mut lines = text.split("\r\n");
    let mut request_line = lines.next().unwrap_or_default().split(' ');
    let (method, path) = (request_line.next().unwrap_or(""), request_line.next().unwrap_or(""));
    let header = |name: &str| {
        lines
            .clone()
            .filter_map(|line| line.split_once(':'))
            .find(|(n, _)| n.trim().eq_ignore_ascii_case(name))
            .map(|(_, value)| value.trim())
    };
    let Some(services) = services else {
        return respond_json(&mut client, "403 Forbidden", "not available to this agent").await;
    };
    let store_target = path
        .strip_prefix("/v1/store")
        .filter(|rest| rest.is_empty() || rest.starts_with('/') || rest.starts_with('?'));

    // The body, by its declared length.
    let declared = header("content-length").and_then(|v| v.parse::<usize>().ok());
    let length = match declared.filter(|_| header("transfer-encoding").is_none()) {
        Some(length) => length,
        None if !matches!(method, "POST" | "PUT") => 0,
        None => {
            return respond_json(&mut client, "411 Length Required", "send a Content-Length").await
        }
    };
    let most = if store_target.is_some() { MAX_ENTRY_BYTES } else { MAX_REQUEST_BYTES };
    if length > most {
        return respond_json(&mut client, "413 Payload Too Large", "request is too large").await;
    }
    let mut body = already[..already.len().min(length)].to_vec();
    while body.len() < length {
        match timeout(IO_TIMEOUT, client.read_buf(&mut body)).await {
            Ok(Ok(n)) if n > 0 => {}
            _ => return Ok(()), // closed or stalled mid-request
        }
    }
    body.truncate(length);
    // Agents cannot claim interactive priority; they can step back.
    let priority = match header("x-aether-priority") {
        Some("background") => TaskPriority::Background,
        _ => TaskPriority::NpuInfer,
    };

    if let Some(target) = store_target {
        let caller = Some((agent, &services.store_access));
        let reply = services.store.handle(caller, method, target, &body, priority).await;
        let status = axum::http::StatusCode::from_u16(reply.status).unwrap_or_default();
        let head = format!(
            "HTTP/1.1 {status}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            reply.content_type,
            reply.body.len()
        );
        client.write_all(head.as_bytes()).await?;
        return client.write_all(&reply.body).await;
    }

    // Tools of other AI systems; the control plane makes the calls.
    match (method, path) {
        ("GET", "/v1/peers/tools") => {
            let offered = services.peers.agent_tools(&services.peers_allow).await;
            return write_json(&mut client, "200 OK", &offered.to_string()).await;
        }
        ("POST", "/v1/peers/call") => {
            let request: Value = serde_json::from_slice(&body).unwrap_or_default();
            let (Some(peer), Some(tool)) = (request["peer"].as_str(), request["tool"].as_str())
            else {
                let why = "send {\"peer\", \"tool\", \"arguments\"}";
                return respond_json(&mut client, "400 Bad Request", why).await;
            };
            if !services.peers_allow.iter().any(|allowed| allowed == peer) {
                services.peers.refused(agent, peer, tool);
                let why = format!("this agent may not use the peer '{peer}'");
                return respond_json(&mut client, "403 Forbidden", &why).await;
            }
            return match services.peers.call(peer, tool, &request["arguments"], Some(agent)).await {
                Ok((text, is_error)) => {
                    let reply = json!({ "text": text, "is_error": is_error });
                    write_json(&mut client, "200 OK", &reply.to_string()).await
                }
                Err(error) => respond_json(&mut client, "502 Bad Gateway", &error).await,
            };
        }
        _ => {}
    }

    let Some(access) = &services.models else {
        let why = "this agent has no model access (set [models] allow in its manifest)";
        return respond_json(&mut client, "403 Forbidden", why).await;
    };
    match (method, path) {
        ("GET", "/v1/models") => {
            let data: Vec<Value> = access
                .allow
                .iter()
                .chain(access.map.keys())
                .map(|id| json!({ "id": id, "object": "model", "owned_by": "aether" }))
                .collect();
            let body = json!({ "object": "list", "data": data }).to_string();
            write_json(&mut client, "200 OK", &body).await
        }
        ("POST", "/v1/chat/completions" | "/v1/embeddings") => {
            let caller =
                Caller { agent: Some(agent.to_owned()), priority, access: Some(access.clone()) };
            let served = match path {
                "/v1/embeddings" => services.infer.embeddings(caller, Bytes::from(body)).await,
                _ => services.infer.chat(caller, Bytes::from(body)).await,
            };
            match served {
                Ok(response) => {
                    let kind = response
                        .headers()
                        .get("content-type")
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("application/json");
                    // No length: the reply ends when the connection closes,
                    // which also carries a stream of unknown size.
                    let head = format!(
                        "HTTP/1.1 {}\r\nContent-Type: {kind}\r\nConnection: close\r\n\r\n",
                        response.status()
                    );
                    client.write_all(head.as_bytes()).await?;
                    let mut body = response.into_body();
                    while let Some(frame) =
                        std::future::poll_fn(|cx| std::pin::Pin::new(&mut body).poll_frame(cx))
                            .await
                    {
                        let Ok(frame) = frame else { break };
                        if let Some(data) = frame.data_ref() {
                            client.write_all(data).await?;
                        }
                    }
                    client.shutdown().await
                }
                Err(error) => {
                    respond_json(&mut client, &error.status.to_string(), &error.message).await
                }
            }
        }
        _ => respond_json(&mut client, "404 Not Found", "no such endpoint").await,
    }
}

/// An error in the shape model clients expect.
async fn respond_json(client: &mut TcpStream, status: &str, message: &str) -> std::io::Result<()> {
    let kind = if status.starts_with('4') { "invalid_request_error" } else { "api_error" };
    let body = json!({ "error": { "message": message, "type": kind } }).to_string();
    write_json(client, status, &body).await
}

async fn write_json(client: &mut TcpStream, status: &str, body: &str) -> std::io::Result<()> {
    let msg = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    client.write_all(msg.as_bytes()).await
}

async fn respond(client: &mut TcpStream, status: &str, body: &str) -> std::io::Result<()> {
    let msg = format!(
        "HTTP/1.1 {status}\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}\n",
        body.len() + 1
    );
    client.write_all(msg.as_bytes()).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::HostRule;

    #[test]
    fn connect_request() {
        let t = parse_head(b"CONNECT Api.Example.com:443 HTTP/1.1\r\nHost: x\r\n\r\n").unwrap();
        assert_eq!((t.host.as_str(), t.port, t.tunnel), ("api.example.com", 443, true));
        assert!(t.head.is_empty());
    }

    #[test]
    fn plain_request_is_rewritten_to_origin_form() {
        let t = parse_head(
            b"GET http://example.com:8080/a/b?q=1 HTTP/1.1\r\nHost: example.com:8080\r\n\
              Proxy-Connection: keep-alive\r\nConnection: keep-alive\r\nAccept: */*\r\n\r\n",
        )
        .unwrap();
        assert_eq!((t.host.as_str(), t.port, t.tunnel), ("example.com", 8080, false));
        assert_eq!(
            String::from_utf8(t.head).unwrap(),
            "GET /a/b?q=1 HTTP/1.1\r\nHost: example.com:8080\r\nAccept: */*\r\nConnection: close\r\n\r\n"
        );
    }

    #[test]
    fn plain_request_defaults() {
        let t = parse_head(b"GET http://example.com HTTP/1.0\r\n\r\n").unwrap();
        assert_eq!((t.host.as_str(), t.port), ("example.com", 80));
        assert!(t.head.starts_with(b"GET / HTTP/1.1\r\n"));
        // Credentials are stripped from the destination.
        let t = parse_head(b"GET http://user:pw@example.com/x HTTP/1.1\r\n\r\n").unwrap();
        assert_eq!((t.host.as_str(), t.port), ("example.com", 80));
    }

    #[test]
    fn rejects_malformed_requests() {
        for bad in [
            &b"GET /relative HTTP/1.1\r\n\r\n"[..],
            b"GET https://example.com/ HTTP/1.1\r\n\r\n",
            b"CONNECT example.com HTTP/1.1\r\n\r\n",
            b"CONNECT example.com:0 HTTP/1.1\r\n\r\n",
            b"CONNECT :443 HTTP/1.1\r\n\r\n",
            b"GET http://example.com/ HTTP/2\r\n\r\n",
            b"GET http://example.com/\r\n\r\n",
            b"GET  http://example.com/ HTTP/1.1\r\n\r\n",
            b"garbage",
            b"\xff\xfe\r\n\r\n",
        ] {
            assert!(parse_head(bad).is_err(), "{:?}", String::from_utf8_lossy(bad));
        }
    }

    /// End to end over real sockets: allowed traffic is relayed, everything
    /// else is refused, and each decision lands on the event bus.
    #[tokio::test]
    async fn relays_allowed_and_refuses_denied() {
        // A tiny upstream that answers one fixed response per connection.
        let upstream = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let up_port = upstream.local_addr().unwrap().port();
        tokio::spawn(async move {
            loop {
                let (mut s, _) = upstream.accept().await.unwrap();
                tokio::spawn(async move {
                    let mut buf = [0u8; 1024];
                    let n = s.read(&mut buf).await.unwrap();
                    let got = String::from_utf8_lossy(&buf[..n]).into_owned();
                    let body = format!("saw: {}", got.lines().next().unwrap_or(""));
                    let msg =
                        format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{body}", body.len());
                    s.write_all(msg.as_bytes()).await.unwrap();
                });
            }
        });

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let proxy_addr = listener.local_addr().unwrap();
        let bus = Arc::new(EventBus::in_memory());
        let rules = vec![HostRule::parse(&format!("127.0.0.1:{up_port}")).unwrap()];
        tokio::spawn(serve(listener, rules, bus.clone(), "tester".into(), None));

        async fn roundtrip(addr: std::net::SocketAddr, request: String) -> String {
            let mut c = TcpStream::connect(addr).await.unwrap();
            c.write_all(request.as_bytes()).await.unwrap();
            let mut out = String::new();
            c.read_to_string(&mut out).await.unwrap();
            out
        }

        let ok = roundtrip(
            proxy_addr,
            format!("GET http://127.0.0.1:{up_port}/hello HTTP/1.1\r\nHost: h\r\n\r\n"),
        )
        .await;
        assert!(ok.starts_with("HTTP/1.1 200 OK"), "{ok}");
        assert!(ok.ends_with("saw: GET /hello HTTP/1.1"), "{ok}");

        // Same host, a port the manifest does not list.
        let denied =
            roundtrip(proxy_addr, "GET http://127.0.0.1:1/ HTTP/1.1\r\n\r\n".to_string()).await;
        assert!(denied.starts_with("HTTP/1.1 403"), "{denied}");
        let denied =
            roundtrip(proxy_addr, "CONNECT example.com:443 HTTP/1.1\r\n\r\n".to_string()).await;
        assert!(denied.starts_with("HTTP/1.1 403"), "{denied}");

        let bad = roundtrip(proxy_addr, "nonsense\r\n\r\n".to_string()).await;
        assert!(bad.starts_with("HTTP/1.1 400"), "{bad}");

        let kinds: Vec<String> = bus.since(0, 10).iter().map(|e| e.kind.clone()).collect();
        assert_eq!(kinds, ["net.allowed", "net.denied", "net.denied"]);
        assert!(bus.since(0, 10).iter().all(|e| e.agent.as_deref() == Some("tester")));
    }
}
