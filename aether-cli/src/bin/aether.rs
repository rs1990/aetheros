//! aether: command-line client for the AetherOS control plane.
//!
//! Talks HTTP to aetherd over its local Unix socket. The socket is
//! readable by root only, so no token is involved.

use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::process::ExitCode;

use serde_json::{json, Value};

const SOCKET: &str = "/run/aether/aetherd.sock";

const USAGE: &str = "\
usage: aether <command>
  status                         control-plane status
  agent run <manifest.toml>      start an agent
  agent ls                       list agents
  agent show <name>              one agent, as JSON
  agent logs <name> [bytes]      the agent's recent output
  agent stop <name>              stop an agent
  service install <manifest.toml>  keep an agent on the machine that takes tasks, also
                                 from other AI systems (MCP, A2A)
  service ls                     list services
  service ask <name> <task>      give a service a task and print its result
  service rm <name>              remove a service
  peer add <name> <mcp|a2a> <url> [secret]
                                 register another AI system whose tools agents may use
                                 (manifest: [peers] allow). secret: a key stored with
                                 `secret set`, sent as a bearer token
  peer ls                        list peers
  peer tools <name>              the tools a peer offers
  peer call <name> <tool> [json] call a peer's tool with JSON arguments
  peer rm <name>                 remove a peer
  events [--after SEQ] [--limit N]   events as JSON lines, oldest first
  model ls                       aliases, models and providers
  model use <alias> <model>...   point an alias at a model (extra models are fallbacks)
  model config <file.toml>       replace the model configuration
  model pull <url> [name] [sha256]   download a model file for local use
  model files                    model files on this machine, and which are loaded
  store status                   size, namespaces and search index of the semantic store
  store put <ns> <path> [file]   store a file, or standard input, as ns/path
  store get <ns> <path>          print an entry
  store rm <ns> <path>           remove an entry
  store ls <ns> [prefix]         list a namespace
  store search <query> [ns]...   entries closest in meaning, best first
  store pin|unpin <ns> <path>    keep an entry when room is made, or stop keeping it
  store limit <megabytes>        size limit; the least recently used entries make room
  secret set <name>              store a provider or peer key, read from standard input
  token create <label> [scopes] [per-minute]
                                 create an API token (shown once). Scopes, separated by
                                 commas: admin (default), models, store.read, store.write,
                                 agents.read, agents.run. Requests per minute: 0 = no limit
  token ls                       list tokens with their scopes and limits
  pair [label] [scopes] [--host <address[:port]>]
                                 pair a phone or browser: shows a one-time
                                 link as a QR code; the device gets its own
                                 token (default scope: admin)
  token revoke <label>           revoke a token";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match run(&args) {
        Ok(output) => {
            print!("{output}");
            ExitCode::SUCCESS
        }
        Err(message) => {
            eprintln!("aether: {message}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &[&str]) -> Result<String, String> {
    match args {
        ["status"] => Ok(format_status(&json_call("GET", "/v1/status", None)?)),
        ["agent", "run", file] => {
            let manifest = std::fs::read(file).map_err(|e| format!("{file}: {e}"))?;
            let agent = json_call("POST", "/v1/agents", Some(&manifest))?;
            Ok(format!(
                "started {} (pid {}, spawn {} ms)\n",
                text(&agent["name"]),
                agent["pid"],
                agent["spawn_ms"]
            ))
        }
        ["agent", "ls"] => Ok(format_agents(&json_call("GET", "/v1/agents", None)?)),
        ["peer", "add", name, kind, url, secret @ ..] if secret.len() <= 1 => {
            let mut body = json!({ "kind": kind, "url": url });
            if let Some(secret) = secret.first() {
                body["secret"] = json!(secret);
            }
            let path = format!("/v1/peers/{}", segment(name)?);
            json_call("PUT", &path, Some(body.to_string().as_bytes()))?;
            Ok(format!("added {name}\n"))
        }
        ["peer", "ls"] => {
            let reply = json_call("GET", "/v1/peers", None)?;
            let peers = reply["peers"].as_object().cloned().unwrap_or_default();
            let line = |(name, peer): (&String, &Value)| {
                let key = match peer["secret"].as_str() {
                    Some(secret) => format!("  key: {secret}"),
                    None => String::new(),
                };
                format!("{name:<24} {:<4} {}{key}\n", text(&peer["kind"]), text(&peer["url"]))
            };
            Ok(peers.iter().map(line).collect())
        }
        ["peer", "tools", name] => {
            let reply = json_call("GET", &format!("/v1/peers/{}/tools", segment(name)?), None)?;
            let tools = reply["tools"].as_array().cloned().unwrap_or_default();
            let line =
                |t: &Value| format!("{:<28} {}\n", text(&t["name"]), text(&t["description"]));
            Ok(tools.iter().map(line).collect())
        }
        ["peer", "call", name, tool, arguments @ ..] if arguments.len() <= 1 => {
            let arguments: Value = serde_json::from_str(arguments.first().unwrap_or(&"{}"))
                .map_err(|e| format!("arguments: {e}"))?;
            let body = json!({ "tool": tool, "arguments": arguments }).to_string();
            let path = format!("/v1/peers/{}/call", segment(name)?);
            let reply = json_call("POST", &path, Some(body.as_bytes()))?;
            match reply["is_error"] == true {
                true => Err(format!("the tool reported an error: {}", text(&reply["text"]))),
                false => Ok(format!("{}\n", text(&reply["text"]))),
            }
        }
        ["peer", "rm", name] => {
            json_call("DELETE", &format!("/v1/peers/{}", segment(name)?), None)?;
            Ok(format!("removed {name}\n"))
        }
        ["service", "install", file] => {
            let manifest = std::fs::read(file).map_err(|e| format!("{file}: {e}"))?;
            let service = json_call("POST", "/v1/services", Some(&manifest))?;
            Ok(format!("installed {}\n", text(&service["name"])))
        }
        ["service", "ls"] => {
            let reply = json_call("GET", "/v1/services", None)?;
            let services = reply["services"].as_array().cloned().unwrap_or_default();
            let line =
                |s: &Value| format!("{:<24} {}\n", text(&s["name"]), text(&s["description"]));
            Ok(services.iter().map(line).collect())
        }
        ["service", "rm", name] => {
            json_call("DELETE", &format!("/v1/services/{}", segment(name)?), None)?;
            Ok(format!("removed {name}\n"))
        }
        ["service", "ask", name, words @ ..] if !words.is_empty() => {
            let body = json!({ "input": words.join(" "), "wait_s": 300 }).to_string();
            let path = format!("/v1/services/{}/tasks", segment(name)?);
            let mut task = json_call("POST", &path, Some(body.as_bytes()))?;
            loop {
                match text(&task["state"]) {
                    "completed" => return Ok(format!("{}\n", text(&task["output"]))),
                    "failed" | "canceled" => {
                        return Err(format!("{}: {}", text(&task["state"]), text(&task["output"])))
                    }
                    _ => {
                        let path = format!("/v1/tasks/{}?wait_s=300", segment(text(&task["id"]))?);
                        task = json_call("GET", &path, None)?;
                    }
                }
            }
        }
        ["agent", "show", name] => {
            let agent = json_call("GET", &format!("/v1/agents/{}", segment(name)?), None)?;
            Ok(format!("{agent}\n"))
        }
        ["agent", "logs", name, rest @ ..] => {
            let bytes = match rest {
                [] => String::new(),
                [n] if n.parse::<u64>().is_ok() => format!("?bytes={n}"),
                _ => return Err(USAGE.into()),
            };
            let path = format!("/v1/agents/{}/logs{bytes}", segment(name)?);
            let (status, body) = call("GET", &path, None)?;
            check(status, &body)?;
            Ok(String::from_utf8_lossy(&body).into_owned())
        }
        ["agent", "stop", name] => {
            let agent = json_call("DELETE", &format!("/v1/agents/{}", segment(name)?), None)?;
            Ok(format!("{} {}\n", text(&agent["name"]), describe_state(&agent)))
        }
        ["events", options @ ..] => {
            let mut query = Vec::new();
            let mut options = options.iter();
            while let Some(option) = options.next() {
                let key = match *option {
                    "--after" => "after",
                    "--limit" => "limit",
                    _ => return Err(USAGE.into()),
                };
                let value = options.next().filter(|v| v.parse::<u64>().is_ok()).ok_or(USAGE)?;
                query.push(format!("{key}={value}"));
            }
            let reply = json_call("GET", &format!("/v1/events?{}", query.join("&")), None)?;
            let events = reply["events"].as_array().cloned().unwrap_or_default();
            Ok(events.iter().map(|e| format!("{e}\n")).collect())
        }
        ["model", "ls"] => Ok(format_models(&json_call("GET", "/v1/inference", None)?)),
        ["model", "use", alias, models @ ..] if !models.is_empty() => {
            let body = json!({ "models": models }).to_string();
            let path = format!("/v1/inference/aliases/{}", segment(alias)?);
            json_call("PUT", &path, Some(body.as_bytes()))?;
            Ok(format!("{alias} -> {}\n", models.join(", ")))
        }
        ["model", "config", file] => {
            let config = std::fs::read(file).map_err(|e| format!("{file}: {e}"))?;
            let reply = json_call("PUT", "/v1/inference/config", Some(&config))?;
            Ok(format_models(&reply))
        }
        ["model", "pull", url, rest @ ..] if rest.len() <= 2 => {
            let mut body = json!({ "url": url });
            if let Some(name) = rest.first() {
                body["name"] = json!(name);
            }
            if let Some(sha256) = rest.get(1) {
                body["sha256"] = json!(sha256);
            }
            let reply =
                json_call("POST", "/v1/inference/models", Some(body.to_string().as_bytes()))?;
            Ok(format!(
                "{}  {}  sha256 {}\n",
                text(&reply["name"]),
                megabytes(&reply["bytes"]),
                text(&reply["sha256"])
            ))
        }
        ["model", "files"] => Ok(format_local(&json_call("GET", "/v1/inference/local", None)?)),
        ["store", "status"] => Ok(format_store(&json_call("GET", "/v1/store", None)?)),
        ["store", "put", ns, path, rest @ ..] if rest.len() <= 1 => {
            let mut content = Vec::new();
            match rest.first() {
                Some(file) => content = std::fs::read(file).map_err(|e| format!("{file}: {e}"))?,
                None => {
                    std::io::stdin().read_to_end(&mut content).map_err(|e| format!("read: {e}"))?;
                }
            }
            let reply = json_call("PUT", &entry_url("entries", ns, path)?, Some(&content))?;
            let indexed = match (reply["chunks"].as_u64(), reply["indexed"].as_bool()) {
                (Some(0), _) => "not text, not searchable".to_owned(),
                (Some(n), Some(true)) => format!("{n} pieces indexed"),
                (Some(n), _) => format!("{n} pieces, indexing later"),
                _ => String::new(),
            };
            Ok(format!("stored {ns}/{path} ({} bytes; {indexed})\n", reply["bytes"]))
        }
        ["store", "get", ns, path] => {
            let (status, body) = call("GET", &entry_url("entries", ns, path)?, None)?;
            check(status, &body)?;
            // Entries can hold any bytes: written as they are.
            std::io::stdout().write_all(&body).map_err(|e| format!("write: {e}"))?;
            Ok(String::new())
        }
        ["store", "rm", ns, path] => {
            json_call("DELETE", &entry_url("entries", ns, path)?, None)?;
            Ok(format!("removed {ns}/{path}\n"))
        }
        ["store", "ls", ns, rest @ ..] if rest.len() <= 1 => {
            let prefix = escape(rest.first().copied().unwrap_or(""));
            let path = format!("/v1/store/entries/{}?prefix={prefix}", segment(ns)?);
            let reply = json_call("GET", &path, None)?;
            let entries = reply["entries"].as_array().cloned().unwrap_or_default();
            Ok(entries
                .iter()
                .map(|e| {
                    let pinned = if e["pinned"] == true { "  pinned" } else { "" };
                    format!("{:>10}  {}{pinned}\n", e["bytes"], text(&e["path"]))
                })
                .collect())
        }
        ["store", "search", query, spaces @ ..] => {
            let mut body = json!({ "query": query });
            if !spaces.is_empty() {
                body["namespaces"] = json!(spaces);
            }
            let reply = json_call("POST", "/v1/store/search", Some(body.to_string().as_bytes()))?;
            let results = reply["results"].as_array().cloned().unwrap_or_default();
            Ok(results
                .iter()
                .map(|r| {
                    let line: String =
                        text(&r["text"]).split_whitespace().collect::<Vec<_>>().join(" ");
                    let line: String = line.chars().take(100).collect();
                    let score = r["score"].as_f64().unwrap_or(0.0);
                    format!("{score:.3}  {}/{}\n       {line}\n", text(&r["ns"]), text(&r["path"]))
                })
                .collect())
        }
        ["store", action @ ("pin" | "unpin"), ns, path] => {
            let method = if *action == "pin" { "PUT" } else { "DELETE" };
            json_call(method, &entry_url("pins", ns, path)?, None)?;
            Ok(format!("{action}ned {ns}/{path}\n"))
        }
        ["store", "limit", megabytes] => {
            let megabytes: u64 = megabytes.parse().map_err(|_| USAGE)?;
            let body = json!({ "mb": megabytes }).to_string();
            json_call("PUT", "/v1/store/limit", Some(body.as_bytes()))?;
            Ok(format!("limit {megabytes} MiB\n"))
        }
        ["secret", "set", name] => {
            // Read from standard input so the key never appears in a
            // command line or shell history.
            let mut key = String::new();
            std::io::stdin().read_to_string(&mut key).map_err(|e| format!("read key: {e}"))?;
            let path = format!("/v1/inference/secrets/{}", segment(name)?);
            json_call("PUT", &path, Some(key.as_bytes()))?;
            Ok(format!("stored {name}\n"))
        }
        ["token", "create", label, options @ ..] if options.len() <= 2 => {
            let mut body = json!({ "label": label });
            if let Some(scopes) = options.first() {
                body["scopes"] = scopes.split(',').collect();
            }
            if let Some(rate) = options.get(1) {
                let rate: u32 = rate.parse().map_err(|_| "per-minute must be a whole number")?;
                body["rate_per_min"] = rate.into();
            }
            let reply = json_call("POST", "/v1/tokens", Some(body.to_string().as_bytes()))?;
            Ok(format!("{}\n", text(&reply["token"])))
        }
        ["token", "ls"] => {
            let reply = json_call("GET", "/v1/tokens", None)?;
            let tokens = reply["tokens"].as_array().cloned().unwrap_or_default();
            let line = |t: &Value| {
                let scopes: Vec<&str> = t["scopes"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_str)
                    .collect();
                let rate = match t["rate_per_min"].as_u64() {
                    Some(0) | None => "no limit".to_owned(),
                    Some(rate) => format!("{rate}/min"),
                };
                format!("{:<20} {:<10} {}\n", text(&t["label"]), rate, scopes.join(","))
            };
            Ok(tokens.iter().map(line).collect())
        }
        ["pair", options @ ..] => pair(options),
        ["token", "revoke", label] => {
            json_call("DELETE", &format!("/v1/tokens/{}", segment(label)?), None)?;
            Ok(format!("revoked {label}\n"))
        }
        _ => Err(USAGE.into()),
    }
}

/// Start a pairing and show its link, as text and as a QR code.
fn pair(options: &[&str]) -> Result<String, String> {
    let (mut words, mut host) = (Vec::new(), None);
    let mut rest = options.iter();
    while let Some(option) = rest.next() {
        match *option {
            "--host" => host = Some(*rest.next().ok_or(USAGE)?),
            word if word.starts_with('-') => return Err(USAGE.into()),
            word => words.push(word),
        }
    }
    let mut body = json!({});
    match words[..] {
        [] => {}
        [label] => body["label"] = label.into(),
        [label, scopes] => {
            body["label"] = label.into();
            body["scopes"] = scopes.split(',').collect();
        }
        _ => return Err(USAGE.into()),
    }
    let reply = json_call("POST", "/v1/pair/start", Some(body.to_string().as_bytes()))?;
    let port = reply["port"].as_u64().unwrap_or(8443);
    let hosts = match host {
        Some(host) if host.contains(':') && !host.contains('[') => vec![host.to_owned()],
        Some(host) => vec![format!("{host}:{port}")],
        None => addresses().iter().map(|address| format!("{address}:{port}")).collect(),
    };
    let Some(first) = hosts.first() else {
        return Err("this machine has no network address; name one with --host".into());
    };
    let link = |host: &str| format!("https://{host}/#pair={}", text(&reply["code"]));
    let code = qrcode::QrCode::new(link(first)).map_err(|e| format!("QR code: {e}"))?;
    let picture = code
        .render::<qrcode::render::unicode::Dense1x2>()
        .dark_color(qrcode::render::unicode::Dense1x2::Light)
        .light_color(qrcode::render::unicode::Dense1x2::Dark)
        .build();
    let mut out =
        format!("{picture}\n\nScan the code, or open on the device:\n  {}\n", link(first));
    for other in &hosts[1..] {
        out.push_str(&format!("  {}   (other address)\n", link(other)));
    }
    out.push_str(&format!(
        "\nThe device becomes '{}' with scopes {}. The link works once, for {} minutes.\n\
         The browser will warn about the certificate (it is this machine's own);\n\
         before accepting, compare its SHA-256 fingerprint with:\n  {}\n",
        text(&reply["label"]),
        reply["scopes"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect::<Vec<_>>()
            .join(","),
        reply["valid_s"].as_u64().unwrap_or(0) / 60,
        text(&reply["tls_fingerprint_sha256"]),
    ));
    Ok(out)
}

/// This machine's IPv4 addresses on interfaces that are up, without loopback.
fn addresses() -> Vec<std::net::Ipv4Addr> {
    let mut found = Vec::new();
    let mut list: *mut libc::ifaddrs = std::ptr::null_mut();
    // SAFETY: getifaddrs fills `list` with a linked list that stays valid
    // until freeifaddrs; each entry is read only while the list is alive.
    unsafe {
        if libc::getifaddrs(&mut list) != 0 {
            return found;
        }
        let mut entry = list;
        while !entry.is_null() {
            let interface = &*entry;
            entry = interface.ifa_next;
            let up = interface.ifa_flags & libc::IFF_UP as libc::c_uint != 0;
            let loopback = interface.ifa_flags & libc::IFF_LOOPBACK as libc::c_uint != 0;
            if !up || loopback || interface.ifa_addr.is_null() {
                continue;
            }
            if i32::from((*interface.ifa_addr).sa_family) == libc::AF_INET {
                let address = &*(interface.ifa_addr as *const libc::sockaddr_in);
                found.push(std::net::Ipv4Addr::from(u32::from_be(address.sin_addr.s_addr)));
            }
        }
        libc::freeifaddrs(list);
    }
    found
}

/// A value used as one URL path segment: only characters that need no
/// escaping, which covers every valid agent name and token label.
fn segment(value: &str) -> Result<&str, String> {
    let ok = !value.is_empty()
        && value.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'));
    if ok {
        Ok(value)
    } else {
        Err(format!("invalid name '{value}'"))
    }
}

/// Percent-escape everything in a path but letters, digits, `-_.~/`.
fn escape(path: &str) -> String {
    let mut out = String::with_capacity(path.len());
    for byte in path.bytes() {
        if byte.is_ascii_alphanumeric() || b"-_.~/".contains(&byte) {
            out.push(byte as char);
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

/// URL of a store entry (`kind` is `entries` or `pins`).
fn entry_url(kind: &str, ns: &str, path: &str) -> Result<String, String> {
    if path.is_empty() {
        return Err("the entry path is empty".into());
    }
    Ok(format!("/v1/store/{kind}/{}/{}", segment(ns)?, escape(path)))
}

fn format_store(s: &Value) -> String {
    let mib = |v: &Value| v.as_f64().unwrap_or(0.0) / f64::from(1 << 20);
    let index = &s["index"];
    let mut out = format!(
        "entries: {}, {:.1} MiB of {:.0} MiB\n",
        s["entries"],
        mib(&s["bytes"]),
        mib(&s["limit_bytes"])
    );
    match index["model"].as_str() {
        Some(model) => {
            out.push_str(&format!("index:   {} pieces, model {model}", index["vectors"]));
            match index["wanted"].as_str() {
                Some(wanted) if wanted != model => {
                    out.push_str(&format!("; changing to {wanted}, {} to go", index["pending"]))
                }
                _ if index["pending"].as_u64() > Some(0) => {
                    out.push_str(&format!("; {} waiting", index["pending"]))
                }
                _ => {}
            }
            out.push('\n');
        }
        None => out.push_str("index:   none (point the alias `embed` at an embedding model)\n"),
    }
    for space in s["namespaces"].as_array().cloned().unwrap_or_default() {
        out.push_str(&format!(
            "  {:<20} {:>6} entries  {:>8.1} MiB\n",
            text(&space["name"]),
            space["entries"],
            mib(&space["bytes"])
        ));
    }
    out
}

fn text(value: &Value) -> &str {
    value.as_str().unwrap_or("?")
}

/// One request, one connection. Returns the status code and body.
fn call(method: &str, path: &str, body: Option<&[u8]>) -> Result<(u16, Vec<u8>), String> {
    let mut stream = UnixStream::connect(SOCKET)
        .map_err(|e| format!("cannot reach the control plane at {SOCKET}: {e}"))?;
    let body = body.unwrap_or_default();
    let head = format!(
        "{method} {path} HTTP/1.1\r\nHost: aetherd\r\nConnection: close\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes()).map_err(|e| format!("send: {e}"))?;
    stream.write_all(body).map_err(|e| format!("send: {e}"))?;
    let mut reply = Vec::new();
    stream.read_to_end(&mut reply).map_err(|e| format!("receive: {e}"))?;
    parse_reply(&reply).ok_or_else(|| "malformed reply from the control plane".into())
}

/// Split a complete HTTP/1.1 reply into status code and body.
fn parse_reply(reply: &[u8]) -> Option<(u16, Vec<u8>)> {
    let head_end = reply.windows(4).position(|w| w == b"\r\n\r\n")?;
    let head = std::str::from_utf8(&reply[..head_end]).ok()?;
    let status = head.split(' ').nth(1)?.parse().ok()?;
    let body = &reply[head_end + 4..];
    let chunked = head.lines().any(|l| {
        l.split_once(':').is_some_and(|(k, v)| {
            k.eq_ignore_ascii_case("transfer-encoding") && v.trim().eq_ignore_ascii_case("chunked")
        })
    });
    Some((status, if chunked { dechunk(body)? } else { body.to_vec() }))
}

fn dechunk(mut body: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let line_end = body.windows(2).position(|w| w == b"\r\n")?;
        let size_text = std::str::from_utf8(&body[..line_end]).ok()?;
        let size = usize::from_str_radix(size_text.split(';').next()?.trim(), 16).ok()?;
        body = &body[line_end + 2..];
        if size == 0 {
            return Some(out);
        }
        out.extend_from_slice(body.get(..size)?);
        body = body.get(size + 2..)?;
    }
}

/// Turn an error status into the server's error message.
fn check(status: u16, body: &[u8]) -> Result<(), String> {
    if (200..300).contains(&status) {
        return Ok(());
    }
    let message = serde_json::from_slice::<Value>(body)
        .ok()
        .and_then(|v| v["error"].as_str().map(str::to_owned))
        .unwrap_or_else(|| format!("request failed with status {status}"));
    Err(message)
}

fn json_call(method: &str, path: &str, body: Option<&[u8]>) -> Result<Value, String> {
    let (status, body) = call(method, path, body)?;
    check(status, &body)?;
    serde_json::from_slice(&body).map_err(|e| format!("malformed reply: {e}"))
}

fn format_status(s: &Value) -> String {
    format!(
        "aetherd: {} up {}s, {} kB resident\nagents:  {} running of {} known\nevents:  {} recorded\n",
        text(&s["version"]),
        s["uptime_s"],
        s["rss_kb"],
        s["agents"]["running"],
        s["agents"]["known"],
        s["events"]["last_seq"],
    )
}

/// `running`, or for an agent that has ended, why and with what code.
fn describe_state(agent: &Value) -> String {
    match (agent["reason"].as_str(), agent["exit_code"].as_i64()) {
        (Some(reason), Some(code)) => format!("{reason}({code})"),
        (Some(reason), None) => reason.to_owned(),
        _ => text(&agent["state"]).to_owned(),
    }
}

fn megabytes(bytes: &Value) -> String {
    format!("{} MB", bytes.as_u64().unwrap_or(0).div_ceil(1_000_000))
}

fn format_local(status: &Value) -> String {
    let list = |key: &str| status[key].as_array().cloned().unwrap_or_default();
    let mut out = String::from("FILES\n");
    for file in list("files") {
        out.push_str(&format!("  {}  {}\n", text(&file["name"]), megabytes(&file["bytes"])));
    }
    out.push_str("LOADED\n");
    for model in list("loaded") {
        out.push_str(&format!(
            "  {} ({}) on {}, idle {} s\n",
            text(&model["model"]),
            text(&model["file"]),
            text(&model["provider"]),
            model["idle_s"].as_u64().unwrap_or(0)
        ));
    }
    out
}

fn format_models(registry: &Value) -> String {
    let empty = serde_json::Map::new();
    let table = |key: &str| registry[key].as_object().unwrap_or(&empty).clone();
    let (aliases, models, providers) = (table("aliases"), table("models"), table("providers"));
    if models.is_empty() && providers.is_empty() {
        return "no models configured\n".into();
    }
    let mut out = String::new();
    for (alias, chain) in &aliases {
        let chain: Vec<&str> = chain.as_array().into_iter().flatten().map(text).collect();
        out.push_str(&format!("alias    {alias:<20} -> {}\n", chain.join(", ")));
    }
    for (id, model) in &models {
        let (provider, name) = (text(&model["provider"]), text(&model["name"]));
        out.push_str(&format!("model    {id:<20} {name} at {provider}\n"));
    }
    for (id, provider) in &providers {
        let key = provider["secret"].as_str().map(|s| format!(", key '{s}'")).unwrap_or_default();
        out.push_str(&format!(
            "provider {id:<20} {} ({} at once{key})\n",
            text(&provider["base_url"]),
            provider["max_concurrent"]
        ));
    }
    out
}

fn format_agents(reply: &Value) -> String {
    let agents = reply["agents"].as_array().cloned().unwrap_or_default();
    if agents.is_empty() {
        return "no agents\n".into();
    }
    let mut out =
        format!("{:<32} {:<12} {:>9} {:>9} {:>5}\n", "NAME", "STATE", "MEM", "CPU", "PIDS");
    for agent in &agents {
        let stats = &agent["stats"];
        out.push_str(&format!(
            "{:<32} {:<12} {:>7}Mi {:>7}ms {:>5}\n",
            text(&agent["name"]),
            describe_state(agent),
            stats["memory_bytes"].as_u64().unwrap_or(0) >> 20,
            stats["cpu_ms"].as_u64().unwrap_or(0),
            stats["pids"].as_u64().unwrap_or(0),
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replies_are_parsed() {
        let (status, body) =
            parse_reply(b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\n\r\nhi").unwrap();
        assert_eq!((status, body.as_slice()), (200, &b"hi"[..]));
        let (status, body) = parse_reply(b"HTTP/1.1 404 Not Found\r\n\r\n").unwrap();
        assert_eq!((status, body.len()), (404, 0));
        assert!(parse_reply(b"").is_none());
        assert!(parse_reply(b"HTTP/1.1 200 OK\r\n").is_none(), "head not finished");
        assert!(parse_reply(b"HTTP/1.1 abc\r\n\r\n").is_none());
    }

    #[test]
    fn chunked_replies_are_joined() {
        let reply = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n2\r\nde\r\n0\r\n\r\n";
        assert_eq!(parse_reply(reply).unwrap().1, b"abcde");
        let cut = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nab";
        assert!(parse_reply(cut).is_none(), "truncated chunk");
    }

    #[test]
    fn errors_carry_the_server_message() {
        assert_eq!(check(200, b""), Ok(()));
        assert_eq!(check(201, b""), Ok(()));
        assert_eq!(check(404, br#"{"error":"no such agent"}"#), Err("no such agent".into()));
        assert_eq!(check(500, b"oops"), Err("request failed with status 500".into()));
    }

    #[test]
    fn path_segments_are_restricted() {
        assert_eq!(segment("agent-1"), Ok("agent-1"));
        for bad in ["", "a/b", "a b", "a?b", "..%2f", "a\r\nX: y"] {
            assert!(segment(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn usage_errors() {
        assert!(run(&[]).is_err());
        assert!(run(&["agent"]).is_err());
        assert!(run(&["events", "--after", "x"]).is_err());
        assert!(run(&["events", "--bogus", "1"]).is_err());
        assert!(run(&["agent", "logs", "a", "many"]).is_err());
        assert!(run(&["model", "use", "default"]).is_err(), "alias needs at least one model");
        assert!(run(&["store", "put", "ns"]).is_err());
        assert!(run(&["store", "limit", "lots"]).is_err());
        assert!(run(&["store", "get", "bad ns", "a"]).is_err());
        assert!(run(&["store", "get", "ns", ""]).is_err());
    }

    #[test]
    fn store_paths_and_status() {
        assert_eq!(escape("dir/a b.txt"), "dir/a%20b.txt");
        assert_eq!(escape("ü?#%"), "%C3%BC%3F%23%25");
        assert_eq!(
            entry_url("entries", "notes", "x/y z").unwrap(),
            "/v1/store/entries/notes/x/y%20z"
        );
        let status = json!({
            "entries": 3, "bytes": 1572864, "limit_bytes": 268435456,
            "namespaces": [{ "name": "notes", "entries": 3, "bytes": 1572864 }],
            "index": { "model": "ea", "wanted": "eb", "vectors": 7, "pending": 4 },
        });
        let shown = format_store(&status);
        assert!(shown.starts_with("entries: 3, 1.5 MiB of 256 MiB\n"), "{shown}");
        assert!(
            shown.contains("index:   7 pieces, model ea; changing to eb, 4 to go\n"),
            "{shown}"
        );
        assert!(shown.contains("  notes "), "{shown}");
        let empty = json!({ "entries": 0, "bytes": 0, "limit_bytes": 1048576, "namespaces": [], "index": { "model": null, "vectors": 0, "pending": 0 } });
        assert!(format_store(&empty).contains("index:   none"));
    }

    #[test]
    fn model_listing() {
        assert_eq!(format_models(&json!({})), "no models configured\n");
        let listing = format_models(&json!({
            "aliases": { "default": ["small", "big"] },
            "models": { "small": { "provider": "lab", "name": "qwen" } },
            "providers": { "lab": { "base_url": "http://h/v1", "max_concurrent": 4, "secret": "lab" } },
        }));
        let lines: Vec<&str> = listing.lines().collect();
        assert_eq!(lines.len(), 3);
        assert!(lines[0].starts_with("alias") && lines[0].ends_with("-> small, big"));
        assert!(lines[1].ends_with("qwen at lab"));
        assert!(lines[2].ends_with("http://h/v1 (4 at once, key 'lab')"));
    }

    #[test]
    fn agent_table() {
        assert_eq!(format_agents(&json!({ "agents": [] })), "no agents\n");
        let table = format_agents(&json!({ "agents": [
            { "name": "a", "state": "running", "stats": { "memory_bytes": 3 << 20, "cpu_ms": 12, "pids": 2 } },
            { "name": "b", "state": "exited", "reason": "oom", "exit_code": null, "stats": {} },
            { "name": "c", "state": "exited", "reason": "failed", "exit_code": 3, "stats": {} },
        ]}));
        let lines: Vec<&str> = table.lines().collect();
        assert_eq!(lines.len(), 4);
        assert!(
            lines[1].starts_with("a ") && lines[1].contains("running") && lines[1].contains("3Mi")
        );
        assert!(lines[2].contains("oom"));
        assert!(lines[3].contains("failed(3)"));
    }
}
