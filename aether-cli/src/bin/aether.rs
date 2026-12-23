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
  events [--after SEQ] [--limit N]   events as JSON lines, oldest first
  model ls                       aliases, models and providers
  model use <alias> <model>...   point an alias at a model (extra models are fallbacks)
  model config <file.toml>       replace the model configuration
  model pull <url> [name] [sha256]   download a model file for local use
  model files                    model files on this machine, and which are loaded
  secret set <name>              store a provider key, read from standard input
  token create <label>           create an API token (shown once)
  token ls                       list token labels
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
        ["secret", "set", name] => {
            // Read from standard input so the key never appears in a
            // command line or shell history.
            let mut key = String::new();
            std::io::stdin().read_to_string(&mut key).map_err(|e| format!("read key: {e}"))?;
            let path = format!("/v1/inference/secrets/{}", segment(name)?);
            json_call("PUT", &path, Some(key.as_bytes()))?;
            Ok(format!("stored {name}\n"))
        }
        ["token", "create", label] => {
            let body = json!({ "label": label }).to_string();
            let reply = json_call("POST", "/v1/tokens", Some(body.as_bytes()))?;
            Ok(format!("{}\n", text(&reply["token"])))
        }
        ["token", "ls"] => {
            let reply = json_call("GET", "/v1/tokens", None)?;
            let tokens = reply["tokens"].as_array().cloned().unwrap_or_default();
            Ok(tokens.iter().map(|t| format!("{}\n", text(&t["label"]))).collect())
        }
        ["token", "revoke", label] => {
            json_call("DELETE", &format!("/v1/tokens/{}", segment(label)?), None)?;
            Ok(format!("revoked {label}\n"))
        }
        _ => Err(USAGE.into()),
    }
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
