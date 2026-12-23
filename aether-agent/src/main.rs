//! aether-agent: a general-purpose agent for AetherOS.
//!
//! Given a task, it asks a model what to do, carries out the tool calls the
//! model makes (run a command, read a file, write a file), returns the
//! results, and repeats until the model answers without asking for a tool.
//! It runs inside an agent sandbox and has exactly the sandbox's powers:
//! the model is reached through the agent's proxy under the manifest's
//! `[models]` permissions, and commands see only the agent's own files.
//!
//!     exec = ["/usr/bin/aether-agent", "--task", "Summarise /work/notes.txt"]
//!
//! Options: `--task TEXT` (or `AETHER_TASK`), `--system TEXT`, `--model NAME`
//! (default `default`), `--max-steps N` (default 12).
//!
//! Exit status: 0 answered, 1 usage, 2 model or transport error, 3 step
//! limit reached, 4 token budget used up.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::process::{Command, ExitCode, Stdio};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

/// Small models tend to describe an action instead of taking it; the
/// prompt says outright that only a tool call does anything. Measured with
/// Qwen2.5-0.5B on a one-tool task: 13 of 16 runs without that sentence,
/// 35 of 35 with it.
const DEFAULT_SYSTEM: &str = "You are an agent running on AetherOS. You act only by calling \
tools: describing an action does nothing. Call a tool now for the next step of the task. Your \
working directory is /work. Only when every step is done, reply with a short final answer \
without calling a tool.";
/// Longest a single command may run.
const COMMAND_TIMEOUT: Duration = Duration::from_secs(60);
/// Most tool output handed back to the model, in bytes.
const MAX_TOOL_OUTPUT: usize = 16 * 1024;
const MAX_FILE_READ: u64 = 64 * 1024;
const MODEL_TIMEOUT: Duration = Duration::from_secs(600);

struct Options {
    task: String,
    system: String,
    model: String,
    max_steps: u32,
}

fn options(args: &[String], env_task: Option<String>) -> Result<Options, String> {
    let mut opts = Options {
        task: env_task.unwrap_or_default(),
        system: DEFAULT_SYSTEM.to_owned(),
        model: "default".to_owned(),
        max_steps: 12,
    };
    let mut args = args.iter();
    while let Some(flag) = args.next() {
        let value = args.next().ok_or_else(|| format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--task" => opts.task = value.clone(),
            "--system" => opts.system = value.clone(),
            "--model" => opts.model = value.clone(),
            "--max-steps" => {
                opts.max_steps = value
                    .parse()
                    .ok()
                    .filter(|n| (1..=200).contains(n))
                    .ok_or("--max-steps must be between 1 and 200")?;
            }
            other => return Err(format!("unknown option {other}")),
        }
    }
    if opts.task.trim().is_empty() {
        return Err("no task given (--task or AETHER_TASK)".into());
    }
    Ok(opts)
}

fn tools() -> Value {
    let tool = |name: &str, description: &str, properties: Value, required: &[&str]| {
        json!({ "type": "function", "function": {
            "name": name, "description": description,
            "parameters": { "type": "object", "properties": properties, "required": required },
        }})
    };
    json!([
        tool(
            "shell",
            "Run a shell command in /work and return its exit code and output.",
            json!({ "command": { "type": "string", "description": "The command line" } }),
            &["command"],
        ),
        tool(
            "read_file",
            "Read a text file and return its contents.",
            json!({ "path": { "type": "string" } }),
            &["path"],
        ),
        tool(
            "write_file",
            "Create or replace a text file with the given contents.",
            json!({ "path": { "type": "string" }, "content": { "type": "string" } }),
            &["path", "content"],
        ),
    ])
}

/// Cut `text` to at most `MAX_TOOL_OUTPUT` bytes, on a character boundary.
fn clip(mut text: String) -> String {
    if text.len() > MAX_TOOL_OUTPUT {
        let mut end = MAX_TOOL_OUTPUT;
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        text.truncate(end);
        text.push_str("\n[output cut]");
    }
    text
}

fn run_shell(command: &str, timeout: Duration) -> String {
    // Both streams go to one file so their order is kept and a full pipe
    // can never stall the command.
    static RUNS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let run = RUNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("aether-agent-{}-{run}.out", std::process::id()));
    let Ok(out) = std::fs::File::create(&path) else {
        return "error: cannot create a file for the command's output".into();
    };
    let Ok(err) = out.try_clone() else {
        return "error: cannot create a file for the command's output".into();
    };
    let mut command_line = Command::new("/bin/sh");
    command_line.args(["-c", command]).stdin(Stdio::null()).stdout(out).stderr(err);
    // Its own process group, so a timeout stops everything it started.
    std::os::unix::process::CommandExt::process_group(&mut command_line, 0);
    let mut child = match command_line.spawn() {
        Ok(child) => child,
        Err(e) => return format!("error: cannot run the command: {e}"),
    };
    let started = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) if started.elapsed() < timeout => {
                std::thread::sleep(Duration::from_millis(20))
            }
            _ => {
                // SAFETY: signals the process group this function created.
                unsafe { libc::kill(-(child.id() as i32), libc::SIGKILL) };
                let _ = child.wait();
                break None;
            }
        }
    };
    let output = std::fs::read(&path).unwrap_or_default();
    let _ = std::fs::remove_file(&path);
    let output = String::from_utf8_lossy(&output).into_owned();
    let head = match status {
        Some(status) => format!("exit code {}", status.code().unwrap_or(-1)),
        None => format!("stopped after {} s (time limit)", timeout.as_secs()),
    };
    clip(format!("{head}\n{output}"))
}

/// Carry out one tool call and return what the model is told.
fn run_tool(name: &str, arguments: &str) -> String {
    let args: Value = match serde_json::from_str(arguments) {
        Ok(args @ Value::Object(_)) => args,
        _ => return "error: tool arguments must be a JSON object".into(),
    };
    let text = |key: &str| args[key].as_str().ok_or_else(|| format!("error: missing '{key}'"));
    let result = match name {
        "shell" => text("command").map(|command| run_shell(command, COMMAND_TIMEOUT)),
        "read_file" => text("path").map(|path| match std::fs::File::open(path) {
            Ok(file) => {
                let mut bytes = Vec::new();
                match file.take(MAX_FILE_READ).read_to_end(&mut bytes) {
                    Ok(_) => clip(String::from_utf8_lossy(&bytes).into_owned()),
                    Err(e) => format!("error: {path}: {e}"),
                }
            }
            Err(e) => format!("error: {path}: {e}"),
        }),
        "write_file" => text("path").and_then(|path| {
            let content = text("content")?;
            if let Some(parent) = std::path::Path::new(path).parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            Ok(match std::fs::write(path, content) {
                Ok(()) => format!("wrote {} bytes to {path}", content.len()),
                Err(e) => format!("error: {path}: {e}"),
            })
        }),
        other => Ok(format!("error: there is no tool named '{other}'")),
    };
    result.unwrap_or_else(|error| error)
}

/// Where requests are sent: the proxy if one is set, else the URL's host.
struct Endpoint {
    connect: String,
    /// What follows the method in the request line.
    target: String,
    host: String,
}

fn endpoint(url: &str, proxy: Option<&str>) -> Result<Endpoint, String> {
    let rest = url.strip_prefix("http://").ok_or("the model URL must start with http://")?;
    let (authority, path) = match rest.find('/') {
        Some(i) => (&rest[..i], rest[i..].trim_end_matches('/')),
        None => (rest, ""),
    };
    let path = format!("{path}/chat/completions");
    let with_port = |a: &str| if a.contains(':') { a.to_owned() } else { format!("{a}:80") };
    Ok(match proxy {
        Some(proxy) => {
            let proxy = proxy.strip_prefix("http://").unwrap_or(proxy).trim_end_matches('/');
            Endpoint {
                connect: with_port(proxy),
                target: format!("http://{authority}{path}"),
                host: authority.to_owned(),
            }
        }
        None => {
            Endpoint { connect: with_port(authority), target: path, host: authority.to_owned() }
        }
    })
}

/// Split an HTTP response read to the end into its status and body.
fn parse_response(raw: &[u8]) -> Result<(u16, &[u8]), String> {
    let end = raw.windows(4).position(|w| w == b"\r\n\r\n").ok_or("incomplete reply")?;
    let head = std::str::from_utf8(&raw[..end]).map_err(|_| "unreadable reply")?;
    let status = head
        .split(' ')
        .nth(1)
        .and_then(|code| code.parse().ok())
        .ok_or("reply without a status")?;
    Ok((status, &raw[end + 4..]))
}

fn ask_model(endpoint: &Endpoint, request: &Value) -> Result<(u16, Value), String> {
    let body = request.to_string();
    let mut stream = TcpStream::connect(&endpoint.connect)
        .map_err(|e| format!("cannot reach the model: {e}"))?;
    stream.set_read_timeout(Some(MODEL_TIMEOUT)).map_err(|e| e.to_string())?;
    let head = format!(
        "POST {} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n",
        endpoint.target,
        endpoint.host,
        body.len()
    );
    stream
        .write_all(head.as_bytes())
        .and_then(|()| stream.write_all(body.as_bytes()))
        .map_err(|e| format!("cannot send to the model: {e}"))?;
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).map_err(|e| format!("no reply from the model: {e}"))?;
    let (status, body) = parse_response(&raw)?;
    let reply = serde_json::from_slice(body).map_err(|_| format!("unreadable reply ({status})"))?;
    Ok((status, reply))
}

/// How a run ended, with the process exit status for it.
#[derive(Debug, PartialEq)]
enum Outcome {
    Answered(String),
    Failed(String),
    OutOfSteps,
    OutOfBudget(String),
}

fn run(opts: &Options, endpoint: &Endpoint, log: &mut dyn Write) -> Outcome {
    let mut messages = vec![
        json!({ "role": "system", "content": opts.system }),
        json!({ "role": "user", "content": opts.task }),
    ];
    for step in 1..=opts.max_steps {
        let request = json!({ "model": opts.model, "messages": messages, "tools": tools() });
        let (status, reply) = match ask_model(endpoint, &request) {
            Ok(answer) => answer,
            Err(error) => return Outcome::Failed(error),
        };
        if status != 200 {
            let message = reply["error"]["message"].as_str().unwrap_or("no details").to_owned();
            return match status {
                429 if message.contains("budget") => Outcome::OutOfBudget(message),
                _ => Outcome::Failed(format!("the model endpoint answered {status}: {message}")),
            };
        }
        let message = &reply["choices"][0]["message"];
        let calls = message["tool_calls"].as_array().cloned().unwrap_or_default();
        if calls.is_empty() {
            return Outcome::Answered(message["content"].as_str().unwrap_or("").trim().to_owned());
        }
        messages.push(json!({
            "role": "assistant",
            "content": message["content"].as_str().unwrap_or(""),
            "tool_calls": calls,
        }));
        for call in &calls {
            let name = call["function"]["name"].as_str().unwrap_or("");
            let arguments = call["function"]["arguments"].as_str().unwrap_or("{}");
            let _ = writeln!(log, "[step {step}] {name} {arguments}");
            let result = run_tool(name, arguments);
            let _ = writeln!(log, "{result}");
            messages.push(json!({ "role": "tool", "tool_call_id": call["id"], "content": result }));
        }
    }
    Outcome::OutOfSteps
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let opts = match options(&args, std::env::var("AETHER_TASK").ok()) {
        Ok(opts) => opts,
        Err(message) => {
            eprintln!("aether-agent: {message}");
            return ExitCode::from(1);
        }
    };
    let url = std::env::var("AETHER_MODEL_URL").unwrap_or_else(|_| "http://aether/v1".into());
    let proxy = std::env::var("http_proxy").or_else(|_| std::env::var("HTTP_PROXY")).ok();
    let endpoint = match endpoint(&url, proxy.as_deref()) {
        Ok(endpoint) => endpoint,
        Err(message) => {
            eprintln!("aether-agent: {message}");
            return ExitCode::from(1);
        }
    };
    let _ = std::env::set_current_dir("/work");
    let mut stdout = std::io::stdout();
    match run(&opts, &endpoint, &mut stdout) {
        Outcome::Answered(answer) => {
            println!("ANSWER: {answer}");
            ExitCode::SUCCESS
        }
        Outcome::Failed(error) => {
            eprintln!("aether-agent: {error}");
            ExitCode::from(2)
        }
        Outcome::OutOfSteps => {
            eprintln!("aether-agent: stopped after {} steps without an answer", opts.max_steps);
            ExitCode::from(3)
        }
        Outcome::OutOfBudget(message) => {
            eprintln!("aether-agent: {message}");
            ExitCode::from(4)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn option_parsing() {
        let opts =
            options(&args(&["--task", "do it", "--model", "fast", "--max-steps", "3"]), None)
                .unwrap();
        assert_eq!((opts.task.as_str(), opts.model.as_str(), opts.max_steps), ("do it", "fast", 3));
        assert_eq!(options(&[], Some("from env".into())).unwrap().task, "from env");
        for bad in [
            &[][..],
            &["--task"],
            &["--task", " "],
            &["--task", "x", "--max-steps", "0"],
            &["--task", "x", "--speed", "9"],
        ] {
            assert!(options(&args(bad), None).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn endpoints() {
        let direct = endpoint("http://127.0.0.1:9000/v1", None).unwrap();
        assert_eq!(
            (direct.connect.as_str(), direct.target.as_str()),
            ("127.0.0.1:9000", "/v1/chat/completions")
        );
        let proxied = endpoint("http://aether/v1/", Some("http://127.0.0.1:3128")).unwrap();
        assert_eq!(proxied.connect, "127.0.0.1:3128");
        assert_eq!(proxied.target, "http://aether/v1/chat/completions");
        assert_eq!(proxied.host, "aether");
        assert!(endpoint("https://aether/v1", None).is_err());
    }

    #[test]
    fn responses() {
        let (status, body) =
            parse_response(b"HTTP/1.1 429 Too Many Requests\r\nA: b\r\n\r\n{\"x\":1}").unwrap();
        assert_eq!((status, body), (429, &b"{\"x\":1}"[..]));
        assert!(parse_response(b"HTTP/1.1 200 OK\r\n").is_err());
        assert!(parse_response(b"garbage\r\n\r\n").is_err());
    }

    #[test]
    fn tools_run_and_report_errors() {
        let dir = std::env::temp_dir().join(format!("aether-agent-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let file = dir.join("sub/note.txt");
        let path = file.to_str().unwrap();

        let written =
            run_tool("write_file", &json!({ "path": path, "content": "hello" }).to_string());
        assert_eq!(written, format!("wrote 5 bytes to {path}"));
        assert_eq!(run_tool("read_file", &json!({ "path": path }).to_string()), "hello");
        assert!(run_tool("read_file", r#"{"path":"/nonexistent/x"}"#)
            .starts_with("error: /nonexistent/x"));

        let shell = |command: &str| run_tool("shell", &json!({ "command": command }).to_string());
        assert_eq!(shell("echo out; echo err >&2; exit 3"), "exit code 3\nout\nerr\n");
        let big = shell("head -c 100000 /dev/zero | tr '\\0' x");
        assert!(big.len() < MAX_TOOL_OUTPUT + 64 && big.ends_with("[output cut]"), "{}", big.len());

        assert_eq!(run_tool("shell", "not json"), "error: tool arguments must be a JSON object");
        assert_eq!(run_tool("shell", "{}"), "error: missing 'command'");
        assert_eq!(run_tool("fly", "{}"), "error: there is no tool named 'fly'");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_command_that_runs_too_long_is_stopped_with_what_it_started() {
        let started = Instant::now();
        let result = run_shell("sleep 30 & echo begun; sleep 30", Duration::from_millis(300));
        assert!(started.elapsed() < Duration::from_secs(5));
        assert!(result.starts_with("stopped after 0 s (time limit)\nbegun"), "{result}");
    }

    /// A model stand-in that answers each request with the next scripted
    /// reply and records the requests it saw.
    fn scripted_model(
        replies: Vec<(u16, Value)>,
    ) -> (Endpoint, std::thread::JoinHandle<Vec<Value>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            let mut seen = Vec::new();
            for (status, reply) in replies {
                let (mut stream, _) = listener.accept().unwrap();
                let mut raw = Vec::new();
                let mut buffer = [0u8; 4096];
                // Read the head, then the body by its declared length.
                let body = loop {
                    let n = stream.read(&mut buffer).unwrap();
                    raw.extend_from_slice(&buffer[..n]);
                    if let Some(end) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                        let head = String::from_utf8_lossy(&raw[..end]).to_lowercase();
                        let length: usize = head
                            .lines()
                            .find_map(|l| l.strip_prefix("content-length: "))
                            .unwrap()
                            .parse()
                            .unwrap();
                        if raw.len() >= end + 4 + length {
                            break raw[end + 4..end + 4 + length].to_vec();
                        }
                    }
                };
                seen.push(serde_json::from_slice(&body).unwrap());
                let reply = reply.to_string();
                write!(stream, "HTTP/1.1 {status} X\r\nConnection: close\r\n\r\n{reply}").unwrap();
            }
            seen
        });
        (endpoint(&url, None).unwrap(), server)
    }

    fn call(id: &str, name: &str, arguments: Value) -> Value {
        json!({ "id": id, "type": "function",
                "function": { "name": name, "arguments": arguments.to_string() } })
    }

    fn reply(content: &str, calls: Vec<Value>) -> (u16, Value) {
        let mut message = json!({ "role": "assistant", "content": content });
        if !calls.is_empty() {
            message["tool_calls"] = Value::Array(calls);
        }
        (200, json!({ "choices": [{ "message": message }] }))
    }

    fn test_options(max_steps: u32) -> Options {
        Options { task: "the task".into(), system: "sys".into(), model: "m".into(), max_steps }
    }

    #[test]
    fn loop_runs_tools_and_feeds_results_back_until_the_model_answers() {
        let file =
            std::env::temp_dir().join(format!("aether-agent-loop-{}.txt", std::process::id()));
        let path = file.to_str().unwrap().to_owned();
        let (endpoint, server) = scripted_model(vec![
            reply(
                "",
                vec![
                    call("c1", "write_file", json!({ "path": path, "content": "42" })),
                    call("c2", "shell", json!({ "command": format!("cat {path}") })),
                ],
            ),
            reply("", vec![call("c3", "nope", json!({}))]),
            reply(" The file holds 42. ", vec![]),
        ]);
        let mut log = Vec::new();
        let outcome = run(&test_options(5), &endpoint, &mut log);
        assert_eq!(outcome, Outcome::Answered("The file holds 42.".into()));
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "42");
        let _ = std::fs::remove_file(&file);

        let seen = server.join().unwrap();
        assert_eq!(seen[0]["model"], "m");
        assert_eq!(
            seen[0]["messages"],
            json!([
                { "role": "system", "content": "sys" }, { "role": "user", "content": "the task" },
            ])
        );
        assert_eq!(seen[0]["tools"].as_array().unwrap().len(), 3);
        // Second request: the assistant's calls, then one result per call, in order.
        let second = seen[1]["messages"].as_array().unwrap();
        assert_eq!(second.len(), 5);
        assert_eq!(second[2]["tool_calls"].as_array().unwrap().len(), 2);
        assert_eq!(
            second[3],
            json!({ "role": "tool", "tool_call_id": "c1",
                                      "content": format!("wrote 2 bytes to {path}") })
        );
        assert_eq!(
            second[4],
            json!({ "role": "tool", "tool_call_id": "c2", "content": "exit code 0\n42" })
        );
        // A call to a tool that does not exist is answered, not fatal.
        let third = seen[2]["messages"].as_array().unwrap();
        assert_eq!(third[6]["content"], "error: there is no tool named 'nope'");
        let log = String::from_utf8(log).unwrap();
        assert!(log.contains("[step 1] write_file") && log.contains("[step 2] nope"), "{log}");
    }

    #[test]
    fn loop_stops_at_the_step_limit_and_on_errors() {
        let again = || reply("", vec![call("c", "shell", json!({ "command": "true" }))]);
        let (endpoint, server) = scripted_model(vec![again(), again()]);
        assert_eq!(run(&test_options(2), &endpoint, &mut Vec::new()), Outcome::OutOfSteps);
        assert_eq!(server.join().unwrap().len(), 2);

        let error = |status, message: &str| (status, json!({ "error": { "message": message } }));
        let (endpoint, _server) = scripted_model(vec![error(429, "token budget used up (9 of 5)")]);
        assert_eq!(
            run(&test_options(2), &endpoint, &mut Vec::new()),
            Outcome::OutOfBudget("token budget used up (9 of 5)".into())
        );
        let (endpoint, _server) =
            scripted_model(vec![error(403, "this agent may not use model 'm'")]);
        assert_eq!(
            run(&test_options(2), &endpoint, &mut Vec::new()),
            Outcome::Failed(
                "the model endpoint answered 403: this agent may not use model 'm'".into()
            )
        );
        // Nothing listening.
        let dead = super::endpoint("http://127.0.0.1:1/v1", None).unwrap();
        assert!(matches!(run(&test_options(2), &dead, &mut Vec::new()), Outcome::Failed(_)));
    }
}
