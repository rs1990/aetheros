//! Translation between the OpenAI chat-completions format (what callers of
//! the router speak) and the Anthropic Messages API.
//!
//! Everything here is a pure function of its input, so the wire format is
//! pinned by unit tests rather than by a live service.
//!
//! What does not carry over, and what happens instead:
//!   * `temperature`, `top_p`, `top_k`: not accepted by this API version;
//!     dropped, the model's default sampling applies.
//!   * `response_format: json_object`: no equivalent; refused. Use
//!     `json_schema`, which maps to structured output.
//!   * `n` other than 1, audio, logprobs: refused.
//!   * The model's reasoning: not part of the OpenAI format; left out of
//!     replies.

use serde_json::{json, Map, Value};

/// API version this translation is written against.
pub const VERSION: &str = "2026-10-21";
/// Output limit when the caller sets none. Large enough not to cut answers
/// short; streaming requests have no timeout pressure and get more room.
const DEFAULT_MAX_TOKENS: u64 = 16_000;
const DEFAULT_MAX_TOKENS_STREAMING: u64 = 64_000;

fn text_of(content: &Value) -> Result<String, String> {
    match content {
        Value::Null => Ok(String::new()),
        Value::String(s) => Ok(s.clone()),
        Value::Array(parts) => {
            let mut out = String::new();
            for part in parts {
                match part["type"].as_str() {
                    Some("text") => out.push_str(part["text"].as_str().unwrap_or("")),
                    other => return Err(format!("unsupported content part {other:?} here")),
                }
            }
            Ok(out)
        }
        _ => Err("message content must be a string or a list of parts".into()),
    }
}

/// An OpenAI `image_url` part as an Anthropic image block.
fn image_block(part: &Value) -> Result<Value, String> {
    let url = part["image_url"]["url"]
        .as_str()
        .or_else(|| part["image_url"].as_str())
        .ok_or("image_url part without a url")?;
    let source = match url.strip_prefix("data:") {
        Some(rest) => {
            let (meta, data) = rest.split_once(',').ok_or("malformed data: URL")?;
            let media_type =
                meta.strip_suffix(";base64").ok_or("image data: URL must be base64-encoded")?;
            json!({ "type": "base64", "media_type": media_type, "data": data })
        }
        None if url.starts_with("https://") || url.starts_with("http://") => {
            json!({ "type": "url", "url": url })
        }
        None => return Err("image url must be http(s) or a data: URL".into()),
    };
    Ok(json!({ "type": "image", "source": source }))
}

/// User content as a list of Anthropic content blocks.
fn user_blocks(content: &Value) -> Result<Vec<Value>, String> {
    match content {
        Value::String(s) => Ok(vec![json!({ "type": "text", "text": s })]),
        Value::Array(parts) => parts
            .iter()
            .map(|part| match part["type"].as_str() {
                Some("text") => Ok(json!({ "type": "text", "text": part["text"] })),
                Some("image_url") => image_block(part),
                other => Err(format!("unsupported content part {other:?}")),
            })
            .collect(),
        _ => Err("user content must be a string or a list of parts".into()),
    }
}

/// Append blocks to the conversation, merging into the previous message
/// when it has the same role (roles must alternate, and all results of one
/// round of tool calls belong in a single message).
fn push(messages: &mut Vec<Value>, role: &str, blocks: Vec<Value>) {
    if blocks.is_empty() {
        return;
    }
    if let Some(last) = messages.last_mut() {
        if last["role"] == role {
            if let Some(existing) = last["content"].as_array_mut() {
                existing.extend(blocks);
                return;
            }
        }
    }
    messages.push(json!({ "role": role, "content": blocks }));
}

/// Translate a chat-completions request into a Messages request for `model`.
pub fn request(openai: &Value, model: &str) -> Result<Value, String> {
    let object = openai.as_object().ok_or("request body must be an object")?;
    for (key, why) in [
        ("audio", "audio output"),
        ("logprobs", "log probabilities"),
        ("functions", "the legacy `functions` field (use `tools`)"),
    ] {
        if object.get(key).is_some_and(|v| !v.is_null() && *v != json!(false)) {
            return Err(format!("{why} is not supported by this provider"));
        }
    }
    if object.get("n").is_some_and(|n| !n.is_null() && *n != json!(1)) {
        return Err("`n` other than 1 is not supported by this provider".into());
    }

    let mut system = Vec::new();
    let mut messages = Vec::new();
    let list = openai["messages"].as_array().ok_or("`messages` must be a list")?;
    for message in list {
        match message["role"].as_str() {
            Some("system" | "developer") => system.push(text_of(&message["content"])?),
            Some("user") => push(&mut messages, "user", user_blocks(&message["content"])?),
            Some("assistant") => {
                let mut blocks = Vec::new();
                let text = text_of(&message["content"])?;
                if !text.is_empty() {
                    blocks.push(json!({ "type": "text", "text": text }));
                }
                for call in message["tool_calls"].as_array().into_iter().flatten() {
                    let arguments = call["function"]["arguments"].as_str().unwrap_or("{}");
                    let input: Value = if arguments.trim().is_empty() {
                        json!({})
                    } else {
                        serde_json::from_str(arguments)
                            .map_err(|_| "tool call arguments are not valid JSON")?
                    };
                    blocks.push(json!({
                        "type": "tool_use",
                        "id": call["id"],
                        "name": call["function"]["name"],
                        "input": input,
                    }));
                }
                push(&mut messages, "assistant", blocks);
            }
            Some("tool") => {
                let result = json!({
                    "type": "tool_result",
                    "tool_use_id": message["tool_call_id"],
                    "content": text_of(&message["content"])?,
                });
                push(&mut messages, "user", vec![result]);
            }
            other => return Err(format!("unsupported message role {other:?}")),
        }
    }
    if messages.is_empty() {
        return Err("`messages` needs at least one user message".into());
    }

    let stream = openai["stream"].as_bool().unwrap_or(false);
    let max_tokens = openai["max_completion_tokens"]
        .as_u64()
        .or_else(|| openai["max_tokens"].as_u64())
        .unwrap_or(if stream { DEFAULT_MAX_TOKENS_STREAMING } else { DEFAULT_MAX_TOKENS });
    let mut out = Map::new();
    out.insert("model".into(), json!(model));
    out.insert("max_tokens".into(), json!(max_tokens));
    out.insert("messages".into(), Value::Array(messages));
    if !system.is_empty() {
        out.insert("system".into(), json!(system.join("\n\n")));
    }
    if stream {
        out.insert("stream".into(), json!(true));
    }
    match &openai["stop"] {
        Value::Null => {}
        Value::String(s) => drop(out.insert("stop_sequences".into(), json!([s]))),
        Value::Array(list) => drop(out.insert("stop_sequences".into(), json!(list))),
        _ => return Err("`stop` must be a string or a list".into()),
    }

    if let Some(tools) = openai["tools"].as_array() {
        let tools = tools
            .iter()
            .map(|tool| {
                if tool["type"] != "function" {
                    return Err(format!("unsupported tool type {}", tool["type"]));
                }
                let function = &tool["function"];
                let mut t = Map::new();
                t.insert("name".into(), function["name"].clone());
                if let Some(description) = function["description"].as_str() {
                    t.insert("description".into(), json!(description));
                }
                let schema = match &function["parameters"] {
                    Value::Null => json!({ "type": "object", "properties": {} }),
                    schema => schema.clone(),
                };
                t.insert("input_schema".into(), schema);
                if function["strict"] == true {
                    t.insert("strict".into(), json!(true));
                }
                Ok(Value::Object(t))
            })
            .collect::<Result<Vec<_>, _>>()?;
        if !tools.is_empty() {
            out.insert("tools".into(), Value::Array(tools));
        }
    }
    let mut tool_choice = match &openai["tool_choice"] {
        Value::Null => None,
        Value::String(s) if s == "auto" => Some(json!({ "type": "auto" })),
        Value::String(s) if s == "none" => Some(json!({ "type": "none" })),
        // Some models refuse forced tool use; the provider's own error is
        // returned to the caller in that case.
        Value::String(s) if s == "required" => Some(json!({ "type": "any" })),
        choice if choice["type"] == "function" => {
            Some(json!({ "type": "tool", "name": choice["function"]["name"] }))
        }
        _ => return Err("unsupported `tool_choice`".into()),
    };
    if openai["parallel_tool_calls"] == false && out.contains_key("tools") {
        tool_choice.get_or_insert_with(|| json!({ "type": "auto" }))["disable_parallel_tool_use"] =
            json!(true);
    }
    if let (Some(choice), true) = (tool_choice, out.contains_key("tools")) {
        out.insert("tool_choice".into(), choice);
    }

    let mut output_config = Map::new();
    match openai["reasoning_effort"].as_str() {
        None => {}
        Some("minimal" | "none") => drop(output_config.insert("effort".into(), json!("low"))),
        Some(level @ ("low" | "medium" | "high" | "xhigh" | "max")) => {
            output_config.insert("effort".into(), json!(level));
        }
        Some(other) => return Err(format!("unsupported reasoning_effort '{other}'")),
    }
    match openai["response_format"]["type"].as_str() {
        None | Some("text") => {}
        Some("json_schema") => {
            let schema = &openai["response_format"]["json_schema"]["schema"];
            if !schema.is_object() {
                return Err("response_format.json_schema.schema must be an object".into());
            }
            output_config
                .insert("format".into(), json!({ "type": "json_schema", "schema": schema }));
        }
        Some(other) => {
            return Err(format!(
                "response_format '{other}' is not supported by this provider; use json_schema"
            ))
        }
    }
    if !output_config.is_empty() {
        out.insert("output_config".into(), Value::Object(output_config));
    }
    if let Some(user) = openai["user"].as_str() {
        out.insert("metadata".into(), json!({ "user_id": user }));
    }
    Ok(Value::Object(out))
}

fn finish_reason(stop_reason: Option<&str>) -> &'static str {
    match stop_reason {
        Some("max_tokens" | "model_context_window_exceeded") => "length",
        Some("tool_use") => "tool_calls",
        Some("refusal") => "content_filter",
        // end_turn, stop_sequence, pause_turn and anything added later.
        _ => "stop",
    }
}

/// OpenAI usage from Anthropic usage. `input_tokens` there excludes cached
/// tokens; the prompt size is the sum of all three input counts.
fn usage(usage: &Value) -> Value {
    let count = |key: &str| usage[key].as_u64().unwrap_or(0);
    let cached = count("cache_read_input_tokens");
    let prompt = count("input_tokens") + count("cache_creation_input_tokens") + cached;
    let completion = count("output_tokens");
    json!({
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "prompt_tokens_details": { "cached_tokens": cached },
    })
}

/// Translate a complete Messages response into a chat completion.
pub fn response(anthropic: &Value, created: u64) -> Value {
    let mut text = String::new();
    let mut tool_calls = Vec::new();
    for block in anthropic["content"].as_array().into_iter().flatten() {
        match block["type"].as_str() {
            Some("text") => text.push_str(block["text"].as_str().unwrap_or("")),
            Some("tool_use") => tool_calls.push(json!({
                "id": block["id"],
                "type": "function",
                "function": { "name": block["name"], "arguments": block["input"].to_string() },
            })),
            _ => {} // reasoning and blocks added later have no place in this format
        }
    }
    let mut message = json!({ "role": "assistant", "content": text });
    if text.is_empty() && !tool_calls.is_empty() {
        message["content"] = Value::Null;
    }
    if !tool_calls.is_empty() {
        message["tool_calls"] = Value::Array(tool_calls);
    }
    if anthropic["stop_reason"] == "refusal" {
        message["refusal"] = json!(anthropic["stop_details"]["explanation"]
            .as_str()
            .unwrap_or("the model declined this request"));
    }
    json!({
        "id": anthropic["id"],
        "object": "chat.completion",
        "created": created,
        "model": anthropic["model"],
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": finish_reason(anthropic["stop_reason"].as_str()),
        }],
        "usage": usage(&anthropic["usage"]),
    })
}

/// Translate an error body into the OpenAI error shape.
pub fn error(body: &[u8], status: u16) -> Value {
    let parsed: Value = serde_json::from_slice(body).unwrap_or(Value::Null);
    let message = parsed["error"]["message"]
        .as_str()
        .map(str::to_owned)
        .unwrap_or_else(|| format!("provider returned status {status}"));
    let kind = parsed["error"]["type"].as_str().unwrap_or("api_error");
    json!({ "error": { "message": message, "type": kind, "param": null, "code": null } })
}

/// Turns a Messages event stream into a chat-completions chunk stream.
/// Feed it bytes as they arrive; it returns the bytes to send on.
pub struct StreamTranslator {
    pending: Vec<u8>,
    id: Value,
    model: Value,
    created: u64,
    input_usage: Value,
    output_tokens: u64,
    tool_calls: u64,
    /// Content block index -> position among this message's tool calls.
    tool_index: Vec<(u64, u64)>,
    finished: bool,
}

impl StreamTranslator {
    pub fn new(created: u64) -> Self {
        Self {
            pending: Vec::new(),
            id: Value::Null,
            model: Value::Null,
            created,
            input_usage: Value::Null,
            output_tokens: 0,
            tool_calls: 0,
            tool_index: Vec::new(),
            finished: false,
        }
    }

    fn chunk(&self, delta: Value, finish: Option<&str>) -> String {
        let chunk = json!({
            "id": self.id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": [{ "index": 0, "delta": delta, "finish_reason": finish }],
            "usage": null,
        });
        format!("data: {chunk}\n\n")
    }

    pub fn feed(&mut self, bytes: &[u8]) -> Vec<u8> {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        // Events end with a blank line; keep any partial event for later.
        while let Some(end) = find_event_end(&self.pending) {
            let event: Vec<u8> = self.pending.drain(..end.0).collect();
            self.pending.drain(..end.1);
            for line in event.split(|b| *b == b'\n') {
                let line = line.strip_suffix(b"\r").unwrap_or(line);
                if let Some(data) = line.strip_prefix(b"data:") {
                    if let Ok(event) = serde_json::from_slice::<Value>(data) {
                        self.event(&event, &mut out);
                    }
                }
            }
        }
        out.into_bytes()
    }

    /// Call when the upstream ends. Reports a stream that was cut short.
    pub fn end(&mut self) -> Vec<u8> {
        if std::mem::replace(&mut self.finished, true) {
            return Vec::new();
        }
        let error = json!({ "error": {
            "message": "the provider's stream ended before the response was complete",
            "type": "api_error", "param": null, "code": null,
        }});
        format!("data: {error}\n\ndata: [DONE]\n\n").into_bytes()
    }

    fn event(&mut self, event: &Value, out: &mut String) {
        if self.finished {
            return;
        }
        match event["type"].as_str() {
            Some("message_start") => {
                let message = &event["message"];
                self.id = message["id"].clone();
                self.model = message["model"].clone();
                self.input_usage = message["usage"].clone();
                out.push_str(&self.chunk(json!({ "role": "assistant", "content": "" }), None));
            }
            Some("content_block_start") if event["content_block"]["type"] == "tool_use" => {
                let position = self.tool_calls;
                self.tool_calls += 1;
                self.tool_index.push((event["index"].as_u64().unwrap_or(0), position));
                let block = &event["content_block"];
                let call = json!({
                    "index": position,
                    "id": block["id"],
                    "type": "function",
                    "function": { "name": block["name"], "arguments": "" },
                });
                out.push_str(&self.chunk(json!({ "tool_calls": [call] }), None));
            }
            Some("content_block_delta") => match event["delta"]["type"].as_str() {
                Some("text_delta") => {
                    out.push_str(&self.chunk(json!({ "content": event["delta"]["text"] }), None));
                }
                Some("input_json_delta") => {
                    let block = event["index"].as_u64().unwrap_or(0);
                    if let Some((_, position)) = self.tool_index.iter().find(|(b, _)| *b == block) {
                        let call = json!({
                            "index": position,
                            "function": { "arguments": event["delta"]["partial_json"] },
                        });
                        out.push_str(&self.chunk(json!({ "tool_calls": [call] }), None));
                    }
                }
                _ => {} // reasoning deltas and keep-alives
            },
            Some("message_delta") => {
                if let Some(tokens) = event["usage"]["output_tokens"].as_u64() {
                    self.output_tokens = tokens;
                }
                if let Some(reason) = event["delta"]["stop_reason"].as_str() {
                    out.push_str(&self.chunk(json!({}), Some(finish_reason(Some(reason)))));
                }
            }
            Some("message_stop") => {
                self.finished = true;
                let mut totals = self.input_usage.clone();
                totals["output_tokens"] = json!(self.output_tokens);
                let last = json!({
                    "id": self.id,
                    "object": "chat.completion.chunk",
                    "created": self.created,
                    "model": self.model,
                    "choices": [],
                    "usage": usage(&totals),
                });
                out.push_str(&format!("data: {last}\n\ndata: [DONE]\n\n"));
            }
            Some("error") => {
                self.finished = true;
                let body = json!({ "error": event["error"] }).to_string();
                let translated = error(body.as_bytes(), 500);
                out.push_str(&format!("data: {translated}\n\ndata: [DONE]\n\n"));
            }
            _ => {} // ping, content_block_stop, events added later
        }
    }
}

/// Position of the first blank line: (bytes of the event, bytes of the separator).
fn find_event_end(buffer: &[u8]) -> Option<(usize, usize)> {
    let lf = buffer.windows(2).position(|w| w == b"\n\n").map(|i| (i, 2));
    let crlf = buffer.windows(4).position(|w| w == b"\r\n\r\n").map(|i| (i, 4));
    match (lf, crlf) {
        (Some(a), Some(b)) => Some(if a.0 < b.0 { a } else { b }),
        (a, b) => a.or(b),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_request() {
        let out = request(
            &json!({
                "model": "default",
                "messages": [
                    { "role": "system", "content": "Be brief." },
                    { "role": "developer", "content": [{ "type": "text", "text": "Use metric." }] },
                    { "role": "user", "content": "Hi" },
                ],
                "temperature": 0.2, "top_p": 0.9,
                "stop": "END", "user": "u-1", "reasoning_effort": "minimal",
            }),
            "claude-opus-5-6",
        )
        .unwrap();
        assert_eq!(
            out,
            json!({
                "model": "claude-opus-5-6",
                "max_tokens": 16000,
                "system": "Be brief.\n\nUse metric.",
                "messages": [{ "role": "user", "content": [{ "type": "text", "text": "Hi" }] }],
                "stop_sequences": ["END"],
                "output_config": { "effort": "low" },
                "metadata": { "user_id": "u-1" },
            }),
            "sampling parameters must be dropped; nothing else added"
        );
    }

    #[test]
    fn limits_and_streaming() {
        let ask = |extra: Value| {
            let mut body = json!({ "messages": [{ "role": "user", "content": "x" }] });
            body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            request(&body, "m").unwrap()
        };
        assert_eq!(ask(json!({ "max_tokens": 50 }))["max_tokens"], 50);
        assert_eq!(ask(json!({ "max_tokens": 50, "max_completion_tokens": 70 }))["max_tokens"], 70);
        let streaming = ask(json!({ "stream": true }));
        assert_eq!((&streaming["stream"], &streaming["max_tokens"]), (&json!(true), &json!(64000)));
        assert!(ask(json!({})).get("stream").is_none());
        assert_eq!(ask(json!({ "stop": ["a", "b"] }))["stop_sequences"], json!(["a", "b"]));
    }

    #[test]
    fn images() {
        let out = request(
            &json!({ "messages": [{ "role": "user", "content": [
                { "type": "text", "text": "What is this?" },
                { "type": "image_url", "image_url": { "url": "data:image/png;base64,AAAA" } },
                { "type": "image_url", "image_url": { "url": "https://example.com/a.jpg" } },
            ]}]}),
            "m",
        )
        .unwrap();
        assert_eq!(
            out["messages"][0]["content"],
            json!([
                { "type": "text", "text": "What is this?" },
                { "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": "AAAA" } },
                { "type": "image", "source": { "type": "url", "url": "https://example.com/a.jpg" } },
            ])
        );
        for bad in ["data:image/png,rawbytes", "file:///etc/passwd", "data:nocomma"] {
            let body = json!({ "messages": [{ "role": "user", "content": [
                { "type": "image_url", "image_url": { "url": bad } } ]}]});
            assert!(request(&body, "m").is_err(), "{bad}");
        }
    }

    #[test]
    fn tool_round_trip_in_a_conversation() {
        let out = request(
            &json!({
                "messages": [
                    { "role": "user", "content": "Weather in Paris and Rome?" },
                    { "role": "assistant", "content": "Checking.", "tool_calls": [
                        { "id": "call_1", "type": "function",
                          "function": { "name": "get_weather", "arguments": "{\"city\":\"Paris\"}" } },
                        { "id": "call_2", "type": "function",
                          "function": { "name": "get_weather", "arguments": "" } },
                    ]},
                    { "role": "tool", "tool_call_id": "call_1", "content": "18C" },
                    { "role": "tool", "tool_call_id": "call_2", "content": "24C" },
                    { "role": "user", "content": "Thanks" },
                ],
                "tools": [{ "type": "function", "function": {
                    "name": "get_weather", "description": "Current weather", "strict": true,
                    "parameters": { "type": "object", "properties": { "city": { "type": "string" } } },
                }}, { "type": "function", "function": { "name": "now" } }],
                "tool_choice": "auto",
                "parallel_tool_calls": false,
            }),
            "m",
        )
        .unwrap();
        assert_eq!(
            out["messages"],
            json!([
                { "role": "user", "content": [{ "type": "text", "text": "Weather in Paris and Rome?" }] },
                { "role": "assistant", "content": [
                    { "type": "text", "text": "Checking." },
                    { "type": "tool_use", "id": "call_1", "name": "get_weather", "input": { "city": "Paris" } },
                    { "type": "tool_use", "id": "call_2", "name": "get_weather", "input": {} },
                ]},
                // Both results and the follow-up share one user message.
                { "role": "user", "content": [
                    { "type": "tool_result", "tool_use_id": "call_1", "content": "18C" },
                    { "type": "tool_result", "tool_use_id": "call_2", "content": "24C" },
                    { "type": "text", "text": "Thanks" },
                ]},
            ])
        );
        assert_eq!(
            out["tools"],
            json!([
                { "name": "get_weather", "description": "Current weather", "strict": true,
                  "input_schema": { "type": "object", "properties": { "city": { "type": "string" } } } },
                { "name": "now", "input_schema": { "type": "object", "properties": {} } },
            ])
        );
        assert_eq!(
            out["tool_choice"],
            json!({ "type": "auto", "disable_parallel_tool_use": true })
        );
    }

    #[test]
    fn tool_choice_forms() {
        let ask = |choice: Value| {
            request(
                &json!({
                    "messages": [{ "role": "user", "content": "x" }],
                    "tools": [{ "type": "function", "function": { "name": "f" } }],
                    "tool_choice": choice,
                }),
                "m",
            )
        };
        assert_eq!(ask(json!("none")).unwrap()["tool_choice"], json!({ "type": "none" }));
        assert_eq!(ask(json!("required")).unwrap()["tool_choice"], json!({ "type": "any" }));
        assert_eq!(
            ask(json!({ "type": "function", "function": { "name": "f" } })).unwrap()["tool_choice"],
            json!({ "type": "tool", "name": "f" })
        );
        assert!(ask(json!("sometimes")).is_err());
        // Without tools there is nothing to choose.
        let no_tools = request(
            &json!({ "messages": [{ "role": "user", "content": "x" }], "tool_choice": "auto" }),
            "m",
        )
        .unwrap();
        assert!(no_tools.get("tool_choice").is_none());
    }

    #[test]
    fn structured_output() {
        let schema = json!({ "type": "object", "properties": {}, "additionalProperties": false });
        let out = request(
            &json!({
                "messages": [{ "role": "user", "content": "x" }],
                "response_format": { "type": "json_schema", "json_schema": { "name": "r", "schema": schema } },
            }),
            "m",
        )
        .unwrap();
        assert_eq!(
            out["output_config"],
            json!({ "format": { "type": "json_schema", "schema": schema } })
        );
    }

    #[test]
    fn refuses_what_cannot_be_translated() {
        let user = json!({ "role": "user", "content": "x" });
        let cases = [
            json!("not an object"),
            json!({}),
            json!({ "messages": [] }),
            json!({ "messages": [{ "role": "system", "content": "only system" }] }),
            json!({ "messages": [{ "role": "alien", "content": "x" }] }),
            json!({ "messages": [user], "n": 2 }),
            json!({ "messages": [user], "logprobs": true }),
            json!({ "messages": [user], "response_format": { "type": "json_object" } }),
            json!({ "messages": [user], "response_format": { "type": "json_schema" } }),
            json!({ "messages": [user], "reasoning_effort": "extreme" }),
            json!({ "messages": [user], "stop": 5 }),
            json!({ "messages": [user], "tools": [{ "type": "retrieval" }] }),
            json!({ "messages": [{ "role": "user", "content": [{ "type": "input_audio" }] }] }),
            json!({ "messages": [user, { "role": "assistant", "tool_calls": [
                { "id": "c", "function": { "name": "f", "arguments": "{not json" } }] }] }),
        ];
        for case in cases {
            assert!(request(&case, "m").is_err(), "should refuse: {case}");
        }
        // Explicit defaults are fine.
        let ok = json!({ "messages": [user], "n": 1, "logprobs": false, "response_format": { "type": "text" } });
        assert!(request(&ok, "m").is_ok());
    }

    #[test]
    fn text_response() {
        let out = response(
            &json!({
                "id": "msg_1", "model": "claude-opus-5-6", "stop_reason": "end_turn",
                "content": [
                    { "type": "thinking", "thinking": "", "signature": "s" },
                    { "type": "text", "text": "Hello" },
                    { "type": "text", "text": " there" },
                ],
                "usage": { "input_tokens": 10, "cache_creation_input_tokens": 5,
                           "cache_read_input_tokens": 100, "output_tokens": 7 },
            }),
            1700,
        );
        assert_eq!(
            out,
            json!({
                "id": "msg_1", "object": "chat.completion", "created": 1700, "model": "claude-opus-5-6",
                "choices": [{ "index": 0, "finish_reason": "stop",
                              "message": { "role": "assistant", "content": "Hello there" } }],
                "usage": { "prompt_tokens": 115, "completion_tokens": 7, "total_tokens": 122,
                           "prompt_tokens_details": { "cached_tokens": 100 } },
            })
        );
    }

    #[test]
    fn tool_call_response_and_stop_reasons() {
        let out = response(
            &json!({
                "id": "msg_2", "model": "m", "stop_reason": "tool_use",
                "content": [{ "type": "tool_use", "id": "toolu_1", "name": "get_weather",
                              "input": { "city": "Paris" } }],
                "usage": { "input_tokens": 1, "output_tokens": 2 },
            }),
            0,
        );
        let choice = &out["choices"][0];
        assert_eq!(choice["finish_reason"], "tool_calls");
        assert_eq!(choice["message"]["content"], Value::Null);
        assert_eq!(
            choice["message"]["tool_calls"],
            json!([{ "id": "toolu_1", "type": "function",
                     "function": { "name": "get_weather", "arguments": "{\"city\":\"Paris\"}" } }])
        );
        for (reason, expected) in [
            ("end_turn", "stop"),
            ("stop_sequence", "stop"),
            ("pause_turn", "stop"),
            ("max_tokens", "length"),
            ("tool_use", "tool_calls"),
            ("refusal", "content_filter"),
            ("something_new", "stop"),
        ] {
            assert_eq!(finish_reason(Some(reason)), expected, "{reason}");
        }
        let refused = response(
            &json!({ "id": "m", "model": "m", "stop_reason": "refusal", "content": [],
                     "stop_details": { "type": "refusal", "category": "cyber", "explanation": "no" },
                     "usage": {} }),
            0,
        );
        assert_eq!(refused["choices"][0]["finish_reason"], "content_filter");
        assert_eq!(refused["choices"][0]["message"]["refusal"], "no");
    }

    #[test]
    fn error_bodies() {
        let body = br#"{"type":"error","error":{"type":"invalid_request_error","message":"max_tokens: Field required"},"request_id":"req_1"}"#;
        assert_eq!(
            error(body, 400),
            json!({ "error": { "message": "max_tokens: Field required",
                               "type": "invalid_request_error", "param": null, "code": null } })
        );
        let odd = error(b"<html>bad gateway</html>", 502);
        assert_eq!(odd["error"]["message"], "provider returned status 502");
        assert_eq!(odd["error"]["type"], "api_error");
    }

    /// Parse translated output into its JSON chunks (and the DONE marker).
    fn chunks(bytes: &[u8]) -> Vec<Value> {
        std::str::from_utf8(bytes)
            .unwrap()
            .split("\n\n")
            .filter(|part| !part.is_empty())
            .map(|part| match part.strip_prefix("data: ").unwrap() {
                "[DONE]" => json!("DONE"),
                data => serde_json::from_str(data).unwrap(),
            })
            .collect()
    }

    const STREAM: &str = concat!(
        "event: message_start\n",
        "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_9\",\"type\":\"message\",\"model\":\"claude-opus-5-6\",\"usage\":{\"input_tokens\":20,\"cache_read_input_tokens\":30,\"output_tokens\":1}}}\n\n",
        "event: content_block_start\n",
        "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}\n\n",
        "event: content_block_delta\n",
        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"\"}}\n\n",
        "event: ping\ndata: {\"type\":\"ping\"}\n\n",
        "event: content_block_start\n",
        "data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
        "event: content_block_delta\n",
        "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"Let me \"}}\n\n",
        "event: content_block_delta\n",
        "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"check.\"}}\n\n",
        "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":1}\n\n",
        "event: content_block_start\n",
        "data: {\"type\":\"content_block_start\",\"index\":2,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_a\",\"name\":\"get_weather\",\"input\":{}}}\n\n",
        "event: content_block_delta\n",
        "data: {\"type\":\"content_block_delta\",\"index\":2,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"city\\\":\"}}\n\n",
        "event: content_block_delta\n",
        "data: {\"type\":\"content_block_delta\",\"index\":2,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"\\\"Paris\\\"}\"}}\n\n",
        "event: content_block_start\n",
        "data: {\"type\":\"content_block_start\",\"index\":3,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_b\",\"name\":\"now\",\"input\":{}}}\n\n",
        "event: message_delta\n",
        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":42}}\n\n",
        "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
    );

    #[test]
    fn stream_is_translated_event_by_event() {
        let mut translator = StreamTranslator::new(1700);
        let out = chunks(&translator.feed(STREAM.as_bytes()));
        assert!(translator.end().is_empty(), "a complete stream needs no closing error");

        let delta = |i: usize| &out[i]["choices"][0]["delta"];
        assert_eq!(out.len(), 10);
        assert_eq!(out[9], "DONE");
        assert!(out[..7].iter().all(|c| c["id"] == "msg_9"
            && c["model"] == "claude-opus-5-6"
            && c["object"] == "chat.completion.chunk"
            && c["created"] == 1700));
        assert_eq!(delta(0), &json!({ "role": "assistant", "content": "" }));
        assert_eq!(delta(1), &json!({ "content": "Let me " }));
        assert_eq!(delta(2), &json!({ "content": "check." }));
        assert_eq!(
            delta(3)["tool_calls"],
            json!([{ "index": 0, "id": "toolu_a", "type": "function",
                     "function": { "name": "get_weather", "arguments": "" } }])
        );
        assert_eq!(
            delta(4)["tool_calls"],
            json!([{ "index": 0, "function": { "arguments": "{\"city\":" } }])
        );
        assert_eq!(
            delta(5)["tool_calls"],
            json!([{ "index": 0, "function": { "arguments": "\"Paris\"}" } }])
        );
        assert_eq!(delta(6)["tool_calls"][0]["index"], 1, "second tool call gets the next index");
        assert_eq!(out[7]["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(out[8]["choices"], json!([]));
        assert_eq!(
            out[8]["usage"],
            json!({ "prompt_tokens": 50, "completion_tokens": 42, "total_tokens": 92,
                    "prompt_tokens_details": { "cached_tokens": 30 } })
        );
        assert!(std::str::from_utf8(&translator.feed(b"")).unwrap().is_empty());
    }

    #[test]
    fn stream_output_is_the_same_however_the_bytes_are_split() {
        let whole = StreamTranslator::new(1).feed(STREAM.as_bytes());
        for size in [1, 2, 7, 64, 1000] {
            let mut translator = StreamTranslator::new(1);
            let mut out = Vec::new();
            for piece in STREAM.as_bytes().chunks(size) {
                out.extend(translator.feed(piece));
            }
            assert_eq!(out, whole, "split into pieces of {size}");
        }
        // CRLF line endings are accepted too.
        let crlf = STREAM.replace('\n', "\r\n");
        assert_eq!(StreamTranslator::new(1).feed(crlf.as_bytes()), whole);
        assert!(whole.ends_with(b"data: [DONE]\n\n"));
    }

    #[test]
    fn stream_errors_and_truncation_are_reported() {
        let mut translator = StreamTranslator::new(1);
        let out = chunks(&translator.feed(
            b"event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"Overloaded\"}}\n\n",
        ));
        assert_eq!(out[0]["error"]["type"], "overloaded_error");
        assert_eq!(out[0]["error"]["message"], "Overloaded");
        assert_eq!(out[1], "DONE");
        assert!(translator.end().is_empty());

        // Upstream closed mid-message: the client is told, not left hanging.
        let mut cut = StreamTranslator::new(1);
        let cut_at = STREAM.find("event: message_delta").unwrap();
        cut.feed(&STREAM.as_bytes()[..cut_at]);
        let tail = chunks(&cut.end());
        assert_eq!(tail[0]["error"]["type"], "api_error");
        assert_eq!(tail[1], "DONE");
        assert!(cut.end().is_empty(), "reported once");
    }
}
