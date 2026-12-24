#!/usr/bin/env python3
"""Inference router test.

Boots the image in QEMU and, with two stand-in model providers running on
this machine, proves through the real HTTPS API and CLI:

  * a request to an alias reaches the provider with the provider's own
    model name and key, and the answer comes back (plain and streamed);
  * a provider that is down is skipped for the next model in the chain;
  * `aether model use` retargets the alias for the next request;
  * every request leaves one event with model, timings, tokens and cost;
  * provider keys are stored root-only and never appear in events;
  * a sandboxed agent reaches models only as its manifest allows: named
    models, an override, and a token budget;
  * the configuration survives a restart of the control plane.

    tests/infer.py <arm64|amd64> [disk image]
"""
import http.server
import json
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agents import HOST_FROM_GUEST, STEP, Shell, https  # noqa: E402
from boot import BOOT_TIMEOUT, READY, ROOT, Console  # noqa: E402

PORT_A = int(os.environ.get("PORT_TEST_MODEL_A", "41053"))
PORT_B = int(os.environ.get("PORT_TEST_MODEL_B", "41054"))
KEY = "sk-test-not-a-real-key"


def provider(name, port):
    """A minimal OpenAI-compatible server. Returns (server, requests seen)."""
    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((request["model"], self.headers.get("Authorization"), self.path))
            usage = {"prompt_tokens": 9, "completion_tokens": 4, "total_tokens": 13}
            if server.down:
                return self.reply(503, "application/json", b'{"error":{"message":"overloaded"}}')
            if request.get("stream"):
                chunks = [
                    {"choices": [{"delta": {"content": f"from {name}"}}], "usage": None},
                    {"choices": [], "usage": usage},
                ]
                body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
                return self.reply(200, "text/event-stream", body.encode())
            answer = {"choices": [{"message": {"role": "assistant", "content": f"from {name}"}}], "usage": usage}
            self.reply(200, "application/json", json.dumps(answer).encode())

        def reply(self, status, kind, body):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.down = False
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, seen


CONFIG = f"""
[providers.pa]
kind = "openai"
base_url = "http://{HOST_FROM_GUEST}:{PORT_A}/v1"
secret = "pa"

[providers.pb]
kind = "openai"
base_url = "http://{HOST_FROM_GUEST}:{PORT_B}/v1"

[models.alpha]
provider = "pa"
name = "upstream-alpha"
input_cost = 1.0
output_cost = 2.0

[models.beta]
provider = "pb"
name = "upstream-beta"

[aliases]
default = ["alpha", "beta"]
"""


def main():
    arch = sys.argv[1]
    step = STEP[arch]
    (server_a, seen_a), (server_b, seen_b) = provider("alpha", PORT_A), provider("beta", PORT_B)
    console = Console([os.path.join(ROOT, "image", "qemu.sh"), arch] + sys.argv[2:])
    try:
        console.expect(READY, BOOT_TIMEOUT[arch])
        console.expect(r"aether> ", step)
        console.send("model ls")
        console.expect(r"no models configured\r", step)
        console.expect(r"aether> ", step)
        console.send("sh")
        sh = Shell(console, step)
        sh.ok("dmesg -n 1")
        for _ in range(60):
            if sh.run("ip -4 -o addr show scope global | grep -q inet")[0] == 0:
                break
            time.sleep(1)
        else:
            raise AssertionError("guest network did not come up")
        token = sh.ok("aether token create infer-test").strip()
        ask = {"model": "default", "messages": [{"role": "user", "content": "hi"}]}

        def chat(body=ask, headers=()):
            return https("/v1/chat/completions", token, method="POST", body=body, headers=headers)

        # Nothing configured yet.
        code, reply = chat()
        assert code == 404 and "default" in reply["error"]["message"], reply
        assert https("/v1/chat/completions", method="POST", body=ask)[0] == 401, "no token accepted"

        # Configure; a broken configuration is refused and changes nothing.
        sh.ok("echo 'nonsense = 1' > /tmp/bad.toml")
        assert sh.run("aether model config /tmp/bad.toml")[0] != 0
        sh.write("/tmp/models.toml", CONFIG)
        listing = sh.ok("aether model config /tmp/models.toml")
        assert "default" in listing and "alpha, beta" in listing, listing

        # The provider needs a key that is not stored yet: fall through to beta.
        code, reply = chat()
        assert code == 200 and reply["choices"][0]["message"]["content"] == "from beta", reply
        assert not seen_a, "provider reached without its key"

        sh.ok(f"echo {KEY} | aether secret set pa")
        assert sh.ok("stat -c %a /data/secrets/providers /data/secrets/providers/pa").split() == ["700", "600"]
        code, reply = chat()
        assert code == 200 and reply["choices"][0]["message"]["content"] == "from alpha", reply
        assert seen_a[-1] == ("upstream-alpha", f"Bearer {KEY}", "/v1/chat/completions"), seen_a[-1]

        # Streaming passes through.
        code, stream = chat({**ask, "stream": True}, headers=["x-aether-priority: interactive"])
        assert code == 200 and "from alpha" in stream and stream.rstrip().endswith("data: [DONE]"), stream
        assert chat(headers=["x-aether-priority: urgent"])[0] == 400

        # Provider down: the next model in the chain answers.
        server_a.down = True
        code, reply = chat()
        assert code == 200 and reply["choices"][0]["message"]["content"] == "from beta", reply
        server_a.down = False

        # Switch the alias; the next request uses the new model.
        before = len(seen_a)
        assert "default -> beta" in sh.ok("aether model use default beta")
        code, reply = chat()
        assert code == 200 and reply["choices"][0]["message"]["content"] == "from beta", reply
        assert len(seen_a) == before, "old model used after the switch"
        assert sh.run("aether model use default ghost")[0] != 0, "unknown model accepted"
        models = {m["id"] for m in https("/v1/models", token)[1]["data"]}
        assert models == {"default", "alpha", "beta"}, models

        # One event per attempt, with measurements.
        events = sh.json_lines("aether events --limit 1000")
        runs = [e for e in events if e["kind"].startswith("inference.")]
        summary = [(e["kind"].split(".")[1], e["data"]["model"]) for e in runs]
        assert summary == [
            ("failed", "alpha"), ("completed", "beta"),      # key missing
            ("completed", "alpha"),                          # key stored
            ("completed", "alpha"),                          # streamed
            ("failed", "alpha"), ("completed", "beta"),      # provider down
            ("completed", "beta"),                           # after the switch
        ], summary
        done = runs[2]["data"]
        assert (done["input_tokens"], done["output_tokens"]) == (9, 4), done
        assert abs(done["cost_usd"] - 17e-6) < 1e-12, done
        assert done["alias"] == "default" and done["provider"] == "pa" and done["node"] == "aether", done
        assert all(k in done for k in ("queue_ms", "first_byte_ms", "total_ms")), done
        assert runs[3]["data"]["stream"] is True and runs[3]["data"]["priority"] == "realtime"
        assert runs[4]["data"]["error"] == "status 503", runs[4]
        assert any(e["kind"] == "model.alias_changed" for e in events)
        assert KEY not in json.dumps(events), "provider key leaked into events"
        assert KEY not in sh.ok("cat /data/events/events.jsonl /run/aether/aetherd.log")
        assert KEY not in json.dumps(https("/v1/inference", token)[1])
        # Keys cannot be set or read over the network.
        assert https("/v1/inference/secrets/pa", token, method="PUT", body="x")[0] in (404, 405)

        # Agents reach models through their sandbox proxy, within their manifest.
        # (busybox wget turns POST into GET behind a proxy, so the request
        # is written out by hand.)
        def post(model):
            body = json.dumps({"model": model, "messages": [{"role": "user", "content": "hi"}]})
            head = (
                "POST http://aether/v1/chat/completions HTTP/1.1\\r\\nHost: aether\\r\\n"
                f"Content-Type: application/json\\r\\nContent-Length: {len(body)}\\r\\n\\r\\n"
            )
            return f"printf '{head}%s' '{body}' | busybox nc 127.0.0.1 3128; echo;"

        script = post("default") * 3 + post("alpha")
        script += "busybox wget -q -T 20 -O - http://aether/v1/models 2>&1; echo; env | grep -c aether/v1"
        allowed = '[models]\nallow = ["beta"]\ntoken_budget = 20\n[models.map]\ndefault = "beta"\n'
        sh.ok(f"aether agent run {sh.manifest('thinker', script, allowed)}")
        info = sh.wait_exit("thinker")
        out = sh.ok("aether agent logs thinker")
        # Two answers (13 tokens each) fit a budget of 20 only until it is
        # used up; `default` was overridden to beta; alpha is not allowed.
        assert out.count("from beta") == 2, out
        assert out.count("HTTP/1.1 200 OK") == 2, out
        assert out.count("HTTP/1.1 429") == 1 and "token budget used up (26 of 20)" in out, out
        assert out.count("HTTP/1.1 403") == 1 and "may not use model 'alpha'" in out, out
        assert '"id":"beta"' in out and '"id":"default"' in out and '"id":"alpha"' not in out, out
        # AETHER_MODEL_URL, OPENAI_BASE_URL and AETHER_STORE_URL
        assert out.rstrip().endswith("3"), out
        assert (info["tokens_used"], info["token_budget"]) == (26, 20), info

        # An agent whose manifest names no models has no model access.
        sh.ok(f"aether agent run {sh.manifest('mute', post('default'))}")
        sh.wait_exit("mute")
        mute = sh.ok("aether agent logs mute")
        assert "HTTP/1.1 403" in mute and "no model access" in mute and "from" not in mute, mute

        events = sh.json_lines("aether events --limit 1000")
        by_agent = [(e["kind"], e["data"].get("model")) for e in events
                    if e.get("agent") == "thinker" and e["kind"].startswith("inference.")]
        assert by_agent == [
            ("inference.completed", "beta"), ("inference.completed", "beta"),
            ("inference.denied", None), ("inference.denied", None),
        ], by_agent

        # The configuration survives a restart of the control plane.
        sh.ok("kill $(pidof aetherd)")
        for _ in range(100):
            if sh.run("aether status >/dev/null 2>&1")[0] == 0:
                break
            time.sleep(0.2)
        else:
            raise AssertionError("aetherd was not restarted")
        assert "default" in sh.ok("aether model ls") and "-> beta" in sh.ok("aether model ls")
        code, reply = chat()
        assert code == 200 and reply["choices"][0]["message"]["content"] == "from beta", reply

        console.send("exit")
        console.expect(r"aether> ", step)
        console.send("poweroff")
        console.expect(r"shutting down", step)
        assert console.proc.wait(timeout=step) == 0
    except BaseException as error:
        console.proc.kill()
        print(console.log[-5000:])
        print(f"\nINFERENCE TEST FAILED ({arch}): {error!r}")
        return 1
    finally:
        server_a.shutdown()
        server_b.shutdown()

    print(f"INFERENCE TEST PASSED ({arch})")
    print(f"  requests routed   {len(seen_a) + len(seen_b)}")
    print(f"  round trip        {done['total_ms']} ms through the router to a provider on the host")
    return 0


if __name__ == "__main__":
    sys.exit(main())
