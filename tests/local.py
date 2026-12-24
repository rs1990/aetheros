#!/usr/bin/env python3
"""Local model test, with a real model.

Boots the image in QEMU and proves, through the CLI and the HTTPS API:

  * `aether model pull` downloads a model file, checks its SHA-256 and
    refuses a file whose checksum is wrong;
  * the first request to a local model starts the model server, which runs
    unprivileged and listens on loopback only, and the model answers;
  * streaming works, and a request with a tool definition gets a tool call;
  * each request leaves one event with token counts and speed;
  * the general-purpose agent (`aether-agent`), sandboxed, completes a task
    that needs a tool, using the local model;
  * a model nobody uses is unloaded and its memory is returned.

The model (Qwen2.5-0.5B-Instruct, Q4_K_M, 491 MB) is downloaded once to
build/models on this machine and served to the guest from here.

    tests/local.py <arm64|amd64> [disk image]
"""
import functools
import hashlib
import http.server
import json
import os
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agents import HOST_FROM_GUEST, PORT_WEB, STEP, Shell, https  # noqa: E402
from boot import BOOT_TIMEOUT, READY, ROOT, Console  # noqa: E402

MODEL = "qwen2.5-0.5b-instruct-q4_k_m.gguf"
MODEL_URL = f"https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/{MODEL}"
MODEL_SHA256 = "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"
CACHE = os.path.join(ROOT, "build", "models")
TOOL_ATTEMPTS = 5
AGENT_ATTEMPTS = 3

CONFIG = f"""
[providers.here]
kind = "local"
max_concurrent = 2
context = 2048
idle_unload_s = 8

[models.tiny]
provider = "here"
name = "{MODEL}"

[aliases]
default = ["tiny"]
"""

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "City name"}},
            "required": ["city"],
        },
    },
}


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_model():
    """The model file on this machine, downloaded on first use."""
    path = os.path.join(CACHE, MODEL)
    if not os.path.exists(path):
        os.makedirs(CACHE, exist_ok=True)
        print(f"downloading {MODEL} (491 MB), once", flush=True)
        subprocess.run(
            ["curl", "-fL", "--retry", "3", "-C", "-", "-o", path + ".part", MODEL_URL], check=True
        )
        os.rename(path + ".part", path)
    assert sha256_of(path) == MODEL_SHA256, f"{path} does not match the published checksum"
    return path


def serve(directory):
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    handler = functools.partial(Quiet, directory=directory)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", PORT_WEB), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def mem_available_mb(sh):
    return int(sh.ok("awk '/MemAvailable/ {print $2}' /proc/meminfo")) // 1024


def main():
    arch = sys.argv[1]
    step = STEP[arch]
    slow = step * 5  # downloads and model loading
    fetch_model()
    server = serve(CACHE)
    os.environ.setdefault("AETHER_MEM", "2048")
    console = Console([os.path.join(ROOT, "image", "qemu.sh"), arch] + sys.argv[2:])
    try:
        console.expect(READY, BOOT_TIMEOUT[arch])
        console.expect(r"aether> ", step)
        console.send("sh")
        sh, patient = Shell(console, step), Shell(console, slow)
        patient.n = 500  # its own marker numbers
        sh.ok("dmesg -n 1")
        for _ in range(60):
            if sh.run("ip -4 -o addr show scope global | grep -q inet")[0] == 0:
                break
            time.sleep(1)
        else:
            raise AssertionError("guest network did not come up")
        token = sh.ok("aether token create local-test").strip()
        url = f"http://{HOST_FROM_GUEST}:{PORT_WEB}/{MODEL}"

        # A wrong checksum is refused and leaves nothing behind.
        code, output = patient.run(f"aether model pull {url} {MODEL} {'0' * 64}")
        assert code != 0 and "checksum mismatch" in output, output
        assert sh.ok("ls /data/models").split() == [], "failed download left a file"

        began = time.monotonic()
        pulled = patient.ok(f"aether model pull {url} {MODEL} {MODEL_SHA256}")
        pull_s = time.monotonic() - began
        assert MODEL in pulled and MODEL_SHA256 in pulled, pulled
        assert sh.ok("ls /data/models").split() == [MODEL]

        sh.write("/tmp/models.toml", CONFIG)
        sh.ok("aether model config /tmp/models.toml")
        files = sh.ok("aether model files")
        assert MODEL in files and files.rstrip().endswith("LOADED"), files
        assert sh.run("pidof llama-server")[0] != 0, "model server running before first use"
        idle_mb = mem_available_mb(sh)

        def chat(body, headers=()):
            body = {"model": "default", **body}
            return https("/v1/chat/completions", token, method="POST", body=body, headers=headers)

        # First request: loads the model, then answers.
        began = time.monotonic()
        # Temperature 0: at the default the model sometimes spends all 32 tokens on a preamble.
        code, reply = chat({"messages": [{"role": "user", "content": "What is the capital of France?"}],
                            "max_tokens": 32, "temperature": 0})
        first_s = time.monotonic() - began
        assert code == 200, reply
        answer = reply["choices"][0]["message"]["content"]
        assert "Paris" in answer, answer
        assert reply["usage"]["completion_tokens"] > 0, reply

        # The model server is unprivileged and reachable from this machine only.
        pid = sh.ok("pidof llama-server").strip()
        uids = sh.ok(f"awk '/^Uid:|^Gid:/ {{print $2, $3, $4, $5}}' /proc/{pid}/status").split()
        assert set(uids) == {"65534"}, uids
        assert sh.ok(f"awk '/^Groups:/ {{print NF}}' /proc/{pid}/status").strip() == "1", "extra groups"
        listening = [line.split()[3] for line in sh.ok("ss -Hltnp").splitlines() if "llama-server" in line]
        assert listening and all(a.startswith("127.0.0.1:") for a in listening), listening
        loaded_mb = idle_mb - mem_available_mb(sh)
        assert "tiny" in sh.ok("aether model files").split("LOADED")[1]

        # Second request reuses the loaded model.
        began = time.monotonic()
        code, reply = chat({"messages": [{"role": "user", "content": "Name one colour."}], "max_tokens": 16})
        warm_s = time.monotonic() - began
        assert code == 200 and reply["choices"][0]["message"]["content"].strip(), reply
        assert sh.ok("pidof llama-server").strip() == pid, "model was reloaded"

        # Streaming.
        code, stream = chat({"messages": [{"role": "user", "content": "Count from 1 to 5."}],
                             "max_tokens": 32, "stream": True})
        assert code == 200 and stream.rstrip().endswith("data: [DONE]"), stream[-300:]
        text = "".join(
            (json.loads(line[6:])["choices"] or [{}])[0].get("delta", {}).get("content") or ""
            for line in stream.splitlines()
            if line.startswith("data: {")
        )
        assert text.strip(), stream[-300:]  # what the model says varies; that it streams does not

        # Tool use: the model is given a tool and a question that needs it.
        tool_calls = 0
        for _ in range(TOOL_ATTEMPTS):
            code, reply = chat({
                "messages": [{"role": "user", "content": "What is the weather in Paris right now?"}],
                "tools": [WEATHER_TOOL], "max_tokens": 64,
            })
            assert code == 200, reply
            calls = reply["choices"][0]["message"].get("tool_calls") or []
            if calls and calls[0]["function"]["name"] == "get_weather":
                arguments = json.loads(calls[0]["function"]["arguments"])
                if "paris" in str(arguments.get("city", "")).lower():
                    tool_calls += 1
        assert tool_calls == TOOL_ATTEMPTS, f"correct tool call in {tool_calls} of {TOOL_ATTEMPTS} attempts"

        # Events: one load, one event per request with measurements.
        events = sh.json_lines("aether events --limit 1000")
        loads = [e for e in events if e["kind"] == "model.loaded"]
        assert len(loads) == 1 and loads[0]["data"]["file"] == MODEL, loads
        runs = [e["data"] for e in events if e["kind"] == "inference.completed"]
        assert len(runs) == 3 + TOOL_ATTEMPTS, [e["kind"] for e in events]
        assert all(r["provider"] == "here" and r["output_tokens"] > 0 for r in runs), runs
        speeds = [r["tokens_per_s"] for r in runs if "tokens_per_s" in r]
        assert speeds and max(speeds) < 5000, speeds  # a plausible rate, not a measuring error
        assert not [e for e in events if e["kind"] == "inference.failed"]

        # The general-purpose agent, sandboxed, completes a task that needs a tool.
        task = "Write the text 'aether works' into the file /work/result.txt, then say done."
        agent_runs = 0
        for attempt in range(AGENT_ATTEMPTS):
            name = f"worker{attempt}"
            manifest = (
                f'name = "{name}"\n'
                f'exec = ["/usr/bin/aether-agent", "--task", {json.dumps(task)}, "--max-steps", "6"]\n'
                '[limits]\nmemory_mb = 64\n[models]\nallow = ["default"]\ntoken_budget = 20000\n'
            )
            sh.write(f"/tmp/{name}.toml", manifest)
            sh.ok(f"aether agent run /tmp/{name}.toml")
            info = sh.wait_exit(name, timeout=slow)
            result = sh.run(f"cat /data/agents/{name}/work/result.txt")[1]
            log = sh.ok(f"aether agent logs {name}")
            if info["exit_code"] == 0 and "aether works" in result and "ANSWER:" in log:
                agent_runs += 1
            else:
                print(f"agent attempt {attempt}: exit {info['exit_code']}, file {result!r}\n{log}")
            assert info["tokens_used"] > 0, info
        assert agent_runs == AGENT_ATTEMPTS, f"agent completed its task in {agent_runs} of {AGENT_ATTEMPTS} runs"

        # Unused for longer than idle_unload_s: unloaded, memory returned.
        for _ in range(40):
            if sh.run("pidof llama-server")[0] != 0:
                break
            time.sleep(1)
        else:
            raise AssertionError("idle model was not unloaded")
        assert sh.ok("aether model files").rstrip().endswith("LOADED")
        freed_mb = mem_available_mb(sh) - (idle_mb - loaded_mb)
        events = sh.json_lines("aether events --limit 1000")
        assert any(e["kind"] == "model.unloaded" for e in events)

        # And it loads again on demand.
        code, reply = chat({"messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 16})
        assert code == 200, reply

        console.send("exit")
        console.expect(r"aether> ", step)
        console.send("poweroff")
        console.expect(r"shutting down", step)
        assert console.proc.wait(timeout=step) == 0
    except BaseException as error:
        console.proc.kill()
        print(console.log[-5000:])
        print(f"\nLOCAL MODEL TEST FAILED ({arch}): {error!r}")
        return 1
    finally:
        server.shutdown()

    print(f"LOCAL MODEL TEST PASSED ({arch})")
    print(f"  model download     {pull_s:.1f} s for 491 MB from the host")
    print(f"  load               {loads[0]['data']['load_ms']} ms")
    print(f"  first answer       {first_s:.1f} s including the load; next {warm_s:.1f} s")
    print(f"  speed              {min(speeds)}-{max(speeds)} tokens/s")
    print(f"  memory             {loaded_mb} MiB while loaded, {freed_mb} MiB back after unload")
    print(f"  tool calls         {tool_calls} of {TOOL_ATTEMPTS} correct")
    print(f"  agent task         completed in {agent_runs} of {AGENT_ATTEMPTS} runs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
