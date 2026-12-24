#!/usr/bin/env python3
"""Interoperation test: other AI systems and this machine.

Boots the image in QEMU and proves, from this host as the other system:

  * a service (an agent kept on the machine) takes tasks and returns
    results, one at a time, and survives a control-plane restart;
  * tokens carry scopes and a rate limit, and a request outside them is
    refused and recorded;
  * an MCP client lists the tools its token allows and calls an agent and
    the store through them;
  * an A2A client reads the agent cards, round-trips a task and cancels one;
  * agents on the machine use an MCP server and an A2A agent on this host,
    registered as peers: only with the manifest's permission, and without
    ever holding the peer's key;
  * the general-purpose agent offers a peer's tools to its model and calls
    them (the model here is a scripted stand-in, so the result is exact).

    tests/interop.py <arm64|amd64> [disk image]
"""
import hashlib
import http.server
import json
import os
import threading
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agents import HOST_FROM_GUEST, STEP, Shell, https  # noqa: E402
from boot import BOOT_TIMEOUT, READY, ROOT, Console  # noqa: E402

SERVICES = {
    "echo": ("Repeats what it is told.", 'echo "working on it"; echo "ANSWER: you said: $AETHER_TASK"'),
    # Its work directory is kept from one task to the next.
    "count": ("Counts its tasks.", 'n=$(cat /work/n 2>/dev/null || echo 0); n=$((n+1)); echo $n > /work/n; echo "ANSWER: task $n"'),
    "slow": ("Takes its time.", 'sleep 30; echo "ANSWER: late"'),
    "broken": ("Always fails.", "echo oops >&2; exit 3"),
}


PORT_EXTERNAL = int(os.environ.get("PORT_TEST_MODEL_A", "41053"))
EXTERNAL = f"http://{HOST_FROM_GUEST}:{PORT_EXTERNAL}"
EXTERNAL_KEY = "key-of-the-external-system"

# The scripted model: asks for the peer's tool, then answers with its result.
MODELS = f"""
[providers.script]
kind = "openai"
base_url = "{EXTERNAL}/v1"

[models.scripted]
provider = "script"
name = "scripted"

[aliases]
default = ["scripted"]
"""


def external_system():
    """Another AI system on this host: an MCP server at /mcp, an A2A agent at
    /agent, and (for the agent under test) a scripted model at /v1.
    Returns the list of (path, method, Authorization) it has seen."""
    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def reply(self, status, body=None, headers=()):
            payload = json.dumps(body).encode() if body is not None else b""
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            for name, value in headers:
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(payload)

        def authorised(self):
            return self.headers.get("Authorization") == f"Bearer {EXTERNAL_KEY}"

        def do_GET(self):
            seen.append((self.path, "GET", self.headers.get("Authorization")))
            if self.path == "/agent/.well-known/agent-card.json" and self.authorised():
                return self.reply(200, {"name": "helper", "description": "Reverses text.",
                                        "url": f"{EXTERNAL}/agent", "protocolVersion": "0.3.0"})
            self.reply(401 if not self.authorised() else 404, {"error": "no"})

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            method = request.get("method")
            seen.append((self.path, method, self.headers.get("Authorization")))
            if self.path == "/v1/chat/completions":
                return self.reply(200, self.model(request))
            if not self.authorised():
                return self.reply(401, {"error": "a key is required"})
            params = request.get("params") or {}
            if self.path == "/mcp":
                result, headers = self.mcp(method, params)
                if result is None:
                    return self.reply(202)
            elif self.path == "/agent" and method == "message/send":
                text = params["message"]["parts"][0]["text"]
                result, headers = {"kind": "task", "id": "ext-1", "contextId": "ext-1",
                                   "status": {"state": "completed"},
                                   "artifacts": [{"artifactId": "a", "parts": [{"kind": "text", "text": text[::-1]}]}]}, ()
            else:
                return self.reply(404, {"error": "no"})
            self.reply(200, {"jsonrpc": "2.0", "id": request["id"], "result": result}, headers)

        def mcp(self, method, params):
            if method == "initialize":
                return ({"protocolVersion": "2025-06-18", "capabilities": {"tools": {}},
                         "serverInfo": {"name": "external", "version": "1"}}, [("Mcp-Session-Id", "ext-session")])
            if method == "notifications/initialized":
                return None, ()
            assert self.headers.get("Mcp-Session-Id") == "ext-session", dict(self.headers)
            if method == "tools/list":
                number = {"type": "number"}
                return ({"tools": [{"name": "add", "description": "Adds two numbers.",
                                    "inputSchema": {"type": "object", "properties": {"a": number, "b": number},
                                                    "required": ["a", "b"]}}]}, ())
            arguments = params.get("arguments", {})
            if params["name"] != "add" or not all(isinstance(arguments.get(k), (int, float)) for k in "ab"):
                return {"content": [{"type": "text", "text": "add needs numbers a and b"}], "isError": True}, ()
            return {"content": [{"type": "text", "text": str(arguments["a"] + arguments["b"])}]}, ()

        def model(self, request):
            last = request["messages"][-1]
            offered = [tool["function"]["name"] for tool in request.get("tools", [])]
            if last["role"] == "tool":
                message = {"role": "assistant", "content": f"The sum is {last['content']}."}
            elif "ext__add" in offered:
                call = {"id": "call-1", "type": "function",
                        "function": {"name": "ext__add", "arguments": json.dumps({"a": 2, "b": 3})}}
                message = {"role": "assistant", "content": "", "tool_calls": [call]}
            else:
                message = {"role": "assistant", "content": f"I have no adding tool, only {offered}."}
            usage = {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25}
            return {"choices": [{"message": message}], "usage": usage}

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", PORT_EXTERNAL), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return seen


def through_proxy(method, path, body=None):
    """Shell text that sends one request to the control plane from inside a sandbox."""
    payload = json.dumps(body) if body is not None else ""
    head = f"{method} http://aether{path} HTTP/1.1\\r\\nHost: aether\\r\\nContent-Type: application/json\\r\\nContent-Length: {len(payload)}\\r\\nConnection: close\\r\\n\\r\\n"
    return f"printf '{head}%s' '{payload}' | busybox nc 127.0.0.1 3128; echo;"


def rpc(path, token, method, params=None):
    """One JSON-RPC call; returns (HTTP status, reply)."""
    body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}
    return https(path, token, method="POST", body=body)


def main():
    arch = sys.argv[1]
    step = STEP[arch]
    external = external_system()
    console = Console([os.path.join(ROOT, "image", "qemu.sh"), arch] + sys.argv[2:])
    report = {}
    try:
        console.expect(READY, BOOT_TIMEOUT[arch])
        console.expect(r"aether> ", step)
        console.send("sh")
        sh = Shell(console, step)
        sh.ok("dmesg -n 1")
        for _ in range(50):
            if sh.run("ip -4 addr show | grep -q 'inet 10\\.'")[0] == 0:
                break
            time.sleep(0.2)

        # --- Services ---------------------------------------------------
        assert sh.ok("aether service ls") == ""
        for name, (description, script) in SERVICES.items():
            path = sh.manifest(name, script, f'description = "{description}"\n')
            assert f"installed {name}" in sh.ok(f"aether service install {path}")
        listing = sh.ok("aether service ls")
        assert all(f"{name:<24} {SERVICES[name][0]}" in listing for name in SERVICES), listing

        started = time.monotonic()
        assert sh.ok("aether service ask echo hello there").strip() == "you said: hello there"
        report["task_ms"] = round((time.monotonic() - started) * 1000)
        assert sh.ok("aether service ask count x").strip() == "task 1"
        assert sh.ok("aether service ask count x").strip() == "task 2"
        code, output = sh.run("aether service ask broken x")
        assert code != 0 and "failed: oops" in output, (code, output)
        code, output = sh.run("aether service ask nobody x")
        assert code != 0 and "no such service" in output, (code, output)
        # The task text reaches the agent unchanged, whatever it contains.
        tricky = "it's \"quoted\" $HOME `id` ; rm -rf / \\ é"
        sh.write("/tmp/tricky", tricky)
        # (Compared by checksum in the guest: the serial console is not UTF-8 clean.)
        expected = hashlib.sha256(f"you said: {tricky}\n".encode()).hexdigest()
        assert expected in sh.ok('aether service ask echo "$(cat /tmp/tricky)" | sha256sum')
        # A service is an ordinary sandboxed agent while it runs.
        assert sh.agent("echo")["state"] == "exited"

        # --- Tokens: scopes and rate limits -----------------------------
        admin = sh.ok("aether token create admin-peer").strip()
        runner = sh.ok("aether token create mcp-peer agents.run,store.read").strip()
        reader = sh.ok("aether token create reader store.read").strip()
        limited = sh.ok("aether token create limited agents.read 5").strip()
        models = sh.ok("aether token create models-only models").strip()
        code, output = sh.run("aether token create bad no.such.scope")
        assert code != 0 and "unknown scope" in output, output
        listing = sh.ok("aether token ls")
        assert "mcp-peer" in listing and "agents.run,store.read" in listing and "5/min" in listing, listing

        assert https("/v1/status", reader)[0] == 200
        assert https("/v1/agents", reader)[0] == 403
        assert https("/v1/services", reader)[0] == 403
        assert https("/v1/store/entries/notes", reader)[0] == 200
        code, reply = https("/v1/store/entries/notes/a.txt", reader, method="PUT", body="x")
        assert code == 403 and "store.write" in reply["error"], (code, reply)
        assert https("/v1/services/echo/tasks", reader, method="POST", body={"input": "x"})[0] == 403
        assert https("/v1/agents", runner)[0] == 403, "agents.run does not include agents.read"
        code, task = https("/v1/services/echo/tasks", runner, method="POST", body={"input": "over https", "wait_s": 30})
        assert code == 200 and task["state"] == "completed" and task["output"] == "you said: over https", task
        assert https(f"/v1/tasks/{task['id']}", runner)[1]["output"] == "you said: over https"
        # Starting an agent from any manifest stays with admin.
        manifest = 'name = "free"\nexec = ["/bin/true"]\n'
        assert https("/v1/agents", runner, method="POST", body=manifest)[0] == 403

        codes = [https("/v1/agents", limited)[0] for _ in range(7)]
        assert codes == [200] * 5 + [429] * 2, codes
        assert https("/v1/status", reader)[0] == 200, "one peer's limit does not affect another"

        # --- MCP --------------------------------------------------------
        assert rpc("/mcp", None, "tools/list")[0] == 401
        assert rpc("/mcp", "aeth_" + "0" * 64, "tools/list")[0] == 401
        code, hello = rpc("/mcp", runner, "initialize", {
            "protocolVersion": "2025-06-18", "capabilities": {},
            "clientInfo": {"name": "interop-test", "version": "1"}})
        assert code == 200 and hello["result"]["protocolVersion"] == "2025-06-18", hello
        assert hello["result"]["serverInfo"]["name"] == "aetheros"
        note = {"jsonrpc": "2.0", "method": "notifications/initialized"}
        assert https("/mcp", runner, method="POST", body=note) == (202, None)
        assert https("/mcp", runner)[0] == 405, "no server-sent stream is offered"

        def tools(token):
            return [t["name"] for t in rpc("/mcp", token, "tools/list")[1]["result"]["tools"]]

        def call(token, name, **arguments):
            reply = rpc("/mcp", token, "tools/call", {"name": name, "arguments": arguments})[1]
            if "error" in reply:
                return "refused", reply["error"]["message"]
            result = reply["result"]
            return ("error" if result["isError"] else "ok"), result["content"][0]["text"]

        agents = [f"agent_{name}" for name in sorted(SERVICES)]
        assert tools(runner) == ["status", "store_search", "store_list", "store_read", "task_result"] + agents, tools(runner)
        assert tools(reader) == ["status", "store_search", "store_list", "store_read"]
        assert tools(models) == ["status"]

        started = time.monotonic()
        assert call(runner, "agent_echo", task="hello from MCP") == ("ok", "you said: hello from MCP")
        report["mcp_call_ms"] = round((time.monotonic() - started) * 1000)
        assert call(runner, "agent_broken", task="x") == ("error", "oops")
        assert call(reader, "agent_echo", task="x")[0] == "refused"
        assert call(runner, "store_write", namespace="notes", path="a.txt", text="x")[0] == "refused"
        assert json.loads(call(runner, "status")[1])["agents"]["known"] >= 3
        assert call(admin, "store_write", namespace="notes", path="plan/next.txt", text="Ship the gateway on Friday.")[0] == "ok"
        assert call(reader, "store_read", namespace="notes", path="plan/next.txt") == ("ok", "Ship the gateway on Friday.")
        assert "plan/next.txt" in call(reader, "store_list", namespace="notes")[1]
        assert sh.ok("aether store get notes plan/next.txt") == "Ship the gateway on Friday."
        # No embedding model is configured in this test: the reason comes through.
        kind, text = call(reader, "store_search", query="when do we ship")
        assert kind == "error" and "embed" in text, text

        # A task that outlasts the call is collected later. (`slow` takes 30 s;
        # the call itself would wait 50, so ask for the result of a queued one.)
        code, queued = https("/v1/services/slow/tasks", runner, method="POST", body={"input": "x"})
        assert code == 202 and queued["state"] in ("submitted", "working"), queued
        kind, text = call(runner, "task_result", task=queued["id"])
        assert kind == "ok" and text.startswith("Still working."), text

        # --- A2A --------------------------------------------------------
        assert https("/a2a", None)[0] == 401
        assert https("/a2a", reader)[0] == 403
        code, cards = https("/a2a", runner)
        assert code == 200 and [c["name"] for c in cards["agents"]] == sorted(SERVICES), cards
        code, card = https("/a2a/echo/.well-known/agent-card.json", runner)
        assert code == 200 and card["url"] == "https://aether/a2a/echo", card
        assert card["description"] == SERVICES["echo"][0] and card["capabilities"]["streaming"] is False
        assert https("/a2a/nobody/.well-known/agent-card.json", runner)[0] == 404

        def message(text, blocking):
            return {"message": {"kind": "message", "role": "user", "messageId": "m-1",
                                "parts": [{"kind": "text", "text": text}]},
                    "configuration": {"blocking": blocking}}

        started = time.monotonic()
        code, reply = rpc("/a2a/echo", runner, "message/send", message("hello from A2A", True))
        report["a2a_task_ms"] = round((time.monotonic() - started) * 1000)
        task = reply["result"]
        assert code == 200 and task["kind"] == "task" and task["status"]["state"] == "completed", reply
        assert task["artifacts"][0]["parts"] == [{"kind": "text", "text": "you said: hello from A2A"}]
        assert rpc("/a2a/echo", runner, "tasks/get", {"id": task["id"]})[1]["result"] == task
        assert rpc("/a2a/count", runner, "tasks/get", {"id": task["id"]})[1]["error"]["code"] == -32001
        failed = rpc("/a2a/broken", runner, "message/send", message("x", True))[1]["result"]
        assert failed["status"]["state"] == "failed", failed
        assert failed["status"]["message"]["parts"][0]["text"] == "oops"
        assert rpc("/a2a/echo", reader, "message/send", message("x", True))[0] == 403

        # Cancel: the queued task from above never runs, the running one is stopped.
        later = rpc("/a2a/slow", runner, "message/send", message("y", False))[1]["result"]
        assert later["status"]["state"] == "submitted", later
        assert rpc("/a2a/slow", runner, "tasks/cancel", {"id": later["id"]})[1]["result"]["status"]["state"] == "canceled"
        for _ in range(50):
            if sh.agent("slow")["state"] == "running":
                break
            time.sleep(0.1)
        started = time.monotonic()
        canceled = rpc("/a2a/slow", runner, "tasks/cancel", {"id": queued["id"]})[1]["result"]
        assert canceled["status"]["state"] == "canceled", canceled
        info = sh.wait_exit("slow", timeout=10)
        assert info["reason"] == "stopped" and time.monotonic() - started < 10, info
        assert rpc("/a2a/slow", runner, "tasks/cancel", {"id": queued["id"]})[1]["error"]["code"] == -32002
        # The service is free again.
        assert sh.ok("aether service ask count x").strip() == "task 3"

        # --- Outbound: this machine's agents use other systems ------------
        sh.ok(f"echo {EXTERNAL_KEY} | aether secret set ext-key")
        assert "added ext" in sh.ok(f"aether peer add ext mcp {EXTERNAL}/mcp ext-key")
        assert "added helper" in sh.ok(f"aether peer add helper a2a {EXTERNAL}/agent ext-key")
        assert "added nokey" in sh.ok(f"aether peer add nokey mcp {EXTERNAL}/mcp")
        code, output = sh.run("aether peer add Bad mcp ftp://x")
        assert code != 0, output
        listing = sh.ok("aether peer ls")
        assert f"mcp  {EXTERNAL}/mcp  key: ext-key" in listing and "helper" in listing, listing
        assert "add" in sh.ok("aether peer tools ext") and "Adds two numbers." in sh.ok("aether peer tools ext")
        assert "ask" in sh.ok("aether peer tools helper") and "Reverses text." in sh.ok("aether peer tools helper")
        started = time.monotonic()
        assert sh.ok("""aether peer call ext add '{"a": 2, "b": 40}'""").strip() == "42"
        report["peer_call_ms"] = round((time.monotonic() - started) * 1000)
        assert sh.ok("""aether peer call helper ask '{"message": "stressed"}'""").strip() == "desserts"
        code, output = sh.run("""aether peer call ext add '{"a": "x"}'""")
        assert code != 0 and "add needs numbers" in output, output
        code, output = sh.run("aether peer tools nokey")
        assert code != 0 and "401" in output, output

        # A sandboxed agent with `ext` in its manifest, and no network access.
        script = (
            through_proxy("GET", "/v1/peers/tools")
            + through_proxy("POST", "/v1/peers/call", {"peer": "ext", "tool": "add", "arguments": {"a": 20, "b": 22}})
            + through_proxy("POST", "/v1/peers/call", {"peer": "helper", "tool": "ask", "arguments": {"message": "x"}})
            + 'echo "url=$AETHER_PEERS_URL";'
            + f" busybox wget -q -T 3 -O - {EXTERNAL}/mcp 2>&1; echo \" direct=$?\";"
            + " env | grep -c ext-key;"
        )
        caller = sh.manifest("caller", script, '[peers]\nallow = ["ext"]\n')
        sh.ok(f"aether agent run {caller}")
        sh.wait_exit("caller")
        out = sh.ok("aether agent logs caller")
        assert '"name":"ext__add"' in out and '"peer":"ext"' in out and "helper" not in out.split("url=")[0].split("403")[0], out
        assert '{"is_error":false,"text":"42"}' in out, out
        assert "403 Forbidden" in out and "may not use the peer 'helper'" in out, out
        assert "url=http://aether/v1/peers" in out, out
        assert "direct=0" not in out, "the agent reached the peer directly"
        assert EXTERNAL_KEY not in out, "the peer's key reached the sandbox"
        # Without [peers], nothing is offered.
        script = through_proxy("GET", "/v1/peers/tools") + 'echo "url=[$AETHER_PEERS_URL]";'
        sh.ok(f"aether agent run {sh.manifest('nopeers', script)}")
        sh.wait_exit("nopeers")
        out = sh.ok("aether agent logs nopeers")
        assert '{"errors":[],"tools":[]}' in out and "url=[]" in out, out

        # The general-purpose agent, as a service: its model is offered the
        # peer's tool, calls it, and answers with the result.
        sh.write("/tmp/models.toml", MODELS)
        sh.ok("aether model config /tmp/models.toml")
        adder = (
            'name = "adder"\ndescription = "Adds numbers with an external tool."\n'
            'exec = ["/usr/bin/aether-agent"]\n[models]\nallow = ["default"]\n[peers]\nallow = ["ext"]\n'
        )
        sh.write("/tmp/adder.toml", adder)
        sh.ok("aether service install /tmp/adder.toml")
        started = time.monotonic()
        assert sh.ok("aether service ask adder add two and three").strip() == "The sum is 5."
        report["agent_peer_ms"] = round((time.monotonic() - started) * 1000)
        # The whole chain: an external A2A client -> an agent here -> an external MCP tool.
        chain = rpc("/a2a/adder", runner, "message/send", message("add two and three", True))[1]["result"]
        assert chain["artifacts"][0]["parts"][0]["text"] == "The sum is 5.", chain
        # The same agent without the peer has no such tool.
        sh.write("/tmp/plain.toml", adder.replace("adder", "plain").replace('[peers]\nallow = ["ext"]\n', ""))
        sh.ok("aether service install /tmp/plain.toml")
        assert "I have no adding tool" in sh.ok("aether service ask plain add two and three")

        # The external system saw the key on every MCP and A2A request, and one
        # MCP session reused across all of them.
        peer_requests = [r for r in external if r[0] in ("/mcp", "/agent", "/agent/.well-known/agent-card.json")]
        with_key = [r for r in peer_requests if r[2] == f"Bearer {EXTERNAL_KEY}"]
        assert len(peer_requests) - len(with_key) == 1, "only the peer registered without a key came without one"
        assert [r[1] for r in external if r[0] == "/mcp"].count("initialize") == 2, external
        assert all(r[2] is None for r in external if r[0] == "/v1/chat/completions"), "the model got no peer key"

        # --- Everything is on the event bus -----------------------------
        events = sh.json_lines("aether events --limit 1000")

        def seen(kind, **data):
            return [e for e in events if e["kind"] == kind and all(e["data"].get(k) == v for k, v in data.items())]

        assert seen("task.submitted", via="mcp", peer="mcp-peer")
        assert seen("task.submitted", via="a2a", peer="mcp-peer")
        assert seen("task.submitted", via="api", peer=None), "the operator's own tasks"
        assert seen("task.finished", state="canceled") and seen("task.finished", state="failed")
        assert seen("mcp.call", tool="agent_echo", peer="mcp-peer", ok=True)
        assert seen("mcp.call", tool="agent_broken", ok=False)
        assert seen("peer.denied", peer="reader", reason="needs scope agents.run")
        assert seen("peer.denied", peer="limited", reason="rate limit")
        assert seen("peer.denied", peer=None, reason="no valid token")
        assert seen("token.created", label="mcp-peer", scopes=["agents.run", "store.read"])
        assert "hello from MCP" not in json.dumps(events), "task texts are not logged"
        assert [e for e in seen("peer.call", peer="ext", tool="add", ok=True) if e.get("agent") == "caller"]
        assert [e for e in seen("peer.call", peer="ext", tool="add", ok=True) if e.get("agent") == "adder"]
        assert seen("peer.call", peer="helper", tool="ask", ok=True)
        assert [e for e in seen("peer.denied", peer="helper") if e.get("agent") == "caller"]
        assert seen("peer.added", peer="ext")[0]["data"]["kind"] == "mcp"
        assert EXTERNAL_KEY not in json.dumps(events), "keys are not logged"

        # --- Services and tokens survive a control-plane restart --------
        old = sh.ok("pidof aetherd").strip()
        sh.ok(f"kill -9 {old}")
        for _ in range(50):
            if sh.run("aether status > /dev/null 2>&1")[0] == 0 and sh.ok("pidof aetherd").strip() != old:
                break
            time.sleep(0.2)
        else:
            raise AssertionError("aetherd was not restarted")
        after = sh.ok("aether service ls")
        assert all(f"{name:<24} {SERVICES[name][0]}\n" in after for name in SERVICES), after
        assert "adder" in after
        assert call(runner, "agent_count", task="x") == ("ok", "task 4")
        assert "removed broken" in sh.ok("aether service rm broken")
        assert "agent_broken" not in tools(runner)
        assert "ext" in sh.ok("aether peer ls"), "peers survive the restart"
        assert sh.ok("""aether peer call ext add '{"a": 1, "b": 1}'""").strip() == "2"
        assert "removed nokey" in sh.ok("aether peer rm nokey") and "nokey" not in sh.ok("aether peer ls")
        assert https("/a2a/broken/.well-known/agent-card.json", runner)[0] == 404
        assert "revoked" in sh.ok("aether token revoke mcp-peer")
        assert rpc("/mcp", runner, "tools/list")[0] == 401

        console.send("exit")
        console.expect(r"aether> ", step)
        console.send("poweroff")
        console.proc.wait(timeout=60)
    except Exception as error:
        console.proc.kill()
        print(console.log[-6000:])
        traceback.print_exc()
        print(f"\nINTEROP TEST FAILED ({arch}): {error!r}")
        return 1
    print(f"INTEROP TEST PASSED ({arch})")
    print(f"  a task             {report['task_ms']} ms through the CLI")
    print(f"  MCP agent call     {report['mcp_call_ms']} ms from this host")
    print(f"  A2A task           {report['a2a_task_ms']} ms from this host")
    print(f"  peer tool call     {report['peer_call_ms']} ms through the CLI")
    print(f"  agent + peer tool  {report['agent_peer_ms']} ms (two model turns and one tool call)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
