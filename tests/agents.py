#!/usr/bin/env python3
"""Control-plane and sandbox test.

Boots the image in QEMU and proves, through the real CLI and API:

  * an agent cannot see another agent's files, the host's data, or write
    outside its own directories, and runs as an unprivileged user;
  * system calls that would widen the sandbox are refused;
  * an agent that exceeds its memory limit is killed and reported as `oom`;
  * the network is closed except for destinations its manifest allows;
  * stop works, and every step appears on the event bus in order;
  * the HTTPS API refuses requests without a token and serves them with one,
    including the WebSocket event stream.

    tests/agents.py <arm64|amd64> [disk image]
"""
import base64
import hashlib
import http.server
import json
import os
import socket
import ssl
import struct
import sys
import threading
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from boot import BOOT_TIMEOUT, READY, ROOT, Console  # noqa: E402

STEP = {"arm64": 60, "amd64": 300}
PORT_API = int(os.environ.get("PORT_API", "41051"))
# A web server on this machine that agents may or may not be allowed to reach.
# From inside the VM the host is 10.0.2.2.
PORT_WEB = int(os.environ.get("PORT_TEST_WEB", "41052"))
HOST_FROM_GUEST = "10.0.2.2"


class Shell:
    """Runs commands in the guest's rescue shell and returns their output."""

    def __init__(self, console, timeout):
        self.console, self.timeout, self.n = console, timeout, 0

    def run(self, command):
        # Both markers are computed by the guest, so the terminal's echo of
        # the typed line can never be mistaken for them.
        self.n += 1
        n, key = self.n, 1000 + self.n
        self.console.send(f"echo beg-{n}-$((1000+{n})); {command}; echo \"end-{n}-$?-$((1000+{n}))\"")
        begin = self.console.expect(rf"beg-{n}-{key}\r\n", self.timeout)
        end = self.console.expect(rf"end-{n}-(\d+)-{key}\r", self.timeout)
        output = self.console.log[begin.end():end.start()]
        return int(end.group(1)), output.replace("\r", "")

    def ok(self, command):
        code, output = self.run(command)
        assert code == 0, f"`{command}` failed ({code}):\n{output}"
        return output

    def manifest(self, name, script, extra=""):
        """Write a manifest that runs `script` with sh and return its path."""
        path = f"/tmp/{name}.toml"
        self.write(path, f'name = "{name}"\nexec = ["/bin/sh", "-c", {json.dumps(script)}]\n{extra}')
        return path

    def write(self, path, text):
        """Create a file in the guest with exactly this content."""
        encoded = base64.b64encode(text.encode()).decode()
        self.ok(f"echo {encoded} | base64 -d > {path}")

    def agent(self, name):
        return json.loads(self.ok(f"aether agent show {name}"))

    def json_lines(self, command):
        return [json.loads(line) for line in self.ok(command).split("\n") if line]

    def wait_exit(self, name, timeout=30):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            info = self.agent(name)
            if info["state"] == "exited":
                return info
            time.sleep(0.2)
        raise TimeoutError(f"agent {name} did not exit: {info}")


class Web(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = b"hello-from-host\n"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def https(path, token=None, fingerprint=None, method="GET", body=None, headers=()):
    """Call the forwarded API port. Returns (status, parsed body)."""
    context = ssl.create_default_context()
    # The certificate is self-signed; trust is by pinned fingerprint.
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    with socket.create_connection(("127.0.0.1", PORT_API), timeout=20) as raw:
        with context.wrap_socket(raw) as tls:
            if fingerprint:
                seen = hashlib.sha256(tls.getpeercert(binary_form=True)).hexdigest()
                assert seen == fingerprint, "TLS certificate does not match the pinned fingerprint"
            lines = [f"{method} {path} HTTP/1.1", "Host: aether", "Connection: close", *headers]
            if token:
                lines.append(f"Authorization: Bearer {token}")
            payload = json.dumps(body).encode() if body is not None else b""
            if body is not None:
                lines += ["Content-Type: application/json", f"Content-Length: {len(payload)}"]
            tls.sendall("\r\n".join(lines).encode() + b"\r\n\r\n" + payload)
            reply = b""
            while chunk := tls.recv(65536):
                reply += chunk
    head, _, body = reply.partition(b"\r\n\r\n")
    if b"transfer-encoding: chunked" in head.lower():
        body = dechunk(body)
    if b"text/event-stream" in head.lower():
        return int(head.split()[1]), body.decode()
    return int(head.split()[1]), json.loads(body) if body else None


def dechunk(data):
    out = b""
    while data:
        size, _, data = data.partition(b"\r\n")
        size = int(size.split(b";")[0], 16)
        if size == 0:
            break
        out, data = out + data[:size], data[size + 2:]
    return out


def websocket_events(token, after, count):
    """Read `count` events from the WebSocket stream, starting after `after`."""
    context = ssl.create_default_context()
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    raw = socket.create_connection(("127.0.0.1", PORT_API), timeout=20)
    tls = context.wrap_socket(raw)
    key = base64.b64encode(os.urandom(16)).decode()
    tls.sendall(
        (
            f"GET /v1/events/stream?after={after} HTTP/1.1\r\nHost: aether\r\n"
            f"Authorization: Bearer {token}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
        ).encode()
    )
    buffer = b""
    while b"\r\n\r\n" not in buffer:
        buffer += tls.recv(4096)
    head, _, buffer = buffer.partition(b"\r\n\r\n")
    assert b" 101 " in head.split(b"\r\n")[0], f"no WebSocket upgrade: {head[:80]!r}"

    def need(n):
        nonlocal buffer
        while len(buffer) < n:
            more = tls.recv(65536)
            assert more, "WebSocket closed early"
            buffer += more

    events = []
    while len(events) < count:
        need(2)
        opcode, length = buffer[0] & 0x0F, buffer[1] & 0x7F
        offset = 2
        if length == 126:
            need(4)
            length, offset = struct.unpack(">H", buffer[2:4])[0], 4
        elif length == 127:
            need(10)
            length, offset = struct.unpack(">Q", buffer[2:10])[0], 10
        need(offset + length)
        payload, buffer = buffer[offset:offset + length], buffer[offset + length:]
        if opcode == 1:
            events.append(json.loads(payload))
    tls.close()
    return events


def main():
    arch = sys.argv[1]
    step = STEP[arch]
    web = http.server.ThreadingHTTPServer(("127.0.0.1", PORT_WEB), Web)
    threading.Thread(target=web.serve_forever, daemon=True).start()
    console = Console([os.path.join(ROOT, "image", "qemu.sh"), arch] + sys.argv[2:])
    report = {}
    try:
        console.expect(READY, BOOT_TIMEOUT[arch])
        console.expect(r"aether> ", step)

        # The console shell reaches the control plane.
        console.send("status")
        idle = console.expect(r"aetherd: \S+ up \d+s, (\d+) kB resident\r", step)
        report["aetherd_idle_rss_kb"] = int(idle.group(1))
        console.expect(r"aether> ", step)
        console.send("agent ls")
        console.expect(r"no agents\r", step)
        console.expect(r"aether> ", step)
        console.send("sh")
        sh = Shell(console, step)
        # Kernel messages (such as the out-of-memory report this test
        # provokes) must not land in the middle of command output.
        sh.ok("dmesg -n 1")

        # Wait for the network (DHCP completes shortly after READY).
        for _ in range(60):
            if sh.run("ip -4 -o addr show scope global | grep -q inet")[0] == 0:
                break
            time.sleep(1)
        else:
            raise AssertionError("guest network did not come up")

        # --- Invalid input is refused ----------------------------------
        sh.ok("printf 'name = \"Bad Name\"\\nexec = [\"/bin/true\"]\\n' > /tmp/bad.toml")
        code, output = sh.run("aether agent run /tmp/bad.toml")
        assert code != 0 and "manifest" in output, output
        code, output = sh.run("aether agent stop nobody")
        assert code != 0 and "no such agent" in output, output

        # --- File isolation --------------------------------------------
        alpha = sh.manifest("alpha", "echo alpha-secret > /work/secret; echo alpha-up; exec sleep 600")
        sh.ok(f"aether agent run {alpha}")
        probe = (
            "echo uid=$(id -u);"
            "cat /data/agents/alpha/work/secret 2>&1;"
            "ls /data 2>&1; ls /; "
            "echo mine > /work/mine && echo work-writable;"
            "echo x > /tmp/t && echo tmp-writable;"
            "echo x > /usr/x 2>/dev/null || echo usr-readonly;"
            "echo x > /etc/x 2>/dev/null || echo etc-readonly;"
            "echo x > /x 2>/dev/null || echo root-readonly;"
            "ls /proc | grep -c '^[0-9]' | sed 's/^/procs=/';"
            "hostname;"
            "tail -n +3 /proc/net/dev | wc -l | sed 's/^/links=/';"
            "mkdir /tmp/m; busybox mount -t tmpfs none /tmp/m 2>/dev/null || echo mount-denied;"
            "unshare -U true 2>/dev/null || echo userns-denied;"
            "unshare -n true 2>/dev/null || echo netns-denied;"
            "grep -E '^(NoNewPrivs|Seccomp|CapEff):' /proc/self/status;"
            "echo probe-done"
        )
        sh.ok(f"aether agent run {sh.manifest('beta', probe)}")
        beta = sh.wait_exit("beta")
        log = sh.ok("aether agent logs beta")
        lines = log.split("\n")
        assert "probe-done" in lines, log
        uid = int(next(line for line in lines if line.startswith("uid=")).split("=")[1])
        assert uid >= 100000, f"agent ran as uid {uid}"
        assert "alpha-secret" not in log, "beta read alpha's file"
        assert "/data/agents/alpha/work/secret: No such file" in log, log
        for expected in [
            "work-writable", "tmp-writable", "usr-readonly", "etc-readonly", "root-readonly",
            "mount-denied", "userns-denied", "netns-denied",
            "beta",  # its own hostname
            "links=1",  # loopback only
            "NoNewPrivs:\t1", "Seccomp:\t2", "CapEff:\t0000000000000000",
        ]:
            assert expected in lines, f"missing {expected!r} in:\n{log}"
        procs = int(next(line for line in lines if line.startswith("procs=")).split("=")[1])
        assert procs <= 6, f"agent sees {procs} processes; expected only its own"
        assert beta["reason"] == "exited" and beta["exit_code"] == 0, beta
        # Each agent's files are where the host expects, owned by distinct users.
        assert sh.ok("cat /data/agents/alpha/work/secret").strip() == "alpha-secret"
        owners = sh.ok("stat -c %u /data/agents/alpha/work /data/agents/beta/work").split()
        assert len(set(owners)) == 2 and all(int(o) >= 100000 for o in owners), owners
        report["spawn_ms"] = [sh.agent("alpha")["spawn_ms"], beta["spawn_ms"]]

        # --- Memory limit ----------------------------------------------
        hog = sh.manifest("hog", "echo hog-start; tail /dev/zero", "[limits]\nmemory_mb = 32\ntmp_mb = 8\n")
        sh.ok(f"aether agent run {hog}")
        info = sh.wait_exit("hog", 60)
        assert info["reason"] == "oom", f"expected oom, got {info}"
        assert info["stats"]["oom_kills"] >= 1, info
        peak = info["stats"]["memory_peak_bytes"]
        assert peak <= 32 << 20, f"peak {peak} exceeded the 32 MiB limit"
        report["oom_peak_mib"] = round(peak / (1 << 20), 1)
        # The neighbour was not affected.
        assert sh.agent("alpha")["state"] == "running"

        # --- Process-count limit ---------------------------------------
        forks = sh.manifest(
            "forks",
            "for i in $(seq 1 40); do sleep 5 & done; wait; echo all-forked",
            "[limits]\npids = 16\n",
        )
        sh.ok(f"aether agent run {forks}")
        info = sh.wait_exit("forks", 60)
        log = sh.ok("aether agent logs forks")
        assert "all-forked" not in log and "fork" in log.lower(), log
        assert info["reason"] == "failed", info

        # --- Network ---------------------------------------------------
        url = f"http://{HOST_FROM_GUEST}:{PORT_WEB}/hello"
        fetch = (
            f"busybox wget -q -T 5 -O - {url} 2>&1; echo via-proxy=$?;"
            f"busybox wget -Y off -q -T 5 -O - {url} 2>&1; echo direct=$?"
        )
        allow = f'[network]\nallow = ["{HOST_FROM_GUEST}:{PORT_WEB}"]\n'
        sh.ok(f"aether agent run {sh.manifest('net-yes', fetch, allow)}")
        sh.wait_exit("net-yes", 60)
        log = sh.ok("aether agent logs net-yes")
        assert "hello-from-host" in log and "via-proxy=0" in log, log
        assert "direct=0" not in log, f"agent reached the network without the proxy:\n{log}"

        sh.ok(f"aether agent run {sh.manifest('net-no', fetch)}")
        sh.wait_exit("net-no", 60)
        log = sh.ok("aether agent logs net-no")
        assert "hello-from-host" not in log, f"denied agent reached the host:\n{log}"
        assert "via-proxy=0" not in log and "direct=0" not in log, log
        assert "403" in log, log

        # --- Stop ------------------------------------------------------
        began = time.monotonic()
        assert "alpha stopped" in sh.ok("aether agent stop alpha")
        report["stop_s"] = round(time.monotonic() - began, 2)
        assert sh.agent("alpha")["reason"] == "stopped"
        assert sh.run("ls /sys/fs/cgroup/aether/alpha")[0] != 0, "cgroup left behind"
        # A stopped agent can run again and still has its files.
        again = sh.manifest("alpha", "cat /work/secret")
        sh.ok(f"aether agent run {again}")
        sh.wait_exit("alpha")
        assert "alpha-secret" in sh.ok("aether agent logs alpha")
        # Same name twice at once is refused.
        slow = sh.manifest("slow", "exec sleep 600")
        sh.ok(f"aether agent run {slow}")
        code, output = sh.run(f"aether agent run {slow}")
        assert code != 0 and "already running" in output, output
        listing = sh.ok("aether agent ls")
        assert "slow" in listing and "running" in listing and "oom" in listing, listing

        # --- Events ----------------------------------------------------
        events = sh.json_lines("aether events --limit 1000")
        seqs = [e["seq"] for e in events]
        first = seqs[0]
        assert seqs == list(range(first, first + len(seqs))), f"events out of order or missing: {seqs}"
        assert any(e["kind"] == "system.started" for e in events), "no system.started event"

        def index(kind, agent, **data):
            for i, e in enumerate(events):
                if e["kind"] == kind and e.get("agent") == agent and all(
                    e["data"].get(k) == v for k, v in data.items()
                ):
                    return i
            raise AssertionError(f"no event {kind} for {agent} with {data}")

        assert index("agent.started", "alpha") < index("agent.started", "beta")
        assert index("agent.started", "beta") < index("agent.exited", "beta", reason="exited")
        assert index("agent.exited", "beta") < index("agent.started", "hog")
        assert index("agent.started", "hog") < index("agent.exited", "hog", reason="oom")
        allowed = index("net.allowed", "net-yes", host=HOST_FROM_GUEST, port=PORT_WEB)
        assert index("agent.started", "net-yes") < allowed < index("agent.exited", "net-yes")
        index("net.denied", "net-no", host=HOST_FROM_GUEST, port=PORT_WEB)
        assert index("agent.exited", "alpha", reason="stopped") > index("agent.exited", "net-no")
        # The same events are on disk, in the same order.
        on_disk = [e["seq"] for e in sh.json_lines("cat /data/events/events.jsonl")]
        assert on_disk == list(range(on_disk[0], on_disk[0] + len(on_disk))), on_disk
        assert on_disk[0] <= first and on_disk[-1] >= seqs[-1], "event log is behind memory"
        page = sh.json_lines(f"aether events --after {seqs[2]} --limit 2")
        assert [e["seq"] for e in page] == seqs[3:5], page

        # --- Remote API: TLS and tokens --------------------------------
        fingerprint = https("/v1/status")  # no token
        assert fingerprint[0] == 401, f"expected 401 without a token, got {fingerprint[0]}"
        assert https("/v1/status", token="aeth_" + "0" * 64)[0] == 401, "bogus token accepted"
        token = sh.ok("aether token create test-phone").strip()
        assert token.startswith("aeth_"), token
        pinned = hashlib.sha256(
            ssl.PEM_cert_to_DER_cert(sh.ok("cat /data/secrets/tls.crt"))
        ).hexdigest()
        code, status = https("/v1/status", token=token, fingerprint=pinned)
        assert code == 200 and status["tls_fingerprint_sha256"] == pinned, status
        assert status["agents"]["running"] == 1, status
        report["aetherd_rss_kb"] = status["rss_kb"]
        code, agents = https("/v1/agents", token=token)
        assert code == 200 and {a["name"] for a in agents["agents"]} >= {"alpha", "beta", "hog"}
        assert https("/v1/tokens", token=token)[0] == 404, "token management exposed remotely"
        mode = sh.ok("stat -c %a /data/secrets /data/secrets/tokens.json /data/secrets/tls.key").split()
        assert mode == ["700", "600", "600"], mode
        assert token not in sh.ok("cat /data/secrets/tokens.json"), "token stored in clear"

        stream = websocket_events(token, after=first - 1, count=5)
        assert [e["seq"] for e in stream] == seqs[:5], stream

        assert "revoked" in sh.ok("aether token revoke test-phone")
        assert https("/v1/status", token=token)[0] == 401, "revoked token still accepted"

        meminfo = dict(line.split(":") for line in sh.ok("cat /proc/meminfo").split("\n") if ":" in line)
        used_kb = int(meminfo["MemTotal"].split()[0]) - int(meminfo["MemAvailable"].split()[0])
        report["memory_used_mib"] = used_kb // 1024
        report["events"] = len(events)

        # --- Clean shutdown --------------------------------------------
        console.send("exit")
        console.expect(r"aether> ", step)
        console.send("poweroff")
        console.expect(r"shutting down", step)
        code = console.proc.wait(timeout=step)
        assert code == 0, f"QEMU exited with {code}"
    except BaseException as error:
        console.proc.kill()
        print(console.log[-6000:])
        print(f"\nAGENT TEST FAILED ({arch}): {error!r}")
        return 1
    finally:
        web.shutdown()

    print(f"AGENT TEST PASSED ({arch})")
    for key, value in report.items():
        print(f"  {key:<16} {value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
