#!/usr/bin/env python3
"""Web app test: a phone-sized headless browser against the machine.

Boots the image in QEMU and drives the web app the control plane serves,
as a person with a phone would:

  * pair by the one-time link `aether pair` shows; the link works once;
  * chat with a model (the reply streams, the conversation is kept) and
    with a service;
  * start an agent, watch it finish without reloading, read its output,
    stop a running one;
  * search the store and open an entry;
  * switch the default model, and see it take effect;
  * a token with fewer scopes sees less and is told why an action failed;
  * a revoked token returns the device to the pairing screen.

The models are stand-ins on this host, so replies are exact. Needs
Playwright with Chromium (`pip install playwright; playwright install chromium`).

    tests/web.py <arm64|amd64> [disk image]

With WEB_SHOTS=<directory>, pictures of each view are saved there.
"""
import hashlib
import http.server
import json
import os
import re
import sys
import threading
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agents import HOST_FROM_GUEST, PORT_API, STEP, Shell, https  # noqa: E402
from boot import BOOT_TIMEOUT, READY, ROOT, Console  # noqa: E402

PORT_MODELS = int(os.environ.get("PORT_TEST_MODEL_A", "41053"))
ORIGIN = f"https://127.0.0.1:{PORT_API}"

MODELS = f"""
[providers.host]
kind = "openai"
base_url = "http://{HOST_FROM_GUEST}:{PORT_MODELS}/v1"

[models.first]
provider = "host"
name = "first"

[models.second]
provider = "host"
name = "second"

[models.words]
provider = "host"
name = "words"
embedding = true

[aliases]
default = ["first"]
embed = ["words"]
"""

ENTRIES = {
    "bread.txt": "To make bread, mix flour, water, yeast and salt, then bake the loaf in a hot oven.",
    "orbit.txt": "The rocket reached orbit and docked with the space station after six hours.",
}


def word_vector(text):
    """A stand-in embedding: each word adds to one of 64 dimensions."""
    vector = [0.0] * 64
    for word in re.findall(r"[a-z]+", text.lower()):
        vector[int(hashlib.sha256(word.encode()).hexdigest(), 16) % 64] += 1.0
    length = sum(v * v for v in vector) ** 0.5 or 1.0
    return [v / length for v in vector]


def stand_in_models():
    """Chat models that repeat what they were told, and an embedding model."""

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/v1/embeddings":
                texts = request["input"] if isinstance(request["input"], list) else [request["input"]]
                data = [{"index": i, "embedding": word_vector(t)} for i, t in enumerate(texts)]
                usage = {"prompt_tokens": len(texts), "total_tokens": len(texts)}
                return self.reply("application/json", json.dumps({"data": data, "usage": usage}))
            turns = [m["content"] for m in request["messages"] if m["role"] == "user"]
            words = [f"{request['model']} heard: ", turns[-1], f" (turn {len(turns)})"]
            usage = {"prompt_tokens": 9, "completion_tokens": 4, "total_tokens": 13}
            if not request.get("stream"):
                message = {"role": "assistant", "content": "".join(words)}
                return self.reply("application/json", json.dumps({"choices": [{"message": message}], "usage": usage}))
            chunks = [{"choices": [{"delta": {"content": word}}]} for word in words]
            chunks.append({"choices": [], "usage": usage})
            body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
            self.reply("text/event-stream", body)

        def reply(self, kind, body):
            body = body.encode()
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", PORT_MODELS), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()


def pair_link(sh, label, scopes=""):
    """Start a pairing on the machine; returns (link, fingerprint shown)."""
    output = sh.ok(f"aether pair {label} {scopes} --host 127.0.0.1:{PORT_API}")
    link = re.search(rf"{re.escape(ORIGIN)}/#pair=[0-9a-f]{{32}}", output)
    fingerprint = re.search(r"\b[0-9a-f]{64}\b", output)
    assert link and fingerprint, output
    assert f"becomes '{label}'" in output and "works once, for 5 minutes" in output, output
    return link.group(0), fingerprint.group(0)


def drive(sh, report):
    from playwright.sync_api import expect, sync_playwright

    expect.set_options(timeout=15000)
    problems = []

    def watch(page):
        page.on("pageerror", lambda error: problems.append(f"page error: {error}"))
        # A refused request is also logged by the browser; those are checked on the page.
        page.on("console", lambda m: m.type == "error" and "Failed to load resource" not in m.text
                and problems.append(f"console: {m.text}"))

    def phone(browser):
        context = browser.new_context(ignore_https_errors=True, viewport={"width": 390, "height": 844},
                                      has_touch=True, is_mobile=True)
        context.set_default_timeout(15000)
        page = context.new_page()
        watch(page)
        return context, page

    def shot(page, name):
        if os.environ.get("WEB_SHOTS"):
            page.screenshot(path=os.path.join(os.environ["WEB_SHOTS"], f"{name}.png"))

    def say(page, text, expected):
        before = page.locator("#chat-log .bubble.reply").count()
        page.fill("#chat-input", text)
        page.press("#chat-input", "Enter")
        expect(page.locator("#chat-log .bubble.reply").nth(before)).to_have_text(expected)

    link, fingerprint = pair_link(sh, "phone")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        context, page = phone(browser)

        # --- Pairing ------------------------------------------------------
        started = time.monotonic()
        response = page.goto(link)
        policy = response.headers["content-security-policy"]
        assert "default-src 'self'" in policy and "frame-ancestors 'none'" in policy, policy
        expect(page.locator("#tabs")).to_be_visible()
        expect(page.locator("#link")).to_have_text("live")
        report["pair_ms"] = round((time.monotonic() - started) * 1000)
        expect(page.locator("#host")).to_contain_text("aether")
        assert "#" not in page.url, "the one-time code is left in the address bar"
        token = page.evaluate("localStorage.getItem('aether.token')")
        assert token.startswith("aeth_"), token
        assert "phone" in sh.ok("aether token ls")

        # The link works once: a second device gets nothing.
        other_context, other = phone(browser)
        other.goto(link)
        expect(other.locator("#pair-error")).to_contain_text("Pairing failed")
        shot(other, "pair")
        expect(other.locator("#tabs")).to_be_hidden()
        assert other.evaluate("localStorage.getItem('aether.token')") is None

        # --- Chat ---------------------------------------------------------
        expect(page.locator("#view-chat")).to_be_visible()
        expect(page.locator("#chat-target")).to_have_value("model:default")
        expect(page.locator("#chat-target option")).to_have_text(["model: default", "agent: echo"])
        say(page, "hello machine", "first heard: hello machine (turn 1)")
        say(page, "and again", "first heard: and again (turn 2)")  # the conversation is sent
        shot(page, "chat")
        page.select_option("#chat-target", "service:echo")
        expect(page.locator("#chat-log .bubble")).to_have_count(0)
        started = time.monotonic()
        say(page, "it's <b>ping</b>", "you said: it's <b>ping</b>")  # shown as text, not markup
        report["service_chat_ms"] = round((time.monotonic() - started) * 1000)
        assert page.locator("#chat-log b").count() == 0
        say(page, "fail", "no")  # a failed task shows what the agent said, marked as failed
        expect(page.locator("#chat-log .bubble.failed")).to_have_count(1)

        # --- Agents -------------------------------------------------------
        page.click("#tabs button[data-view=agents]")
        page.click("#service-list button:has-text('Ask')")
        expect(page.locator("#chat-target")).to_have_value("service:echo")
        expect(page.locator("#chat-log .bubble")).to_have_count(0)
        page.click("#tabs button[data-view=agents]")
        expect(page.locator("#service-list .name")).to_have_text(["echo"])
        expect(page.locator("#service-list .detail")).to_have_text(["Repeats the task."])
        page.click("#view-agents summary")
        page.click("#run-form button")
        expect(page.locator("#run-result")).to_have_text("Started hello.")
        # It finishes on its own; the page follows without a reload.
        expect(page.locator("li[data-agent=hello] .state")).to_have_text("finished")
        page.click("li[data-agent=hello] button:has-text('Output')")
        expect(page.locator("#viewer-text")).to_contain_text("hello from AetherOS")
        page.click("#viewer button")
        page.fill("#run-manifest", 'name = "sleeper"\nexec = ["/bin/sleep", "300"]\n')
        page.click("#run-form button")
        expect(page.locator("li[data-agent=sleeper] .state")).to_have_text("running")
        page.click("li[data-agent=sleeper] button:has-text('Stop')")
        expect(page.locator("li[data-agent=sleeper] .state")).to_have_text("stopped")
        expect(page.locator("li[data-agent=sleeper] button:has-text('Stop')")).to_have_count(0)
        assert sh.agent("sleeper")["reason"] == "stopped"
        shot(page, "agents")
        page.fill("#run-manifest", "name = ")
        page.click("#run-form button")
        expect(page.locator("#run-result.error")).to_contain_text("manifest")

        # --- Store --------------------------------------------------------
        page.click("#tabs button[data-view=store]")
        expect(page.locator("#namespace-list .name")).to_have_text(["notes"])
        expect(page.locator("#namespace-list .detail")).to_contain_text("2 entries")
        page.fill("#search-query", "how to bake a loaf of bread")
        page.press("#search-query", "Enter")
        expect(page.locator("#search-results .name").first).to_have_text("notes/bread.txt")
        expect(page.locator("#search-note")).to_contain_text("model words")
        shot(page, "store")
        page.locator("#search-results button").first.click()
        expect(page.locator("#viewer-title")).to_have_text("notes/bread.txt")
        expect(page.locator("#viewer-text")).to_have_text(ENTRIES["bread.txt"])
        page.click("#viewer button")

        # --- System: status, model picker, events -------------------------
        page.click("#tabs button[data-view=system]")
        expect(page.locator("#status")).to_contain_text(fingerprint)
        expect(page.locator("#event-list")).to_contain_text("agent.started hello")
        picker = page.locator("select[data-alias=default]")
        expect(picker).to_have_value("first")
        expect(picker.locator("option")).to_have_text(["first", "second"])  # chat models only
        expect(page.locator("select[data-alias=embed] option")).to_have_text(["words"])
        shot(page, "system")
        picker.select_option("second")
        expect(page.locator("select[data-alias=default]")).to_have_value("second")
        assert re.search(r"default\s+-> second", sh.ok("aether model ls")), sh.ok("aether model ls")
        page.click("#tabs button[data-view=chat]")
        page.select_option("#chat-target", "model:default")
        say(page, "who is this", "second heard: who is this (turn 1)")

        # Paired for good: a reload needs no new pairing.
        page.reload()
        expect(page.locator("#tabs")).to_be_visible()
        expect(page.locator("#link")).to_have_text("live")

        # --- A token with fewer scopes ------------------------------------
        viewer = sh.ok("aether token create viewer agents.read").strip()
        other.fill("#pair-token", "aeth_not-a-token")
        other.click("#pair-form button")
        expect(other.locator("#pair-error")).to_have_text("That token is not valid.")
        other.fill("#pair-token", viewer)
        other.click("#pair-form button")
        expect(other.locator("#tabs")).to_be_visible()
        expect(other.locator("#chat-target")).to_have_text("nothing to talk to yet")  # no models scope
        expect(other.locator("#chat-send")).to_be_disabled()
        other.click("#tabs button[data-view=agents]")
        expect(other.locator("li[data-agent=hello] .state")).to_have_text("finished")
        # It may look, not act: nothing it cannot do is offered.
        expect(other.locator("#service-list .name")).to_have_text(["echo"])
        expect(other.locator("#service-list button")).to_have_count(0)
        expect(other.locator("#run-agent")).to_be_hidden()
        status, reply = https("/v1/agents", viewer, method="POST", body={})
        assert status == 403 and reply["error"] == "this token lacks the scope 'admin'", (status, reply)
        other.click("#tabs button[data-view=store]")
        expect(other.locator("#namespace-list")).to_have_text("This token cannot list namespaces.")
        other.click("#tabs button[data-view=system]")
        other.click("#sign-out")
        expect(other.locator("#view-pair")).to_be_visible()
        assert other.evaluate("localStorage.getItem('aether.token')") is None

        # A second pairing with chosen scopes.
        link, _ = pair_link(sh, "tablet", "agents.read,models")
        other.goto(link)
        expect(other.locator("#tabs")).to_be_visible()
        expect(other.locator("#chat-target")).to_have_value("model:default")
        expect(other.locator("#chat-target option")).to_have_count(1)  # models, but no agents.run
        other.click("#tabs button[data-view=system]")
        expect(other.locator("select[data-alias=default]")).to_be_disabled()
        assert re.search(r"tablet\s+no limit\s+agents.read,models", sh.ok("aether token ls"))

        # --- Revoked: back to pairing --------------------------------------
        sh.ok("aether token revoke phone")
        page.click("#tabs button[data-view=agents]")
        expect(page.locator("#view-pair")).to_be_visible()
        expect(page.locator("#pair-error")).to_have_text("This device is not paired any more.")
        assert page.evaluate("localStorage.getItem('aether.token')") is None

        # Nothing overflows a phone screen.
        other.click("#tabs button[data-view=system]")
        width = other.evaluate("document.documentElement.scrollWidth")
        assert width <= 390, f"the page is {width} px wide on a 390 px screen"
        browser.close()
    assert not problems, problems


def main():
    arch = sys.argv[1]
    step = STEP[arch]
    stand_in_models()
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

        sh.write("/tmp/models.toml", MODELS)
        sh.ok("aether model config /tmp/models.toml")
        for name, text in ENTRIES.items():
            assert "pieces indexed" in sh.ok(f"echo '{text}' | aether store put notes {name}")
        script = 'if [ "$AETHER_TASK" = fail ]; then echo no; exit 1; fi; echo "you said: $AETHER_TASK"'
        manifest = sh.manifest("echo", script, 'description = "Repeats the task."\n')
        sh.ok(f"aether service install {manifest}")

        # --- Without a token: the app's files and nothing else -------------
        status, _ = https("/v1/agents")
        assert status == 401, status
        status, reply = https("/v1/pair", method="POST", body={"code": "0" * 32})
        assert status == 403 and "not valid" in reply["error"], (status, reply)
        code, output = sh.run("aether pair phone no.such.scope")
        assert code != 0 and "unknown scope" in output, output
        # A pairing ends after five wrong codes, so it cannot be guessed.
        link, _ = pair_link(sh, "guessed")
        for _ in range(5):
            assert https("/v1/pair", method="POST", body={"code": "f" * 32})[0] == 403
        status, _ = https("/v1/pair", method="POST", body={"code": link.rsplit("=", 1)[1]})
        assert status == 403, "the code still works after five wrong guesses"
        assert "guessed" not in sh.ok("aether token ls")
        # On the console the code is also drawn as a QR code.
        sh.ok(f"aether pair drawn --host 127.0.0.1:{PORT_API} > /tmp/pair.txt")
        blocks = int(sh.ok(r"grep -c $'\xe2\x96\x88' /tmp/pair.txt").strip())  # full block, in UTF-8
        assert blocks >= 15, f"no QR code drawn ({blocks} lines with blocks)"
        report["qr_rows"] = blocks

        drive(sh, report)

        events = sh.json_lines("aether events --limit 1000")
        kinds = [(e["kind"], (e["data"] or {}).get("label")) for e in events]
        assert ("pair.completed", "phone") in kinds and ("pair.completed", "tablet") in kinds, kinds
        assert ("pair.completed", "guessed") not in kinds
        assert "aeth_" not in json.dumps(events), "a token is in the event log"
        assert link.rsplit("=", 1)[1] not in json.dumps(events), "a pairing code is in the event log"
        report["rss_kb"] = int(sh.ok("grep VmRSS /proc/$(pidof aetherd)/status").split()[1])

        console.send("exit")
        console.expect(r"aether> ", step)
        console.send("poweroff")
        console.proc.wait(timeout=60)
    except Exception as error:
        console.proc.kill()
        print(console.log[-3000:])
        traceback.print_exc()
        print(f"\nWEB TEST FAILED ({arch}): {error!r}")
        return 1
    print(f"WEB TEST PASSED ({arch})")
    print(f"  pair and load      {report['pair_ms']} ms from link to live page")
    print(f"  task from the page {report['service_chat_ms']} ms")
    print(f"  QR code            {report['qr_rows']} rows on the console")
    print(f"  aetherd memory     {report['rss_kb']} kB after the session")


if __name__ == "__main__":
    sys.exit(main())
