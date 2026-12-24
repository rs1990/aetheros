#!/usr/bin/env python3
"""Semantic store test, with real embedding models.

Boots the image in QEMU and proves, through the CLI, the HTTPS API, the
file view and a sandboxed agent:

  * entries are stored and found by meaning (the queries paraphrase the
    texts they should find), also a passage inside a long entry;
  * the store is a read-only file tree at /aether/fs;
  * an agent reaches only the namespaces its manifest lists;
  * everything is still there, and searchable without embedding anything
    again, after the machine reboots;
  * pointing `embed` at another model re-embeds in the background while
    every search in the meantime still succeeds;
  * over its size limit the store drops the least recently used entries
    and keeps pinned ones.

Two small embedding models (bge-small-en-v1.5, 37 MB, and
all-MiniLM-L6-v2, 25 MB) are downloaded once to build/models.

    tests/store.py <arm64|amd64> [disk image]
"""
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agents import HOST_FROM_GUEST, PORT_WEB, STEP, Shell, https  # noqa: E402
from boot import BOOT_TIMEOUT, READY, ROOT, Console  # noqa: E402
from local import CACHE, serve, sha256_of  # noqa: E402

HUB = "https://huggingface.co"
MODELS = {
    "bge": (
        "bge-small-en-v1.5-q8_0.gguf",
        f"{HUB}/CompendiumLabs/bge-small-en-v1.5-gguf/resolve/main/bge-small-en-v1.5-q8_0.gguf",
        "ec38e8da142596baa913124ae50550de284b6916bf59577ef2f0cb9660c2f514",
    ),
    "minilm": (
        "all-MiniLM-L6-v2-Q8_0.gguf",
        f"{HUB}/second-state/All-MiniLM-L6-v2-Embedding-GGUF/resolve/main/all-MiniLM-L6-v2-Q8_0.gguf",
        "263215c3cadd6e16740741a7624ab4cbb6c8e777688bd5331ecfbf5681c2f8ed",
    ),
}

# Each embedding model has its own provider, so both can be loaded at once
# while the store changes from one to the other.
CONFIG = "".join(
    f"""
[providers.{provider}]
kind = "local"
max_concurrent = 1
context = 512

[models.{model}]
provider = "{provider}"
name = "{MODELS[model][0]}"
embedding = true
"""
    for provider, model in (("e1", "bge"), ("e2", "minilm"))
) + '\n[aliases]\nembed = ["bge"]\n'

MANUAL = "\n\n".join(
    [f"Section {i}. Water the tomato plants in row {i} early in the morning, and check the "
     f"leaves for aphids before the sun is high. Compost goes on bed {i} in spring." for i in range(1, 16)]
    + ["Troubleshooting. To reset the router, hold the recessed button for ten seconds until "
       "the light blinks amber, then wait two minutes for it to start again."]
    + [f"Section {i}. Prune the apple trees in orchard {i} during winter, and store the "
       f"harvest in crates in the cool cellar until it is sold." for i in range(16, 31)]
)

ENTRIES = {
    ("notes", "bread.txt"): "To make bread, mix flour, water, yeast and salt. Knead the dough, "
    "let it rise, then bake it in a hot oven until the crust is golden.",
    ("notes", "orbit.txt"): "The rocket reached orbit and docked with the space station after a "
    "six hour flight. The crew will stay aboard for five months.",
    ("notes", "rates.txt"): "The central bank raised interest rates by a quarter point to slow "
    "inflation, and signalled further increases later this year.",
    ("notes", "guides/manual.txt"): MANUAL,
    ("work", "schedule.txt"): "The quarterly planning meeting has moved to Thursday afternoon "
    "in the large conference room.",
}

# Query -> the entry it should find first. The queries paraphrase: they
# share at most an incidental word with the text.
QUERIES = {
    "how do I make a loaf at home": "notes/bread.txt",
    "astronauts travelling to a satellite": "notes/orbit.txt",
    "monetary policy and the cost of borrowing": "notes/rates.txt",
    "restore the network device after a fault": "notes/guides/manual.txt",
    "which day do the staff meet to discuss the coming quarter": "work/schedule.txt",
}


def fetch(name, url, sha256):
    path = os.path.join(CACHE, name)
    if not os.path.exists(path):
        os.makedirs(CACHE, exist_ok=True)
        print(f"downloading {name}, once", flush=True)
        subprocess.run(["curl", "-fL", "--retry", "3", "-o", path + ".part", url], check=True)
        os.rename(path + ".part", path)
    assert sha256_of(path) == sha256, f"{path} does not match the published checksum"


def raw(method, path, body=""):
    """A shell command that sends one request to the agent proxy by hand
    (busybox wget turns POST and PUT into GET behind a proxy)."""
    head = (
        f"{method} http://aether/v1/store{path} HTTP/1.1\\r\\nHost: aether\\r\\n"
        f"Content-Length: {len(body)}\\r\\n\\r\\n"
    )
    return f"printf '{head}%s' '{body}' | busybox nc 127.0.0.1 3128; echo;"


def main():
    arch = sys.argv[1]
    step = STEP[arch]
    slow = step * 5
    for name, url, sha256 in MODELS.values():
        fetch(name, url, sha256)
    server = serve(CACHE)
    console = Console([os.path.join(ROOT, "image", "qemu.sh"), arch] + sys.argv[2:])
    try:
        def shell(first):
            console.expect(READY, BOOT_TIMEOUT[arch])
            console.expect(r"aether> ", step)
            console.send("sh")
            sh, patient = Shell(console, step), Shell(console, slow)
            sh.n, patient.n = first, first + 500
            sh.ok("dmesg -n 1")
            return sh, patient

        sh, patient = shell(0)
        for _ in range(60):
            if sh.run("ip -4 -o addr show scope global | grep -q inet")[0] == 0:
                break
            time.sleep(1)
        else:
            raise AssertionError("guest network did not come up")
        token = sh.ok("aether token create store-test").strip()

        def search(query, namespaces=None, expect=200):
            body = {"query": query}
            if namespaces:
                body["namespaces"] = namespaces
            status, reply = https("/v1/store/search", token, method="POST", body=body)
            assert status == expect, (status, reply)
            return reply

        def top(query, namespaces=None):
            reply = search(query, namespaces)
            names = [f"{r['ns']}/{r['path']}" for r in reply["results"]]
            return (names[0] if names else None), reply["model"]

        def status():
            return https("/v1/store", token)[1]

        def check_queries(model):
            for query, expected in QUERIES.items():
                assert top(query) == (expected, model), (query, top(query))

        # With no embedding model, entries are kept and search says why not.
        assert "index:   none" in sh.ok("aether store status")
        sh.write("/tmp/early.txt", "stored before any model was configured")
        assert "indexing later" in sh.ok("aether store put scratch early.txt /tmp/early.txt")
        assert search("anything", expect=503)["error"].startswith("no embedding model")

        for name, _, sha256 in MODELS.values():
            patient.ok(f"aether model pull http://{HOST_FROM_GUEST}:{PORT_WEB}/{name} {name} {sha256}")
        sh.write("/tmp/models.toml", CONFIG)
        sh.ok("aether model config /tmp/models.toml")

        # Store through the CLI; the first write loads the model.
        put_ms = []
        for (ns, path), text in ENTRIES.items():
            sh.write("/tmp/entry.txt", text)
            started = time.monotonic()
            out = patient.ok(f"aether store put {ns} {path} /tmp/entry.txt")
            put_ms.append(int((time.monotonic() - started) * 1000))
            assert "pieces indexed" in out, out
        sh.ok("head -c 3000 /dev/urandom > /tmp/blob.bin")
        assert "not text" in sh.ok("aether store put notes blob.bin /tmp/blob.bin")
        assert sh.ok("aether store get notes bread.txt") == ENTRIES[("notes", "bread.txt")]
        sh.ok("aether store get notes blob.bin | cmp - /tmp/blob.bin")
        listing = sh.ok("aether store ls notes")
        assert [line.split()[1] for line in listing.splitlines()] == [
            "blob.bin", "bread.txt", "guides/manual.txt", "orbit.txt", "rates.txt"], listing
        assert sh.ok("aether store ls notes guides/").split()[1] == "guides/manual.txt"

        # Found by meaning. What was stored before the model is found too,
        # once the background indexer has reached it.
        started = time.monotonic()
        check_queries("bge")
        search_ms = int((time.monotonic() - started) * 1000 / len(QUERIES))
        assert top("which day do the staff meet to discuss the coming quarter", ["notes"])[0] != "work/schedule.txt"
        for _ in range(30):
            if status()["index"]["pending"] == 0:
                break
            time.sleep(1)
        assert top("saved ahead of the model setup", ["scratch"])[0] == "scratch/early.txt"
        shown = sh.ok("aether store search 'astronauts travelling to a satellite'")
        assert shown.split()[1] == "notes/orbit.txt", shown
        before = status()
        assert before["entries"] == 7 and before["index"]["model"] == "bge", before
        assert before["index"]["vectors"] >= 10, before  # the manual is several pieces
        sh.ok("pidof llama-server")  # the embedding model runs on this machine

        # The file view: ordinary tools, read-only, current content.
        assert "aether-store /aether/fs fuse" in sh.ok("cat /proc/mounts")
        assert sh.ok("ls /aether/fs").split() == ["notes", "scratch", "work"]
        assert sh.ok("ls /aether/fs/notes").split() == [
            "blob.bin", "bread.txt", "guides", "orbit.txt", "rates.txt"]
        assert sh.ok("cat /aether/fs/notes/bread.txt") == ENTRIES[("notes", "bread.txt")]
        sh.ok("cmp /aether/fs/notes/blob.bin /tmp/blob.bin")
        sh.ok(f"test $(wc -c < /aether/fs/notes/guides/manual.txt) = {len(MANUAL)}")
        assert sh.ok("grep -rl rocket /aether/fs").split() == ["/aether/fs/notes/orbit.txt"]
        assert sh.ok("stat -c '%a %s' /aether/fs/notes/bread.txt").split() == [
            "444", str(len(ENTRIES[("notes", "bread.txt")]))]
        assert sh.run("echo x > /aether/fs/notes/new.txt")[0] != 0
        assert sh.run("rm /aether/fs/notes/bread.txt")[0] != 0
        assert sh.run("cat /aether/fs/notes/absent.txt")[0] != 0
        sh.write("/tmp/entry.txt", "replaced")
        sh.ok("aether store put work schedule.txt /tmp/entry.txt")
        assert sh.ok("cat /aether/fs/work/schedule.txt") == "replaced"
        sh.write("/tmp/entry.txt", ENTRIES[("work", "schedule.txt")])
        sh.ok("aether store put work schedule.txt /tmp/entry.txt")

        # The control plane is killed and restarted by init: the view works again.
        old = sh.ok("pidof aetherd").strip()
        sh.ok(f"kill -9 {old}")
        for _ in range(50):
            if sh.run("aether status > /dev/null 2>&1")[0] == 0 and sh.ok("pidof aetherd").strip() != old:
                break
            time.sleep(0.2)
        else:
            raise AssertionError("aetherd was not restarted")
        assert sh.ok("cat /aether/fs/notes/bread.txt") == ENTRIES[("notes", "bread.txt")]
        assert sh.ok("grep -c aether-store /proc/mounts").strip() == "1", "no stale mount is left"

        # A sandboxed agent: reads `notes`, writes `scratch`, nothing else.
        get = "busybox wget -q -T 20 -O - http://aether/v1/store/entries/%s 2>&1; echo \" rc=$?\";"
        script = (
            get % "notes/bread.txt" + get % "work/schedule.txt" + get % "scratch/early.txt"
            + raw("PUT", "/entries/scratch/out.txt", "written by the agent")
            + raw("PUT", "/entries/notes/evil.txt", "should not be stored")
            + raw("DELETE", "/entries/notes/bread.txt")
            + raw("POST", "/search", json.dumps({"query": "which day do the staff meet to discuss the coming quarter"}))
            + raw("POST", "/search", json.dumps({"query": "x", "namespaces": ["work"]}))
            + "echo url=$AETHER_STORE_URL"
        )
        spaces = '[store]\nread = ["notes"]\nwrite = ["scratch"]\n'
        sh.ok(f"aether agent run {sh.manifest('reader', script, spaces)}")
        sh.wait_exit("reader")
        out = sh.ok("aether agent logs reader")
        assert ENTRIES[("notes", "bread.txt")] + " rc=0" in out, out
        assert out.count("403 Forbidden") == 5, out  # work, scratch read, notes write x2, work search
        assert "may not read the namespace 'work'" in out and "may not write the namespace 'notes'" in out, out
        assert out.count("HTTP/1.1 200 OK") == 2 and '"ns":"work"' not in out, out
        assert '"ns":"notes"' in out and "url=http://aether/v1/store" in out, out
        assert sh.ok("aether store get scratch out.txt") == "written by the agent"
        assert sh.run("aether store get notes evil.txt")[0] != 0
        assert sh.ok("aether store get notes bread.txt") == ENTRIES[("notes", "bread.txt")]
        sh.ok(f"aether agent run {sh.manifest('mute', get % 'notes/bread.txt')}")
        sh.wait_exit("mute")
        assert "403" in sh.ok("aether agent logs mute")
        events = sh.json_lines("aether events --limit 1000")
        denied = [e for e in events if e["kind"] == "store.denied"]
        assert [e.get("agent") for e in denied] == ["reader"] * 5 + ["mute"], denied
        assert any(e["kind"] == "store.put" and e.get("agent") == "reader" for e in events)

        # Reboot the machine. Everything is there and searchable, and
        # nothing but the queries is embedded again.
        before = status()
        console.send("exit")
        console.expect(r"aether> ", step)
        console.send("reboot")
        sh, patient = shell(1000)
        after = status()
        assert after == before, (before, after)
        check_queries("bge")
        assert sh.ok("cat /aether/fs/notes/orbit.txt") == ENTRIES[("notes", "orbit.txt")]
        events = sh.json_lines("aether events --limit 1000")
        boot = max(i for i, e in enumerate(events) if e["kind"] == "system.started")
        embedded = [e for e in events[boot:] if e["kind"] == "inference.completed"]
        assert len(embedded) == len(QUERIES) and all(
            e["data"]["endpoint"] == "embeddings" and e["data"]["input_tokens"] < 20 for e in embedded
        ), embedded

        # Another embedding model: re-embedded in the background while
        # every search keeps succeeding; then the new model answers.
        sh.ok("aether model use embed minilm")
        searches = 0
        deadline = time.monotonic() + slow
        while status()["index"]["model"] != "minilm":
            assert time.monotonic() < deadline, status()
            query, expected = list(QUERIES.items())[searches % len(QUERIES)]
            found, model = top(query)
            assert found == expected or model == "minilm", (query, found, model)
            searches += 1
        check_queries("minilm")
        switched = status()
        assert switched["index"]["vectors"] == before["index"]["vectors"], switched
        assert switched["index"]["pending"] == 0, switched
        events = sh.json_lines("aether events --limit 1000")
        done = [e for e in events if e["kind"] == "store.reindexed"]
        assert len(done) == 1 and done[0]["data"]["previous"] == "bge", done
        background = [e for e in events if e["kind"] == "inference.completed"
                      and e["data"]["model"] == "minilm" and e["data"]["priority"] == "background"]
        assert background, "re-embedding runs at background priority"

        # Over the limit the least recently used entries go; pinned stay.
        sh.ok("aether store pin notes bread.txt")
        sh.ok("aether store limit 1")
        sh.ok("head -c 400000 /dev/urandom > /tmp/big.bin")
        for name in ("big1", "big2"):
            sh.ok(f"aether store put scratch {name} /tmp/big.bin")
        sh.ok("aether store get scratch big1 > /dev/null")  # big1 is now the fresher one
        sh.ok("aether store put scratch big3 /tmp/big.bin")
        left = sh.ok("aether store ls scratch").split()
        assert "big3" in left and "big1" in left and "big2" not in left, left
        assert "pinned" in sh.ok("aether store ls notes"), "the pinned entry stays"
        assert sh.ok("aether store ls work") == "", "older small entries went first"
        assert status()["bytes"] <= 0.85 * (1 << 20)
        events = sh.json_lines("aether events --limit 1000")
        assert any(e["kind"] == "store.evicted" and e["data"]["path"] == "big2" for e in events)
        assert top("how do I make a loaf at home")[0] == "notes/bread.txt"

        console.send("exit")
        console.expect(r"aether> ", step)
        console.send("poweroff")
        console.expect(r"shutting down", step)
        assert console.proc.wait(timeout=step) == 0
    except BaseException as error:
        console.proc.kill()
        print(console.log[-3000:])
        print(f"STORE TEST FAILED ({arch}): {error!r}")
        return 1
    finally:
        server.shutdown()
    print(f"STORE TEST PASSED ({arch})")
    print(f"  store an entry     {put_ms[0]} ms with the model load; then {min(put_ms[1:])}-{max(put_ms[1:])} ms")
    print(f"  search             {search_ms} ms each, {before['index']['vectors']} pieces indexed")
    print(f"  model change       {searches} searches answered while re-embedding")
    return 0


if __name__ == "__main__":
    sys.exit(main())
