# AetherOS build checklist

Foundation: Linux kernel + AetherOS userspace (own PID 1). Target: QEMU, then x86_64 UEFI.

This list follows the approved plan
(`~/.claude/plans/zazzy-chasing-valiant-of-51bdbb8b-05e7-4368-b0d0-64a6a7fdfc51.md`). Every
item of the plan's M0-M7 is here; requirements added later are placed around them, which
shifts the numbering:

| Approved plan | This list |
|---|---|
| M0 Repair the workspace | M0 (done) |
| M1 Boot to a prompt | M1 (done) |
| M2 aetherd and sandboxed agents | M2, plus the event bus |
| M3 Inference service | M3, plus model aliases and switching |
| M4 Persistent semantic store | M4 |
| (added) Interoperation with other AI systems | M5 |
| M5 Interaction: shell, SSH, phone, voice, image | M6 |
| (added) Dashboard: performance, evals, live agent view | M7 |
| M6 Cluster | M8, expanded for distributed operation |
| M7 Real hardware and efficiency | M9 |

## M0. Repair the workspace
- [x] Build on stable: drop `#![feature]`, import `Box`, add `rust-toolchain.toml`
- [x] Retire `aether-hal`, `aether-agents`, `rdma.rs`, `memory.rs` map; prune unused deps
- [x] Fix bus soundness (#3)
- [x] Fix retention scorer short-circuit (#11)
- [x] VFS: kind checks in `bind`, add `unbind` (#12, flaw #7)
- [x] Vector store: dimension errors as `Result` (#17)
- [x] Gossip: heartbeat liveness, observable Dead state (#7, #9)
- [x] Unit tests: scheduler, retention, VFS, vector store, gossip
- [x] CI workflow: fmt, clippy `-D warnings`, test
- [x] Done: `cargo test --workspace` and `cargo clippy --workspace -- -D warnings` pass

## M1. Boot to a prompt
- [x] `image/Dockerfile.builder`, `image/build-image.sh` (arm64, amd64)
- [x] `aether-init` (PID 1): mounts, modules, network, reaping, supervision, shutdown
- [x] Minimal `aesh` on tty1 + serial
- [x] `make run`, `tests/boot.py` (boot, shell, DHCP, reboot, /data persistence, power-off)
- [x] Done: `tests/boot.py` passes on arm64 and amd64, boot time reported

Measured 2026-12-23 (QEMU on Apple Silicon): arm64 with hardware acceleration reaches READY
2.3-3.3 s after kernel start with 73-85 MiB RAM in use; amd64 passes under emulation (75 s,
not representative). Image 429 MB (arm64) / 443 MB (amd64), of which 256 MB is the empty
data partition.

## M2. aetherd and sandboxed agents
- [x] aetherd: Unix-socket and HTTPS/WebSocket API, token auth, structured logs, state in `/data`
- [x] Sandbox: namespaces, cgroup v2, seccomp, landlock, manifest
- [x] Event bus: every agent start/stop, message, tool call and inference emits one structured
      event (ids, parent id, timestamps, sizes). Bounded in-memory ring plus append-only log on
      `/data`. This is the single source for the dashboard, evals and the agent graph
- [x] `aether` CLI: `agent run|ls|logs|stop`, `status`, `events`
- [x] Done: isolation, memory-limit and network-deny end-to-end test passes; events for the
      test run can be read back in order (`tests/agents.py`)

Measured 2026-12-23 (arm64, QEMU with hardware acceleration): agent spawn 18-29 ms from
request to the program running (target under 100 ms); aetherd 3-5 MB resident; 76 MiB RAM in
use at idle; kernel start to READY 0.9 s; image 431 MB. amd64 (emulated, not representative)
passes the same boot and agent tests: READY in 19 s, spawn 91-302 ms.

Differences from the plan, and what is left for later milestones:
- Agents get a dedicated unprivileged user each instead of a user namespace. Same effect
  for file ownership, and it lets seccomp refuse user namespaces outright, which removes
  the kernel attack surface they open.
- Events so far: system, agent lifecycle, network decisions, tokens. Message, tool-call and
  inference events arrive with the features that produce them (M3, M5).
- The manifest covers exec, limits, network and env. Tool, store-namespace and model grants
  arrive with M3 and M4.
- Hardening left for M9: mask `/proc`, give agents a minimal `/etc`, seccomp allow-list,
  per-token permissions, rate limit on failed tokens.

## M3. Inference service and model switching
- [x] `llama-server` (llama.cpp, pinned commit, built from source in the image build) in
      the image, managed by aetherd: started on first use, unprivileged, loopback only,
      restarted after a crash, unloaded when idle
- [ ] Unload a local model under memory pressure (today: idle time only)
      Measured 2026-12-24, arm64 VM (2 CPUs, 2 GB), Qwen2.5-0.5B-Instruct Q4_K_M (491 MB):
      load 0.5-0.7 s, first answer 1.2-1.5 s including the load, then 0.3 s; 51-56
      tokens/s on short answers; about 260 MiB while loaded, all returned after unload;
      correct tool call in 5 of 5 attempts (two runs). System part of the image 182 MB
      (was 173 MB before the 18 MB model server); data partition now 1024 MB.
- [x] Router for OpenAI-compatible providers (remote services, or a model server on the
      network), with a per-provider concurrency limit and a priority queue
      (interactive > agent > background, oldest first)
- [x] Router: Anthropic provider (raw HTTP, translation in `infer/anthropic.rs`; tested
      against a stand-in service)
- [ ] Anthropic provider checked against the real API (needs the user's key in the VM)
- [x] Router: managed local provider (`kind = "local"`)
- [x] Router: per-agent allowlist and token budget (`[models]` in the manifest), reached
      from the sandbox at `http://aether/v1` through the agent proxy
- [x] Model registry with aliases (any name; `default`, `fast`, `vision`, `embed` by
      convention). Callers name an alias, never a model, so one change retargets everyone
- [x] Switching: `aether model ls|use <alias> <model>...|config <file>`; takes effect on the
      next request, nothing restarted; in-flight requests finish on the old model; ordered
      fallback chain when a model is down, overloaded or rate-limited
- [x] Switching: `aether model pull <url> [name] [sha256]`; new local model loaded before
      the old one is released
- [x] Switching: per-agent override (`[models.map]`)
- [x] Per-request metrics on the event bus: queue wait, time to first byte, tokens/s,
      input/output tokens, cost, model, provider, node, priority
- [x] Inbound OpenAI-compatible endpoint (`POST /v1/chat/completions`, `GET /v1/models`) so
      other systems can use AetherOS as a model backend
- [x] Provider keys in `/data/secrets/providers`: set on the machine only
      (`aether secret set`), root-only files, never in events, logs or API replies
- [x] `aether-agent` tool loop (tools: shell, read_file, write_file; fetch and the semantic
      store come with M4/M5). Static binary, 517 KB.
- [x] Local-model agent task: sandboxed `aether-agent` with Qwen2.5-0.5B completes a
      file-writing task (`make test-local`, 3 of 3 required). With the first system
      prompt the model sometimes described the action instead of calling the tool (13 of
      16 runs succeeded); with a prompt stating that only tool calls act, 38 of 38.
      A model this small will still fail harder, multi-step tasks.
- [ ] Remote-provider agent task (needs the user's Anthropic key in the VM)
- [ ] Done: local-model agent task, remote-provider agent task, priority queue test, and a
      default-model switch under load with no failed request

Done so far (2026-12-23): priority-queue test and switch-under-load test (16 concurrent
callers, alias switched mid-run, no failed request, nothing sent after the switch reached
the old model) pass as unit tests against stand-in providers; `tests/infer.py` proves the
same path in the booted image over HTTPS. Not yet exercised against a real provider or a
real model.

## M4. Persistent semantic store
- [x] SQLite persistence (`/data/store/store.db`), embeddings via the inference service
      (`POST /v1/embeddings`, alias `embed`, local models with `embedding = true`)
- [x] Each entry records which embedding model produced it; changing the `embed` alias
      re-embeds in the background at low priority, and search uses only matching vectors
- [x] Size limit with hysteresis: least recently used entries make room down to 85%;
      pinned entries stay (replaces the prototype's in-memory scoring)
- [x] FUSE at `/aether/fs` (read-only), `aether store put|get|rm|ls|search|pin|limit|status`
- [x] Per-agent namespaces: manifest `[store] read / write`, through the agent proxy
- [x] Done: survives reboot, namespace permission refused, FUSE works, embed-model switch
      completes with search working throughout (`make test-store`)

Measured (arm64 VM, 2026-12-24): search 11 ms with 22 pieces; write 16-400 ms; 150-176
searches answered during a model change; control plane idle 5-7 MB resident.

Found on the way:
- Pieces packed to 1000 bytes across paragraphs hid a passage inside a long entry (an
  unrelated entry ranked above it). Pieces now follow paragraphs.
- The `fuser` library keeps a fixed 16 MiB buffer resident (control plane 21 MB instead of
  5). Replaced by a direct read-only implementation of the protocol.

Not done, by choice or for later:
- [ ] File view is read-only and root-only; agents use the HTTP routes
- [ ] `aether-agent` has no store tools yet (search, read, write)
- [ ] Query/document prefixes that some embedding models want (bge, e5, nomic)
- [ ] Agent searches are not charged to the agent's token budget
- [ ] Approximate index beyond ~100k pieces
- [ ] `aether-usdf` still carries the unused prototype modules (vector, vfs, retention)

## M5. Interoperation with other AI systems

Design: every other system is a *peer* with its own token. Inbound, a token carries scopes
and a rate limit and all protocols share them. Outbound, the operator registers peers
(MCP servers, A2A agents); agents listed for them in their manifest get the peers' tools
through the proxy, and credentials never enter a sandbox.

- [x] Gateway: tokens with scopes (`admin`, `models`, `store.read`, `store.write`,
      `agents.read`, `agents.run`) and a per-minute rate limit; refusals on the event bus
- [x] Services: agents kept on the machine that take a task and return a result
      (`aether service install|ls|rm|ask`, `POST /v1/services/{name}/tasks`, `GET /v1/tasks/{id}`)
- [x] MCP server at `/mcp` (Streamable HTTP): tools for status, the store and one per service
- [x] A2A: agent card and JSON-RPC endpoint per service (`message/send`, `tasks/get`,
      `tasks/cancel`)
- [x] Outbound peers: registry (`aether peer add|ls|rm|tools|call`), MCP client and A2A
      client in the control plane; manifest `[peers] allow`; `aether-agent` offers their
      tools to the model
- [x] Done: an external MCP client lists and calls an AetherOS agent; an AetherOS agent calls
      a tool on an external MCP server; an A2A task round-trips; an unauthorised peer is
      refused (`make test-interop`)

Measured (arm64 VM, 2026-12-24): a task through a service 19-24 ms; MCP agent call from the
host 31 ms; A2A task 30 ms; peer tool call 2 ms; agent with a peer tool (two model turns)
29 ms with a scripted model.

Not done, by choice or for later:
- [ ] Tested only against stand-ins written for the test, not third-party MCP/A2A software
- [ ] A2A streaming (`message/stream`), multi-turn tasks, push notifications
- [ ] MCP resources, prompts, sampling; OAuth for peers (bearer keys only)
- [ ] Per-peer store namespaces (store scopes cover all namespaces)
- [ ] Tasks are in memory only (last 256); lost at a control-plane restart
- [ ] Rate limits count requests, not model tokens

## M6. Interaction
- [x] QR pairing: `aether pair` shows a one-time code (QR, URL, certificate fingerprint);
      the device exchanges it once for its own token
- [x] Web app shell served by the control plane (phone and desktop, no build step):
      chat with a model or a service, agents and logs, store search, status, model picker,
      live events; offers only what the token's scopes allow
- [x] Headless browser test of the web app against the VM (`make test-web`)
- [ ] `aesh` natural language via an operator agent that can only call the control-plane
      API, with confirmation for anything destructive
- [ ] SSH (key-only)
- [ ] Voice (whisper.cpp in, piper out), image input
- [ ] Done: phone flow (pair by QR, start and stop an agent, spoken question, photo) and
      the same in the headless browser test

Measured (arm64 VM, 2026-12-24): pairing link to live page 248 ms; a task from the page
113 ms; control plane 6.6 MB resident after a browser session; web app adds about 80 kB to
the control-plane binary.

Known limits of part 1:
- [ ] Not tried on a real phone yet (Chromium at phone size only); Safari untested
- [ ] The certificate is self-signed: the browser warns once, and "install as app" on iOS
      needs a trusted certificate
- [ ] Anyone on the network can end a pairing in progress with five wrong codes (the
      operator starts it again); they cannot complete it
- [ ] The chat with a model is kept in the page only; a reload clears it

## M7. Dashboard: performance, evals, live agent view
One static web bundle served by aetherd, no external dependencies, no separate metrics stack.
- [ ] Metrics store: in-memory rings at 1 s resolution, downsampled history in SQLite
      (1 min, 1 h); fed only from the event bus and `/proc`, `/sys`
- [ ] System view: CPU, RAM, GPU memory and utilisation, disk, network, memory-pressure level,
      per node
- [ ] Inference view: requests/s, queue wait, time to first token, tokens/s, p50/p95 latency,
      context-window pressure, cost, broken down by model, agent and node
- [ ] Eval harness: suites as files in `/data/evals` (tasks plus checkers: exact, regex, JSON
      schema, tool-call validity, model-graded). Runs at background priority so interactive
      work is not slowed. `aether eval run <suite> --model <m>`
- [ ] Eval view: pass rate, score, latency and cost per suite and model over time; side-by-side
      comparison of two models; "make default" from the comparison
- [ ] Live agent view: agents as nodes grouped by node and phase, edges for hand-offs, moving
      markers for messages and tool calls as they happen, state per agent (idle, thinking,
      tool, waiting on human, failed), model and token use on each node, timeline and
      communications log, replay of a past run from the event log. Original implementation
      in the style of TheJacksonCode/Agent-Architecture, driven by real events, not simulated
- [ ] Done: headless browser test sees a running multi-agent task appear in the graph with
      correct edges and counts; an eval suite run shows up with matching numbers; dashboard
      open costs under 2% CPU on the node

## M8. Distributed operation
- [ ] UDP gossip transport, mDNS discovery, cluster key
- [ ] Nodes advertise CPU, RAM, GPU, loaded models and current load
- [ ] Placement: route each request to the node that already has the model loaded and the
      shortest queue; fall back by latency; local-first when equal
- [ ] Model distribution: content-addressed model files fetched node-to-node, so a model is
      downloaded from the internet once per cluster
- [ ] Agents can be started on a named node or "any"; events from all nodes merge into one
      ordered stream for the dashboard
- [ ] Cluster-wide model aliases: one `aether model use` changes the default everywhere
- [ ] Done: two-node QEMU test: discovery, remote inference placement, model fetched from the
      peer, failover when a node dies, both nodes visible in the dashboard

## M9. Real hardware and efficiency
- [ ] `make usb`, install-to-disk
- [ ] GPU inference (Vulkan, optional Nvidia variant)
- [ ] Trimmed kernel, boot-time and idle-RAM budgets
- [ ] Hardening: console login, firewall, signed A/B updates, optional dm-verity
- [ ] Done: physical x86_64 boot, measurements recorded

## Efficiency rules (apply to every milestone)
- One daemon, one event stream, one web bundle. No sidecar stacks.
- One copy of a model per node, shared by all agents; aliases instead of per-agent models.
- Background work (evals, re-embedding, indexing) runs below interactive work in the scheduler.
- Bounded buffers everywhere; history is downsampled, never unbounded.
- Every efficiency claim gets a measured number in a test before it is called done.
