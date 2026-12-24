# AetherOS

An operating system for running AI agents: Linux kernel underneath, AetherOS as the
entire userspace on top.

> **Status: early.** The image boots in QEMU (arm64 and amd64) and runs sandboxed agents
> under a control plane with a local and a remote API. Inference, the semantic store, phone
> control and clustering are planned and tracked in [tasks/todo.md](tasks/todo.md). See
> [Project status](#project-status).

## What it is

- **Agents are sandboxed processes.** Each gets its own namespaces, resource limits and a
  capability manifest naming the tools, data and network it may use.
- **One inference service for all agents.** Local models and remote APIs sit behind a single
  interface with priority scheduling, so many agents share one copy of a model.
- **Data is addressed by meaning as well as by path.** The Unified Semantic Data Fabric
  (USDF) stores content with embeddings and exposes it both through semantic search and as a
  normal filesystem.
- **Driven from anywhere.** Console, SSH, or a phone (web app paired by QR code), with text,
  voice and image input.
- **Nodes form a cluster.** Machines discover each other and share compute.

AetherOS does not write its own kernel. Linux supplies drivers, memory management and
process isolation; AetherOS supplies everything from PID 1 up. There is no systemd and no
general-purpose distribution userland in the control path.

## Architecture

```
 phone web app / SSH / console
          |
      aetherd               control plane: API, agent supervisor,
          |                 inference router, semantic store, cluster
   sandboxed agents   local model server   SQLite + vector index on /data
          |
     aether-init            PID 1: mounts, drivers, network, supervision
          |
     Linux kernel
```

Disk layout (GPT):

| Partition | Format | Purpose |
|---|---|---|
| `aether-esp` | FAT32 | Unified kernel image at the UEFI fallback path; no bootloader |
| `aether-root` | squashfs | Read-only system |
| `aether-data` | ext4 | Persistent state, mounted at `/data` |

Boot sequence: UEFI firmware loads the unified kernel image (kernel, initramfs and command
line in one file). `aether-init` runs first from the initramfs, loads storage drivers, finds
the root partition by GPT name and switches into it. It then runs again from the real root:
mounts system filesystems, loads drivers for the hardware present, mounts `/data`, starts
DHCP, the control plane and a shell on each console, and supervises everything until
shutdown.

## Agents

An agent is described by a manifest and started with `aether agent run <file>`:

```toml
name = "researcher"
description = "Finds and summarises sources."   # optional; shown to other systems
exec = ["/usr/bin/my-agent", "--task", "summarise"]

[limits]
memory_mb = 256        # hard limit; the agent is killed if it exceeds it
cpu_percent = 100      # of one core
pids = 64
tmp_mb = 64            # size of its private /tmp

[network]
allow = ["api.example.com:443", "*.example.org:443"]

[models]
allow = ["default"]    # aliases or models it may use; none listed = no model access
token_budget = 200000  # input + output tokens for one run; 0 = no limit
[models.map]
default = "fast"       # optional: what this agent gets when it asks for `default`
                       # (the target must be in `allow`)

[store]
read = ["notes"]       # namespaces of the semantic store it may read and search
write = ["scratch"]    # namespaces it may write; writing does not imply reading

[peers]
allow = ["files"]      # other AI systems whose tools it may call (see below)

[env]
MODE = "fast"
```

Anything not granted is denied.

Inside its sandbox an agent reaches the machine's models at `http://aether/v1`
(`POST /v1/chat/completions`, `GET /v1/models`; OpenAI format) through its proxy. The
address is also in `AETHER_MODEL_URL` and `OPENAI_BASE_URL`. No key is needed and none is
visible to the agent: provider keys stay in the control plane. Requests count against
the agent's budget when they finish, so requests running at the same time can overshoot
it once. `aether agent show` reports `tokens_used`. Embeddings are at
`POST /v1/embeddings` under the same permissions, and the semantic store at
`http://aether/v1/store` (also in `AETHER_STORE_URL`), limited to the namespaces the
manifest lists.

### The general-purpose agent

`/usr/bin/aether-agent` is a ready-made agent program: given a task, it asks a model what
to do, runs the tool calls the model makes, returns the results and repeats until the
model gives a final answer. Its tools are `shell` (a command in `/work`, 60 s limit),
`read_file` and `write_file`. It has only the powers of its sandbox.

```toml
name = "worker"
exec = ["/usr/bin/aether-agent", "--task", "Count the lines in /work/notes.txt and save the number to /work/count.txt"]

[models]
allow = ["default"]
token_budget = 50000
```

Options: `--task` (or `AETHER_TASK`), `--system`, `--model` (default `default`),
`--max-steps` (default 12). The log shows each step; the last line starts with `ANSWER:`.
Exit status: 0 answered, 2 model or connection error, 3 step limit, 4 budget used up.
Web fetching and the semantic store are not among its tools yet. Each agent runs with:

| Layer | Effect |
|---|---|
| cgroup v2 | Memory, CPU and process-count limits; no swap; the whole agent is killed as one |
| Namespaces | Its own mount, process, network, IPC and hostname view |
| Filesystem | A private root: `/usr` and `/etc` read-only, its own `/work` (persistent) and `/tmp`; nothing else exists |
| Network | Loopback only. The single way out is a proxy in `aetherd` that connects only to destinations the manifest allows (`HTTP_PROXY` and `HTTPS_PROXY` are set) |
| Identity | A dedicated unprivileged user per agent, no capabilities, `no_new_privs` |
| Landlock | Kernel-enforced path rules, independent of the mount table |
| seccomp | System calls that could widen the sandbox (mount, namespaces, tracing, modules, BPF and others) are refused |

Everything that happens (agent started, exited, out of memory, network allowed or denied)
is one event on a single ordered stream, kept in memory and appended to
`/data/events/events.jsonl`.

### API

`aetherd` serves the same HTTP API in two places: a Unix socket at
`/run/aether/aetherd.sock` (root only, used by `aether` and `aesh`) and HTTPS on port 8443
(self-signed certificate, bearer token required).

| Route | |
|---|---|
| `GET /v1/status` | Version, uptime, memory, agent and event counts, certificate fingerprint |
| `GET /v1/agents`, `POST /v1/agents` | List agents; start one (body: manifest) |
| `GET /v1/agents/{name}`, `DELETE /v1/agents/{name}` | Inspect; stop |
| `GET /v1/agents/{name}/logs` | Recent output |
| `POST /v1/chat/completions`, `GET /v1/models` | OpenAI-compatible inference |
| `GET /v1/inference`, `PUT /v1/inference/aliases/{alias}` | Model configuration; switch an alias |
| `GET /v1/inference/local` | Model files on the machine, and which are loaded |
| `POST /v1/embeddings` | OpenAI-compatible embeddings; `model` defaults to the alias `embed` |
| `/v1/store`, `/v1/store/...` | The semantic store (see below) |
| `/v1/services`, `/v1/tasks/{id}` | Services and their tasks (see below) |
| `POST /mcp`, `/a2a/...` | MCP server and A2A endpoints for other AI systems |
| `GET /`, `POST /v1/pair` | The web app, and the exchange of a pairing code for a token (no token needed) |
| `GET /v1/peers`, `GET /v1/peers/{name}/tools` | Other systems registered for agents to use |
| `GET /v1/events?after=SEQ&limit=N` | Events after a sequence number |
| `GET /v1/events/stream?after=SEQ` | WebSocket: history, then live events |

Tokens are created on the machine itself and cannot be managed over the network. Only
their hashes are stored. A token stands for one peer (a phone, a dashboard, another AI
system) and carries scopes and, optionally, a limit on requests per minute:

```
aether token create phone                               # full control (scope admin)
aether token create planner agents.run,store.read 120   # two scopes, 120 requests a minute
aether token ls
```

| Scope | Allows |
|---|---|
| `models` | Chat, embeddings, listing models |
| `store.read` | Reading, listing and searching the semantic store |
| `store.write` | Writing, removing and pinning entries |
| `agents.read` | Listing agents and services, logs, events |
| `agents.run` | Giving tasks to services, also through MCP and A2A |
| `admin` | All of the above, starting agents from any manifest, configuration |

A request outside the token's scopes gets 403, one over its rate 429; both are recorded as
`peer.denied` events. `GET /v1/status` needs only a valid token.

### Models

Callers never name a concrete model. They name an **alias**, and an alias is an ordered
list of models: the first is used, the rest are fallbacks if it is down, overloaded or
rate-limited. Pointing an alias somewhere else takes effect on the next request; requests
in flight finish where they started and nothing is restarted.

```toml
[providers.lab]                    # any OpenAI-compatible server
kind = "openai"
base_url = "http://10.0.0.5:8080/v1"
secret = "lab"                     # optional key, stored with `aether secret set lab`
max_concurrent = 4                 # the rest wait: interactive first, background last

[models.small]
provider = "lab"
name = "qwen2.5-0.5b-instruct"

[providers.claude]                 # Anthropic Messages API, translated both ways
kind = "anthropic"
base_url = "https://api.anthropic.com/v1"
secret = "claude"

[models.opus]
provider = "claude"
name = "claude-opus-5-6"
input_cost = 4.0                   # USD per million tokens, for the cost metric
output_cost = 20.0

[aliases]
default = ["small", "opus"]        # first is used, the rest are fallbacks
```

```
aether model config models.toml    # load the configuration
aether model ls
aether model use default big small # switch; `small` becomes the fallback
```

`POST /v1/chat/completions` and `GET /v1/models` follow the OpenAI API, so existing clients
and other AI systems can use the machine as a model backend. Every request leaves one
event with its model, queue wait, time to first byte, token counts, tokens per second and
cost.

Requests to an `anthropic` provider are translated: system prompts, tools and tool results,
images, structured output (`json_schema`) and streaming carry over. `temperature`, `top_p`
and `top_k` are dropped (that API no longer accepts them). `n` other than 1, `logprobs`,
audio and `response_format: json_object` cannot be expressed; such a request skips that
model and tries the next in the chain. The model's reasoning is not included in replies.
This path is tested against a stand-in service only; it has not yet run against the real API.

### Models on the machine

A `local` provider serves model files (GGUF) stored in `/data/models`, using a model server
(`llama-server` from llama.cpp, built into the image) that the control plane starts on the
first request. The server runs as an unprivileged user and listens on loopback only.

```toml
[providers.here]
kind = "local"
max_concurrent = 2                 # requests the model serves at once
context = 4096                     # optional: tokens of context per request
idle_unload_s = 600                # optional: unload when unused this long (0 = never)

[models.tiny]
provider = "here"
name = "qwen2.5-0.5b-instruct-q4_k_m.gguf"

[aliases]
default = ["tiny", "opus"]         # local first, remote as fallback
```

```
aether model pull <url> [name] [sha256]   # download; checksum verified if given
aether model files                        # files present, models loaded
```

One model is loaded per local provider. Pointing an alias at another model of the same
provider loads the new one first and then releases the old one; requests already running
finish on the old model. Both are in memory during the change. A model server that
crashes is started again by the next request. Unloading under memory pressure (rather
than after idle time) is not implemented yet.

## Web app: phone and browser

The control plane serves a web app on its HTTPS port: chat with a model or an agent,
start, watch and stop agents, search the store, switch models, and follow events live. It
is one page with no dependencies, built into the control plane (about 40 kB), and laid out
for a phone first.

A device is paired from the machine's console:

```
aether> pair
█▀▀▀▀▀█ ▄▀ ▄█ █▀▀▀▀▀█      (a QR code)
...
Scan the code, or open on the device:
  https://192.168.1.20:8443/#pair=5f1c...
```

The link carries a one-time code. The device exchanges it for a token of its own, which
stays in that browser; the code works once, for five minutes, and five wrong guesses end
the pairing. `aether pair tablet agents.read,models` names the device and limits what it
may do; the app then offers only that. `aether token revoke <label>` unpairs a device.

The certificate is the machine's own, so the browser warns on the first visit: compare the
fingerprint it shows with the one `aether pair` prints before accepting. Without a token
the port serves only the app's files and the code exchange.

## Working with other AI systems

### Services: agents that take tasks

A service is an agent kept on the machine under its name. Each task starts it with the
task's text in `AETHER_TASK` and ends when it exits; the result is what it wrote, or what
follows the last line starting with `ANSWER: ` (which is how `aether-agent` ends). A service
runs one task at a time, in order, and keeps its `/work` directory between tasks.

```
aether service install researcher.toml     # an agent manifest; give it a description
aether service ask researcher "Summarise /work/notes.txt"
aether service ls
```

`POST /v1/services/{name}/tasks` with `{"input": "...", "wait_s": 30}` does the same over
the API and returns the task; `GET /v1/tasks/{id}?wait_s=N` follows it and `DELETE` cancels
it. Tasks are kept in memory (the last 256).

### Inbound: MCP and A2A

Other systems reach the machine on its HTTPS port with a token; what they see depends on
the token's scopes.

- **MCP** at `POST /mcp` (Streamable HTTP, protocol 2025-11-25 and the two before). Tools:
  `status`; `store_search`, `store_list`, `store_read` (scope `store.read`); `store_write`
  (`store.write`); one `agent_<service>` per service and `task_result` (`agents.run`). A
  tool call waits up to 50 s for an agent; a longer task is collected with `task_result`.
- **A2A** 0.3 (scope `agents.run`): each service is an agent with its card at
  `/a2a/{service}/.well-known/agent-card.json` and JSON-RPC at `/a2a/{service}`
  (`message/send`, `tasks/get`, `tasks/cancel`). `GET /a2a` lists the cards. One message is
  one task; follow-up turns and streaming are not supported.

The certificate is self-signed: clients pin its fingerprint (`aether status`) or are told
to trust it. Agent cards are not public; they need a token like everything else.

### Outbound: peers

The operator registers the other systems whose tools agents may use:

```
echo "$KEY" | aether secret set files-key
aether peer add files mcp https://tools.example.com/mcp files-key
aether peer add planner a2a https://agents.example.com/planner
aether peer tools files                    # what it offers
aether peer call files read '{"path": "a.txt"}'
```

An agent with `[peers] allow = ["files", "planner"]` in its manifest gets their tools:
every MCP tool as `files__<tool>`, an A2A agent as one tool, `planner__ask`. `aether-agent`
offers them to its model next to its own. The control plane makes the calls, so the agent
needs no network access and never holds a key; inside the sandbox they are plain HTTP at
`http://aether/v1/peers` (`GET /tools`, `POST /call`). Each call is a `peer.call` event.

Limits to know: a peer token's store scopes cover all namespaces; an A2A peer's card may
name its endpoint only on the same host; OAuth for peers is not supported (bearer keys
only); MCP resources, prompts and server-initiated requests are not used.

## Semantic store

A place for agents and the operator to keep text and find it again by meaning. Entries are
named `namespace/path` and hold any bytes, up to 4 MiB each. Everything is in one SQLite
file on `/data` and survives reboots and power loss.

```
aether store put notes recipes/bread.txt bread.txt   # or standard input
aether store search "how do I make a loaf"            # best matches first; add namespaces to narrow
aether store get notes recipes/bread.txt
aether store ls notes recipes/
aether store rm notes recipes/bread.txt
aether store status
ls /aether/fs/notes ; grep -r yeast /aether/fs        # the same entries as read-only files
```

**Search.** Text is split along its paragraphs (short ones, such as headings, are joined to
what follows; long ones are cut at 1000 bytes). Each piece is embedded by the first model of
the alias `embed`, and a search compares the query with every piece, exactly. Entries that
are not text are stored but not searchable. An embedding model on the machine is declared
with `embedding = true`; give it a provider of its own, since a local provider holds one
model at a time:

```toml
[providers.embedder]
kind = "local"
max_concurrent = 1
context = 512

[models.bge]
provider = "embedder"
name = "bge-small-en-v1.5-q8_0.gguf"
embedding = true

[aliases]
embed = ["bge"]
```

Without an `embed` alias, entries are stored and search answers 503 saying why; they are
indexed in the background once a model is configured. If embedding fails at a write, the
entry is kept and indexed later.

**Changing the embedding model.** Vectors from different models cannot be compared, so
each is stored with the model that made it. After `aether model use embed <other>` the
pieces are embedded again in the background at low priority while searches keep using the
old model; when the last piece is done the new model takes over and the old vectors are
deleted. `aether store status` shows the progress.

**Size limit.** `aether store limit <MiB>` (default 256). A write that would pass the limit
removes the entries unused for longest until the store is at 85% of it. `aether store pin`
protects an entry; a write that cannot fit is refused and removes nothing.

**Routes** (under `/v1/store`; agents use the same ones at `http://aether/v1/store`):

| Route | |
|---|---|
| `GET` (empty) | Sizes, namespaces, index state (operator only) |
| `PUT /entries/{ns}/{path}`, `GET`, `DELETE` | Store the body; read; remove |
| `GET /entries/{ns}?prefix=&limit=` | List a namespace |
| `POST /search` | Body `{"query", "namespaces"?, "limit"?}` |
| `PUT /pins/{ns}/{path}`, `DELETE` | Pin; unpin |
| `PUT /limit` | Body `{"mb": N}` (operator only) |

Limits to know: the file view is read-only and for root; an entry named like a directory
of other entries (`a` beside `a/b`) shows there as the directory only. The index is exact
and in memory, which is fine to roughly a hundred thousand pieces. A search by an agent is
not counted against its token budget. Small embedding models rank paraphrases well but not
perfectly; some need a query prefix for best results, which is not supported yet.

## Repository

| Path | What |
|---|---|
| `aether-init/` | PID 1 (both boot stages, supervision, shutdown) |
| `aetherd/` | Control plane: API, agent supervisor and sandbox, egress proxy, event bus, inference router |
| `aether-cli/` | `aesh`, the console shell, and `aether`, the control-plane client |
| `aether-agent/` | The general-purpose agent: model and tool loop, runs inside a sandbox |
| `aether-core/` | Priority scheduler, memory-pressure model, agent identity |
| `aether-usdf/` | Store building blocks: text chunking and the vector index (plus the earlier in-memory prototype, no longer used by the control plane) |
| `aether-cluster/` | Gossip membership state machine |
| `image/` | Image build (Dockerfile, assembly script, root overlay) and QEMU launcher |
| `web/` | The web app (plain HTML, CSS and JavaScript), built into `aetherd` |
| `tests/` | Boot test; control-plane and sandbox test; inference router test; local model and agent test (real model); semantic store test (real embedding models); interoperation test (MCP, A2A, token scopes); web app test (headless browser) |
| `tasks/todo.md` | Milestone checklist |

## Building and running

Requirements on the build machine: Rust (the pinned toolchain installs itself through
`rustup`), Zig and `cargo-zigbuild` (cross-compile the TLS library's C code), Docker, QEMU,
Python 3.

```bash
make image            # build build/arm64/out/aether-arm64.img
make run              # boot it in QEMU; the serial console is this terminal
make test             # unit tests, lint, and the seven tests that boot the image
                      # (the web app test needs Playwright with Chromium)

make image ARCH=amd64 # x86_64 image for UEFI PCs
```

`ARCH` defaults to `arm64`, which runs with hardware acceleration on Apple Silicon. `amd64`
is the target for real PCs and runs emulated (slowly) on an ARM host.

Inside the shell: `status`, `net`, `agent run|ls|show|logs|stop`, `model ls|use|config`, `events`,
`token create|ls|revoke`, `sh` (rescue shell), `reboot`, `poweroff`, `help`.

The API is forwarded to `https://127.0.0.1:41051` on the host.

The QEMU disk is a throwaway snapshot by default; set `AETHER_PERSIST=1` to keep changes
to `/data` between runs.

## Project status

| Milestone | State |
|---|---|
| M0 Workspace repaired, tested | Done |
| M1 Boots to a console shell (QEMU, arm64 and amd64) | Done |
| M2 Control plane, sandboxed agents, event bus | Done |
| M3 Inference service, model aliases and switching | Done except one check: a real local model serves sandboxed agents end to end; the Anthropic provider is tested against a stand-in only, real-service check pending a key |
| M4 Persistent semantic store | Done: persistent store with semantic search, embedding-model change without downtime, size limit with eviction, read-only file view, per-agent namespaces. Tested in the VM with real embedding models, including a reboot |
| M5 Interoperation with other AI systems (MCP, A2A) | Done: tokens with scopes and rate limits; services; MCP server and A2A endpoints; outbound MCP and A2A peers as agent tools. Tested in the VM against stand-in external systems on the host, not yet against third-party MCP or A2A implementations |
| M6 Interaction: phone, shell, voice | In progress: web app with QR pairing done and tested in a headless browser. Not yet: natural language in the console shell, SSH, voice, image input, a test on a real phone |
| M7 Dashboard: performance, evals, live agent view | Planned |
| M8 Distributed operation | Planned |
| M9 Real hardware, GPU, hardening | Planned |

Known limits today:

- The console shell has no login. Anyone with console access has full control.
- Only QEMU has been booted; no physical machine has been tested.
- Agents can read the system's `/usr` and `/etc` and most of `/proc`. Nothing secret lives
  there today; narrowing it is part of hardening.
- The system-call filter is a list of refused calls, not a list of permitted ones.
- An API token is all-or-nothing; there are no per-token permissions yet.
- No firmware blobs are included, so Wi-Fi and some GPUs will not work on real hardware yet.

## History

AetherOS began as a design sketch for a from-scratch Rust microkernel. That code could not
boot and had no path to drivers or GPU support, so the project moved onto the Linux kernel
and kept the parts that carry over: the scheduler, pressure model, semantic store and gossip
protocol. [PROJECT_REVIEW.md](PROJECT_REVIEW.md) is the review of the original prototype.

## License

MIT
