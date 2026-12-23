# AetherOS

An operating system for running AI agents: Linux kernel underneath, AetherOS as the
entire userspace on top.

> **Status: early.** The image boots to a console shell in QEMU (arm64 and amd64). Agents, inference, the
> semantic store, phone control and clustering are planned and tracked in
> [tasks/todo.md](tasks/todo.md). See [Project status](#project-status).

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
DHCP and a shell on each console, and supervises everything until shutdown.

## Repository

| Path | What |
|---|---|
| `aether-init/` | PID 1 (both boot stages, supervision, shutdown) |
| `aether-cli/` | `aesh`, the console shell |
| `aether-core/` | Priority scheduler, memory-pressure model, agent identity |
| `aether-usdf/` | Vector store, path trie, retention scoring |
| `aether-cluster/` | Gossip membership state machine |
| `image/` | Image build (Dockerfile, assembly script, root overlay) and QEMU launcher |
| `tests/` | Boot test |
| `tasks/todo.md` | Milestone checklist |

## Building and running

Requirements on the build machine: Rust (the pinned toolchain installs itself through
`rustup`), Docker, QEMU, Python 3.

```bash
make image            # build build/arm64/out/aether-arm64.img
make run              # boot it in QEMU; the serial console is this terminal
make test             # unit tests, lint, boot test

make image ARCH=amd64 # x86_64 image for UEFI PCs
```

`ARCH` defaults to `arm64`, which runs with hardware acceleration on Apple Silicon. `amd64`
is the target for real PCs and runs emulated (slowly) on an ARM host.

Inside the shell: `status`, `net`, `sh` (rescue shell), `reboot`, `poweroff`, `help`.

The QEMU disk is a throwaway snapshot by default; set `AETHER_PERSIST=1` to keep changes
to `/data` between runs.

## Project status

| Milestone | State |
|---|---|
| M0 Workspace repaired, tested | Done |
| M1 Boots to a console shell (QEMU, arm64 and amd64) | Done |
| M2 Control plane, sandboxed agents, event bus | Planned |
| M3 Inference service, model aliases and switching | Planned |
| M4 Persistent semantic store | Planned |
| M5 Interoperation with other AI systems (MCP, A2A) | Planned |
| M6 SSH, phone web app, voice and image | Planned |
| M7 Dashboard: performance, evals, live agent view | Planned |
| M8 Distributed operation | Planned |
| M9 Real hardware, GPU, hardening | Planned |

Known limits today:

- The console shell has no login. Anyone with console access has full control.
- Only QEMU has been booted; no physical machine has been tested.
- No firmware blobs are included, so Wi-Fi and some GPUs will not work on real hardware yet.

## History

AetherOS began as a design sketch for a from-scratch Rust microkernel. That code could not
boot and had no path to drivers or GPU support, so the project moved onto the Linux kernel
and kept the parts that carry over: the scheduler, pressure model, semantic store and gossip
protocol. [PROJECT_REVIEW.md](PROJECT_REVIEW.md) is the review of the original prototype.

## License

MIT
