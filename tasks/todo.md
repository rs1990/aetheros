# AetherOS build checklist

Foundation: Linux kernel + AetherOS userspace (own PID 1). Target: QEMU, then x86_64 UEFI.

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
- [ ] aetherd: Unix socket + HTTPS/WebSocket API, token auth, state in `/data`
- [ ] Sandbox: namespaces, cgroup v2, seccomp, landlock, manifest
- [ ] `aether` CLI: `agent run|ls|logs|stop`, `status`
- [ ] Done: isolation, memory-limit and network-deny end-to-end test passes

## M3. Inference service
- [ ] `llama-server` in image, managed by aetherd
- [ ] Router: local + remote providers, allowlist, budget, priority queue
- [ ] Secrets in `/data/secrets`
- [ ] `aether-agent` tool loop
- [ ] Done: local-model agent task, remote-provider agent task, priority queue test

## M4. Persistent semantic store
- [ ] SQLite persistence, embeddings via inference service
- [ ] Pressure-gated retention with hysteresis
- [ ] FUSE at `/aether/fs`, `aether store put|get|search`
- [ ] Done: survives reboot, namespace permission refused, FUSE works

## M5. Interaction
- [ ] `aesh` natural language via operator agent
- [ ] SSH (key-only)
- [ ] PWA: chat, agents, logs, store, status, QR pairing
- [ ] Voice (whisper.cpp, piper), image input
- [ ] Done: phone flow + headless browser test

## M6. Cluster
- [ ] UDP transport, mDNS discovery, cluster key
- [ ] Capability advertisement, remote inference placement
- [ ] Done: two-node QEMU test with failover

## M7. Real hardware and efficiency
- [ ] `make usb`, install-to-disk
- [ ] GPU inference (Vulkan, optional Nvidia variant)
- [ ] Trimmed kernel, boot-time and idle-RAM budgets
- [ ] Hardening: firewall, signed A/B updates, optional dm-verity
- [ ] Done: physical x86_64 boot, measurements recorded
