# AetherOS build.
#   make image            build the disk image        (ARCH=arm64|amd64)
#   make run              boot it in QEMU, serial console on this terminal
#   make test             unit tests, lint, and boot test
#   make test-boot        boot test only
#   make test-agents      control plane and sandbox test only
#   make test-infer       inference router test only
#   make test-local       local model test only (downloads a 491 MB model once)
#   make test-store       semantic store test only (downloads two small models once)
#   make test-interop     MCP, A2A and token scope test only
# Needs: rustup, zig and cargo-zigbuild, docker, qemu.
ARCH ?= arm64
# Data partition size in MiB; model files are stored there.
DATA_MB ?= 1024

TRIPLE_arm64 := aarch64-unknown-linux-musl
TRIPLE_amd64 := x86_64-unknown-linux-musl
TRIPLE       := $(TRIPLE_$(ARCH))
ifeq ($(TRIPLE),)
$(error ARCH must be arm64 or amd64)
endif

BUILD := build/$(ARCH)
IMAGE := $(BUILD)/out/aether-$(ARCH).img
BINS  := aether-init aesh aether aetherd aether-agent
# aetherd's TLS library contains C and assembly; zig cross-compiles it.
PKGS  := -p aether-init -p aether-cli -p aetherd -p aether-agent

.PHONY: bins image run test test-unit test-boot test-agents test-infer test-local test-store test-interop test-web clean

bins:
	cargo zigbuild --release --locked --target $(TRIPLE) $(PKGS)
	mkdir -p $(BUILD)/bins
	cp $(addprefix target/$(TRIPLE)/release/,$(BINS)) $(BUILD)/bins/

image: bins
	docker buildx build --platform linux/$(ARCH) \
		--build-context bins=$(BUILD)/bins \
		--build-arg DATA_MB=$(DATA_MB) \
		--target out --output type=local,dest=$(BUILD)/out image
	@cat $(BUILD)/out/aether-$(ARCH).manifest

run:
	image/qemu.sh $(ARCH) $(IMAGE)

test-unit:
	cargo fmt --all --check
	cargo clippy --workspace --all-targets --locked -- -D warnings
	cargo-zigbuild clippy --locked --target $(TRIPLE) $(PKGS) -- -D warnings
	cargo test --workspace --locked

test-boot:
	python3 tests/boot.py $(ARCH) $(IMAGE)

test-agents:
	python3 tests/agents.py $(ARCH) $(IMAGE)

test-infer:
	python3 tests/infer.py $(ARCH) $(IMAGE)

test-local:
	python3 tests/local.py $(ARCH) $(IMAGE)

test-store:
	python3 tests/store.py $(ARCH) $(IMAGE)

test-interop:
	python3 tests/interop.py $(ARCH) $(IMAGE)

# Needs Playwright with Chromium on this host.
test-web:
	python3 tests/web.py $(ARCH) $(IMAGE)

test: test-unit test-boot test-agents test-infer test-local test-store test-interop test-web

clean:
	cargo clean
	$(RM) -r build
