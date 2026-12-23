# AetherOS build.
#   make image            build the disk image        (ARCH=arm64|amd64)
#   make run              boot it in QEMU, serial console on this terminal
#   make test             unit tests, lint, and boot test
#   make test-boot        boot test only
ARCH ?= arm64

TRIPLE_arm64 := aarch64-unknown-linux-musl
TRIPLE_amd64 := x86_64-unknown-linux-musl
TRIPLE       := $(TRIPLE_$(ARCH))
ifeq ($(TRIPLE),)
$(error ARCH must be arm64 or amd64)
endif

BUILD := build/$(ARCH)
IMAGE := $(BUILD)/out/aether-$(ARCH).img
BINS  := aether-init aesh

.PHONY: bins image run test test-unit test-boot clean

bins:
	cargo build --release --locked --target $(TRIPLE) -p aether-init -p aether-cli
	mkdir -p $(BUILD)/bins
	cp $(addprefix target/$(TRIPLE)/release/,$(BINS)) $(BUILD)/bins/

image: bins
	docker buildx build --platform linux/$(ARCH) \
		--build-context bins=$(BUILD)/bins \
		--target out --output type=local,dest=$(BUILD)/out image
	@cat $(BUILD)/out/aether-$(ARCH).manifest

run:
	image/qemu.sh $(ARCH) $(IMAGE)

test-unit:
	cargo fmt --all --check
	cargo clippy --workspace --all-targets --locked -- -D warnings
	cargo clippy --locked --target $(TRIPLE) -p aether-init -p aether-cli -- -D warnings
	cargo test --workspace --locked

test-boot:
	python3 tests/boot.py $(ARCH) $(IMAGE)

test: test-unit test-boot

clean:
	cargo clean
	$(RM) -r build
