# syntax=docker/dockerfile:1
# Builds the AetherOS disk image. Driven by `make image`; see image/assemble.sh.

# --- Target-architecture userland and kernel ------------------------------
# Runs under emulation when the target differs from the build machine, so it
# only does package work and is cached between builds.
FROM --platform=$TARGETPLATFORM debian:trixie-slim AS rootfs
ARG TARGETARCH
RUN set -eux; \
    apt-get update; \
    apt-get install -y --no-install-recommends \
        kmod busybox iproute2 e2fsprogs ca-certificates; \
    # The kernel and EFI stub are unpacked, not installed: installing would
    # pull in an initramfs generator and bootloader hooks we replace.
    mkdir -p /kernel/x; cd /kernel; \
    kpkg="$(apt-cache depends "linux-image-${TARGETARCH}" \
            | awk '/Depends: linux-image-/ {print $2; exit}')"; \
    test -n "$kpkg"; \
    apt-get download "$kpkg" systemd-boot-efi; \
    for deb in *.deb; do dpkg-deb -x "$deb" /kernel/x; done; \
    rm -f *.deb; \
    rm -rf /var/lib/apt/lists/* /var/cache/apt/* /var/log/* \
           /usr/share/doc /usr/share/man /usr/share/info /usr/share/locale

# --- Local model server (llama.cpp), cross-compiled natively ---------------
# Pinned to one upstream commit. Linked against glibc only (C++ runtime is
# static, no OpenMP, no curl), so the root needs no extra packages.
FROM --platform=$BUILDPLATFORM debian:trixie-slim AS llama
ARG BUILDARCH
ARG TARGETARCH
ARG LLAMA_REF=7b923e60af99239b876f33c192b736623ab573cf
RUN set -eux; \
    case "$TARGETARCH" in \
        arm64) gnu=aarch64-linux-gnu; proc=aarch64 ;; \
        amd64) gnu=x86_64-linux-gnu;  proc=x86_64 ;; \
        *) exit 1 ;; \
    esac; \
    if [ "$BUILDARCH" = "$TARGETARCH" ]; then \
        compiler="g++ binutils libc6-dev"; \
    else \
        deb="$(echo "$gnu" | tr _ -)"; \
        compiler="g++-$deb binutils-$deb libc6-dev-$TARGETARCH-cross"; \
    fi; \
    apt-get update; \
    apt-get install -y --no-install-recommends ca-certificates git cmake make $compiler; \
    rm -rf /var/lib/apt/lists/*; \
    git init -q /src; cd /src; \
    git fetch -q --depth 1 https://github.com/ggml-org/llama.cpp "$LLAMA_REF"; \
    git checkout -q FETCH_HEAD; \
    cross=""; \
    if [ "$BUILDARCH" != "$TARGETARCH" ]; then \
        cross="-DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=$proc"; \
    fi; \
    cmake -S . -B build $cross \
        -DCMAKE_C_COMPILER="$gnu-gcc" -DCMAKE_CXX_COMPILER="$gnu-g++" \
        -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
        -DCMAKE_EXE_LINKER_FLAGS="-static-libstdc++ -static-libgcc" \
        -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF \
        -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON; \
    cmake --build build --target llama-server -j "$(nproc)"; \
    "$gnu-strip" -o /llama-server build/bin/llama-server; \
    ls -l /llama-server

# --- Image assembly (native to the build machine) -------------------------
FROM --platform=$BUILDPLATFORM debian:trixie-slim AS assemble
RUN set -eux; \
    apt-get update; \
    apt-get install -y --no-install-recommends \
        squashfs-tools mtools dosfstools e2fsprogs fdisk cpio kmod \
        xz-utils zstd gzip systemd-ukify python3-pefile; \
    rm -rf /var/lib/apt/lists/*
ARG TARGETARCH
COPY --from=rootfs / /rootfs
COPY --from=bins / /bins
COPY --from=llama /llama-server /bins/llama-server
COPY overlay /overlay
COPY assemble.sh /assemble.sh
ARG DATA_MB=1024
RUN /assemble.sh "$TARGETARCH" "$DATA_MB"

FROM scratch AS out
COPY --from=assemble /out /
