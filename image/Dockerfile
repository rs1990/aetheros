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
COPY overlay /overlay
COPY assemble.sh /assemble.sh
RUN /assemble.sh "$TARGETARCH"

FROM scratch AS out
COPY --from=assemble /out /
