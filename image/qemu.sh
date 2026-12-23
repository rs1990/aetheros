#!/bin/bash
# Boot an AetherOS disk image in QEMU with UEFI firmware, serial on stdio.
#   image/qemu.sh <arm64|amd64> [disk image]
# The disk is opened as a throwaway snapshot unless AETHER_PERSIST=1.
set -euo pipefail

ARCH="${1:?usage: qemu.sh <arm64|amd64> [image]}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
IMG="${2:-$HERE/build/$ARCH/out/aether-$ARCH.img}"
FW="$(dirname "$(command -v qemu-img)")/../share/qemu"
# Host ports come from the per-project block (see ~/.claude/ports.json).
PORT_SSH="${PORT_SSH:-41050}"
PORT_API="${PORT_API:-41051}"
MEM="${AETHER_MEM:-1024}"

# UEFI variables are per-run and discarded: the image boots from the
# firmware's fallback path and needs no stored boot entries.
VARS="$(dirname "$IMG")/uefi-vars-$ARCH.fd"
VARS_DRIVE=()

snapshot=on
[ "${AETHER_PERSIST:-0}" = 1 ] && snapshot=off

case "$ARCH" in
    arm64)
        QEMU=qemu-system-aarch64
        CODE="$FW/edk2-aarch64-code.fd"
        cp "$FW/edk2-aarch64-vars.fd" "$VARS"
        VARS_DRIVE=(-drive "if=pflash,format=raw,file=$VARS")
        MACHINE=(-machine virt -cpu max)
        HOST_ARCH=arm64
        ;;
    amd64)
        QEMU=qemu-system-x86_64
        CODE="$FW/edk2-x86_64-code.fd"
        # No variable store: the firmware keeps variables in memory.
        MACHINE=(-machine q35 -cpu max)
        HOST_ARCH=x86_64
        ;;
    *) echo "unsupported architecture: $ARCH" >&2; exit 1 ;;
esac

# Hardware acceleration only when guest and host architectures match.
ACCEL=tcg
if [ "$(uname -m)" = "$HOST_ARCH" ]; then
    case "$(uname -s)" in
        Darwin) ACCEL=hvf; MACHINE[3]=host ;;
        Linux)  [ -w /dev/kvm ] && { ACCEL=kvm; MACHINE[3]=host; } ;;
    esac
fi

# exec: signalling this script must stop QEMU itself, not leave it orphaned.
exec "$QEMU" "${MACHINE[@]}" -accel "$ACCEL" -smp 2 -m "$MEM" \
    -drive "if=pflash,format=raw,readonly=on,file=$CODE" \
    ${VARS_DRIVE[@]+"${VARS_DRIVE[@]}"} \
    -drive "if=none,id=disk,format=raw,snapshot=$snapshot,file=$IMG" \
    -device virtio-blk-pci,drive=disk,bootindex=0 \
    -netdev "user,id=net,hostfwd=tcp:127.0.0.1:$PORT_SSH-:22,hostfwd=tcp:127.0.0.1:$PORT_API-:8443" \
    -device virtio-net-pci,netdev=net \
    -device virtio-rng-pci \
    -display none -serial stdio -monitor none -no-reboot
