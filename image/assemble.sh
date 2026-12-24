#!/bin/bash
# Assemble the AetherOS disk image from a prepared root tree.
#
# Layout (GPT):
#   1  aether-esp   FAT32     unified kernel image at the UEFI fallback path
#   2  aether-root  squashfs  read-only system
#   3  aether-data  ext4      persistent state, mounted at /data
#
# Runs as root inside the build container; needs no loop devices or mounts.
set -euo pipefail

ARCH="$1"
# Size of the data partition: model files live there.
DATA_MB="${2:-1024}"
case "$ARCH" in
    amd64) EFI_ARCH=x64;  BOOT_NAME=BOOTX64.EFI;  SERIAL=ttyS0,115200 ;;
    arm64) EFI_ARCH=aa64; BOOT_NAME=BOOTAA64.EFI; SERIAL=ttyAMA0 ;;
    *) echo "unsupported architecture: $ARCH" >&2; exit 1 ;;
esac
# `quiet` matters for boot time: printing kernel messages to a serial
# console is slow. The last console= becomes /dev/console.
CMDLINE="aether.root=aether-root console=tty0 console=$SERIAL quiet"

# Modules stage 1 needs to reach the root filesystem. Everything else is
# loaded from the root by modalias once it is mounted.
INITRD_MODULES="virtio_pci virtio_blk virtio_scsi nvme ahci sd_mod
                xhci_pci ehci_pci usb_storage uas sdhci_pci sdhci_acpi mmc_block
                squashfs"

ROOT=/rootfs
WORK=/work
OUT=/out
mkdir -p "$WORK" "$OUT"

# --- Kernel and modules ----------------------------------------------------
K="$ROOT/kernel/x"
MODDIR="$(find "$K" -type d -path '*/lib/modules/*' -maxdepth 4 -mindepth 3 | head -n1)"
KVER="$(basename "$MODDIR")"
VMLINUZ="$K/boot/vmlinuz-$KVER"
STUB="$K/usr/lib/systemd/boot/efi/linux${EFI_ARCH}.efi.stub"
test -f "$VMLINUZ" && test -f "$STUB"
cp "$VMLINUZ" "$WORK/vmlinuz"
cp "$STUB" "$WORK/stub"
mkdir -p "$ROOT/usr/lib/modules"
mv "$MODDIR" "$ROOT/usr/lib/modules/$KVER"
rm -rf "$ROOT/kernel"
depmod -b "$ROOT" "$KVER"

# --- Root tree ---------------------------------------------------------------
cp -a /overlay/. "$ROOT/"
install -m 0755 /bins/aether-init "$ROOT/usr/sbin/aether-init"
install -m 0755 /bins/aesh "$ROOT/usr/bin/aesh"
install -m 0755 /bins/aether "$ROOT/usr/bin/aether"
install -m 0755 /bins/aetherd "$ROOT/usr/sbin/aetherd"
install -m 0755 /bins/aether-agent "$ROOT/usr/bin/aether-agent"
install -m 0755 /bins/llama-server "$ROOT/usr/bin/llama-server"
chmod 0755 "$ROOT/etc/aether/udhcpc.sh"
mkdir -p "$ROOT/data" "$ROOT/aether/fs"
# The root is read-only; files that change at runtime live in /run.
ln -sfn /run/resolv.conf "$ROOT/etc/resolv.conf"
rm -f "$ROOT/.dockerenv"

# --- Initramfs ---------------------------------------------------------------
I="$WORK/initrd"
mkdir -p "$I"/{dev,proc,sys,sysroot,etc/aether,lib/modules}
install -m 0755 /bins/aether-init "$I/init"
: > "$I/etc/aether/initramfs"
n=0
for mod in $INITRD_MODULES; do
    # Prints one "insmod <path>" per dependency, in load order; modules
    # missing on this architecture or built into the kernel print nothing.
    modprobe -d "$ROOT" -S "$KVER" --show-depends "$mod" 2>/dev/null \
        | awk '$1 == "insmod" {print $2}'
done | awk '!seen[$0]++' | while read -r path; do
    [ -f "$path" ] || path="$ROOT$path"
    name="$(basename "$path")"; name="${name%%.ko*}"
    dest="/lib/modules/$(printf '%03d' "$n")-$name.ko"
    case "$path" in
        *.ko.xz)  xz -dc "$path" > "$I$dest" ;;
        *.ko.zst) zstd -dcq "$path" > "$I$dest" ;;
        *.ko.gz)  gzip -dc "$path" > "$I$dest" ;;
        *.ko)     cp "$path" "$I$dest" ;;
    esac
    echo "$dest" >> "$I/etc/aether/modules.list"
    n=$((n + 1))
done
test -s "$I/etc/aether/modules.list"
(cd "$I" && find . | LC_ALL=C sort | cpio --quiet -o -H newc | gzip -9) > "$WORK/initrd.img"

# --- Unified kernel image ----------------------------------------------------
ukify build \
    --linux "$WORK/vmlinuz" \
    --initrd "$WORK/initrd.img" \
    --cmdline "$CMDLINE" \
    --os-release "@$ROOT/etc/os-release" \
    --stub "$WORK/stub" \
    --efi-arch "$EFI_ARCH" \
    --output "$WORK/$BOOT_NAME"

# --- Partition contents ------------------------------------------------------
mib() { echo $(( ($(stat -c %s "$1") + 1048575) / 1048576 )); }

ESP_MB=$(( $(mib "$WORK/$BOOT_NAME") + 16 ))
[ "$ESP_MB" -ge 64 ] || ESP_MB=64
truncate -s "${ESP_MB}M" "$WORK/esp.img"
mkfs.vfat -F 32 -n AETHER_ESP "$WORK/esp.img" > /dev/null
mmd -i "$WORK/esp.img" ::/EFI ::/EFI/BOOT
mcopy -i "$WORK/esp.img" "$WORK/$BOOT_NAME" "::/EFI/BOOT/$BOOT_NAME"

mksquashfs "$ROOT" "$WORK/root.img" -comp zstd -Xcompression-level 19 \
    -noappend -no-progress -quiet
ROOT_MB=$(mib "$WORK/root.img")

mkdir -p "$WORK/data"
truncate -s "${DATA_MB}M" "$WORK/data.img"
mkfs.ext4 -q -L AETHER_DATA -d "$WORK/data" "$WORK/data.img"

# --- Disk image --------------------------------------------------------------
IMG="$OUT/aether-$ARCH.img"
truncate -s "$(( 1 + ESP_MB + ROOT_MB + DATA_MB + 1 ))M" "$IMG"
sfdisk --quiet "$IMG" <<PARTS
label: gpt
start=1MiB, size=${ESP_MB}MiB, type=U, name="aether-esp"
size=${ROOT_MB}MiB, type=L, name="aether-root"
size=${DATA_MB}MiB, type=L, name="aether-data"
PARTS
dd if="$WORK/esp.img"  of="$IMG" bs=1M seek=1 conv=notrunc status=none
dd if="$WORK/root.img" of="$IMG" bs=1M seek=$(( 1 + ESP_MB )) conv=notrunc status=none
dd if="$WORK/data.img" of="$IMG" bs=1M seek=$(( 1 + ESP_MB + ROOT_MB )) conv=notrunc,sparse status=none

# Fail the build if the table does not match where the data was written.
sfdisk -d "$IMG" | grep -q "start= *$(( (1 + ESP_MB) * 2048 )),.*aether-root"
sfdisk -d "$IMG" | grep -q "start= *$(( (1 + ESP_MB + ROOT_MB) * 2048 )),.*aether-data"

{
    echo "arch=$ARCH"
    echo "kernel=$KVER"
    echo "cmdline=$CMDLINE"
    echo "initrd_modules=$(wc -l < "$I/etc/aether/modules.list")"
    echo "uki_mb=$(mib "$WORK/$BOOT_NAME")"
    echo "root_mb=$ROOT_MB"
    echo "data_mb=$DATA_MB"
    echo "system_mb=$(( ESP_MB + ROOT_MB ))"
    echo "image_mb=$(mib "$IMG")"
} > "$OUT/aether-$ARCH.manifest"
cat "$OUT/aether-$ARCH.manifest"
