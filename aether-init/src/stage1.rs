//! Stage 1: runs from the initramfs, mounts the real root and switches to it.

use std::ffi::CString;
use std::fs::{self, File, OpenOptions};
use std::os::fd::AsRawFd;
use std::time::Duration;

use nix::errno::Errno;
use nix::kmod::{finit_module, ModuleInitFlags};
use nix::mount::{mount, umount2, MntFlags, MsFlags};
use nix::unistd::{chdir, chroot, execv};

use crate::parse;
use crate::sys::{mount_fs, wait_for_partition, Context, Result};

const MODULE_LIST: &str = "/etc/aether/modules.list";
const DEFAULT_ROOT_LABEL: &str = "aether-root";
const ROOT_WAIT: Duration = Duration::from_secs(30);
const NEXT_INIT: &str = "/sbin/aether-init";

pub fn run() -> Result<()> {
    let none = MsFlags::empty();
    mount_fs("devtmpfs", "/dev", "devtmpfs", MsFlags::MS_NOSUID, Some("mode=0755"))?;
    attach_console();
    mount_fs("proc", "/proc", "proc", none, None)?;
    mount_fs("sysfs", "/sys", "sysfs", none, None)?;

    log!("stage 1 started");
    load_modules();
    log!("storage modules loaded");

    let cmdline = fs::read_to_string("/proc/cmdline").unwrap_or_default();
    let label = parse::cmdline_value(&cmdline, "aether.root").unwrap_or(DEFAULT_ROOT_LABEL);
    let root = wait_for_partition(label, ROOT_WAIT)
        .ok_or_else(|| format!("root partition '{label}' did not appear"))?;
    let root = root.to_string_lossy().into_owned();
    mount_fs(&root, "/sysroot", "squashfs", MsFlags::MS_RDONLY, None)?;
    log!("root mounted from {root}");

    // Free the initramfs memory that is no longer needed; it cannot be
    // unmounted, only emptied.
    let _ = fs::remove_dir_all("/lib/modules");
    let _ = fs::remove_file("/init");

    mount(Some("/dev"), "/sysroot/dev", None::<&str>, MsFlags::MS_MOVE, None::<&str>)
        .ctx(|| "move /dev".into())?;
    umount2("/proc", MntFlags::MNT_DETACH).ctx(|| "unmount /proc".into())?;
    umount2("/sys", MntFlags::MNT_DETACH).ctx(|| "unmount /sys".into())?;

    chdir("/sysroot").ctx(|| "chdir /sysroot".into())?;
    mount(Some("."), "/", None::<&str>, MsFlags::MS_MOVE, None::<&str>)
        .ctx(|| "move root".into())?;
    chroot(".").ctx(|| "chroot".into())?;
    chdir("/").ctx(|| "chdir /".into())?;

    let init = CString::new(NEXT_INIT).expect("no NUL in path");
    let err = execv(&init, &[&init]).unwrap_err();
    Err(format!("exec {NEXT_INIT}: {err}"))
}

/// Point stdin/stdout/stderr at the kernel console. The kernel only does
/// this itself when the initramfs ships a `/dev/console` node.
fn attach_console() {
    if let Ok(console) = OpenOptions::new().read(true).write(true).open("/dev/console") {
        for fd in 0..=2 {
            // SAFETY: dup2 on a valid open descriptor and a standard fd number.
            unsafe { libc::dup2(console.as_raw_fd(), fd) };
        }
    }
}

/// Load the storage and filesystem modules bundled in the initramfs, in the
/// dependency order computed at image build time.
fn load_modules() {
    let Ok(list) = fs::read_to_string(MODULE_LIST) else { return };
    for path in list.lines().filter(|l| !l.is_empty()) {
        let file = match File::open(path) {
            Ok(f) => f,
            Err(e) => {
                log!("module {path}: {e}");
                continue;
            }
        };
        match finit_module(&file, c"", ModuleInitFlags::empty()) {
            // EEXIST: already loaded. ENODEV: driver for absent hardware.
            Ok(()) | Err(Errno::EEXIST) | Err(Errno::ENODEV) => {}
            Err(e) => log!("module {path}: {e}"),
        }
    }
}
