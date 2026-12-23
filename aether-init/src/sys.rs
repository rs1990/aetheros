//! Thin wrappers over the system calls both stages use.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use nix::mount::{mount, MsFlags};

use crate::parse;

pub type Result<T> = std::result::Result<T, String>;

/// Attach a description of the failed operation to an error.
pub trait Context<T> {
    fn ctx(self, what: impl FnOnce() -> String) -> Result<T>;
}

impl<T, E: std::fmt::Display> Context<T> for std::result::Result<T, E> {
    fn ctx(self, what: impl FnOnce() -> String) -> Result<T> {
        self.map_err(|e| format!("{}: {e}", what()))
    }
}

pub fn mount_fs(
    source: &str,
    target: &str,
    fstype: &str,
    flags: MsFlags,
    data: Option<&str>,
) -> Result<()> {
    mount(Some(source), target, Some(fstype), flags, data)
        .ctx(|| format!("mount {fstype} on {target}"))
}

/// Find the block device whose GPT partition name is `label`.
pub fn find_partition(label: &str) -> Option<PathBuf> {
    let entries = fs::read_dir("/sys/class/block").ok()?;
    for entry in entries.flatten() {
        let Ok(uevent) = fs::read_to_string(entry.path().join("uevent")) else { continue };
        if parse::uevent_field(&uevent, "PARTNAME") == Some(label) {
            let name = parse::uevent_field(&uevent, "DEVNAME")?;
            return Some(Path::new("/dev").join(name));
        }
    }
    None
}

/// Wait for a partition to appear; slow buses (USB) enumerate after boot.
pub fn wait_for_partition(label: &str, timeout: Duration) -> Option<PathBuf> {
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(dev) = find_partition(label) {
            if dev.exists() {
                return Some(dev);
            }
        }
        if Instant::now() >= deadline {
            return None;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Last resort when PID 1 cannot continue: offer a rescue shell on the
/// console if one exists, and never return.
pub fn emergency() -> ! {
    log!("entering emergency mode");
    loop {
        for shell in ["/bin/bash", "/bin/sh"] {
            if Path::new(shell).exists() {
                let _ = std::process::Command::new(shell).status();
            }
        }
        std::thread::sleep(Duration::from_secs(5));
    }
}
