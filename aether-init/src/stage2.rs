//! Stage 2: runs on the real root. Brings the system up, supervises it, and
//! takes it down cleanly.

use std::collections::BTreeSet;
use std::fs::{self, OpenOptions};
use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use nix::mount::{umount2, MntFlags, MsFlags};
use nix::sys::reboot::{reboot, set_cad_enabled, RebootMode};
use nix::unistd::{sethostname, sync};

use crate::parse;
use crate::supervise::{Event, Service, Supervisor};
use crate::sys::{find_partition, mount_fs, Result};

const DATA_LABEL: &str = "aether-data";
const SHELL: &str = "/usr/bin/aesh";
const CONTROL_PLANE: &str = "/usr/sbin/aetherd";
const CONTROL_DIR: &str = "/run/aether";
const DHCP_SCRIPT: &str = "/etc/aether/udhcpc.sh";

pub fn run() -> Result<()> {
    // The kernel starts PID 1 without PATH; system tools live in sbin.
    std::env::set_var("PATH", crate::supervise::PATH);
    mount_system_filesystems()?;
    let consoles = open_consoles();

    // Take signals synchronously from here on; route Ctrl-Alt-Del to SIGINT.
    let mut supervisor = Supervisor::new();
    let _ = set_cad_enabled(false);

    log!("stage 2 started");
    load_device_modules();
    // Not a device: the control plane mounts the store's file view with it.
    run_tool("modprobe", &["fuse"]);
    log!("drivers loaded");
    let persistent = mount_data();
    log!("data mounted");
    let hostname = set_hostname();

    run_tool("ip", &["link", "set", "lo", "up"]);
    for iface in network_interfaces() {
        supervisor.start(Service::new(
            format!("dhcp-{iface}"),
            &[
                "busybox",
                "udhcpc",
                "-f",
                "-i",
                &iface,
                "-s",
                DHCP_SCRIPT,
                "-x",
                &format!("hostname:{hostname}"),
            ],
        ));
    }
    start_control_plane(&mut supervisor);
    log!(
        "AETHER READY host={hostname} boot={:.2}s data={}",
        crate::log::uptime(),
        if persistent { "persistent" } else { "volatile" }
    );
    for tty in &consoles {
        let term = if tty.starts_with("tty") && tty[3..].parse::<u32>().is_ok() {
            "linux"
        } else {
            "vt100"
        };
        supervisor
            .start(Service::new(format!("console-{tty}"), &[SHELL]).on_tty(tty).env("TERM", term));
    }

    let event = supervisor.run();
    log!("shutting down");
    supervisor.stop_all();
    sync();
    if umount2("/data", MntFlags::empty()).is_err() {
        // Something still holds it: at least make it consistent on disk.
        let _ = mount_fs("none", "/data", "", MsFlags::MS_REMOUNT | MsFlags::MS_RDONLY, None);
    }
    sync();
    let mode = match event {
        Event::Reboot => RebootMode::RB_AUTOBOOT,
        Event::PowerOff => RebootMode::RB_POWER_OFF,
    };
    Err(format!("reboot failed: {}", reboot(mode).unwrap_err()))
}

fn mount_system_filesystems() -> Result<()> {
    let nosuid = MsFlags::MS_NOSUID | MsFlags::MS_NODEV;
    let noexec = nosuid | MsFlags::MS_NOEXEC;
    mount_fs("proc", "/proc", "proc", noexec, None)?;
    mount_fs("sysfs", "/sys", "sysfs", noexec, None)?;
    // /dev was moved over from stage 1.
    mount_fs("tmpfs", "/run", "tmpfs", nosuid, Some("mode=0755"))?;
    mount_fs("tmpfs", "/tmp", "tmpfs", nosuid, Some("mode=1777"))?;
    for dir in ["/dev/pts", "/dev/shm"] {
        let _ = fs::create_dir(dir);
    }
    mount_fs(
        "devpts",
        "/dev/pts",
        "devpts",
        MsFlags::MS_NOSUID | MsFlags::MS_NOEXEC,
        Some("gid=5,mode=0620,ptmxmode=0666"),
    )?;
    mount_fs("tmpfs", "/dev/shm", "tmpfs", nosuid, Some("mode=1777"))?;
    mount_fs("cgroup2", "/sys/fs/cgroup", "cgroup2", noexec, None)?;
    Ok(())
}

/// Send logs to every kernel console and return the terminals to run a
/// shell on.
fn open_consoles() -> Vec<String> {
    let active = fs::read_to_string("/sys/class/tty/console/active").unwrap_or_default();
    let ttys = parse::console_ttys(&active);
    let sinks = ttys
        .iter()
        .filter_map(|tty| OpenOptions::new().write(true).open(format!("/dev/{tty}")).ok())
        .collect();
    crate::log::set_sinks(sinks);
    ttys
}

/// Load drivers for the hardware that is present, by handing every device's
/// modalias to modprobe. Loading a bus driver can reveal more devices, so
/// repeat until nothing new shows up.
fn load_device_modules() {
    let mut seen = BTreeSet::new();
    for _ in 0..4 {
        let mut found = BTreeSet::new();
        collect_modaliases(Path::new("/sys/devices"), &mut found);
        let new: Vec<String> = found.difference(&seen).cloned().collect();
        if new.is_empty() {
            break;
        }
        for chunk in new.chunks(256) {
            // -a: all aliases, -b: honour blacklists, -q: unknown aliases are expected.
            let mut args = vec!["-qab"];
            args.extend(chunk.iter().map(String::as_str));
            run_tool("modprobe", &args);
        }
        seen.extend(new);
    }
}

/// Run a system tool to completion. Its exit status is the tool's business
/// (modprobe and e2fsck use non-zero codes for routine outcomes), but
/// failing to run it at all is always reported.
fn run_tool(program: &str, args: &[&str]) {
    let result =
        Command::new(program).args(args).stdin(Stdio::null()).stdout(Stdio::null()).status();
    if let Err(e) = result {
        log!("cannot run {program}: {e}");
    }
}

fn collect_modaliases(dir: &Path, out: &mut BTreeSet<String>) {
    let Ok(entries) = fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        // file_type() does not follow symlinks, so sysfs link loops are not walked.
        let Ok(kind) = entry.file_type() else { continue };
        if kind.is_dir() {
            collect_modaliases(&entry.path(), out);
        } else if kind.is_file() && entry.file_name() == "modalias" {
            if let Ok(alias) = fs::read_to_string(entry.path()) {
                let alias = alias.trim();
                if !alias.is_empty() {
                    out.insert(alias.to_owned());
                }
            }
        }
    }
}

/// Mount the persistent data partition. Falls back to a tmpfs so the system
/// still comes up (without persistence) when the partition is missing or
/// damaged. Returns whether `/data` is persistent.
/// Start aetherd and wait until its local socket accepts commands, so that
/// the console never offers a prompt whose agent commands would fail.
fn start_control_plane(supervisor: &mut Supervisor) {
    if let Err(e) = fs::create_dir_all(CONTROL_DIR) {
        log!("create {CONTROL_DIR}: {e}");
    }
    let log_file = format!("{CONTROL_DIR}/aetherd.log");
    supervisor.start(Service::new("aetherd", &[CONTROL_PLANE]).log_to(&log_file));
    let socket = Path::new(CONTROL_DIR).join("aetherd.sock");
    let deadline = Instant::now() + Duration::from_secs(10);
    while !socket.exists() {
        if Instant::now() >= deadline {
            log!("WARNING: control plane not ready; see {log_file}");
            return;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    log!("control plane ready");
}

fn mount_data() -> bool {
    let flags = MsFlags::MS_NOSUID | MsFlags::MS_NODEV | MsFlags::MS_NOATIME;
    let persistent = match find_partition(DATA_LABEL) {
        Some(dev) => {
            let dev = dev.to_string_lossy().into_owned();
            // -p repairs what is safe to repair automatically.
            run_tool("e2fsck", &["-p", &dev]);
            match mount_fs(&dev, "/data", "ext4", flags, None) {
                Ok(()) => true,
                Err(e) => {
                    log!("{e}");
                    false
                }
            }
        }
        None => {
            log!("no '{DATA_LABEL}' partition found");
            false
        }
    };
    if !persistent {
        log!("WARNING: /data is in memory; nothing will survive a reboot");
        if let Err(e) = mount_fs("tmpfs", "/data", "tmpfs", flags, Some("mode=0755")) {
            log!("{e}");
        }
    }
    for dir in ["etc", "agents", "models", "store"] {
        let _ = fs::create_dir_all(Path::new("/data").join(dir));
    }
    let secrets = Path::new("/data/secrets");
    let _ = fs::DirBuilder::new().mode(0o700).create(secrets);
    let _ = fs::set_permissions(secrets, fs::Permissions::from_mode(0o700));
    persistent
}

fn set_hostname() -> String {
    let name = ["/data/etc/hostname", "/etc/hostname"]
        .iter()
        .filter_map(|p| fs::read_to_string(p).ok())
        .map(|s| s.trim().to_owned())
        .find(|s| !s.is_empty())
        .unwrap_or_else(|| "aether".to_owned());
    if let Err(e) = sethostname(&name) {
        log!("sethostname: {e}");
    }
    name
}

/// Network interfaces backed by a real device (excludes loopback and
/// virtual interfaces), sorted for a stable order.
fn network_interfaces() -> Vec<String> {
    let mut out: Vec<String> = fs::read_dir("/sys/class/net")
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.path().join("device").exists())
        .filter_map(|e| e.file_name().into_string().ok())
        .collect();
    out.sort();
    out
}
