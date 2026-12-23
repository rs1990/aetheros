//! cgroup v2 control for agents: limits, accounting, and reliable kill.
//!
//! Layout: `/sys/fs/cgroup/aether/<agent>`. The `aether` group only
//! delegates controllers; processes live in the per-agent leaves.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::manifest::Limits;

const ROOT: &str = "/sys/fs/cgroup";
const GROUP: &str = "aether";
const CONTROLLERS: &str = "+memory +cpu +pids";
/// cpu.max period in microseconds.
const CPU_PERIOD_US: u64 = 100_000;

#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct Stats {
    pub memory_bytes: u64,
    pub memory_peak_bytes: u64,
    pub cpu_ms: u64,
    pub pids: u64,
    pub oom_kills: u64,
}

fn group() -> PathBuf {
    Path::new(ROOT).join(GROUP)
}

pub fn path(agent: &str) -> PathBuf {
    group().join(agent)
}

/// Enable the controllers agents need and clear out groups left behind by
/// a previous aetherd, killing anything still running in them.
pub fn init() -> io::Result<()> {
    fs::write(Path::new(ROOT).join("cgroup.subtree_control"), CONTROLLERS)?;
    fs::create_dir_all(group())?;
    fs::write(group().join("cgroup.subtree_control"), CONTROLLERS)?;
    for entry in fs::read_dir(group())?.flatten() {
        if entry.file_type().is_ok_and(|t| t.is_dir()) {
            if let Some(name) = entry.file_name().to_str() {
                kill(name);
                remove(name);
            }
        }
    }
    Ok(())
}

pub fn create(agent: &str, limits: &Limits) -> io::Result<()> {
    let dir = path(agent);
    fs::create_dir(&dir)?;
    let set = |file: &str, value: String| fs::write(dir.join(file), value);
    set("memory.max", (limits.memory_mb << 20).to_string())?;
    // No swap: the memory limit is the whole budget.
    set("memory.swap.max", "0".into())?;
    // On out-of-memory, kill the whole agent rather than one process of it.
    set("memory.oom.group", "1".into())?;
    set(
        "cpu.max",
        format!("{} {CPU_PERIOD_US}", u64::from(limits.cpu_percent) * CPU_PERIOD_US / 100),
    )?;
    set("pids.max", limits.pids.to_string())?;
    Ok(())
}

fn read_u64(file: PathBuf) -> u64 {
    fs::read_to_string(file).ok().and_then(|s| s.trim().parse().ok()).unwrap_or(0)
}

/// Value of `key` in a flat keyed cgroup file such as `cpu.stat`.
pub fn keyed_value(text: &str, key: &str) -> u64 {
    text.lines()
        .filter_map(|l| l.split_once(' '))
        .find(|(k, _)| *k == key)
        .and_then(|(_, v)| v.trim().parse().ok())
        .unwrap_or(0)
}

pub fn stats(agent: &str) -> Stats {
    let dir = path(agent);
    let keyed = |file: &str, key: &str| {
        keyed_value(&fs::read_to_string(dir.join(file)).unwrap_or_default(), key)
    };
    Stats {
        memory_bytes: read_u64(dir.join("memory.current")),
        memory_peak_bytes: read_u64(dir.join("memory.peak")),
        cpu_ms: keyed("cpu.stat", "usage_usec") / 1000,
        pids: read_u64(dir.join("pids.current")),
        oom_kills: keyed("memory.events", "oom_kill"),
    }
}

/// Host PIDs of every process in the agent's group.
pub fn pids(agent: &str) -> Vec<i32> {
    fs::read_to_string(path(agent).join("cgroup.procs"))
        .unwrap_or_default()
        .lines()
        .filter_map(|l| l.parse().ok())
        .collect()
}

/// Kill every process in the group at once. Unlike signalling PIDs one by
/// one, this cannot be raced by a process that is forking.
pub fn kill(agent: &str) {
    let _ = fs::write(path(agent).join("cgroup.kill"), "1");
}

/// Remove the group. Processes take a moment to disappear after a kill, and
/// the kernel refuses to remove a populated group, so retry briefly.
pub fn remove(agent: &str) {
    for _ in 0..50 {
        match fs::remove_dir(path(agent)) {
            Ok(()) => return,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return,
            Err(_) => std::thread::sleep(Duration::from_millis(10)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keyed_files() {
        let cpu = "usage_usec 1234567\nuser_usec 1000000\nsystem_usec 234567\n";
        assert_eq!(keyed_value(cpu, "usage_usec"), 1_234_567);
        assert_eq!(keyed_value(cpu, "usec"), 0, "exact key only");
        let events = "low 0\nhigh 0\nmax 12\noom 1\noom_kill 3\noom_group_kill 1\n";
        assert_eq!(keyed_value(events, "oom_kill"), 3);
        assert_eq!(keyed_value(events, "oom"), 1);
        assert_eq!(keyed_value("", "oom_kill"), 0);
        assert_eq!(keyed_value("oom_kill x\n", "oom_kill"), 0);
    }
}
