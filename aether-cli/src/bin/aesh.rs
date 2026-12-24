//! aesh: the AetherOS console shell.
//!
//! Built-in commands for the machine itself; agent, event and token
//! commands are passed to the `aether` control-plane client.

use std::fs;
use std::io::{self, BufRead, Write};
use std::process::Command;

const HELP: &str = "\
commands:
  status     host, kernel, uptime, memory, control plane
  agent      run <manifest> | ls | show <name> | logs <name> | stop <name>
  model      ls | use <alias> <model>... | config <file>
  events     recent events (--after SEQ, --limit N)
  token      create <label> | ls | revoke <label>
  pair       pair a phone or browser with this machine (shows a QR code)
  store      put | get | ls | search | rm | status
  service    install <manifest> | ls | ask <name> <task> | rm <name>
  peer       add | ls | tools <name> | call | rm <name>
  net        network addresses
  sh         rescue shell (exit to return)
  reboot     restart the machine
  poweroff   shut the machine down
  help       this text";

fn main() {
    println!("AetherOS {} (type 'help')", env!("CARGO_PKG_VERSION"));
    let stdin = io::stdin();
    let mut line = String::new();
    loop {
        print!("aether> ");
        let _ = io::stdout().flush();
        line.clear();
        match stdin.lock().read_line(&mut line) {
            Ok(0) | Err(_) => return, // terminal closed
            Ok(_) => {}
        }
        match line.trim() {
            "" => {}
            "help" | "?" => println!("{HELP}"),
            "status" => {
                print!("{}", status());
                run(CLIENT, &["status"]);
            }
            "net" => run("ip", &["-color=never", "-brief", "address"]),
            "sh" => run("/bin/bash", &[]),
            // PID 1 treats SIGTERM as reboot and SIGUSR2 as power-off.
            "reboot" => signal_init(libc::SIGTERM),
            "poweroff" => signal_init(libc::SIGUSR2),
            "exit" | "logout" => return,
            other => {
                let words: Vec<&str> = other.split_ascii_whitespace().collect();
                match words[0] {
                    "agent" | "model" | "events" | "token" | "pair" | "store" | "service"
                    | "peer" => run(CLIENT, &words),
                    _ => println!("unknown command '{other}' (type 'help')"),
                }
            }
        }
    }
}

/// The control-plane client.
const CLIENT: &str = "/usr/bin/aether";

fn run(program: &str, args: &[&str]) {
    if let Err(e) = Command::new(program).args(args).status() {
        println!("{program}: {e}");
    }
}

fn signal_init(signal: libc::c_int) {
    // SAFETY: kill has no memory-safety preconditions.
    if unsafe { libc::kill(1, signal) } != 0 {
        println!("could not signal init: {}", io::Error::last_os_error());
    }
}

fn read(path: &str) -> String {
    fs::read_to_string(path).unwrap_or_default().trim().to_owned()
}

fn status() -> String {
    let uptime = read("/proc/uptime")
        .split_ascii_whitespace()
        .next()
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(0.0);
    let meminfo = read("/proc/meminfo");
    let total = meminfo_kb(&meminfo, "MemTotal").unwrap_or(0);
    let available = meminfo_kb(&meminfo, "MemAvailable").unwrap_or(0);
    format!(
        "host:    {}\nkernel:  {}\nuptime:  {}\nmemory:  {} MiB used of {} MiB\nload:    {}\n",
        read("/proc/sys/kernel/hostname"),
        read("/proc/sys/kernel/osrelease"),
        format_uptime(uptime as u64),
        total.saturating_sub(available) / 1024,
        total / 1024,
        read("/proc/loadavg").split_ascii_whitespace().take(3).collect::<Vec<_>>().join(" "),
    )
}

/// Value in kB of a `/proc/meminfo` field.
fn meminfo_kb(meminfo: &str, field: &str) -> Option<u64> {
    meminfo
        .lines()
        .filter_map(|l| l.split_once(':'))
        .find(|(k, _)| *k == field)
        .and_then(|(_, v)| v.split_ascii_whitespace().next()?.parse().ok())
}

fn format_uptime(secs: u64) -> String {
    let (d, h, m, s) = (secs / 86400, secs / 3600 % 24, secs / 60 % 60, secs % 60);
    match (d, h, m) {
        (0, 0, 0) => format!("{s}s"),
        (0, 0, _) => format!("{m}m {s}s"),
        (0, _, _) => format!("{h}h {m}m"),
        _ => format!("{d}d {h}h"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn meminfo_fields() {
        let m = "MemTotal:        1010504 kB\nMemFree:          812340 kB\nMemAvailable:     901212 kB\n";
        assert_eq!(meminfo_kb(m, "MemTotal"), Some(1010504));
        assert_eq!(meminfo_kb(m, "MemAvailable"), Some(901212));
        assert_eq!(meminfo_kb(m, "Mem"), None, "exact field match only");
        assert_eq!(meminfo_kb("", "MemTotal"), None);
        assert_eq!(meminfo_kb("MemTotal: junk kB", "MemTotal"), None);
    }

    #[test]
    fn uptime_formatting() {
        assert_eq!(format_uptime(0), "0s");
        assert_eq!(format_uptime(59), "59s");
        assert_eq!(format_uptime(60), "1m 0s");
        assert_eq!(format_uptime(3599), "59m 59s");
        assert_eq!(format_uptime(3600), "1h 0m");
        assert_eq!(format_uptime(86399), "23h 59m");
        assert_eq!(format_uptime(86400), "1d 0h");
    }
}
