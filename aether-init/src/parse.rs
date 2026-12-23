//! Pure parsing and policy helpers, kept free of system calls so they can be
//! unit-tested on any host.

use std::time::Duration;

/// Present only inside the initramfs; tells PID 1 which stage it is in.
pub const INITRAMFS_MARKER: &str = "/etc/aether/initramfs";

/// Value of `key=value` on a kernel command line. The last occurrence wins,
/// matching how the kernel treats repeated parameters.
pub fn cmdline_value<'a>(cmdline: &'a str, key: &str) -> Option<&'a str> {
    cmdline
        .split_ascii_whitespace()
        .filter_map(|arg| arg.split_once('='))
        .filter(|(k, _)| *k == key)
        .map(|(_, v)| v)
        .next_back()
}

/// Value of `KEY=value` in a sysfs `uevent` file.
pub fn uevent_field<'a>(uevent: &'a str, key: &str) -> Option<&'a str> {
    uevent.lines().filter_map(|l| l.split_once('=')).find(|(k, _)| *k == key).map(|(_, v)| v)
}

/// Device names to run a console on, from `/sys/class/tty/console/active`.
/// `tty0` is an alias for the current virtual terminal, so it maps to `tty1`.
pub fn console_ttys(active: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for name in active.split_ascii_whitespace() {
        let name = if name == "tty0" { "tty1" } else { name };
        if !out.iter().any(|n| n == name) {
            out.push(name.to_owned());
        }
    }
    out
}

/// Restart delay for a supervised service: doubles on each quick failure,
/// resets once the service has stayed up for a while.
#[derive(Debug)]
pub struct Backoff {
    delay: Duration,
}

impl Backoff {
    pub const MIN: Duration = Duration::from_millis(250);
    pub const MAX: Duration = Duration::from_secs(30);
    /// A run at least this long counts as healthy.
    pub const HEALTHY: Duration = Duration::from_secs(10);

    pub fn new() -> Self {
        Self { delay: Self::MIN }
    }

    /// Delay before the next restart, given how long the last run lasted.
    pub fn next_delay(&mut self, ran_for: Duration) -> Duration {
        if ran_for >= Self::HEALTHY {
            self.delay = Self::MIN;
        }
        let delay = self.delay;
        self.delay = (delay * 2).min(Self::MAX);
        delay
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cmdline_lookup() {
        let c = "quiet aether.root=old console=ttyS0,115200 aether.root=aether-root ro\n";
        assert_eq!(cmdline_value(c, "aether.root"), Some("aether-root"));
        assert_eq!(cmdline_value(c, "console"), Some("ttyS0,115200"));
        assert_eq!(cmdline_value(c, "quiet"), None, "flags have no value");
        assert_eq!(cmdline_value(c, "root"), None, "no suffix matching");
        assert_eq!(cmdline_value("", "x"), None);
        assert_eq!(cmdline_value("x=", "x"), Some(""));
    }

    #[test]
    fn uevent_lookup() {
        let u = "MAJOR=254\nDEVNAME=vda2\nDEVTYPE=partition\nPARTNAME=aether-root\n";
        assert_eq!(uevent_field(u, "PARTNAME"), Some("aether-root"));
        assert_eq!(uevent_field(u, "DEVNAME"), Some("vda2"));
        assert_eq!(uevent_field(u, "NAME"), None);
        assert_eq!(uevent_field("", "DEVNAME"), None);
    }

    #[test]
    fn console_list() {
        assert_eq!(console_ttys("tty0 ttyS0\n"), ["tty1", "ttyS0"]);
        assert_eq!(console_ttys("ttyAMA0"), ["ttyAMA0"]);
        assert_eq!(console_ttys("tty0 tty1"), ["tty1"], "no duplicate console");
        assert!(console_ttys("").is_empty());
    }

    #[test]
    fn backoff_doubles_caps_and_resets() {
        let quick = Duration::from_secs(1);
        let mut b = Backoff::new();
        assert_eq!(b.next_delay(quick), Duration::from_millis(250));
        assert_eq!(b.next_delay(quick), Duration::from_millis(500));
        for _ in 0..20 {
            b.next_delay(quick);
        }
        assert_eq!(b.next_delay(quick), Backoff::MAX);
        // Exactly at the healthy threshold the delay resets.
        assert_eq!(b.next_delay(Backoff::HEALTHY), Backoff::MIN);
        assert_eq!(b.next_delay(Backoff::HEALTHY - Duration::from_millis(1)), Backoff::MIN * 2);
    }
}
