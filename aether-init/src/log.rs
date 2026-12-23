//! Console logging for PID 1.
//!
//! `/dev/console` only reaches the last `console=` device, so once the
//! consoles are known every line is written to each of them.

use std::fs::File;
use std::io::Write;
use std::sync::Mutex;

static SINKS: Mutex<Vec<File>> = Mutex::new(Vec::new());

/// Replace the log destinations. With none set, lines go to stderr.
pub fn set_sinks(sinks: Vec<File>) {
    *SINKS.lock().unwrap_or_else(|e| e.into_inner()) = sinks;
}

pub fn write(msg: &str) {
    // \r\n because the consoles may be in raw mode while a shell owns them.
    let line = format!("[{:8.3}] aether-init: {msg}\r\n", uptime());
    let mut sinks = SINKS.lock().unwrap_or_else(|e| e.into_inner());
    if sinks.is_empty() {
        let _ = std::io::stderr().write_all(line.as_bytes());
        return;
    }
    for sink in sinks.iter_mut() {
        let _ = sink.write_all(line.as_bytes());
    }
}

/// Seconds since the kernel started, matching kernel log timestamps.
pub fn uptime() -> f64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: `ts` is a valid timespec for the kernel to fill in.
    unsafe { libc::clock_gettime(libc::CLOCK_BOOTTIME, &mut ts) };
    ts.tv_sec as f64 + ts.tv_nsec as f64 / 1e9
}

macro_rules! log {
    ($($arg:tt)*) => { $crate::log::write(&format!($($arg)*)) };
}
