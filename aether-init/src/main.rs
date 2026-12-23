//! aether-init: PID 1 of AetherOS.
//!
//! The same binary runs twice:
//!   stage 1  as `/init` in the initramfs: load storage modules, find and
//!            mount the read-only root, switch into it.
//!   stage 2  as `/sbin/aether-init` on the real root: mount system
//!            filesystems, load drivers, bring up the network, supervise
//!            services, and handle shutdown.

// The helpers are only called from the Linux-only stages.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
mod parse;

#[cfg(target_os = "linux")]
#[macro_use]
mod log;
#[cfg(target_os = "linux")]
mod stage1;
#[cfg(target_os = "linux")]
mod stage2;
#[cfg(target_os = "linux")]
mod supervise;
#[cfg(target_os = "linux")]
mod sys;

#[cfg(target_os = "linux")]
fn main() {
    if std::process::id() != 1 {
        eprintln!("aether-init must run as PID 1");
        std::process::exit(2);
    }
    // PID 1 must never exit: the kernel panics if it does.
    std::panic::set_hook(Box::new(|info| {
        log!("panic: {info}");
        sys::emergency();
    }));
    let result = if std::path::Path::new(parse::INITRAMFS_MARKER).exists() {
        stage1::run()
    } else {
        stage2::run()
    };
    if let Err(e) = result {
        log!("fatal: {e}");
    }
    sys::emergency();
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("aether-init only runs on Linux");
    std::process::exit(2);
}
