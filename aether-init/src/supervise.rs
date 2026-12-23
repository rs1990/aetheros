//! Service supervision, zombie reaping and shutdown for PID 1.

use std::ffi::CString;
use std::os::unix::process::CommandExt;
use std::process::Command;
use std::time::{Duration, Instant};

use nix::errno::Errno;
use nix::sys::signal::{kill, SigSet, Signal};
use nix::sys::wait::{waitpid, WaitPidFlag, WaitStatus};
use nix::unistd::Pid;

use crate::parse::Backoff;

pub const PATH: &str = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin";

/// How long services get to exit after SIGTERM before SIGKILL.
const TERM_GRACE: Duration = Duration::from_secs(5);

pub struct Service {
    pub name: String,
    pub argv: Vec<String>,
    /// Terminal to run on as session leader (a console shell), if any.
    pub tty: Option<String>,
    pub env: Vec<(String, String)>,
    /// File that receives the service's output, if not a terminal.
    pub log: Option<String>,
    pid: Option<Pid>,
    started_at: Instant,
    restart_at: Option<Instant>,
    backoff: Backoff,
}

impl Service {
    pub fn new(name: impl Into<String>, argv: &[&str]) -> Self {
        Self {
            name: name.into(),
            argv: argv.iter().map(|s| (*s).to_owned()).collect(),
            tty: None,
            env: Vec::new(),
            log: None,
            pid: None,
            started_at: Instant::now(),
            restart_at: None,
            backoff: Backoff::new(),
        }
    }

    pub fn on_tty(mut self, tty: &str) -> Self {
        self.tty = Some(format!("/dev/{tty}"));
        self
    }

    pub fn log_to(mut self, path: &str) -> Self {
        self.log = Some(path.to_owned());
        self
    }

    pub fn env(mut self, key: &str, value: &str) -> Self {
        self.env.push((key.to_owned(), value.to_owned()));
        self
    }

    fn spawn(&mut self) {
        let mut cmd = Command::new(&self.argv[0]);
        cmd.args(&self.argv[1..])
            .env_clear()
            .env("PATH", PATH)
            .env("HOME", "/root")
            .envs(self.env.iter().map(|(k, v)| (k, v)));
        let tty = self.tty.as_ref().map(|t| CString::new(t.as_str()).expect("no NUL in tty path"));
        let log = self.log.as_ref().map(|l| CString::new(l.as_str()).expect("no NUL in log path"));
        // SAFETY: the closure runs between fork and exec and only makes
        // async-signal-safe libc calls on data prepared before the fork.
        unsafe {
            cmd.pre_exec(move || {
                // PID 1 blocks signals for sigtimedwait; children must not inherit that.
                let mut set: libc::sigset_t = std::mem::zeroed();
                libc::sigemptyset(&mut set);
                libc::sigprocmask(libc::SIG_SETMASK, &set, std::ptr::null_mut());
                if libc::setsid() < 0 {
                    return Err(std::io::Error::last_os_error());
                }
                if let Some(tty) = &tty {
                    let fd = libc::open(tty.as_ptr(), libc::O_RDWR);
                    if fd < 0 {
                        return Err(std::io::Error::last_os_error());
                    }
                    libc::ioctl(fd, libc::TIOCSCTTY, 0);
                    for std_fd in 0..=2 {
                        libc::dup2(fd, std_fd);
                    }
                    if fd > 2 {
                        libc::close(fd);
                    }
                }
                if let Some(log) = &log {
                    let flags = libc::O_WRONLY | libc::O_CREAT | libc::O_APPEND;
                    let fd = libc::open(log.as_ptr(), flags, 0o600 as libc::c_uint);
                    if fd < 0 {
                        return Err(std::io::Error::last_os_error());
                    }
                    libc::dup2(fd, 1);
                    libc::dup2(fd, 2);
                    if fd > 2 {
                        libc::close(fd);
                    }
                }
                Ok(())
            });
        }
        self.started_at = Instant::now();
        self.restart_at = None;
        match cmd.spawn() {
            // Dropping the Child neither kills nor reaps it; reaping is done
            // centrally by `Supervisor::reap`.
            Ok(child) => self.pid = Some(Pid::from_raw(child.id() as i32)),
            Err(e) => {
                log!("service {}: failed to start: {e}", self.name);
                self.pid = None;
                self.restart_at = Some(Instant::now() + self.backoff.next_delay(Duration::ZERO));
            }
        }
    }
}

pub enum Event {
    Reboot,
    PowerOff,
}

pub struct Supervisor {
    services: Vec<Service>,
    signals: SigSet,
}

impl Supervisor {
    /// Block the signals PID 1 handles so they can be taken synchronously.
    pub fn new() -> Self {
        let mut signals = SigSet::empty();
        for sig in
            [Signal::SIGCHLD, Signal::SIGTERM, Signal::SIGINT, Signal::SIGUSR1, Signal::SIGUSR2]
        {
            signals.add(sig);
        }
        signals.thread_block().expect("sigprocmask cannot fail with a valid set");
        Self { services: Vec::new(), signals }
    }

    pub fn start(&mut self, mut service: Service) {
        service.spawn();
        self.services.push(service);
    }

    /// Supervise until a shutdown is requested.
    ///
    /// SIGTERM or SIGINT (Ctrl-Alt-Del) reboot; SIGUSR1 or SIGUSR2 power off.
    pub fn run(&mut self) -> Event {
        loop {
            let now = Instant::now();
            for service in &mut self.services {
                if service.restart_at.is_some_and(|at| at <= now) {
                    service.spawn();
                }
            }
            let next_restart = self.services.iter().filter_map(|s| s.restart_at).min();
            let timeout = next_restart
                .map_or(Duration::from_secs(60), |at| at.saturating_duration_since(now));
            match self.wait_signal(timeout) {
                Some(Signal::SIGCHLD) => self.reap(),
                Some(Signal::SIGTERM | Signal::SIGINT) => return Event::Reboot,
                Some(Signal::SIGUSR1 | Signal::SIGUSR2) => return Event::PowerOff,
                _ => {}
            }
        }
    }

    fn wait_signal(&self, timeout: Duration) -> Option<Signal> {
        let ts =
            libc::timespec { tv_sec: timeout.as_secs() as _, tv_nsec: timeout.subsec_nanos() as _ };
        // SAFETY: the set and timespec are valid for the duration of the call;
        // a null siginfo pointer is allowed.
        let signo = unsafe { libc::sigtimedwait(self.signals.as_ref(), std::ptr::null_mut(), &ts) };
        Signal::try_from(signo).ok()
    }

    /// Collect every exited child: supervised services get a restart
    /// scheduled, orphans re-parented to PID 1 are simply reaped.
    fn reap(&mut self) {
        loop {
            let pid = match waitpid(Pid::from_raw(-1), Some(WaitPidFlag::WNOHANG)) {
                Ok(WaitStatus::Exited(pid, _)) | Ok(WaitStatus::Signaled(pid, _, _)) => pid,
                Ok(WaitStatus::StillAlive) | Err(_) => return,
                Ok(_) => continue,
            };
            if let Some(service) = self.services.iter_mut().find(|s| s.pid == Some(pid)) {
                let delay = service.backoff.next_delay(service.started_at.elapsed());
                service.pid = None;
                service.restart_at = Some(Instant::now() + delay);
            }
        }
    }

    /// Stop everything: SIGTERM to all processes, wait, then SIGKILL.
    pub fn stop_all(&mut self) {
        self.services.clear();
        // PID -1 means every process except PID 1 itself.
        let everyone = Pid::from_raw(-1);
        let _ = kill(everyone, Signal::SIGTERM);
        // Shells ignore SIGTERM while interactive; SIGHUP makes them exit.
        let _ = kill(everyone, Signal::SIGHUP);
        if !wait_all_exited(TERM_GRACE) {
            let _ = kill(everyone, Signal::SIGKILL);
            wait_all_exited(Duration::from_secs(2));
        }
    }
}

/// Reap children until none are left. Returns false on timeout.
fn wait_all_exited(timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    loop {
        match waitpid(Pid::from_raw(-1), Some(WaitPidFlag::WNOHANG)) {
            Err(Errno::ECHILD) => return true,
            Ok(WaitStatus::StillAlive) | Err(_) => {
                if Instant::now() >= deadline {
                    return false;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            Ok(_) => {}
        }
    }
}
