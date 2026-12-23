//! The sandbox launcher.
//!
//! aetherd re-executes itself as `aetherd sandbox-exec` for each agent.
//! This small single-threaded process builds the sandbox and then becomes
//! the agent, so none of this delicate work happens inside the
//! multi-threaded daemon.
//!
//! Layers, outermost first:
//!   cgroup        memory, CPU and process-count limits; whole-group kill
//!   namespaces    own mount, PID, network, IPC and hostname view
//!   filesystem    a private root: system directories read-only, plus the
//!                 agent's own `/work` and `/tmp`; nothing else exists
//!   network       loopback only; the egress proxy is the single way out
//!   identity      a dedicated unprivileged user, no capabilities,
//!                 no way to gain privileges
//!   landlock      kernel-enforced path rules, independent of the mounts
//!   seccomp       system calls that could widen the sandbox are refused
//!
//! Two file descriptors are inherited from aetherd and named on the
//! command line (`aetherd sandbox-exec <status> <control>`):
//!   status   a pipe. An error message is written here if setup fails; a
//!            clean close means the agent program was started.
//!   control  a socket, used once to hand the proxy listener to aetherd.

use std::collections::BTreeMap;
use std::ffi::CString;
use std::fs;
use std::io::{IoSlice, Write};
use std::net::{Ipv4Addr, TcpListener};
use std::os::fd::{AsRawFd, BorrowedFd, FromRawFd, OwnedFd};
use std::os::unix::fs::symlink;
use std::path::Path;

use landlock::{
    path_beneath_rules, Access, AccessFs, Ruleset, RulesetAttr, RulesetCreatedAttr, RulesetStatus,
    ABI,
};
use nix::mount::{mount, umount2, MntFlags, MsFlags};
use nix::sched::{unshare, CloneFlags};
use nix::sys::socket::{sendmsg, ControlMessage, MsgFlags};
use nix::sys::wait::{waitpid, WaitStatus};
use nix::unistd::{
    chdir, execve, fork, pivot_root, setgroups, sethostname, setresgid, setresuid, ForkResult, Gid,
    Uid,
};
use seccompiler::{
    apply_filter, BpfProgram, SeccompAction, SeccompCmpArgLen, SeccompCmpOp, SeccompCondition,
    SeccompFilter, SeccompRule,
};
use serde::{Deserialize, Serialize};

pub const CONFIG_ENV: &str = "AETHER_SANDBOX";

#[derive(Serialize, Deserialize)]
pub struct Config {
    pub name: String,
    pub exec: Vec<String>,
    pub env: BTreeMap<String, String>,
    pub uid: u32,
    /// Empty directory on the host to build the private root on.
    pub root_dir: String,
    /// The agent's persistent directory, mounted at `/work`.
    pub work_dir: String,
    /// The agent's `cgroup.procs` file.
    pub cgroup_procs: String,
    pub tmp_mb: u64,
    pub proxy_port: u16,
}

type Result<T> = std::result::Result<T, String>;

trait Context<T> {
    fn ctx(self, what: &str) -> Result<T>;
}

impl<T, E: std::fmt::Display> Context<T> for std::result::Result<T, E> {
    fn ctx(self, what: &str) -> Result<T> {
        self.map_err(|e| format!("{what}: {e}"))
    }
}

/// Entry point of `aetherd sandbox-exec`. Never returns.
pub fn main(status_fd: i32, control_fd: i32) -> ! {
    // SAFETY: aetherd passes these two descriptors open; nothing else in
    // this process owns them.
    let mut status = unsafe { fs::File::from_raw_fd(status_fd) };
    let control = unsafe { OwnedFd::from_raw_fd(control_fd) };
    // The status pipe must close when the agent program is exec'd; that
    // close is how aetherd learns the launch succeeded.
    // SAFETY: fcntl on a descriptor this process owns.
    unsafe { libc::fcntl(status_fd, libc::F_SETFD, libc::FD_CLOEXEC) };

    let mut fail = |error: String| -> ! {
        let _ = status.write_all(error.as_bytes());
        std::process::exit(127)
    };
    let config = match prepare(control) {
        Ok(config) => config,
        Err(e) => fail(e),
    };
    // The PID namespace applies to children: the first child is its PID 1.
    // SAFETY: this process is single-threaded.
    match unsafe { fork() } {
        Err(e) => fail(format!("fork: {e}")),
        Ok(ForkResult::Child) => match become_agent(&config) {
            Err(e) => fail(e),
            Ok(never) => match never {},
        },
        Ok(ForkResult::Parent { child }) => {
            // Drop our copy so the pipe closes when the agent starts.
            drop(status);
            // A stop request signals every process in the agent's cgroup,
            // this one included. Only the agent should act on it; this
            // process stays to report the agent's exit status.
            // SAFETY: changing a signal disposition to "ignore" is safe.
            unsafe { libc::signal(libc::SIGTERM, libc::SIG_IGN) };
            loop {
                match waitpid(child, None) {
                    Ok(WaitStatus::Exited(_, code)) => std::process::exit(code),
                    Ok(WaitStatus::Signaled(_, signal, _)) => {
                        std::process::exit(128 + signal as i32)
                    }
                    Ok(_) | Err(nix::errno::Errno::EINTR) => {}
                    Err(_) => std::process::exit(127),
                }
            }
        }
    }
}

/// Runs in the launcher: join the cgroup, create the namespaces, and hand
/// the proxy listener to aetherd.
fn prepare(control: OwnedFd) -> Result<Config> {
    let config: Config =
        serde_json::from_str(&std::env::var(CONFIG_ENV).ctx("read config")?).ctx("parse config")?;

    // Join the cgroup first so that everything after it is accounted and
    // limited, including the setup below.
    fs::write(&config.cgroup_procs, "0").ctx("join cgroup")?;

    unshare(
        CloneFlags::CLONE_NEWNS
            | CloneFlags::CLONE_NEWPID
            | CloneFlags::CLONE_NEWNET
            | CloneFlags::CLONE_NEWIPC
            | CloneFlags::CLONE_NEWUTS
            | CloneFlags::CLONE_NEWCGROUP,
    )
    .ctx("create namespaces")?;

    // The new network namespace has only a loopback interface. Create the
    // proxy's listening socket inside it and pass it out to aetherd.
    loopback_up().ctx("bring up loopback")?;
    let listener =
        TcpListener::bind((Ipv4Addr::LOCALHOST, config.proxy_port)).ctx("bind proxy port")?;
    let fds = [listener.as_raw_fd()];
    sendmsg::<()>(
        control.as_raw_fd(),
        &[IoSlice::new(b"L")],
        &[ControlMessage::ScmRights(&fds)],
        MsgFlags::empty(),
        None,
    )
    .ctx("hand over proxy socket")?;
    Ok(config)
}

/// Runs as PID 1 of the new PID namespace. Only returns on error.
fn become_agent(config: &Config) -> Result<std::convert::Infallible> {
    build_root(config)?;
    sethostname(&config.name).ctx("set hostname")?;
    drop_privileges(config.uid)?;
    restrict_paths()?;
    restrict_syscalls()?;

    let program = CString::new(config.exec[0].as_str()).ctx("program path")?;
    let args: Vec<CString> = config
        .exec
        .iter()
        .map(|a| CString::new(a.as_str()))
        .collect::<std::result::Result<_, _>>()
        .ctx("arguments")?;
    let env: Vec<CString> = config
        .env
        .iter()
        .map(|(k, v)| CString::new(format!("{k}={v}")))
        .collect::<std::result::Result<_, _>>()
        .ctx("environment")?;
    chdir("/work").ctx("enter /work")?;
    Err(format!("exec {}: {}", config.exec[0], execve(&program, &args, &env).unwrap_err()))
}

fn loopback_up() -> std::io::Result<()> {
    let socket = std::net::UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0))?;
    // SAFETY: an all-zero ifreq is valid; the name is NUL-terminated because
    // only the first two bytes are written.
    unsafe {
        let mut request: libc::ifreq = std::mem::zeroed();
        request.ifr_name[0] = b'l' as libc::c_char;
        request.ifr_name[1] = b'o' as libc::c_char;
        if libc::ioctl(socket.as_raw_fd(), libc::SIOCGIFFLAGS as _, &mut request) < 0 {
            return Err(std::io::Error::last_os_error());
        }
        request.ifr_ifru.ifru_flags |= libc::IFF_UP as libc::c_short;
        if libc::ioctl(socket.as_raw_fd(), libc::SIOCSIFFLAGS as _, &request) < 0 {
            return Err(std::io::Error::last_os_error());
        }
    }
    Ok(())
}

/// Build the agent's root filesystem and switch to it.
fn build_root(config: &Config) -> Result<()> {
    let none = None::<&str>;
    let root = Path::new(&config.root_dir);
    let locked = MsFlags::MS_NOSUID | MsFlags::MS_NODEV;

    // Keep every mount below private to this namespace.
    mount(none, "/", none, MsFlags::MS_REC | MsFlags::MS_PRIVATE, none)
        .ctx("make mounts private")?;
    mount(Some("tmpfs"), root, Some("tmpfs"), locked, Some("size=64k,mode=0755"))
        .ctx("mount root")?;

    for dir in ["usr", "etc", "proc", "dev", "tmp", "work", "run", ".host"] {
        fs::create_dir(root.join(dir)).ctx("create root directories")?;
    }
    // The system is usr-merged: /bin, /lib and friends are links into /usr.
    for link in ["bin", "sbin", "lib", "lib64"] {
        if Path::new("/usr").join(link).exists() {
            symlink(format!("usr/{link}"), root.join(link)).ctx("link system directories")?;
        }
    }

    let read_only = MsFlags::MS_BIND | MsFlags::MS_REMOUNT | MsFlags::MS_RDONLY | locked;
    for dir in ["usr", "etc"] {
        let target = root.join(dir);
        mount(
            Some(Path::new("/").join(dir).as_path()),
            &target,
            none,
            MsFlags::MS_BIND | MsFlags::MS_REC,
            none,
        )
        .ctx("bind system directory")?;
        mount(none, &target, none, read_only, none).ctx("make system directory read-only")?;
    }

    mount(Some(Path::new(&config.work_dir)), &root.join("work"), none, MsFlags::MS_BIND, none)
        .ctx("bind /work")?;
    mount(none, &root.join("work"), none, MsFlags::MS_BIND | MsFlags::MS_REMOUNT | locked, none)
        .ctx("lock /work")?;

    let tmp = format!("size={}m,mode=1777", config.tmp_mb);
    mount(Some("tmpfs"), &root.join("tmp"), Some("tmpfs"), locked, Some(tmp.as_str()))
        .ctx("mount /tmp")?;

    // A fresh /proc shows only this PID namespace.
    mount(Some("proc"), &root.join("proc"), Some("proc"), locked | MsFlags::MS_NOEXEC, none)
        .ctx("mount /proc")?;

    // A minimal /dev: just the harmless character devices.
    let dev = root.join("dev");
    mount(Some("tmpfs"), &dev, Some("tmpfs"), MsFlags::MS_NOSUID, Some("size=64k,mode=0755"))
        .ctx("mount /dev")?;
    for device in ["null", "zero", "full", "random", "urandom", "tty"] {
        let target = dev.join(device);
        fs::write(&target, "").ctx("create device node")?;
        mount(
            Some(Path::new("/dev").join(device).as_path()),
            &target,
            none,
            MsFlags::MS_BIND,
            none,
        )
        .ctx("bind device")?;
    }
    symlink("/proc/self/fd", dev.join("fd")).ctx("link /dev/fd")?;
    for (i, name) in ["stdin", "stdout", "stderr"].iter().enumerate() {
        symlink(format!("/proc/self/fd/{i}"), dev.join(name)).ctx("link standard streams")?;
    }

    // Swap roots, then detach the old one so the host tree is unreachable.
    pivot_root(root, &root.join(".host")).ctx("switch root")?;
    chdir("/").ctx("enter new root")?;
    umount2("/.host", MntFlags::MNT_DETACH).ctx("detach host root")?;
    fs::remove_dir("/.host").ctx("remove host mount point")?;
    mount(none, "/", none, MsFlags::MS_REMOUNT | MsFlags::MS_RDONLY | locked, none)
        .ctx("make root read-only")?;
    Ok(())
}

/// Become the agent's unprivileged user for good.
fn drop_privileges(uid: u32) -> Result<()> {
    let (user, group) = (Uid::from_raw(uid), Gid::from_raw(uid));
    setgroups(&[]).ctx("clear groups")?;
    setresgid(group, group, group).ctx("set group")?;
    // Leaving uid 0 clears every capability set.
    setresuid(user, user, user).ctx("set user")?;
    // No setuid binary or file capability can give privileges back.
    // SAFETY: prctl with these arguments has no memory-safety requirements.
    if unsafe { libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) } != 0 {
        return Err(format!("no_new_privs: {}", std::io::Error::last_os_error()));
    }
    if Uid::effective().is_root() || setresuid(Uid::from_raw(0), user, user).is_ok() {
        return Err("privileges were not dropped".into());
    }
    Ok(())
}

/// Landlock: read and execute under the system directories, full access
/// only under `/work`, `/tmp` and `/dev`. Enforced by the kernel on every
/// path lookup, whatever the mount table looks like.
fn restrict_paths() -> Result<()> {
    let abi = ABI::V3;
    let status = Ruleset::default()
        .handle_access(AccessFs::from_all(abi))
        .ctx("landlock: declare access")?
        .create()
        .ctx("landlock: create ruleset")?
        .add_rules(path_beneath_rules(["/usr", "/etc", "/proc"], AccessFs::from_read(abi)))
        .ctx("landlock: read-only rules")?
        .add_rules(path_beneath_rules(["/work", "/tmp", "/dev"], AccessFs::from_all(abi)))
        .ctx("landlock: read-write rules")?
        .restrict_self()
        .ctx("landlock: enforce")?;
    if status.ruleset == RulesetStatus::NotEnforced {
        return Err("landlock is not available in this kernel".into());
    }
    Ok(())
}

/// Refuse system calls that could loosen the sandbox or reach into the
/// kernel: mounting, namespace changes, tracing, kernel modules, keyrings,
/// BPF and similar. Most already fail for an unprivileged user; refusing
/// them outright also removes that kernel code from the agent's reach.
fn restrict_syscalls() -> Result<()> {
    let arch =
        std::env::consts::ARCH.try_into().map_err(|_| "seccomp: unsupported architecture")?;
    // Only x86_64 has extra entries to add below.
    #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
    let mut denied: Vec<i64> = vec![
        libc::SYS_mount,
        libc::SYS_umount2,
        libc::SYS_pivot_root,
        libc::SYS_chroot,
        libc::SYS_unshare,
        libc::SYS_setns,
        libc::SYS_ptrace,
        libc::SYS_process_vm_readv,
        libc::SYS_process_vm_writev,
        libc::SYS_kexec_load,
        libc::SYS_init_module,
        libc::SYS_finit_module,
        libc::SYS_delete_module,
        libc::SYS_reboot,
        libc::SYS_swapon,
        libc::SYS_swapoff,
        libc::SYS_bpf,
        libc::SYS_perf_event_open,
        libc::SYS_keyctl,
        libc::SYS_add_key,
        libc::SYS_request_key,
        libc::SYS_open_by_handle_at,
        libc::SYS_userfaultfd,
        libc::SYS_settimeofday,
        libc::SYS_clock_settime,
        libc::SYS_acct,
        libc::SYS_quotactl,
        libc::SYS_io_uring_setup,
        libc::SYS_fsopen,
        libc::SYS_fsmount,
        libc::SYS_move_mount,
        libc::SYS_open_tree,
        libc::SYS_mount_setattr,
    ];
    #[cfg(target_arch = "x86_64")]
    denied.extend([libc::SYS_iopl, libc::SYS_ioperm]);

    let mut rules: BTreeMap<i64, Vec<SeccompRule>> =
        denied.into_iter().map(|nr| (nr, Vec::new())).collect();

    // clone() may create threads and processes but not namespaces: a new
    // user namespace would hand the agent capabilities inside it.
    let namespace_flags = [
        libc::CLONE_NEWUSER,
        libc::CLONE_NEWNS,
        libc::CLONE_NEWPID,
        libc::CLONE_NEWNET,
        libc::CLONE_NEWIPC,
        libc::CLONE_NEWUTS,
        libc::CLONE_NEWCGROUP,
    ];
    let clone_rules = namespace_flags
        .iter()
        .map(|flag| {
            let flag = *flag as u64;
            let condition = SeccompCondition::new(
                0,
                SeccompCmpArgLen::Qword,
                SeccompCmpOp::MaskedEq(flag),
                flag,
            )
            .map_err(|e| format!("seccomp: {e}"))?;
            SeccompRule::new(vec![condition]).map_err(|e| format!("seccomp: {e}"))
        })
        .collect::<Result<Vec<_>>>()?;
    rules.insert(libc::SYS_clone, clone_rules);

    let install = |rules, errno: i32| -> Result<()> {
        let filter = SeccompFilter::new(
            rules,
            SeccompAction::Allow,
            SeccompAction::Errno(errno as u32),
            arch,
        )
        .map_err(|e| format!("seccomp: {e}"))?;
        let program: BpfProgram = filter.try_into().map_err(|e| format!("seccomp: {e}"))?;
        apply_filter(&program).map_err(|e| format!("seccomp: {e}"))
    };
    install(rules, libc::EPERM)?;
    // clone3() takes its flags in a struct the filter cannot inspect.
    // Reporting it as unimplemented makes C libraries fall back to clone().
    install(BTreeMap::from([(libc::SYS_clone3, Vec::new())]), libc::ENOSYS)
}

/// Receive the proxy listener the launcher sends over the control socket.
pub fn receive_listener(control: BorrowedFd<'_>) -> std::io::Result<OwnedFd> {
    use nix::sys::socket::{recvmsg, ControlMessageOwned};
    use std::io::IoSliceMut;

    let mut byte = [0u8; 1];
    let mut iov = [IoSliceMut::new(&mut byte)];
    let mut space = nix::cmsg_space!([std::os::fd::RawFd; 1]);
    let message =
        recvmsg::<()>(control.as_raw_fd(), &mut iov, Some(&mut space), MsgFlags::MSG_CMSG_CLOEXEC)?;
    for cmsg in message.cmsgs()? {
        if let ControlMessageOwned::ScmRights(fds) = cmsg {
            if let Some(fd) = fds.first() {
                // SAFETY: the kernel just installed this descriptor for us.
                return Ok(unsafe { OwnedFd::from_raw_fd(*fd) });
            }
        }
    }
    Err(std::io::Error::other("launcher exited before handing over the proxy socket"))
}
