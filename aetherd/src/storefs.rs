//! The semantic store as a read-only file tree, mounted with FUSE.
//!
//!   /aether/fs/<namespace>/<path>
//!
//! Entries are read here with ordinary tools (`ls`, `cat`, `grep`); they
//! are written through the API (`aether store put`). Reads always show the
//! current content. An entry whose name is also a directory of other
//! entries (`a` beside `a/b`) appears as the directory only.
//!
//! The kernel's FUSE protocol is spoken directly: a read-only tree needs a
//! dozen request types and a small buffer, where the general-purpose
//! libraries keep megabytes resident for writes this view never accepts.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Write};
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use nix::mount::{mount, umount2, MntFlags, MsFlags};

use crate::store::Store;

/// Seconds the kernel may remember names and attributes.
const TTL_S: u64 = 1;
const ROOT: u64 = 1;
/// Requests are small (a header and a name); the kernel requires room for
/// at least 8 KiB.
const REQUEST_BYTES: usize = 16 * 1024;
/// Most bytes returned by one read.
const MAX_READ: u32 = 128 * 1024;

// Request types (include/uapi/linux/fuse.h).
const LOOKUP: u32 = 1;
const FORGET: u32 = 2;
const GETATTR: u32 = 3;
const OPEN: u32 = 14;
const READ: u32 = 15;
const STATFS: u32 = 17;
const RELEASE: u32 = 18;
const FLUSH: u32 = 25;
const INIT: u32 = 26;
const OPENDIR: u32 = 27;
const READDIR: u32 = 28;
const RELEASEDIR: u32 = 29;
const ACCESS: u32 = 34;
const INTERRUPT: u32 = 36;
const DESTROY: u32 = 38;
const BATCH_FORGET: u32 = 42;

const IN_HEADER: usize = 40;
/// Reads bypass the page cache, so a replaced entry is seen at once.
const FOPEN_DIRECT_IO: u32 = 1;

/// What an inode number stands for.
#[derive(Clone)]
enum Node {
    Root,
    /// A namespace (`path` empty) or a directory inside one.
    Dir {
        ns: String,
        path: String,
    },
    File {
        ns: String,
        path: String,
    },
}

struct Attr {
    ino: u64,
    size: u64,
    modified_ms: i64,
    directory: bool,
}

struct View {
    store: Arc<Store>,
    /// Inode numbers are handed out as names are looked up and kept for
    /// the life of the mount, so a name always has the same number.
    nodes: HashMap<u64, Node>,
    numbers: HashMap<String, u64>,
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    bytes.get(at..at + 4).map_or(0, |b| u32::from_ne_bytes([b[0], b[1], b[2], b[3]]))
}

fn u64_at(bytes: &[u8], at: usize) -> u64 {
    u64::from(u32_at(bytes, at)) | u64::from(u32_at(bytes, at + 4)) << 32
}

/// Values appended in the machine's byte order, as the kernel expects.
#[derive(Default)]
struct Out(Vec<u8>);

impl Out {
    fn u32(mut self, value: u32) -> Self {
        self.0.extend_from_slice(&value.to_ne_bytes());
        self
    }

    fn u64(mut self, value: u64) -> Self {
        self.0.extend_from_slice(&value.to_ne_bytes());
        self
    }

    /// `struct fuse_attr`.
    fn attr(self, attr: &Attr) -> Self {
        let seconds = (attr.modified_ms.max(0) / 1000) as u64;
        let nanos = (attr.modified_ms.max(0) % 1000) as u32 * 1_000_000;
        let mode = if attr.directory { libc::S_IFDIR | 0o555 } else { libc::S_IFREG | 0o444 };
        self.u64(attr.ino)
            .u64(attr.size)
            .u64(attr.size.div_ceil(512))
            .u64(seconds) // atime
            .u64(seconds) // mtime
            .u64(seconds) // ctime
            .u32(nanos)
            .u32(nanos)
            .u32(nanos)
            .u32(mode)
            .u32(if attr.directory { 2 } else { 1 }) // links
            .u32(0) // uid
            .u32(0) // gid
            .u32(0) // rdev
            .u32(4096) // block size
            .u32(0) // flags
    }
}

impl View {
    fn node(&self, ino: u64) -> Option<Node> {
        match ino {
            ROOT => Some(Node::Root),
            _ => self.nodes.get(&ino).cloned(),
        }
    }

    /// The inode number of a node, assigned on first use.
    fn number(&mut self, node: &Node) -> u64 {
        let key = match node {
            Node::Root => return ROOT,
            Node::Dir { ns, path } => format!("d{ns}/{path}"),
            Node::File { ns, path } => format!("f{ns}/{path}"),
        };
        if let Some(number) = self.numbers.get(&key) {
            return *number;
        }
        let number = self.nodes.len() as u64 + 2; // 1 is the root
        self.nodes.insert(number, node.clone());
        self.numbers.insert(key, number);
        number
    }

    /// What is in a directory node: name and node, in order.
    fn children(&self, node: &Node) -> Vec<(String, Node)> {
        match node {
            Node::Root => self
                .store
                .namespaces()
                .into_iter()
                .map(|ns| (ns.clone(), Node::Dir { ns, path: String::new() }))
                .collect(),
            Node::Dir { ns, path } => self
                .store
                .children(ns, path)
                .into_iter()
                .map(|(name, is_dir, ..)| {
                    let path =
                        if path.is_empty() { name.clone() } else { format!("{path}/{name}") };
                    let node = match is_dir {
                        true => Node::Dir { ns: ns.clone(), path },
                        false => Node::File { ns: ns.clone(), path },
                    };
                    (name, node)
                })
                .collect(),
            Node::File { .. } => Vec::new(),
        }
    }

    /// Attributes of a node, or `None` if it no longer exists.
    fn attr(&mut self, node: &Node) -> Option<Attr> {
        let (directory, size, modified_ms) = match node {
            Node::Root => (true, 0, 0),
            Node::Dir { .. } if self.children(node).is_empty() => return None,
            Node::Dir { .. } => (true, 0, 0),
            Node::File { ns, path } => {
                let (size, modified_ms) = self.store.stat(ns, path)?;
                (false, size, modified_ms)
            }
        };
        Some(Attr { ino: self.number(node), size, modified_ms, directory })
    }

    /// Answer one request: the reply's payload, or an error number. `None`
    /// is for requests that get no reply.
    fn answer(&mut self, kind: u32, ino: u64, body: &[u8]) -> Option<Result<Vec<u8>, i32>> {
        let missing = Err(libc::ENOENT);
        Some(match kind {
            INIT => {
                let (major, minor) = (u32_at(body, 0), u32_at(body, 4));
                if major != 7 || minor < 23 {
                    return Some(Err(libc::EPROTO));
                }
                // `struct fuse_init_out`, 64 bytes from protocol 7.23 on.
                let out = Out::default()
                    .u32(7)
                    .u32(minor.min(31))
                    .u32(u32_at(body, 8)) // read-ahead: as the kernel proposes
                    .u32(0) // no optional features
                    .u32(16 | 12 << 16) // max background requests, congestion threshold
                    .u32(4096) // max write: there are none
                    .u32(1) // time granularity, ns
                    .u64(0)
                    .u64(0)
                    .u64(0)
                    .u64(0)
                    .u32(0);
                Ok(out.0)
            }
            LOOKUP => {
                let name = body.split(|b| *b == 0).next().unwrap_or_default();
                let found = self.node(ino).zip(std::str::from_utf8(name).ok()).and_then(
                    |(parent, name)| {
                        self.children(&parent).into_iter().find(|(n, _)| n == name).map(|c| c.1)
                    },
                );
                match found.and_then(|node| self.attr(&node)) {
                    // `struct fuse_entry_out`.
                    Some(attr) => Ok(Out::default()
                        .u64(attr.ino)
                        .u64(0) // generation
                        .u64(TTL_S)
                        .u64(TTL_S)
                        .u32(0)
                        .u32(0)
                        .attr(&attr)
                        .0),
                    None => missing,
                }
            }
            GETATTR => match self.node(ino).and_then(|node| self.attr(&node)) {
                // `struct fuse_attr_out`.
                Some(attr) => Ok(Out::default().u64(TTL_S).u32(0).u32(0).attr(&attr).0),
                None => missing,
            },
            OPEN | OPENDIR => match (self.node(ino), kind) {
                (Some(Node::File { ns, path }), OPEN) => {
                    if u32_at(body, 0) as i32 & libc::O_ACCMODE != libc::O_RDONLY {
                        return Some(Err(libc::EROFS));
                    }
                    self.store.touch(&ns, &path);
                    Ok(Out::default().u64(0).u32(FOPEN_DIRECT_IO).u32(0).0)
                }
                (Some(Node::File { .. }), _) => Err(libc::ENOTDIR),
                (Some(_), OPEN) => Err(libc::EISDIR),
                (Some(_), _) => Ok(Out::default().u64(0).u32(0).u32(0).0),
                (None, _) => missing,
            },
            READ => {
                // `struct fuse_read_in`: handle, offset, size.
                let (offset, size) = (u64_at(body, 8), u32_at(body, 16).min(MAX_READ));
                match self.node(ino) {
                    Some(Node::File { ns, path }) => {
                        self.store.read_at(&ns, &path, offset, size).ok_or(libc::ENOENT)
                    }
                    Some(_) => Err(libc::EISDIR),
                    None => missing,
                }
            }
            READDIR => {
                let (offset, room) = (u64_at(body, 8) as usize, u32_at(body, 16) as usize);
                let Some(node) = self.node(ino) else { return Some(missing) };
                if matches!(node, Node::File { .. }) {
                    return Some(Err(libc::ENOTDIR));
                }
                let mut entries = vec![(".".to_owned(), ino, true), ("..".to_owned(), ROOT, true)];
                for (name, child) in self.children(&node) {
                    let directory = !matches!(child, Node::File { .. });
                    entries.push((name, self.number(&child), directory));
                }
                let mut out = Out::default();
                for (i, (name, number, directory)) in entries.into_iter().enumerate().skip(offset) {
                    // `struct fuse_dirent`, padded to 8 bytes. The offset is
                    // where the next call resumes.
                    let size = (24 + name.len()).next_multiple_of(8);
                    if out.0.len() + size > room {
                        break;
                    }
                    let kind = if directory { libc::DT_DIR } else { libc::DT_REG };
                    out = out.u64(number).u64(i as u64 + 1).u32(name.len() as u32).u32(kind.into());
                    out.0.extend_from_slice(name.as_bytes());
                    out.0.resize(out.0.len().next_multiple_of(8), 0);
                }
                Ok(out.0)
            }
            // `struct fuse_kstatfs`: nothing to report.
            STATFS => Ok(vec![0; 80]),
            RELEASE | RELEASEDIR | FLUSH | ACCESS | DESTROY => Ok(Vec::new()),
            FORGET | BATCH_FORGET | INTERRUPT => return None,
            _ => Err(libc::ENOSYS),
        })
    }

    /// Serve requests until the tree is unmounted.
    fn serve(mut self, mut device: File) {
        let mut request = vec![0u8; REQUEST_BYTES];
        loop {
            let length = match device.read(&mut request) {
                Ok(length) if length >= IN_HEADER => length,
                Ok(_) => continue,
                // A request withdrawn before it was read, or a signal.
                Err(e)
                    if matches!(
                        e.raw_os_error(),
                        Some(libc::ENOENT | libc::EINTR | libc::EAGAIN)
                    ) =>
                {
                    continue
                }
                Err(_) => return, // ENODEV: unmounted
            };
            // `struct fuse_in_header`: length, type, request id, inode.
            let (kind, unique, ino) =
                (u32_at(&request, 4), u64_at(&request, 8), u64_at(&request, 16));
            let Some(result) = self.answer(kind, ino, &request[IN_HEADER..length]) else {
                continue;
            };
            let (error, payload) = match result {
                Ok(payload) => (0, payload),
                Err(errno) => (-errno, Vec::new()),
            };
            // `struct fuse_out_header`, then the payload, in one write.
            let mut reply =
                Out::default().u32(16 + payload.len() as u32).u32(error as u32).u64(unique).0;
            reply.extend_from_slice(&payload);
            let _ = device.write(&reply);
            if kind == DESTROY {
                return;
            }
        }
    }
}

/// The mounted tree; unmounted when dropped.
pub struct Mounted {
    at: PathBuf,
}

impl Drop for Mounted {
    fn drop(&mut self) {
        // Detached, so a file someone still holds open cannot delay
        // shutdown; the serving thread ends when the kernel lets go.
        let _ = umount2(&self.at, MntFlags::MNT_DETACH);
    }
}

/// Mount the store's file view at `at`, readable by root.
pub fn mount_view(store: Arc<Store>, at: &Path) -> std::io::Result<Mounted> {
    // A mount left behind by a control plane that did not stop cleanly
    // answers nothing; clear it before mounting anew.
    let _ = umount2(at, MntFlags::MNT_DETACH);
    let device = File::options().read(true).write(true).open("/dev/fuse")?;
    let options = format!("fd={},rootmode=40000,user_id=0,group_id=0", device.as_raw_fd());
    let flags = MsFlags::MS_RDONLY | MsFlags::MS_NOSUID | MsFlags::MS_NODEV | MsFlags::MS_NOEXEC;
    mount(Some("aether-store"), at, Some("fuse"), flags, Some(options.as_str()))?;
    let view = View { store, nodes: HashMap::new(), numbers: HashMap::new() };
    std::thread::Builder::new().name("store-view".into()).spawn(move || view.serve(device))?;
    Ok(Mounted { at: at.to_owned() })
}
