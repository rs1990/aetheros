//! VFS bridge: presents the vector store as a path-addressed filesystem.
//!
//! A trie maps path components to `VectorId`s. `open` returns the payload
//! of the bound vector, `readdir` lists a directory, and `semantic_open`
//! addresses data by meaning instead of location.
//!
//! Paths are absolute, `/`-separated, with no empty, `.` or `..` components.

use std::collections::HashMap;

use crate::vector::{SemanticNamespace, VectorError, VectorId, VectorStore};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VfsNodeKind {
    Directory,
    File,
}

#[derive(Clone, Debug)]
pub struct VfsNode {
    pub name: String,
    pub kind: VfsNodeKind,
    /// The bound vector; `None` for directories.
    pub vector_id: Option<VectorId>,
    pub ns: SemanticNamespace,
    children: HashMap<String, VfsNode>,
}

impl VfsNode {
    fn directory(name: &str, ns: SemanticNamespace) -> Self {
        Self {
            name: name.to_owned(),
            kind: VfsNodeKind::Directory,
            vector_id: None,
            ns,
            children: HashMap::new(),
        }
    }

    fn file(name: &str, ns: SemanticNamespace, id: VectorId) -> Self {
        Self {
            name: name.to_owned(),
            kind: VfsNodeKind::File,
            vector_id: Some(id),
            ns,
            children: HashMap::new(),
        }
    }

    pub fn get_child(&self, name: &str) -> Option<&VfsNode> {
        self.children.get(name)
    }

    pub fn list_children(&self) -> impl Iterator<Item = &VfsNode> {
        self.children.values()
    }
}

#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum VfsError {
    #[error("invalid path")]
    InvalidPath,
    #[error("path not found")]
    NotFound,
    #[error("path is a directory")]
    IsDirectory,
    #[error("path is not a directory")]
    NotDirectory,
    #[error("stale vector reference {0:?}")]
    StaleRef(VectorId),
    #[error(transparent)]
    Vector(#[from] VectorError),
}

/// Split an absolute path into components. `/` yields no components.
fn components(path: &str) -> Result<Vec<&str>, VfsError> {
    let rest = path.strip_prefix('/').ok_or(VfsError::InvalidPath)?;
    if rest.is_empty() {
        return Ok(Vec::new());
    }
    let parts: Vec<&str> = rest.split('/').collect();
    if parts.iter().any(|c| c.is_empty() || *c == "." || *c == "..") {
        return Err(VfsError::InvalidPath);
    }
    Ok(parts)
}

pub struct VfsBridge {
    root: VfsNode,
}

impl Default for VfsBridge {
    fn default() -> Self {
        Self::new()
    }
}

impl VfsBridge {
    pub fn new() -> Self {
        Self { root: VfsNode::directory("/", SemanticNamespace::SYSTEM) }
    }

    /// Bind a file path to a vector, creating intermediate directories.
    ///
    /// Rebinding an existing file replaces its vector and returns the old id.
    /// Fails without changing anything if a parent component is a file or the
    /// target is a directory.
    pub fn bind(
        &mut self,
        path: &str,
        id: VectorId,
        ns: SemanticNamespace,
    ) -> Result<Option<VectorId>, VfsError> {
        let parts = components(path)?;
        let (leaf, dirs) = parts.split_last().ok_or(VfsError::IsDirectory)?;

        // Validate the whole path first so a failed bind leaves no partial directories.
        let mut probe = Some(&self.root);
        for dir in dirs {
            probe = probe.and_then(|n| n.get_child(dir));
            if probe.is_some_and(|n| n.kind != VfsNodeKind::Directory) {
                return Err(VfsError::NotDirectory);
            }
        }
        if probe.and_then(|n| n.get_child(leaf)).is_some_and(|n| n.kind == VfsNodeKind::Directory) {
            return Err(VfsError::IsDirectory);
        }

        let mut node = &mut self.root;
        for dir in dirs {
            node = node
                .children
                .entry((*dir).to_owned())
                .or_insert_with(|| VfsNode::directory(dir, ns));
        }
        let old = node.children.insert((*leaf).to_owned(), VfsNode::file(leaf, ns, id));
        Ok(old.and_then(|n| n.vector_id))
    }

    /// Remove a file binding and return the vector it pointed to.
    /// Directories left empty by the removal are pruned.
    pub fn unbind(&mut self, path: &str) -> Result<VectorId, VfsError> {
        let parts = components(path)?;
        if parts.is_empty() {
            return Err(VfsError::IsDirectory);
        }
        Self::unbind_in(&mut self.root, &parts)
    }

    fn unbind_in(node: &mut VfsNode, parts: &[&str]) -> Result<VectorId, VfsError> {
        let (name, rest) = (parts[0], &parts[1..]);
        let child = node.children.get_mut(name).ok_or(VfsError::NotFound)?;
        if rest.is_empty() {
            return match child.kind {
                VfsNodeKind::Directory => Err(VfsError::IsDirectory),
                VfsNodeKind::File => {
                    let removed = node.children.remove(name).expect("child exists");
                    removed.vector_id.ok_or(VfsError::NotFound)
                }
            };
        }
        if child.kind != VfsNodeKind::Directory {
            return Err(VfsError::NotDirectory);
        }
        let id = Self::unbind_in(child, rest)?;
        if child.children.is_empty() {
            node.children.remove(name);
        }
        Ok(id)
    }

    pub fn resolve(&self, path: &str) -> Result<&VfsNode, VfsError> {
        let mut node = &self.root;
        for component in components(path)? {
            if node.kind != VfsNodeKind::Directory {
                return Err(VfsError::NotDirectory);
            }
            node = node.get_child(component).ok_or(VfsError::NotFound)?;
        }
        Ok(node)
    }

    /// Return the payload bytes of the file at `path`.
    pub fn open<'a>(
        &self,
        path: &str,
        store: &'a VectorStore,
    ) -> Result<Option<&'a [u8]>, VfsError> {
        let node = self.resolve(path)?;
        let id = node.vector_id.ok_or(VfsError::IsDirectory)?;
        let vec = store.get(id).ok_or(VfsError::StaleRef(id))?;
        Ok(vec.payload.as_deref())
    }

    pub fn readdir(&self, path: &str) -> Result<Vec<&VfsNode>, VfsError> {
        let node = self.resolve(path)?;
        if node.kind != VfsNodeKind::Directory {
            return Err(VfsError::NotDirectory);
        }
        Ok(node.list_children().collect())
    }

    /// The k vectors nearest to a query embedding, exposed as virtual
    /// entries named `/semantic/<rank>`.
    pub fn semantic_open(
        &self,
        ns: SemanticNamespace,
        query: &[f32],
        k: usize,
        store: &VectorStore,
    ) -> Result<Vec<(String, VectorId, f32)>, VfsError> {
        Ok(store
            .query(ns, query, k)?
            .into_iter()
            .enumerate()
            .map(|(rank, (id, score))| (format!("/semantic/{rank}"), id, score))
            .collect())
    }

    /// Store a new file and bind it at `path`. If the path already held a
    /// file, its old vector is removed from the store.
    pub fn write(
        &mut self,
        path: &str,
        ns: SemanticNamespace,
        embedding: Vec<f32>,
        payload: Vec<u8>,
        meta: HashMap<String, String>,
        store: &mut VectorStore,
    ) -> Result<VectorId, VfsError> {
        let id = store.insert(ns, embedding, Some(payload), meta)?;
        match self.bind(path, id, ns) {
            Ok(old) => {
                if let Some(old) = old {
                    store.remove(old);
                }
                Ok(id)
            }
            Err(e) => {
                store.remove(id);
                Err(e)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NS: SemanticNamespace = SemanticNamespace::USER;

    fn names(vfs: &VfsBridge, path: &str) -> Vec<String> {
        let mut v: Vec<String> =
            vfs.readdir(path).unwrap().iter().map(|n| n.name.clone()).collect();
        v.sort();
        v
    }

    #[test]
    fn bind_resolve_readdir() {
        let mut vfs = VfsBridge::new();
        assert_eq!(vfs.bind("/a/b/file", VectorId(1), NS), Ok(None));
        vfs.bind("/a/other", VectorId(2), NS).unwrap();
        assert_eq!(vfs.resolve("/a/b/file").unwrap().vector_id, Some(VectorId(1)));
        assert_eq!(vfs.resolve("/a").unwrap().kind, VfsNodeKind::Directory);
        assert_eq!(names(&vfs, "/a"), ["b", "other"]);
        assert_eq!(names(&vfs, "/"), ["a"]);
        assert_eq!(vfs.readdir("/a/other").unwrap_err(), VfsError::NotDirectory);
        assert_eq!(vfs.resolve("/missing").unwrap_err(), VfsError::NotFound);
    }

    #[test]
    fn invalid_paths_are_rejected() {
        let mut vfs = VfsBridge::new();
        for bad in ["", "relative", "/a//b", "/a/", "/a/../b", "/./a"] {
            assert_eq!(vfs.bind(bad, VectorId(1), NS), Err(VfsError::InvalidPath), "{bad:?}");
        }
        assert_eq!(vfs.bind("/", VectorId(1), NS), Err(VfsError::IsDirectory));
        assert!(names(&vfs, "/").is_empty());
    }

    #[test]
    fn bind_respects_node_kinds_and_leaves_no_debris() {
        let mut vfs = VfsBridge::new();
        vfs.bind("/mnt/disk", VectorId(1), NS).unwrap();
        // A file cannot gain children.
        assert_eq!(vfs.bind("/mnt/disk/x/index", VectorId(2), NS), Err(VfsError::NotDirectory));
        // A directory cannot be replaced by a file.
        assert_eq!(vfs.bind("/mnt", VectorId(3), NS), Err(VfsError::IsDirectory));
        assert_eq!(names(&vfs, "/mnt"), ["disk"]);
        // A failed bind under a new prefix creates nothing.
        vfs.bind("/f", VectorId(4), NS).unwrap();
        assert_eq!(vfs.bind("/f/new/deep", VectorId(5), NS), Err(VfsError::NotDirectory));
        assert_eq!(names(&vfs, "/"), ["f", "mnt"]);
    }

    #[test]
    fn rebind_returns_previous_vector() {
        let mut vfs = VfsBridge::new();
        vfs.bind("/f", VectorId(1), NS).unwrap();
        assert_eq!(vfs.bind("/f", VectorId(2), NS), Ok(Some(VectorId(1))));
        assert_eq!(vfs.resolve("/f").unwrap().vector_id, Some(VectorId(2)));
    }

    #[test]
    fn unbind_prunes_empty_directories_only() {
        let mut vfs = VfsBridge::new();
        vfs.bind("/a/b/c", VectorId(1), NS).unwrap();
        vfs.bind("/a/keep", VectorId(2), NS).unwrap();
        assert_eq!(vfs.unbind("/a/b"), Err(VfsError::IsDirectory));
        assert_eq!(vfs.unbind("/a/b/c"), Ok(VectorId(1)));
        assert_eq!(names(&vfs, "/a"), ["keep"]);
        assert_eq!(vfs.unbind("/a/b/c"), Err(VfsError::NotFound));
        assert_eq!(vfs.unbind("/a/keep/x"), Err(VfsError::NotDirectory));
        assert_eq!(vfs.unbind("/a/keep"), Ok(VectorId(2)));
        assert!(names(&vfs, "/").is_empty());
        assert_eq!(vfs.unbind("/"), Err(VfsError::IsDirectory));
    }

    #[test]
    fn write_open_and_overwrite() {
        let mut vfs = VfsBridge::new();
        let mut store = VectorStore::new(2);
        let first = vfs
            .write("/doc", NS, vec![1.0, 0.0], b"v1".to_vec(), HashMap::new(), &mut store)
            .unwrap();
        assert_eq!(vfs.open("/doc", &store).unwrap(), Some(&b"v1"[..]));
        let second = vfs
            .write("/doc", NS, vec![0.0, 1.0], b"v2".to_vec(), HashMap::new(), &mut store)
            .unwrap();
        assert_ne!(first, second);
        assert_eq!(vfs.open("/doc", &store).unwrap(), Some(&b"v2"[..]));
        assert_eq!(store.len(), 1, "overwritten vector must not leak");
        assert_eq!(vfs.open("/", &store).unwrap_err(), VfsError::IsDirectory);
    }

    #[test]
    fn failed_write_leaves_store_untouched() {
        let mut vfs = VfsBridge::new();
        let mut store = VectorStore::new(2);
        let err =
            vfs.write("bad", NS, vec![1.0, 0.0], vec![], HashMap::new(), &mut store).unwrap_err();
        assert_eq!(err, VfsError::InvalidPath);
        let err = vfs.write("/x", NS, vec![1.0], vec![], HashMap::new(), &mut store).unwrap_err();
        assert!(matches!(err, VfsError::Vector(VectorError::DimensionMismatch { .. })));
        assert!(store.is_empty());
        assert!(vfs.readdir("/").unwrap().is_empty());
    }

    #[test]
    fn stale_reference_is_reported() {
        let mut vfs = VfsBridge::new();
        let mut store = VectorStore::new(2);
        let id = vfs.write("/f", NS, vec![1.0, 0.0], vec![], HashMap::new(), &mut store).unwrap();
        store.remove(id);
        assert_eq!(vfs.open("/f", &store).unwrap_err(), VfsError::StaleRef(id));
    }

    #[test]
    fn semantic_open_ranks_results() {
        let vfs = VfsBridge::new();
        let mut store = VectorStore::new(2);
        let a = store.insert(NS, vec![1.0, 0.0], None, HashMap::new()).unwrap();
        store.insert(NS, vec![0.0, 1.0], None, HashMap::new()).unwrap();
        let hits = vfs.semantic_open(NS, &[1.0, 0.0], 1, &store).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!((hits[0].0.as_str(), hits[0].1), ("/semantic/0", a));
    }
}
