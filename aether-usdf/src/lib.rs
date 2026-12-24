//! aether-usdf: Unified Semantic Data Fabric.
//!
//!   chunk      splitting text into pieces to embed
//!   index      in-memory vector index used by the control plane's store
//!   vector     semantic embedding store (the data itself)
//!   vfs        path trie that maps filesystem paths to vector entries
//!   retention  access tracking and eviction scoring

#![forbid(unsafe_code)]

pub mod chunk;
pub mod index;
pub mod retention;
pub mod vector;
pub mod vfs;

pub use retention::{
    AccessRecord, AccessRegistry, FrequencyPolicy, IdleTimePolicy, MaxAgePolicy, RetentionPolicy,
    RetentionScorer, SizeWeightedPolicy,
};
pub use vector::{SemanticNamespace, SemanticVector, VectorError, VectorId, VectorStore};
pub use vfs::{VfsBridge, VfsError, VfsNode, VfsNodeKind};
