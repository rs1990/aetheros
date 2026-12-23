//! Semantic vector store: the core of the USDF.
//!
//! Data is stored as fixed-dimension f32 embeddings with an optional payload
//! and string metadata. Each vector lives in a `SemanticNamespace`.
//!
//! Search is a brute-force cosine scan, which is adequate up to roughly 100k
//! entries. An approximate index can replace it behind `VectorStore::query`.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct VectorId(pub u64);

/// Logical partition of the store.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SemanticNamespace(pub u32);

impl SemanticNamespace {
    pub const SYSTEM: Self = Self(0);
    pub const USER: Self = Self(1);
    pub const CLUSTER: Self = Self(2);
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SemanticVector {
    pub id: VectorId,
    pub ns: SemanticNamespace,
    pub embedding: Vec<f32>,
    /// Raw bytes of the associated data, if stored inline.
    pub payload: Option<Vec<u8>>,
    /// Arbitrary metadata (MIME type, origin path, timestamp, ...).
    pub meta: HashMap<String, String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum VectorError {
    #[error("embedding has {got} dimensions, store expects {expected}")]
    DimensionMismatch { expected: usize, got: usize },
    #[error("embedding contains a non-finite value")]
    NonFinite,
}

fn norm(v: &[f32]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

pub struct VectorStore {
    entries: HashMap<VectorId, SemanticVector>,
    next_id: u64,
    dim: usize,
}

impl VectorStore {
    pub fn new(dim: usize) -> Self {
        Self { entries: HashMap::new(), next_id: 1, dim }
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    fn check(&self, embedding: &[f32]) -> Result<(), VectorError> {
        if embedding.len() != self.dim {
            return Err(VectorError::DimensionMismatch {
                expected: self.dim,
                got: embedding.len(),
            });
        }
        if embedding.iter().any(|x| !x.is_finite()) {
            return Err(VectorError::NonFinite);
        }
        Ok(())
    }

    /// Insert a new vector and return its id.
    pub fn insert(
        &mut self,
        ns: SemanticNamespace,
        embedding: Vec<f32>,
        payload: Option<Vec<u8>>,
        meta: HashMap<String, String>,
    ) -> Result<VectorId, VectorError> {
        self.check(&embedding)?;
        let id = VectorId(self.next_id);
        self.next_id += 1;
        self.entries.insert(id, SemanticVector { id, ns, embedding, payload, meta });
        Ok(id)
    }

    pub fn get(&self, id: VectorId) -> Option<&SemanticVector> {
        self.entries.get(&id)
    }

    pub fn remove(&mut self, id: VectorId) -> Option<SemanticVector> {
        self.entries.remove(&id)
    }

    /// Up to `k` nearest vectors in `ns` by cosine similarity, best first.
    /// Equal scores are ordered by id so results are deterministic.
    pub fn query(
        &self,
        ns: SemanticNamespace,
        query: &[f32],
        k: usize,
    ) -> Result<Vec<(VectorId, f32)>, VectorError> {
        self.check(query)?;
        let query_norm = norm(query);
        let mut scores: Vec<(VectorId, f32)> = self
            .entries
            .values()
            .filter(|v| v.ns == ns)
            .map(|v| {
                let dot: f32 = v.embedding.iter().zip(query).map(|(a, b)| a * b).sum();
                let denom = norm(&v.embedding) * query_norm;
                (v.id, if denom == 0.0 { 0.0 } else { dot / denom })
            })
            .collect();
        scores.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        scores.truncate(k);
        Ok(scores)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NS: SemanticNamespace = SemanticNamespace::USER;

    fn put(store: &mut VectorStore, ns: SemanticNamespace, e: [f32; 2]) -> VectorId {
        store.insert(ns, e.to_vec(), None, HashMap::new()).unwrap()
    }

    #[test]
    fn query_ranks_by_cosine_similarity() {
        let mut s = VectorStore::new(2);
        let east = put(&mut s, NS, [1.0, 0.0]);
        let north = put(&mut s, NS, [0.0, 1.0]);
        let north_east = put(&mut s, NS, [5.0, 5.0]); // magnitude must not matter
        let hits = s.query(NS, &[1.0, 0.1], 3).unwrap();
        let ids: Vec<VectorId> = hits.iter().map(|h| h.0).collect();
        assert_eq!(ids, [east, north_east, north]);
        assert!(hits[0].1 > 0.99);
    }

    #[test]
    fn query_is_scoped_to_namespace_and_k() {
        let mut s = VectorStore::new(2);
        put(&mut s, SemanticNamespace::SYSTEM, [1.0, 0.0]);
        let user = put(&mut s, NS, [1.0, 0.0]);
        put(&mut s, NS, [0.0, 1.0]);
        assert_eq!(s.query(NS, &[1.0, 0.0], 1).unwrap(), [(user, 1.0)]);
        assert!(s.query(NS, &[1.0, 0.0], 0).unwrap().is_empty());
        assert!(s.query(SemanticNamespace::CLUSTER, &[1.0, 0.0], 5).unwrap().is_empty());
    }

    #[test]
    fn ties_are_ordered_by_id() {
        let mut s = VectorStore::new(2);
        let a = put(&mut s, NS, [1.0, 0.0]);
        let b = put(&mut s, NS, [2.0, 0.0]);
        let ids: Vec<VectorId> = s.query(NS, &[1.0, 0.0], 2).unwrap().iter().map(|h| h.0).collect();
        assert_eq!(ids, [a, b]);
    }

    #[test]
    fn bad_embeddings_are_errors_not_panics() {
        let mut s = VectorStore::new(2);
        assert_eq!(
            s.insert(NS, vec![1.0], None, HashMap::new()),
            Err(VectorError::DimensionMismatch { expected: 2, got: 1 })
        );
        assert_eq!(
            s.insert(NS, vec![f32::NAN, 0.0], None, HashMap::new()),
            Err(VectorError::NonFinite)
        );
        assert_eq!(
            s.query(NS, &[1.0, 0.0, 0.0], 1),
            Err(VectorError::DimensionMismatch { expected: 2, got: 3 })
        );
        assert!(s.is_empty());
    }

    #[test]
    fn zero_vector_scores_zero() {
        let mut s = VectorStore::new(2);
        let z = put(&mut s, NS, [0.0, 0.0]);
        assert_eq!(s.query(NS, &[1.0, 0.0], 1).unwrap(), [(z, 0.0)]);
    }

    #[test]
    fn remove_drops_entry_from_results() {
        let mut s = VectorStore::new(2);
        let id = put(&mut s, NS, [1.0, 0.0]);
        assert!(s.remove(id).is_some());
        assert!(s.remove(id).is_none());
        assert!(s.get(id).is_none());
        assert!(s.query(NS, &[1.0, 0.0], 1).unwrap().is_empty());
    }
}
