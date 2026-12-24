//! In-memory vector index: every vector is compared with the query.
//!
//! Vectors are stored normalised in one contiguous array, so a search is a
//! run of dot products. This is exact and fast enough to about a hundred
//! thousand vectors; an approximate index can replace it behind the same
//! interface when needed.

use std::collections::HashMap;

/// One search result: the best-matching piece of an entry.
#[derive(Clone, Debug, PartialEq)]
pub struct Hit {
    pub entry: i64,
    pub chunk: i64,
    /// Cosine similarity, -1 to 1.
    pub score: f32,
}

struct Row {
    chunk: i64,
    entry: i64,
    space: u32,
}

#[derive(Default)]
pub struct Index {
    dim: usize,
    rows: Vec<Row>,
    data: Vec<f32>,
    spaces: Vec<String>,
}

/// `vector` scaled to length 1, or `None` if it has no direction or a
/// value that is not a number.
fn normalised(vector: &[f32]) -> Option<Vec<f32>> {
    let length = vector.iter().map(|x| f64::from(*x) * f64::from(*x)).sum::<f64>().sqrt();
    if !length.is_finite() || length == 0.0 {
        return None;
    }
    Some(vector.iter().map(|x| (f64::from(*x) / length) as f32).collect())
}

impl Index {
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of vectors.
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Add the vector of one piece (`chunk`) of `entry`, which belongs to
    /// the namespace `space`. Returns false, adding nothing, if the vector
    /// is unusable or its size differs from those already present.
    pub fn insert(&mut self, chunk: i64, entry: i64, space: &str, vector: &[f32]) -> bool {
        let Some(unit) = normalised(vector) else {
            return false;
        };
        if self.rows.is_empty() {
            self.dim = unit.len();
        } else if unit.len() != self.dim {
            return false;
        }
        let space = match self.spaces.iter().position(|s| s == space) {
            Some(i) => i,
            None => {
                self.spaces.push(space.to_owned());
                self.spaces.len() - 1
            }
        } as u32;
        self.rows.push(Row { chunk, entry, space });
        self.data.extend_from_slice(&unit);
        true
    }

    /// Remove every vector of `entry`.
    pub fn remove_entry(&mut self, entry: i64) {
        if !self.rows.iter().any(|row| row.entry == entry) {
            return;
        }
        let dim = self.dim;
        let mut data = Vec::with_capacity(self.data.len());
        let mut at = 0;
        self.rows.retain(|row| {
            let keep = row.entry != entry;
            if keep {
                data.extend_from_slice(&self.data[at..at + dim]);
            }
            at += dim;
            keep
        });
        self.data = data;
    }

    /// Up to `limit` entries most similar to `query`, best first, among
    /// namespaces for which `allow` is true. Each entry appears once, with
    /// its best piece. Equal scores are ordered by entry.
    pub fn search(&self, query: &[f32], allow: impl Fn(&str) -> bool, limit: usize) -> Vec<Hit> {
        let Some(query) = normalised(query).filter(|q| q.len() == self.dim) else {
            return Vec::new();
        };
        let allowed: Vec<bool> = self.spaces.iter().map(|s| allow(s)).collect();
        let mut best: HashMap<i64, Hit> = HashMap::new();
        for (row, vector) in self.rows.iter().zip(self.data.chunks_exact(self.dim.max(1))) {
            if !allowed[row.space as usize] {
                continue;
            }
            let score: f32 = vector.iter().zip(&query).map(|(a, b)| a * b).sum();
            let hit = Hit { entry: row.entry, chunk: row.chunk, score };
            match best.get_mut(&row.entry) {
                Some(known) if known.score >= score => {}
                Some(known) => *known = hit,
                None => {
                    best.insert(row.entry, hit);
                }
            }
        }
        let mut hits: Vec<Hit> = best.into_values().collect();
        hits.sort_unstable_by(|a, b| b.score.total_cmp(&a.score).then(a.entry.cmp(&b.entry)));
        hits.truncate(limit);
        hits
    }
}

/// A vector as bytes for storage (little-endian 32-bit floats).
pub fn encode(vector: &[f32]) -> Vec<u8> {
    vector.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// The reverse of [`encode`]; `None` if the length is not a whole number of
/// values.
pub fn decode(bytes: &[u8]) -> Option<Vec<f32>> {
    let values = bytes.chunks_exact(4);
    if !values.remainder().is_empty() {
        return None;
    }
    Some(values.map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entries(hits: &[Hit]) -> Vec<i64> {
        hits.iter().map(|h| h.entry).collect()
    }

    #[test]
    fn nearest_first_one_hit_per_entry() {
        let mut index = Index::new();
        assert!(index.insert(10, 1, "a", &[1.0, 0.0]));
        assert!(index.insert(11, 1, "a", &[0.0, 5.0])); // length does not matter
        assert!(index.insert(20, 2, "a", &[1.0, 1.0]));
        assert!(index.insert(30, 3, "b", &[-1.0, 0.0]));
        let hits = index.search(&[0.0, 2.0], |_| true, 10);
        assert_eq!(entries(&hits), [1, 2, 3]);
        assert_eq!((hits[0].chunk, hits[0].score), (11, 1.0));
        assert!((hits[1].score - 0.70710677).abs() < 1e-6);
        assert_eq!(entries(&index.search(&[0.0, 2.0], |_| true, 2)), [1, 2]);
        assert_eq!(entries(&index.search(&[0.0, 2.0], |_| true, 0)), Vec::<i64>::new());
    }

    #[test]
    fn namespaces_filter_and_ties_are_stable() {
        let mut index = Index::new();
        for entry in [5, 3, 4] {
            index.insert(entry * 10, entry, if entry == 4 { "b" } else { "a" }, &[1.0, 0.0]);
        }
        assert_eq!(entries(&index.search(&[1.0, 0.0], |_| true, 10)), [3, 4, 5]);
        assert_eq!(entries(&index.search(&[1.0, 0.0], |s| s == "a", 10)), [3, 5]);
        assert_eq!(entries(&index.search(&[1.0, 0.0], |_| false, 10)), Vec::<i64>::new());
    }

    #[test]
    fn unusable_vectors_and_queries_are_refused() {
        let mut index = Index::new();
        assert!(!index.insert(1, 1, "a", &[0.0, 0.0]));
        assert!(!index.insert(1, 1, "a", &[f32::NAN, 1.0]));
        assert!(!index.insert(1, 1, "a", &[]));
        assert!(index.is_empty());
        assert!(index.search(&[1.0], |_| true, 5).is_empty(), "empty index");
        assert!(index.insert(1, 1, "a", &[1.0, 2.0]));
        assert!(!index.insert(2, 2, "a", &[1.0, 2.0, 3.0]), "different size");
        assert!(index.search(&[1.0, 2.0, 3.0], |_| true, 5).is_empty());
        assert!(index.search(&[0.0, 0.0], |_| true, 5).is_empty());
        assert_eq!(index.len(), 1);
    }

    #[test]
    fn removal_keeps_the_rest_intact() {
        let mut index = Index::new();
        index.insert(1, 1, "a", &[1.0, 0.0]);
        index.insert(2, 2, "a", &[0.0, 1.0]);
        index.insert(3, 1, "a", &[1.0, 1.0]);
        index.insert(4, 3, "a", &[-1.0, 0.0]);
        index.remove_entry(1);
        index.remove_entry(99);
        assert_eq!(index.len(), 2);
        let hits = index.search(&[0.0, 1.0], |_| true, 10);
        assert_eq!((entries(&hits), hits[0].score), (vec![2, 3], 1.0));
        index.remove_entry(2);
        index.remove_entry(3);
        assert!(index.is_empty());
        // An emptied index accepts a new size.
        assert!(index.insert(9, 9, "a", &[1.0, 2.0, 3.0]));
    }

    #[test]
    fn storage_form_round_trips() {
        let vector = [0.0f32, -1.5, f32::MAX, 1e-20];
        assert_eq!(decode(&encode(&vector)).unwrap(), vector);
        assert_eq!(encode(&vector).len(), 16);
        assert_eq!(decode(&[1, 2, 3]), None);
        assert_eq!(decode(&[]), Some(vec![]));
    }
}
