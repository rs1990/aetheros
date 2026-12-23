//! Retention policy engine for the USDF vector store.
//!
//! Every vector entry accumulates an `AccessRecord`.  The `RetentionScorer`
//! computes an eviction score (lower = evict first) from:
//!   • Age since last access (recency)
//!   • Total access count (frequency)
//!   • Data size (large cold entries evicted first)
//!   • Policy pin overrides
//!
//! Policies compose by multiplication: a vector that scores low on both
//! recency and frequency is a strong eviction candidate. Any single policy
//! can protect an entry outright by returning `f64::MAX`.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use crate::vector::VectorId;

// ---------------------------------------------------------------------------
// Access record
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct AccessRecord {
    pub vector_id: VectorId,
    pub created_at: Instant,
    pub last_access: Instant,
    pub access_count: u64,
    /// Bytes of the associated payload (0 if none).
    pub payload_bytes: usize,
    /// True if an agent has explicitly pinned this entry.
    pub pinned: bool,
    /// Optional logical path (for VFS-accessible entries).
    pub path: Option<String>,
}

impl AccessRecord {
    pub fn new(id: VectorId, payload_bytes: usize) -> Self {
        let now = Instant::now();
        Self {
            vector_id: id,
            created_at: now,
            last_access: now,
            access_count: 0,
            payload_bytes,
            pinned: false,
            path: None,
        }
    }

    pub fn touch(&mut self) {
        self.last_access = Instant::now();
        self.access_count += 1;
    }

    pub fn age(&self) -> Duration {
        self.created_at.elapsed()
    }
    pub fn idle_time(&self) -> Duration {
        self.last_access.elapsed()
    }
}

// ---------------------------------------------------------------------------
// RetentionPolicy trait
// ---------------------------------------------------------------------------

/// A scoring function; lower scores are evicted first.
/// Returning `f64::MAX` means "never evict this entry under this policy."
pub trait RetentionPolicy: Send + Sync {
    fn name(&self) -> &'static str;
    fn score(&self, record: &AccessRecord) -> f64;
}

// ---------------------------------------------------------------------------
// Built-in policies
// ---------------------------------------------------------------------------

/// Evict entries idle for more than `max_idle`.
pub struct IdleTimePolicy {
    pub max_idle: Duration,
}

impl RetentionPolicy for IdleTimePolicy {
    fn name(&self) -> &'static str {
        "idle_time"
    }

    fn score(&self, rec: &AccessRecord) -> f64 {
        if rec.pinned {
            return f64::MAX;
        }
        let ratio = rec.idle_time().as_secs_f64() / self.max_idle.as_secs_f64();
        1.0 / ratio.max(0.001) // high idle → low score → evict
    }
}

/// Evict large payloads first when under storage pressure.
pub struct SizeWeightedPolicy {
    pub size_threshold_bytes: usize,
}

impl RetentionPolicy for SizeWeightedPolicy {
    fn name(&self) -> &'static str {
        "size_weighted"
    }

    fn score(&self, rec: &AccessRecord) -> f64 {
        if rec.pinned {
            return f64::MAX;
        }
        if rec.payload_bytes < self.size_threshold_bytes {
            return f64::MAX;
        }
        // Score inversely proportional to size: larger = lower score.
        1.0 / (rec.payload_bytes as f64 + 1.0)
    }
}

/// Preserve frequently-accessed entries.
pub struct FrequencyPolicy {
    /// Accesses below this count are scored for potential eviction.
    pub min_accesses: u64,
}

impl RetentionPolicy for FrequencyPolicy {
    fn name(&self) -> &'static str {
        "frequency"
    }

    fn score(&self, rec: &AccessRecord) -> f64 {
        if rec.pinned {
            return f64::MAX;
        }
        if rec.access_count >= self.min_accesses {
            return f64::MAX;
        }
        // Lower score is evicted first, so the score grows with use.
        rec.access_count as f64 + 1.0
    }
}

/// Age gate: entries younger than `max_age` are protected; older ones
/// become strong eviction candidates unless another policy protects them.
pub struct MaxAgePolicy {
    pub max_age: Duration,
}

impl RetentionPolicy for MaxAgePolicy {
    fn name(&self) -> &'static str {
        "max_age"
    }

    fn score(&self, rec: &AccessRecord) -> f64 {
        if rec.pinned {
            return f64::MAX;
        }
        if rec.age() < self.max_age {
            return f64::MAX;
        }
        // Force-evict: return very low score.
        0.0001
    }
}

// ---------------------------------------------------------------------------
// RetentionScorer — composite scorer
// ---------------------------------------------------------------------------

pub struct RetentionScorer {
    policies: Vec<Box<dyn RetentionPolicy>>,
}

impl RetentionScorer {
    pub fn new() -> Self {
        Self { policies: Vec::new() }
    }

    pub fn with_defaults() -> Self {
        let mut s = Self::new();
        s.add(Box::new(IdleTimePolicy { max_idle: Duration::from_secs(3600) }));
        s.add(Box::new(FrequencyPolicy { min_accesses: 5 }));
        s.add(Box::new(SizeWeightedPolicy { size_threshold_bytes: 1024 * 1024 })); // 1 MiB
        s.add(Box::new(MaxAgePolicy { max_age: Duration::from_secs(86400 * 7) })); // 1 week
        s
    }

    pub fn add(&mut self, policy: Box<dyn RetentionPolicy>) {
        self.policies.push(policy);
    }

    /// Composite score: product of all policy scores; lower is evicted first.
    /// If any policy returns `f64::MAX` the entry is protected and the result
    /// is exactly `f64::MAX`, whatever the other policies say.
    pub fn score(&self, record: &AccessRecord) -> f64 {
        let mut acc = 1.0f64;
        for policy in &self.policies {
            let s = policy.score(record);
            if s == f64::MAX {
                return f64::MAX;
            }
            acc *= s;
        }
        // Keep finite scores strictly below the protection sentinel.
        acc.min(f64::MAX / 2.0)
    }
}

impl Default for RetentionScorer {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// AccessRegistry — per-store tracking table
// ---------------------------------------------------------------------------

pub struct AccessRegistry {
    records: HashMap<VectorId, AccessRecord>,
    scorer: RetentionScorer,
}

impl AccessRegistry {
    pub fn new(scorer: RetentionScorer) -> Self {
        Self { records: HashMap::new(), scorer }
    }

    /// Register a newly inserted vector.
    pub fn on_insert(&mut self, id: VectorId, payload_bytes: usize, path: Option<String>) {
        let mut rec = AccessRecord::new(id, payload_bytes);
        rec.path = path;
        self.records.insert(id, rec);
    }

    /// Mark a vector as accessed.
    pub fn on_access(&mut self, id: VectorId) {
        if let Some(rec) = self.records.get_mut(&id) {
            rec.touch();
        }
    }

    pub fn on_remove(&mut self, id: VectorId) {
        self.records.remove(&id);
    }

    pub fn pin(&mut self, id: VectorId) {
        if let Some(rec) = self.records.get_mut(&id) {
            rec.pinned = true;
        }
    }

    pub fn unpin(&mut self, id: VectorId) {
        if let Some(rec) = self.records.get_mut(&id) {
            rec.pinned = false;
        }
    }

    /// Return up to `limit` eviction candidates, lowest score first.
    pub fn eviction_candidates(&self, limit: usize) -> Vec<VectorId> {
        let mut scored: Vec<(f64, VectorId)> = self
            .records
            .values()
            .filter(|r| !r.pinned)
            .map(|r| (self.scorer.score(r), r.vector_id))
            .filter(|(s, _)| *s < f64::MAX)
            .collect();
        scored.sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(limit);
        scored.into_iter().map(|(_, id)| id).collect()
    }

    /// Return candidates older than `max_age` (for the MaxAge hard eviction path).
    pub fn aged_candidates(&self, max_age: Duration) -> Vec<VectorId> {
        self.records
            .values()
            .filter(|r| !r.pinned && r.age() >= max_age)
            .map(|r| r.vector_id)
            .collect()
    }

    pub fn record_count(&self) -> usize {
        self.records.len()
    }

    pub fn total_payload_bytes(&self) -> usize {
        self.records.values().map(|r| r.payload_bytes).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fixed(f64);

    impl RetentionPolicy for Fixed {
        fn name(&self) -> &'static str {
            "fixed"
        }
        fn score(&self, _: &AccessRecord) -> f64 {
            self.0
        }
    }

    fn scorer(scores: &[f64]) -> RetentionScorer {
        let mut s = RetentionScorer::new();
        for &v in scores {
            s.add(Box::new(Fixed(v)));
        }
        s
    }

    fn record(id: u64) -> AccessRecord {
        AccessRecord::new(VectorId(id), 0)
    }

    #[test]
    fn protection_short_circuits_regardless_of_order() {
        let r = record(1);
        assert_eq!(scorer(&[f64::MAX, 0.0001]).score(&r), f64::MAX);
        assert_eq!(scorer(&[0.0001, f64::MAX]).score(&r), f64::MAX);
        assert_eq!(scorer(&[f64::MAX, 2.0]).score(&r), f64::MAX);
    }

    #[test]
    fn finite_scores_multiply_and_never_reach_the_sentinel() {
        let r = record(1);
        assert_eq!(scorer(&[0.5, 0.5]).score(&r), 0.25);
        assert_eq!(scorer(&[]).score(&r), 1.0);
        let huge = scorer(&[1e200, 1e200]).score(&r);
        assert!(huge.is_finite() && huge < f64::MAX);
    }

    #[test]
    fn protected_entries_are_not_candidates() {
        let mut reg = AccessRegistry::new(scorer(&[f64::MAX, 0.0001]));
        reg.on_insert(VectorId(1), 10, None);
        assert!(reg.eviction_candidates(10).is_empty());
    }

    #[test]
    fn candidates_exclude_pinned_and_respect_limit() {
        let mut reg = AccessRegistry::new(scorer(&[0.5]));
        for id in 1..=3 {
            reg.on_insert(VectorId(id), 10, None);
        }
        reg.pin(VectorId(2));
        let mut all = reg.eviction_candidates(10);
        all.sort();
        assert_eq!(all, [VectorId(1), VectorId(3)]);
        assert_eq!(reg.eviction_candidates(1).len(), 1);
        assert!(reg.eviction_candidates(0).is_empty());
        reg.unpin(VectorId(2));
        assert_eq!(reg.eviction_candidates(10).len(), 3);
    }

    #[test]
    fn least_used_entry_is_evicted_first() {
        let mut s = RetentionScorer::new();
        s.add(Box::new(FrequencyPolicy { min_accesses: 100 }));
        let mut reg = AccessRegistry::new(s);
        reg.on_insert(VectorId(1), 0, None);
        reg.on_insert(VectorId(2), 0, None);
        for _ in 0..5 {
            reg.on_access(VectorId(1));
        }
        assert_eq!(reg.eviction_candidates(2), [VectorId(2), VectorId(1)]);
    }

    #[test]
    fn built_in_policy_boundaries() {
        let mut r = record(1);
        r.payload_bytes = 100;
        let size = SizeWeightedPolicy { size_threshold_bytes: 100 };
        assert!(size.score(&r) < f64::MAX, "at the threshold counts as large");
        r.payload_bytes = 99;
        assert_eq!(size.score(&r), f64::MAX);

        let freq = FrequencyPolicy { min_accesses: 1 };
        assert!(freq.score(&r) < f64::MAX);
        r.touch();
        assert_eq!(freq.score(&r), f64::MAX);

        assert_eq!(MaxAgePolicy { max_age: Duration::from_secs(3600) }.score(&r), f64::MAX);
        assert!(MaxAgePolicy { max_age: Duration::ZERO }.score(&r) < f64::MAX);

        r.pinned = true;
        assert_eq!(MaxAgePolicy { max_age: Duration::ZERO }.score(&r), f64::MAX);
        assert_eq!(IdleTimePolicy { max_idle: Duration::from_secs(1) }.score(&r), f64::MAX);
    }

    #[test]
    fn registry_tracks_removal_and_bytes() {
        let mut reg = AccessRegistry::new(RetentionScorer::with_defaults());
        reg.on_insert(VectorId(1), 10, Some("/a".into()));
        reg.on_insert(VectorId(2), 5, None);
        assert_eq!(reg.total_payload_bytes(), 15);
        reg.on_remove(VectorId(1));
        assert_eq!((reg.record_count(), reg.total_payload_bytes()), (1, 5));
    }
}
