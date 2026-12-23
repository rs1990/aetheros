//! Memory pressure model and callback dispatch.
//!
//! The owner samples usage into a `MemorySnapshot` and calls
//! `MemoryMonitor::tick`. When the worst region's level rises, registered
//! `PressureCallback`s are asked to free memory in that region, highest
//! priority first, until the target is met.
//!
//! Levels:
//!   Normal   (<70%)   no action
//!   Elevated (70-84%) shed soft caches
//!   Critical (85-94%) evict context caches, unload cold models
//!   Oom      (>=95%)  free everything evictable
//!
//! Callbacks fire on escalation only, so sustained pressure does not cause
//! repeated eviction on every sample.

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum PressureLevel {
    Normal = 0,
    Elevated = 1,
    Critical = 2,
    Oom = 3,
}

impl PressureLevel {
    pub fn from_usage_pct(pct: u8) -> Self {
        match pct {
            0..=69 => Self::Normal,
            70..=84 => Self::Elevated,
            85..=94 => Self::Critical,
            _ => Self::Oom,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Elevated => "elevated",
            Self::Critical => "critical",
            Self::Oom => "oom",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct RegionWatermarks {
    pub total_bytes: u64,
    pub used_bytes: u64,
    /// Bytes that cannot be evicted at any pressure level.
    pub pinned_bytes: u64,
    pub level: PressureLevel,
}

impl RegionWatermarks {
    pub const fn new(total_bytes: u64) -> Self {
        Self { total_bytes, used_bytes: 0, pinned_bytes: 0, level: PressureLevel::Normal }
    }

    pub fn usage_pct(&self) -> u8 {
        if self.total_bytes == 0 {
            return 0;
        }
        // u128 so that byte counts near u64::MAX cannot overflow.
        ((self.used_bytes as u128 * 100) / self.total_bytes as u128).min(100) as u8
    }

    pub fn evictable_bytes(&self) -> u64 {
        self.used_bytes.saturating_sub(self.pinned_bytes)
    }

    pub fn refresh(&mut self) {
        self.level = PressureLevel::from_usage_pct(self.usage_pct());
    }
}

/// Memory regions the system tracks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvictionRegion {
    /// System RAM.
    StandardRam,
    /// Model weights and context caches (GPU memory, or RAM reserved for models).
    WeightCache,
}

#[derive(Clone, Copy, Debug)]
pub struct MemorySnapshot {
    pub standard_ram: RegionWatermarks,
    pub weight_cache: RegionWatermarks,
    /// Worst level across all regions.
    pub system_level: PressureLevel,
}

impl MemorySnapshot {
    pub fn new(ram_total: u64, weight_cache_total: u64) -> Self {
        Self {
            standard_ram: RegionWatermarks::new(ram_total),
            weight_cache: RegionWatermarks::new(weight_cache_total),
            system_level: PressureLevel::Normal,
        }
    }

    pub fn refresh_all(&mut self) {
        self.standard_ram.refresh();
        self.weight_cache.refresh();
        self.system_level = self.standard_ram.level.max(self.weight_cache.level);
    }

    /// The region under the most pressure. Ties go to the weight cache,
    /// which is the cheaper one to shed.
    pub fn worst_region(&self) -> (EvictionRegion, &RegionWatermarks) {
        if self.standard_ram.level > self.weight_cache.level {
            (EvictionRegion::StandardRam, &self.standard_ram)
        } else {
            (EvictionRegion::WeightCache, &self.weight_cache)
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct EvictionRequest {
    pub region: EvictionRegion,
    /// Bytes still to free when this callback is invoked.
    pub target_bytes: u64,
    pub pressure: PressureLevel,
}

/// Implemented by any subsystem that can shed load under memory pressure.
pub trait PressureCallback: Send {
    /// Higher is called first.
    fn priority(&self) -> u8;
    /// Returns bytes freed.
    fn on_pressure(&mut self, req: EvictionRequest) -> u64;
}

pub const SAMPLE_INTERVAL_NS: u64 = 100_000_000; // 100 ms

pub struct MemoryMonitor {
    pub snapshot: MemorySnapshot,
    prev_level: PressureLevel,
    callbacks: Vec<Box<dyn PressureCallback>>,
    tick_accum_ns: u64,
}

impl MemoryMonitor {
    pub fn new(snapshot: MemorySnapshot) -> Self {
        Self {
            snapshot,
            prev_level: PressureLevel::Normal,
            callbacks: Vec::new(),
            tick_accum_ns: 0,
        }
    }

    pub fn register_callback(&mut self, cb: Box<dyn PressureCallback>) {
        self.callbacks.push(cb);
        // Stable sort: equal priorities keep registration order.
        self.callbacks.sort_by_key(|cb| core::cmp::Reverse(cb.priority()));
    }

    pub fn level(&self) -> PressureLevel {
        self.prev_level
    }

    /// Advance time by `delta_ns`. Returns the new level if it changed on
    /// this call (in either direction).
    pub fn tick(&mut self, delta_ns: u64) -> Option<PressureLevel> {
        self.tick_accum_ns = self.tick_accum_ns.saturating_add(delta_ns);
        if self.tick_accum_ns < SAMPLE_INTERVAL_NS {
            return None;
        }
        self.tick_accum_ns = 0;
        self.snapshot.refresh_all();

        let level = self.snapshot.system_level;
        let prev = core::mem::replace(&mut self.prev_level, level);
        if level > prev {
            self.dispatch_eviction(level);
        }
        (level != prev).then_some(level)
    }

    fn dispatch_eviction(&mut self, level: PressureLevel) {
        let (region, marks) = self.snapshot.worst_region();
        let target = match level {
            PressureLevel::Normal => 0,
            PressureLevel::Elevated => marks.evictable_bytes() / 4,
            PressureLevel::Critical => marks.evictable_bytes() / 2,
            PressureLevel::Oom => marks.evictable_bytes(),
        };
        let mut remaining = target;
        for cb in &mut self.callbacks {
            if remaining == 0 {
                break;
            }
            let freed = cb.on_pressure(EvictionRequest {
                region,
                target_bytes: remaining,
                pressure: level,
            });
            remaining = remaining.saturating_sub(freed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    type Log = Arc<Mutex<Vec<(u8, EvictionRequest)>>>;

    struct Recorder {
        priority: u8,
        frees: u64,
        log: Log,
    }

    impl PressureCallback for Recorder {
        fn priority(&self) -> u8 {
            self.priority
        }
        fn on_pressure(&mut self, req: EvictionRequest) -> u64 {
            self.log.lock().unwrap().push((self.priority, req));
            self.frees.min(req.target_bytes)
        }
    }

    fn monitor(log: &Log, callbacks: &[(u8, u64)]) -> MemoryMonitor {
        let mut m = MemoryMonitor::new(MemorySnapshot::new(1000, 1000));
        for &(priority, frees) in callbacks {
            m.register_callback(Box::new(Recorder { priority, frees, log: log.clone() }));
        }
        m
    }

    #[test]
    fn level_boundaries() {
        assert_eq!(PressureLevel::from_usage_pct(69), PressureLevel::Normal);
        assert_eq!(PressureLevel::from_usage_pct(70), PressureLevel::Elevated);
        assert_eq!(PressureLevel::from_usage_pct(84), PressureLevel::Elevated);
        assert_eq!(PressureLevel::from_usage_pct(85), PressureLevel::Critical);
        assert_eq!(PressureLevel::from_usage_pct(94), PressureLevel::Critical);
        assert_eq!(PressureLevel::from_usage_pct(95), PressureLevel::Oom);
    }

    #[test]
    fn usage_pct_handles_empty_and_huge_regions() {
        assert_eq!(RegionWatermarks::new(0).usage_pct(), 0);
        let mut r = RegionWatermarks::new(u64::MAX);
        r.used_bytes = u64::MAX;
        assert_eq!(r.usage_pct(), 100);
    }

    #[test]
    fn no_sample_before_interval_elapses() {
        let log = Log::default();
        let mut m = monitor(&log, &[(1, 1000)]);
        m.snapshot.weight_cache.used_bytes = 990;
        assert_eq!(m.tick(SAMPLE_INTERVAL_NS - 1), None);
        assert!(log.lock().unwrap().is_empty());
        assert_eq!(m.tick(1), Some(PressureLevel::Oom));
        assert_eq!(log.lock().unwrap().len(), 1);
    }

    #[test]
    fn eviction_targets_the_region_under_pressure() {
        let log = Log::default();
        let mut m = monitor(&log, &[(1, 1000)]);
        m.snapshot.standard_ram.used_bytes = 900; // Critical
        m.snapshot.standard_ram.pinned_bytes = 100;
        m.tick(SAMPLE_INTERVAL_NS);
        let log = log.lock().unwrap();
        assert_eq!(log[0].1.region, EvictionRegion::StandardRam);
        assert_eq!(log[0].1.target_bytes, 400); // half of the 800 evictable
        assert_eq!(log[0].1.pressure, PressureLevel::Critical);
    }

    #[test]
    fn callbacks_run_by_priority_until_target_met() {
        let log = Log::default();
        let mut m = monitor(&log, &[(1, 1000), (9, 100), (5, 1000)]);
        m.snapshot.weight_cache.used_bytes = 800; // Elevated: target 200
        m.tick(SAMPLE_INTERVAL_NS);
        let calls: Vec<(u8, u64)> =
            log.lock().unwrap().iter().map(|(p, r)| (*p, r.target_bytes)).collect();
        // Priority 9 frees 100, priority 5 frees the remaining 100, priority 1 is not called.
        assert_eq!(calls, [(9, 200), (5, 100)]);
    }

    #[test]
    fn sustained_pressure_fires_once_and_recovery_is_reported() {
        let log = Log::default();
        let mut m = monitor(&log, &[(1, 0)]);
        m.snapshot.weight_cache.used_bytes = 900;
        assert_eq!(m.tick(SAMPLE_INTERVAL_NS), Some(PressureLevel::Critical));
        assert_eq!(m.tick(SAMPLE_INTERVAL_NS), None);
        assert_eq!(m.tick(SAMPLE_INTERVAL_NS), None);
        assert_eq!(log.lock().unwrap().len(), 1);

        m.snapshot.weight_cache.used_bytes = 100;
        assert_eq!(m.tick(SAMPLE_INTERVAL_NS), Some(PressureLevel::Normal));
        assert_eq!(log.lock().unwrap().len(), 1);
        assert_eq!(m.level(), PressureLevel::Normal);
    }
}
