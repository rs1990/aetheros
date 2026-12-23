//! Neural Intent Scheduler: orders work by priority, treating model context
//! slots (KV-cache) as a first-class resource.
//!
//! Priority tiers (highest to lowest):
//!   RealTime    interactive requests a person is waiting on
//!   NpuInfer    agent inference requests
//!   KvCache     context maintenance (prefill, prefix sharing)
//!   System      housekeeping
//!   Background  indexing, cluster rebalance
//!
//! Compute units can be added and removed at runtime.

use std::collections::VecDeque;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum TaskPriority {
    Background = 0,
    System = 1,
    KvCache = 2,
    NpuInfer = 3,
    RealTime = 4,
}

const PRIORITY_LEVELS: usize = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ComputeUnitKind {
    CpuCore,
    Gpu,
    Npu,
    /// Compute reached through another cluster node.
    ClusterNode,
}

#[derive(Clone, Copy, Debug)]
pub struct ComputeUnit {
    pub id: u32,
    pub kind: ComputeUnitKind,
    /// Throughput in TOPS x 10 (fixed point).
    pub tops_x10: u32,
    pub online: bool,
}

#[derive(Clone, Debug)]
pub struct TaskDescriptor {
    /// Assigned by `enqueue`; any value supplied by the caller is replaced.
    pub id: u64,
    pub priority: TaskPriority,
    /// KV-cache pages (context slots) required; 0 = none.
    pub kv_pages: u32,
    /// Preferred compute unit kind (None = any).
    pub affinity: Option<ComputeUnitKind>,
    /// Opaque value owned by the caller.
    pub arg: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SchedulerHandle(pub u64);

pub struct NeuralIntentScheduler {
    next_task_id: u64,
    units: Vec<ComputeUnit>,
    /// One FIFO queue per priority, indexed by `TaskPriority as usize`.
    queues: [VecDeque<TaskDescriptor>; PRIORITY_LEVELS],
}

impl Default for NeuralIntentScheduler {
    fn default() -> Self {
        Self::new()
    }
}

impl NeuralIntentScheduler {
    pub fn new() -> Self {
        Self {
            next_task_id: 1,
            units: Vec::new(),
            queues: core::array::from_fn(|_| VecDeque::new()),
        }
    }

    /// Register a compute unit, or bring a known one back online with its
    /// current description.
    pub fn add_compute_unit(&mut self, unit: ComputeUnit) {
        match self.units.iter_mut().find(|u| u.id == unit.id) {
            Some(existing) => *existing = ComputeUnit { online: true, ..unit },
            None => self.units.push(unit),
        }
    }

    /// Take a compute unit offline. Returns false if the id is unknown.
    pub fn remove_compute_unit(&mut self, id: u32) -> bool {
        match self.units.iter_mut().find(|u| u.id == id) {
            Some(u) => {
                u.online = false;
                true
            }
            None => false,
        }
    }

    pub fn online_units(&self) -> impl Iterator<Item = &ComputeUnit> {
        self.units.iter().filter(|u| u.online)
    }

    pub fn enqueue(&mut self, mut task: TaskDescriptor) -> SchedulerHandle {
        let id = self.next_task_id;
        self.next_task_id += 1;
        task.id = id;
        self.queues[task.priority as usize].push_back(task);
        SchedulerHandle(id)
    }

    /// Dequeue the highest-priority task that fits in `free_kv_pages`.
    /// Within a priority, the oldest fitting task wins.
    pub fn dequeue(&mut self, free_kv_pages: u32) -> Option<TaskDescriptor> {
        for queue in self.queues.iter_mut().rev() {
            if let Some(pos) = queue.iter().position(|t| t.kv_pages <= free_kv_pages) {
                return queue.remove(pos);
            }
        }
        None
    }

    /// Remove a queued task. Returns it if it had not been dequeued yet.
    pub fn cancel(&mut self, handle: SchedulerHandle) -> Option<TaskDescriptor> {
        for queue in self.queues.iter_mut() {
            if let Some(pos) = queue.iter().position(|t| t.id == handle.0) {
                return queue.remove(pos);
            }
        }
        None
    }

    pub fn len(&self) -> usize {
        self.queues.iter().map(VecDeque::len).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.queues.iter().all(VecDeque::is_empty)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn task(priority: TaskPriority, kv_pages: u32, arg: u64) -> TaskDescriptor {
        TaskDescriptor { id: 0, priority, kv_pages, affinity: None, arg }
    }

    #[test]
    fn empty_scheduler_yields_nothing() {
        let mut s = NeuralIntentScheduler::new();
        assert!(s.is_empty());
        assert!(s.dequeue(u32::MAX).is_none());
    }

    #[test]
    fn higher_priority_dequeues_first() {
        let mut s = NeuralIntentScheduler::new();
        s.enqueue(task(TaskPriority::Background, 0, 1));
        s.enqueue(task(TaskPriority::RealTime, 0, 2));
        s.enqueue(task(TaskPriority::NpuInfer, 0, 3));
        let order: Vec<u64> = std::iter::from_fn(|| s.dequeue(0)).map(|t| t.arg).collect();
        assert_eq!(order, [2, 3, 1]);
    }

    #[test]
    fn fifo_within_priority() {
        let mut s = NeuralIntentScheduler::new();
        for arg in 1..=3 {
            s.enqueue(task(TaskPriority::NpuInfer, 0, arg));
        }
        let order: Vec<u64> = std::iter::from_fn(|| s.dequeue(0)).map(|t| t.arg).collect();
        assert_eq!(order, [1, 2, 3]);
    }

    #[test]
    fn kv_budget_skips_tasks_that_do_not_fit() {
        let mut s = NeuralIntentScheduler::new();
        s.enqueue(task(TaskPriority::NpuInfer, 8, 1));
        s.enqueue(task(TaskPriority::Background, 2, 2));
        // Exactly at the boundary the big task fits.
        assert_eq!(s.dequeue(8).unwrap().arg, 1);
        s.enqueue(task(TaskPriority::NpuInfer, 8, 3));
        // One page short: the lower-priority task that fits runs instead.
        assert_eq!(s.dequeue(7).unwrap().arg, 2);
        assert!(s.dequeue(7).is_none());
        assert_eq!(s.len(), 1);
    }

    #[test]
    fn enqueue_assigns_unique_ids_and_cancel_removes() {
        let mut s = NeuralIntentScheduler::new();
        let a = s.enqueue(task(TaskPriority::System, 0, 1));
        let b = s.enqueue(task(TaskPriority::System, 0, 2));
        assert_ne!(a, b);
        assert_eq!(s.cancel(a).unwrap().arg, 1);
        assert!(s.cancel(a).is_none());
        assert_eq!(s.dequeue(0).unwrap().arg, 2);
    }

    #[test]
    fn compute_units_hot_plug() {
        let mut s = NeuralIntentScheduler::new();
        let unit = ComputeUnit { id: 1, kind: ComputeUnitKind::Gpu, tops_x10: 100, online: true };
        s.add_compute_unit(unit);
        assert_eq!(s.online_units().count(), 1);
        assert!(s.remove_compute_unit(1));
        assert_eq!(s.online_units().count(), 0);
        assert!(!s.remove_compute_unit(99));
        // Re-adding updates the description and brings it back online.
        s.add_compute_unit(ComputeUnit { tops_x10: 200, online: false, ..unit });
        let back: Vec<_> = s.online_units().collect();
        assert_eq!(back.len(), 1);
        assert_eq!(back[0].tops_x10, 200);
    }
}
