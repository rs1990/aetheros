//! Admission gate: limits how many requests a provider serves at once and
//! decides who goes next when it is full.
//!
//! Ordering comes from the scheduler in `aether-core`: a higher priority
//! always goes first, and within a priority the oldest request does. A
//! request someone is waiting on therefore never queues behind background
//! work, however much of that is waiting.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use aether_core::scheduler::{
    NeuralIntentScheduler, SchedulerHandle, TaskDescriptor, TaskPriority,
};
use tokio::sync::oneshot;

/// Requests allowed to wait per gate; beyond this, callers are refused
/// rather than queued without bound.
const MAX_WAITING: usize = 1024;

struct State {
    free: u32,
    queue: NeuralIntentScheduler,
    waiting: HashMap<u64, oneshot::Sender<()>>,
}

pub struct Gate {
    state: Mutex<State>,
}

/// A slot at the provider. Dropping it admits the next waiting request.
pub struct Permit {
    gate: Arc<Gate>,
}

impl Gate {
    pub fn new(slots: u32) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(State {
                free: slots,
                queue: NeuralIntentScheduler::new(),
                waiting: HashMap::new(),
            }),
        })
    }

    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Wait for a slot. Returns `None` if too many requests are already
    /// waiting. Safe to cancel: a caller that stops waiting leaves the queue.
    pub async fn acquire(self: &Arc<Self>, priority: TaskPriority) -> Option<Permit> {
        let (handle, ready) = {
            let mut state = self.state();
            if state.free > 0 {
                state.free -= 1;
                return Some(Permit { gate: self.clone() });
            }
            if state.waiting.len() >= MAX_WAITING {
                return None;
            }
            let task = TaskDescriptor { id: 0, priority, kv_pages: 0, affinity: None, arg: 0 };
            let handle = state.queue.enqueue(task);
            let (tx, rx) = oneshot::channel();
            state.waiting.insert(handle.0, tx);
            (handle, rx)
        };
        let mut waiter = Waiter { gate: self, handle, admitted: false };
        // The sender is only dropped after sending, or by `Waiter::drop`.
        ready.await.ok()?;
        waiter.admitted = true;
        Some(Permit { gate: self.clone() })
    }

    /// Hand the freed slot to the next waiter, or return it to the pool.
    fn release(&self) {
        let mut state = self.state();
        while let Some(task) = state.queue.dequeue(0) {
            if let Some(waiter) = state.waiting.remove(&task.id) {
                if waiter.send(()).is_ok() {
                    return; // the slot now belongs to that waiter
                }
            }
        }
        state.free += 1;
    }

    #[cfg(test)]
    pub fn waiting(&self) -> usize {
        self.state().waiting.len()
    }
}

impl Drop for Permit {
    fn drop(&mut self) {
        self.gate.release();
    }
}

/// Removes a cancelled waiter from the queue.
struct Waiter<'a> {
    gate: &'a Gate,
    handle: SchedulerHandle,
    admitted: bool,
}

impl Drop for Waiter<'_> {
    fn drop(&mut self) {
        if self.admitted {
            return;
        }
        let was_queued = {
            let mut state = self.gate.state();
            state.queue.cancel(self.handle);
            state.waiting.remove(&self.handle.0).is_some()
        };
        // Not queued any more means a slot was sent to this waiter just as
        // it gave up; pass the slot on.
        if !was_queued {
            self.gate.release();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    async fn settle() {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    #[tokio::test]
    async fn admits_up_to_the_limit_then_queues() {
        let gate = Gate::new(2);
        let a = gate.acquire(TaskPriority::NpuInfer).await.unwrap();
        let _b = gate.acquire(TaskPriority::NpuInfer).await.unwrap();
        let waiter = tokio::spawn({
            let gate = gate.clone();
            async move { gate.acquire(TaskPriority::NpuInfer).await.is_some() }
        });
        settle().await;
        assert!(!waiter.is_finished(), "third request must wait");
        assert_eq!(gate.waiting(), 1);
        drop(a);
        assert!(waiter.await.unwrap());
        assert_eq!(gate.waiting(), 0);
    }

    #[tokio::test]
    async fn higher_priority_goes_first_then_oldest() {
        let gate = Gate::new(1);
        let held = gate.acquire(TaskPriority::NpuInfer).await.unwrap();
        let (order_tx, mut order_rx) = tokio::sync::mpsc::unbounded_channel();
        let arrivals = [
            ("background-1", TaskPriority::Background),
            ("agent-1", TaskPriority::NpuInfer),
            ("background-2", TaskPriority::Background),
            ("interactive", TaskPriority::RealTime),
            ("agent-2", TaskPriority::NpuInfer),
        ];
        for (name, priority) in arrivals {
            let (gate, order_tx) = (gate.clone(), order_tx.clone());
            tokio::spawn(async move {
                let permit = gate.acquire(priority).await.unwrap();
                order_tx.send(name).unwrap();
                drop(permit);
            });
            settle().await; // fix the arrival order
        }
        assert_eq!(gate.waiting(), 5);
        drop(held);
        let mut order = Vec::new();
        for _ in 0..5 {
            order.push(order_rx.recv().await.unwrap());
        }
        assert_eq!(order, ["interactive", "agent-1", "agent-2", "background-1", "background-2"]);
    }

    #[tokio::test]
    async fn a_cancelled_waiter_does_not_take_or_lose_a_slot() {
        let gate = Gate::new(1);
        let held = gate.acquire(TaskPriority::NpuInfer).await.unwrap();
        let cancelled = tokio::spawn({
            let gate = gate.clone();
            async move { gate.acquire(TaskPriority::RealTime).await.is_some() }
        });
        settle().await;
        cancelled.abort();
        let _ = cancelled.await;
        assert_eq!(gate.waiting(), 0, "cancelled waiter left the queue");
        drop(held);
        // The slot is free again: the next request is admitted at once.
        let next =
            tokio::time::timeout(Duration::from_secs(1), gate.acquire(TaskPriority::Background));
        assert!(next.await.unwrap().is_some());
    }

    #[tokio::test]
    async fn slots_are_conserved_under_churn() {
        let gate = Gate::new(3);
        let running = Arc::new(std::sync::atomic::AtomicI32::new(0));
        let mut tasks = Vec::new();
        for i in 0..200 {
            let (gate, running) = (gate.clone(), running.clone());
            tasks.push(tokio::spawn(async move {
                let priority =
                    if i % 3 == 0 { TaskPriority::RealTime } else { TaskPriority::Background };
                let work = async {
                    let _permit = gate.acquire(priority).await.unwrap();
                    let now = running.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
                    assert!(now <= 3, "more requests running than slots");
                    tokio::task::yield_now().await;
                    running.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                };
                // Some callers give up at an arbitrary point.
                if i % 7 == 0 {
                    let _ = tokio::time::timeout(Duration::from_micros(50), work).await;
                } else {
                    work.await;
                }
            }));
        }
        for task in tasks {
            task.await.unwrap();
        }
        assert_eq!(gate.waiting(), 0);
        // All three slots are back.
        let _a = gate.acquire(TaskPriority::Background).await.unwrap();
        let _b = gate.acquire(TaskPriority::Background).await.unwrap();
        let third =
            tokio::time::timeout(Duration::from_secs(1), gate.acquire(TaskPriority::Background));
        assert!(third.await.unwrap().is_some());
    }
}
