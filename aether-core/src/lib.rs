//! aether-core: shared primitives for AetherOS services.
//!
//! Agent identity, the priority scheduler used to order inference work, and
//! the memory-pressure model used to decide when to shed load.

#![forbid(unsafe_code)]

pub mod agent;
pub mod memory_pressure;
pub mod scheduler;

pub use agent::AgentId;
pub use memory_pressure::{
    EvictionRegion, EvictionRequest, MemoryMonitor, MemorySnapshot, PressureCallback,
    PressureLevel, RegionWatermarks,
};
pub use scheduler::{
    ComputeUnit, ComputeUnitKind, NeuralIntentScheduler, SchedulerHandle, TaskDescriptor,
    TaskPriority,
};
