//! aether-cluster: cluster membership for AetherOS nodes.

#![forbid(unsafe_code)]

pub mod gossip;

pub use gossip::{
    ClusterMembership, GossipMessage, NodeCapabilities, NodeId, NodeState, NodeStatus,
};
