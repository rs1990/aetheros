//! SWIM-inspired gossip membership.
//!
//! This module is the protocol state machine only; it does no I/O. The owner
//! feeds it inbound messages and the current time, and sends the messages it
//! produces.
//!
//! Rules:
//!   * Hearing from a node directly (Join, Heartbeat, Ack) proves it is alive.
//!   * Hearing *about* a node from a third party never proves liveness. It can
//!     introduce an unknown node, or carry a worse status / newer incarnation.
//!   * At equal incarnation the worse status wins (Dead > Suspect > Alive).
//!     Only the node itself can refute suspicion, by raising its incarnation.
//!   * Alive -> Suspect after `SUSPECT_TIMEOUT` of silence, Suspect -> Dead
//!     after `DEAD_TIMEOUT` of silence. Dead entries are kept for
//!     `DEAD_GC_TIMEOUT` so the status is observable and spreads, then dropped.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::time::{Duration, Instant};

use rand::seq::SliceRandom;
use serde::{Deserialize, Serialize};
use tracing::{info, warn};
use uuid::Uuid;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct NodeId(pub [u8; 16]); // UUID bytes

impl NodeId {
    pub fn new() -> Self {
        Self(*Uuid::new_v4().as_bytes())
    }

    pub fn to_uuid(&self) -> Uuid {
        Uuid::from_bytes(self.0)
    }
}

impl Default for NodeId {
    fn default() -> Self {
        Self::new()
    }
}

/// Hardware capabilities advertised by each cluster member.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeCapabilities {
    /// Total accelerator throughput in TOPS x 10.
    pub tops_x10: u32,
    /// Memory available for model weights, in MiB.
    pub weight_cache_mb: u32,
    /// System RAM in MiB.
    pub ram_mb: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum NodeStatus {
    Alive,
    Suspect,
    Dead,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NodeState {
    pub id: NodeId,
    pub addr: SocketAddr,
    pub status: NodeStatus,
    /// Raised by the node itself to refute suspicion.
    pub incarnation: u64,
    pub caps: NodeCapabilities,
    /// When this node was last heard from directly (local bookkeeping).
    #[serde(skip)]
    pub last_seen: Option<Instant>,
    /// When `status` last changed locally (local bookkeeping).
    #[serde(skip)]
    pub status_since: Option<Instant>,
}

impl NodeState {
    pub fn new(id: NodeId, addr: SocketAddr, caps: NodeCapabilities) -> Self {
        Self {
            id,
            addr,
            status: NodeStatus::Alive,
            incarnation: 0,
            caps,
            last_seen: None,
            status_since: None,
        }
    }

    pub fn is_alive(&self) -> bool {
        self.status == NodeStatus::Alive
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum GossipMessage {
    /// Periodic heartbeat: the sender's own state plus a sample of its table.
    Heartbeat { from: NodeState, delta: Vec<NodeState> },
    /// Join announcement, sent on startup.
    Join { state: NodeState },
    /// Reply to a direct probe.
    Ack { from: NodeId },
}

/// Members piggybacked on each heartbeat.
pub const GOSSIP_FANOUT: usize = 3;
pub const SUSPECT_TIMEOUT: Duration = Duration::from_secs(5);
pub const DEAD_TIMEOUT: Duration = Duration::from_secs(30);
pub const DEAD_GC_TIMEOUT: Duration = Duration::from_secs(60);

pub struct ClusterMembership {
    local: NodeState,
    /// Every known node except the local one.
    members: HashMap<NodeId, NodeState>,
}

impl ClusterMembership {
    pub fn new(local: NodeState) -> Self {
        Self { local, members: HashMap::new() }
    }

    pub fn local(&self) -> &NodeState {
        &self.local
    }

    pub fn local_id(&self) -> NodeId {
        self.local.id
    }

    pub fn get(&self, id: NodeId) -> Option<&NodeState> {
        self.members.get(&id)
    }

    /// All known peers, in any status.
    pub fn members(&self) -> impl Iterator<Item = &NodeState> {
        self.members.values()
    }

    pub fn alive_members(&self) -> impl Iterator<Item = &NodeState> {
        self.members.values().filter(|s| s.is_alive())
    }

    /// Peers currently considered alive (the local node is not counted).
    pub fn alive_count(&self) -> usize {
        self.alive_members().count()
    }

    pub fn handle_message(&mut self, msg: GossipMessage, now: Instant) {
        match msg {
            GossipMessage::Join { state } => self.heard_from(state, now),
            GossipMessage::Heartbeat { from, delta } => {
                self.heard_from(from, now);
                for remote in delta {
                    self.heard_about(remote, now);
                }
            }
            GossipMessage::Ack { from } => {
                if let Some(s) = self.members.get_mut(&from) {
                    // A node declared Dead must rejoin with a newer incarnation.
                    if s.status != NodeStatus::Dead {
                        set_status(s, NodeStatus::Alive, now);
                        s.last_seen = Some(now);
                    }
                }
            }
        }
    }

    /// Direct contact: the sender's own description of itself.
    fn heard_from(&mut self, mut remote: NodeState, now: Instant) {
        if remote.id == self.local.id {
            return;
        }
        remote.status = NodeStatus::Alive;
        remote.last_seen = Some(now);
        match self.members.get_mut(&remote.id) {
            Some(existing) => {
                // Dead is final for an incarnation; a restarted or partitioned
                // node must come back with a higher one.
                if existing.status == NodeStatus::Dead && remote.incarnation <= existing.incarnation
                {
                    return;
                }
                if existing.incarnation > remote.incarnation {
                    // Stale self-description (reordered packet): it still
                    // proves liveness but must not roll back what we know.
                    existing.last_seen = Some(now);
                    set_status(existing, NodeStatus::Alive, now);
                    return;
                }
                remote.status_since =
                    if existing.is_alive() { existing.status_since } else { Some(now) };
                *existing = remote;
            }
            None => {
                info!("[gossip] new member {} at {}", remote.id.to_uuid(), remote.addr);
                remote.status_since = Some(now);
                self.members.insert(remote.id, remote);
            }
        }
    }

    /// Third-party report about a node.
    fn heard_about(&mut self, mut remote: NodeState, now: Instant) {
        if remote.id == self.local.id {
            // Someone doubts us: refute by outbidding the incarnation.
            if remote.status != NodeStatus::Alive && remote.incarnation >= self.local.incarnation {
                self.local.incarnation = remote.incarnation + 1;
            }
            return;
        }
        match self.members.get_mut(&remote.id) {
            Some(existing) => {
                let newer = remote.incarnation > existing.incarnation;
                let worse =
                    remote.incarnation == existing.incarnation && remote.status > existing.status;
                if !(newer || worse) {
                    return;
                }
                if newer {
                    existing.incarnation = remote.incarnation;
                    existing.addr = remote.addr;
                    existing.caps = remote.caps;
                    if remote.status == NodeStatus::Alive {
                        // The node refuted suspicion; give it a fresh window.
                        existing.last_seen = Some(now);
                    }
                }
                set_status(existing, remote.status, now);
            }
            None => {
                // Do not resurrect tombstones for nodes we never knew.
                if remote.status == NodeStatus::Dead {
                    return;
                }
                info!("[gossip] learned of {} at {}", remote.id.to_uuid(), remote.addr);
                // Grace period: it has one suspect window to contact us.
                remote.last_seen = Some(now);
                remote.status_since = Some(now);
                self.members.insert(remote.id, remote);
            }
        }
    }

    /// Run failure detection and drop expired tombstones.
    pub fn tick(&mut self, now: Instant) {
        for state in self.members.values_mut() {
            let silent = state.last_seen.map_or(Duration::ZERO, |t| now.duration_since(t));
            match state.status {
                NodeStatus::Alive if silent > SUSPECT_TIMEOUT => {
                    warn!("[gossip] node {} suspect", state.id.to_uuid());
                    set_status(state, NodeStatus::Suspect, now);
                }
                NodeStatus::Suspect if silent > DEAD_TIMEOUT => {
                    warn!("[gossip] node {} dead", state.id.to_uuid());
                    set_status(state, NodeStatus::Dead, now);
                }
                _ => {}
            }
        }
        self.members.retain(|_, s| {
            s.status != NodeStatus::Dead
                || s.status_since.is_none_or(|t| now.duration_since(t) <= DEAD_GC_TIMEOUT)
        });
    }

    /// Build a heartbeat carrying our state and a random sample of the table.
    pub fn heartbeat(&self) -> GossipMessage {
        let all: Vec<&NodeState> = self.members.values().collect();
        let delta = all
            .choose_multiple(&mut rand::thread_rng(), GOSSIP_FANOUT)
            .map(|s| (*s).clone())
            .collect();
        GossipMessage::Heartbeat { from: self.local.clone(), delta }
    }

    pub fn join_message(&self) -> GossipMessage {
        GossipMessage::Join { state: self.local.clone() }
    }
}

fn set_status(state: &mut NodeState, status: NodeStatus, now: Instant) {
    if state.status != status {
        state.status = status;
        state.status_since = Some(now);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(n: u8) -> NodeState {
        let addr = SocketAddr::from(([10, 0, 0, n], 7777));
        NodeState::new(NodeId([n; 16]), addr, NodeCapabilities::default())
    }

    fn with_status(n: u8, status: NodeStatus, incarnation: u64) -> NodeState {
        NodeState { status, incarnation, ..node(n) }
    }

    fn heartbeat(from: NodeState, delta: Vec<NodeState>) -> GossipMessage {
        GossipMessage::Heartbeat { from, delta }
    }

    fn status(m: &ClusterMembership, n: u8) -> Option<NodeStatus> {
        m.get(NodeId([n; 16])).map(|s| s.status)
    }

    const SEC: Duration = Duration::from_secs(1);

    #[test]
    fn join_adds_alive_member_and_ignores_self() {
        let t0 = Instant::now();
        let mut m = ClusterMembership::new(node(1));
        m.handle_message(GossipMessage::Join { state: node(2) }, t0);
        m.handle_message(GossipMessage::Join { state: node(1) }, t0);
        assert_eq!(m.alive_count(), 1);
        assert_eq!(status(&m, 2), Some(NodeStatus::Alive));
        assert!(m.get(m.local_id()).is_none());
    }

    #[test]
    fn heartbeats_keep_a_node_alive() {
        let t0 = Instant::now();
        let mut m = ClusterMembership::new(node(1));
        for s in 0..120 {
            let now = t0 + SEC * s;
            m.handle_message(heartbeat(node(2), vec![]), now);
            m.tick(now);
        }
        assert_eq!(status(&m, 2), Some(NodeStatus::Alive));
    }

    #[test]
    fn silence_goes_suspect_then_dead_then_collected() {
        let t0 = Instant::now();
        let mut m = ClusterMembership::new(node(1));
        m.handle_message(GossipMessage::Join { state: node(2) }, t0);

        m.tick(t0 + SUSPECT_TIMEOUT);
        assert_eq!(status(&m, 2), Some(NodeStatus::Alive), "boundary is exclusive");
        m.tick(t0 + SUSPECT_TIMEOUT + SEC);
        assert_eq!(status(&m, 2), Some(NodeStatus::Suspect));
        m.tick(t0 + DEAD_TIMEOUT);
        assert_eq!(status(&m, 2), Some(NodeStatus::Suspect));

        let died = t0 + DEAD_TIMEOUT + SEC;
        m.tick(died);
        assert_eq!(status(&m, 2), Some(NodeStatus::Dead), "Dead must be observable");
        assert_eq!(m.alive_count(), 0);
        m.tick(died + DEAD_GC_TIMEOUT);
        assert_eq!(status(&m, 2), Some(NodeStatus::Dead));
        m.tick(died + DEAD_GC_TIMEOUT + SEC);
        assert_eq!(status(&m, 2), None);
    }

    #[test]
    fn direct_contact_revives_a_suspect() {
        let t0 = Instant::now();
        let mut m = ClusterMembership::new(node(1));
        m.handle_message(GossipMessage::Join { state: node(2) }, t0);
        m.tick(t0 + SEC * 10);
        assert_eq!(status(&m, 2), Some(NodeStatus::Suspect));
        m.handle_message(GossipMessage::Ack { from: NodeId([2; 16]) }, t0 + SEC * 11);
        assert_eq!(status(&m, 2), Some(NodeStatus::Alive));
        m.tick(t0 + SEC * 15);
        assert_eq!(status(&m, 2), Some(NodeStatus::Alive));
    }

    #[test]
    fn third_party_gossip_does_not_keep_a_silent_node_alive() {
        let t0 = Instant::now();
        let mut m = ClusterMembership::new(node(1));
        m.handle_message(GossipMessage::Join { state: node(2) }, t0);
        m.handle_message(GossipMessage::Join { state: node(3) }, t0);
        // Node 3 keeps reporting node 2 as alive; node 2 itself is silent.
        for s in 1..=40 {
            let now = t0 + SEC * s;
            m.handle_message(heartbeat(node(3), vec![node(2)]), now);
            m.tick(now);
        }
        assert_eq!(status(&m, 2), Some(NodeStatus::Dead));
        assert_eq!(status(&m, 3), Some(NodeStatus::Alive));
    }

    #[test]
    fn worse_status_wins_at_equal_incarnation() {
        let t0 = Instant::now();
        let mut m = ClusterMembership::new(node(1));
        m.handle_message(GossipMessage::Join { state: node(2) }, t0);
        m.handle_message(heartbeat(node(3), vec![with_status(2, NodeStatus::Suspect, 0)]), t0);
        assert_eq!(status(&m, 2), Some(NodeStatus::Suspect));
        // A stale "alive" report at the same incarnation does not undo it.
        m.handle_message(heartbeat(node(3), vec![node(2)]), t0);
        assert_eq!(status(&m, 2), Some(NodeStatus::Suspect));
        // A higher incarnation does.
        m.handle_message(heartbeat(node(3), vec![with_status(2, NodeStatus::Alive, 1)]), t0);
        assert_eq!(status(&m, 2), Some(NodeStatus::Alive));
        assert_eq!(m.get(NodeId([2; 16])).unwrap().incarnation, 1);
    }

    #[test]
    fn local_node_refutes_suspicion() {
        let t0 = Instant::now();
        let mut m = ClusterMembership::new(node(1));
        m.handle_message(heartbeat(node(2), vec![with_status(1, NodeStatus::Suspect, 0)]), t0);
        assert_eq!(m.local().incarnation, 1);
        // An "alive" report about us changes nothing.
        m.handle_message(heartbeat(node(2), vec![with_status(1, NodeStatus::Alive, 5)]), t0);
        assert_eq!(m.local().incarnation, 1);
        match m.heartbeat() {
            GossipMessage::Heartbeat { from, .. } => assert_eq!(from.incarnation, 1),
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn dead_node_needs_a_higher_incarnation_to_rejoin() {
        let t0 = Instant::now();
        let mut m = ClusterMembership::new(node(1));
        m.handle_message(GossipMessage::Join { state: node(2) }, t0);
        m.handle_message(heartbeat(node(3), vec![with_status(2, NodeStatus::Dead, 0)]), t0);
        assert_eq!(status(&m, 2), Some(NodeStatus::Dead));

        m.handle_message(heartbeat(node(2), vec![]), t0);
        m.handle_message(GossipMessage::Ack { from: NodeId([2; 16]) }, t0);
        assert_eq!(status(&m, 2), Some(NodeStatus::Dead));

        m.handle_message(heartbeat(with_status(2, NodeStatus::Alive, 1), vec![]), t0);
        assert_eq!(status(&m, 2), Some(NodeStatus::Alive));
    }

    #[test]
    fn gossip_introduces_unknown_nodes_but_not_tombstones() {
        let t0 = Instant::now();
        let mut m = ClusterMembership::new(node(1));
        let delta = vec![node(3), with_status(4, NodeStatus::Dead, 0)];
        m.handle_message(heartbeat(node(2), delta), t0);
        assert_eq!(status(&m, 3), Some(NodeStatus::Alive));
        assert_eq!(status(&m, 4), None);
        // A node known only by hearsay is suspected if it never makes contact.
        m.tick(t0 + SUSPECT_TIMEOUT + SEC);
        assert_eq!(status(&m, 3), Some(NodeStatus::Suspect));
    }

    #[test]
    fn stale_self_description_does_not_roll_back_incarnation() {
        let t0 = Instant::now();
        let mut m = ClusterMembership::new(node(1));
        m.handle_message(heartbeat(with_status(2, NodeStatus::Alive, 3), vec![]), t0);
        m.handle_message(heartbeat(with_status(2, NodeStatus::Alive, 1), vec![]), t0 + SEC);
        let n = m.get(NodeId([2; 16])).unwrap();
        assert_eq!((n.incarnation, n.status), (3, NodeStatus::Alive));
        assert_eq!(n.last_seen, Some(t0 + SEC));
    }

    #[test]
    fn heartbeat_delta_is_bounded_and_excludes_local() {
        let t0 = Instant::now();
        let mut m = ClusterMembership::new(node(1));
        match m.heartbeat() {
            GossipMessage::Heartbeat { delta, .. } => assert!(delta.is_empty()),
            other => panic!("unexpected {other:?}"),
        }
        for n in 2..=9 {
            m.handle_message(GossipMessage::Join { state: node(n) }, t0);
        }
        match m.heartbeat() {
            GossipMessage::Heartbeat { from, delta } => {
                assert_eq!(from.id, m.local_id());
                assert_eq!(delta.len(), GOSSIP_FANOUT);
                assert!(delta.iter().all(|s| s.id != m.local_id()));
            }
            other => panic!("unexpected {other:?}"),
        }
    }
}
