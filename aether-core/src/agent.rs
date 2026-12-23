//! Agent identity.

/// Compact 8-byte identifier. Upper 4 bytes = class; lower 4 bytes = instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct AgentId(pub u64);

impl AgentId {
    /// The control plane itself (aetherd).
    pub const SYSTEM: Self = Self(0x0000_0000_0000_0001);

    pub const fn new(class: u32, instance: u32) -> Self {
        Self(((class as u64) << 32) | instance as u64)
    }

    #[inline]
    pub const fn class(self) -> u32 {
        (self.0 >> 32) as u32
    }

    #[inline]
    pub const fn instance(self) -> u32 {
        self.0 as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn class_and_instance_round_trip() {
        let id = AgentId::new(7, 42);
        assert_eq!(id.class(), 7);
        assert_eq!(id.instance(), 42);
        assert_eq!(AgentId::SYSTEM.class(), 0);
        assert_eq!(AgentId::SYSTEM.instance(), 1);
    }
}
