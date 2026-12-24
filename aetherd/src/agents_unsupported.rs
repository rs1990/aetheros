//! Stand-in for the agent supervisor on systems without Linux namespaces
//! and cgroups. Keeps the portable parts of aetherd buildable and testable
//! on a development machine; every attempt to run an agent is refused.

use std::path::PathBuf;
use std::sync::Arc;

use serde::Serialize;

use crate::events::EventBus;
use crate::manifest::Manifest;

#[derive(Debug)]
pub enum AgentError {
    Invalid(String),
    Conflict(String),
    NotFound,
    Failed(String),
}

#[derive(Clone, Serialize)]
pub struct AgentInfo {
    pub name: String,
}

pub struct Agents;

impl Agents {
    pub fn new(
        _: Arc<EventBus>,
        _: Arc<crate::infer::Inference>,
        _: Arc<crate::store::Store>,
        _: Arc<crate::peers::Peers>,
        _: PathBuf,
        _: PathBuf,
    ) -> std::io::Result<Self> {
        Ok(Self)
    }

    pub fn list(&self) -> Vec<AgentInfo> {
        Vec::new()
    }

    pub fn get(&self, _: &str) -> Option<AgentInfo> {
        None
    }

    pub fn running_count(&self) -> usize {
        0
    }

    pub async fn run(self: &Arc<Self>, manifest: Manifest) -> Result<AgentInfo, AgentError> {
        // Exercise the same validation path as the real supervisor.
        manifest.host_rules().map_err(AgentError::Invalid)?;
        if manifest.name.is_empty() {
            return Err(AgentError::Conflict(String::new()));
        }
        Err(AgentError::Failed("agents can only run on Linux".into()))
    }

    pub async fn run_to_end(
        self: &Arc<Self>,
        manifest: Manifest,
        _: std::time::Duration,
    ) -> Result<crate::services::Finished, AgentError> {
        self.run(manifest).await?;
        Err(AgentError::NotFound)
    }

    pub async fn stop(&self, _: &str) -> Result<AgentInfo, AgentError> {
        Err(AgentError::NotFound)
    }

    pub fn kill_all(&self) {}

    pub fn logs(&self, _: &str, _: u64) -> Result<Vec<u8>, AgentError> {
        Err(AgentError::NotFound)
    }
}
