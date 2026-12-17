// Modified by bouquins (see chroma/NOTICE): removed the Kubernetes provider.
use super::config::MemberlistProviderConfig;
use async_trait::async_trait;
use chroma_config::registry::Registry;
use chroma_config::Configurable;
use chroma_error::{ChromaError, ErrorCodes};
use chroma_system::{Component, ReceiverForMessage};
use serde::{Deserialize, Serialize};
use std::fmt::Debug;
use thiserror::Error;

/* =========== Basic Types ============== */
pub type Memberlist = Vec<Member>;

#[async_trait]
pub trait MemberlistProvider: Component + Configurable<MemberlistProviderConfig> {
    fn subscribe(&mut self, receiver: Box<dyn ReceiverForMessage<Memberlist> + Send>);
}

/// A member in a memberlist represents a kubernetes pod
/// who's been deemed eligible to participate in the memberlist
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Member {
    // The ID of the member
    pub member_id: String,
    // The IP address of the member
    pub member_ip: String,
    // The k8s node name of the member
    pub member_node_name: String,
}

/* =========== CR Provider (removed) ============== */
// bouquins: the Kubernetes custom-resource provider and its kube and
// k8s-openapi dependencies were removed. The type remains so that the
// distributed-mode code compiles, but it can never be built: configuring
// it fails instead of contacting a Kubernetes API server.
#[derive(Debug)]
pub struct CustomResourceMemberlistProvider {
    never: std::convert::Infallible,
}

#[derive(Error, Debug)]
#[error("Memberlist provider unavailable: Kubernetes support was removed")]
pub(crate) struct KubeUnsupportedError;

impl ChromaError for KubeUnsupportedError {
    fn code(&self) -> ErrorCodes {
        ErrorCodes::Unimplemented
    }
}

#[async_trait]
impl Configurable<MemberlistProviderConfig> for CustomResourceMemberlistProvider {
    async fn try_from_config(
        _config: &MemberlistProviderConfig,
        _registry: &Registry,
    ) -> Result<Self, Box<dyn ChromaError>> {
        Err(Box::new(KubeUnsupportedError))
    }
}

impl Component for CustomResourceMemberlistProvider {
    fn get_name() -> &'static str {
        "Custom resource member list provider (unavailable)"
    }

    fn queue_size(&self) -> usize {
        match self.never {}
    }
}

impl MemberlistProvider for CustomResourceMemberlistProvider {
    fn subscribe(&mut self, _receiver: Box<dyn ReceiverForMessage<Memberlist> + Send>) {
        match self.never {}
    }
}

