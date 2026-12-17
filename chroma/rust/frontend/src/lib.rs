// Modified by bouquins (see chroma/NOTICE): removed the HTTP API server (server.rs, ac.rs,
// server_middleware.rs, traced_json.rs, Swagger UI) and its entry points.
pub mod auth;
pub mod config;
#[allow(dead_code)]
pub mod executor;
pub mod get_collection_with_segments_provider;
pub mod impls;
pub mod quota;
mod types;

use chroma_error::ChromaError;
// Re-exported at the crate root: config.rs and impls use crate::CollectionsWithSegmentsProvider.
use get_collection_with_segments_provider::*;

pub use config::{FrontendConfig, ScorecardRule};
pub use impls::Frontend;

pub const CONFIG_PATH_ENV_VAR: &str = "CONFIG_PATH";

#[derive(thiserror::Error, Debug)]
pub enum ScorecardRuleError {
    #[error("Invalid pattern: {0}")]
    InvalidPattern(String),
}

impl ChromaError for ScorecardRuleError {
    fn code(&self) -> chroma_error::ErrorCodes {
        match self {
            ScorecardRuleError::InvalidPattern(_) => chroma_error::ErrorCodes::InvalidArgument,
        }
    }
}
