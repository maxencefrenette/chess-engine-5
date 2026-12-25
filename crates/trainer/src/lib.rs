mod afterstate;
mod batch;
pub mod benchmark;
mod config;
mod data;
mod interleave;
mod metrics;
mod model;
mod packed_adamw;
mod plan;
mod train;

pub use config::{Recipe, TrainingConfig, TrainingSource};
pub use metrics::TrainingResult;
pub use train::run;
