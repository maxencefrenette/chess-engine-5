use std::{num::NonZeroUsize, path::PathBuf};

use chess_network::ModelConfig;

#[chess_config::toml_config]
#[derive(serde::Serialize)]
pub struct Config {
    pub(crate) output_dir: PathBuf,
    pub device: chess_config::DeviceConfig,
    pub(crate) batch_size: NonZeroUsize,
    pub(crate) optimizer: OptimizerConfig,
    #[range(min = 0.0)]
    pub(crate) reply_weight: f64,
    #[range(min = 0.0)]
    pub(crate) afterstate_weight: f64,
    #[range(min = 0.0)]
    pub(crate) square_policy_weight: f64,
    pub(crate) reply_hidden: NonZeroUsize,
    pub(crate) reply_attention: bool,
    #[range(min = 0.0, max = 1.0)]
    pub(crate) game_length_exponent: f64,
    pub(crate) seed: u64,
    #[range(min_exclusive = 0.0, max = 1.0)]
    pub(crate) value_sample_rate: f64,
    #[range(min = 0.0, max = 1.0)]
    pub(crate) root_wdl_fraction: f64,
    #[range(min_exclusive = 0.0)]
    pub(crate) value_loss_weight: f64,
    pub(crate) sources: Vec<TrainingSource>,
    pub(crate) model: ModelConfig,
}

#[chess_config::toml_config]
#[derive(serde::Serialize)]
pub(crate) struct TrainingSource {
    pub(crate) dataset: PathBuf,
    pub(crate) num_positions: NonZeroUsize,
    #[range(min_exclusive = 0.0)]
    pub(crate) epochs: f64,
}

#[derive(serde::Deserialize, serde::Serialize)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
pub(crate) enum OptimizerConfig {
    Adamw(AdamWConfig),
}

#[chess_config::toml_config]
#[derive(serde::Serialize)]
pub(crate) struct AdamWConfig {
    #[range(min_exclusive = 0.0)]
    pub(crate) learning_rate: f64,
    #[range(min = 0.0, max_exclusive = 1.0)]
    pub(crate) beta1: f64,
    #[range(min = 0.0, max_exclusive = 1.0)]
    pub(crate) beta2: f64,
    #[range(min_exclusive = 0.0)]
    pub(crate) eps: f64,
    #[range(min = 0.0)]
    pub(crate) weight_decay: f64,
    pub(crate) schedule: Schedule,
}

impl From<&AdamWConfig> for candle_nn::ParamsAdamW {
    fn from(config: &AdamWConfig) -> Self {
        Self {
            lr: config.learning_rate,
            beta1: config.beta1,
            beta2: config.beta2,
            eps: config.eps,
            weight_decay: config.weight_decay,
        }
    }
}

#[chess_config::toml_config]
#[derive(serde::Serialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub(crate) enum Schedule {
    Constant {},
    Cosine {
        #[range(min = 0.0, max_exclusive = 1.0)]
        warmup_fraction: f64,
        #[range(min = 0.0, max = 1.0)]
        min_ratio: f64,
    },
}

impl Schedule {
    pub(crate) fn multiplier(&self, step: usize, steps: usize) -> f64 {
        match *self {
            Self::Constant {} => 1.0,
            Self::Cosine {
                warmup_fraction,
                min_ratio,
            } => {
                let warmup = ((steps as f64 * warmup_fraction).round() as usize).min(steps - 1);
                if step < warmup {
                    (step + 1) as f64 / warmup as f64
                } else {
                    let progress = (step - warmup) as f64 / (steps - warmup - 1).max(1) as f64;
                    min_ratio
                        + (1.0 - min_ratio) * (1.0 + (std::f64::consts::PI * progress).cos()) / 2.0
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cosine_schedule_warms_up_and_reaches_its_floor() {
        let schedule = Schedule::Cosine {
            warmup_fraction: 0.05,
            min_ratio: 0.1,
        };
        assert_eq!(schedule.multiplier(0, 100), 0.2);
        assert_eq!(schedule.multiplier(4, 100), 1.0);
        assert_eq!(schedule.multiplier(5, 100), 1.0);
        assert!(schedule.multiplier(50, 100) < 1.0);
        assert!((schedule.multiplier(99, 100) - 0.1).abs() < 1e-12);
    }
}
