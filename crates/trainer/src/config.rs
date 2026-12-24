use std::{num::NonZeroUsize, path::PathBuf};

use chess_network::{InferenceConfig, ModelConfig};

#[chess_config::toml_config]
#[derive(serde::Serialize)]
pub struct Recipe {
    pub model: ModelConfig,
    pub training: TrainingConfig,
    pub inference: InferenceConfig,
}

#[chess_config::toml_config]
#[derive(serde::Serialize, chess_config::Compare)]
#[scope(training)]
pub struct TrainingConfig {
    #[effects(training_speed)]
    pub(crate) batch_size: NonZeroUsize,
    #[effects(nested)]
    pub(crate) optimizer: AdamWConfig,
    #[range(min = 0.0)]
    #[effects(training_speed)]
    pub(crate) reply_weight: f64,
    #[range(min = 0.0)]
    #[effects(training_speed)]
    pub(crate) afterstate_weight: f64,
    #[range(min = 0.0)]
    #[effects(training_speed)]
    pub(crate) square_policy_weight: f64,
    #[effects(training_speed)]
    pub(crate) reply_hidden: NonZeroUsize,
    #[range(min = 0.0, max = 1.0)]
    #[effects(changes_loss)]
    pub(crate) root_wdl_fraction: f64,
    #[range(min_exclusive = 0.0)]
    #[effects(changes_loss)]
    pub(crate) value_loss_weight: f64,
    #[effects(none)]
    pub num_positions: NonZeroUsize,
    #[effects(evaluation_only)]
    pub evaluation_source: String,
    #[effects(nested)]
    pub sources: chess_config::Sources<TrainingSource>,
}

#[chess_config::toml_config]
#[derive(serde::Serialize, PartialEq, Clone, chess_config::Compare)]
#[scope(training)]
pub struct TrainingSource {
    #[effects(training_speed)]
    pub dataset: PathBuf,
    #[effects(none)]
    #[range(min_exclusive = 0.0, max = 1.0)]
    pub proportion: f64,
    #[range(min_exclusive = 0.0)]
    #[effects(none)]
    pub epochs: f64,
}

#[chess_config::toml_config]
#[derive(serde::Serialize, chess_config::Compare)]
#[scope(training)]
pub(crate) struct AdamWConfig {
    #[range(min_exclusive = 0.0)]
    #[effects(none)]
    pub(crate) learning_rate: f64,
    #[range(min = 0.0, max_exclusive = 1.0)]
    #[effects(none)]
    pub(crate) beta1: f64,
    #[range(min = 0.0, max_exclusive = 1.0)]
    #[effects(none)]
    pub(crate) beta2: f64,
    #[range(min_exclusive = 0.0)]
    #[effects(none)]
    pub(crate) eps: f64,
    #[range(min = 0.0)]
    #[effects(none)]
    pub(crate) weight_decay: f64,
    #[effects(none)]
    pub(crate) schedule: Schedule,
}

impl TrainingConfig {
    pub(crate) fn evaluation_index(&self) -> crate::data::Result<usize> {
        self.sources
            .get_index_of(&self.evaluation_source)
            .ok_or_else(|| format!("unknown evaluation_source '{}'", self.evaluation_source).into())
    }

    pub fn validate_sources(&self) -> crate::data::Result<()> {
        self.evaluation_index()?;
        let mut total = 0.;
        for source in self.sources.values() {
            if self.positions(source) == 0 {
                return Err("each source needs at least one training position".into());
            }
            total += source.proportion;
        }
        if (total - 1.).abs() > 1e-9 {
            return Err("source proportions must sum to one".into());
        }
        Ok(())
    }

    pub(crate) fn positions(&self, source: &TrainingSource) -> usize {
        (self.num_positions.get() as f64 * source.proportion).round() as usize
    }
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
#[derive(serde::Serialize, PartialEq)]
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
