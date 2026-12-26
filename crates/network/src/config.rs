use crate::{AttackMaps, GateConfig, INPUTS, value::ValueConfig};
use candle_core::Result;

#[chess_config::toml_config]
#[derive(Clone, Copy, Debug, serde::Serialize, chess_config::Compare)]
#[scope(model)]
pub struct ModelConfig {
    #[effects(training_speed, inference_speed)]
    pub attack_maps: AttackMaps,
    #[effects(training_speed, inference_speed)]
    pub width: usize,
    #[effects(training_speed, inference_speed)]
    pub heads: usize,
    #[effects(training_speed, inference_speed)]
    pub layers: usize,
    #[effects(training_speed, inference_speed)]
    pub gate: GateConfig,
    #[effects(training_speed, inference_speed)]
    pub ffn_width: usize,
    #[effects(training_speed, inference_speed)]
    pub policy_width: usize,
    #[effects(training_speed, inference_speed)]
    pub smolgen: SmolgenConfig,
    #[effects(nested)]
    pub value: ValueConfig,
}

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum InferencePrecision {
    F32,
    Bf16,
}

#[chess_config::toml_config]
#[derive(Clone, Copy, Debug, serde::Serialize, chess_config::Compare)]
#[scope(inference)]
pub struct InferenceConfig {
    #[effects(inference_speed)]
    pub precision: InferencePrecision,
}

impl InferencePrecision {
    pub(crate) fn dtype(self) -> candle_core::DType {
        match self {
            Self::F32 => candle_core::DType::F32,
            Self::Bf16 => candle_core::DType::BF16,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
pub enum SmolgenConfig {
    Enabled(SmolgenDimensions),
    Shared(SmolgenDimensions),
    Disabled {},
}

#[chess_config::toml_config]
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct SmolgenDimensions {
    pub(crate) compression: usize,
    pub(crate) hidden: usize,
    pub(crate) head_width: usize,
}

impl SmolgenConfig {
    pub(crate) fn dimensions(self) -> Option<SmolgenDimensions> {
        match self {
            Self::Enabled(dims) | Self::Shared(dims) => Some(dims),
            Self::Disabled {} => None,
        }
    }
}

impl ModelConfig {
    pub fn input_channels(self) -> usize {
        INPUTS + self.attack_maps.channels()
    }

    pub(crate) fn validate(self) -> Result<()> {
        if [
            self.width,
            self.heads,
            self.layers,
            self.ffn_width,
            self.policy_width,
        ]
        .contains(&0)
            || !self.width.is_multiple_of(self.heads)
        {
            candle_core::bail!(
                "model dimensions must be positive and width must be divisible by heads"
            );
        }
        if let Some(SmolgenDimensions {
            compression,
            hidden,
            head_width,
        }) = self.smolgen.dimensions()
            && [compression, hidden, head_width].contains(&0)
        {
            candle_core::bail!("Smolgen dimensions must be positive");
        }
        Ok(())
    }
}
