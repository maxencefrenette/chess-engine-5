use crate::{GateConfig, INPUTS, InputEncoding, perspective, value::ValueConfig};
use candle_core::Result;

#[chess_config::toml_config]
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct ModelConfig {
    pub perspective: perspective::Perspective,
    pub encoding: InputEncoding,
    pub inference_precision: InferencePrecision,
    pub width: usize,
    pub heads: usize,
    pub layers: usize,
    pub gate: GateConfig,
    pub ffn_width: usize,
    pub policy_width: usize,
    pub smolgen: SmolgenConfig,
    pub value: ValueConfig,
}

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum InferencePrecision {
    F32,
    Bf16,
}

impl InferencePrecision {
    pub(crate) fn dtype(self) -> candle_core::DType {
        match self {
            Self::F32 => candle_core::DType::F32,
            Self::Bf16 => candle_core::DType::BF16,
        }
    }
}

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
pub enum SmolgenConfig {
    Enabled(SmolgenDimensions),
    Shared(SmolgenDimensions),
    Disabled {},
}

#[chess_config::toml_config]
#[derive(Clone, Copy, Debug, serde::Serialize)]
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
        INPUTS + self.encoding.maps().channels()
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
