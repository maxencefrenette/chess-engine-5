use candle_core::{Result, Tensor};
use candle_nn::{LayerNorm, Linear, Module, VarBuilder, layer_norm, linear, linear_no_bias};

use crate::{ModelConfig, SQUARES, SmolgenDimensions, transformer::normalize};

pub(crate) struct Smolgen {
    head_width: usize,
    compress: Linear,
    mix: Linear,
    mix_norm: LayerNorm,
    heads: Linear,
    head_norm: LayerNorm,
}

impl Smolgen {
    pub(crate) fn new(
        vb: VarBuilder,
        config: ModelConfig,
        dimensions: SmolgenDimensions,
    ) -> Result<Self> {
        let SmolgenDimensions {
            compression,
            hidden,
            head_width,
        } = dimensions;
        let heads_width = config.heads * head_width;
        Ok(Self {
            head_width,
            compress: linear_no_bias(config.width, compression, vb.pp("compress"))?,
            mix: linear(SQUARES * compression, hidden, vb.pp("mix"))?,
            mix_norm: layer_norm(hidden, 1e-5, vb.pp("mix_norm"))?,
            heads: linear(hidden, heads_width, vb.pp("heads"))?,
            head_norm: layer_norm(heads_width, 1e-5, vb.pp("head_norm"))?,
        })
    }

    pub(crate) fn forward(
        &self,
        x: &Tensor,
        projection: &Linear,
        config: ModelConfig,
    ) -> Result<Tensor> {
        let batch = x.dim(0)?;
        let compressed = self.compress.forward(x)?.flatten_from(1)?;
        let mixed = normalize(&self.mix_norm, &self.mix.forward(&compressed)?.silu()?)?;
        let heads = normalize(&self.head_norm, &self.heads.forward(&mixed)?.silu()?)?;
        projection
            .forward(&heads.reshape((batch, config.heads, self.head_width))?)?
            .reshape((batch, config.heads, SQUARES, SQUARES))
    }
}
