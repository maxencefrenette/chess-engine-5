use candle_core::{Result, Tensor};
use candle_nn::{Init, Linear, Module, VarBuilder, linear};

use crate::ModelConfig;

pub(crate) struct PolicyHead {
    width: usize,
    query: Linear,
    key: Linear,
    promotion_bias: Tensor,
}

impl PolicyHead {
    pub(crate) fn new(vb: VarBuilder, config: ModelConfig) -> Result<Self> {
        Ok(Self {
            width: config.policy_width,
            query: linear(config.width, config.policy_width, vb.pp("policy_query"))?,
            key: linear(config.width, config.policy_width, vb.pp("policy_key"))?,
            promotion_bias: vb.get_with_hints(5, "promotion_bias", Init::Const(0.))?,
        })
    }

    pub(crate) fn logits(
        &self,
        x: &Tensor,
        move_index: &Tensor,
        promotion_index: &Tensor,
    ) -> Result<Tensor> {
        self.logits_with_scores(x, promotion_index, |q, k| {
            q.matmul(&k.transpose(1, 2)?)?
                .affine((self.width as f64).sqrt().recip(), 0.)?
                .flatten_from(1)?
                .gather(move_index, 1)
        })
    }

    pub(crate) fn logits_with_scores(
        &self,
        x: &Tensor,
        promotion_index: &Tensor,
        legal_scores: impl FnOnce(&Tensor, &Tensor) -> Result<Tensor>,
    ) -> Result<Tensor> {
        let q = self.query.forward(x)?;
        let k = self.key.forward(x)?;
        let legal = legal_scores(&q, &k)?;
        // Index zero is the shared offset for moves without a promotion.
        let offsets = self
            .promotion_bias
            .index_select(&promotion_index.flatten_all()?, 0)?
            .reshape(legal.shape())?;
        legal + offsets
    }
}
