use candle_core::{Result, Tensor};
use candle_nn::{Linear, Module, VarBuilder, linear, linear_no_bias};

use crate::ModelConfig;

pub(crate) struct PolicyHead {
    width: usize,
    query: Linear,
    key: Linear,
    promotion: Linear,
}

impl PolicyHead {
    pub(crate) fn new(vb: VarBuilder, config: ModelConfig) -> Result<Self> {
        Ok(Self {
            width: config.policy_width,
            query: linear(config.width, config.policy_width, vb.pp("policy_query"))?,
            key: linear(config.width, config.policy_width, vb.pp("policy_key"))?,
            promotion: linear_no_bias(config.policy_width, 4, vb.pp("promotion"))?,
        })
    }

    pub(crate) fn logits(
        &self,
        x: &Tensor,
        move_index: &Tensor,
        promotion_index: &Tensor,
        promotes: &Tensor,
    ) -> Result<Tensor> {
        self.logits_with_scores(x, promotion_index, promotes, |q, k| {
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
        promotes: &Tensor,
        legal_scores: impl FnOnce(&Tensor, &Tensor) -> Result<Tensor>,
    ) -> Result<Tensor> {
        let q = self.query.forward(x)?;
        let k = self.key.forward(x)?;
        let legal = legal_scores(&q, &k)?;
        let offsets = self
            .promotion
            .forward(&k)?
            .flatten_from(1)?
            .gather(promotion_index, 1)?;
        &legal + (&offsets * promotes.to_dtype(offsets.dtype())?)?
    }
}
