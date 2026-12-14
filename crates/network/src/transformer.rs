use candle_core::{Result, Tensor};
use candle_nn::{
    LayerNorm, Linear, Module, VarBuilder, layer_norm, linear,
    ops::{layer_norm_slow, softmax, softmax_last_dim},
};

use crate::{ModelConfig, SQUARES, SmolgenConfig, smolgen::Smolgen};

pub(crate) fn normalize(norm: &LayerNorm, x: &Tensor) -> Result<Tensor> {
    if !x.track_op() && !norm.weight().track_op() {
        return norm.forward(x);
    }
    // Candle's fused LayerNorm uses a forward-only custom op.
    layer_norm_slow(
        x,
        norm.weight(),
        norm.bias().expect("affine layer norm"),
        norm.eps() as f32,
    )
}

fn attention_probabilities(scores: &Tensor, bias: Option<&Tensor>, scale: f64) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    if let Some(bias) = bias
        && scores.device().is_cuda()
        && scores.dtype() == candle_core::DType::BF16
        && !scores.track_op()
        && !bias.track_op()
    {
        return scores.apply_op2_no_bwd(bias, &crate::inference::cuda::BiasSoftmax(scale as f32));
    }
    let scores = scores.affine(scale, 0.)?;
    let logits = match bias {
        Some(bias) => (&scores + bias)?,
        None => scores,
    };
    if logits.track_op() {
        softmax(&logits, 3)
    } else {
        softmax_last_dim(&logits)
    }
}

fn squared_relu_expansion(layer: &Linear, x: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    if let Some(bias) = layer.bias()
        && x.device().is_cuda()
        && x.dtype() == candle_core::DType::BF16
        && !x.track_op()
        && !layer.weight().track_op()
        && !bias.track_op()
    {
        let raw = Linear::new(layer.weight().clone(), None).forward(x)?;
        return raw.apply_op2_no_bwd(bias, &crate::inference::cuda::BiasReluSquare);
    }
    layer.forward(x)?.relu()?.sqr()
}

pub(crate) struct Block {
    qkv: Linear,
    attention_out: Linear,
    attention_norm: LayerNorm,
    expand: Linear,
    contract: Linear,
    ffn_norm: LayerNorm,
    pub(crate) smolgen: Option<Smolgen>,
}

impl Block {
    pub(crate) fn new(vb: VarBuilder, config: ModelConfig, index: usize) -> Result<Self> {
        Ok(Self {
            qkv: linear(config.width, 3 * config.width, vb.pp("qkv"))?,
            attention_out: linear(config.width, config.width, vb.pp("attention_out"))?,
            attention_norm: layer_norm(config.width, 1e-5, vb.pp("attention_norm"))?,
            expand: linear(config.width, config.ffn_width, vb.pp("expand"))?,
            contract: linear(config.ffn_width, config.width, vb.pp("contract"))?,
            ffn_norm: layer_norm(config.width, 1e-5, vb.pp("ffn_norm"))?,
            smolgen: config
                .smolgen
                .dimensions()
                .filter(|_| index == 0 || !matches!(config.smolgen, SmolgenConfig::Shared(_)))
                .map(|dims| Smolgen::new(vb.pp("smolgen"), config, dims))
                .transpose()?,
        })
    }

    pub(crate) fn forward(
        &self,
        x: &Tensor,
        attention_bias: Option<&Tensor>,
        config: ModelConfig,
    ) -> Result<Tensor> {
        let batch = x.dim(0)?;
        let qkv = self.qkv.forward(x)?;
        let head_width = config.width / config.heads;
        let (q, k, v) = if qkv.device().is_cuda() && !qkv.track_op() {
            let packed = qkv
                .reshape((batch, SQUARES, 3, config.heads, head_width))?
                .permute([2, 0, 3, 1, 4])?
                .contiguous()?;
            (packed.get(0)?, packed.get(1)?, packed.get(2)?)
        } else {
            let heads = |part| -> Result<Tensor> {
                qkv.narrow(2, part * config.width, config.width)?
                    .reshape((batch, SQUARES, config.heads, head_width))?
                    .transpose(1, 2)?
                    .contiguous()
            };
            (heads(0)?, heads(1)?, heads(2)?)
        };
        let scores = q.matmul(&k.transpose(2, 3)?)?;
        let probs =
            attention_probabilities(&scores, attention_bias, (head_width as f64).sqrt().recip())?;
        let attention =
            probs
                .matmul(&v)?
                .transpose(1, 2)?
                .reshape((batch, SQUARES, config.width))?;
        let x = normalize(
            &self.attention_norm,
            &(x + self.attention_out.forward(&attention)?)?,
        )?;
        let ff = self
            .contract
            .forward(&squared_relu_expansion(&self.expand, &x)?)?;
        normalize(&self.ffn_norm, &(&x + &ff)?)
    }
}
