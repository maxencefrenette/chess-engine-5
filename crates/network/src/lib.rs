mod attacks;
mod channel_gate;
mod pawn_files;
pub use attacks::AttackMaps;
use channel_gate::ChannelGate;
pub use channel_gate::GateConfig;
pub use pawn_files::InputEncoding;
use pawn_files::PawnFiles;
pub mod checkpoint;
pub mod inference;
pub mod perspective;
pub mod policy_inputs;
pub mod value;

use candle_core::{Result, Tensor};
use candle_nn::{
    Init, LayerNorm, Linear, Module, VarBuilder, layer_norm, linear, linear_no_bias,
    ops::{layer_norm_slow, softmax, softmax_last_dim},
};
use chess_encoding::Board;
use value::{ValueConfig, ValueHead};

pub const SQUARES: usize = 64;
pub const INPUTS: usize = 21;
#[chess_config::toml_config]
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct ModelConfig {
    pub perspective: perspective::Perspective,
    #[serde(alias = "attack_maps")]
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
    fn dtype(self) -> candle_core::DType {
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
    compression: usize,
    hidden: usize,
    head_width: usize,
}

impl SmolgenConfig {
    fn dimensions(self) -> Option<SmolgenDimensions> {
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

    fn validate(self) -> Result<()> {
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

fn normalize(norm: &LayerNorm, x: &Tensor) -> Result<Tensor> {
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

struct Smolgen {
    head_width: usize,
    compress: Linear,
    mix: Linear,
    mix_norm: LayerNorm,
    heads: Linear,
    head_norm: LayerNorm,
}

impl Smolgen {
    fn new(vb: VarBuilder, config: ModelConfig, dimensions: SmolgenDimensions) -> Result<Self> {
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

    fn forward(&self, x: &Tensor, projection: &Linear, config: ModelConfig) -> Result<Tensor> {
        let batch = x.dim(0)?;
        let compressed = self.compress.forward(x)?.flatten_from(1)?;
        let mixed = normalize(&self.mix_norm, &self.mix.forward(&compressed)?.silu()?)?;
        let heads = normalize(&self.head_norm, &self.heads.forward(&mixed)?.silu()?)?;
        projection
            .forward(&heads.reshape((batch, config.heads, self.head_width))?)?
            .reshape((batch, config.heads, SQUARES, SQUARES))
    }
}

fn attention_probabilities(scores: &Tensor, bias: Option<&Tensor>, scale: f64) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    if let Some(bias) = bias
        && scores.device().is_cuda()
        && scores.dtype() == candle_core::DType::BF16
        && !scores.track_op()
        && !bias.track_op()
    {
        return scores.apply_op2_no_bwd(bias, &inference::cuda::BiasSoftmax(scale as f32));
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
        return raw.apply_op2_no_bwd(bias, &inference::cuda::BiasReluSquare);
    }
    layer.forward(x)?.relu()?.sqr()
}

struct Block {
    qkv: Linear,
    attention_out: Linear,
    attention_norm: LayerNorm,
    expand: Linear,
    contract: Linear,
    ffn_norm: LayerNorm,
    smolgen: Option<Smolgen>,
}

impl Block {
    fn new(vb: VarBuilder, config: ModelConfig) -> Result<Self> {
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
                .map(|dims| Smolgen::new(vb.pp("smolgen"), config, dims))
                .transpose()?,
        })
    }

    fn forward(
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

pub struct Net {
    config: ModelConfig,
    input: Linear,
    pawn_file: Option<PawnFiles>,
    square: Tensor,
    layers: Vec<Block>,
    gate: Option<ChannelGate>,
    smolgen_projection: Option<Linear>,
    policy_query: Linear,
    policy_key: Linear,
    promotion: Linear,
    value: ValueHead,
}

impl Net {
    pub fn new(vb: VarBuilder, config: ModelConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            input: linear(config.input_channels(), config.width, vb.pp("input"))?,
            pawn_file: PawnFiles::new(vb.clone(), config)?,
            square: vb.get_with_hints(
                (SQUARES, config.width),
                "square",
                Init::Randn {
                    mean: 0.0,
                    stdev: 0.02,
                },
            )?,
            layers: (0..config.layers)
                .map(|i| {
                    let block = if i > 0 && matches!(config.smolgen, SmolgenConfig::Shared(_)) {
                        ModelConfig {
                            smolgen: SmolgenConfig::Disabled {},
                            ..config
                        }
                    } else {
                        config
                    };
                    Block::new(vb.pp("blocks").pp(i), block)
                })
                .collect::<Result<_>>()?,
            gate: match config.gate {
                GateConfig::Disabled {} => None,
                GateConfig::Enabled { width } | GateConfig::Affine { width } => {
                    Some(ChannelGate::new(
                        vb.pp("gate"),
                        config.width,
                        width.get(),
                        matches!(config.gate, GateConfig::Affine { .. }),
                    )?)
                }
            },
            smolgen_projection: config
                .smolgen
                .dimensions()
                .map(|dims| {
                    linear_no_bias(
                        dims.head_width,
                        SQUARES * SQUARES,
                        vb.pp("smolgen_projection"),
                    )
                })
                .transpose()?,
            policy_query: linear(config.width, config.policy_width, vb.pp("policy_query"))?,
            policy_key: linear(config.width, config.policy_width, vb.pp("policy_key"))?,
            promotion: linear_no_bias(config.policy_width, 4, vb.pp("promotion"))?,
            value: ValueHead::new(vb, config)?,
        })
    }

    pub fn forward(
        &self,
        position: &Tensor,
        move_index: &Tensor,
        promotion_index: &Tensor,
        promotes: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let (policy, value, _) =
            self.forward_with_features(position, move_index, promotion_index, promotes)?;
        Ok((policy, value))
    }

    fn forward_with_features(
        &self,
        position: &Tensor,
        move_index: &Tensor,
        promotion_index: &Tensor,
        promotes: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let encoded = self.encode(position)?;
        let policy = self.legal_policy(&encoded, move_index, promotion_index, promotes)?;
        let wdl = self.value.logits(&encoded)?;
        Ok((policy, wdl, encoded))
    }

    fn encode(&self, position: &Tensor) -> Result<Tensor> {
        let position = position.to_dtype(self.input.weight().dtype())?;
        let mut x = self.input.forward(&position)?.broadcast_add(&self.square)?;
        if let Some(pawns) = &self.pawn_file {
            x = pawns.add(&x, &position)?;
        }
        let mut attention_bias = None;
        for layer in &self.layers {
            if let Some(smolgen) = &layer.smolgen {
                attention_bias = Some(
                    smolgen.forward(
                        &x,
                        self.smolgen_projection
                            .as_ref()
                            .expect("Smolgen projection"),
                        self.config,
                    )?,
                );
            }
            x = layer.forward(&x, attention_bias.as_ref(), self.config)?;
        }
        if let Some(gate) = &self.gate {
            x = gate.forward(&x)?;
        }
        Ok(x)
    }

    fn legal_policy(
        &self,
        x: &Tensor,
        move_index: &Tensor,
        promotion_index: &Tensor,
        promotes: &Tensor,
    ) -> Result<Tensor> {
        self.policy_from_scores(x, promotion_index, promotes, |q, k| {
            q.matmul(&k.transpose(1, 2)?)?
                .affine((self.config.policy_width as f64).sqrt().recip(), 0.)?
                .flatten_from(1)?
                .gather(move_index, 1)
        })
    }

    fn policy_from_scores(
        &self,
        x: &Tensor,
        promotion_index: &Tensor,
        promotes: &Tensor,
        legal_scores: impl FnOnce(&Tensor, &Tensor) -> Result<Tensor>,
    ) -> Result<Tensor> {
        let q = self.policy_query.forward(x)?;
        let k = self.policy_key.forward(x)?;
        let legal = legal_scores(&q, &k)?;
        let offsets = self
            .promotion
            .forward(&k)?
            .flatten_from(1)?
            .gather(promotion_index, 1)?;
        &legal + (&offsets * promotes.to_dtype(offsets.dtype())?)?
    }
}

/// Append 64 square tokens from the v1 packed-board representation.
pub fn encode_position(
    output: &mut Vec<f32>,
    snapshot: &Board,
    black_to_move: bool,
    attack_maps: AttackMaps,
) {
    let channels = attack_maps.channels();
    let masks = if channels == 0 {
        [0; 14]
    } else {
        attacks::features(snapshot, black_to_move)
    };
    for square in 0..SQUARES {
        let piece = snapshot.piece(square);
        let mut token = [0.; INPUTS];
        token[piece as usize] = 1.;
        token[13] = f32::from(black_to_move);
        for bit in 0..4 {
            token[14 + bit] = f32::from((snapshot.castling() >> bit) & 1);
        }
        token[18] = f32::from(snapshot.ep_square() as usize == square);
        token[19] = f32::from(snapshot.halfmove_clock()) / 100.;
        token[20] = f32::from(snapshot.repetitions()) - 1.;
        output.extend(token);
        output.extend(
            masks[..channels]
                .iter()
                .map(|&mask| ((mask >> square) & 1) as f32),
        );
    }
}

pub fn move_indices(mv: u16) -> (u32, u32, f32) {
    let (from, to, promotion) = chess_encoding::unpack_move(mv);
    let (from, to, promotion) = (u32::from(from), u32::from(to), u32::from(promotion));
    (
        from * 64 + to,
        to * 4 + promotion.saturating_sub(1),
        f32::from(promotion != 0),
    )
}
