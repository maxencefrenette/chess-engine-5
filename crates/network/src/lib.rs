mod attacks;
mod channel_gate;
pub mod checkpoint;
mod config;
pub mod inference;
mod pawn_files;
pub mod perspective;
mod policy;
pub mod policy_inputs;
mod smolgen;
mod transformer;
pub mod value;

pub use attacks::AttackMaps;
pub use channel_gate::GateConfig;
pub use config::{InferencePrecision, ModelConfig, SmolgenConfig, SmolgenDimensions};
pub use pawn_files::InputEncoding;
pub use policy_inputs::{encode_position, move_indices};

use candle_core::{Result, Tensor};
use candle_nn::{Init, Linear, Module, VarBuilder, linear, linear_no_bias};
use channel_gate::ChannelGate;
use pawn_files::PawnFiles;
use policy::PolicyHead;
use transformer::Block;
use value::ValueHead;

pub const SQUARES: usize = 64;
pub const INPUTS: usize = 21;

pub struct Net {
    config: ModelConfig,
    input: Linear,
    pawn_file: Option<PawnFiles>,
    square: Tensor,
    layers: Vec<Block>,
    gate: Option<ChannelGate>,
    smolgen_projection: Option<Linear>,
    policy: PolicyHead,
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
                .map(|i| Block::new(vb.pp("blocks").pp(i), config, i))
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
            policy: PolicyHead::new(vb.clone(), config)?,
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
        let policy = self
            .policy
            .logits(&encoded, move_index, promotion_index, promotes)?;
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
}
