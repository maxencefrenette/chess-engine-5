use candle_core::{Result, Tensor};
use candle_nn::{Init, Linear, Module, VarBuilder, linear};

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
pub enum GateConfig {
    Enabled { width: std::num::NonZeroUsize },
    Disabled {},
}

pub(super) struct ChannelGate {
    hidden: Linear,
    output: Linear,
}

impl ChannelGate {
    pub(super) fn new(vb: VarBuilder, width: usize, hidden: usize) -> Result<Self> {
        Ok(Self {
            hidden: linear(width, hidden, vb.pp("hidden"))?,
            output: Linear::new(
                vb.get_with_hints((width, hidden), "output", Init::Const(0.))?,
                None,
            ),
        })
    }

    pub(super) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let pooled = x.mean(1)?;
        let gate = self
            .output
            .forward(&self.hidden.forward(&pooled)?.relu()?)?
            .tanh()?
            .affine(1., 1.)?;
        x.broadcast_mul(&gate.unsqueeze(1)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};
    use candle_nn::VarMap;

    #[test]
    fn gate_starts_as_identity_and_scales_squares_per_board() -> Result<()> {
        let device = &Device::Cpu;
        let x = Tensor::new(&[[[1f32, 3.], [3., 1.]], [[2., 4.], [4., 2.]]], device)?;
        let original = x.to_vec3::<f32>()?;
        let vb = VarBuilder::from_varmap(&VarMap::new(), DType::F32, device);
        assert_eq!(
            ChannelGate::new(vb, 2, 1)?.forward(&x)?.to_vec3::<f32>()?,
            original
        );

        let gate = ChannelGate {
            hidden: Linear::new(Tensor::new(&[[1f32, 0.]], device)?, None),
            output: Linear::new(Tensor::new(&[[0.5f32], [-0.5]], device)?, None),
        };
        for (board, result) in original.iter().zip(gate.forward(&x)?.to_vec3::<f32>()?) {
            let mean = (board[0][0] + board[1][0]) / 2.;
            let delta = (0.5 * mean).tanh();
            for (square, out) in board.iter().zip(result) {
                assert!((out[0] - square[0] * (1. + delta)).abs() < 1e-6);
                assert!((out[1] - square[1] * (1. - delta)).abs() < 1e-6);
            }
        }
        Ok(())
    }
}
