//! Predict the next root WDL from the current position during training.
use candle_core::{Result, Tensor};
use candle_nn::{Linear, Module, VarBuilder, linear, ops::log_softmax};

pub struct Head {
    hidden: Linear,
    value: Linear,
}

impl Head {
    pub fn new(vb: VarBuilder, width: usize, hidden: usize) -> Result<Self> {
        Ok(Self {
            value: linear(hidden, 3, vb.pp("afterstate"))?,
            hidden: linear(width, hidden, vb.pp("hidden"))?,
        })
    }
    pub fn loss(&self, encoded: &Tensor, target: &Tensor) -> Result<Tensor> {
        let context = encoded.mean(1)?;
        let features = self.hidden.forward(&context)?.relu()?;
        (log_softmax(&self.value.forward(&features)?, 1)? * target)?
            .sum_all()?
            .affine(-1. / encoded.dim(0)? as f64, 0.)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device, Var};
    use candle_nn::VarMap;
    #[test]
    fn afterstate_loss_reaches_parent_features() -> Result<()> {
        let device = &Device::Cpu;
        let params = VarMap::new();
        let vb = VarBuilder::from_varmap(&params, DType::F32, device);
        // Keep every ReLU active when testing gradients through the pooled features.
        vb.pp("hidden")
            .get_with_hints(8, "bias", candle_nn::Init::Const(8.))?;
        let head = Head::new(vb, 8, 8)?;
        let batch = Tensor::new(&[[0f32, 1., 0.], [0f32, 1., 0.]], device)?;
        let features = Var::rand(0f32, 1., (2, 64, 8), device)?;
        let grads = head.loss(&features, &batch)?.backward()?;
        let grad = grads.get(&features).unwrap();
        assert!(grad.get(0)?.abs()?.sum_all()?.to_scalar::<f32>()? > 0.);
        assert!(grad.get(1)?.abs()?.sum_all()?.to_scalar::<f32>()? > 0.);
        Ok(())
    }
}
