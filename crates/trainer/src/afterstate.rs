//! Predict the next root WDL from the current position and played move during training.
use candle_core::{Device, Result, Tensor};
use candle_nn::{Linear, Module, VarBuilder, linear, ops::log_softmax};

pub struct Afterstate {
    pub played: u16,
    pub wdl: [f32; 3],
}

pub struct Targets {
    wdl: Tensor,
    from: Tensor,
    to: Tensor,
    promo: Tensor,
}

impl Targets {
    pub fn batch<'a>(
        rows: impl ExactSizeIterator<Item = &'a Afterstate>,
        device: &Device,
    ) -> Result<Self> {
        let size = rows.len();
        let mut from = vec![0u32; size];
        let mut to = from.clone();
        let mut promo = vec![0f32; size * 5];
        let mut wdl = vec![0f32; size * 3];
        for (i, afterstate) in rows.enumerate() {
            wdl[i * 3..i * 3 + 3].copy_from_slice(&afterstate.wdl);
            let (src, dst, promotion) = chess_encoding::unpack_move(afterstate.played);
            from[i] = (i * 64 + usize::from(src)) as u32;
            to[i] = (i * 64 + usize::from(dst)) as u32;
            promo[i * 5 + usize::from(promotion)] = 1.;
        }
        Ok(Self {
            wdl: Tensor::from_vec(wdl, (size, 3), device)?,
            from: Tensor::from_vec(from, size, device)?,
            to: Tensor::from_vec(to, size, device)?,
            promo: Tensor::from_vec(promo, (size, 5), device)?,
        })
    }
}

pub struct Head {
    hidden: Linear,
    value: Linear,
}

impl Head {
    pub fn new(vb: VarBuilder, width: usize, hidden: usize) -> Result<Self> {
        Ok(Self {
            value: linear(hidden, 3, vb.pp("afterstate"))?,
            hidden: linear(3 * width + 5, hidden, vb.pp("hidden"))?,
        })
    }
    pub fn loss(&self, encoded: &Tensor, target: &Targets) -> Result<Tensor> {
        let flat = encoded.flatten(0, 1)?;
        let from = flat.index_select(&target.from, 0)?;
        let to = flat.index_select(&target.to, 0)?;
        let pooled = encoded.mean(1)?;
        let context = Tensor::cat(&[&pooled, &from, &to, &target.promo], 1)?;
        let features = self.hidden.forward(&context)?.relu()?;
        (log_softmax(&self.value.forward(&features)?, 1)? * &target.wdl)?
            .sum_all()?
            .affine(-1. / encoded.dim(0)? as f64, 0.)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Var};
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
        let afterstate = Afterstate {
            wdl: [0., 1., 0.],
            played: 12 | (28 << 6),
        };
        let batch = Targets::batch([&afterstate, &afterstate].into_iter(), device)?;
        let features = Var::rand(0f32, 1., (2, 64, 8), device)?;
        let grads = head.loss(&features, &batch)?.backward()?;
        let grad = grads.get(&features).unwrap();
        assert!(grad.get(0)?.abs()?.sum_all()?.to_scalar::<f32>()? > 0.);
        assert!(grad.get(1)?.abs()?.sum_all()?.to_scalar::<f32>()? > 0.);
        Ok(())
    }
}
