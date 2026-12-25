//! Predict the next root WDL from the current position and played move during training.
use candle_core::{Device, Result, Tensor};
use candle_nn::{Linear, Module, VarBuilder, linear, ops::log_softmax};
use std::collections::HashMap;

pub struct Afterstate {
    played: u16,
    wdl: [f32; 3],
}

pub fn targets(selected: &[chess_data::Row]) -> Vec<Option<Afterstate>> {
    let lookup: HashMap<_, _> = selected
        .iter()
        .map(|r| ((r.game_id, r.position.ply), &r.position))
        .collect();
    selected
        .iter()
        .map(|r| {
            let next = r.position.ply.checked_add(1)?;
            // Move coordinates use the parent board's frame. WDL is from the child's side to move.
            let mask = chess_network::perspective::move_mask(!r.position.ply.is_multiple_of(2));
            let child = lookup.get(&(r.game_id, next))?;
            Some(Afterstate {
                wdl: child.root_wdl(),
                played: r.position.played_move() ^ mask,
            })
        })
        .collect()
}

pub struct Targets {
    wdl: Tensor,
    from: Tensor,
    to: Tensor,
    promo: Tensor,
    count: usize,
}

impl Targets {
    pub fn batch<'a>(
        rows: impl ExactSizeIterator<Item = Option<&'a Afterstate>>,
        device: &Device,
    ) -> Result<Option<Self>> {
        let size = rows.len();
        let mut from = vec![0u32; size];
        let mut to = from.clone();
        let mut promo = vec![0f32; size * 5];
        let mut wdl = vec![0f32; size * 3];
        let mut count = 0;
        for (i, afterstate) in rows.enumerate() {
            let Some(afterstate) = afterstate else {
                continue;
            };
            wdl[i * 3..i * 3 + 3].copy_from_slice(&afterstate.wdl);
            count += 1;
            let (src, dst, promotion) = chess_encoding::unpack_move(afterstate.played);
            from[i] = (i * 64 + usize::from(src)) as u32;
            to[i] = (i * 64 + usize::from(dst)) as u32;
            promo[i * 5 + usize::from(promotion)] = 1.;
        }
        if count == 0 {
            return Ok(None);
        }
        Ok(Some(Self {
            wdl: Tensor::from_vec(wdl, (size, 3), device)?,
            from: Tensor::from_vec(from, size, device)?,
            to: Tensor::from_vec(to, size, device)?,
            promo: Tensor::from_vec(promo, (size, 5), device)?,
            count,
        }))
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
            .affine(-1. / target.count as f64, 0.)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Var};
    use candle_nn::VarMap;
    #[test]
    fn afterstate_targets_preserve_child_wdl_and_use_parent_move_coordinates() {
        let rows: Vec<_> = (0..3)
            .map(|ply| chess_data::Row {
                game_id: 0,
                value: 0,
                generation_ns_per_position: 1,
                position: chess_data::Position::new(
                    ply,
                    chess_encoding::Board::empty(0, 64, 0, 1).unwrap(),
                    vec![(6 | 21 << 6, 800)],
                    [12 | 28 << 6, 52 | 36 << 6, 6 | 21 << 6][ply as usize],
                    [0., 0.5, -0.5][ply as usize],
                    0.5,
                )
                .unwrap(),
            })
            .collect();
        let targets = targets(&rows);
        let white = targets[0].as_ref().unwrap();
        let black = targets[1].as_ref().unwrap();
        assert_eq!(white.wdl, [0., 0.5, 0.5]);
        assert_eq!(black.wdl, [0.5, 0.5, 0.]);
        assert_eq!(white.played, 12 | 28 << 6);
        assert!(targets[2].is_none());
    }

    #[test]
    fn targets_train_the_parent_features_and_ignore_missing_rows() -> Result<()> {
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
        let batch = Targets::batch([Some(&afterstate), None].into_iter(), device)?.unwrap();
        let features = Var::rand(0f32, 1., (2, 64, 8), device)?;
        let grads = head.loss(&features, &batch)?.backward()?;
        let grad = grads.get(&features).unwrap();
        assert!(grad.get(0)?.abs()?.sum_all()?.to_scalar::<f32>()? > 0.);
        assert_eq!(grad.get(1)?.abs()?.sum_all()?.to_scalar::<f32>()?, 0.);
        Ok(())
    }
}
