//! Training-only policy and WDL predictions for the position after the recorded move.
use candle_core::{Device, Result, Tensor};
use candle_nn::{Linear, Module, VarBuilder, linear, ops::log_softmax};
use std::collections::HashMap;

pub struct Reply {
    played: u16,
    wdl: [f32; 3],
    moves: Vec<(u16, u16)>,
}

pub fn targets(
    selected: &[chess_data::Row],
    perspective: chess_network::perspective::Perspective,
) -> Vec<Option<Reply>> {
    // Use only selected rows, so every policy we train on incurred its generation charge.
    let lookup: HashMap<_, _> = selected
        .iter()
        .map(|r| ((r.game_id, r.position.ply), &r.position))
        .collect();
    selected
        .iter()
        .map(|r| {
            let next = r.position.ply.checked_add(1)?;
            // Move coordinates use the parent board's frame. WDL is from the child's side to move.
            let mask = perspective.move_mask(!r.position.ply.is_multiple_of(2));
            let child = lookup.get(&(r.game_id, next))?;
            Some(Reply {
                wdl: child.root_wdl(),
                played: r.position.played_move() ^ mask,
                moves: child
                    .policy()
                    .iter()
                    .map(|&(mv, visits)| (mv ^ mask, visits))
                    .collect(),
            })
        })
        .collect()
}

pub struct Targets {
    wdl: Tensor,
    from: Tensor,
    to: Tensor,
    promo: Tensor,
    moves: Tensor,
    offsets: Tensor,
    promotes: Tensor,
    distribution: Tensor,
    mask: Tensor,
    count: usize,
}

impl Targets {
    pub fn batch<'a>(
        rows: impl ExactSizeIterator<Item = Option<&'a Reply>> + Clone,
        device: &Device,
    ) -> Result<Option<Self>> {
        let size = rows.len();
        let width = rows
            .clone()
            .flatten()
            .map(|r| r.moves.len())
            .max()
            .unwrap_or(0);
        if width == 0 {
            return Ok(None);
        }
        let mut from = vec![0u32; size];
        let mut to = from.clone();
        let mut promo = vec![0f32; size * 5];
        let mut moves = vec![0u32; size * width];
        let mut offsets = moves.clone();
        let mut promotes = vec![0f32; size * width];
        let mut distribution = promotes.clone();
        let mut mask = vec![-1e9f32; size * width];
        let mut wdl = vec![0f32; size * 3];
        let mut count = 0;
        for (i, reply) in rows.enumerate() {
            let Some(reply) = reply else { continue };
            wdl[i * 3..i * 3 + 3].copy_from_slice(&reply.wdl);
            count += 1;
            let (src, dst, promotion) = chess_encoding::unpack_move(reply.played);
            from[i] = (i * 64 + usize::from(src)) as u32;
            to[i] = (i * 64 + usize::from(dst)) as u32;
            promo[i * 5 + usize::from(promotion)] = 1.;
            let total: f32 = reply.moves.iter().map(|m| f32::from(m.1)).sum();
            for (j, &(mv, visits)) in reply.moves.iter().enumerate() {
                let k = i * width + j;
                (moves[k], offsets[k], promotes[k]) = chess_network::move_indices(mv);
                mask[k] = 0.;
                distribution[k] = f32::from(visits) / total;
            }
        }
        let shape = (size, width);
        Ok(Some(Self {
            wdl: Tensor::from_vec(wdl, (size, 3), device)?,
            from: Tensor::from_vec(from, size, device)?,
            to: Tensor::from_vec(to, size, device)?,
            promo: Tensor::from_vec(promo, (size, 5), device)?,
            moves: Tensor::from_vec(moves, shape, device)?,
            offsets: Tensor::from_vec(offsets, shape, device)?,
            promotes: Tensor::from_vec(promotes, shape, device)?,
            distribution: Tensor::from_vec(distribution, shape, device)?,
            mask: Tensor::from_vec(mask, shape, device)?,
            count,
        }))
    }
}

pub struct Head {
    query: Option<Linear>,
    hidden: Linear,
    logits: Linear,
    afterstate: Option<Linear>,
}

impl Head {
    pub fn new(
        vb: VarBuilder,
        width: usize,
        hidden: usize,
        predict_value: bool,
        attend: bool,
    ) -> Result<Self> {
        Ok(Self {
            query: attend
                .then(|| {
                    vb.get_with_hints(
                        (width, 2 * width),
                        "context_query",
                        candle_nn::Init::Const(0.),
                    )
                })
                .transpose()?
                .map(|weight| Linear::new(weight, None)),
            afterstate: predict_value
                .then(|| linear(hidden, 3, vb.pp("afterstate")))
                .transpose()?,
            hidden: linear(3 * width + 5, hidden, vb.pp("hidden"))?,
            logits: linear(hidden, 4096 + 256, vb.pp("policy"))?,
        })
    }
    pub fn losses(&self, encoded: &Tensor, target: &Targets) -> Result<(Tensor, Option<Tensor>)> {
        let flat = encoded.flatten(0, 1)?;
        let from = flat.index_select(&target.from, 0)?;
        let to = flat.index_select(&target.to, 0)?;
        let pooled = match &self.query {
            Some(query) => {
                let q = query
                    .forward(&Tensor::cat(&[&from, &to], 1)?)?
                    .unsqueeze(2)?;
                let scores = encoded
                    .matmul(&q)?
                    .affine((encoded.dim(2)? as f64).sqrt().recip(), 0.)?;
                let weights = candle_nn::ops::softmax(&scores, 1)?;
                encoded.broadcast_mul(&weights)?.sum(1)?
            }
            None => encoded.mean(1)?,
        };
        let context = Tensor::cat(&[&pooled, &from, &to, &target.promo], 1)?;
        let features = self.hidden.forward(&context)?.relu()?;
        let value = match &self.afterstate {
            Some(h) => Some(
                (log_softmax(&h.forward(&features)?, 1)? * &target.wdl)?
                    .sum_all()?
                    .affine(-1. / target.count as f64, 0.)?,
            ),
            None => None,
        };
        let logits = self.logits.forward(&features)?;
        let main = logits
            .narrow(1, 0, 4096)?
            .contiguous()?
            .gather(&target.moves, 1)?;
        let offset = logits
            .narrow(1, 4096, 256)?
            .contiguous()?
            .gather(&target.offsets, 1)?;
        let legal = (main + (offset * &target.promotes)?)?;
        let logp = log_softmax(&(&legal + &target.mask)?, 1)?;
        Ok((
            (logp * &target.distribution)?
                .sum_all()?
                .affine(-1. / target.count as f64, 0.)?,
            value,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Var};
    use candle_nn::VarMap;
    #[test]
    fn reply_targets_preserve_child_wdl_and_use_parent_move_coordinates() {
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
        let replies = targets(&rows, chess_network::perspective::Perspective::SideToMove);
        let white = replies[0].as_ref().unwrap();
        let black = replies[1].as_ref().unwrap();
        assert_eq!(white.wdl, [0., 0.5, 0.5]);
        assert_eq!(black.wdl, [0.5, 0.5, 0.]);
        assert_eq!(white.played, 12 | 28 << 6);
        assert_eq!(white.moves, [(6 | 21 << 6, 800)]);
        assert_eq!(black.played, 12 | 28 << 6);
        assert_eq!(black.moves, [(62 | 45 << 6, 800)]);
        assert!(replies[2].is_none());
    }

    #[test]
    fn replies_train_the_parent_features_and_ignore_missing_rows() -> Result<()> {
        let device = &Device::Cpu;
        let params = VarMap::new();
        let vb = VarBuilder::from_varmap(&params, DType::F32, device);
        // Keep every ReLU active when testing gradients through the query.
        vb.pp("hidden")
            .get_with_hints(8, "bias", candle_nn::Init::Const(8.))?;
        let head = Head::new(vb, 8, 8, true, true)?;
        let reply = Reply {
            wdl: [0., 1., 0.],
            played: 12 | (28 << 6),
            moves: vec![(52 | (36 << 6), 9), (51 | (35 << 6), 1)],
        };
        let batch = Targets::batch([Some(&reply), None].into_iter(), device)?.unwrap();
        let features = Var::rand(0f32, 1., (2, 64, 8), device)?;
        let (policy, value) = head.losses(&features, &batch)?;
        let grads = (policy + value.unwrap())?.backward()?;
        let query = head.query.as_ref().unwrap().weight();
        let query_gradient = grads.get(query).unwrap();
        assert!(query_gradient.abs()?.sum_all()?.to_scalar::<f32>()? > 0.);
        let grad = grads.get(&features).unwrap();
        assert!(grad.get(0)?.abs()?.sum_all()?.to_scalar::<f32>()? > 0.);
        assert_eq!(grad.get(1)?.abs()?.sum_all()?.to_scalar::<f32>()?, 0.);
        Ok(())
    }
}
