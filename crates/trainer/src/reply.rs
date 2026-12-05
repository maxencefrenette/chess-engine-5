//! Training-only policy prediction for the position after the recorded move.
use candle_core::{Device, Result, Tensor};
use candle_nn::{Linear, Module, VarBuilder, linear, ops::log_softmax};
use std::collections::HashMap;

pub struct Reply {
    played: u16,
    moves: Vec<(u16, u16)>,
}

pub fn targets(
    selected: &[chess_data::Row],
    perspective: chess_network::perspective::Perspective,
) -> Vec<Option<Reply>> {
    // Use only selected rows, so every policy we train on incurred its generation charge.
    let lookup: HashMap<_, _> = selected
        .iter()
        .map(|r| ((r.game_id, r.position.ply), &r.position.policy))
        .collect();
    selected
        .iter()
        .map(|r| {
            let next = r.position.ply.checked_add(1)?;
            // Both labels are expressed in the parent board's frame.
            let mask = perspective.move_mask(!r.position.ply.is_multiple_of(2));
            Some(Reply {
                played: r.position.played_move ^ mask,
                moves: lookup
                    .get(&(r.game_id, next))?
                    .iter()
                    .map(|&(mv, visits)| (mv ^ mask, visits))
                    .collect(),
            })
        })
        .collect()
}

pub struct Targets {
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
        let mut count = 0;
        for (i, reply) in rows.enumerate() {
            let Some(reply) = reply else { continue };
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
    hidden: Linear,
    logits: Linear,
}

impl Head {
    pub fn new(vb: VarBuilder, width: usize) -> Result<Self> {
        Ok(Self {
            hidden: linear(3 * width + 5, width, vb.pp("hidden"))?,
            logits: linear(width, 4096 + 256, vb.pp("policy"))?,
        })
    }
    pub fn loss(&self, encoded: &Tensor, target: &Targets) -> Result<Tensor> {
        let flat = encoded.flatten(0, 1)?;
        let context = Tensor::cat(
            &[
                &encoded.mean(1)?,
                &flat.index_select(&target.from, 0)?,
                &flat.index_select(&target.to, 0)?,
                &target.promo,
            ],
            1,
        )?;
        let logits = self
            .logits
            .forward(&self.hidden.forward(&context)?.relu()?)?;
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
        (logp * &target.distribution)?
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
    fn reply_targets_use_the_parent_frame_for_both_plies() {
        let rows: Vec<_> = (0..3)
            .map(|ply| chess_data::Row {
                game_id: 0,
                value: 0,
                generation_ns_per_position: 1,
                position: chess_data::Position {
                    ply,
                    snapshot: chess_encoding::Board {
                        board: [0; 32],
                        castling: 0,
                        ep_square: 64,
                        halfmove_clock: 0,
                        repetitions: 1,
                    },
                    played_move: [12 | 28 << 6, 52 | 36 << 6, 6 | 21 << 6][ply as usize],
                    policy: vec![(6 | 21 << 6, 800)],
                    root_q: 0.,
                    root_d: 1.,
                },
            })
            .collect();
        let replies = targets(&rows, chess_network::perspective::Perspective::SideToMove);
        let white = replies[0].as_ref().unwrap();
        let black = replies[1].as_ref().unwrap();
        assert_eq!(white.played, 12 | 28 << 6);
        assert_eq!(white.moves, [(6 | 21 << 6, 800)]);
        assert_eq!(black.played, 12 | 28 << 6);
        assert_eq!(black.moves, [(62 | 45 << 6, 800)]);
        assert!(replies[2].is_none());
    }

    #[test]
    fn replies_train_the_parent_features_and_ignore_missing_rows() -> Result<()> {
        let device = &Device::Cpu;
        let head = Head::new(
            VarBuilder::from_varmap(&VarMap::new(), DType::F32, device),
            8,
        )?;
        let reply = Reply {
            played: 12 | (28 << 6),
            moves: vec![(52 | (36 << 6), 9), (51 | (35 << 6), 1)],
        };
        let batch = Targets::batch([Some(&reply), None].into_iter(), device)?.unwrap();
        let features = Var::randn(0f32, 1., (2, 64, 8), device)?;
        let grads = head.loss(&features, &batch)?.backward()?;
        let grad = grads.get(&features).unwrap();
        assert!(grad.get(0)?.abs()?.sum_all()?.to_scalar::<f32>()? > 0.);
        assert_eq!(grad.get(1)?.abs()?.sum_all()?.to_scalar::<f32>()?, 0.);
        Ok(())
    }
}
