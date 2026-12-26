use candle_core::{Device, Tensor};
use chess_network::{ModelConfig, policy_inputs::PolicyInputs};

use crate::{config::TrainingConfig, data::Row};

fn square_policy_targets(rows: &[&Row], device: &Device) -> candle_core::Result<Tensor> {
    let mut targets = vec![0.0f32; rows.len() * 64 * 2];
    for (board, row) in rows.iter().enumerate() {
        for &(mv, visits) in &row.moves {
            let (from, to, _) = chess_encoding::unpack_move(mv);
            let mass = f32::from(visits) / row.total_visits;
            targets[(board * 64 + usize::from(from)) * 2] += mass;
            targets[(board * 64 + usize::from(to)) * 2 + 1] += mass;
        }
    }
    Tensor::from_vec(targets, (rows.len(), 64, 2), device)
}

pub struct Batch {
    pub size: usize,
    pub inputs: PolicyInputs,
    pub mask: Tensor,
    pub policy: Tensor,
    pub square_policy: Option<Tensor>,
    pub value: Tensor,
    pub afterstate: Option<crate::afterstate::Targets>,
    pub uniform_loss: f64,
}

impl Batch {
    pub fn training(
        rows: &[&Row],
        device: &Device,
        config: &TrainingConfig,
        model: ModelConfig,
    ) -> candle_core::Result<Self> {
        let mut batch = Self::new(rows.iter().copied(), device, model)?;
        if config.square_policy_weight > 0. {
            batch.square_policy = Some(square_policy_targets(rows, device)?);
        }
        if config.afterstate_weight > 0. {
            batch.afterstate = Some(crate::afterstate::Targets::batch(
                rows.iter().map(|r| &r.afterstate),
                device,
            )?);
        }
        Ok(batch)
    }

    pub fn new<'a>(
        rows: impl ExactSizeIterator<Item = &'a Row> + Clone,
        device: &Device,
        model: ModelConfig,
    ) -> candle_core::Result<Self> {
        let size = rows.len();
        let moves = rows.clone().map(|row| row.moves.iter().map(|&(mv, _)| mv));
        let boards = rows.clone().map(|r| &r.board);
        let inputs = PolicyInputs::from_boards(boards, moves, model, device)?;
        let width = inputs.move_width();
        let mut mask = vec![-1e9_f32; size * width];
        let mut policy = vec![0f32; size * width];
        let mut value = Vec::with_capacity(size * 3);
        let mut uniform_loss = 0.;
        for (i, row) in rows.enumerate() {
            value.extend_from_slice(&row.value);
            uniform_loss += (row.moves.len() as f64).ln();
            for (j, &(_, visits)) in row.moves.iter().enumerate() {
                let index = i * width + j;
                mask[index] = 0.;
                policy[index] = f32::from(visits) / row.total_visits;
            }
        }
        let shape = (size, width);
        Ok(Self {
            size,
            inputs,
            mask: Tensor::from_vec(mask, shape, device)?,
            square_policy: None,
            policy: Tensor::from_vec(policy, shape, device)?,
            value: Tensor::from_vec(value, (size, 3), device)?,
            afterstate: None,
            uniform_loss,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::Result;
    use chess_encoding::Board;

    #[test]
    fn square_policy_sums_visits_across_moves_and_promotions() -> Result<()> {
        use chess_encoding::pack_move;
        let row = Row {
            board: Board::empty(0, 64, 0, 1)?,
            moves: vec![
                (pack_move(48, 56, 1), 1),
                (pack_move(48, 56, 4), 2),
                (pack_move(49, 56, 3), 1),
            ],
            total_visits: 4.,
            value: [0., 1., 0.],
            afterstate: crate::afterstate::Afterstate {
                played: pack_move(48, 56, 1),
                wdl: [0., 1., 0.],
            },
        };
        let mut expected = vec![[0., 0.]; 64];
        expected[48][0] = 0.75;
        expected[49][0] = 0.25;
        expected[56][1] = 1.;
        assert_eq!(
            square_policy_targets(&[&row], &Device::Cpu)?
                .get(0)?
                .to_vec2::<f32>()?,
            expected
        );
        Ok(())
    }
}
