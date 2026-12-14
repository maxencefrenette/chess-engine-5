use candle_core::{Device, Result, Tensor};

use crate::{AttackMaps, INPUTS, Net, SQUARES, attacks};
use chess_encoding::Board;

pub struct PolicyInputs {
    positions: Tensor,
    moves: Tensor,
    promotions: Tensor,
    promotes: Tensor,
}

impl PolicyInputs {
    pub fn from_boards<'a>(
        boards: impl ExactSizeIterator<Item = (&'a Board, bool)>,
        moves: impl ExactSizeIterator<Item = impl ExactSizeIterator<Item = u16>> + Clone,
        model: crate::ModelConfig,
        device: &Device,
    ) -> Result<Self> {
        let size = boards.len();
        if size == 0 || size != moves.len() {
            candle_core::bail!("expected a nonempty board batch with one move list per board");
        }
        #[cfg(feature = "cuda")]
        if device.is_cuda() {
            let positions =
                crate::inference::cuda::board_tensor(boards, model.encoding.maps(), device)?;
            return Self::from_tensor(positions, moves);
        }
        let mut features = Vec::with_capacity(size * SQUARES * model.input_channels());
        for (board, black) in boards {
            encode_position(&mut features, board, black, model.encoding.maps());
        }
        Self::from_tensor(
            Tensor::from_vec(features, (size, SQUARES, model.input_channels()), device)?,
            moves,
        )
    }

    pub(crate) fn from_tensor(
        positions: Tensor,
        moves: impl ExactSizeIterator<Item = impl ExactSizeIterator<Item = u16>> + Clone,
    ) -> Result<Self> {
        let device = positions.device().clone();
        let size = moves.len();
        let width = moves.clone().map(|row| row.len()).max().unwrap_or(0);
        let mut indices = vec![0; size * width];
        let mut promotions = indices.clone();
        let mut promotes = vec![0.; size * width];
        for (i, row) in moves.enumerate() {
            for (j, mv) in row.enumerate() {
                let k = i * width + j;
                (indices[k], promotions[k], promotes[k]) = move_indices(mv);
            }
        }
        let shape = (size, width);
        Ok(Self {
            positions,
            moves: Tensor::from_vec(indices, shape, &device)?,
            promotions: Tensor::from_vec(promotions, shape, &device)?,
            promotes: Tensor::from_vec(promotes, shape, &device)?,
        })
    }

    pub fn move_width(&self) -> usize {
        self.moves.dims()[1]
    }

    pub fn logits_with_features(&self, net: &Net) -> Result<(Tensor, Tensor, Tensor)> {
        net.forward_with_features(
            &self.positions,
            &self.moves,
            &self.promotions,
            &self.promotes,
        )
    }

    pub fn logits(&self, net: &Net) -> Result<(Tensor, Tensor)> {
        net.forward(
            &self.positions,
            &self.moves,
            &self.promotions,
            &self.promotes,
        )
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
