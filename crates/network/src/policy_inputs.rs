use candle_core::{Device, Result, Tensor};

use crate::{AttackMaps, INPUTS, Net, SQUARES, attacks};
use chess_encoding::Board;

pub struct PolicyInputs {
    positions: Tensor,
    moves: Tensor,
    promotions: Tensor,
}

impl PolicyInputs {
    pub fn from_boards<'a>(
        boards: impl ExactSizeIterator<Item = &'a Board>,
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
            let positions = crate::inference::cuda::board_tensor(
                boards,
                moves.clone(),
                model.attack_maps,
                device,
            )?;
            return Self::from_tensor(positions, moves);
        }
        let mut features = Vec::with_capacity(size * SQUARES * model.input_channels());
        for (board, legal) in boards.zip(moves.clone()) {
            encode_position(&mut features, board, model.attack_maps, legal);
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
        for (i, row) in moves.enumerate() {
            for (j, mv) in row.enumerate() {
                let k = i * width + j;
                (indices[k], promotions[k]) = move_indices(mv);
            }
        }
        let shape = (size, width);
        Ok(Self {
            positions,
            moves: Tensor::from_vec(indices, shape, &device)?,
            promotions: Tensor::from_vec(promotions, shape, &device)?,
        })
    }

    pub fn move_width(&self) -> usize {
        self.moves.dims()[1]
    }

    pub fn logits_with_features(&self, net: &Net) -> Result<(Tensor, Tensor, Tensor)> {
        net.forward_with_features(&self.positions, &self.moves, &self.promotions)
    }

    pub fn logits(&self, net: &Net) -> Result<(Tensor, Tensor)> {
        net.forward(&self.positions, &self.moves, &self.promotions)
    }
}

/// Count legal departures positively and arrivals negatively on the oriented board.
pub(crate) fn tally(plane: &mut [u8], mv: u16) {
    let (from, to, _) = chess_encoding::unpack_move(mv);
    let (from, to) = (usize::from(from), usize::from(to));
    plane[from] = plane[from].wrapping_add(1);
    plane[to] = plane[to].wrapping_sub(1);
}

/// Append 64 square tokens from a board oriented to the side to move.
pub fn encode_position(
    output: &mut Vec<f32>,
    snapshot: &Board,
    attack_maps: AttackMaps,
    moves: impl Iterator<Item = u16>,
) {
    let mut mobility = [0; SQUARES];
    if attack_maps == AttackMaps::Mobility {
        for mv in moves {
            tally(&mut mobility, mv);
        }
    }
    let channels = attack_maps.channels();
    let masks = if channels == 0 {
        [0; 14]
    } else {
        attacks::features(snapshot)
    };
    for (square, count) in mobility.into_iter().enumerate() {
        let piece = snapshot.piece(square);
        let mut token = [0.; INPUTS];
        token[piece as usize] = 1.;
        token[13] = f32::from(count as i8) * 0.25;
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

pub fn move_indices(mv: u16) -> (u32, u32) {
    let (from, to, promotion) = chess_encoding::unpack_move(mv);
    (u32::from(from) * 64 + u32::from(to), u32::from(promotion))
}

#[cfg(test)]
mod tests {
    use super::*;
    use chess_encoding::pack_move;

    #[test]
    fn mobility_counts_legal_departures_and_arrivals_including_promotions() {
        let board = Board::empty(0, 64, 0, 1).unwrap();
        let moves = (1..=4)
            .map(|piece| pack_move(48, 56, piece))
            .chain([pack_move(0, 56, 0), pack_move(0, 8, 0)]);
        let mut features = Vec::new();
        encode_position(&mut features, &board, AttackMaps::Mobility, moves);
        let mobility =
            |square: usize| features[square * (INPUTS + AttackMaps::Mobility.channels()) + 13];
        assert_eq!(mobility(0), 0.5);
        assert_eq!(mobility(8), -0.25);
        assert_eq!(mobility(48), 1.);
        assert_eq!(mobility(56), -1.25);
    }
}
