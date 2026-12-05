//! Squares attacked by each color, including defended pieces and pinned attackers.
use chess_encoding::Board;

#[derive(Clone, Copy, Debug, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AttackMaps {
    Disabled,
    Binary,
    ByPiece,
}

impl AttackMaps {
    pub(crate) fn channels(self) -> usize {
        match self {
            Self::Disabled => 0,
            Self::Binary => 2,
            Self::ByPiece => 14,
        }
    }
}

const FILE_A: u64 = 0x0101_0101_0101_0101;
const FILE_H: u64 = FILE_A << 7;

fn shift(pieces: u64, file: i8, rank: i8) -> u64 {
    let columns = match file {
        -2 => (pieces & !(FILE_A | FILE_A << 1)) >> 2,
        -1 => (pieces & !FILE_A) >> 1,
        0 => pieces,
        1 => (pieces & !FILE_H) << 1,
        2 => (pieces & !(FILE_H | FILE_H >> 1)) << 2,
        _ => unreachable!(),
    };
    if rank >= 0 {
        columns << (8 * rank)
    } else {
        columns >> (-8 * rank)
    }
}

pub(crate) fn features(board: &Board, black: bool) -> [u64; 14] {
    let mut pieces = [0u64; 16];
    for (byte, &pair) in board.board.iter().enumerate() {
        pieces[usize::from(pair & 15)] |= 1u64 << (2 * byte);
        pieces[usize::from(pair >> 4)] |= 2u64 << (2 * byte);
    }
    let empty = pieces[0];
    let mut planes = [0; 14];
    for (color, black) in [black, !black].into_iter().enumerate() {
        let side = if black { 6 } else { 0 };
        let [pawn, knight, bishop, rook, queen, king] =
            std::array::from_fn(|i| pieces[side + 1 + i]);
        let forward = if black { -1 } else { 1 };
        let mut roles = [0; 6];
        roles[0] = shift(pawn, -1, forward) | shift(pawn, 1, forward);
        for (file, rank) in [
            (-2, -1),
            (-2, 1),
            (-1, -2),
            (-1, 2),
            (1, -2),
            (1, 2),
            (2, -1),
            (2, 1),
        ] {
            roles[1] |= shift(knight, file, rank);
        }
        for (file, rank) in [
            (-1, -1),
            (-1, 0),
            (-1, 1),
            (0, -1),
            (0, 1),
            (1, -1),
            (1, 0),
            (1, 1),
        ] {
            roles[5] |= shift(king, file, rank);
            let (role, sliders) = if file == 0 || rank == 0 {
                (3, rook)
            } else {
                (2, bishop)
            };
            for (idx, starts) in [(role, sliders), (4, queen)] {
                let mut ray = shift(starts, file, rank);
                while ray != 0 {
                    roles[idx] |= ray;
                    ray = shift(ray & empty, file, rank);
                }
            }
        }
        planes[color] = roles.iter().fold(0, |all, role| all | role);
        planes[2 + color * 6..8 + color * 6].copy_from_slice(&roles);
    }
    planes
}

#[cfg(test)]
mod tests {
    use super::*;

    fn maps(board: &Board, black: bool) -> [u64; 2] {
        let planes = features(board, black);
        [planes[0], planes[1]]
    }
    #[test]
    fn overlapping_attacks_retain_their_piece_types() {
        let b = board(&[(8, 1), (0, 3), (63, 10)]);
        let m = features(&b, false);
        assert_ne!(m[2] & (1 << 17), 0);
        assert_ne!(m[4] & (1 << 9), 0);
        assert_ne!(m[11] & (1 << 55), 0);
        assert_eq!(m[0], m[2] | m[4]);
        assert_eq!(m[1], m[11]);
        let exchanged = features(&b, true);
        assert_eq!(exchanged[2..8], m[8..14]);
    }

    fn board(pieces: &[(usize, u8)]) -> Board {
        let mut board = Board {
            board: [0; 32],
            castling: 0,
            ep_square: 64,
            halfmove_clock: 0,
            repetitions: 1,
        };
        for &(square, piece) in pieces {
            board.board[square / 2] |= piece << (4 * (square % 2));
        }
        board
    }
    fn squares(s: &[u32]) -> u64 {
        s.iter().fold(0, |mask, &sq| mask | 1u64 << sq)
    }
    #[test]
    fn pawns_and_knights_respect_edges_and_side_to_move() {
        let b = board(&[(8, 1), (63, 8)]);
        let expected = [squares(&[17]), squares(&[46, 53])];
        assert_eq!(maps(&b, false), expected);
        assert_eq!(maps(&b, true), [expected[1], expected[0]]);
        assert_eq!(maps(&board(&[(55, 7)]), false)[1], squares(&[46]));
    }
    #[test]
    fn sliders_defend_friendly_blockers_and_stop_at_either_color() {
        let b = board(&[(0, 4), (16, 1), (3, 7)]);
        assert_eq!(maps(&b, false)[0], squares(&[1, 2, 3, 8, 16, 25]));
    }
    #[test]
    fn pinned_piece_still_attacks() {
        let b = board(&[(4, 6), (12, 2), (60, 10)]);
        assert_ne!(maps(&b, false)[0] & (1 << 29), 0);
    }
}
