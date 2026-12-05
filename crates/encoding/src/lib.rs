//! Packed representations shared by chess search, storage, and network inputs.

/// A well-formed packed snapshot. Side to move and legal move history belong to the game.
#[derive(Debug, PartialEq, Eq)]
pub struct Board {
    /// Two squares per byte, starting at a1 in the low nibble. Empty is 0,
    /// White pawn through king are 1–6, and Black pawn through king are 7–12.
    board: [u8; 32],
    /// Castling rights K, Q, k, q in bits 0 through 3.
    castling: u8,
    /// En passant target square, or 64 if absent.
    ep_square: u8,
    halfmove_clock: u8,
    /// Number of occurrences including the current position.
    repetitions: u8,
}

impl Board {
    /// Construct an empty packed snapshot with validated metadata.
    #[inline]
    pub const fn empty(
        castling: u8,
        ep_square: u8,
        halfmove_clock: u8,
        repetitions: u8,
    ) -> Result<Self, &'static str> {
        if castling > 15 {
            return Err("invalid castling mask");
        }
        if ep_square > 64 {
            return Err("invalid en passant square");
        }
        if repetitions == 0 {
            return Err("zero board repetitions");
        }
        Ok(Self {
            board: [0; 32],
            castling,
            ep_square,
            halfmove_clock,
            repetitions,
        })
    }

    /// Decode externally supplied bytes once, before exposing the board.
    pub fn from_packed(
        pieces: [u8; 32],
        castling: u8,
        ep_square: u8,
        halfmove_clock: u8,
        repetitions: u8,
    ) -> Result<Self, &'static str> {
        if pieces.iter().any(|&b| (b & 15) > 12 || (b >> 4) > 12) {
            return Err("invalid piece code");
        }
        Ok(Self {
            board: pieces,
            ..Self::empty(castling, ep_square, halfmove_clock, repetitions)?
        })
    }

    /// Replace one square. Zero clears it. Invalid inputs panic before mutation.
    #[inline]
    pub fn set_piece(&mut self, square: usize, code: u8) {
        assert!(code <= 12);
        let shift = 4 * (square % 2);
        let pair = &mut self.board[square / 2];
        *pair = (*pair & !(15 << shift)) | (code << shift);
    }

    #[inline]
    pub const fn piece(&self, square: usize) -> u8 {
        (self.board[square / 2] >> (4 * (square % 2))) & 15
    }
    #[inline]
    pub const fn packed(&self) -> &[u8; 32] {
        &self.board
    }
    #[inline]
    pub const fn castling(&self) -> u8 {
        self.castling
    }
    #[inline]
    pub const fn ep_square(&self) -> u8 {
        self.ep_square
    }
    #[inline]
    pub const fn halfmove_clock(&self) -> u8 {
        self.halfmove_clock
    }
    #[inline]
    pub const fn repetitions(&self) -> u8 {
        self.repetitions
    }
}
const _: () = assert!(std::mem::size_of::<Board>() == 36);

const fn swap_piece(piece: u8) -> u8 {
    match piece {
        1..=6 => piece + 6,
        7..=12 => piece - 6,
        _ => piece,
    }
}

const SWAP_COLORS: [u8; 256] = {
    let mut table = [0; 256];
    let mut i = 0;
    while i < 256 {
        table[i] = swap_piece(i as u8 & 15) | (swap_piece(i as u8 >> 4) << 4);
        i += 1;
    }
    table
};

impl Board {
    /// Mirror the ranks and exchange colors, including castling and en passant.
    #[inline]
    pub fn flipped(&self) -> Board {
        Board {
            board: std::array::from_fn(|i| SWAP_COLORS[self.board[i ^ 28] as usize]),
            castling: ((self.castling & 3) << 2) | (self.castling >> 2),
            ep_square: if self.ep_square < 64 {
                self.ep_square ^ 56
            } else {
                self.ep_square
            },
            halfmove_clock: self.halfmove_clock,
            repetitions: self.repetitions,
        }
    }
}
/// Squares range from 0 (a1) to 63 (h8). Promotion codes are
/// 0 (none), 1 (knight), 2 (bishop), 3 (rook), and 4 (queen).
pub const fn pack_move(from: u8, to: u8, promotion: u8) -> u16 {
    assert!(from < 64 && to < 64 && promotion <= 4);
    from as u16 | ((to as u16) << 6) | ((promotion as u16) << 12)
}

/// Extract the source, destination, and raw promotion code from a packed move.
pub const fn unpack_move(mv: u16) -> (u8, u8, u8) {
    ((mv & 63) as u8, ((mv >> 6) & 63) as u8, (mv >> 12) as u8)
}

#[cfg(test)]
mod tests {
    use super::*;

    use proptest::prelude::*;

    proptest! {
        #[test]
        fn flipping_twice_restores_every_field(
            pieces in prop::array::uniform32((0u8..=12, 0u8..=12)),
            castling in 0u8..16, ep_square in 0u8..=64,
            halfmove_clock in any::<u8>(), repetitions in 1u8..=255,
        ) {
            let board = Board::from_packed(pieces.map(|(lo, hi)| lo | hi << 4), castling, ep_square, halfmove_clock, repetitions).unwrap();
            prop_assert_eq!(board.flipped().flipped(), board);
        }

        #[test]
        fn packed_input_accepts_exactly_representable_boards(
            pieces in prop::array::uniform32((0u8..=12, 0u8..=12)), index in 0usize..32, byte in any::<u8>(),
            castling in 0u8..32, ep in 0u8..80, repetitions in 0u8..4, clock in any::<u8>(),
        ) {
            let mut bytes = pieces.map(|(lo, hi)| lo | hi << 4);
            bytes[index] = byte;
            let board = Board::from_packed(bytes, castling, ep, clock, repetitions);
            let valid = byte % 16 <= 12 && byte / 16 <= 12 && castling < 16 && ep <= 64 && repetitions > 0;
            prop_assert_eq!(board.is_ok(), valid);
            if let Ok(board) = board {
                prop_assert_eq!(board.packed(), &bytes);
                prop_assert_eq!((board.castling(), board.ep_square(), board.halfmove_clock(), board.repetitions()), (castling, ep, clock, repetitions));
            }
        }

        #[test]
        fn edits_preserve_the_board_encoding(edits in prop::collection::vec((0usize..64, 0u8..=12), 0..96)) {
            let mut board = Board::empty(0, 64, 0, 1).unwrap();
            let mut expected = [0; 64];
            for (square, code) in edits {
                board.set_piece(square, code);
                expected[square] = code;
            }
            for (sq, code) in expected.into_iter().enumerate() {
                prop_assert_eq!(board.piece(sq), code);
            }
        }
    }

    #[test]
    fn all_packed_moves_round_trip() {
        for from in 0..64 {
            for to in 0..64 {
                for promotion in 0..=4 {
                    assert_eq!(
                        unpack_move(pack_move(from, to, promotion)),
                        (from, to, promotion)
                    );
                }
            }
        }
    }
}
