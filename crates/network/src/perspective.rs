//! Map Black's positions and packed move IDs into White's coordinate frame.
use chess_encoding::Board;

/// Orient the board and return the XOR mask for its packed moves.
pub fn orient(board: Board, black: bool) -> (Board, u16) {
    (
        if black { board.flipped() } else { board },
        move_mask(black),
    )
}

pub fn move_mask(black: bool) -> u16 {
    if black {
        chess_encoding::pack_move(56, 56, 0)
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn black_castling_en_passant_and_promotions_have_white_coordinates() {
        let mut board = Board::empty(6, 18, 1, 2).unwrap();
        board.set_piece(60, 12); // black king on e8
        board.set_piece(8, 7); // black pawn on a2
        let (white, mask) = orient(board, true);
        assert_eq!(white.piece(4), 6);
        assert_eq!(white.piece(48), 1);
        assert_eq!(white.castling(), 9);
        assert_eq!(white.ep_square(), 42);
        for (black, white) in [
            (60 | 62 << 6, 4 | 6 << 6),
            (25 | 18 << 6, 33 | 42 << 6),
            (8 | 4 << 12, 48 | 56 << 6 | 4 << 12),
        ] {
            assert_eq!(black ^ mask, white);
        }
    }
}
