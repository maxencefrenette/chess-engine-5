//! Packed representations shared by chess search, storage, and network inputs.

#[derive(Debug, PartialEq, Eq)]
pub struct Board {
    /// Two squares per byte, starting at a1 in the low nibble. Empty is 0,
    /// White pawn through king are 1–6, and Black pawn through king are 7–12.
    pub board: [u8; 32],
    /// Castling rights K, Q, k, q in bits 0 through 3.
    pub castling: u8,
    /// En passant target square, or 64 if absent.
    pub ep_square: u8,
    pub halfmove_clock: u8,
    /// Number of occurrences including the current position.
    pub repetitions: u8,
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
