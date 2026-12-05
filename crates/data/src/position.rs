use chess_encoding::{Board, unpack_move};

use crate::Result;

#[derive(Debug, PartialEq)]
pub struct Position {
    pub ply: u16,
    pub snapshot: Board,
    /// Packed move IDs and their visit counts, in matching order.
    policy: Vec<(u16, u16)>,
    played_move: u16,
    /// Mean backed-up score from the side to move.
    root_q: f32,
    /// Mean backed-up draw probability.
    root_d: f32,
}

impl Position {
    pub fn new(
        ply: u16,
        snapshot: Board,
        policy: Vec<(u16, u16)>,
        played_move: u16,
        root_q: f32,
        root_d: f32,
    ) -> Result<Self> {
        let mut total = 0u64;
        for &(mv, visits) in &policy {
            if unpack_move(mv).2 > 4 {
                return Err("invalid policy move encoding".into());
            }
            total += u64::from(visits);
        }
        if !(1..=u64::from(u16::MAX)).contains(&total) {
            return Err("invalid policy visit total".into());
        }
        if unpack_move(played_move).2 > 4 {
            return Err("invalid played move encoding".into());
        }
        // Independent f32 sums can put Q just outside the decisive probability mass.
        let max_q = (1.0 - root_d + 1e-4).min(1.0);
        if !((0.0..=1.0).contains(&root_d) && root_q.abs() <= max_q) {
            return Err(format!("invalid root WDL with q={root_q} d={root_d}").into());
        }
        Ok(Self {
            ply,
            snapshot,
            policy,
            played_move,
            root_q,
            root_d,
        })
    }

    pub fn policy(&self) -> &[(u16, u16)] {
        &self.policy
    }
    pub fn played_move(&self) -> u16 {
        self.played_move
    }
    pub(crate) fn root_q(&self) -> f32 {
        self.root_q
    }
    pub(crate) fn root_d(&self) -> f32 {
        self.root_d
    }
    pub fn into_board_and_policy(self) -> (Board, Vec<(u16, u16)>) {
        (self.snapshot, self.policy)
    }

    /// Loss, draw and win probabilities from the side to move.
    pub fn root_wdl(&self) -> [f32; 3] {
        let decisive = 1.0 - self.root_d;
        let q = self.root_q.clamp(-decisive, decisive);
        [(decisive - q) * 0.5, self.root_d, (decisive + q) * 0.5]
    }
}
