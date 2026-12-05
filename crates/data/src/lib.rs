//! Chess Engine 5's Parquet format, independent of search and training.

mod reader;
mod writer;

use std::{error::Error, sync::Arc};

use arrow_schema::{DataType, Field, Schema, SchemaRef};
use chess_encoding::{Board, unpack_move};

pub use reader::{discover_shards, read_shard};
pub use writer::write_shard;

pub const FORMAT_VERSION: u32 = 4;

pub type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Debug, PartialEq)]
pub struct Position {
    pub ply: u16,
    pub snapshot: Board,
    /// Packed move IDs and their visit counts, in matching order.
    pub policy: Vec<(u16, u16)>,
    pub played_move: u16,
    /// Mean backed-up score from the side to move.
    pub root_q: f32,
    /// Mean backed-up draw probability.
    pub root_d: f32,
}

impl Position {
    fn validate(&self) -> Result<()> {
        let total: u64 = self
            .policy
            .iter()
            .map(|&(_, visits)| u64::from(visits))
            .sum();
        if !(1..=u64::from(u16::MAX)).contains(&total)
            || self.policy.iter().any(|&(mv, _)| unpack_move(mv).2 > 4)
        {
            return Err("invalid move encoding or visit total".into());
        }
        // Independent f32 sums can put Q just outside the decisive probability mass.
        let max_q = (1.0 - self.root_d + 1e-4).min(1.0);
        if (0.0..=1.0).contains(&self.root_d) && self.root_q.abs() <= max_q {
            Ok(())
        } else {
            Err(format!("invalid root WDL with q={} d={}", self.root_q, self.root_d).into())
        }
    }

    /// Loss, draw and win probabilities from the side to move.
    pub fn root_wdl(&self) -> [f32; 3] {
        let decisive = 1.0 - self.root_d;
        let q = self.root_q.clamp(-decisive, decisive);
        [(decisive - q) * 0.5, self.root_d, (decisive + q) * 0.5]
    }
}

#[derive(Debug, PartialEq)]
pub struct Row {
    pub game_id: u64,
    pub position: Position,
    /// Final result from the side-to-move perspective.
    pub value: i8,
    /// Shard generation wall time divided by its position count.
    pub generation_ns_per_position: u64,
}

fn schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("game_id", DataType::UInt64, false),
        Field::new("ply", DataType::UInt16, false),
        Field::new("board", DataType::FixedSizeBinary(32), false),
        Field::new("castling", DataType::UInt8, false),
        Field::new("ep_square", DataType::UInt8, false),
        Field::new("halfmove_clock", DataType::UInt8, false),
        Field::new("repetitions", DataType::UInt8, false),
        Field::new("policy_moves", DataType::Binary, false),
        Field::new("policy_visits", DataType::Binary, false),
        Field::new("played_move", DataType::UInt16, false),
        Field::new("value", DataType::Int8, false),
        Field::new("generation_ns_per_position", DataType::UInt64, false),
        Field::new("root_q", DataType::Float32, false),
        Field::new("root_d", DataType::Float32, false),
    ]))
}

#[cfg(test)]
mod tests;
