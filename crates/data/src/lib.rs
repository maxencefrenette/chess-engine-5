//! Chess Engine 5's Parquet format, independent of search and training.

mod position;
mod reader;
mod writer;

use std::{error::Error, sync::Arc};

use arrow_schema::{DataType, Field, Schema, SchemaRef};

pub use position::Position;
pub use reader::{discover_shards, read_shard};
pub use writer::write_shard;

pub const FORMAT_VERSION: u32 = 4;

pub type Result<T> = std::result::Result<T, Box<dyn Error>>;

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
