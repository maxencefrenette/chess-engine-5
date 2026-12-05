use std::fs::File;

use arrow_array::cast::AsArray;
use chess_encoding::Board;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use proptest::prelude::*;

use super::*;

fn position() -> impl Strategy<Value = Position> {
    let policy = prop_oneof![
        (0u16..5 * 4096).prop_map(|mv| vec![(mv, u16::MAX)]),
        prop::collection::btree_map(0u16..5 * 4096, 0u16..4096, 1..12)
            .prop_map(|entries| entries.into_iter().collect()),
    ];
    (
        prop::array::uniform32((0u8..=12, 0u8..=12)),
        (0u8..16, 0u8..=64, any::<u8>(), 1u8..=255),
        policy,
        any::<u8>(),
        (0u8..=128, -128i16..=128),
    )
        .prop_map(
            |(
                pieces,
                (castling, ep_square, halfmove_clock, repetitions),
                mut policy,
                choice,
                (draw, score),
            )| {
                let index = usize::from(choice) % policy.len();
                policy[index].1 = policy[index].1.max(1);
                let played_move = policy[index].0;
                if choice % 2 == 1 {
                    policy.reverse();
                }
                let root_d = f32::from(draw) / 128.;
                Position::new(
                    0,
                    Board::from_packed(
                        pieces.map(|(lo, hi)| lo | hi << 4),
                        castling,
                        ep_square,
                        halfmove_clock,
                        repetitions,
                    )
                    .unwrap(),
                    policy,
                    played_move,
                    f32::from(score) / 128. * (1. - root_d),
                    root_d,
                )
                .unwrap()
            },
        )
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]
    #[test]
    fn parquet_preserves_games_in_order(
        mut games in prop::collection::vec((0u16..600, -1i8..=1, prop::collection::vec(position(), 1..8)), 1..5),
        first_id in 0..=u64::MAX - 4, charge in any::<u64>(),
    ) {
        for (start, _, positions) in &mut games {
            for (i, position) in positions.iter_mut().enumerate() {
                position.ply = *start + i as u16;
            }
        }
        let dir = tempfile::tempdir()?;
        write_shard(dir.path(), 0, games.iter().enumerate().map(|(i, (_, outcome, positions))|
            (first_id + i as u64, positions.as_slice(), *outcome)), charge).map_err(|e| TestCaseError::fail(e.to_string()))?;
        let path = dir.path().join("part-00000.parquet");
        let mut decoded = Vec::new();
        read_shard(&path, |row| { decoded.push(row); Ok(()) }).map_err(|e| TestCaseError::fail(e.to_string()))?;
        let mut decoded = decoded.into_iter();
        let mut expected = games.iter().enumerate().flat_map(|(i, (_, outcome, positions))|
            positions.iter().map(move |p| (first_id + i as u64, outcome, p)));

        for batch in ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?.build()? {
            let batch = batch?;
            let moves = batch.column_by_name("policy_moves").unwrap().as_binary::<i32>();
            let visits = batch.column_by_name("policy_visits").unwrap().as_binary::<i32>();
            for i in 0..batch.num_rows() {
                let (id, &white_result, position) = expected.next().unwrap();
                let row = decoded.next().unwrap();
                prop_assert_eq!(row.game_id, id);
                prop_assert_eq!(row.value, if position.ply % 2 == 0 { white_result } else { -white_result });
                prop_assert_eq!(row.generation_ns_per_position, charge);
                prop_assert_eq!(&row.position, position);
                let move_bytes: Vec<_> = position.policy().iter().flat_map(|(mv, _)| mv.to_le_bytes()).collect();
                let visit_bytes: Vec<_> = position.policy().iter().flat_map(|(_, n)| n.to_le_bytes()).collect();
                prop_assert_eq!(moves.value(i), move_bytes);
                prop_assert_eq!(visits.value(i), visit_bytes);
            }
        }
        prop_assert!(expected.next().is_none() && decoded.next().is_none());
    }
}
