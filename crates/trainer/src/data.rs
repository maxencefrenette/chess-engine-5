use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
};

use crate::config::Config;
pub use chess_data::Result;
use chess_data::{discover_shards, read_shard};
use rand::{SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;

use chess_network::perspective;

pub struct Row {
    pub(crate) board: chess_encoding::Board,
    pub(crate) moves: Vec<(u16, u16)>,
    pub(crate) reply: Option<crate::reply::Reply>,
    pub(crate) total_visits: f32,
    pub value: [f32; 3],
}

pub struct Dataset {
    pub train: Vec<Row>,
    pub test: Vec<Row>,
    pub target_seconds: f64,
    pub train_games: usize,
    pub test_ids: Vec<u64>,
    pub estimated_generation_seconds: f64,
}

pub fn load_sources(config: &Config) -> Result<Vec<Dataset>> {
    let sources = &config.sources;
    let shards = source_shards(sources.iter().map(|source| source.dataset.as_path()))?;
    sources
        .iter()
        .zip(shards)
        .enumerate()
        .map(|(index, (source, shards))| {
            load(
                &shards,
                config,
                source.num_positions.get(),
                index + 1 == sources.len(),
            )
            .map_err(|error| format!("dataset {}: {error}", source.dataset.display()).into())
        })
        .collect()
}

fn source_shards<'a>(datasets: impl IntoIterator<Item = &'a Path>) -> Result<Vec<Vec<PathBuf>>> {
    let mut seen = BTreeSet::new();
    let mut sources = Vec::new();
    for dataset in datasets {
        let shards = discover_shards(dataset)?;
        for shard in &shards {
            if !seen.insert(fs::canonicalize(shard)?) {
                return Err(format!(
                    "training sources use shard {} more than once",
                    shard.display()
                )
                .into());
            }
        }
        sources.push(shards);
    }
    Ok(sources)
}

fn sample_positions(
    mut train: Vec<chess_data::Row>,
    train_positions: usize,
    seed: u64,
    exponent: f64,
) -> Vec<chess_data::Row> {
    if train_positions < train.len() {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        if exponent > 0. {
            let mut lengths = BTreeMap::new();
            for row in &train {
                *lengths.entry(row.game_id).or_insert(0usize) += 1;
            }
            // Draw positions without replacement using independent exponential clocks.
            let mut weighted: Vec<_> = train
                .into_iter()
                .map(|row| {
                    let u: f64 = rand::Rng::random(&mut rng);
                    let scale = (lengths[&row.game_id] as f64).powf(exponent);
                    (-(-u).ln_1p() * scale, row)
                })
                .collect();
            weighted.select_nth_unstable_by(train_positions, |a, b| a.0.total_cmp(&b.0));
            train = weighted
                .into_iter()
                .take(train_positions)
                .map(|(_, row)| row)
                .collect();
        } else {
            train.shuffle(&mut rng);
            train.truncate(train_positions);
        }
    }
    train
}

fn load(
    shards: &[PathBuf],
    config: &Config,
    train_positions: usize,
    retain_holdout: bool,
) -> Result<Dataset> {
    let seed = config.seed;
    let root_fraction = config.root_wdl_fraction as f32;
    let mut rows = Vec::new();
    for shard in shards {
        read_shard(shard, |row| {
            rows.push(row);
            Ok(())
        })?;
    }

    let mut games: Vec<_> = rows
        .iter()
        .map(|row| row.game_id)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    if games.len() < 2 {
        return Err("at least two games are needed for a game-level split".into());
    }
    games.shuffle(&mut ChaCha8Rng::seed_from_u64(seed));
    let test_games = (games.len() / 10).max(1);
    let mut test_ids = games[..test_games].to_vec();
    test_ids.sort_unstable();
    let (test, train): (Vec<_>, Vec<_>) = rows
        .into_iter()
        .partition(|row| test_ids.binary_search(&row.game_id).is_ok());
    let train = sample_positions(train, train_positions, seed, config.game_length_exponent);
    let train_games = train
        .iter()
        .map(|row| row.game_id)
        .collect::<BTreeSet<_>>()
        .len();
    let estimated_generation_seconds = train
        .iter()
        .map(|row| u128::from(row.generation_ns_per_position))
        .sum::<u128>() as f64
        / 1e9;
    let started = std::time::Instant::now();
    let replies = if config.reply_weight > 0. || config.afterstate_weight > 0. {
        crate::reply::targets(&train)
    } else {
        (0..train.len()).map(|_| None).collect()
    };
    let target_seconds = started.elapsed().as_secs_f64();
    Ok(Dataset {
        target_seconds,
        train: train
            .into_iter()
            .zip(replies)
            .map(|(row, reply)| encode_row(row, root_fraction, reply))
            .collect(),
        test: test
            .into_iter()
            .filter(|_| retain_holdout)
            .map(|row| encode_row(row, root_fraction, None))
            .collect(),
        train_games,
        test_ids,
        estimated_generation_seconds,
    })
}

fn encode_row(row: chess_data::Row, root_fraction: f32, reply: Option<crate::reply::Reply>) -> Row {
    let root = row.position.root_wdl();
    let mut outcome = [0.; 3];
    outcome[(row.value + 1) as usize] = 1.;
    let black_to_move = !row.position.ply.is_multiple_of(2);
    let (snapshot, mut moves) = row.position.into_board_and_policy();
    let (board, mask) = perspective::orient(snapshot, black_to_move);
    if mask != 0 {
        for (mv, _) in &mut moves {
            *mv ^= mask;
        }
    }
    Row {
        board,
        reply,
        total_visits: moves.iter().map(|&(_, visits)| f32::from(visits)).sum(),
        moves,
        value: std::array::from_fn(|i| (1. - root_fraction) * outcome[i] + root_fraction * root[i]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use chess_data::Position;
    use chess_encoding::Board;

    fn position(ply: u16, root_q: f32, root_d: f32) -> Position {
        Position::new(
            ply,
            Board::empty(0, 64, 0, 1).unwrap(),
            vec![(0, 1)],
            0,
            root_q,
            root_d,
        )
        .unwrap()
    }

    #[test]
    fn length_weighting_reduces_long_game_share_at_the_same_position_budget() -> Result<()> {
        use chess_config::TomlConfig;
        let dir = tempfile::tempdir()?;
        let positions: Vec<_> = (0..120).map(|ply| position(ply, 0., 1.)).collect();
        // Mark long games as draws so their selected rows can be counted after encoding.
        let games = (0..24).map(|id| {
            if id % 2 == 0 {
                (id, positions.as_slice(), 0)
            } else {
                (id, &positions[..24], 1)
            }
        });
        chess_data::write_shard(dir.path(), 0, games, 42)?;
        let shards = discover_shards(dir.path())?;
        let mut config = crate::config::Config::from_repo_file("training.toml")?;
        config.seed = 42;
        config.root_wdl_fraction = 0.;
        config.game_length_exponent = 0.;
        let uniform = load(&shards, &config, 300, true)?;
        config.game_length_exponent = 0.5;
        let weighted = load(&shards, &config, 300, true)?;
        let draws = |d: &Dataset| d.train.iter().filter(|r| r.value[1] == 1.).count();
        assert_eq!((uniform.train.len(), weighted.train.len()), (300, 300));
        assert_eq!(uniform.test_ids, weighted.test_ids);
        assert!(draws(&weighted) < draws(&uniform));
        Ok(())
    }

    #[test]
    fn sources_reject_a_shard_selected_by_both_directory_and_file() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let shard = dir.path().join("one.parquet");
        fs::File::create(&shard)?;
        let other = tempfile::NamedTempFile::new()?;
        assert_eq!(
            source_shards([dir.path(), other.path()])?,
            [vec![shard.clone()], vec![other.path().to_owned()]]
        );
        assert!(source_shards([dir.path(), &shard]).is_err());
        Ok(())
    }

    #[test]
    fn both_splits_mix_root_wdl_with_the_outcome() -> Result<()> {
        use chess_config::TomlConfig;
        let dir = tempfile::tempdir()?;
        let positions = [0, 1, 2, 3].map(|ply| position(ply, 0.25, 0.5));
        chess_data::write_shard(
            dir.path(),
            0,
            (0..4).map(|id| (id, positions.as_slice(), 0)),
            42,
        )?;
        let mut config = crate::config::Config::from_repo_file("training.toml")?;
        config.reply_weight = 0.;
        let outcome = [0., 1., 0.];
        let shards = discover_shards(dir.path())?;
        for (fraction, target) in [
            (0.0, outcome),
            (0.25, [0.03125, 0.875, 0.09375]),
            (0.5, [0.0625, 0.75, 0.1875]),
            (1.0, [0.125, 0.5, 0.375]),
        ] {
            config.root_wdl_fraction = fraction;
            let data = load(&shards, &config, 12, true)?;
            assert_eq!(data.train.len(), 12);
            assert_eq!(data.test.len(), 4);
            assert!(data.test.iter().all(|row| row.value == target));
            assert!(data.train.iter().all(|row| row.value == target));
        }
        Ok(())
    }
}
