use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
};

use crate::config::TrainingConfig;
pub use chess_data::Result;
use chess_data::{discover_shards, read_shard};
use rand::{SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;

use chess_network::perspective;

pub struct Row {
    pub(crate) board: chess_encoding::Board,
    pub(crate) moves: Vec<(u16, u16)>,
    pub(crate) afterstate: [f32; 3],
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

pub fn load_sources(config: &TrainingConfig, seed: u64) -> Result<Vec<Dataset>> {
    config.validate_sources()?;
    let sources = &config.sources;
    let shards = source_shards(sources.values().map(|source| source.dataset.as_path()))?;
    sources
        .iter()
        .zip(shards)
        .map(|((name, source), shards)| {
            let requested = config.positions(source);
            let data = load(
                &shards,
                config,
                seed,
                requested,
                name == &config.evaluation_source,
            )
            .map_err(|error| format!("dataset {}: {error}", source.dataset.display()))?;
            let available = data.train.len();
            if available < requested {
                return Err(format!(
                    "dataset {}: requested {requested} training positions, only {available} available after holding out games",
                    source.dataset.display()
                ).into());
            }
            Ok(data)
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

pub(crate) fn load(
    shards: &[PathBuf],
    config: &TrainingConfig,
    seed: u64,
    train_positions: usize,
    retain_holdout: bool,
) -> Result<Dataset> {
    let root_fraction = config.root_wdl_fraction as f32;
    let mut by_game = BTreeMap::<_, Vec<_>>::new();
    for shard in shards {
        read_shard(shard, |row| {
            by_game.entry(row.game_id).or_default().push(row);
            Ok(())
        })?;
    }

    let mut games: Vec<_> = by_game.into_iter().collect();
    if games.len() < 2 {
        return Err("at least two games are needed for a game-level split".into());
    }
    games.shuffle(&mut ChaCha8Rng::seed_from_u64(seed));
    let test_games = (games.len() / 10).max(1);
    games[..test_games].sort_unstable_by_key(|(id, _)| *id);
    let mut games = games.into_iter();
    let mut test_ids = Vec::with_capacity(test_games);
    let mut test = Vec::new();
    for (id, rows) in games.by_ref().take(test_games) {
        test_ids.push(id);
        if retain_holdout {
            encode_game(rows, root_fraction, &mut test)?;
        }
    }

    // Take a random prefix of whole games, including the game crossing the target.
    let mut train = Vec::new();
    let mut train_games = 0;
    let mut generation_ns = 0u128;
    let started = std::time::Instant::now();
    for (_, rows) in games {
        generation_ns += rows
            .iter()
            .map(|r| u128::from(r.generation_ns_per_position))
            .sum::<u128>();
        encode_game(rows, root_fraction, &mut train)?;
        train_games += 1;
        if train.len() >= train_positions {
            break;
        }
    }
    Ok(Dataset {
        target_seconds: started.elapsed().as_secs_f64(),
        train,
        test,
        train_games,
        test_ids,
        estimated_generation_seconds: generation_ns as f64 / 1e9,
    })
}

fn encode_game(
    game: Vec<chess_data::Row>,
    root_fraction: f32,
    output: &mut Vec<Row>,
) -> Result<()> {
    let mut rows = game.into_iter().peekable();
    while let Some(row) = rows.next() {
        let root = row.position.root_wdl();
        let mut outcome = [0.; 3];
        outcome[(row.value + 1) as usize] = 1.;
        // The child is already in its own perspective. Only the final result needs flipping.
        let wdl = if let Some(next) = rows.peek() {
            if row.position.ply.checked_add(1) != Some(next.position.ply) {
                return Err(format!("nonconsecutive plies in game {}", row.game_id).into());
            }
            next.position.root_wdl()
        } else {
            [outcome[2], outcome[1], outcome[0]]
        };
        let black_to_move = !row.position.ply.is_multiple_of(2);
        let (snapshot, mut moves) = row.position.into_board_and_policy();
        let (board, mask) = perspective::orient(snapshot, black_to_move);
        if mask != 0 {
            for (mv, _) in &mut moves {
                *mv ^= mask;
            }
        }
        output.push(Row {
            board,
            afterstate: wdl,
            total_visits: moves.iter().map(|&(_, visits)| f32::from(visits)).sum(),
            moves,
            value: std::array::from_fn(|i| {
                (1. - root_fraction) * outcome[i] + root_fraction * root[i]
            }),
        });
    }
    Ok(())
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
    fn afterstates_use_the_childs_perspective() -> Result<()> {
        let make = |ply, value| chess_data::Row {
            game_id: 0,
            value,
            generation_ns_per_position: 1,
            position: position(ply, if ply == 12 { 0.5 } else { -0.5 }, 0.5),
        };
        let mut rows = Vec::new();
        encode_game(vec![make(11, -1), make(12, 1)], 0.5, &mut rows)?;
        assert_eq!(rows[0].afterstate, [0., 0.5, 0.5]);
        assert_eq!(rows[1].afterstate, [1., 0., 0.]);
        encode_game(vec![make(25, 0)], 0.5, &mut rows)?;
        assert_eq!(rows[2].afterstate, [0., 1., 0.]);
        assert!(encode_game(vec![make(3, 0), make(5, 0)], 0.5, &mut rows).is_err());
        Ok(())
    }

    #[test]
    fn evaluation_source_only_selects_the_holdout() -> Result<()> {
        use chess_config::TomlConfig;
        let mut config = crate::Recipe::from_repo_file("model.toml")?.training;
        let dir = tempfile::tempdir()?;
        config.num_positions = 8.try_into()?;
        config.evaluation_source = "deep".into();
        config.sources = ["shallow", "deep"]
            .map(|name| {
                (
                    name.into(),
                    crate::TrainingSource {
                        dataset: dir.path().join(name),
                        proportion: 0.5,
                    },
                )
            })
            .into();
        for (i, source) in config.sources.values().enumerate() {
            fs::create_dir(&source.dataset)?;
            let rows: Vec<_> = (0..(4 + i as u16))
                .map(|ply| position(ply, 0., 1.))
                .collect();
            let games = (0..10).map(|id| (id + 100 * i as u64, rows.as_slice(), 0));
            chess_data::write_shard(&source.dataset, 0, games, 1)?;
        }
        let load = |config: &TrainingConfig| -> Result<_> {
            let data = load_sources(config, 42)?;
            let plan = crate::plan::TrainingPlan::new(config, &data)?;
            let train = data
                .iter()
                .map(|d| (d.train.len(), d.test_ids.clone()))
                .collect::<Vec<_>>();
            Ok((train, plan.held_out.test.len()))
        };
        let (train, deep) = load(&config)?;
        config.evaluation_source = "shallow".into();
        let (again, shallow) = load(&config)?;
        assert_eq!(train, again);
        assert_eq!((deep, shallow), (5, 4));
        Ok(())
    }

    #[test]
    fn whole_games_are_selected_and_charged_once() -> Result<()> {
        use chess_config::TomlConfig;
        let dir = tempfile::tempdir()?;
        let positions: Vec<_> = (0..4).map(|ply| position(ply, 0., 1.)).collect();
        let games = (0..10).map(|id| (id, positions.as_slice(), 0));
        chess_data::write_shard(dir.path(), 0, games, 1_000_000_000)?;
        let shards = discover_shards(dir.path())?;
        let mut config = crate::Recipe::from_repo_file("model.toml")?.training;
        for (target, games) in [(1, 1), (4, 1), (5, 2), (36, 9)] {
            let data = load(&shards, &config, 42, target, true)?;
            assert_eq!(data.test.len(), 4);
            assert_eq!(data.train_games, games);
            assert_eq!(data.train.len(), 4 * games);
            assert_eq!(data.estimated_generation_seconds, (4 * games) as f64);
        }
        config.sources.truncate(1);
        config.evaluation_source = config.sources.keys().next().unwrap().clone();
        config.sources[0].dataset = dir.path().to_owned();
        config.sources[0].proportion = 1.;
        config.num_positions = 37.try_into()?;
        let error = load_sources(&config, 42)
            .err()
            .expect("insufficient training data");
        assert!(
            error
                .to_string()
                .contains("requested 37 training positions, only 36 available")
        );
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
        let mut config = crate::Recipe::from_repo_file("model.toml")?.training;
        let outcome = [0., 1., 0.];
        let shards = discover_shards(dir.path())?;
        for (fraction, target) in [
            (0.0, outcome),
            (0.25, [0.03125, 0.875, 0.09375]),
            (0.5, [0.0625, 0.75, 0.1875]),
            (1.0, [0.125, 0.5, 0.375]),
        ] {
            config.root_wdl_fraction = fraction;
            let data = load(&shards, &config, 42, 12, true)?;
            assert_eq!(data.train.len(), 12);
            assert_eq!(data.test.len(), 4);
            assert!(data.test.iter().all(|row| row.value == target));
            assert!(data.train.iter().all(|row| row.value == target));
        }
        Ok(())
    }
}
