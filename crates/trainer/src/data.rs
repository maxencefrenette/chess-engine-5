use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
};

use crate::{
    config::Config,
    interleave::{self, Source},
};
use candle_core::{Device, Tensor};
pub use chess_data::Result;
use chess_data::{discover_shards, read_shard};
use rand::{SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;

use chess_network::{ModelConfig, policy_inputs::PolicyInputs};

pub struct Row {
    board: chess_encoding::Board,
    black: bool,
    moves: Vec<(u16, u16)>,
    reply: Option<crate::reply::Reply>,
    total_visits: f32,
    pub value: [f32; 3],
    use_value: bool,
}

pub struct Dataset {
    pub train: Vec<Row>,
    pub test: Vec<Row>,
    pub target_seconds: f64,
    pub value_labels_per_game: Vec<usize>,
    pub test_ids: Vec<u64>,
    pub estimated_generation_seconds: f64,
}

pub struct TrainingPlan<'a> {
    pub datasets: &'a [Dataset],
    pub held_out: &'a Dataset,
    pub sources: Vec<Source<'a, Row>>,
    pub steps: usize,
}

impl<'a> TrainingPlan<'a> {
    pub fn new(config: &Config, datasets: &'a [Dataset]) -> Result<Self> {
        let held_out = datasets
            .last()
            .ok_or("at least one training source is required")?;
        let mut sources = Vec::with_capacity(datasets.len());
        let mut steps = 0usize;
        for (source, data) in config.sources.iter().zip(datasets) {
            let plan = Source::new(&data.train, source.epochs, config.batch_size.get())
                .map_err(|error| format!("dataset {}: {error}", source.dataset.display()))?;
            steps = steps
                .checked_add(plan.steps)
                .ok_or("total optimizer steps overflow")?;
            sources.push(plan);
        }
        Ok(Self {
            datasets,
            held_out,
            sources,
            steps,
        })
    }

    pub fn batches(
        &self,
        config: &Config,
        device: &Device,
    ) -> impl Iterator<Item = candle_core::Result<Batch>> {
        let mut rows = Vec::with_capacity(config.batch_size.get());
        let mut examples = interleave::examples(&self.sources, config.seed);
        // Each source contributes its batch sizes, including tails. Examples come from the mix.
        self.sources
            .iter()
            .flat_map(Source::batch_sizes)
            .map(move |size| {
                rows.clear();
                rows.extend(examples.by_ref().take(size));
                assert_eq!(rows.len(), size);
                let mut batch = Batch::new(rows.iter().copied(), device, config.model)?;
                if config.square_policy_weight > 0. {
                    batch.square_policy = Some(square_policy_targets(&rows, device)?);
                }
                Ok(batch)
            })
    }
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
    config: &crate::config::Config,
    train_positions: usize,
    retain_holdout: bool,
) -> Result<Dataset> {
    let seed = config.seed;
    let value_sample_rate = config.value_sample_rate;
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
    let mut by_game = BTreeMap::<_, Vec<_>>::new();
    for (index, row) in train.iter().enumerate() {
        by_game.entry(row.game_id).or_default().push(index);
    }
    let mut mask = vec![false; train.len()];
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut value_labels_per_game = Vec::with_capacity(by_game.len());
    for (&game, indices) in &mut by_game {
        let count = ((indices.len() as f64 * value_sample_rate).round() as usize).max(1);
        if count < indices.len() {
            rng.set_stream(game);
            rng.set_word_pos(0);
            indices.shuffle(&mut rng);
        }
        for &index in &indices[..count] {
            mask[index] = true;
        }
        value_labels_per_game.push(count);
    }
    let estimated_generation_seconds = train
        .iter()
        .map(|row| u128::from(row.generation_ns_per_position))
        .sum::<u128>() as f64
        / 1e9;
    let started = std::time::Instant::now();
    let replies = if config.reply_weight > 0. || config.afterstate_weight > 0. {
        crate::reply::targets(&train, config.model.perspective)
    } else {
        (0..train.len()).map(|_| None).collect()
    };
    let target_seconds = started.elapsed().as_secs_f64();
    Ok(Dataset {
        target_seconds,
        train: train
            .into_iter()
            .zip(mask)
            .zip(replies)
            .map(|((row, use_value), reply)| {
                let mut encoded = encode_row(row, root_fraction, use_value, config.model)?;
                encoded.reply = reply;
                Ok(encoded)
            })
            .collect::<Result<_>>()?,
        test: test
            .into_iter()
            .filter(|_| retain_holdout)
            .map(|row| encode_row(row, root_fraction, true, config.model))
            .collect::<Result<_>>()?,
        value_labels_per_game,
        test_ids,
        estimated_generation_seconds,
    })
}

fn encode_row(
    row: chess_data::Row,
    root_fraction: f32,
    use_value: bool,
    model: ModelConfig,
) -> Result<Row> {
    let root = row.position.root_wdl();
    let mut outcome = [0.; 3];
    outcome[(row.value + 1) as usize] = 1.;
    let black_to_move = !row.position.ply.is_multiple_of(2);
    let (snapshot, mut moves) = row.position.into_board_and_policy();
    let (board, black, mask) = model.perspective.orient(snapshot, black_to_move);
    if mask != 0 {
        for (mv, _) in &mut moves {
            *mv ^= mask;
        }
    }
    Ok(Row {
        board,
        black,
        reply: None,
        total_visits: moves.iter().map(|&(_, visits)| f32::from(visits)).sum(),
        moves,
        value: std::array::from_fn(|i| (1. - root_fraction) * outcome[i] + root_fraction * root[i]),
        use_value,
    })
}

fn square_policy_targets(rows: &[&Row], device: &Device) -> candle_core::Result<Tensor> {
    let mut targets = vec![0.0f32; rows.len() * 64 * 2];
    for (board, row) in rows.iter().enumerate() {
        for &(mv, visits) in &row.moves {
            let (from, to, _) = chess_encoding::unpack_move(mv);
            let mass = f32::from(visits) / row.total_visits;
            targets[(board * 64 + usize::from(from)) * 2] += mass;
            targets[(board * 64 + usize::from(to)) * 2 + 1] += mass;
        }
    }
    Tensor::from_vec(targets, (rows.len(), 64, 2), device)
}

pub struct Batch {
    pub size: usize,
    pub inputs: PolicyInputs,
    pub mask: Tensor,
    pub policy: Tensor,
    pub square_policy: Option<Tensor>,
    pub value: Option<Tensor>,
    pub reply: Option<crate::reply::Targets>,
    pub value_indices: Option<Tensor>,
    pub value_count: usize,
    pub uniform_loss: f64,
}

impl Batch {
    pub fn new<'a>(
        rows: impl ExactSizeIterator<Item = &'a Row> + Clone,
        device: &Device,
        model: ModelConfig,
    ) -> candle_core::Result<Self> {
        let size = rows.len();
        let moves = rows.clone().map(|row| row.moves.iter().map(|&(mv, _)| mv));
        let boards = rows.clone().map(|r| (&r.board, r.black));
        let inputs = PolicyInputs::from_boards(boards, moves, model, device)?;
        let width = inputs.move_width();
        let mut mask = vec![-1e9_f32; size * width];
        let mut policy = vec![0f32; size * width];
        let mut value = Vec::with_capacity(size);
        let mut value_indices = Vec::new();
        let mut uniform_loss = 0.;
        for (i, row) in rows.clone().enumerate() {
            if row.use_value {
                value.extend_from_slice(&row.value);
                value_indices.push(i as u32);
            }
            uniform_loss += (row.moves.len() as f64).ln();
            for (j, &(_, visits)) in row.moves.iter().enumerate() {
                let index = i * width + j;
                mask[index] = 0.;
                policy[index] = f32::from(visits) / row.total_visits;
            }
        }
        let shape = (size, width);
        let value_count = value_indices.len();
        Ok(Self {
            size,
            inputs,
            mask: Tensor::from_vec(mask, shape, device)?,
            square_policy: None,
            policy: Tensor::from_vec(policy, shape, device)?,
            value: (value_count > 0)
                .then(|| Tensor::from_vec(value, (value_count, 3), device))
                .transpose()?,
            value_indices: if (1..size).contains(&value_count) {
                Some(Tensor::from_vec(value_indices, value_count, device)?)
            } else {
                None
            },
            reply: crate::reply::Targets::batch(rows.map(|row| row.reply.as_ref()), device)?,
            value_count,
            uniform_loss,
        })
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
    fn square_policy_sums_visits_across_moves_and_promotions() -> Result<()> {
        use chess_encoding::pack_move;
        let row = Row {
            board: Board::empty(0, 64, 0, 1)?,
            black: false,
            moves: vec![
                (pack_move(48, 56, 1), 1),
                (pack_move(48, 56, 4), 2),
                (pack_move(49, 56, 3), 1),
            ],
            total_visits: 4.,
            value: [0., 1., 0.],
            use_value: true,
            reply: None,
        };
        let mut expected = vec![[0., 0.]; 64];
        expected[48][0] = 0.75;
        expected[49][0] = 0.25;
        expected[56][1] = 1.;
        assert_eq!(
            square_policy_targets(&[&row], &Device::Cpu)?
                .get(0)?
                .to_vec2::<f32>()?,
            expected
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
    fn both_splits_mix_root_wdl_and_only_training_masks_values() -> Result<()> {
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
        config.value_sample_rate = 0.5;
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
            assert_eq!(data.value_labels_per_game, [2, 2, 2]);
            assert_eq!(data.train.iter().filter(|row| row.use_value).count(), 6);
            assert_eq!(data.test.len(), 4);
            assert!(
                data.test
                    .iter()
                    .all(|row| row.use_value && row.value == target)
            );
            assert!(data.train.iter().all(|row| row.value == target));
        }
        Ok(())
    }
}
