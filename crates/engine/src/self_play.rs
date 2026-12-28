use std::{
    env, fs,
    num::{NonZeroU16, NonZeroUsize},
    ops::Range,
    path::{Path, PathBuf},
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use chess_data::{FORMAT_VERSION, Position, Result, write_shard};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::json;

use crate::{
    chess::{Color, Game, Outcome},
    mcts::{Leaf, Search},
    model_evaluator::ModelEvaluator,
    settings::SearchSettings,
};

#[chess_config::toml_config]
#[derive(serde::Serialize, Clone)]
pub struct Config {
    pub model: PathBuf,
    pub sources: chess_config::Sources<Source>,
    games_per_shard: NonZeroUsize,
    batch: NonZeroUsize,
    leaves_per_game: NonZeroUsize,
    search_threads: NonZeroUsize,
    search: SearchSettings,
    #[range(min = 0.0)]
    temperature: f64,
    adjudication: Adjudication,
    book: String,
}

#[chess_config::toml_config]
#[derive(serde::Serialize, Clone, Copy)]
#[serde(tag = "mode", rename_all = "snake_case")]
enum Adjudication {
    Disabled {},
    Decisive {
        #[range(min_exclusive = 0.0, max = 1.0)]
        min_q: f32,
        plies: NonZeroUsize,
        play_out_every: NonZeroUsize,
    },
}

impl Adjudication {
    fn outcome(self, id: usize, positions: &[Position]) -> Option<Outcome> {
        let Self::Decisive {
            min_q,
            plies,
            play_out_every,
        } = self
        else {
            return None;
        };
        // Preserve complete endgames without consuming the move sampler's RNG.
        if id.is_multiple_of(play_out_every.get()) {
            return None;
        }
        let start = positions.len().checked_sub(plies.get())?;
        let mut scores = positions[start..].iter().map(|p| {
            let [loss, _, win] = p.root_wdl();
            if p.ply.is_multiple_of(2) {
                win - loss
            } else {
                loss - win
            }
        });
        if scores.clone().all(|q| q >= min_q) {
            Some(Outcome::Win(Color::White))
        } else if scores.all(|q| q <= -min_q) {
            Some(Outcome::Win(Color::Black))
        } else {
            None
        }
    }
}

#[chess_config::toml_config]
#[derive(serde::Serialize, Clone, Copy)]
pub struct Source {
    pub visits_per_move: NonZeroU16,
    pub total_games: NonZeroUsize,
}

fn book_start(fen: &str) -> Result<(Game, u16)> {
    let game = Game::from_fen(fen).map_err(|e| format!("opening {fen}: {e}"))?;
    if game.outcome().is_some() {
        return Err(format!("terminal opening: {fen}").into());
    }
    let fullmove: u64 = fen.split_whitespace().nth(5).unwrap_or("1").parse()?;
    let ply = u16::try_from(2 * (fullmove - 1) + u64::from(game.turn() == Color::Black))?;
    Ok((game, ply))
}

struct PlayedGame {
    positions: Vec<Position>,
    white_value: i8,
}

struct ActiveGame {
    id: usize,
    game: Game,
    start_ply: u16,
    search: Search,
    rng: ChaCha8Rng,
    positions: Vec<Position>,
}

impl ActiveGame {
    fn new(seed: u64, id: usize, starts: &[(Game, u16)]) -> Self {
        let (game, start_ply) = starts[id].clone();
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        rng.set_stream(id as u64);
        Self {
            id,
            game,
            start_ply,
            search: Search::new(),
            rng,
            positions: Vec::new(),
        }
    }

    fn collect(
        &mut self,
        config: &Config,
        visits_per_move: NonZeroU16,
        collect: impl FnMut(Leaf),
    ) -> Option<i8> {
        if self.search.collect_leaves(
            &self.game,
            visits_per_move.into(),
            &config.search,
            config.leaves_per_game.get(),
            collect,
        ) > 0
        {
            return None;
        }
        self.play(config).map(|outcome| match outcome {
            Outcome::Win(Color::White) => 1,
            Outcome::Win(Color::Black) => -1,
            Outcome::Draw => 0,
        })
    }

    fn play(&mut self, config: &Config) -> Option<Outcome> {
        let ply = u16::try_from(usize::from(self.start_ply) + self.positions.len())
            .expect("game ply fits in u16");
        let played =
            self.search
                .choose_move(config.temperature, config.search.root_move, &mut self.rng);
        let policy: Vec<_> = self.search.visits().collect();
        let legal_moves: Vec<_> = policy.iter().map(|entry| entry.mv).collect();
        self.positions.push(
            Position::new(
                ply,
                self.game.snapshot(&legal_moves),
                policy
                    .into_iter()
                    .map(|entry| {
                        (
                            entry.mv.packed(),
                            u16::try_from(entry.visits).expect("visits fit in u16"),
                        )
                    })
                    .collect(),
                played.packed(),
                self.search.root_value(),
                self.search.root_draw(),
            )
            .expect("search produced an invalid training position"),
        );
        self.game.play_legal(played);
        let outcome = self
            .game
            .outcome()
            .or_else(|| config.adjudication.outcome(self.id, &self.positions));
        if outcome.is_none() {
            if config.search.reuse_subtree {
                self.search.advance_root(played);
            } else {
                self.search = Search::new();
            }
        }
        outcome
    }
}

mod scheduler;
use scheduler::play_games;

pub fn generate(
    config: &Config,
    model: &ModelEvaluator,
    output: &chess_config::OutputArgs,
) -> Result<chess_config::Sources<PathBuf>> {
    let total = config
        .sources
        .values()
        .try_fold(0usize, |n, source| n.checked_add(source.total_games.get()))
        .ok_or("total game count overflow")?;
    if total == 0 {
        return Err("at least one datagen source is required".into());
    }
    let starts = chess_opening_book::load(&config.book, total, output.run.seed)?
        .iter()
        .map(|fen| book_start(fen))
        .collect::<Result<Vec<_>>>()?;
    let version = output.output_dir.join(format!("v{FORMAT_VERSION}"));
    fs::create_dir_all(&version)?;
    let now = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let run = version.join(format!("{now}-{}", std::process::id()));
    fs::create_dir(&run)?;
    eprintln!("Generating {total} games in {}", run.display());

    let mut first_game = 0;
    let mut directories = chess_config::Sources::new();
    for (index, (name, source)) in config.sources.iter().enumerate() {
        let visits = source.visits_per_move;
        let dir = run.join(format!("source-{index}-{visits}-visits"));
        fs::create_dir(&dir)?;
        let end = first_game + source.total_games.get();
        eprintln!(
            "Generating {} games at {visits} visits in {}",
            source.total_games,
            dir.display()
        );
        generate_source(
            config,
            model,
            output.run,
            visits,
            first_game..end,
            &dir,
            &starts,
        )?;
        directories.insert(name.clone(), dir);
        first_game = end;
    }
    Ok(directories)
}

fn generate_source(
    config: &Config,
    model: &ModelEvaluator,
    run: chess_config::RunArgs,
    visits: NonZeroU16,
    ids: Range<usize>,
    dir: &Path,
    starts: &[(Game, u16)],
) -> Result<()> {
    let total_games = ids.len();
    let games_per_shard = config.games_per_shard.get();
    let mut generation_seconds = 0.;
    let mut evaluated_leaves = 0u64;
    let mut shards = 0;
    let mut positions = 0;
    let mut white_wins = 0;
    let mut black_wins = 0;
    let mut draws = 0;
    for start in ids.clone().step_by(games_per_shard) {
        let end = start.saturating_add(games_per_shard).min(ids.end);
        let started = Instant::now();
        let games = play_games(config, run.seed, visits, start..end, starts, |batch| {
            evaluated_leaves += batch.len() as u64;
            model.evaluate(batch)
        })?;
        let elapsed = started.elapsed();
        generation_seconds += elapsed.as_secs_f64();
        let shard_positions: usize = games.iter().map(|(_, game)| game.positions.len()).sum();
        let generation_ns_per_position =
            u64::try_from(elapsed.as_nanos() / shard_positions as u128)?;
        write_shard(
            dir,
            shards,
            games
                .iter()
                .map(|(id, game)| (*id as u64, game.positions.as_slice(), game.white_value)),
            generation_ns_per_position,
        )?;
        shards += 1;
        positions += shard_positions;
        for (_, game) in games {
            match game.white_value {
                1 => white_wins += 1,
                -1 => black_wins += 1,
                _ => draws += 1,
            }
        }
        let completed = end - ids.start;
        eprintln!("{completed}/{total_games} games, {positions} positions, {shards} shards");
    }

    let manifest = json!({
        "format_version": FORMAT_VERSION,
        "generation_seconds": generation_seconds,
        "evaluated_leaves": evaluated_leaves,
        "seed": run.seed,
        "first_game_id": ids.start,
        "engine_version": env!("CARGO_PKG_VERSION"),
        "engine_revision": env::var("CE5_ENGINE_REVISION").ok(),
        "games": total_games,
        "positions": positions,
        "shards": shards,
        "games_per_shard": games_per_shard,
        "white_wins": white_wins,
        "black_wins": black_wins,
        "draws": draws,
        "book": config.book,
        "visits_per_move": visits,
        "search": config.search,
        "checkpoint": config.model,
        "device": run.device,
        "game_batch": config.batch.get(),
        "search_threads": config.search_threads.get(),
        "leaves_per_game": config.leaves_per_game.get(),
        "sampling": "chacha8-stream-per-game; temperature applied to root visits",
        "temperature": config.temperature,
        "adjudication": config.adjudication,
    });
    let partial = dir.join("manifest.json.partial");
    fs::write(&partial, format!("{manifest:#}\n"))?;
    fs::rename(partial, dir.join("manifest.json"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use chess_config::TomlConfig;

    #[test]
    fn early_stopping_requires_both_sides_to_agree_on_the_winner() -> Result<()> {
        let rule = Adjudication::Decisive {
            min_q: 0.985,
            plies: 4.try_into()?,
            play_out_every: 3.try_into()?,
        };
        let position = |ply, q| {
            Position::new(
                ply,
                chess_encoding::Board::empty(0, 64, 0, 1)?,
                vec![(0, 1)],
                0,
                q,
                0.,
            )
        };
        let mut line = vec![
            position(11, -0.99)?,
            position(12, 0.99)?,
            position(13, -0.99)?,
            position(14, 0.99)?,
        ];
        assert_eq!(rule.outcome(1, &line), Some(Outcome::Win(Color::White)));
        assert_eq!(rule.outcome(3, &line), None);
        assert_eq!(rule.outcome(1, &line[..3]), None);
        line[2] = position(13, 0.99)?;
        assert_eq!(rule.outcome(1, &line), None);
        line[0] = position(11, 0.99)?;
        line[1] = position(12, -0.99)?;
        line[3] = position(14, -0.99)?;
        assert_eq!(rule.outcome(1, &line), Some(Outcome::Win(Color::Black)));
        line[3] = position(14, -0.98)?;
        assert_eq!(rule.outcome(1, &line), None);
        Ok(())
    }

    #[test]
    fn queued_workers_finish_when_inference_fails() -> Result<()> {
        let config = Config::from_repo_file("datagen.toml")?;
        let result = play_games(
            &config,
            42,
            config.sources[0].visits_per_move,
            0..16,
            &vec![(Game::default(), 0); 16],
            |_| Err(std::io::Error::other("failed inference")),
        );
        assert_eq!(result.err().unwrap().to_string(), "failed inference");
        Ok(())
    }

    #[test]
    fn book_games_keep_black_to_move_and_ply_after_refilling() -> Result<()> {
        let mut config = Config::from_repo_file("datagen.toml")?;
        config.batch = NonZeroUsize::new(1).unwrap();
        let starts = vec![book_start("r3k2r/8/8/8/3pP3/8/8/R3K2R b KQkq e3 0 15")?; 3];
        let played = play_games(
            &config,
            42,
            NonZeroU16::new(2).unwrap(),
            1..3,
            &starts,
            |pending| {
                Ok(pending
                    .into_iter()
                    .map(|(_, moves)| chess_network::inference::Prediction {
                        value: 0.,
                        draw: 0.5,
                        priors: vec![1. / moves.len() as f32; moves.len()],
                    })
                    .collect())
            },
        )?;
        assert_eq!(played.len(), 2);
        for (_, game) in played {
            assert_eq!(game.positions[0].ply, 29);
            assert_eq!(game.positions[0].snapshot.ep_square(), 20);
            assert_eq!(game.positions[1].ply, 30);
        }
        Ok(())
    }

    #[test]
    fn refilling_preserves_game_ids_plies_and_visit_budgets() -> Result<()> {
        let mut config = Config::from_repo_file("datagen.toml")?;
        let visits = NonZeroU16::new(4).unwrap();
        config.search_threads = NonZeroUsize::new(2).unwrap();
        let starts = vec![(Game::default(), 0); 12];
        config.batch = NonZeroUsize::new(3).unwrap();
        let games = play_games(&config, 42, visits, 5..12, &starts, |pending| {
            assert!(pending.len() <= config.batch.get() * config.leaves_per_game.get());
            Ok(pending
                .iter()
                .map(|(_, moves)| chess_network::inference::Prediction {
                    value: 0.0,
                    draw: 0.5,
                    priors: vec![1.0 / moves.len() as f32; moves.len()],
                })
                .collect())
        })?;
        assert_eq!(
            games.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            (5..12).collect::<Vec<_>>()
        );
        for (_, game) in games {
            for (ply, position) in game.positions.iter().enumerate() {
                assert_eq!(usize::from(position.ply), ply);
                assert_eq!(
                    position
                        .policy()
                        .iter()
                        .map(|(_, visits)| u32::from(*visits))
                        .sum::<u32>(),
                    u32::from(visits.get()),
                );
            }
        }
        Ok(())
    }
}
