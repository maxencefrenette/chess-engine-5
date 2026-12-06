use std::{
    io,
    num::{NonZeroU16, NonZeroU32, NonZeroUsize},
    path::PathBuf,
    sync::Mutex,
    time::{Duration, Instant},
};

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::{
    chess::{Color, Game, Outcome},
    mcts::Search,
    model_evaluator::ModelEvaluator,
    settings::SearchSettings,
    sprt,
};

pub mod gauntlet;
mod search;
use search::{Group, Work};

struct Opening {
    game: Game,
    visits: NonZeroU32,
}

fn scaled_visits(visits: NonZeroU32, ratio: f64) -> NonZeroU32 {
    NonZeroU32::new((f64::from(visits.get()) * ratio).round() as u32).unwrap_or(NonZeroU32::MIN)
}

struct ActiveGame {
    visits: [NonZeroU32; 2],
    id: u64,
    game: Game,
    // Each player can reuse only predictions from its own searches.
    searches: [Search; 2],
}

impl ActiveGame {
    fn new(id: u64, openings: &[Opening], ratio: f64) -> Self {
        let opening = &openings[(id / 2) as usize];
        Self {
            id,
            game: opening.game.clone(),
            visits: [opening.visits, scaled_visits(opening.visits, ratio)],
            searches: std::array::from_fn(|_| Search::new()),
        }
    }

    fn candidate_color(&self) -> Color {
        if self.id.is_multiple_of(2) {
            Color::White
        } else {
            Color::Black
        }
    }

    fn player(&self) -> usize {
        usize::from(self.game.turn() == self.candidate_color())
    }

    fn play(&mut self, settings: &[SearchSettings; 2]) -> Option<Outcome> {
        let player = self.player();
        let mv = self.searches[player].best_move(settings[player].root_move);
        self.game.play_legal(mv);
        let outcome = self.game.outcome();
        if outcome.is_none() {
            for (side, tree) in self.searches.iter_mut().enumerate() {
                if settings[side].reuse_subtree {
                    tree.advance_root(mv);
                } else if side == player {
                    *tree = Search::new();
                }
            }
        }
        outcome
    }
}

pub enum Mode {
    Gainer,
    NonRegression,
    DataRefresh,
    Fixed,
}

#[chess_config::toml_config]
struct SprtPresets {
    gainer: sprt::Config,
    #[serde(rename = "non-regression")]
    non_regression: sprt::Config,
    #[serde(rename = "data-refresh")]
    data_refresh: sprt::Config,
}

#[chess_config::toml_config]
pub struct Options {
    pub baseline_dir: PathBuf,
    opening_book: String,
    pub device: chess_config::DeviceConfig,
    #[range(min = 0.0)]
    pub loss_stddev: f64,
    batch: u16,
    search_threads: NonZeroUsize,
    leaves_per_game: NonZeroU16,
    baseline_visits_per_move: [NonZeroU32; 2],
    max_pairs: u64,
    min_passed_gainer_pairs: u64,
    sprt: SprtPresets,
}

fn nelo_summary(counts: [u64; 5], sprt: Option<&sprt::Config>) -> String {
    let (estimate, method) = match sprt {
        Some(config) => (config.estimate(counts), "SPRT-adjusted approximate 95% CI"),
        None => (
            sprt::fixed_estimate(counts),
            "fixed-sample approximate 95% CI",
        ),
    };
    match estimate {
        Some(sprt::Estimate {
            nelo,
            interval: [lower, upper],
        }) => {
            format!("{nelo:+.1} ({lower:+.1}, {upper:+.1}) [{method}]")
        }
        None => "unavailable (insufficient pair-score variation)".into(),
    }
}

fn visit_ratio(
    settings: &SearchSettings,
    players: [&ModelEvaluator; 2],
    batch_size: usize,
    matched_speed: bool,
) -> io::Result<f64> {
    const SAMPLES: usize = 31;
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    let mut game = Game::default();
    let mut batch = Vec::with_capacity(batch_size);
    while batch.len() < batch_size {
        // Use the same nonterminal positions and legal moves for both checkpoints.
        let Some(leaf) = Search::new().next_leaf(&game, NonZeroU32::MIN, settings) else {
            game = Game::default();
            continue;
        };
        game.play_legal(leaf.moves[rng.random_range(0..leaf.moves.len())]);
        batch.push(leaf);
    }

    let measure = |player: &ModelEvaluator| -> io::Result<Duration> {
        let inputs = batch.iter().map(|leaf| leaf.input()).collect();
        let start = Instant::now();
        player.evaluate(inputs)?;
        Ok(start.elapsed())
    };
    for _ in 0..4 {
        for player in players {
            measure(player)?;
        }
    }
    let mut timings = [[Duration::ZERO; 2]; SAMPLES];
    for (sample, timing) in timings.iter_mut().enumerate() {
        for offset in 0..2 {
            let side = (sample + offset) % 2;
            timing[side] = measure(players[side])?;
        }
    }
    let [baseline, candidate] = [0, 1].map(|side| {
        let mut samples = timings.map(|sample| sample[side]);
        samples.sort_unstable();
        samples[SAMPLES / 2].as_secs_f64()
    });
    if baseline == 0.0 || candidate == 0.0 {
        return Err(io::Error::other(
            "inference benchmark measured zero elapsed time",
        ));
    }
    println!(
        "inference benchmark: batch={batch_size} median baseline={:.3} ms candidate={:.3} ms",
        baseline * 1000.0,
        candidate * 1000.0
    );
    if matched_speed {
        validate_matched_speed(timings.map(|pair| pair.map(|duration| duration.as_secs_f64())))?;
        Ok(1.0)
    } else {
        Ok(baseline / candidate)
    }
}

fn validate_matched_speed(timings: [[f64; 2]; 31]) -> io::Result<()> {
    if timings
        .iter()
        .flatten()
        .any(|t| !t.is_finite() || *t <= 0.0)
    {
        return Err(io::Error::other(
            "inference benchmark needs finite positive timings",
        ));
    }
    // Paired log ratios control for shared drift and treat speedups and slowdowns symmetrically.
    let ratios = timings.map(|[baseline, candidate]| (candidate / baseline).ln());
    let mean = ratios.iter().sum::<f64>() / ratios.len() as f64;
    let variance = ratios
        .iter()
        .map(|ratio| (ratio - mean).powi(2))
        .sum::<f64>()
        / (ratios.len() - 1) as f64;
    // Two-sided 95% Student-t interval, 30 degrees of freedom.
    let margin = 2.042272456 * (variance / ratios.len() as f64).sqrt();
    let [lower, upper] = [mean - margin, mean + margin].map(f64::exp);
    let summary = format!(
        "candidate/baseline inference time ratio={:.4}, 95% CI [{lower:.4}, {upper:.4}]",
        mean.exp()
    );
    if lower > 1.0 || upper < 1.0 {
        return Err(io::Error::other(format!(
            "--matched-speed failed: {summary}; speed difference exceeds benchmark variability"
        )));
    }
    println!("matched-speed check passed: {summary}");
    Ok(())
}

pub fn run(
    options: Options,
    seed: u64,
    mode: Mode,
    matched_speed: bool,
    players: [&ModelEvaluator; 2],
    settings: [SearchSettings; 2],
) -> io::Result<()> {
    let openings = load_openings(&options, seed)?;
    play(&options, &openings, mode, matched_speed, players, settings)?;
    Ok(())
}

struct MatchResult {
    wdl: [u64; 3],
    counts: [u64; 5],
    candidate_visits: [NonZeroU32; 2],
}

fn load_openings(options: &Options, seed: u64) -> io::Result<Vec<Opening>> {
    if options.batch == 0 || options.max_pairs == 0 || options.max_pairs > u64::MAX / 2 {
        return Err(io::Error::other(
            "batch must be positive and max pairs must be positive and fit twice in u64",
        ));
    }
    let [min, max] = options.baseline_visits_per_move;
    if min > max {
        return Err(io::Error::other("baseline visit minimum exceeds maximum"));
    }
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let openings =
        chess_opening_book::load(&options.opening_book, options.max_pairs as usize, seed)?
            .into_iter()
            .map(|fen| {
                let game = Game::from_fen(&fen)
                    .map_err(|error| io::Error::other(format!("opening {fen}: {error}")))?;
                if game.outcome().is_some() {
                    return Err(io::Error::other(format!("terminal opening: {fen}")));
                }
                Ok(Opening {
                    game,
                    visits: NonZeroU32::new(rng.random_range(min.get()..=max.get())).unwrap(),
                })
            })
            .collect::<io::Result<Vec<_>>>()?;
    println!(
        "opening_book={} pairs={} seed={seed}",
        options.opening_book,
        openings.len()
    );
    Ok(openings)
}

fn play(
    options: &Options,
    openings: &[Opening],
    mode: Mode,
    matched_speed: bool,
    players: [&ModelEvaluator; 2],
    settings: [SearchSettings; 2],
) -> io::Result<MatchResult> {
    let mut score = MatchScore::new(options, mode)?;
    let limit = 2 * options.max_pairs;
    let slots = u64::from(options.batch).min(limit) as usize;
    // Benchmark a full worker group. The queue can combine several ready groups.
    let games_per_group = slots.div_ceil(options.search_threads.get()).div_ceil(2);
    let benchmark_batch = games_per_group * usize::from(options.leaves_per_game.get());
    let ratio = if std::ptr::eq(players[0], players[1]) {
        1.0
    } else {
        visit_ratio(&settings[0], players, benchmark_batch, matched_speed)?
    };
    let candidate_visits = options
        .baseline_visits_per_move
        .map(|n| scaled_visits(n, ratio));
    for (name, search) in ["baseline", "candidate"].into_iter().zip(&settings) {
        println!(
            "{name} search: root_move={:?} exploration={} root_exploration={} root_mobility_weight={} reuse_subtree={} first_play={:?} pending_value={:?} policy_temperature={}",
            search.root_move,
            search.exploration,
            search.root_exploration,
            search.root_mobility_weight,
            search.reuse_subtree,
            search.first_play,
            search.pending_value,
            search.policy_temperature
        );
    }
    let mut work = Mutex::new(Work {
        ids: 0..limit,
        results: Default::default(),
    });
    let mut max_batches = [0; 2];
    if let Some(sprt) = score.sprt {
        println!(
            "SPRT [{}, {}] nElo, alpha={} beta={}",
            sprt.lower_nelo, sprt.upper_nelo, sprt.alpha, sprt.beta
        );
    }
    println!(
        "batch match; batch={} leaves_per_game={} visits per pair baseline={:?} candidate={:?} max_pairs={}",
        options.batch,
        options.leaves_per_game,
        options.baseline_visits_per_move,
        candidate_visits,
        options.max_pairs
    );

    crate::inference_queue::run(
        slots,
        options.search_threads,
        |n| Group::new(n, &work, openings, ratio),
        |group, predictions| {
            group.advance(
                predictions,
                &work,
                openings,
                ratio,
                &settings,
                options.leaves_per_game,
            )
        },
        |side, inputs| {
            if score.consume(&mut work.lock().unwrap())? {
                return Ok(None);
            }
            max_batches[side] = max_batches[side].max(inputs.len());
            players[side].evaluate(inputs).map(Some)
        },
    )?;
    if !score.consume(work.get_mut().unwrap())? {
        return Err(io::Error::other("match ended with incomplete game pairs"));
    }
    println!("{}", score.summary(max_batches));
    Ok(MatchResult {
        wdl: score.wdl,
        counts: score.counts,
        candidate_visits,
    })
}

#[derive(Default)]
struct MatchScore<'a> {
    sprt: Option<&'a sprt::Config>,
    pass_floor: u64,
    pairs: u64,
    counts: [u64; 5],
    wdl: [u64; 3],
    llr: f64,
    early_pass: Option<(u64, f64)>,
    accepted: Option<(&'static str, f64)>,
}

impl<'a> MatchScore<'a> {
    fn new(options: &'a Options, mode: Mode) -> io::Result<Self> {
        let (sprt, pass_floor) = match mode {
            Mode::Gainer => (
                Some(&options.sprt.gainer),
                options.min_passed_gainer_pairs.min(options.max_pairs),
            ),
            Mode::NonRegression => (Some(&options.sprt.non_regression), 0),
            Mode::DataRefresh => (Some(&options.sprt.data_refresh), 0),
            Mode::Fixed => (None, 0),
        };
        if sprt.as_ref().is_some_and(|sprt| !sprt.validate()) {
            return Err(io::Error::other("invalid SPRT nElo bounds or error rates"));
        }
        Ok(Self {
            sprt,
            pass_floor,
            ..Self::default()
        })
    }

    fn consume(&mut self, work: &mut Work) -> io::Result<bool> {
        while self.accepted.is_none() && self.pairs < work.ids.end / 2 {
            let Some([first, second]) = work.take_pair(self.pairs) else {
                return Ok(false);
            };
            self.counts[first + second] += 1;
            self.wdl[2 - first] += 1;
            self.wdl[2 - second] += 1;
            self.pairs += 1;
            if let Some(sprt) = self.sprt {
                self.llr = sprt.llr(self.counts)?;
            }
            let decision = self.sprt.as_ref().and_then(|sprt| {
                let (lower, upper) = sprt.boundaries();
                if self.llr >= upper {
                    Some(("H1", sprt.upper_nelo))
                } else if self.llr <= lower {
                    Some(("H0", sprt.lower_nelo))
                } else {
                    None
                }
            });
            if self.pairs.is_multiple_of(10) || decision.is_some() {
                println!("{}", self.tally());
            }
            if let Some((hypothesis, nelo)) = decision {
                if hypothesis == "H1" && self.pairs < self.pass_floor {
                    println!(
                        "gainer passed at pair {}; continuing to {} pairs",
                        self.pairs, self.pass_floor
                    );
                    self.early_pass = Some((self.pairs, nelo));
                    self.sprt = None;
                    work.ids.end = 2 * self.pass_floor;
                } else {
                    self.accepted = Some((hypothesis, nelo));
                }
            }
        }
        Ok(true)
    }

    fn tally(&self) -> String {
        let evidence = if self.sprt.is_some() {
            format!(" LLR={:.4}", self.llr)
        } else {
            String::new()
        };
        format!(
            "pairs={} candidate W/D/L={:?} nElo={} pentanomial={:?}{evidence}",
            self.pairs,
            self.wdl,
            nelo_summary(self.counts, self.sprt),
            self.counts
        )
    }

    fn summary(&self, max_batches: [usize; 2]) -> String {
        let status = if let Some((hypothesis, nelo)) = self.accepted {
            format!("accepted {hypothesis} ({nelo:+} nElo)")
        } else {
            let verdict = if let Some((pair, nelo)) = self.early_pass {
                format!("accepted H1 ({nelo:+} nElo) at pair {pair}")
            } else if self.sprt.is_some() {
                "inconclusive at cap".into()
            } else {
                "fixed match complete".into()
            };
            format!("{verdict}: {}", self.tally())
        };
        format!("{status}; largest inference batches (baseline/candidate)={max_batches:?}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matched_speed_accepts_noise_and_rejects_both_directions() {
        let timings = std::array::from_fn(|i| {
            let baseline = 0.001 * (1.0 + i as f64 / 100.0);
            [baseline, baseline * ((i as f64 - 15.0) * 0.001).exp()]
        });
        assert!(validate_matched_speed(timings).is_ok());
        assert!(validate_matched_speed([[0.001, 0.001]; 31]).is_ok());
        for factor in [0.9, 1.1] {
            assert!(validate_matched_speed(timings.map(|[a, b]| [a, b * factor])).is_err());
        }
        assert!(validate_matched_speed([[0.0, 0.001]; 31]).is_err());
    }

    #[test]
    fn paired_games_start_from_the_same_opening_with_colors_swapped() {
        let opening = Game::from_fen("r3k2r/8/8/8/3pP3/8/8/R3K2R b KQkq e3 0 15").unwrap();
        let openings = [601, 999].map(|n| Opening {
            game: opening.clone(),
            visits: NonZeroU32::new(n).unwrap(),
        });
        for id in 0..4 {
            let expected = [601, 999][id as usize / 2];
            let equal = ActiveGame::new(id, &openings, 1.0);
            assert_eq!(equal.visits.map(NonZeroU32::get), [expected; 2]);
            let scaled = ActiveGame::new(id, &openings, 2.0);
            assert_eq!(scaled.visits.map(NonZeroU32::get), [expected, expected * 2]);
        }
        let mut first = ActiveGame::new(0, &openings, 1.0);
        let second = ActiveGame::new(1, &openings, 1.0);
        assert_eq!(first.game.turn(), Color::Black);
        assert_eq!(second.game.turn(), Color::Black);
        assert_eq!(first.player(), 0);
        assert_eq!(second.player(), 1);
        assert_eq!(
            first.game.snapshot(&first.game.legal_moves()),
            second.game.snapshot(&second.game.legal_moves())
        );
        let mv = first.game.legal_moves()[0];
        first.game.play_legal(mv);
        assert_eq!(second.game.turn(), Color::Black);
        assert_eq!(openings[0].game.turn(), Color::Black);
    }

    #[test]
    fn reporting_labels_sprt_and_fixed_estimates() {
        let counts = [135, 440, 682, 529, 214];
        let config = sprt::Config {
            lower_nelo: 0.0,
            upper_nelo: 20.0,
            alpha: 0.05,
            beta: 0.05,
        };
        assert_eq!(
            nelo_summary(counts, Some(&config)),
            "+24.8 (+1.7, +47.2) [SPRT-adjusted approximate 95% CI]"
        );
        assert_eq!(
            nelo_summary(counts, None),
            "+28.1 (+17.3, +38.9) [fixed-sample approximate 95% CI]"
        );
        assert_eq!(
            nelo_summary([0; 5], None),
            "unavailable (insufficient pair-score variation)"
        );
    }

    #[test]
    fn early_gainer_keeps_its_pass_and_reports_all_pairs_at_the_floor()
    -> Result<(), Box<dyn std::error::Error>> {
        use chess_config::TomlConfig;
        let mut options = Options::from_repo_file("eval-model.toml")?;
        options.max_pairs = 20;
        options.min_passed_gainer_pairs = 6;
        options.sprt.gainer = sprt::Config {
            lower_nelo: 0.,
            upper_nelo: 20.,
            alpha: 0.49,
            beta: 0.49,
        };
        let mut score = MatchScore::new(&options, Mode::Gainer)?;
        let mut work = Work {
            ids: 2..2 * options.max_pairs,
            results: [(0, 2), (1, 2)].into(),
        };
        assert!(!score.consume(&mut work)?);
        assert_eq!(work.ids.end, 12);

        // Later losses would reverse the verdict if the SPRT were still active.
        work.results.extend((2..14).map(|id| (id, 0)));
        assert!(score.consume(&mut work)?);
        let counts = [5, 0, 0, 0, 1];
        assert_eq!(score.counts, counts);
        assert!(options.sprt.gainer.llr(counts)? < options.sprt.gainer.boundaries().0);
        assert!(score.summary([0; 2]).starts_with(&format!(
            "accepted H1 (+20 nElo) at pair 1: pairs=6 candidate W/D/L=[2, 0, 10] nElo={}",
            nelo_summary(counts, None)
        )));
        Ok(())
    }

    #[test]
    fn configured_baseline_checkpoint_loads_on_cpu() -> Result<(), Box<dyn std::error::Error>> {
        use chess_config::TomlConfig;
        let options = Options::from_repo_file("eval-model.toml")?;
        ModelEvaluator::load(&options.baseline_dir, chess_config::DeviceConfig::Cpu).map_err(
            |error| {
                format!(
                    "loading baseline {}: {error}",
                    options.baseline_dir.display()
                )
            },
        )?;
        Ok(())
    }
}
