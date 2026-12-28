use std::{
    io,
    num::{NonZeroU16, NonZeroU32, NonZeroUsize},
    path::PathBuf,
    sync::Mutex,
};

use crate::{model_evaluator::ModelEvaluator, settings::SearchSettings, sprt};

pub use crate::sprt::{FixedScore, fixed_score};
pub mod benchmark;
pub mod gauntlet;
mod openings;
mod score;
mod search;

use openings::{Opening, scaled_visits};
pub use score::MatchScore;
use search::{Group, Work};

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
    pub opening_book: String,
    #[range(min = 0.0)]
    pub loss_stddev: f64,
    #[range(min = 0.0)]
    pub training_nelo_stddev: f64,
    batch: u16,
    search_threads: NonZeroUsize,
    leaves_per_game: NonZeroU16,
    baseline_visits_per_move: [NonZeroU32; 2],
    pub max_pairs: u64,
    min_passed_gainer_pairs: u64,
    sprt: SprtPresets,
}

pub fn run(
    options: Options,
    seed: u64,
    mode: Mode,
    matched_speed: bool,
    players: [&ModelEvaluator; 2],
    settings: [SearchSettings; 2],
) -> io::Result<MatchResult> {
    let openings = openings::load(&options, seed)?;
    play(&options, &openings, mode, matched_speed, players, settings)
}

#[derive(serde::Serialize, serde::Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    Passed,
    Failed,
    Inconclusive,
    Fixed,
}

#[derive(serde::Serialize, serde::Deserialize)]
pub struct MatchResult {
    pub verdict: Verdict,
    pairs: u64,
    #[serde(rename = "nElo")]
    pub nelo: Option<f64>,
    pub ci95: Option<[f64; 2]>,
    wdl: [u64; 3],
    counts: [u64; 5],
    candidate_visits: Option<[NonZeroU32; 2]>,
}

fn play(
    options: &Options,
    openings: &[Opening],
    mode: Mode,
    matched_speed: bool,
    players: [&ModelEvaluator; 2],
    settings: [SearchSettings; 2],
) -> io::Result<MatchResult> {
    let limit = 2 * options.max_pairs;
    let slots = u64::from(options.batch).min(limit) as usize;
    let ratio = benchmark::visit_ratio(options, &settings[0], players, slots, matched_speed)?;
    play_at_ratio(options, openings, mode, ratio, players, settings)
}

/// Use a previously measured visit ratio instead of repeating the benchmark.
pub fn run_at_ratio(
    options: &Options,
    seed: u64,
    mode: Mode,
    ratio: f64,
    players: [&ModelEvaluator; 2],
    settings: [SearchSettings; 2],
) -> io::Result<MatchResult> {
    let openings = openings::load(options, seed)?;
    play_at_ratio(options, &openings, mode, ratio, players, settings)
}

fn play_at_ratio(
    options: &Options,
    openings: &[Opening],
    mode: Mode,
    ratio: f64,
    players: [&ModelEvaluator; 2],
    settings: [SearchSettings; 2],
) -> io::Result<MatchResult> {
    let mut score = MatchScore::new(options, mode)?;
    let limit = 2 * options.max_pairs;
    let slots = u64::from(options.batch).min(limit) as usize;
    let candidate_visits = options
        .baseline_visits_per_move
        .map(|n| scaled_visits(n, ratio));
    for (name, search) in ["baseline", "candidate"].into_iter().zip(&settings) {
        println!(
            "{name} search: root_move={:?} exploration={} root_exploration={} reuse_subtree={} first_play={:?} pending_value={:?} policy_temperature={}",
            search.root_move,
            search.exploration,
            search.root_exploration,
            search.reuse_subtree,
            search.first_play,
            search.pending_value,
            search.policy_temperature
        );
    }
    let mut work = Mutex::new(Work::new(limit));
    score.print_bounds();
    let mut max_batches = [0; 2];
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
            if work.lock().unwrap().score_ready_pairs(&mut score)? {
                return Ok(None);
            }
            max_batches[side] = max_batches[side].max(inputs.len());
            players[side].evaluate(inputs).map(Some)
        },
    )?;
    work.get_mut().unwrap().score_ready_pairs(&mut score)?;
    let mut result = score.finish()?;
    println!("largest inference batches (baseline/candidate)={max_batches:?}");
    result.candidate_visits = Some(candidate_visits);
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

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
