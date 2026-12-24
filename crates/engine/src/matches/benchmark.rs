use super::Options;
use crate::{chess::Game, mcts::Search, model_evaluator::ModelEvaluator, settings::SearchSettings};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::{
    io,
    num::NonZeroU32,
    time::{Duration, Instant},
};

const SAMPLES: usize = 31;

pub(super) fn visit_ratio(
    options: &Options,
    settings: &SearchSettings,
    players: [&ModelEvaluator; 2],
    slots: usize,
    matched_speed: bool,
) -> io::Result<f64> {
    if std::ptr::eq(players[0], players[1]) {
        return Ok(1.0);
    }
    let timings = measure(options, settings, players, slots, Duration::ZERO)?;
    let [baseline, candidate] = [0, 1].map(|side| {
        let mut samples = timings.map(|sample| sample[side]);
        samples.sort_unstable_by(f64::total_cmp);
        samples[SAMPLES / 2]
    });
    if baseline == 0.0 || candidate == 0.0 {
        return Err(io::Error::other(
            "inference benchmark measured zero elapsed time",
        ));
    }
    println!(
        "inference benchmark: median baseline={:.3} ms candidate={:.3} ms",
        baseline * 1000.0,
        candidate * 1000.0
    );
    if matched_speed {
        validate_matched_speed(timings)?;
        Ok(1.0)
    } else {
        Ok(baseline / candidate)
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
pub struct Timing {
    pub control_seconds: f64,
    pub treatment_seconds: f64,
    pub ratio: f64,
    pub ci95: [f64; 2],
}

pub fn summarize(timings: [[f64; 2]; SAMPLES]) -> io::Result<Timing> {
    if timings
        .iter()
        .flatten()
        .any(|t| !t.is_finite() || *t <= 0.0)
    {
        return Err(io::Error::other("benchmark needs finite positive timings"));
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
    let average = |i: usize| timings.iter().map(|t| t[i]).sum::<f64>() / SAMPLES as f64;
    Ok(Timing {
        control_seconds: average(0),
        treatment_seconds: average(1),
        ratio: mean.exp(),
        ci95: [lower, upper],
    })
}

fn validate_matched_speed(timings: [[f64; 2]; SAMPLES]) -> io::Result<()> {
    let Timing {
        ratio,
        ci95: [lower, upper],
        ..
    } = summarize(timings)?;
    let summary = format!(
        "candidate/baseline inference time ratio={:.4}, 95% CI [{lower:.4}, {upper:.4}]",
        ratio
    );
    if lower > 1.0 || upper < 1.0 {
        return Err(io::Error::other(format!(
            "--matched-speed failed: {summary}; speed difference exceeds benchmark variability"
        )));
    }
    println!("matched-speed check passed: {summary}");
    Ok(())
}

pub fn inference(
    options: &Options,
    settings: &SearchSettings,
    players: [&ModelEvaluator; 2],
) -> io::Result<Timing> {
    let slots = u64::from(options.batch).min(options.max_pairs.saturating_mul(2)) as usize;
    summarize(measure(
        options,
        settings,
        players,
        slots,
        Duration::from_millis(40),
    )?)
}

fn measure(
    options: &Options,
    settings: &SearchSettings,
    players: [&ModelEvaluator; 2],
    slots: usize,
    duration: Duration,
) -> io::Result<[[f64; 2]; SAMPLES]> {
    // Benchmark a full worker group. The queue can combine several ready groups.
    let games_per_group = slots.div_ceil(options.search_threads.get()).div_ceil(2);
    let batch_size = games_per_group * usize::from(options.leaves_per_game.get());

    if batch_size == 0 {
        return Err(io::Error::other("empty inference benchmark batch"));
    }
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
    let mut timings = [[0.; 2]; SAMPLES];
    for (sample, timing) in timings.iter_mut().enumerate() {
        for offset in 0..2 {
            let side = (sample + offset) % 2;
            let mut elapsed = Duration::ZERO;
            let mut calls = 0;
            loop {
                elapsed += measure(players[side])?;
                calls += 1;
                if elapsed >= duration {
                    break;
                }
            }
            timing[side] = elapsed.as_secs_f64() / f64::from(calls);
        }
    }
    Ok(timings)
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
}
