//! Exercise the same batching, backward pass and optimizer as training. Discard all updates.
use std::{
    path::Path,
    time::{Duration, Instant},
};

use candle_core::Device;
use chess_data::discover_shards;
use chess_network::checkpoint;

use crate::{
    TrainingConfig,
    data::{self, Dataset, Result},
    model::TrainingModel,
    packed_adamw::PackedAdamW,
    plan::TrainingPlan,
};

fn sample(config: &TrainingConfig, seed: u64) -> Result<Vec<Dataset>> {
    config
        .sources
        .values()
        .map(|source| {
            let shards = discover_shards(&source.dataset)?;
            let shard = shards.first().ok_or("no training shards")?;
            data::load(
                std::slice::from_ref(shard),
                config,
                seed,
                config.positions(source).min(16384),
                false,
            )
        })
        .collect()
}

/// Paired seconds per position, including CPU batch preparation. The temporary
/// checkpoints are only for timing inference at the two requested shapes.
pub fn measure(
    recipes: [&crate::Recipe; 2],
    run: chess_config::RunArgs,
    checkpoints: [&Path; 2],
    sample_duration: Duration,
) -> Result<[[f64; 2]; 31]> {
    let configs = recipes.map(|r| &r.training);
    let device: Device = run.device.try_into()?;
    let data = [sample(configs[0], run.seed)?, sample(configs[1], run.seed)?];
    let plans = [
        TrainingPlan::new(configs[0], &data[0])?,
        TrainingPlan::new(configs[1], &data[1])?,
    ];
    let make = |i: usize| -> Result<_> {
        let config = configs[i];
        let architecture = recipes[i].model;
        let model = TrainingModel::new(config, architecture, run.seed, &device)?;
        let mut optimizer =
            PackedAdamW::new(model.trainable_parameters(), (&config.optimizer).into())?;
        let plan = &plans[i];
        let device = &device;
        let mut batches =
            std::iter::repeat_with(move || plan.batches(config, architecture, run.seed, device))
                .flatten();
        Ok(move |duration: Duration, save: bool| -> Result<f64> {
            device.synchronize()?;
            let started = Instant::now();
            let mut positions = 0;
            loop {
                let batch = batches.next().ok_or("empty benchmark batch stream")??;
                model.step(
                    &batch,
                    config,
                    &mut optimizer,
                    config.optimizer.learning_rate,
                )?;
                positions += batch.size;
                if started.elapsed() >= duration {
                    break;
                }
            }
            device.synchronize()?;
            let elapsed = started.elapsed().as_secs_f64();
            if save {
                checkpoint::save(
                    checkpoints[i],
                    model.playing_weights(),
                    recipes[i],
                    std::collections::BTreeMap::<String, String>::new(),
                )?;
            }
            Ok(elapsed / positions as f64)
        })
    };
    let mut arms = [make(0)?, make(1)?];
    for arm in &mut arms {
        arm(Duration::from_millis(500), true)?;
    }
    let mut samples = [[0.; 2]; 31];
    for (i, pair) in samples.iter_mut().enumerate() {
        for side in [i % 2, 1 - i % 2] {
            pair[side] = arms[side](sample_duration, false)?;
        }
    }
    Ok(samples)
}
