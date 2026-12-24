use std::{collections::HashMap, time::Instant};

use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use chess_network::Net;

use crate::{
    batch::Batch,
    config::TrainingConfig,
    data::{self, Result},
    metrics::{Evaluation, Metrics, TrainingResult},
    model::{TrainingModel, playing_losses},
    packed_adamw::PackedAdamW,
    plan::TrainingPlan,
};

pub fn run(recipe: &crate::Recipe, output: &chess_config::OutputArgs) -> Result<TrainingResult> {
    let config = &recipe.training;
    let seed = output.run.seed;
    println!("Training seed {seed}");
    if output.output_dir.exists() {
        return Err(format!("output already exists: {}", output.output_dir.display()).into());
    }
    let setup_started = Instant::now();
    let datasets = data::load_sources(config, seed)?;
    let plan = TrainingPlan::new(config, &datasets)?;
    let device = &output.run.device.try_into()?;
    let (model, metrics) = fit(config, recipe.model, seed, device, &plan, setup_started)?;
    let evaluation_started = Instant::now();
    let tensors = model.playing_weights();
    let evaluation = evaluate(config, recipe.model, device, &tensors, &plan)?;
    device.synchronize()?;
    metrics.save(recipe, tensors, evaluation_started, evaluation, output)
}

fn fit<'a>(
    config: &'a TrainingConfig,
    model_config: chess_network::ModelConfig,
    seed: u64,
    device: &Device,
    plan: &TrainingPlan<'a>,
    setup_started: Instant,
) -> Result<(TrainingModel, Metrics<'a>)> {
    let model = TrainingModel::new(config, model_config, seed, device)?;
    let adamw = &config.optimizer;
    let mut optimizer = PackedAdamW::new(model.trainable_parameters(), adamw.into())?;

    device.synchronize()?;
    let mut metrics = Metrics::start(config, plan, setup_started);
    for (index, batch) in plan.batches(config, model_config, seed, device).enumerate() {
        let batch = batch?;
        let lr = adamw.learning_rate * adamw.schedule.multiplier(index, plan.steps);
        let losses = model.step(&batch, config, &mut optimizer, lr)?;
        metrics.record(index + 1, batch.size, lr, losses)?;
    }
    device.synchronize()?;
    Ok((model, metrics))
}

fn evaluate(
    config: &TrainingConfig,
    model: chess_network::ModelConfig,
    device: &Device,
    tensors: &HashMap<String, Tensor>,
    plan: &TrainingPlan,
) -> Result<Evaluation> {
    let batch_size = config.batch_size.get();
    // Rebuild with constants so held-out inference doesn't track gradients.
    let builder = VarBuilder::from_tensors(tensors.clone(), DType::F32, device);
    let net = Net::new(builder, model)?;
    let mut counts = [1.; 3];
    for row in plan.datasets.iter().flat_map(|data| &data.train) {
        for (count, &probability) in counts.iter_mut().zip(&row.value) {
            *count += f64::from(probability);
        }
    }
    let count_sum = counts.iter().sum::<f64>();
    let mut totals = [0.; 3];
    let mut value_baseline = 0.;
    for chunk in plan.held_out.test.chunks(batch_size) {
        let batch = Batch::new(chunk.iter(), device, model)?;
        let losses = playing_losses(batch.inputs.logits(&net)?, &batch)?;
        for (total, loss) in totals.iter_mut().zip(losses) {
            *total += f64::from(loss.to_scalar::<f32>()?) * chunk.len() as f64;
        }
        totals[2] += batch.uniform_loss;
        for row in chunk {
            for (count, probability) in counts.iter().zip(row.value) {
                value_baseline -= f64::from(probability) * (count / count_sum).ln();
            }
        }
    }
    let test_count = plan.held_out.test.len() as f64;
    let [policy, value, uniform] = totals.map(|loss| loss / test_count);
    let value_baseline = value_baseline / test_count;
    if !policy.is_finite() || !value.is_finite() {
        return Err("non-finite test loss".into());
    }

    Ok(Evaluation {
        test_policy_loss: policy,
        uniform_policy_loss: uniform,
        beats_uniform_policy: policy < uniform,
        test_wdl_loss: value,
        prior_wdl_loss: value_baseline,
    })
}
