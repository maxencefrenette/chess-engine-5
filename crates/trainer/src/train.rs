use std::{collections::HashMap, time::Instant};

use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use chess_network::Net;

use crate::{
    batch::Batch,
    config::{Config, OptimizerConfig},
    data::{self, Result},
    metrics::{Evaluation, Metrics},
    model::{TrainingModel, playing_losses},
    packed_adamw::PackedAdamW,
    plan::TrainingPlan,
};

pub fn run(config: Config, device: &Device) -> Result<()> {
    if config.output_dir.exists() {
        return Err(format!("output already exists: {}", config.output_dir.display()).into());
    }
    let setup_started = Instant::now();
    let datasets = data::load_sources(&config)?;
    let plan = TrainingPlan::new(&config, &datasets)?;
    let model = TrainingModel::new(&config, device)?;
    let OptimizerConfig::Adamw(adamw) = &config.optimizer;
    let mut optimizer = PackedAdamW::new(model.trainable_parameters(), adamw.into())?;

    device.synchronize()?;
    let mut metrics = Metrics::start(&config, &plan, setup_started);
    for (index, batch) in plan.batches(&config, device).enumerate() {
        let batch = batch?;
        let losses = model.losses(&batch, &config)?;
        let lr = adamw.learning_rate * adamw.schedule.multiplier(index, plan.steps);
        optimizer.step(&losses.objective.backward()?, lr)?;
        metrics.record(index + 1, batch.size, lr, losses)?;
    }
    device.synchronize()?;
    let evaluation_started = Instant::now();
    let tensors = model.playing_weights();
    let evaluation = evaluate(&config, device, &tensors, &plan)?;
    device.synchronize()?;
    metrics.save(&config, tensors, evaluation_started, evaluation)
}

fn evaluate(
    config: &Config,
    device: &Device,
    tensors: &HashMap<String, Tensor>,
    plan: &TrainingPlan,
) -> Result<Evaluation> {
    let model = config.model;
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
