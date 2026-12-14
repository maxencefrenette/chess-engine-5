use std::{fmt::Write, fs, time::Instant};

use candle_core::{DType, Device, Tensor};
use candle_nn::{Module, VarBuilder, VarMap, ops::log_softmax};
use chess_network::{Net, checkpoint};
use serde_json::json;

use crate::{
    config::{Config, OptimizerConfig},
    data::{self, Batch, Result},
    interleave,
};

const GENERATION_BUDGET_WEIGHT: f64 = 1.0;
const METRICS_INTERVAL: usize = 10;

struct TrainingSample {
    policy: f64,
    wdl: f64,
    lr: f64,
    elapsed: f64,
    step: usize,
    positions: usize,
    epoch: usize,
}

#[derive(Default)]
struct LossTotals {
    positions: usize,
    values: usize,
    policy_sum: f64,
    wdl_sum: f64,
}

impl LossTotals {
    fn add(&mut self, policy: f64, wdl: f64, positions: usize, values: usize) {
        self.positions += positions;
        self.values += values;
        self.policy_sum += policy * positions as f64;
        self.wdl_sum += wdl * values as f64;
    }

    fn means(&self) -> [f64; 2] {
        [
            self.policy_sum / self.positions as f64,
            self.wdl_sum / self.values.max(1) as f64,
        ]
    }
}

fn soft_value_loss(logits: &Tensor, targets: &Tensor) -> candle_core::Result<Tensor> {
    (log_softmax(logits, 1)? * targets)?
        .sum(1)?
        .neg()?
        .mean_all()
}

fn losses(logits: (Tensor, Tensor), batch: &Batch) -> candle_core::Result<[Tensor; 2]> {
    let (policy, wdl) = logits;
    let log_probs = log_softmax(&(&policy + &batch.mask)?, 1)?;
    let policy = (&log_probs * &batch.policy)?.sum(1)?.neg()?.mean_all()?;
    let value = if let Some(targets) = &batch.value {
        let wdl = match &batch.value_indices {
            Some(indices) => wdl.index_select(indices, 0)?,
            None => wdl,
        };
        soft_value_loss(&wdl, targets)?
    } else {
        Tensor::zeros((), policy.dtype(), policy.device())?
    };
    Ok([policy, value])
}

pub fn run(config: Config, device: &Device) -> Result<()> {
    let Config {
        ref output_dir,
        batch_size,
        ref optimizer,
        seed,
        value_loss_weight,
        ref sources,
        model,
        ..
    } = config;
    let OptimizerConfig::Adamw(adamw) = optimizer;
    let batch_size = batch_size.get();
    if output_dir.exists() {
        return Err(format!("output already exists: {}", output_dir.display()).into());
    }
    let setup_started = Instant::now();
    let shards = data::source_shards(sources.iter().map(|source| source.dataset.as_path()))?;
    let datasets = sources
        .iter()
        .zip(shards)
        .enumerate()
        .map(|(index, (source, shards))| {
            data::load(
                &shards,
                &config,
                source.num_positions.get(),
                index + 1 == sources.len(),
            )
            .map_err(|error| format!("dataset {}: {error}", source.dataset.display()).into())
        })
        .collect::<Result<Vec<_>>>()?;
    let held_out = datasets
        .last()
        .ok_or("at least one training source is required")?;
    let plans = sources
        .iter()
        .zip(&datasets)
        .map(|(source, data)| {
            interleave::Source::new(&data.train, source.epochs, batch_size)
                .map_err(|error| format!("dataset {}: {error}", source.dataset.display()).into())
        })
        .collect::<Result<Vec<_>>>()?;
    let planned_steps = plans
        .iter()
        .try_fold(0usize, |total, source| total.checked_add(source.steps))
        .ok_or("total optimizer steps overflow")?;
    let mut value_labels: Vec<_> = datasets
        .iter()
        .flat_map(|data| data.value_labels_per_game.iter().copied())
        .collect();
    let train_games = value_labels.len();
    let train_positions = datasets.iter().map(|data| data.train.len()).sum::<usize>();
    let generation_seconds = datasets
        .iter()
        .map(|data| data.estimated_generation_seconds)
        .sum::<f64>();
    println!(
        "train: {} games / {} positions; test: {} games / {} positions",
        train_games,
        train_positions,
        held_out.test_ids.len(),
        held_out.test.len()
    );
    value_labels.sort_unstable();
    let value_label_count = value_labels.iter().sum::<usize>();
    let value_p90 = value_labels[(value_labels.len() * 9).div_ceil(10) - 1];
    println!(
        "value supervision: {value_label_count} labels across {train_games} games; p90 {value_p90} labels/game"
    );
    if device.is_cuda() {
        device.set_seed(seed)?;
    }
    let parameters = VarMap::new();
    let net = Net::new(
        VarBuilder::from_varmap(&parameters, DType::F32, device),
        model,
    )?;
    let reply_head = (config.reply_weight > 0. || config.afterstate_weight > 0.)
        .then(|| {
            crate::reply::Head::new(
                VarBuilder::from_varmap(&parameters, DType::F32, device).pp("reply"),
                model.width,
                config.reply_hidden.get(),
                config.afterstate_weight > 0.,
                config.reply_attention,
            )
        })
        .transpose()?;
    let square_head = (config.square_policy_weight > 0.)
        .then(|| {
            candle_nn::linear_no_bias(
                model.width,
                2,
                VarBuilder::from_varmap(&parameters, DType::F32, device).pp("square_policy"),
            )
        })
        .transpose()?;
    let mut optimizer = crate::packed_adamw::PackedAdamW::new(parameters.all_vars(), adamw.into())?;
    let mut history = Vec::with_capacity(planned_steps.div_ceil(METRICS_INTERVAL));
    device.synchronize()?;
    let training_started = Instant::now();
    let setup_seconds = training_started.duration_since(setup_started).as_secs_f64();
    let mut examples = interleave::examples(&plans, seed);
    let mut batch_rows = Vec::with_capacity(batch_size);
    let mut positions_seen = 0;
    let mut samples = Vec::with_capacity(METRICS_INTERVAL);
    let mut window_totals = LossTotals::default();
    let mut epoch_totals = LossTotals::default();
    // Each source contributes its batch sizes, including tails. The examples come from the mix.
    for (index, size) in plans
        .iter()
        .flat_map(interleave::Source::batch_sizes)
        .enumerate()
    {
        batch_rows.clear();
        batch_rows.extend(examples.by_ref().take(size));
        assert_eq!(batch_rows.len(), size);
        let batch = Batch::new(batch_rows.iter().copied(), device, model)?;
        let (policy, wdl, encoded) = batch.inputs.logits_with_features(&net)?;
        let [policy, value] = losses((policy, wdl), &batch)?;
        let mut objective = (&policy + (&value * value_loss_weight)?)?;
        if let Some(head) = &square_head {
            let targets = data::square_policy_targets(&batch_rows, device)?;
            let log_probs = log_softmax(&head.forward(&encoded)?, 1)?;
            let loss = (&log_probs * &targets)?.sum(1)?.mean_all()?.neg()?;
            objective = (objective + (loss * config.square_policy_weight)?)?;
        }
        if let (Some(head), Some(target)) = (&reply_head, &batch.reply) {
            let (reply, value) = head.losses(&encoded, target)?;
            objective = (objective + (reply * config.reply_weight)?)?;
            if let Some(v) = value {
                objective = (objective + (v * config.afterstate_weight)?)?;
            }
        }
        let lr = adamw.learning_rate * adamw.schedule.multiplier(index, planned_steps);
        optimizer.step(&objective.backward()?, lr)?;
        let step = index + 1;
        let previous_epoch = positions_seen / train_positions;
        positions_seen += size;
        samples.push((policy.detach(), value.detach(), size, batch.value_count));
        let report_window = step.is_multiple_of(METRICS_INTERVAL) || step == planned_steps;
        let report_epoch =
            positions_seen / train_positions > previous_epoch || step == planned_steps;
        if report_window || report_epoch {
            // Reading all pending scalars together synchronizes the GPU once per report.
            let losses: Vec<_> = samples
                .iter()
                .flat_map(|(policy, wdl, _, _)| [policy, wdl])
                .collect();
            let values = Tensor::stack(&losses, 0)?.to_vec1::<f32>()?;
            for ((_, _, positions, labels), loss) in samples.drain(..).zip(values.chunks_exact(2)) {
                let (policy, wdl) = (f64::from(loss[0]), f64::from(loss[1]));
                epoch_totals.add(policy, wdl, positions, labels);
                window_totals.add(policy, wdl, positions, labels);
            }
        }
        if report_window {
            let [policy, wdl] = window_totals.means();
            history.push(TrainingSample {
                policy,
                wdl,
                lr,
                elapsed: training_started.elapsed().as_secs_f64(),
                step,
                positions: positions_seen,
                epoch: positions_seen.div_ceil(train_positions),
            });
            window_totals = LossTotals::default();
        }
        if report_epoch {
            let [policy, value] = epoch_totals.means();
            if !policy.is_finite() || !value.is_finite() {
                return Err("non-finite training loss".into());
            }
            println!("step {step}/{planned_steps}: train policy {policy:.4}, WDL {value:.4}");
            epoch_totals = LossTotals::default();
        }
    }
    device.synchronize()?;
    assert!(examples.next().is_none());
    let evaluation_started = Instant::now();
    let training_seconds = evaluation_started
        .duration_since(training_started)
        .as_secs_f64();

    // Load the trained parameters as constants so the test pass does not build a backward graph.
    let tensors: std::collections::HashMap<_, _> = parameters
        .data()
        .lock()
        .unwrap()
        .iter()
        .filter(|(name, _)| !name.starts_with("reply.") && !name.starts_with("square_policy."))
        .map(|(name, var)| (name.clone(), var.as_tensor().detach()))
        .collect();
    let builder = VarBuilder::from_tensors(tensors.clone(), DType::F32, device);
    let net = Net::new(builder, model)?;
    let mut counts = [1.; 3];
    for row in datasets.iter().flat_map(|data| &data.train) {
        for (count, &probability) in counts.iter_mut().zip(&row.value) {
            *count += f64::from(probability);
        }
    }
    let count_sum = counts.iter().sum::<f64>();
    let mut totals = [0.; 3];
    let mut value_baseline = 0.;
    for chunk in held_out.test.chunks(batch_size) {
        let batch = Batch::new(chunk.iter(), device, model)?;
        let losses = losses(batch.inputs.logits(&net)?, &batch)?;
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
    let test_count = held_out.test.len() as f64;
    let [policy, value, uniform] = totals.map(|loss| loss / test_count);
    let value_baseline = value_baseline / test_count;
    if !policy.is_finite() || !value.is_finite() {
        return Err("non-finite test loss".into());
    }
    let beats_uniform = policy < uniform;
    println!(
        "test policy {policy:.4} vs uniform {uniform:.4}; test WDL {value:.4} vs prior {value_baseline:.4}"
    );
    device.synchronize()?;
    let evaluation_seconds = evaluation_started.elapsed().as_secs_f64();

    let completed_epochs = positions_seen / train_positions;
    let partial_epoch_positions = positions_seen % train_positions;
    println!(
        "epochs: {completed_epochs} complete, {partial_epoch_positions}/{train_positions} positions in a partial epoch"
    );

    let source_metrics: Vec<_> = sources
        .iter()
        .zip(&plans)
        .map(|(source, plan)| {
            json!({
                "dataset": source.dataset,
                "positions": plan.rows.len(),
                "positions_seen": plan.positions_seen,
                "epochs": plan.positions_seen as f64 / plan.rows.len() as f64,
            })
        })
        .collect();
    let metrics = json!({
        "estimated_generation_seconds": generation_seconds,
        "completed_epochs": completed_epochs,
        "partial_epoch_positions": partial_epoch_positions,
        "optimizer_steps": planned_steps,
        "training_sources": source_metrics,
        "setup_seconds": setup_seconds,
        "training_seconds": training_seconds,
        "evaluation_seconds": evaluation_seconds,
        "dtype": "f32",
        "layer_norm_backward": true,
        "train_games": train_games,
        "train_positions": train_positions,
        "value_train_positions": value_label_count,
        "value_train_games": train_games,
        "value_labels_per_game_p90": value_p90,
        "test_game_ids": held_out.test_ids,
        "test_positions": held_out.test.len(),
        "test_policy_loss": policy,
        "uniform_policy_loss": uniform,
        "beats_uniform_policy": beats_uniform,
        "test_wdl_loss": value,
        "prior_wdl_loss": value_baseline,
    });
    checkpoint::save(output_dir, tensors, &config, metrics)?;
    let mut csv =
        String::from("loss,loss/policy,loss/wdl,lr,elapsed_time,step,position_seen,epoch\n");
    for TrainingSample {
        policy,
        wdl,
        lr,
        elapsed,
        step,
        positions,
        epoch,
    } in history
    {
        let loss = policy + wdl;
        writeln!(
            csv,
            "{loss},{policy},{wdl},{lr},{elapsed},{step},{positions},{epoch}"
        )?;
    }
    fs::write(output_dir.join("training.csv"), csv)?;
    let target_seconds: f64 = datasets.iter().map(|d| d.target_seconds).sum();
    let timed_seconds = training_started.elapsed().as_secs_f64() + target_seconds;
    let setup_seconds = setup_seconds - target_seconds;
    println!("training target preparation: {target_seconds:.2}s charged");
    println!("saved {}", output_dir.display());
    println!(
        "runtime: {timed_seconds:.2}s timed (training, held-out evaluation, and save); {setup_seconds:.2}s setup excluded; {planned_steps} optimizer steps ({training_seconds:.2}s training, {evaluation_seconds:.2}s held-out evaluation)"
    );
    let spent = timed_seconds + GENERATION_BUDGET_WEIGHT * generation_seconds;
    println!(
        "training budget: {spent:.2}s spent ({timed_seconds:.2}s timed runtime + {GENERATION_BUDGET_WEIGHT} × {generation_seconds:.2}s estimated generation)"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use candle_nn::{Optimizer, SGD};
    use chess_config::TomlConfig;
    use chess_network::{ModelConfig, policy_inputs::PolicyInputs};

    use super::*;

    #[test]
    fn soft_wdl_loss_matches_weighted_hard_losses_and_gradients() -> Result<()> {
        let device = &Device::Cpu;
        let logits =
            candle_core::Var::from_slice(&[0.3f32, -0.8, 1.2, -0.4, 0.7, 0.2], (2, 3), device)?;
        let outcome = Tensor::new(&[1u32, 0], device)?;
        let root = Tensor::new(&[2u32, 1], device)?;
        for mix in [0f64, 0.25, 1.] {
            let targets = Tensor::new(
                &[
                    [0f32, (1. - mix) as f32, mix as f32],
                    [(1. - mix) as f32, mix as f32, 0.],
                ],
                device,
            )?;
            let soft = soft_value_loss(&logits, &targets)?;
            let hard = ((candle_nn::loss::cross_entropy(&logits, &outcome)? * (1. - mix))?
                + (candle_nn::loss::cross_entropy(&logits, &root)? * mix)?)?;
            assert!((soft.to_scalar::<f32>()? - hard.to_scalar::<f32>()?).abs() < 1e-6);
            let sg = soft.backward()?;
            let hg = hard.backward()?;
            let sg = sg.get(&logits).unwrap().flatten_all()?.to_vec1::<f32>()?;
            let hg = hg.get(&logits).unwrap().flatten_all()?.to_vec1::<f32>()?;
            assert!(sg.iter().zip(hg).all(|(a, b)| (a - b).abs() < 1e-6));
        }
        Ok(())
    }

    fn test_positions(model: ModelConfig) -> Result<PolicyInputs> {
        let mut boards = Vec::new();
        for square in [12, 20] {
            let mut board = chess_encoding::Board::empty(0, 64, 0, 1)?;
            board.set_piece(4, 6);
            board.set_piece(60, 12);
            board.set_piece(square, 1);
            boards.push(board);
        }
        Ok(PolicyInputs::from_boards(
            boards.iter().map(|board| (board, false)),
            boards
                .iter()
                .map(|_| [4u16 | (3 << 6), 4 | (5 << 6)].into_iter()),
            model,
            &Device::Cpu,
        )?)
    }

    #[test]
    fn policy_loss_reaches_smolgen() -> Result<()> {
        let mut config = Config::from_repo_file("training.toml")?;
        config.model.layers = 1;
        let device = &Device::Cpu;
        let params = VarMap::new();
        let net = Net::new(
            VarBuilder::from_varmap(&params, DType::F32, device),
            config.model,
        )?;
        let inputs = test_positions(config.model)?;
        let (policy, _) = inputs.logits(&net)?;
        let grads = policy.sum_all()?.backward()?;
        let params = params.data().lock().unwrap();
        for name in [
            "input.weight",
            "blocks.0.smolgen.compress.weight",
            "smolgen_projection.weight",
        ] {
            let grad = grads
                .get(params[name].as_tensor())
                .unwrap_or_else(|| panic!("no gradient for {name}"));
            assert!(grad.abs()?.sum_all()?.to_scalar::<f32>()? > 0.0, "{name}");
        }
        Ok(())
    }

    #[test]
    fn transformer_wdl_loss_reaches_the_shared_trunk() -> Result<()> {
        let mut config = Config::from_repo_file("training.toml")?;
        config.model.layers = 1;
        let device = &Device::Cpu;
        let params = VarMap::new();
        let net = Net::new(
            VarBuilder::from_varmap(&params, DType::F32, device),
            config.model,
        )?;
        let inputs = test_positions(config.model)?;
        let labels = Tensor::new(&[0_u32, 2], device)?;
        let objective = || -> candle_core::Result<Tensor> {
            let (_, wdl) = inputs.logits(&net)?;
            candle_nn::loss::cross_entropy(&wdl, &labels)
        };
        // Zero output initialization needs one update before trunk gradients flow.
        SGD::new(params.all_vars(), 0.1)?.backward_step(&objective()?)?;
        let grads = objective()?.backward()?;
        let params = params.data().lock().unwrap();
        for name in ["input.weight", "transformer_value.output.weight"] {
            let grad = grads.get(params[name].as_tensor()).expect("value gradient");
            assert!(grad.abs()?.sum_all()?.to_scalar::<f32>()? > 0.0, "{name}");
        }
        Ok(())
    }
}
