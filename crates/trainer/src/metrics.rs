use std::{collections::HashMap, fmt::Write, fs, path::Path, time::Instant};

use candle_core::Tensor;
use chess_network::checkpoint;
use serde::Serialize;

use crate::{config::TrainingConfig, data::Result, model::Losses, plan::TrainingPlan};

const GENERATION_BUDGET_WEIGHT: f64 = 1.0;
const METRICS_INTERVAL: usize = 10;

#[derive(Default)]
struct LossTotals {
    positions: usize,
    policy_sum: f64,
    wdl_sum: f64,
}

impl LossTotals {
    fn add(&mut self, policy: f64, wdl: f64, positions: usize) {
        self.positions += positions;
        self.policy_sum += policy * positions as f64;
        self.wdl_sum += wdl * positions as f64;
    }

    fn means(&self) -> [f64; 2] {
        [
            self.policy_sum / self.positions as f64,
            self.wdl_sum / self.positions as f64,
        ]
    }
}

#[derive(Serialize)]
pub struct Evaluation {
    pub test_policy_loss: f64,
    pub uniform_policy_loss: f64,
    pub beats_uniform_policy: bool,
    pub test_wdl_loss: f64,
    pub prior_wdl_loss: f64,
}

#[derive(Serialize)]
struct SourceMetrics<'a> {
    name: &'a str,
    dataset: &'a Path,
    positions: usize,
    positions_seen: usize,
    epochs: f64,
}

#[derive(Serialize)]
struct DatasetMetrics<'a> {
    estimated_generation_seconds: f64,
    optimizer_steps: usize,
    training_sources: Vec<SourceMetrics<'a>>,
    train_games: usize,
    train_positions: usize,
    test_game_ids: &'a [u64],
    test_positions: usize,
}

#[derive(Serialize)]
struct Summary<'a> {
    #[serde(flatten)]
    run: chess_config::RunArgs,
    #[serde(flatten)]
    data: DatasetMetrics<'a>,
    #[serde(flatten)]
    evaluation: Evaluation,
    completed_epochs: usize,
    partial_epoch_positions: usize,
    setup_seconds: f64,
    training_seconds: f64,
    evaluation_seconds: f64,
    dtype: &'static str,
    layer_norm_backward: bool,
}

#[derive(Serialize, serde::Deserialize)]
pub struct TrainingResult {
    pub train_positions: usize,
    pub positions_seen: usize,
    pub optimizer_steps: usize,
    pub generation_seconds: f64,
    pub training_seconds: f64,
    pub budget_seconds: f64,
    pub test_policy_loss: f64,
    pub test_wdl_loss: f64,
    pub test_loss: f64,
}

pub struct Metrics<'a> {
    data: DatasetMetrics<'a>,
    target_seconds: f64,
    started: Instant,
    setup_seconds: f64,
    positions_seen: usize,
    samples: Vec<([Tensor; 2], usize)>,
    window_totals: LossTotals,
    epoch_totals: LossTotals,
    csv: String,
}

impl<'a> Metrics<'a> {
    pub fn start(
        config: &'a TrainingConfig,
        plan: &TrainingPlan<'a>,
        setup_started: Instant,
    ) -> Self {
        let datasets = plan.datasets;
        let held_out = plan.held_out;
        let train_games = datasets.iter().map(|data| data.train_games).sum::<usize>();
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
        let training_sources = config
            .sources
            .iter()
            .zip(&plan.sources)
            .map(|((name, source), plan)| SourceMetrics {
                name,
                dataset: &source.dataset,
                positions: plan.rows.len(),
                positions_seen: plan.positions_seen,
                epochs: plan.positions_seen as f64 / plan.rows.len() as f64,
            })
            .collect();
        let started = Instant::now();
        Self {
            data: DatasetMetrics {
                estimated_generation_seconds: generation_seconds,
                optimizer_steps: plan.steps,
                training_sources,
                train_games,
                train_positions,
                test_game_ids: &held_out.test_ids,
                test_positions: held_out.test.len(),
            },
            target_seconds: datasets.iter().map(|d| d.target_seconds).sum(),
            started,
            setup_seconds: started.duration_since(setup_started).as_secs_f64(),
            positions_seen: 0,
            samples: Vec::with_capacity(METRICS_INTERVAL),
            window_totals: LossTotals::default(),
            epoch_totals: LossTotals::default(),
            csv: String::from(
                "loss,loss/policy,loss/wdl,lr,elapsed_time,step,position_seen,epoch\n",
            ),
        }
    }

    pub fn record(&mut self, step: usize, size: usize, lr: f64, losses: Losses) -> Result<()> {
        let train_positions = self.data.train_positions;
        let planned_steps = self.data.optimizer_steps;
        let previous_epoch = self.positions_seen / train_positions;
        self.positions_seen += size;
        let positions_seen = self.positions_seen;
        self.samples
            .push(([losses.policy.detach(), losses.wdl.detach()], size));
        let report_window = step.is_multiple_of(METRICS_INTERVAL) || step == planned_steps;
        let report_epoch =
            positions_seen / train_positions > previous_epoch || step == planned_steps;
        if report_window || report_epoch {
            // Reading all pending scalars together synchronizes the GPU once per report.
            let losses: Vec<_> = self
                .samples
                .iter()
                .flat_map(|(losses, _)| losses.iter())
                .collect();
            let values = Tensor::stack(&losses, 0)?.to_vec1::<f32>()?;
            for ((_, positions), loss) in self.samples.drain(..).zip(values.chunks_exact(2)) {
                let (policy, wdl) = (f64::from(loss[0]), f64::from(loss[1]));
                self.epoch_totals.add(policy, wdl, positions);
                self.window_totals.add(policy, wdl, positions);
            }
        }
        if report_window {
            let [policy, wdl] = self.window_totals.means();
            let elapsed = self.started.elapsed().as_secs_f64();
            let epoch = positions_seen.div_ceil(train_positions);
            let loss = policy + wdl;
            writeln!(
                self.csv,
                "{loss},{policy},{wdl},{lr},{elapsed},{step},{positions_seen},{epoch}"
            )?;
            self.window_totals = LossTotals::default();
        }
        if report_epoch {
            let [policy, value] = self.epoch_totals.means();
            if !policy.is_finite() || !value.is_finite() {
                return Err("non-finite training loss".into());
            }
            println!("step {step}/{planned_steps}: train policy {policy:.4}, WDL {value:.4}");
            self.epoch_totals = LossTotals::default();
        }

        Ok(())
    }

    pub fn save(
        self,
        recipe: &crate::Recipe,
        tensors: HashMap<String, Tensor>,
        evaluation_started: Instant,
        evaluation: Evaluation,
        output: &chess_config::OutputArgs,
    ) -> Result<TrainingResult> {
        let evaluation_seconds = evaluation_started.elapsed().as_secs_f64();
        let training_seconds = evaluation_started
            .duration_since(self.started)
            .as_secs_f64();
        let planned_steps = self.data.optimizer_steps;
        let output_dir = &output.output_dir;
        let generation_seconds = self.data.estimated_generation_seconds;
        let train_positions = self.data.train_positions;
        let positions_seen = self.positions_seen;
        let Evaluation {
            test_policy_loss: policy,
            uniform_policy_loss: uniform,
            test_wdl_loss: value,
            prior_wdl_loss: value_baseline,
            ..
        } = evaluation;
        println!(
            "test policy {policy:.4} vs uniform {uniform:.4}; test WDL {value:.4} vs prior {value_baseline:.4}"
        );
        let completed_epochs = positions_seen / train_positions;
        let partial_epoch_positions = positions_seen % train_positions;
        println!(
            "epochs: {completed_epochs} complete, {partial_epoch_positions}/{train_positions} positions in a partial epoch"
        );

        let summary = Summary {
            run: output.run,
            data: self.data,
            evaluation,
            completed_epochs,
            partial_epoch_positions,
            setup_seconds: self.setup_seconds,
            training_seconds,
            evaluation_seconds,
            dtype: "f32",
            layer_norm_backward: true,
        };
        checkpoint::save(output_dir, tensors, recipe, summary)?;
        fs::write(output_dir.join("training.csv"), self.csv)?;
        let target_seconds = self.target_seconds;
        let timed_seconds = self.started.elapsed().as_secs_f64() + target_seconds;
        let setup_seconds = self.setup_seconds - target_seconds;
        println!("training target preparation: {target_seconds:.2}s charged");
        println!("saved {}", output_dir.display());
        println!(
            "runtime: {timed_seconds:.2}s timed (training, held-out evaluation, and save); {setup_seconds:.2}s setup excluded; {planned_steps} optimizer steps ({training_seconds:.2}s training, {evaluation_seconds:.2}s held-out evaluation)"
        );
        let spent = timed_seconds + GENERATION_BUDGET_WEIGHT * generation_seconds;
        println!(
            "training budget: {spent:.2}s spent ({timed_seconds:.2}s timed runtime + {GENERATION_BUDGET_WEIGHT} × {generation_seconds:.2}s estimated generation)"
        );
        Ok(TrainingResult {
            train_positions,
            positions_seen,
            optimizer_steps: planned_steps,
            generation_seconds,
            training_seconds,
            budget_seconds: spent,
            test_policy_loss: policy,
            test_wdl_loss: value,
            test_loss: policy + value,
        })
    }
}
