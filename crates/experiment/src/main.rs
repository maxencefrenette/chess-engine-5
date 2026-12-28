use std::{
    error::Error,
    fs,
    path::{Path, PathBuf},
    time::Duration,
};

use chess_config::{Effects, OutputArgs, RunArgs};
use chess_engine::{
    matches::{
        self, MatchResult, Mode, Options, Verdict,
        benchmark::{self, Timing},
    },
    model_evaluator::ModelEvaluator,
    self_play,
    settings::SearchSettings,
};
use chess_trainer::{Recipe, TrainingResult};
use clap::Parser;
use serde::{Deserialize, Serialize};

mod allocation;
mod fastchess;
mod folders;
mod plan;
mod promote;
mod recipe;
mod stockfish;
mod sweep;
mod timed;
use plan::{Experiment, Snapshot};
use recipe::ExperimentKind;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Parser)]
enum Cli {
    /// Benchmark the deployed UCI engine against Stockfish. No promotion.
    Benchmark {
        /// Random opening seed unless specified.
        #[arg(long, value_parser = clap::value_parser!(u64).range(..=i64::MAX as u64))]
        seed: Option<u64>,
    },
    /// Create a dated experiment folder with an editable experiment.toml.
    ///
    /// Set kind to "improvement" or "ablation". Override fields under treatment.model,
    /// treatment.training, treatment.inference, treatment.search or treatment.datagen.
    /// Set epochs under treatment.training and proportions under treatment.training.sources.NAME.
    /// Change visits under treatment.datagen.sources.NAME. A zero proportion drops that source.
    /// For a matched-seed comparison of existing and fresh data use only kind = "data_refresh".
    ///
    /// For timed UCI matches, add clock = { initial_ms = 3000, increment_ms = 30 }
    /// above the tables. Both sides use the deployed checkpoint. Set treatment.search,
    /// treatment.uci.batch_size or treatment.uci.time_management. Use gauntlet for sweeps.
    ///
    /// To screen named variants add screening = { mode = "loss" } or
    /// screening = { mode = "gauntlet", pairs = 250 } above the tables.
    /// Set require_gain = true inside screening to require a win over the control.
    /// Each [variants.NAME] overrides the shared [treatment], e.g. [variants.low.training.optimizer].
    New {
        #[arg(value_parser = folders::slug)]
        name: String,
        /// Start with a two-variant sweep template.
        #[arg(long)]
        sweep: bool,
        /// Compare search or UCI settings at 3+0.03 with fastchess.
        /// Edit the shared clock in milliseconds before running.
        #[arg(long)]
        timed: bool,
    },
    /// Run a plan by short name or full dated folder name.
    Run {
        name: String,
        #[command(flatten)]
        run: RunArgs,
    },
    /// Continue an interrupted experiment or screen newly appended variants.
    Resume { name: String },
    /// Freeze one screened variant and run its promotion test with a fresh seed.
    Confirm { name: String, variant: String },
    /// Adopt a passing treatment if the baseline is still current.
    Promote { name: String },
}

#[derive(Serialize, Deserialize)]
struct Benchmarks {
    training: Timing,
    inference: Timing,
}

fn changed(timing: &Timing) -> bool {
    let [low, high] = timing.ci95;
    (timing.ratio - 1.).abs() > 0.02 && (low > 1. || high < 1.)
}

impl Benchmarks {
    fn measure(
        arms: [&Recipe; 2],
        settings: &Experiment,
        run: RunArgs,
        multiplier: u64,
    ) -> Result<Self> {
        let tmp = tempfile::tempdir()?;
        let paths = ["control", "treatment"].map(|name| tmp.path().join(name));
        let times = chess_trainer::benchmark::measure(
            arms,
            run,
            [&paths[0], &paths[1]],
            Duration::from_millis(350 * multiplier),
        )?;
        let training = benchmark::summarize(times)?;
        let [a, b] = paths.map(|p| ModelEvaluator::load(&p, run.device));
        let inference = benchmark::inference(
            &settings.eval,
            &settings.engine[0].search,
            [&a?, &b?],
            Duration::from_millis(40 * multiplier),
        )?;
        Ok(Self {
            training,
            inference,
        })
    }

    fn verified(effects: Effects, mut measure: impl FnMut(u64) -> Result<Self>) -> Result<Self> {
        let first = measure(1)?;
        if let Err(reason) = first.validate(effects) {
            eprintln!("{reason}. Rechecking with three times the sample duration.");
            return measure(3);
        }
        Ok(first)
    }

    fn validate(&self, effects: Effects) -> Result<()> {
        for (name, timing, declared) in [
            ("training", &self.training, effects.training_speed),
            ("inference", &self.inference, effects.inference_speed),
        ] {
            if changed(timing) && !declared {
                return Err(format!(
                    "unexpected {name} speed change, check #[effects] declarations"
                )
                .into());
            }
        }
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
struct Results {
    #[serde(flatten)]
    runtime: RunArgs,
    git_revision: String,
    failure: Option<String>,
    kind: ExperimentKind,
    artifacts: PathBuf,
    effects: Effects,
    benchmark: Option<Benchmarks>,
    control: Option<TrainingResult>,
    treatment: Option<TrainingResult>,
    comparison: Option<MatchResult>,
    timed: Option<timed::Stats>,
    successor: Option<TrainingResult>,
    successor_check: Option<MatchResult>,
}

impl Results {
    fn new(run: RunArgs, artifacts: PathBuf, plan: &Experiment) -> Self {
        Self {
            runtime: run,
            git_revision: git_revision(),
            failure: None,
            kind: plan.kind,
            artifacts,
            effects: plan.effects,
            benchmark: None,
            control: None,
            treatment: None,
            comparison: None,
            timed: None,
            successor: None,
            successor_check: None,
        }
    }

    fn save(&self, folder: &Path) -> Result<()> {
        atomic(&folder.join("results.toml"), toml::to_string_pretty(self)?)
    }

    fn passed(&self) -> bool {
        self.comparison
            .as_ref()
            .is_some_and(|m| m.verdict == Verdict::Passed)
            && (!self.scaled()
                || self
                    .successor_check
                    .as_ref()
                    .is_some_and(|m| m.verdict == Verdict::Passed))
    }

    fn visit_ratio(&self) -> f64 {
        self.benchmark
            .as_ref()
            .filter(|t| changed(&t.inference))
            .map_or(1., |t| t.inference.ratio.recip())
    }

    fn scaled(&self) -> bool {
        self.benchmark
            .as_ref()
            .is_some_and(|t| changed(&t.inference))
    }

    fn completed(&self) -> bool {
        self.comparison.as_ref().is_some_and(|m| {
            m.verdict != Verdict::Passed || !self.scaled() || self.successor_check.is_some()
        })
    }

    fn train(
        &mut self,
        folder: &Path,
        arm: &str,
        recipe: &mut Recipe,
        dir: PathBuf,
    ) -> Result<f64> {
        let slot = match arm {
            "control" => &mut self.control,
            "treatment" => &mut self.treatment,
            "successor" => &mut self.successor,
            _ => unreachable!(),
        };

        let new = slot.is_none();
        if new {
            *slot = Some(allocation::train(
                &dir,
                recipe,
                self.runtime,
                chess_trainer::run,
            )?);
        }
        let metrics = slot.as_ref().unwrap();
        let spent = metrics.budget_seconds;
        let seconds = metrics.training_seconds / metrics.positions_seen as f64;
        if new {
            self.save(folder)?;
        }
        if !allocation::in_budget(spent) {
            return Err(
                format!("{arm} spent {spent:.1}s, outside the 60 minute budget ±5%").into(),
            );
        }
        Ok(seconds)
    }

    fn generate(
        &self,
        dir: PathBuf,
        config: &mut self_play::Config,
        teacher: &Path,
        recipe: &mut Recipe,
    ) -> Result<()> {
        let index = dir.join("datasets.json");
        let paths: chess_config::Sources<PathBuf> = if index.try_exists()? {
            serde_json::from_slice(&fs::read(index)?)?
        } else {
            config.model = teacher.to_owned();
            let model = ModelEvaluator::load(teacher, self.runtime.device)?;
            let paths = self_play::generate(
                config,
                &model,
                &OutputArgs {
                    run: self.runtime,
                    output_dir: dir,
                },
            )?;
            atomic(&index, serde_json::to_vec(&paths)?)?;
            paths
        };
        allocation::attach(recipe, paths)
    }

    fn prepare(
        &mut self,
        folder: &Path,
        plan: &mut Experiment,
        shared: &Path,
        pool: PathBuf,
    ) -> Result<(PathBuf, PathBuf, f64)> {
        let incumbent = &plan.eval.baseline_dir;
        if plan.search_only() {
            return Ok((incumbent.clone(), incumbent.clone(), 0.));
        }
        let candidate = self.artifacts.join("treatment");
        if self.benchmark.is_none() {
            // Isolate speed effects on identical inputs before generating new pools.
            let sources = std::mem::replace(
                &mut plan.candidate.training.sources,
                plan.control.training.sources.clone(),
            );
            self.benchmark = Some(Benchmarks::verified(self.effects, |multiplier| {
                Benchmarks::measure(
                    [&plan.control, &plan.candidate],
                    plan,
                    self.runtime,
                    multiplier,
                )
            })?);
            plan.candidate.training.sources = sources;
            self.save(folder)?;
        }
        let timing = self.benchmark.as_ref().unwrap();
        for (name, timing) in [
            ("training", &timing.training),
            ("inference", &timing.inference),
        ] {
            println!(
                "{name} treatment/control time ratio {:.4}, 95% CI {:?}",
                timing.ratio, timing.ci95
            );
        }
        timing.validate(self.effects)?;
        let mut seconds = timing.training.control_seconds;
        let train_ratio = if changed(&timing.training) {
            timing.training.ratio
        } else {
            1.
        };
        if !self.effects.training {
            if !candidate.try_exists()? {
                checkpoint(&candidate, |dir| {
                    recipe::copy_with_inference(incumbent, &dir, plan.candidate.inference)
                })?;
            }
            return Ok((incumbent.clone(), candidate, seconds));
        }
        if plan.fresh && self.kind != ExperimentKind::DataRefresh {
            self.generate(
                shared.join("control-data"),
                &mut plan.datagen[0],
                incumbent,
                &mut plan.control,
            )?;
            allocation::fit(&mut plan.control, seconds)?;
        }
        let baseline = shared.join("control");
        seconds = self.train(folder, "control", &mut plan.control, baseline.clone())?;
        if plan.fresh {
            self.generate(pool, &mut plan.datagen[1], incumbent, &mut plan.candidate)?;
        }
        if plan.fresh || plan.mix_changed || train_ratio != 1. {
            allocation::fit(&mut plan.candidate, seconds * train_ratio)?;
        }
        seconds = self.train(folder, "treatment", &mut plan.candidate, candidate.clone())?;
        Ok((baseline, candidate, seconds))
    }

    fn compare(
        &mut self,
        root: &Path,
        plan: &Experiment,
        paths: [&Path; 2],
        mode: Mode,
    ) -> Result<()> {
        self.comparison = Some(if let Some(clock) = plan.clock {
            let (result, stats) =
                timed::play(root, &self.artifacts, plan, clock, mode, self.runtime)?;
            self.timed = Some(stats);
            result
        } else {
            compare(
                &plan.eval,
                paths,
                plan.engine.map(|e| e.search),
                mode,
                self.visit_ratio(),
                self.runtime,
            )?
        });
        Ok(())
    }

    fn run(&mut self, folder: &Path, root: &Path, mut plan: Experiment) -> Result<()> {
        let (baseline, candidate, seconds) = self.prepare(
            folder,
            &mut plan,
            &self.artifacts.clone(),
            self.artifacts.join("treatment-data"),
        )?;
        if self.comparison.is_none() {
            let mode = match self.kind {
                ExperimentKind::Improvement => Mode::Gainer,
                ExperimentKind::Ablation => Mode::NonRegression,
                ExperimentKind::DataRefresh => Mode::DataRefresh,
            };
            self.compare(root, &plan, [&baseline, &candidate], mode)?;
            self.save(folder)?;
        }
        if !self.completed() {
            self.generate(
                self.artifacts.join("successor-data"),
                &mut plan.datagen[1],
                &candidate,
                &mut plan.candidate,
            )?;
            allocation::fit(&mut plan.candidate, seconds)?;
            self.train(
                folder,
                "successor",
                &mut plan.candidate,
                self.artifacts.join("successor"),
            )?;
            self.successor_check = Some(compare(
                &plan.eval,
                [&candidate, &self.artifacts.join("successor")],
                [plan.engine[1].search; 2],
                Mode::NonRegression,
                1.,
                RunArgs {
                    seed: self.runtime.seed + 1,
                    ..self.runtime
                },
            )?);
            self.save(folder)?;
        }
        Ok(())
    }
}

fn checkpoint<T>(dir: &Path, write: impl FnOnce(PathBuf) -> Result<T>) -> Result<T> {
    let tmp = tempfile::tempdir_in(dir.parent().ok_or("missing checkpoint parent")?)?;
    let staging = tmp.path().join("checkpoint");
    let value = write(staging.clone())?;
    fs::rename(staging, dir)?;
    Ok(value)
}

fn compare(
    options: &Options,
    paths: [&Path; 2],
    search: [SearchSettings; 2],
    mode: Mode,
    ratio: f64,
    run: RunArgs,
) -> Result<MatchResult> {
    let baseline = ModelEvaluator::load(paths[0], run.device)?;
    let other = if paths[0] != paths[1] {
        Some(ModelEvaluator::load(paths[1], run.device)?)
    } else {
        None
    };
    Ok(matches::run_at_ratio(
        options,
        run.seed,
        mode,
        ratio,
        [&baseline, other.as_ref().unwrap_or(&baseline)],
        search,
    )?)
}

fn atomic(path: &Path, contents: impl AsRef<[u8]>) -> Result<()> {
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, contents)?;
    fs::rename(tmp, path)?;
    Ok(())
}

fn git_revision() -> String {
    std::process::Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_owned())
        .unwrap_or_else(|| "unknown".into())
}

fn config_root() -> PathBuf {
    PathBuf::from(chess_config::repo_config_path(""))
}

#[derive(Serialize, Deserialize)]
struct Frozen {
    git_revision: String,
    runtime: RunArgs,
    snapshot: Snapshot,
}

fn start(folder: &Path, artifacts: PathBuf, root: &Path, run: RunArgs) -> Result<()> {
    if folder.join("results.toml").try_exists()? {
        return Err("experiment already has results, use resume for interrupted runs".into());
    }
    let snapshot = Snapshot::read(root, folder)?;
    if sweep::is_sweep(&snapshot.plan)? {
        return sweep::start(
            folder,
            &artifacts,
            Frozen {
                git_revision: git_revision(),
                runtime: run,
                snapshot,
            },
        );
    }
    let plan = Experiment::resolve(&snapshot)?;
    fs::create_dir(&artifacts)?;
    let _lock = lock(&artifacts)?;
    atomic(
        &artifacts.join("snapshot.toml"),
        toml::to_string(&Frozen {
            git_revision: git_revision(),
            runtime: run,
            snapshot,
        })?,
    )?;
    let mut results = Results::new(run, artifacts.clone(), &plan);
    results.save(folder)?;
    execute(folder, &artifacts, &mut results, plan)
}

fn execute(folder: &Path, root: &Path, results: &mut Results, plan: Experiment) -> Result<()> {
    println!(
        "Experiment {}, seed {}, artifacts {}",
        folder.display(),
        results.runtime.seed,
        results.artifacts.display()
    );
    results.run(folder, root, plan)
}

fn lock(artifacts: &Path) -> Result<fs::File> {
    let file = fs::File::open(artifacts)?;
    file.try_lock()
        .map_err(|e| format!("cannot lock {}: {e}", artifacts.display()))?;
    Ok(file)
}

#[derive(Clone, Copy)]
enum Action<'a> {
    Resume,
    Confirm(&'a str),
    Promote,
}

fn existing(folder: &Path, artifacts: &Path, action: Action<'_>) -> Result<()> {
    let _lock = lock(artifacts)?;
    if artifacts.join("benchmark.toml").exists() {
        if !matches!(action, Action::Resume) {
            return Err("benchmarks have no selection or promotion".into());
        }
        return stockfish::resume(folder, artifacts);
    }
    let frozen: Frozen = toml::from_str(&fs::read_to_string(artifacts.join("snapshot.toml"))?)?;
    if sweep::is_sweep(&frozen.snapshot.plan)? {
        return sweep::existing(folder, artifacts, frozen, action);
    }
    let promote = match action {
        Action::Resume => false,
        Action::Promote => true,
        Action::Confirm(_) => return Err("confirm requires a sweep".into()),
    };
    let mut results: Results = toml::from_str(&fs::read_to_string(folder.join("results.toml"))?)?;
    if results.artifacts != artifacts {
        return Err("artifact directory does not match experiment".into());
    }
    if results.completed() && !promote {
        return Err("experiment already completed".into());
    }
    if promote && !results.passed() {
        return Err("all required matches must pass before promotion".into());
    }
    let Frozen {
        runtime, snapshot, ..
    } = frozen;
    if fs::read_to_string(folder.join("experiment.toml"))? != snapshot.plan {
        return Err("experiment plan changed since startup".into());
    }
    let plan = Experiment::resolve(&snapshot)?;
    if runtime.seed != results.runtime.seed
        || runtime.device != results.runtime.device
        || plan.kind != results.kind
        || plan.effects != results.effects
    {
        return Err("experiment metadata changed since startup".into());
    }
    if promote {
        promote::apply(&config_root(), folder, &snapshot, &results, plan)
    } else {
        execute(folder, artifacts, &mut results, plan)
    }
}

fn main() -> Result<()> {
    let command = Cli::parse();
    match &command {
        Cli::Benchmark { seed } => {
            stockfish::start(seed.unwrap_or_else(|| rand::random_range(0..=i64::MAX as u64)))
        }
        Cli::New { name, sweep, timed } => {
            println!("{}", folders::create(name, *sweep, *timed)?.display());
            Ok(())
        }
        Cli::Run { name, run } => {
            let folder = folders::resolve(name)?;
            start(&folder, folders::artifacts(&folder)?, &config_root(), *run)
        }
        Cli::Resume { name } | Cli::Promote { name } | Cli::Confirm { name, .. } => {
            let folder = folders::resolve(name)?;
            existing(
                &folder,
                &folders::artifacts(&folder)?,
                match &command {
                    Cli::Promote { .. } => Action::Promote,
                    Cli::Confirm { variant, .. } => Action::Confirm(variant),
                    _ => Action::Resume,
                },
            )
        }
    }
}

#[cfg(test)]
fn test_snapshot(plan: &str) -> Result<Snapshot> {
    let tmp = tempfile::tempdir()?;
    fs::write(tmp.path().join("experiment.toml"), plan)?;
    Snapshot::read(&config_root(), tmp.path())
}

#[cfg(test)]
fn two_source_snapshot(plan: &str) -> Result<Snapshot> {
    let mut snapshot = test_snapshot(plan)?;
    let mut recipe: Recipe = toml::from_str(&snapshot.model)?;
    let mut datagen: self_play::Config = toml::from_str(&snapshot.datagen)?;
    recipe.training.evaluation_source = "deep".into();
    recipe.training.sources.clear();
    datagen.sources.clear();
    for (name, visits) in [("shallow", 400u16), ("deep", 800)] {
        recipe.training.sources.insert(
            name.into(),
            chess_trainer::TrainingSource {
                dataset: name.into(),
                proportion: 0.5,
            },
        );
        datagen.sources.insert(
            name.into(),
            self_play::Source {
                visits_per_move: visits.try_into()?,
                total_games: 10.try_into()?,
            },
        );
    }
    snapshot.model = toml::to_string(&recipe)?;
    snapshot.datagen = toml::to_string(&datagen)?;
    Ok(snapshot)
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) fn metrics(test_loss: f64) -> TrainingResult {
        TrainingResult {
            train_positions: 100,
            positions_seen: 200,
            optimizer_steps: 2,
            generation_seconds: 1000.,
            training_seconds: 2600.,
            budget_seconds: 3600.,
            test_policy_loss: 1.,
            test_wdl_loss: test_loss - 1.,
            test_loss,
        }
    }

    #[test]
    fn refresh_matches_the_existing_data_control_against_the_new_pool() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let root = tmp.path();
        let mut plan = Experiment::resolve(&test_snapshot("kind='data_refresh'")?)?;
        let original = plan.control.training.sources.clone();
        let run = RunArgs {
            seed: 42,
            device: chess_config::DeviceConfig::Cpu,
        };
        let mut results = Results::new(run, root.to_owned(), &plan);
        // Resume from cached checkpoints and generated data without running the GPU stages.
        results.benchmark = Some(Benchmarks {
            training: benchmark::summarize([[1., 1.]; 31])?,
            inference: benchmark::summarize([[1., 1.]; 31])?,
        });
        for arm in ["control", "treatment"] {
            fs::create_dir(root.join(arm))?;
            fs::write(
                root.join(arm).join("training-result.toml"),
                toml::to_string(&metrics(3.))?,
            )?;
        }
        let pool = root.join("treatment-data");
        fs::create_dir(&pool)?;
        let mut paths = chess_config::Sources::new();
        for name in original.keys() {
            let dir = pool.join(name);
            fs::create_dir(&dir)?;
            fs::write(
                dir.join("manifest.json"),
                r#"{"positions":100,"generation_seconds":10.0}"#,
            )?;
            paths.insert(name.clone(), dir);
        }
        fs::write(pool.join("datasets.json"), serde_json::to_vec(&paths)?)?;
        let (control, candidate, _) = results.prepare(root, &mut plan, root, pool)?;
        assert_eq!(control, root.join("control"));
        assert_eq!(candidate, root.join("treatment"));
        assert!(results.control.is_some() && results.treatment.is_some());
        assert!(plan.control.training.sources == original);
        for (name, path) in paths {
            assert_eq!(plan.candidate.training.sources[&name].dataset, path);
        }
        Ok(())
    }

    #[test]
    fn experiment_records_runtime_separately_from_the_recipe() -> Result<()> {
        let Cli::Run { run, .. } =
            Cli::try_parse_from(["experiment", "run", "wider-ffn", "--seed", "42"])?
        else {
            unreachable!()
        };
        let runtime = toml::Table::try_from(run)?;
        assert_eq!(runtime["seed"].as_integer(), Some(42));
        assert_eq!(runtime["device"].as_str(), Some("cuda"));
        assert!(
            Cli::try_parse_from([
                "experiment",
                "run",
                "wider-ffn",
                "--output-dir",
                "elsewhere"
            ])
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn unexpected_speed_gets_one_longer_measurement() -> Result<()> {
        let measure = |ratio| -> Result<Benchmarks> {
            Ok(Benchmarks {
                training: benchmark::summarize([[1., ratio]; 31])?,
                inference: benchmark::summarize([[1., 1.]; 31])?,
            })
        };
        for (first, second, expected) in [(1., 1., true), (1.1, 1., true), (1.1, 1.1, false)] {
            let mut calls = Vec::new();
            let timing = Benchmarks::verified(Effects::default(), |duration| {
                calls.push(duration);
                measure(if duration == 1 { first } else { second })
            })?;
            assert_eq!(calls, if first == 1. { vec![1] } else { vec![1, 3] });
            assert_eq!(timing.validate(Effects::default()).is_ok(), expected);
        }
        Ok(())
    }

    #[test]
    fn requires_both_a_material_and_significant_change() {
        let mut timing = Timing {
            control_seconds: 1.,
            treatment_seconds: 1.05,
            ratio: 1.05,
            ci95: [0.99, 1.11],
        };
        assert!(!changed(&timing));
        timing.ci95 = [1.03, 1.07];
        assert!(changed(&timing));
        timing.ratio = 1.01;
        timing.ci95 = [1.001, 1.019];
        assert!(!changed(&timing));
    }

    #[test]
    #[ignore = "requires the self-play pool and a CUDA device"]
    fn paired_benchmarks() -> Result<()> {
        let patch =
            std::env::var("BENCH_TREATMENT").unwrap_or_else(|_| "model.ffn_width=256".into());
        let experiment = Experiment::resolve(&test_snapshot(&format!(
            "kind='improvement'\n[treatment]\n{patch}"
        ))?)?;
        let timing = Benchmarks::measure(
            [&experiment.control, &experiment.candidate],
            &experiment,
            RunArgs {
                seed: 42,
                device: chess_config::DeviceConfig::Cuda,
            },
            1,
        )?;
        println!("{}", toml::to_string_pretty(&timing)?);
        timing.validate(experiment.effects)
    }
    #[test]
    #[ignore = "requires the baseline checkpoint, opening book and CUDA device"]
    fn resume_search_from_frozen_settings() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let folder = tmp.path();
        let artifacts = folder.join("models");
        let snapshot = test_snapshot("kind='improvement'\ntreatment.search.exploration=1.91")?;
        let mut eval: toml::Table = toml::from_str(&snapshot.eval)?;
        eval.insert("max_pairs".into(), 1.into());
        eval.insert(
            "baseline_visits_per_move".into(),
            toml::Value::try_from([4, 4])?,
        );
        for (name, text) in [
            ("experiment", snapshot.plan),
            ("eval-model", toml::to_string(&eval)?),
            ("engine", snapshot.engine),
            ("model", snapshot.model),
            ("datagen", snapshot.datagen),
        ] {
            fs::write(folder.join(format!("{name}.toml")), text)?;
        }
        let run = RunArgs {
            seed: 12345,
            device: chess_config::DeviceConfig::Cuda,
        };
        start(folder, artifacts.clone(), folder, run)?;
        let path = folder.join("results.toml");
        let mut results: Results = toml::from_str(&fs::read_to_string(&path)?)?;
        assert!(results.completed() && !results.passed() && results.benchmark.is_none());
        assert!(existing(folder, &artifacts, Action::Resume).is_err());
        assert!(existing(folder, &artifacts, Action::Promote).is_err());
        results.comparison = None;
        results.runtime.seed += 1;
        results.save(folder)?;
        assert!(existing(folder, &artifacts, Action::Resume).is_err());
        results.runtime.seed = run.seed;
        results.save(folder)?;
        fs::remove_file(folder.join("engine.toml"))?;
        existing(folder, &artifacts, Action::Resume)?;
        let results: Results = toml::from_str(&fs::read_to_string(&path)?)?;
        assert!(results.completed());
        assert_eq!(results.runtime.seed, 12345);
        Ok(())
    }
    #[test]
    #[ignore = "requires the baseline checkpoint, opening book and CUDA device"]
    fn fresh_pools_and_cached_stages() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let mut plan = Experiment::resolve(&test_snapshot(
            "kind='improvement'\ntreatment.datagen.temperature=0.71",
        )?)?;
        let run = RunArgs {
            seed: 12345,
            device: chess_config::DeviceConfig::Cuda,
        };
        let mut results = Results::new(run, tmp.path().to_owned(), &plan);
        for (i, recipe) in [&mut plan.control, &mut plan.candidate]
            .into_iter()
            .enumerate()
        {
            let name = ["control", "treatment"][i];
            let config = &mut plan.datagen[i];
            recipe.training.epochs = 1.;
            for (j, key) in recipe.training.sources.keys().enumerate() {
                let pool = &mut config.sources[key];
                pool.visits_per_move = (4 + j as u16).try_into()?;
                pool.total_games = 6.try_into()?;
            }
            results.generate(
                tmp.path().join(format!("{name}-data")),
                config,
                &plan.eval.baseline_dir,
                recipe,
            )?;
            let paths = recipe.training.sources.clone();
            results.generate(
                tmp.path().join(format!("{name}-data")),
                config,
                Path::new("should-not-reload"),
                recipe,
            )?;
            assert_eq!(paths[0].dataset, recipe.training.sources[0].dataset);
            recipe.training.num_positions = 100.try_into()?;
            // The retry needs more positions than this tiny pool can supply.
            let missed = tmp.path().join(name).with_extension("budget-miss");
            for _ in 0..2 {
                let err = results
                    .train(tmp.path(), name, recipe, tmp.path().join(name))
                    .unwrap_err();
                assert!(
                    err.to_string()
                        .contains("available after holding out games"),
                    "{err}"
                );
                assert!(missed.is_dir());
            }
            ModelEvaluator::load(&missed, chess_config::DeviceConfig::Cpu)?;
        }
        assert_ne!(
            plan.candidate.training.sources[0].dataset,
            plan.control.training.sources[0].dataset
        );
        Ok(())
    }
}
