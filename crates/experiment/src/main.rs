use std::{
    error::Error,
    fs,
    path::{Path, PathBuf},
};

use chess_config::{Effects, OutputArgs, RunArgs, TomlConfig};
use chess_engine::{
    matches::{
        self, MatchResult, Mode, Options, Verdict,
        benchmark::{self, Timing},
    },
    model_evaluator::ModelEvaluator,
    self_play,
    settings::{EngineConfig, SearchSettings},
};
use chess_trainer::{Recipe, TrainingResult};
use clap::Parser;
use serde::Serialize;

mod folders;
mod recipe;
use recipe::{ExperimentKind, Plan};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Parser)]
enum Cli {
    /// Create a dated experiment folder with an editable experiment.toml.
    New {
        #[arg(value_parser = folders::slug)]
        name: String,
    },
    /// Run a plan by short name or full dated folder name.
    Run {
        name: String,
        #[command(flatten)]
        run: RunArgs,
    },
}

struct Settings {
    eval: Options,
    search: SearchSettings,
    datagen: self_play::Config,
}

impl Settings {
    fn load() -> Result<Self> {
        Ok(Self {
            eval: Options::from_repo_file("eval-model.toml")?,
            search: EngineConfig::from_repo_file("engine.toml")?.search,
            datagen: self_play::Config::from_repo_file("datagen.toml")?,
        })
    }
}

#[derive(Serialize)]
struct Benchmarks {
    training: Timing,
    inference: Timing,
}

fn changed(timing: &Timing) -> bool {
    let [low, high] = timing.ci95;
    (timing.ratio - 1.).abs() > 0.02 && (low > 1. || high < 1.)
}

impl Benchmarks {
    fn measure(arms: [&Recipe; 2], settings: &Settings, run: RunArgs) -> Result<Self> {
        let tmp = tempfile::tempdir()?;
        let paths = ["control", "treatment"].map(|name| tmp.path().join(name));
        let times = chess_trainer::benchmark::measure(arms, run, [&paths[0], &paths[1]])?;
        let training = benchmark::summarize(times)?;
        let [a, b] = paths.map(|p| ModelEvaluator::load(&p, run.device));
        let inference = benchmark::inference(&settings.eval, &settings.search, [&a?, &b?])?;
        Ok(Self {
            training,
            inference,
        })
    }

    fn validate(&self, effects: Effects) -> Result<()> {
        for (name, timing, declared) in [
            ("training", &self.training, effects.training_speed),
            ("inference", &self.inference, effects.inference_speed),
        ] {
            println!(
                "{name} treatment/control time ratio {:.4}, 95% CI {:?}",
                timing.ratio, timing.ci95
            );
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

#[derive(Serialize)]
struct Results {
    #[serde(flatten)]
    runtime: RunArgs,
    kind: ExperimentKind,
    artifacts: PathBuf,
    effects: Effects,
    benchmark: Option<Benchmarks>,
    control: Option<TrainingResult>,
    treatment: Option<TrainingResult>,
    comparison: Option<MatchResult>,
    successor: Option<TrainingResult>,
    successor_check: Option<MatchResult>,
}

impl Results {
    fn save(&self, folder: &Path) -> Result<()> {
        let temp = folder.join("results.tmp");
        fs::write(&temp, toml::to_string_pretty(self)?)?;
        fs::rename(temp, folder.join("results.toml"))?;
        Ok(())
    }

    fn train(&mut self, folder: &Path, arm: &str, recipe: &Recipe) -> Result<f64> {
        println!("Training {arm}");
        let output = OutputArgs {
            run: self.runtime,
            output_dir: self.artifacts.join(arm),
        };
        let metrics = chess_trainer::run(recipe, &output)?;
        let spent = metrics.budget_seconds;
        let per_example = metrics.training_seconds / metrics.positions_seen as f64;
        match arm {
            "control" => self.control = Some(metrics),
            "treatment" => self.treatment = Some(metrics),
            "successor" => self.successor = Some(metrics),
            _ => unreachable!(),
        }
        self.save(folder)?;
        if !(3420.0..=3780.0).contains(&spent) {
            return Err(
                format!("{arm} spent {spent:.1}s, outside the 60 minute budget ±5%").into(),
            );
        }
        Ok(per_example)
    }

    fn run(
        &mut self,
        folder: &Path,
        control: Recipe,
        mut treatment: Recipe,
        mut settings: Settings,
    ) -> Result<()> {
        let timing = Benchmarks::measure([&control, &treatment], &settings, self.runtime)?;
        let scaled = changed(&timing.inference);
        let visit_ratio = if scaled {
            timing.inference.ratio.recip()
        } else {
            1.
        };
        let train_ratio = if changed(&timing.training) {
            timing.training.ratio
        } else {
            1.
        };
        let mut seconds_per_example = timing.training.control_seconds;
        let validation = timing.validate(self.effects);
        self.benchmark = Some(timing);
        self.save(folder)?;
        validation?;
        let candidate = self.artifacts.join("treatment");
        let baseline = if self.effects.training {
            self.train(folder, "control", &control)?;
            if train_ratio != 1. {
                let metrics = self.control.as_ref().unwrap();
                recipe::scale(
                    &mut treatment,
                    3600.
                        / (metrics.budget_seconds + metrics.training_seconds * (train_ratio - 1.)),
                )?;
            }
            seconds_per_example = self.train(folder, "treatment", &treatment)?;
            self.artifacts.join("control")
        } else {
            recipe::copy_with_inference(
                &settings.eval.baseline_dir,
                &candidate,
                treatment.inference,
            )?;
            settings.eval.baseline_dir.clone()
        };
        let mode = match self.kind {
            ExperimentKind::Improvement => Mode::Gainer,
            ExperimentKind::Ablation => Mode::NonRegression,
        };
        let result = compare(
            &settings,
            &baseline,
            &candidate,
            mode,
            visit_ratio,
            self.runtime,
        )?;
        let successor = scaled && result.verdict == Verdict::Passed;
        self.comparison = Some(result);
        self.save(folder)?;
        if successor {
            let datasets = generate(&mut settings.datagen, &candidate, self.runtime)?;
            recipe::use_generated_data(&mut treatment, datasets, seconds_per_example)?;
            self.train(folder, "successor", &treatment)?;
            self.successor_check = Some(compare(
                &settings,
                &candidate,
                &self.artifacts.join("successor"),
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

fn compare(
    settings: &Settings,
    control: &Path,
    candidate: &Path,
    mode: Mode,
    ratio: f64,
    run: RunArgs,
) -> Result<MatchResult> {
    let baseline = ModelEvaluator::load(control, run.device)?;
    let treatment = ModelEvaluator::load(candidate, run.device)?;
    Ok(matches::run_at_ratio(
        &settings.eval,
        run.seed,
        mode,
        ratio,
        [&baseline, &treatment],
        settings.search,
    )?)
}

fn generate(
    config: &mut self_play::Config,
    candidate: &Path,
    run: RunArgs,
) -> Result<Vec<PathBuf>> {
    config.model = candidate.to_owned();
    let model = ModelEvaluator::load(candidate, run.device)?;
    let output = OutputArgs {
        run,
        output_dir: candidate.join("self-play"),
    };
    self_play::generate(config, &model, &output)
}

fn main() -> Result<()> {
    let (folder, run) = match Cli::parse() {
        Cli::New { name } => {
            let plan = folders::create(&name)?;
            println!("{}", plan.display());
            return Ok(());
        }
        Cli::Run { name, run } => (folders::resolve(&name)?, run),
    };
    let config = folder.join("experiment.toml");
    let source = fs::read_to_string(&config).map_err(|e| format!("{}: {e}", config.display()))?;
    let plan: Plan = toml::from_str(&source)?;
    let seed = run.seed;
    let control = Recipe::from_repo_file("model.toml")?;
    let (treatment, effects) = recipe::apply(&control, plan.treatment)?;
    let settings = Settings::load()?;
    let artifacts = folders::reserve_artifacts(&folder)?;
    println!(
        "Experiment {}, seed {seed}, artifacts {}",
        folder.display(),
        artifacts.display()
    );
    let mut results = Results {
        runtime: run,
        kind: plan.kind,
        artifacts,
        effects,
        benchmark: None,
        control: None,
        treatment: None,
        comparison: None,
        successor: None,
        successor_check: None,
    };
    results.save(&folder)?;
    results.run(&folder, control, treatment, settings)
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let control = Recipe::from_repo_file("model.toml")?;
        let patch =
            std::env::var("BENCH_TREATMENT").unwrap_or_else(|_| "model.ffn_width=256".into());
        let (treatment, effects) = recipe::apply(&control, toml::from_str(&patch)?)?;
        let timing = Benchmarks::measure(
            [&control, &treatment],
            &Settings::load()?,
            RunArgs {
                seed: 42,
                device: chess_config::DeviceConfig::Cuda,
            },
        )?;
        println!("{}", toml::to_string_pretty(&timing)?);
        timing.validate(effects)
    }
}
