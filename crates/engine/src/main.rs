use std::{error::Error, num::NonZeroU32, path::PathBuf, process::ExitCode};

use chess_config::{ConfigArgs, TomlConfig, repo_config_path};
use chess_engine::{
    chess::Game,
    matches::{self, Mode, Options, gauntlet::Gauntlet},
    model_evaluator::ModelEvaluator,
    self_play,
    settings::EngineConfig,
};
use clap::{Args, Parser, Subcommand};

#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Play over UCI with the deployed checkpoint or a specified model.
    Uci {
        model: Option<PathBuf>,
        #[arg(long, default_value = "cuda")]
        device: chess_config::DeviceConfig,
        #[command(flatten)]
        config: ConfigArgs,
    },
    Search {
        #[arg(long, default_value = "cuda")]
        device: chess_config::DeviceConfig,
        model: PathBuf,
        visits: NonZeroU32,
        moves: Vec<String>,
    },
    SelfPlay {
        #[command(flatten)]
        config: ConfigArgs,
        #[command(flatten)]
        output: chess_config::OutputArgs,
    },
    EvalModel {
        #[command(flatten)]
        eval: EvalArgs,
        /// Verify equal inference speed and use the baseline visit budget for both models.
        #[arg(long, global = true)]
        matched_speed: bool,
        #[command(subcommand)]
        action: ModelAction,
    },
    EvalSearch {
        #[command(flatten)]
        eval: EvalArgs,
        #[command(subcommand)]
        action: SearchAction,
    },
}

#[derive(Args)]
struct EvalArgs {
    #[arg(long, global = true, default_value = "cuda")]
    device: chess_config::DeviceConfig,
    /// Opening seed. A random seed is printed when omitted.
    #[arg(long, global = true)]
    seed: Option<u64>,
    #[command(flatten)]
    config: ConfigArgs,
}

#[derive(Args)]
struct Checkpoint {
    candidate_dir: PathBuf,
}

#[derive(Subcommand)]
enum ModelAction {
    Gainer(Checkpoint),
    NonRegression(Checkpoint),
    DataRefresh(Checkpoint),
    Fixed(Checkpoint),
    Gauntlet { plan: String },
}

#[derive(Subcommand)]
enum SearchAction {
    Gainer,
    NonRegression,
    Fixed,
    Gauntlet { plan: String },
}

fn run() -> Result<(), Box<dyn Error>> {
    match Cli::parse().command {
        Command::Uci {
            model,
            device,
            config,
        } => uci(model, device, config)?,
        Command::EvalModel {
            action,
            eval,
            matched_speed,
        } => {
            let options: Options = eval.config.load(&repo_config_path("eval-model.toml"))?;
            let seed = eval.seed.unwrap_or_else(rand::random);
            let settings = EngineConfig::from_repo_file("engine.toml")?.search;
            let (mode, checkpoint) = match action {
                ModelAction::Gainer(c) => (Mode::Gainer, c),
                ModelAction::NonRegression(c) => (Mode::NonRegression, c),
                ModelAction::DataRefresh(c) => (Mode::DataRefresh, c),
                ModelAction::Fixed(c) => (Mode::Fixed, c),
                ModelAction::Gauntlet { plan } => {
                    return Gauntlet::models(&plan)?.run(
                        options,
                        seed,
                        eval.device,
                        settings,
                        matched_speed,
                    );
                }
            };
            let baseline = ModelEvaluator::load(&options.baseline_dir, eval.device)?;
            let candidate = ModelEvaluator::load(&checkpoint.candidate_dir, eval.device)?;
            println!(
                "baseline={} candidate={} device={}",
                options.baseline_dir.display(),
                checkpoint.candidate_dir.display(),
                eval.device
            );
            matches::run(
                options,
                seed,
                mode,
                matched_speed,
                [&baseline, &candidate],
                [settings; 2],
            )?;
        }
        Command::EvalSearch { action, mut eval } => {
            let seed = eval.seed.unwrap_or_else(rand::random);
            let settings = EngineConfig::from_repo_file("engine.toml")?.search;
            let mode = match action {
                SearchAction::Gainer => Mode::Gainer,
                SearchAction::NonRegression => Mode::NonRegression,
                SearchAction::Fixed => Mode::Fixed,
                SearchAction::Gauntlet { plan } => {
                    let options = eval.config.load(&repo_config_path("eval-model.toml"))?;
                    return Gauntlet::search(&plan, settings)?.run(
                        options,
                        seed,
                        eval.device,
                        settings,
                        false,
                    );
                }
            };
            let (options, candidate) = search_options(&mut eval.config)?;
            let model = ModelEvaluator::load(&options.baseline_dir, eval.device)?;
            println!(
                "shared checkpoint={} device={}",
                options.baseline_dir.display(),
                eval.device
            );
            matches::run(
                options,
                seed,
                mode,
                false,
                [&model, &model],
                [settings, candidate],
            )?;
        }
        Command::SelfPlay { config, output } => {
            let config: self_play::Config = config.load(&repo_config_path("datagen.toml"))?;
            println!("Self-play seed {}", output.run.seed);
            let model = ModelEvaluator::load(&config.model, output.run.device)?;
            for (_, source) in self_play::generate(&config, &model, &output)? {
                println!("{}", source.display());
            }
        }
        Command::Search {
            device,
            model,
            visits,
            moves,
        } => search(device, &model, visits, moves)?,
    }
    Ok(())
}

fn uci(
    model: Option<PathBuf>,
    device: chess_config::DeviceConfig,
    config: ConfigArgs,
) -> Result<(), Box<dyn Error>> {
    let model = match model {
        Some(dir) => dir,
        None => Options::from_repo_file("eval-model.toml")?.baseline_dir,
    };
    let engine: EngineConfig = config.load(&repo_config_path("engine.toml"))?;
    Ok(chess_engine::uci::run(&model, device, engine.search)?)
}

fn search(
    device: chess_config::DeviceConfig,
    model: &std::path::Path,
    visits: NonZeroU32,
    moves: Vec<String>,
) -> Result<(), Box<dyn Error>> {
    let mut game = Game::default();
    for name in moves {
        let mv = game
            .legal_moves()
            .into_iter()
            .find(|mv| mv.to_string() == name)
            .ok_or_else(|| format!("illegal move: {name}"))?;
        if !game.play(mv) {
            return Err(format!("game already ended before {name}").into());
        }
    }
    if let Some(outcome) = game.outcome() {
        println!("{outcome:?}");
        return Ok(());
    }
    let config = EngineConfig::from_repo_file("engine.toml")?;
    let model = ModelEvaluator::load(model, device)?;
    let mut moves = model.search(&game, visits, &config.search)?;
    moves.sort_by_key(|entry| std::cmp::Reverse(entry.visits));
    for entry in moves {
        println!("{} {}", entry.mv, entry.visits);
    }
    Ok(())
}

fn search_options(
    config: &mut ConfigArgs,
) -> Result<(Options, chess_engine::settings::SearchSettings), Box<dyn Error>> {
    let mut candidate = Vec::new();
    config
        .set
        .retain(|entry| match entry.strip_prefix("candidate.") {
            Some(key) => {
                candidate.push(format!("search.{key}"));
                false
            }
            None => true,
        });
    let options: Options = config.load(&repo_config_path("eval-model.toml"))?;
    let candidate =
        EngineConfig::from_overrides(&repo_config_path("engine.toml"), &candidate)?.search;
    Ok((options, candidate))
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn search_overrides_apply_only_to_the_candidate() -> Result<(), Box<dyn Error>> {
        let baseline = EngineConfig::from_repo_file("engine.toml")?.search;
        let parsed = Cli::try_parse_from([
            "ce5",
            "eval-search",
            "fixed",
            "--set",
            "max_pairs=2",
            "--set",
            "candidate.exploration=2.5",
        ])?;
        let Command::EvalSearch { mut eval, .. } = parsed.command else {
            unreachable!()
        };
        let (_, candidate) = search_options(&mut eval.config)?;
        assert_eq!(candidate.exploration, 2.5);
        assert_eq!(candidate.reuse_subtree, baseline.reuse_subtree);
        for entry in ["baseline.exploration=2.5", "candidate.exploration=-1"] {
            eval.config.set = vec![entry.into()];
            assert!(search_options(&mut eval.config).is_err());
        }
        Ok(())
    }

    #[test]
    fn evaluation_flags_work_across_subcommands() -> Result<(), Box<dyn Error>> {
        let parsed = Cli::try_parse_from([
            "ce5",
            "eval-model",
            "--seed",
            "42",
            "gauntlet",
            "plan.toml",
            "--device",
            "cpu",
            "--matched-speed",
            "--set",
            "max_pairs=2",
        ])?;
        let Command::EvalModel {
            eval,
            matched_speed,
            ..
        } = parsed.command
        else {
            unreachable!()
        };
        assert_eq!(eval.seed, Some(42));
        assert!(eval.device == chess_config::DeviceConfig::Cpu);
        assert!(matched_speed);
        assert_eq!(eval.config.set, ["max_pairs=2"]);
        assert!(Cli::try_parse_from(["ce5", "eval-search", "fixed", "--matched-speed"]).is_err());
        Ok(())
    }
}
