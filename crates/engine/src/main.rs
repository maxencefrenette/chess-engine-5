use std::{env, path::Path, process::ExitCode};

use chess_config::{DeviceConfig, TomlConfig, repo_config_path};
use chess_engine::{
    chess::Game,
    matches::{self, Mode, Options, gauntlet::Gauntlet},
    model_evaluator::ModelEvaluator,
    self_play,
    settings::{EngineConfig, SearchSettings},
};

const USAGE: &str = "usage: chess-engine [--cuda] <command>
  search MODEL_DIR VISITS [MOVE ...]
  self-play [--config PATH] [--set KEY=VALUE]...
  eval-model <gainer|non-regression|data-refresh|fixed> CANDIDATE_DIR [--matched-speed] [--config PATH] [--set KEY=VALUE]...
  eval-search <gainer|non-regression|fixed> [--config PATH] [--set candidate.KEY=VALUE] [--set KEY=VALUE]...
  eval-model gauntlet PLAN.toml [--matched-speed] [--config PATH] [--set KEY=VALUE]...
  eval-search gauntlet PLAN.toml [--config PATH] [--set KEY=VALUE]...";

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args().skip(1);
    let first = args.next().ok_or(USAGE)?;
    let (device, command) = if first == "--cuda" {
        (DeviceConfig::Cuda, args.next().ok_or(USAGE)?)
    } else {
        (DeviceConfig::Cpu, first)
    };
    if matches!(command.as_str(), "eval-model" | "eval-search") && device == DeviceConfig::Cpu {
        let settings = EngineConfig::from_repo_file("engine.toml")?.search;
        let mode = match args.next().as_deref() {
            Some("gauntlet") => {
                let path = args
                    .next()
                    .filter(|arg| !arg.starts_with("--"))
                    .ok_or(USAGE)?;
                if command == "eval-search" {
                    let plan = Gauntlet::search(&path, settings)?;
                    let options = Options::load(&repo_config_path("eval-model.toml"), args)?;
                    return plan.run(options, settings, false);
                }
                let plan = Gauntlet::models(&path)?;
                let (options, matched_speed) = eval_options(args)?;
                return plan.run(options, settings, matched_speed);
            }
            Some("gainer") => Mode::Gainer,
            Some("non-regression") => Mode::NonRegression,
            Some("data-refresh") if command == "eval-model" => Mode::DataRefresh,
            Some("fixed") => Mode::Fixed,
            _ => return Err(USAGE.into()),
        };
        if command == "eval-search" {
            let (options, candidate_settings) = search_options(args)?;
            let model = ModelEvaluator::load(&options.baseline_dir, options.device)?;
            println!(
                "shared checkpoint={} device={}",
                options.baseline_dir.display(),
                options.device
            );
            return Ok(matches::run(
                options,
                mode,
                false,
                [&model, &model],
                [settings, candidate_settings],
            )?);
        }
        let candidate_dir = args
            .next()
            .filter(|arg| !arg.starts_with("--"))
            .ok_or(USAGE)?;
        let (options, matched_speed) = eval_options(args)?;
        let baseline = ModelEvaluator::load(&options.baseline_dir, options.device)?;
        let candidate = ModelEvaluator::load(Path::new(&candidate_dir), options.device)?;
        println!(
            "baseline={} candidate={} device={}",
            options.baseline_dir.display(),
            candidate_dir,
            options.device
        );
        return Ok(matches::run(
            options,
            mode,
            matched_speed,
            [&baseline, &candidate],
            [settings; 2],
        )?);
    }
    if command == "self-play" && device == DeviceConfig::Cpu {
        let config = self_play::Config::load("config/datagen.toml", args)?;
        let model = ModelEvaluator::load(&config.model, config.device)?;
        for source in self_play::generate(&config, &model)? {
            println!("{}", source.display());
        }
        return Ok(());
    }
    match command.as_str() {
        "search" => {
            let model = args.next().ok_or(USAGE)?;
            let visits = args.next().ok_or(USAGE)?.parse()?;
            let mut game = Game::default();
            for name in args {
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
            let model = ModelEvaluator::load(Path::new(&model), device)?;
            let mut moves = model.search(
                &game,
                visits,
                &EngineConfig::from_repo_file("engine.toml")?.search,
            )?;
            moves.sort_by_key(|entry| std::cmp::Reverse(entry.visits));
            for entry in moves {
                println!("{} {}", entry.mv, entry.visits);
            }
        }
        _ => return Err(USAGE.into()),
    }
    Ok(())
}

fn eval_options(
    mut args: impl Iterator<Item = String>,
) -> Result<(Options, bool), Box<dyn std::error::Error>> {
    let mut matched_speed = false;
    let mut config_args = Vec::new();
    while let Some(arg) = args.next() {
        if arg == "--matched-speed" {
            if matched_speed {
                return Err("--matched-speed specified twice".into());
            }
            matched_speed = true;
        } else {
            let takes_value = matches!(arg.as_str(), "--config" | "--set");
            config_args.push(arg);
            if takes_value {
                config_args.push(args.next().ok_or("missing config argument value")?);
            }
        }
    }
    Ok((
        Options::load(
            &repo_config_path("eval-model.toml"),
            config_args.into_iter(),
        )?,
        matched_speed,
    ))
}

fn search_options(
    mut args: impl Iterator<Item = String>,
) -> Result<(Options, SearchSettings), Box<dyn std::error::Error>> {
    let mut match_args = Vec::new();
    let mut candidate_args = Vec::new();
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--set" => {
                let entry = args.next().ok_or("--set needs KEY=VALUE")?;
                if let Some(setting) = entry.strip_prefix("candidate.") {
                    candidate_args.extend([flag, format!("search.{setting}")]);
                } else {
                    match_args.extend([flag, entry]);
                }
            }
            "--config" => match_args.extend([flag, args.next().ok_or("--config needs a path")?]),
            _ => return Err(format!("unexpected argument {flag}").into()),
        }
    }
    Ok((
        Options::load(&repo_config_path("eval-model.toml"), match_args.into_iter())?,
        EngineConfig::load(&repo_config_path("engine.toml"), candidate_args.into_iter())?.search,
    ))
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
    fn search_overrides_apply_only_to_the_candidate() -> Result<(), Box<dyn std::error::Error>> {
        let baseline = EngineConfig::from_repo_file("engine.toml")?.search;
        let (_, candidate) = search_options(
            ["--set", "max_pairs=2", "--set", "candidate.exploration=2.5"]
                .into_iter()
                .map(String::from),
        )?;
        assert_eq!(candidate.exploration, 2.5);
        assert_eq!(candidate.reuse_subtree, baseline.reuse_subtree);
        for entry in ["baseline.exploration=2.5", "candidate.exploration=-1"] {
            assert!(search_options(["--set", entry].into_iter().map(String::from)).is_err());
        }
        for entry in ["candidate.exploration=2.5", "baseline.exploration=2.5"] {
            assert!(eval_options(["--set", entry].into_iter().map(String::from)).is_err());
        }
        Ok(())
    }

    #[test]
    fn matched_speed_flag_works_alongside_config_overrides() {
        let config_args = [
            "--config",
            concat!(env!("CARGO_MANIFEST_DIR"), "/../../config/eval-model.toml"),
        ];
        for args in [
            vec!["--matched-speed", "--set", "baseline_visits_per_move=123"],
            vec!["--set", "baseline_visits_per_move=123", "--matched-speed"],
        ] {
            let (_, matched_speed) =
                eval_options(config_args.into_iter().chain(args).map(String::from)).unwrap();
            assert!(matched_speed);
        }
        assert!(
            !eval_options(config_args.into_iter().map(String::from))
                .unwrap()
                .1
        );
        assert!(
            eval_options(
                ["--matched-speed", "--matched-speed"]
                    .into_iter()
                    .map(String::from)
            )
            .is_err()
        );
        assert!(eval_options(["--set", "--matched-speed"].into_iter().map(String::from)).is_err());
    }
}
