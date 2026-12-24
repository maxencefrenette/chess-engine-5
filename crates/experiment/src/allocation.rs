use crate::Result;
use chess_config::Sources;
use chess_config::{OutputArgs, RunArgs};
use chess_engine::self_play;
use chess_trainer::{Recipe, TrainingResult};
use std::{
    fs,
    path::{Path, PathBuf},
};

pub fn generation_sources(
    config: &self_play::Config,
    recipe: &Recipe,
) -> Result<Sources<self_play::Source>> {
    // Split the same game count so both arms use the same opening and RNG streams.
    let total = config
        .sources
        .values()
        .try_fold(0usize, |n, s| n.checked_add(s.total_games.get()))
        .ok_or("game count overflow")?;
    let mut cumulative = 0.;
    let mut assigned = 0;
    recipe
        .training
        .sources
        .iter()
        .map(|(name, s)| {
            cumulative += s.proportion;
            let end = (total as f64 * cumulative).round() as usize;
            let games = end - assigned;
            if games < 2 {
                return Err("each generated source needs at least two games".into());
            }
            assigned = end;
            Ok((
                name.clone(),
                self_play::Source {
                    visits_per_move: config.sources[name].visits_per_move,
                    total_games: games.try_into()?,
                },
            ))
        })
        .collect()
}

#[derive(serde::Deserialize)]
struct Manifest {
    generation_seconds: f64,
    positions: usize,
}

fn manifest(dir: &Path) -> Result<Manifest> {
    let path = dir.join("manifest.json");
    let data = fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(serde_json::from_slice(&data)?)
}

pub fn attach(recipe: &mut Recipe, mut datasets: Sources<PathBuf>) -> Result<()> {
    if datasets.len() != recipe.training.sources.len() {
        return Err("unexpected dataset count".into());
    }
    for (name, source) in &mut recipe.training.sources {
        source.dataset = datasets
            .swap_remove(name)
            .ok_or_else(|| format!("missing generated source {name}"))?;
    }
    Ok(())
}

const BUDGET: f64 = 3600.;

pub fn in_budget(seconds: f64) -> bool {
    (seconds - BUDGET).abs() <= BUDGET * 0.05
}

/// The archived first attempt is also the retry marker across resumes and shared controls.
pub fn train(
    dir: &Path,
    recipe: &mut Recipe,
    run: RunArgs,
    mut train: impl FnMut(&Recipe, &OutputArgs) -> Result<TrainingResult>,
) -> Result<TrainingResult> {
    const SUMMARY: &str = "training-result.toml";
    let missed = dir.with_extension("budget-miss");
    let read = |path: &Path| -> Result<TrainingResult> {
        Ok(toml::from_str(&fs::read_to_string(path.join(SUMMARY))?)?)
    };
    loop {
        let retry = missed.try_exists()?;
        if retry {
            let first = read(&missed)?;
            // Preserve epochs and source proportions. Include generation and timed overhead.
            let positions = first.train_positions as f64 * BUDGET / first.budget_seconds;
            recipe.training.num_positions = (positions.round() as usize).try_into()?;
            recipe.training.validate_sources()?;
        }
        let result = if dir.try_exists()? {
            read(dir)?
        } else {
            println!(
                "Training {} on {} positions",
                dir.display(),
                recipe.training.num_positions
            );
            crate::checkpoint(dir, |output_dir| {
                let output = OutputArgs { run, output_dir };
                let result = train(recipe, &output)?;
                fs::write(output.output_dir.join(SUMMARY), toml::to_string(&result)?)?;
                Ok(result)
            })?
        };
        if retry || in_budget(result.budget_seconds) {
            return Ok(result);
        }
        eprintln!(
            "Budget miss ({:.1}s). Refitting once with seed {}.",
            result.budget_seconds, run.seed
        );
        fs::rename(dir, &missed)?;
    }
}

pub fn fit(recipe: &mut Recipe, seconds_per_example: f64) -> Result<()> {
    let mut cost = 0.;
    for source in recipe.training.sources.values() {
        let data = manifest(&source.dataset)?;
        if data.positions == 0 || data.generation_seconds <= 0. {
            return Err(format!(
                "invalid generation manifest for {}",
                source.dataset.display()
            )
            .into());
        }
        cost += source.proportion
            * (data.generation_seconds / data.positions as f64
                + seconds_per_example * source.epochs);
    }
    recipe.training.num_positions = ((BUDGET / cost).round() as usize).try_into()?;
    recipe.training.validate_sources()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn budget_retry_keeps_seed_and_is_cached_even_if_it_misses_again() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let run = RunArgs {
            seed: 7,
            device: chess_config::DeviceConfig::Cpu,
        };
        for (spent, requested, second) in [(4000., 900, 3600.), (3000., 1200, 3900.)] {
            let mut recipe: Recipe = toml::from_str(&crate::test_snapshot("")?.model)?;
            let dir = tmp.path().join(requested.to_string());
            let mut calls = vec![];
            for _ in 0..2 {
                recipe.training.num_positions = 990.try_into()?;
                let result = train(&dir, &mut recipe, run, |recipe, output| {
                    calls.push((output.run.seed, recipe.training.num_positions.get()));
                    fs::create_dir(&output.output_dir)?;
                    Ok(TrainingResult {
                        train_positions: 1000,
                        positions_seen: 20000,
                        optimizer_steps: 100,
                        generation_seconds: 1000.,
                        training_seconds: 2000.,
                        budget_seconds: if calls.len() == 1 { spent } else { second },
                        test_policy_loss: 2.,
                        test_wdl_loss: 1.,
                        test_loss: 3.,
                    })
                })?;
                assert_eq!(result.budget_seconds, second);
                assert_eq!(calls, [(7, 990), (7, requested)]);
            }
        }
        Ok(())
    }

    #[test]
    fn fit_accounts_for_generation_once_and_training_each_epoch() -> Result<()> {
        let base: Recipe = toml::from_str(&crate::test_snapshot("")?.model)?;
        let (mut recipe, _) = crate::recipe::apply(
            &base,
            toml::from_str(
                "[training.sources.shallow]\nproportion=0.75\nepochs=2.0\n[training.sources.deep]\nproportion=0.25\nepochs=4.0",
            )?,
        )?;
        let tmp = tempfile::tempdir()?;
        let mut dirs = Sources::new();
        for (name, seconds) in [("deep", 20), ("shallow", 10)] {
            let dir = tmp.path().join(name);
            fs::create_dir(&dir)?;
            fs::write(
                dir.join("manifest.json"),
                format!(r#"{{"positions":1000,"generation_seconds":{seconds}}}"#),
            )?;
            dirs.insert(name.into(), dir);
        }
        attach(&mut recipe, dirs)?;
        assert_eq!(
            recipe.training.sources["shallow"].dataset,
            tmp.path().join("shallow")
        );
        fit(&mut recipe, 0.005)?;
        assert_eq!(recipe.training.num_positions.get(), 144000);
        Ok(())
    }
}
