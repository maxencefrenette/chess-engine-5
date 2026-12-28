use crate::{Experiment, Recipe, Result, Results, Snapshot, atomic};
use chess_config::DeviceConfig;
use chess_engine::model_evaluator::ModelEvaluator;
use std::{fs, path::Path};

pub fn apply(
    root: &Path,
    folder: &Path,
    snapshot: &Snapshot,
    results: &Results,
    mut plan: Experiment,
) -> Result<()> {
    if !results.passed() {
        return Err("all required matches must pass before promotion".into());
    }
    if &Snapshot::read(root, folder)? != snapshot {
        return Err("baseline settings changed since this experiment started".into());
    }
    let mut updates = Vec::new();
    if plan.search_changed {
        updates.push(("engine.toml", toml::to_string_pretty(&plan.engine[1])?));
    }
    if !plan.search_only() {
        let candidate = results.artifacts.join("treatment");
        ModelEvaluator::load(&candidate, DeviceConfig::Cpu)?;
        // Deploy the winner. Its successor establishes the data budget for the next generation.
        let recipe_dir = if results.scaled() {
            results.artifacts.join("successor")
        } else {
            candidate.clone()
        };
        let recipe: Recipe = toml::from_str(&fs::read_to_string(recipe_dir.join("config.toml"))?)?;
        recipe.training.validate_sources()?;
        plan.datagen[1].model = candidate.clone();
        let old = toml::Value::try_from(&plan.eval.baseline_dir)?.to_string();
        let new = toml::Value::try_from(&candidate)?.to_string();
        let eval = snapshot.eval.replacen(&old, &new, 1);
        if toml::from_str::<chess_engine::matches::Options>(&eval)?.baseline_dir != candidate {
            return Err("could not update baseline_dir".into());
        }
        updates.push(("model.toml", toml::to_string_pretty(&recipe)?));
        updates.push(("datagen.toml", toml::to_string_pretty(&plan.datagen[1])?));
        updates.push(("eval-model.toml", eval));
    }
    for (name, text) in updates {
        atomic(&root.join(name), text)?;
    }
    println!("Promoted {}", folder.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Benchmarks, MatchResult, Timing, recipe, test_snapshot};
    use chess_config::RunArgs;

    fn pass() -> Result<MatchResult> {
        Ok(toml::from_str(
            "verdict='passed'\npairs=1\nwdl=[2,0,0]\ncounts=[0,0,0,0,1]\ncandidate_visits=[600,1000]",
        )?)
    }

    #[test]
    fn timed_promotion_changes_only_engine_settings() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        let snapshot = test_snapshot(
            "kind='improvement'\nclock={initial_ms=3000,increment_ms=30}\ntreatment.uci.batch_size=17",
        )?;
        for (name, text) in [
            ("model", &snapshot.model),
            ("datagen", &snapshot.datagen),
            ("engine", &snapshot.engine),
            ("eval-model", &snapshot.eval),
            ("experiment", &snapshot.plan),
        ] {
            fs::write(dir.join(format!("{name}.toml")), text)?;
        }
        let plan = Experiment::resolve(&snapshot)?;
        let expected = toml::Table::try_from(plan.engine[1])?;
        let mut results = Results::new(
            RunArgs {
                seed: 17,
                device: DeviceConfig::Cuda,
            },
            dir.to_owned(),
            &plan,
        );
        results.comparison = Some(toml::from_str(
            "verdict='passed'\npairs=1\nwdl=[2,0,0]\ncounts=[0,0,0,0,1]",
        )?);
        apply(dir, dir, &snapshot, &results, plan)?;
        let next = Snapshot::read(dir, dir)?;
        assert_eq!(next.model, snapshot.model);
        assert_eq!(next.eval, snapshot.eval);
        assert_eq!(next.datagen, snapshot.datagen);
        let deployed: chess_engine::settings::EngineConfig = toml::from_str(&next.engine)?;
        assert_eq!(toml::Table::try_from(deployed)?, expected);
        Ok(())
    }

    #[test]
    fn promotion_requires_successor_and_keeps_winning_checkpoint() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        let snapshot = test_snapshot("kind='ablation'\ntreatment.inference.precision='f32'")?;
        for (name, text) in [
            ("model", &snapshot.model),
            ("datagen", &snapshot.datagen),
            ("engine", &snapshot.engine),
            ("eval-model", &snapshot.eval),
            ("experiment", &snapshot.plan),
        ] {
            fs::write(dir.join(format!("{name}.toml")), text)?;
        }
        let make = || Experiment::resolve(&snapshot);
        let plan = make()?;
        let candidate = dir.join("treatment");
        recipe::copy_with_inference(
            &plan.eval.baseline_dir,
            &candidate,
            plan.candidate.inference,
        )?;
        let mut results = Results::new(
            RunArgs {
                seed: 37,
                device: DeviceConfig::Cpu,
            },
            dir.to_owned(),
            &plan,
        );
        let timing = || Timing {
            control_seconds: 1.,
            treatment_seconds: 1.5,
            ratio: 1.5,
            ci95: [1.4, 1.6],
        };
        results.benchmark = Some(Benchmarks {
            training: timing(),
            inference: timing(),
        });
        results.comparison = Some(pass()?);
        assert!(!results.completed() && !results.passed());
        assert!(apply(dir, dir, &snapshot, &results, make()?).is_err());
        let mut successor = plan.candidate;
        successor.training.num_positions = 12345.try_into()?;
        fs::create_dir(dir.join("successor"))?;
        fs::write(
            dir.join("successor/config.toml"),
            toml::to_string(&successor)?,
        )?;
        results.successor_check = Some(pass()?);
        apply(dir, dir, &snapshot, &results, make()?)?;
        let next = Snapshot::read(dir, dir)?;
        let model: Recipe = toml::from_str(&next.model)?;
        assert_eq!(model.training.num_positions.get(), 12345);
        assert_eq!(
            toml::from_str::<chess_engine::matches::Options>(&next.eval)?.baseline_dir,
            candidate
        );
        assert_eq!(
            toml::from_str::<chess_engine::self_play::Config>(&next.datagen)?.model,
            candidate
        );
        assert_eq!(next.engine, snapshot.engine);
        assert!(apply(dir, dir, &snapshot, &results, make()?).is_err());
        Ok(())
    }
}
