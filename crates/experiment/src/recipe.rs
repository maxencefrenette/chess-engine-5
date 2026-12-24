use std::{fs, path::Path};

use chess_config::{Compare, Effects};
use chess_network::InferenceConfig;
use chess_trainer::Recipe;
use serde::{Deserialize, Serialize};
use toml::{Table, Value};

use crate::Result;

#[derive(Serialize, Deserialize, PartialEq, Eq, Clone, Copy)]
#[serde(rename_all = "snake_case")]
pub enum ExperimentKind {
    Improvement,
    Ablation,
    DataRefresh,
}

// Merge partial tables, replacing a tagged enum when the variant changes.
pub fn merge(base: &mut Table, patch: Table) -> Result<()> {
    for (key, value) in patch {
        let dst = base
            .get_mut(&key)
            .ok_or_else(|| format!("unknown treatment field {key}"))?;
        match (dst, value) {
            (Value::Table(table), Value::Table(fields))
                if !fields.contains_key("mode") || fields.get("mode") == table.get("mode") =>
            {
                merge(table, fields)?
            }
            (dst, value) => *dst = value,
        }
    }
    Ok(())
}

pub fn apply(base: &Recipe, patch: Table) -> Result<(Recipe, Effects)> {
    if let Some(training) = patch.get("training")
        && (training.get("num_positions").is_some()
            || training
                .get("sources")
                .and_then(Value::as_table)
                .is_some_and(|s| s.values().any(|v| v.get("dataset").is_some())))
    {
        return Err("the runner chooses datasets and num_positions".into());
    }
    let empty = patch.is_empty();
    let mut recipe = Table::try_from(base)?;
    merge(&mut recipe, patch)?;
    if let Some(sources) = recipe["training"]
        .get_mut("sources")
        .and_then(Value::as_table_mut)
    {
        sources.retain(|_, s| s.get("proportion").and_then(Value::as_float) != Some(0.));
    }
    let treatment: Recipe = recipe.try_into()?;
    treatment.training.validate_sources()?;
    let mut effects = base.model.effects(&treatment.model);
    effects.include(base.training.effects(&treatment.training));
    effects.include(base.inference.effects(&treatment.inference));
    if effects == Effects::default() && !empty {
        return Err("treatment is identical to the baseline".into());
    }
    Ok((treatment, effects))
}

/// Inference-only treatments share the incumbent's exact weights.
pub fn copy_with_inference(
    baseline: &Path,
    destination: &Path,
    inference: InferenceConfig,
) -> Result<()> {
    let mut config: Table = toml::from_str(&fs::read_to_string(baseline.join("config.toml"))?)?;
    config.insert("inference".into(), Value::try_from(inference)?);
    fs::create_dir(destination)?;
    fs::copy(
        baseline.join("weights.safetensors"),
        destination.join("weights.safetensors"),
    )?;
    fs::write(
        destination.join("config.toml"),
        toml::to_string_pretty(&config)?,
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use chess_config::TomlConfig;

    #[test]
    fn ownership_determines_behavior_and_combines_speed_effects() -> Result<()> {
        let base = Recipe::from_repo_file("model.toml")?;
        let effects =
            |patch: &str| -> Result<Effects> { Ok(apply(&base, toml::from_str(patch)?)?.1) };
        assert_eq!(
            effects("training.optimizer.learning_rate=0.000123")?,
            Effects {
                training: true,
                ..Effects::default()
            }
        );
        assert_eq!(
            effects("inference.precision='f32'")?,
            Effects {
                inference: true,
                inference_speed: true,
                ..Effects::default()
            }
        );
        let both = Effects {
            changes_loss: false,
            training: true,
            inference: true,
            training_speed: true,
            inference_speed: true,
        };
        assert_eq!(effects("model.value.hidden=31")?, both);
        assert_eq!(effects("model.smolgen.mode='disabled'")?, both);
        assert_eq!(
            effects("training.batch_size=192\ninference.precision='f32'")?,
            both
        );
        for invalid in [
            "seed=9",
            "output_dir='other'",
            "model.inference_precision='f32'",
            "training.optimizer.typo=1",
            "training.seed=9",
            "training.device='cpu'",
        ] {
            assert!(effects(invalid).is_err(), "{invalid}");
        }
        Ok(())
    }

    #[test]
    fn inference_only_keeps_incumbent_weights() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let destination = temp.path().join("treatment");
        let incumbent =
            chess_engine::matches::Options::from_repo_file("eval-model.toml")?.baseline_dir;
        let base = Recipe::from_file(
            incumbent
                .join("config.toml")
                .to_str()
                .ok_or("invalid path")?,
        )?;
        let (candidate, _) = apply(&base, toml::from_str("inference.precision='f32'")?)?;
        copy_with_inference(&incumbent, &destination, candidate.inference)?;
        assert!(
            fs::read(incumbent.join("weights.safetensors"))?
                == fs::read(destination.join("weights.safetensors"))?
        );
        chess_engine::model_evaluator::ModelEvaluator::load(
            &destination,
            chess_config::DeviceConfig::Cpu,
        )?;
        Ok(())
    }
}
