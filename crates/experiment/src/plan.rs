use crate::{
    Result, allocation,
    recipe::{self, ExperimentKind},
};
use chess_config::Effects;
use chess_engine::{
    matches::Options,
    self_play,
    settings::{EngineConfig, SearchSettings},
};
use chess_trainer::Recipe;
use serde::{Deserialize, Serialize};
use std::{fs, path::Path};
use toml::Table;

#[derive(Serialize, Deserialize, PartialEq)]
pub struct Snapshot {
    pub plan: String,
    pub model: String,
    pub datagen: String,
    pub engine: String,
    pub eval: String,
}

impl Snapshot {
    pub fn read(root: &Path, folder: &Path) -> Result<Self> {
        Ok(Self {
            plan: fs::read_to_string(folder.join("experiment.toml"))?,
            model: fs::read_to_string(root.join("model.toml"))?,
            datagen: fs::read_to_string(root.join("datagen.toml"))?,
            engine: fs::read_to_string(root.join("engine.toml"))?,
            eval: fs::read_to_string(root.join("eval-model.toml"))?,
        })
    }
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Plan {
    Improvement { treatment: Table },
    Ablation { treatment: Table },
    DataRefresh {},
}

pub struct Experiment {
    pub kind: ExperimentKind,
    pub control: Recipe,
    pub candidate: Recipe,
    pub effects: Effects,
    pub eval: Options,
    pub search: [SearchSettings; 2],
    pub datagen: [self_play::Config; 2],
    pub fresh: bool,
    pub mix_changed: bool,
    pub search_changed: bool,
}

fn patch<T: Serialize + serde::de::DeserializeOwned>(base: &T, change: toml::Value) -> Result<T> {
    let mut fields = Table::try_from(base)?;
    let old = fields.clone();
    recipe::merge(&mut fields, change.try_into()?)?;
    let updated: T = fields.try_into()?;
    if Table::try_from(&updated)? == old {
        return Err("treatment is identical to the baseline".into());
    }
    Ok(updated)
}

impl Experiment {
    pub fn resolve(snapshot: &Snapshot) -> Result<Self> {
        let (kind, fields) = match toml::from_str(&snapshot.plan)? {
            Plan::Improvement { treatment } => (ExperimentKind::Improvement, treatment),
            Plan::Ablation { treatment } => (ExperimentKind::Ablation, treatment),
            Plan::DataRefresh {} => (ExperimentKind::DataRefresh, Table::new()),
        };
        Self::from_fields(snapshot, kind, fields)
    }

    pub fn from_fields(
        snapshot: &Snapshot,
        kind: ExperimentKind,
        mut fields: Table,
    ) -> Result<Self> {
        let control: Recipe = toml::from_str(&snapshot.model)?;
        control.training.validate_sources()?;
        let eval: Options = toml::from_str(&snapshot.eval)?;
        let search = toml::from_str::<EngineConfig>(&snapshot.engine)?.search;
        let datagen: self_play::Config = toml::from_str(&snapshot.datagen)?;
        let candidate_search = fields
            .remove("search")
            .map(|v| patch(&search, v))
            .transpose()?;
        let generation = fields.remove("datagen");
        let fresh = generation.is_some() || kind == ExperimentKind::DataRefresh;
        let mut candidate_datagen = if let Some(change) = generation {
            if change.get("model").is_some()
                || change
                    .get("sources")
                    .and_then(toml::Value::as_table)
                    .is_some_and(|s| s.values().any(|v| v.get("total_games").is_some()))
            {
                return Err("the teacher and game count are fixed for paired generation".into());
            }
            patch(&datagen, change)?
        } else {
            datagen.clone()
        };
        let (candidate, mut effects) = recipe::apply(&control, fields)?;
        let sources = &control.training.sources;
        let updated = &candidate.training.sources;
        let mix_changed =
            sources != updated || control.training.epochs != candidate.training.epochs;
        if datagen.sources.len() != sources.len()
            || sources
                .keys()
                .any(|name| !datagen.sources.contains_key(name))
        {
            return Err("model and datagen source names must match".into());
        }
        if updated.len() != sources.len()
            || updated
                .iter()
                .any(|(name, src)| src.proportion != sources[name].proportion)
        {
            candidate_datagen.sources =
                allocation::generation_sources(&candidate_datagen, &candidate)?;
        }
        effects.training |= fresh || mix_changed;
        if !effects.training && !effects.inference && candidate_search.is_none() {
            return Err("treatment is identical to the baseline".into());
        }
        Ok(Self {
            kind,
            control,
            candidate,
            effects,
            eval,
            search_changed: candidate_search.is_some(),
            search: [search, candidate_search.unwrap_or(search)],
            datagen: [datagen, candidate_datagen],
            fresh,
            mix_changed,
        })
    }

    pub fn search_only(&self) -> bool {
        !self.effects.training && !self.effects.inference
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_snapshot;

    fn resolve(treatment: &str) -> Result<Experiment> {
        Experiment::resolve(&test_snapshot(&format!("kind='improvement'\n{treatment}"))?)
    }

    #[test]
    fn choose_opponents_from_the_intervention() -> Result<()> {
        let search = resolve("treatment.search.exploration=1.91")?;
        assert!(search.search_only() && !search.fresh);
        assert_eq!(search.search[1].exploration, 1.91);
        let training = resolve("treatment.training.value_loss_weight=0.74")?;
        assert!(training.effects.training && !training.fresh && !training.effects.inference);
        let combined = resolve(
            "treatment.datagen.search.exploration=1.92\ntreatment.search.exploration=1.91\ntreatment.model.width=96",
        )?;
        assert!(
            combined.fresh
                && combined.effects.training
                && combined.effects.inference
                && combined.search_changed
        );
        assert_eq!(combined.datagen[0].model, combined.datagen[1].model);
        let refresh = Experiment::resolve(&test_snapshot("kind='data_refresh'")?)?;
        assert!(refresh.fresh && refresh.kind == ExperimentKind::DataRefresh);
        assert!(
            Experiment::resolve(&test_snapshot(
                "kind='data_refresh'\ntreatment.model.layers=1"
            )?)
            .is_err()
        );
        for invalid in [
            "[treatment]",
            "treatment.datagen.model='other'",
            "treatment.training.num_positions=1",
            "treatment.search.unknown=1",
        ] {
            assert!(resolve(invalid).is_err(), "{invalid}");
        }
        Ok(())
    }

    #[test]
    fn match_sources_by_name_and_keep_the_game_total() -> Result<()> {
        let resolve = |treatment: &str| {
            Experiment::resolve(&crate::two_source_snapshot(&format!(
                "kind='improvement'\n{treatment}"
            ))?)
        };
        let epochs = resolve("treatment.training.epochs=2.5")?;
        assert!(!epochs.fresh && epochs.mix_changed);
        assert!(resolve("treatment.training.sources.shallow.epochs=2.5").is_err());
        let mix = resolve(
            "treatment.training.sources.shallow.proportion=0.0\ntreatment.training.sources.deep.proportion=1.0",
        )?;
        assert!(!mix.fresh && mix.mix_changed);
        assert_eq!(
            mix.candidate.training.sources["deep"].dataset,
            mix.control.training.sources["deep"].dataset
        );
        assert_eq!(
            mix.datagen[1].sources["deep"].total_games.get(),
            mix.datagen[0]
                .sources
                .values()
                .map(|s| s.total_games.get())
                .sum::<usize>()
        );
        let change = resolve("treatment.datagen.sources.shallow.visits_per_move=800")?;
        assert!(change.fresh && !change.mix_changed);
        assert_eq!(
            change.datagen[1].sources["shallow"].visits_per_move.get(),
            800
        );
        assert_eq!(change.datagen[1].sources.len(), 2);
        assert!(resolve("treatment.training.evaluation_source='missing'").is_err());
        assert!(resolve("treatment.training.sources.shallow.visits_per_move=123").is_err());
        Ok(())
    }
}
