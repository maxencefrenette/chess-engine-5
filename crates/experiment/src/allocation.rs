use crate::Result;
use chess_config::Sources;
use chess_engine::self_play;
use chess_trainer::Recipe;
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
    recipe.training.num_positions = ((3600. / cost).round() as usize).try_into()?;
    recipe.training.validate_sources()
}

#[cfg(test)]
mod tests {
    use super::*;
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
