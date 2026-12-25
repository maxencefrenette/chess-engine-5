use crate::{
    Action, Experiment, ExperimentKind, Frozen, Mode, Result, Results, Snapshot, TrainingResult,
    atomic, compare, config_root, execute, lock, promote,
};
use chess_config::{Compare, RunArgs, Sources};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    num::NonZeroU64,
    path::{Path, PathBuf},
};
use toml::{Table, Value};

mod chart;

#[derive(Serialize, Deserialize, PartialEq, Copy, Clone)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
enum Screening {
    Loss {
        #[serde(default)]
        require_gain: bool,
    },
    Gauntlet {
        pairs: NonZeroU64,
        #[serde(default)]
        require_gain: bool,
    },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Spec {
    kind: ExperimentKind,
    screening: Screening,
    treatment: Option<Table>,
    variants: Sources<Table>,
}

pub fn is_sweep(text: &str) -> Result<bool> {
    let plan: Table = toml::from_str(text)?;
    Ok(plan.contains_key("variants") || plan.contains_key("screening"))
}

fn overlay(base: &mut Table, patch: &Table) {
    for (k, v) in patch {
        match (base.get_mut(k), v) {
            (Some(Value::Table(old)), Value::Table(new))
                if !new.contains_key("mode") || new.get("mode") == old.get("mode") =>
            {
                overlay(old, new)
            }
            _ => {
                base.insert(k.clone(), v.clone());
            }
        }
    }
}

impl Spec {
    fn check_extension(&self, old: &Self) -> Result<()> {
        if self.kind != old.kind
            || self.screening != old.screening
            || self.treatment != old.treatment
            || !self
                .variants
                .iter()
                .take(old.variants.len())
                .eq(old.variants.iter())
        {
            return Err("only append new variants to a started sweep".into());
        }
        Ok(())
    }

    fn resolve(&self, snapshot: &Snapshot) -> Result<Sources<Experiment>> {
        if self.kind == ExperimentKind::DataRefresh || self.variants.len() < 2 {
            return Err(
                "a sweep needs at least two explicit improvement or ablation variants".into(),
            );
        }
        let mut plans = Sources::new();
        for (name, patch) in &self.variants {
            if name.is_empty()
                || !name
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
                || matches!(name.as_str(), "." | "..")
            {
                return Err(format!("invalid variant name {name:?}").into());
            }
            let mut fields = self.treatment.clone().unwrap_or_default();
            overlay(&mut fields, patch);
            let plan = Experiment::from_fields(snapshot, self.kind, fields)
                .map_err(|e| format!("variant {name}: {e}"))?;
            self.validate(&plan, plans.values().next())
                .map_err(|e| format!("variant {name}: {e}"))?;
            plans.insert(name.clone(), plan);
        }
        Ok(plans)
    }

    fn validate(&self, plan: &Experiment, first: Option<&Experiment>) -> Result<()> {
        if let Some(other) = first
            && (plan.effects.training, plan.fresh) != (other.effects.training, other.fresh)
        {
            return Err("all variants must share one screening control".into());
        }
        let Screening::Loss { require_gain } = self.screening else {
            return Ok(());
        };
        if !plan.effects.training
            || plan.search_changed
            || plan
                .candidate
                .inference
                .effects(&plan.control.inference)
                .inference
        {
            return Err("use a gauntlet for changes invisible to held-out loss".into());
        }
        let reference = if require_gain { None } else { first };
        let compare = reference.map_or(&plan.control, |other| &other.candidate);
        let a = &plan.candidate.training;
        let b = &compare.training;
        let different_pool = plan.fresh
            && match reference {
                Some(other) => {
                    toml::to_string(&plan.datagen[1])? != toml::to_string(&other.datagen[1])?
                }
                None => require_gain,
            };
        if (require_gain || first.is_some())
            && (different_pool
                || a.evaluation_source != b.evaluation_source
                || a.sources[&a.evaluation_source].dataset
                    != b.sources[&b.evaluation_source].dataset
                || a.effects(b).changes_loss
                || plan.candidate.model.effects(&compare.model).changes_loss)
        {
            return Err(
                "held-out data, targets or loss definitions differ, use gauntlet screening".into(),
            );
        }
        Ok(())
    }
}

#[derive(Serialize)]
struct Summary {
    git_revision: String,
    screening_seed: u64,
    kind: ExperimentKind,
    screening: Screening,
    control: Option<TrainingResult>,
    variants: Sources<Results>,
    selected: Option<String>,
    confirmation: Option<Results>,
}

impl Summary {
    fn save(&self, folder: &Path) -> Result<()> {
        atomic(&folder.join("results.toml"), toml::to_string_pretty(self)?)
    }

    fn leaderboard(&self, loss_stddev: f64) -> String {
        use std::fmt::Write;
        let mut rows: Vec<_> = self.variants.iter().collect();
        let score = |arm: &Results| {
            let value = match self.screening {
                Screening::Loss { .. } => arm.treatment.as_ref().map(|t| -t.test_loss),
                Screening::Gauntlet { .. } => arm.comparison.as_ref().and_then(|m| m.nelo),
            };
            value
                .filter(|_| arm.failure.is_none())
                .unwrap_or(f64::NEG_INFINITY)
        };
        rows.sort_by(|a, b| score(b.1).total_cmp(&score(a.1)));
        let mut out =
            String::from("Variant | Loss (95% margin) | nElo (95% match CI) | Budget | Eligible\n");
        for (name, arm) in rows {
            if let Some(reason) = &arm.failure {
                writeln!(out, "{name} | Failed: {reason}").unwrap();
                continue;
            }
            let (loss, budget) = arm
                .treatment
                .as_ref()
                .map_or(("-".into(), "-".into()), |t| {
                    (
                        format!("{:.6} ± {:.6}", t.test_loss, 1.96 * loss_stddev),
                        format!("{:.1}s", t.budget_seconds),
                    )
                });
            let nelo = match &arm.comparison {
                None => "-".to_owned(),
                Some(m) => match (m.nelo, m.ci95) {
                    (Some(n), Some([lo, hi])) => format!("{n:+.1} ({lo:+.1}, {hi:+.1})"),
                    (Some(n), None) => format!("{n:+.1} (CI unavailable)"),
                    _ => "unavailable".to_owned(),
                },
            };
            let eligible = if self.eligible(name).is_ok() {
                "yes"
            } else {
                "no"
            };
            writeln!(out, "{name} | {loss} | {nelo} | {budget} | {eligible}").unwrap();
        }
        out
    }

    fn eligible(&self, name: &str) -> Result<()> {
        let arm = self.variants.get(name).ok_or("unknown variant")?;
        if arm.failure.is_some() {
            return Err(format!("{name} failed screening, use resume to retry").into());
        }
        let pass = match self.screening {
            Screening::Loss { require_gain: true } => {
                arm.treatment
                    .as_ref()
                    .ok_or("missing training result")?
                    .test_loss
                    < self.control.as_ref().ok_or("missing control")?.test_loss
            }
            Screening::Gauntlet {
                require_gain: true, ..
            } => arm
                .comparison
                .as_ref()
                .and_then(|m| m.nelo)
                .is_some_and(|n| n > 0.),
            _ => true,
        };
        if !pass {
            return Err(format!("{name} did not beat the screening control").into());
        }
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
struct Selection {
    variant: String,
    seed: u64,
}

fn read_results(dir: &Path, runtime: RunArgs, plan: &Experiment) -> Result<Results> {
    let path = dir.join("results.toml");
    if !path.try_exists()? {
        return Ok(Results::new(runtime, dir.to_owned(), plan));
    }
    let results: Results = toml::from_str(&fs::read_to_string(path)?)?;
    if results.artifacts != dir
        || results.runtime.seed != runtime.seed
        || results.runtime.device != runtime.device
        || results.effects != plan.effects
        || results.kind != plan.kind
    {
        return Err(format!("inconsistent saved run in {}", dir.display()).into());
    }
    Ok(results)
}

fn screen_arm(
    dir: &Path,
    root: &Path,
    pool: PathBuf,
    screening: Screening,
    results: &mut Results,
    plan: &mut Experiment,
) -> Result<()> {
    fs::create_dir_all(dir)?;
    let (baseline, candidate, _) = results.prepare(dir, plan, root, pool)?;
    if let Screening::Gauntlet { pairs, .. } = screening {
        plan.eval.max_pairs = pairs.get();
        results.comparison = Some(compare(
            &plan.eval,
            [&baseline, &candidate],
            plan.search,
            Mode::Fixed,
            results.visit_ratio(),
            results.runtime,
        )?);
    }
    results.save(dir)
}

fn screen(
    folder: &Path,
    root: &Path,
    frozen: &Frozen,
    spec: &Spec,
    plans: &mut Sources<Experiment>,
    run: bool,
) -> Result<Summary> {
    let mut summary = Summary {
        git_revision: frozen.git_revision.clone(),
        screening_seed: frozen.runtime.seed,
        kind: spec.kind,
        screening: spec.screening,
        control: None,
        variants: Sources::new(),
        selected: None,
        confirmation: None,
    };
    let mut pools = std::collections::HashMap::new();
    for (name, plan) in plans.iter_mut() {
        let dir = root.join("variants").join(name);
        let mut results = read_results(&dir, frozen.runtime, plan)?;
        let pool = pools
            .entry(toml::to_string(&plan.datagen[1])?)
            .or_insert_with(|| dir.join("treatment-data"));
        let done = results.failure.is_none()
            && match spec.screening {
                Screening::Loss { .. } => results
                    .treatment
                    .as_ref()
                    .is_some_and(|m| crate::allocation::in_budget(m.budget_seconds)),
                Screening::Gauntlet { .. } => results.comparison.is_some(),
            };
        if !done && (run || results.failure.is_none()) {
            if !run {
                return Err(format!("{name} has not finished screening, run resume first").into());
            }
            println!("Screening {name}");
            results.failure = None;
            if let Err(error) =
                screen_arm(&dir, root, pool.clone(), spec.screening, &mut results, plan)
            {
                eprintln!("Screening failed for {name}: {error}");
                results.failure = Some(error.to_string());
                results.save(&dir)?;
            }
        }
        if let Some(control) = results.control.take() {
            summary.control = Some(control)
        }
        summary.variants.insert(name.clone(), results);
        if run && !done {
            summary.save(folder)?;
        }
    }
    if run {
        summary.save(folder)?;
        print!("{}", summary.leaderboard(plans[0].eval.loss_stddev));
        chart::render(folder, spec, &summary, &plans[0])?;
        let failures = summary
            .variants
            .values()
            .filter(|r| r.failure.is_some())
            .count();
        if failures > 0 {
            return Err(format!("{failures} variant(s) failed. Resume to retry them or confirm a successful variant.").into());
        }
        println!("Screening complete. Append variants and resume, or confirm one variant.");
    }
    Ok(summary)
}

pub fn start(folder: &Path, root: &Path, frozen: Frozen) -> Result<()> {
    let spec: Spec = toml::from_str(&frozen.snapshot.plan)?;
    let mut plans = spec.resolve(&frozen.snapshot)?;
    fs::create_dir(root)?;
    let _guard = lock(root)?;
    atomic(&root.join("snapshot.toml"), toml::to_string(&frozen)?)?;
    screen(folder, root, &frozen, &spec, &mut plans, true)?;
    Ok(())
}

pub fn existing(folder: &Path, root: &Path, mut frozen: Frozen, action: Action<'_>) -> Result<()> {
    let file = root.join("selection.toml");
    let selected = file.try_exists()?;
    let text = fs::read_to_string(folder.join("experiment.toml"))?;
    let spec: Spec = toml::from_str(&text)?;
    if text != frozen.snapshot.plan {
        if selected || !matches!(action, Action::Resume) {
            return Err("sweep changed, only resume accepts additions before confirmation".into());
        }
        spec.check_extension(&toml::from_str(&frozen.snapshot.plan)?)?;
        frozen.snapshot.plan = text;
    }
    let mut plans = spec.resolve(&frozen.snapshot)?;
    if !selected && matches!(action, Action::Resume) {
        atomic(&root.join("snapshot.toml"), toml::to_string(&frozen)?)?;
        screen(folder, root, &frozen, &spec, &mut plans, true)?;
        return Ok(());
    }
    let mut summary = screen(folder, root, &frozen, &spec, &mut plans, false)?;
    let selection: Selection = match action {
        Action::Confirm(name) => {
            if selected {
                return Err("a variant has already been selected".into());
            }
            summary.eligible(name)?;
            let mut seed = rand::random_range(0..=i64::MAX as u64);
            while seed == frozen.runtime.seed {
                seed = rand::random_range(0..=i64::MAX as u64)
            }
            let choice = Selection {
                variant: name.to_owned(),
                seed,
            };
            atomic(&file, toml::to_string(&choice)?)?;
            choice
        }
        _ if selected => toml::from_str(&fs::read_to_string(file)?)?,
        _ => return Err("confirm a variant before promotion".into()),
    };
    let plan = plans
        .swap_remove(&selection.variant)
        .ok_or("missing selected variant")?;
    let dir = root.join("confirmation");
    fs::create_dir_all(&dir)?;
    let run = RunArgs {
        seed: selection.seed,
        ..frozen.runtime
    };
    let results = read_results(&dir, run, &plan)?;
    summary.selected = Some(selection.variant);
    if matches!(action, Action::Promote) {
        return promote::apply(&config_root(), folder, &frozen.snapshot, &results, plan);
    }
    summary.confirmation = Some(results);
    summary.save(folder)?;
    let results = summary.confirmation.as_mut().unwrap();
    let outcome = if results.completed() {
        Err("experiment already completed".into())
    } else {
        results.save(&dir)?;
        execute(&dir, results, plan)
    };
    summary.save(folder)?;
    outcome
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_snapshot;
    const SEARCH: &str = "kind='improvement'\nscreening={mode='gauntlet', pairs=16}\n[variants.low.search]\nexploration=0.7\n[variants.high.search]\nexploration=1.5\n";
    #[test]
    #[ignore = "requires CUDA, opening book and incumbent"]
    fn append_and_confirm_search() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        let root = dir.join("models");
        let mut snapshot = test_snapshot(SEARCH)?;
        let mut eval: Table = toml::from_str(&snapshot.eval)?;
        eval.insert("max_pairs".into(), 1.into());
        eval.insert("baseline_visits_per_move".into(), Value::try_from([4, 4])?);
        snapshot.eval = toml::to_string(&eval)?;
        let plan = dir.join("experiment.toml");
        fs::write(&plan, SEARCH)?;
        let runtime = RunArgs {
            device: chess_config::DeviceConfig::Cuda,
            seed: 54321,
        };
        start(
            dir,
            &root,
            Frozen {
                git_revision: crate::git_revision(),
                runtime,
                snapshot,
            },
        )?;
        let summary = || -> Result<Table> {
            Ok(toml::from_str(&fs::read_to_string(
                dir.join("results.toml"),
            )?)?)
        };
        let first = summary()?;
        assert!(first.get("selected").is_none() && !root.join("confirmation").exists());
        assert!(crate::existing(dir, &root, Action::Promote).is_err());
        let prior = root.join("variants/high/results.toml");
        let timestamp = fs::metadata(&prior)?.modified()?;
        let extended = format!("{SEARCH}[variants.higher.search]\nexploration=2.0\n");
        fs::write(&plan, &extended)?;
        assert!(crate::existing(dir, &root, Action::Confirm("low")).is_err());
        crate::existing(dir, &root, Action::Resume)?;
        let next = summary()?;
        assert_eq!(next["variants"].as_table().unwrap().len(), 3);
        assert_eq!(next["variants"]["low"], first["variants"]["low"]);
        assert_eq!(fs::metadata(&prior)?.modified()?, timestamp);
        // At four visits every pair can tie, leaving no finite interval to plot.
        let chart = dir.join("sweep.svg");
        let estimable = next["variants"]
            .as_table()
            .unwrap()
            .values()
            .all(|v| v["comparison"].get("ci95").is_some());
        assert_eq!(chart.exists(), estimable);
        if estimable {
            assert!(fs::read_to_string(chart)?.contains("search.exploration"));
        }
        crate::existing(dir, &root, Action::Confirm("high"))?;
        let confirmed = summary()?;
        assert_eq!(confirmed["selected"].as_str(), Some("high"));
        assert_ne!(confirmed["confirmation"]["seed"], first["screening_seed"]);
        assert_eq!(
            confirmed["confirmation"]["comparison"]["pairs"].as_integer(),
            Some(1)
        );
        assert!(crate::existing(dir, &root, Action::Confirm("low")).is_err());
        fs::write(
            &plan,
            format!("{extended}[variants.extra.search]\nexploration=2.5\n"),
        )?;
        assert!(crate::existing(dir, &root, Action::Resume).is_err());
        Ok(())
    }
    const LOSS: &str = "kind='improvement'\nscreening={mode='loss',require_gain=true}\n[treatment.model]\nlayers=3\n[variants.a.training.optimizer]\nlearning_rate=0.0011\n[variants.b.training.optimizer]\nlearning_rate=0.0031\n";

    #[test]
    fn only_new_arms_can_change() -> Result<()> {
        let original: Spec = toml::from_str(LOSS)?;
        let extended: Spec = toml::from_str(&format!(
            "{LOSS}[variants.c.training.optimizer]\nlearning_rate=0.004"
        ))?;
        extended.check_extension(&original)?;
        assert!(original.check_extension(&extended).is_err());
        for change in [
            LOSS.replace("0.0011", "0.0004"),
            LOSS.replace("layers=3", "layers=4"),
            LOSS.replace("true", "false"),
            LOSS.replace("variants.b", "variants.c"),
        ] {
            assert!(
                toml::from_str::<Spec>(&change)?
                    .check_extension(&original)
                    .is_err()
            );
        }
        Ok(())
    }

    #[test]
    fn loss_requires_common_targets_data_and_metric() -> Result<()> {
        let accepts = |text: &str| -> Result<bool> {
            let spec: Spec = toml::from_str(text)?;
            Ok(spec.resolve(&test_snapshot(text)?).is_ok())
        };
        assert!(accepts(crate::folders::SWEEP)?);
        assert!(accepts(LOSS)?);
        for (parameter, a, b) in [
            ("training.root_wdl_fraction", "0.2", "0.3"),
            ("training.value_loss_weight", "0.3", "0.4"),
            ("datagen.temperature", "0.7", "0.8"),
            ("search.exploration", "0.7", "0.8"),
            ("training.evaluation_source", "'deep'", "'shallow'"),
        ] {
            let plan = format!(
                "kind='improvement'\nscreening={{mode='loss'}}\ntreatment.model.layers=3\nvariants.a.{parameter}={a}\nvariants.b.{parameter}={b}"
            );
            assert!(!accepts(&plan)?, "{plan}");
        }
        let shared = LOSS.replace(
            "[treatment.model]",
            "treatment.training.root_wdl_fraction=0.2\n[treatment.model]",
        );
        assert!(!accepts(&shared)?);
        assert!(accepts(&shared.replace("true", "false"))?);
        Ok(())
    }

    fn metrics(test_loss: f64) -> TrainingResult {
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
    fn failed_arm_does_not_block_the_next_arm_and_can_resume() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let folder = tmp.path();
        let root = folder.join("models");
        let frozen = Frozen {
            git_revision: crate::git_revision(),
            runtime: RunArgs {
                seed: 84,
                device: chess_config::DeviceConfig::Cpu,
            },
            snapshot: test_snapshot(LOSS)?,
        };
        let spec: Spec = toml::from_str(LOSS)?;
        let mut plans = spec.resolve(&frozen.snapshot)?;
        let variant = |name: &str| root.join("variants").join(name);
        for (name, plan) in &plans {
            let dir = variant(name);
            fs::create_dir_all(dir.join("treatment"))?;
            let mut results = Results::new(frozen.runtime, dir.clone(), plan);
            results.control = Some(metrics(3.));
            results.benchmark = Some(crate::Benchmarks {
                inference: crate::benchmark::summarize([[1., 1.]; 31])?,
                training: crate::benchmark::summarize([[1., 1.]; 31])?,
            });
            results.save(&dir)?;
        }
        let complete = |name: &str, loss| {
            fs::write(
                variant(name).join("treatment/training-result.toml"),
                toml::to_string(&metrics(loss)).unwrap(),
            )
        };
        complete("b", 2.9)?;
        assert!(screen(folder, &root, &frozen, &spec, &mut plans, true).is_err());
        let partial = screen(folder, &root, &frozen, &spec, &mut plans, false)?;
        assert!(partial.variants["a"].failure.is_some());
        assert!(partial.eligible("a").is_err());
        partial.eligible("b")?;
        assert!(folder.join("sweep.svg").is_file());
        let cached = variant("b").join("results.toml");
        let timestamp = fs::metadata(&cached)?.modified()?;
        complete("a", 2.95)?;
        let summary = screen(folder, &root, &frozen, &spec, &mut plans, true)?;
        summary.eligible("a")?;
        assert_eq!(timestamp, fs::metadata(cached)?.modified()?);
        let board = summary.leaderboard(0.01);
        assert!(board.lines().nth(1).unwrap().starts_with("b | 2.900000"));
        assert!(board.contains("3600.0s"));
        let saved: Table = toml::from_str(&fs::read_to_string(folder.join("results.toml"))?)?;
        assert_eq!(
            saved["git_revision"].as_str(),
            Some(frozen.git_revision.as_str())
        );
        Ok(())
    }

    #[test]
    fn loss_chart_and_manual_gate_use_the_cached_control() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let folder = tmp.path();
        let root = folder.join("models");
        let frozen = Frozen {
            git_revision: crate::git_revision(),
            runtime: RunArgs {
                seed: 84,
                device: chess_config::DeviceConfig::Cpu,
            },
            snapshot: test_snapshot(LOSS)?,
        };
        let spec: Spec = toml::from_str(LOSS)?;
        let mut plans = spec.resolve(&frozen.snapshot)?;
        for (name, plan) in &plans {
            assert_eq!(plan.candidate.model.layers, 3);
            let dir = root.join("variants").join(name);
            fs::create_dir_all(&dir)?;
            let mut results = Results::new(frozen.runtime, dir.clone(), plan);
            results.control = Some(metrics(3.));
            results.treatment = Some(metrics(if name == "a" { 2.9 } else { 3.1 }));
            results.save(&dir)?;
        }
        let mut summary = screen(folder, &root, &frozen, &spec, &mut plans, true)?;
        assert!(
            fs::read_to_string(folder.join("sweep.svg"))?
                .contains("training.optimizer.learning_rate")
        );
        assert!(summary.eligible("a").is_ok());
        assert!(summary.eligible("b").is_err());
        summary.screening = Screening::Loss {
            require_gain: false,
        };
        assert!(summary.eligible("b").is_ok());
        assert!(summary.eligible("unknown").is_err());
        Ok(())
    }
}
