//! One shared engine and checkpoint for the entire experiment, including confirmation.
use crate::{
    Experiment, Result, atomic,
    fastchess::{self, Clock},
};
use chess_config::RunArgs;
use chess_engine::matches::{MatchResult, MatchScore, Mode};
use serde::{Deserialize, Serialize};
use std::{fs, path::Path};

#[derive(Serialize, Deserialize)]
pub struct Stats {
    clock: Clock,
    control: fastchess::Stats,
    candidate: fastchess::Stats,
}

pub fn play(
    root: &Path,
    dir: &Path,
    plan: &Experiment,
    clock: Clock,
    mode: Mode,
    run: RunArgs,
) -> Result<(MatchResult, Stats)> {
    let fixed = matches!(mode, Mode::Fixed);
    let mut score = MatchScore::new(&plan.eval, mode)?;
    score.print_bounds();
    let pairs = usize::try_from(score.max_pairs())?;
    let frozen = root.join("uci");
    if !frozen.try_exists()? {
        let tmp = tempfile::tempdir_in(root)?;
        fastchess::freeze(tmp.path(), &plan.eval.baseline_dir, run.device)?;
        let hashes = fastchess::fingerprints(tmp.path(), &[])?;
        fs::write(tmp.path().join("hashes.toml"), toml::to_string(&hashes)?)?;
        fs::rename(tmp.path(), &frozen)?;
    }
    if fs::read_to_string(frozen.join("hashes.toml"))?
        != toml::to_string(&fastchess::fingerprints(&frozen, &[])?)?
    {
        return Err("frozen UCI binaries or checkpoint changed".into());
    }

    let mut command = fastchess::command(&frozen);
    let players = ["Candidate", "Control"];
    for (name, settings) in players.into_iter().zip(plan.engine.iter().rev()) {
        let file = dir.join(format!("{name}.toml"));
        atomic(&file, toml::to_string(settings)?)?;
        fastchess::engine(&mut command, &frozen, name, &file, run.device);
    }
    let openings = dir.join("openings.epd");
    if !openings.try_exists()? {
        let sample = chess_opening_book::load(&plan.eval.opening_book, pairs, run.seed)?;
        atomic(&openings, sample.join("\n") + "\n")?;
    }
    // Amortize startup across ten pairs. Only the prefix through the decision counts.
    let block = if fixed { pairs } else { 10 };
    let games = fastchess::play(&command, dir, clock, players, pairs, block, |pair| {
        score.record(pair)?;
        Ok(score.next_pair().is_some())
    })?;
    let [candidate, control] = fastchess::stats(&games);
    Ok((
        score.finish()?,
        Stats {
            clock,
            control,
            candidate,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_snapshot;
    use chess_config::DeviceConfig;

    #[test]
    #[ignore = "requires CUDA, current checkpoint, book and mise tools"]
    fn timed_sprt_replays_completed_pairs() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        let snapshot = test_snapshot(
            "kind='improvement'\nclock={initial_ms=3000,increment_ms=30}\ntreatment.uci.batch_size=8\ntreatment.uci.time_management.overhead_ms=10",
        )?;
        let mut plan = Experiment::resolve(&snapshot)?;
        plan.eval.max_pairs = 1;
        let run = RunArgs {
            seed: 744,
            device: DeviceConfig::Cuda,
        };
        let attempt = || play(dir, dir, &plan, plan.clock.unwrap(), Mode::Gainer, run);
        let (result, stats) = attempt()?;
        assert!(stats.control.nodes > 0 && stats.candidate.nodes > 0);
        assert!(result.verdict == chess_engine::matches::Verdict::Inconclusive);
        let saved = toml::Table::try_from(&result)?;
        assert!(!saved.contains_key("candidate_visits"));
        assert_eq!(saved["pairs"].as_integer(), Some(1));
        let (again, replayed) = attempt()?;
        assert_eq!(toml::Table::try_from(again)?, saved);
        assert_eq!(
            toml::Table::try_from(stats)?,
            toml::Table::try_from(replayed)?
        );
        assert!(!dir.join("part-2").exists());
        fs::write(dir.join("uci/ce5"), "changed")?;
        assert!(attempt().is_err());
        Ok(())
    }
}
