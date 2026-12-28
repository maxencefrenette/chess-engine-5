use chess_charts::CategoricalNelo;
use std::{fmt::Write, fs, path::Path};

use super::{Plan, Results};
use crate::{Result, atomic};

// Compare frozen opponents, even if the currently installed version has changed.
fn history(parent: &Path, plan: &Plan, results: &Results) -> Result<Vec<CategoricalNelo>> {
    let mut observations = Vec::new();
    for entry in fs::read_dir(parent)? {
        let path = entry?.path();
        let Some(id) = path
            .file_name()
            .and_then(|s| s.to_str())
            .and_then(|s| s.strip_suffix("-stockfish-benchmark"))
        else {
            continue;
        };
        let Some((date, index)) = id.split_once('-') else {
            continue;
        };
        let file = path.join("results.toml");
        if !file.is_file() {
            continue;
        }
        let past: Results = toml::from_str(&fs::read_to_string(file)?)?;
        let Some(summary) = past.summary else {
            continue;
        };
        let (Some(nelo), Some([lower, upper])) = (summary.nelo, summary.ci95) else {
            continue;
        };
        let past_plan: Plan = toml::from_str(&fs::read_to_string(path.join("experiment.toml"))?)?;
        if past_plan.kind != "benchmark"
            || past_plan.protocol != plan.protocol
            || past.sha256.get("stockfish") != results.sha256.get("stockfish")
            || past.sha256.get("fastchess") != results.sha256.get("fastchess")
            || past.cpu != results.cpu
            || past.gpu != results.gpu
        {
            continue;
        }
        observations.push((
            index.parse::<u32>()?,
            CategoricalNelo {
                label: date.to_owned(),
                nelo,
                lower,
                upper,
            },
        ));
    }
    observations.sort_by(|(i, a), (j, b)| (&a.label, i).cmp(&(&b.label, j)));
    Ok(observations.into_iter().map(|(_, row)| row).collect())
}

pub(super) fn write(folder: &Path, plan: &Plan, results: &Results) -> Result<()> {
    let s = results
        .summary
        .as_ref()
        .ok_or("missing benchmark summary")?;
    let protocol = &plan.protocol;
    let opponent = &protocol.stockfish;
    let [wins, draws, losses] = s.wdl;
    let mut text = format!(
        "# Chess Engine 5 vs {}\n\nWe measured the deployed engine at {} over UCI using {} game pairs from `{}`.\n\n",
        results.stockfish,
        protocol.clock.tc(),
        s.pairs,
        protocol.opening_book
    );
    writeln!(
        text,
        "Stockfish used `UCI_Elo = {}`, {} threads and {} MiB of hash. One game ran at a time with pondering off.\n",
        opponent.uci_elo, opponent.threads, opponent.hash_mb
    )?;
    writeln!(
        text,
        "**W/D/L {wins}/{draws}/{losses}** ({:.2}% score).",
        s.score * 100.
    )?;
    if let (Some(nelo), Some([low, high])) = (s.nelo, s.ci95) {
        writeln!(
            text,
            "**{nelo:+.1} nElo** ({low:+.1}, {high:+.1}, paired 95% CI)."
        )?;
    }
    if let Some(rating) = s.stockfish_equivalent {
        write!(
            text,
            "\nThe score gives a rough CCRL estimate of **{rating:.0}**"
        )?;
        if let Some([low, high]) = s.stockfish_equivalent_ci95 {
            write!(text, " (95% match interval {low:.0}–{high:.0})")?;
        }
        writeln!(
            text,
            ". We added `400 × log10(score / (1 − score))` to `UCI_Elo`. [Stockfish’s CCRL 40/4 calibration](https://github.com/official-stockfish/Stockfish/wiki/UCI-Protocol-and-Stockfish-Commands#uci_elo) used 120+1. The interval covers match sampling only."
        )?;
    }
    writeln!(
        text,
        "\nCE5 averaged {:.0} visits per move, {:.0} visits/s and {:.2}s left on its clock. Games averaged {:.1} plies.\n",
        s.visits_per_move,
        s.visits_per_second,
        s.mean_final_clock_ms / 1000.,
        s.mean_game_plies
    )?;
    if s.time_forfeits == [0; 2] && s.crashes == [0; 2] && s.illegal_moves == [0; 2] {
        writeln!(
            text,
            "Neither engine lost on time, crashed or played an illegal move."
        )?;
    } else {
        writeln!(
            text,
            "| Engine | Time losses | Crashes | Illegal moves |\n|---|---:|---:|---:|"
        )?;
        for (i, name) in ["CE5", "Stockfish"].iter().enumerate() {
            writeln!(
                text,
                "| {name} | {} | {} | {} |",
                s.time_forfeits[i], s.crashes[i], s.illegal_moves[i]
            )?;
        }
    }
    writeln!(
        text,
        "\nOpening seed `{}`. [Settings](experiment.toml) · [Results](results.toml)",
        results.seed
    )?;
    let rows = history(
        folder.parent().ok_or("missing experiments folder")?,
        plan,
        results,
    )?;
    if !rows.is_empty() {
        chess_charts::nelo_history(&folder.join("history.svg"), &rows)?;
        writeln!(
            text,
            "\n![nElo against the same Stockfish opponent with 95% match intervals](history.svg)"
        )?;
    }
    println!("{text}");
    atomic(&folder.join("README.md"), text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stockfish::{Protocol, events};
    use chess_config::TomlConfig;

    #[test]
    fn history_uses_completed_matches_with_the_same_opponent_in_date_order() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let mut plan = Plan {
            kind: "benchmark".into(),
            checkpoint: "model".into(),
            protocol: Protocol::from_repo_file("benchmark.toml")?,
            engine: toml::Table::new(),
        };
        let mut results = Results {
            seed: 1,
            git_revision: "test".into(),
            dirty: false,
            artifacts: "test".into(),
            stockfish: "Stockfish".into(),
            fastchess: "fastchess".into(),
            cpu: "cpu".into(),
            gpu: "gpu".into(),
            sha256: [
                ("stockfish".into(), "fixed".into()),
                ("fastchess".into(), "fixed".into()),
            ]
            .into(),
            summary: None,
        };
        let save = |date: &str, plan: &Plan, results: &Results| -> Result<()> {
            let dir = temp.path().join(format!("{date}-1-stockfish-benchmark"));
            fs::create_dir(&dir)?;
            fs::write(dir.join("experiment.toml"), toml::to_string(plan)?)?;
            results.save(&dir)
        };
        save("2026.10.04", &plan, &results)?; // unfinished
        let games = [
            crate::fastchess::Game::default(),
            crate::fastchess::Game::default(),
        ];
        let mut summary = events::summarize(&games, 2400);
        summary.nelo = Some(10.);
        summary.ci95 = Some([-10., 30.]);
        results.summary = Some(summary);
        save("2026.10.03", &plan, &results)?;
        results.seed = 2;
        plan.engine.insert("old_field".into(), true.into());
        save("2026.10.01", &plan, &results)?;
        plan.protocol.stockfish.uci_elo += 1;
        save("2026.10.02", &plan, &results)?;
        plan.protocol.stockfish.uci_elo -= 1;
        let rows = history(temp.path(), &plan, &results)?;
        assert_eq!(
            rows.iter()
                .map(|row| row.label.as_str())
                .collect::<Vec<_>>(),
            ["2026.10.01", "2026.10.03"]
        );
        Ok(())
    }
}
