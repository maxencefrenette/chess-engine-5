//! A fixed, external UCI measurement of the deployed checkpoint.
mod events;
mod report;

use std::{
    collections::BTreeMap,
    fs,
    num::NonZeroUsize,
    path::{Path, PathBuf},
    process::Command,
};

use crate::fastchess::{self, Clock, Game, binary};
use chess_config::TomlConfig;
use chess_engine::{matches::Options, settings::EngineConfig};
use serde::{Deserialize, Serialize};

use crate::{Result, atomic, folders, git_revision, lock};

#[chess_config::toml_config]
#[derive(Serialize, PartialEq)]
struct Protocol {
    pairs: NonZeroUsize,
    opening_book: String,
    clock: Clock,
    stockfish: Stockfish,
}

#[chess_config::toml_config]
#[derive(Serialize, PartialEq)]
struct Stockfish {
    threads: NonZeroUsize,
    hash_mb: NonZeroUsize,
    uci_elo: u16,
}

#[derive(Serialize, Deserialize)]
struct Plan {
    kind: String,
    checkpoint: PathBuf,
    protocol: Protocol,
    // Resume uses the frozen binary. Older searches can have different settings.
    engine: toml::Table,
}

#[derive(Serialize, Deserialize)]
struct Results {
    seed: u64,
    git_revision: String,
    dirty: bool,
    artifacts: PathBuf,
    stockfish: String,
    fastchess: String,
    cpu: String,
    gpu: String,
    sha256: BTreeMap<String, String>,
    summary: Option<events::Summary>,
}

fn fingerprints(root: &Path) -> Result<BTreeMap<String, String>> {
    fastchess::fingerprints(
        root,
        &["stockfish", "engine.toml", "openings.epd", "benchmark.toml"],
    )
}

impl Results {
    fn save(&self, folder: &Path) -> Result<()> {
        atomic(&folder.join("results.toml"), toml::to_string_pretty(self)?)
    }
}

fn output(mut command: Command, args: &[&str]) -> Result<String> {
    let out = command.args(args).output()?;
    if !out.status.success() {
        return Err(format!("{command:?} failed with {}", out.status).into());
    }
    Ok(String::from_utf8(out.stdout)?.trim().to_owned())
}

pub(super) fn start(seed: u64) -> Result<()> {
    let plan = Plan {
        kind: "benchmark".into(),
        checkpoint: Options::from_repo_file("eval-model.toml")?.baseline_dir,
        engine: toml::Table::try_from(EngineConfig::from_repo_file("engine.toml")?)?,
        protocol: Protocol::from_repo_file("benchmark.toml")?,
    };
    let stockfish = binary("stockfish-linux-x86-64-universal")?;

    let openings =
        chess_opening_book::load(&plan.protocol.opening_book, plan.protocol.pairs.get(), seed)?;
    let dirty = !output(Command::new("git"), &["status", "--porcelain"])?.is_empty();
    let text = toml::to_string_pretty(&plan)?;
    let path = folders::create_plan("stockfish-benchmark", &text)?;
    let folder = path.parent().unwrap();
    let artifacts = folders::artifacts(folder)?;
    fs::create_dir(&artifacts)?;
    let _lock = lock(&artifacts)?;
    println!(
        "Benchmark {}, seed {seed}, artifacts {}",
        folder.display(),
        artifacts.display()
    );
    fastchess::freeze(
        &artifacts,
        &plan.checkpoint,
        chess_config::DeviceConfig::Cuda,
    )?;
    fs::copy(stockfish, artifacts.join("stockfish"))?;
    fs::write(
        artifacts.join("engine.toml"),
        toml::to_string(&plan.engine)?,
    )?;
    fs::write(artifacts.join("openings.epd"), openings.join("\n") + "\n")?;
    fs::write(artifacts.join("benchmark.toml"), text)?;
    let stockfish = output(Command::new(artifacts.join("stockfish")), &["uci"])?;
    let results = Results {
        seed,
        git_revision: git_revision(),
        dirty,
        stockfish: stockfish
            .lines()
            .find_map(|line| line.strip_prefix("id name "))
            .ok_or("missing Stockfish identity")?
            .to_owned(),
        fastchess: output(Command::new(artifacts.join("fastchess")), &["--version"])?,
        cpu: fs::read_to_string("/proc/cpuinfo")?
            .lines()
            .find(|s| s.starts_with("model name"))
            .and_then(|s| s.split_once(':'))
            .map(|(_, v)| v.trim())
            .unwrap_or("unknown")
            .into(),
        gpu: output(
            Command::new("nvidia-smi"),
            &["--query-gpu=name", "--format=csv,noheader"],
        )?,
        sha256: fingerprints(&artifacts)?,
        artifacts,
        summary: None,
    };
    results.save(folder)?;
    finish(folder, &plan, results)
}

pub(super) fn resume(folder: &Path, artifacts: &Path) -> Result<()> {
    let text = fs::read_to_string(artifacts.join("benchmark.toml"))?;
    let results: Results = toml::from_str(&fs::read_to_string(folder.join("results.toml"))?)?;
    if fs::read_to_string(folder.join("experiment.toml"))? != text
        || results.artifacts != artifacts
        || results.sha256 != fingerprints(artifacts)?
    {
        return Err("benchmark plan or frozen files changed".into());
    }
    if results.summary.is_some() && folder.join("README.md").try_exists()? {
        return Err("benchmark already completed".into());
    }
    finish(folder, &toml::from_str(&text)?, results)
}

fn finish(folder: &Path, plan: &Plan, mut results: Results) -> Result<()> {
    if results.summary.is_none() {
        let games = play(&results.artifacts, &plan.protocol)?;
        results.summary = Some(events::summarize(&games, plan.protocol.stockfish.uci_elo));
        results.save(folder)?;
    }
    report::write(folder, plan, &results)
}

fn play(root: &Path, protocol: &Protocol) -> Result<Vec<Game>> {
    let opponent = &protocol.stockfish;
    let mut command = fastchess::command(root);
    fastchess::engine(
        &mut command,
        root,
        "CE5",
        &root.join("engine.toml"),
        chess_config::DeviceConfig::Cuda,
    );
    command
        .arg("-engine")
        .arg(format!("cmd={}/stockfish", root.display()))
        .arg("name=Stockfish")
        .arg(format!("option.Threads={}", opponent.threads))
        .arg(format!("option.Hash={}", opponent.hash_mb))
        .arg("option.UCI_LimitStrength=true")
        .arg(format!("option.UCI_Elo={}", opponent.uci_elo));
    fastchess::play(
        &command,
        root,
        protocol.clock,
        ["CE5", "Stockfish"],
        protocol.pairs.get(),
        protocol.pairs.get(),
        |_| Ok(true),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires CUDA, current checkpoint, book and mise tools"]
    fn play_one_external_pair() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let root = tmp.path();
        let mut protocol = Protocol::from_repo_file("benchmark.toml")?;
        protocol.pairs = NonZeroUsize::MIN;
        protocol.clock = toml::from_str("initial_ms=1000\nincrement_ms=10")?;
        let options = Options::from_repo_file("eval-model.toml")?;
        fastchess::freeze(
            root,
            &options.baseline_dir,
            chess_config::DeviceConfig::Cuda,
        )?;
        fs::copy(
            binary("stockfish-linux-x86-64-universal")?,
            root.join("stockfish"),
        )?;
        fs::copy(
            chess_config::repo_config_path("engine.toml"),
            root.join("engine.toml"),
        )?;
        let openings = chess_opening_book::load(&protocol.opening_book, 1, 145)?;
        fs::write(root.join("openings.epd"), openings.join("\n"))?;
        let games = play(root, &protocol)?;
        let summary = events::summarize(&games, protocol.stockfish.uci_elo);
        assert_eq!(summary.pairs, 1);
        assert!(summary.visits_per_move > 0.);
        assert_eq!(summary.crashes, [0; 2]);
        assert_eq!(summary.illegal_moves, [0; 2]);
        Ok(())
    }
}
