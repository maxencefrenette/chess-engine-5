//! A fixed, external UCI measurement of the deployed checkpoint.
mod events;
mod report;

use std::{
    collections::BTreeMap,
    env, fs,
    io::{self, BufRead, BufReader, Write},
    num::{NonZeroU32, NonZeroUsize},
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

use chess_config::TomlConfig;
use chess_engine::{matches::Options, settings::EngineConfig};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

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
struct Clock {
    initial_ms: NonZeroU32,
    increment_ms: u32,
}

impl Clock {
    fn tc(&self) -> String {
        format!(
            "{}+{}",
            f64::from(self.initial_ms.get()) / 1000.,
            f64::from(self.increment_ms) / 1000.
        )
    }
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

impl Results {
    fn save(&self, folder: &Path) -> Result<()> {
        atomic(&folder.join("results.toml"), toml::to_string_pretty(self)?)
    }
}

fn binary(name: &str) -> Result<PathBuf> {
    env::split_paths(&env::var_os("PATH").unwrap_or_default())
        .map(|dir| dir.join(name))
        .find(|path| path.is_file())
        .ok_or_else(|| format!("missing {name}, check the project tools in mise.toml").into())
}

fn fingerprints(root: &Path) -> Result<BTreeMap<String, String>> {
    [
        "ce5",
        "fastchess",
        "stockfish",
        "engine.toml",
        "checkpoint/config.toml",
        "checkpoint/weights.safetensors",
        "openings.epd",
        "benchmark.toml",
    ]
    .into_iter()
    .map(|name| {
        let mut digest = Sha256::new();
        io::copy(&mut fs::File::open(root.join(name))?, &mut digest)?;
        Ok((name.to_owned(), format!("{:x}", digest.finalize())))
    })
    .collect()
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
    let fastchess = binary("fastchess")?;
    let openings =
        chess_opening_book::load(&plan.protocol.opening_book, plan.protocol.pairs.get(), seed)?;
    let status = Command::new("cargo")
        .args([
            "build",
            "--release",
            "--locked",
            "-p",
            "chess-engine",
            "--features",
            "cuda",
        ])
        .status()?;
    if !status.success() {
        return Err("could not build UCI engine".into());
    }
    let engine = env::current_exe()?.with_file_name("chess-engine");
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
    for (src, name) in [
        (engine, "ce5"),
        (fastchess, "fastchess"),
        (stockfish, "stockfish"),
    ] {
        fs::copy(src, artifacts.join(name))?;
    }
    fs::create_dir(artifacts.join("checkpoint"))?;
    for name in ["config.toml", "weights.safetensors"] {
        fs::copy(
            plan.checkpoint.join(name),
            artifacts.join("checkpoint").join(name),
        )?;
    }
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

// Each attempt starts at the first incomplete pair. Retain the raw logs, including
// any abandoned half-pair, so resuming doesn't depend on fastchess's live state.
fn play(root: &Path, protocol: &Protocol) -> Result<Vec<events::Game>> {
    let text = fs::read_to_string(root.join("openings.epd"))?;
    let openings: Vec<_> = text.lines().collect();
    if openings.len() != protocol.pairs.get() {
        return Err("opening count mismatch".into());
    }
    let mut games = Vec::new();
    for index in 1.. {
        let dir = root.join(format!("part-{index}"));
        let remaining = &openings[games.len() / 2..];
        let fresh = !dir.try_exists()?;
        if fresh {
            fs::create_dir(&dir)?;
            fs::write(dir.join("openings.epd"), remaining.join("\n") + "\n")?;
            println!(
                "{} pairs complete, {} to play in {}",
                games.len() / 2,
                remaining.len(),
                dir.display()
            );
            run_match(root, &dir, protocol, remaining.len())?;
        }
        let log = dir.join("events.jsonl");
        if log.try_exists()? {
            games.extend(events::read(
                BufReader::new(fs::File::open(log)?),
                remaining,
            )?);
        }
        if games.len() == openings.len() * 2 {
            return Ok(games);
        }
        if fresh {
            return Err("incomplete benchmark, use experiment resume".into());
        }
    }
    unreachable!()
}

fn run_match(root: &Path, dir: &Path, protocol: &Protocol, pairs: usize) -> Result<()> {
    let opponent = &protocol.stockfish;
    let mut console = fs::File::create(dir.join("console.log"))?;
    let mut child = Command::new(root.join("fastchess"))
        .current_dir(dir)
        .arg("-engine")
        .arg(format!("cmd={}/ce5", root.display()))
        .arg("name=CE5")
        .arg(format!(
            "args=uci {0}/checkpoint --config {0}/engine.toml",
            root.display()
        ))
        .arg("-engine")
        .arg(format!("cmd={}/stockfish", root.display()))
        .arg("name=Stockfish")
        .arg(format!("option.Threads={}", opponent.threads))
        .arg(format!("option.Hash={}", opponent.hash_mb))
        .arg("option.UCI_LimitStrength=true")
        .arg(format!("option.UCI_Elo={}", opponent.uci_elo))
        .args(["-each", "proto=uci"])
        .arg(format!("tc={}", protocol.clock.tc()))
        .arg("-rounds")
        .arg(pairs.to_string())
        .args([
            "-games",
            "2",
            "-repeat",
            "-concurrency",
            "1",
            "-openings",
            "file=openings.epd",
            "format=epd",
            "order=sequential",
            "-pgnout",
            "file=games.pgn",
            "nodes=true",
            "nps=true",
            "timeleft=true",
            "-events",
            "file=events.jsonl",
            "-log",
            "file=engine.log",
            "engine=true",
            "level=trace",
            "-autosaveinterval",
            "0",
            "-recover",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(console.try_clone()?)
        .spawn()?;
    for line in BufReader::new(child.stdout.take().unwrap()).lines() {
        let line = line?;
        writeln!(console, "{line}")?;
        if line.starts_with("Finished game") {
            println!("{line}");
        }
    }
    if !child.wait()?.success() {
        return Err(format!("fastchess failed, see {}/console.log", dir.display()).into());
    }
    Ok(())
}
