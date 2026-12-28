//! Shared external UCI match protocol. The first engine is the candidate.
use crate::Result;
use chess_config::DeviceConfig;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    env, fs,
    io::{self, BufRead, BufReader, Write},
    num::NonZeroU32,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

#[chess_config::toml_config]
#[derive(Serialize, PartialEq, Clone, Copy)]
pub struct Clock {
    initial_ms: NonZeroU32,
    increment_ms: u32,
}

impl Clock {
    pub fn tc(&self) -> String {
        format!(
            "{}+{}",
            f64::from(self.initial_ms.get()) / 1000.,
            f64::from(self.increment_ms) / 1000.
        )
    }
}

pub fn binary(name: &str) -> Result<PathBuf> {
    env::split_paths(&env::var_os("PATH").unwrap_or_default())
        .map(|dir| dir.join(name))
        .find(|path| path.is_file())
        .ok_or_else(|| format!("missing {name}, check the project tools in mise.toml").into())
}

pub fn fingerprints(root: &Path, extra: &[&str]) -> Result<BTreeMap<String, String>> {
    [
        "ce5",
        "fastchess",
        "checkpoint/config.toml",
        "checkpoint/weights.safetensors",
    ]
    .into_iter()
    .chain(extra.iter().copied())
    .map(|name| {
        let mut digest = Sha256::new();
        io::copy(&mut fs::File::open(root.join(name))?, &mut digest)?;
        Ok((name.to_owned(), format!("{:x}", digest.finalize())))
    })
    .collect()
}

pub fn freeze(root: &Path, checkpoint: &Path, device: DeviceConfig) -> Result<()> {
    let mut build = Command::new("cargo");
    build.args(["build", "--release", "--locked", "-p", "chess-engine"]);
    if device == DeviceConfig::Cuda {
        build.args(["--features", "cuda"]);
    }
    if !build.status()?.success() {
        return Err("could not build UCI engine".into());
    }
    let exe = env::current_exe()?;
    let profile = exe
        .ancestors()
        .find(|p| p.ends_with("release") || p.ends_with("debug"))
        .ok_or("missing build profile")?;
    let engine = profile.with_file_name("release").join("chess-engine");
    fs::copy(engine, root.join("ce5"))?;
    fs::copy(binary("fastchess")?, root.join("fastchess"))?;
    fs::create_dir(root.join("checkpoint"))?;
    for name in ["config.toml", "weights.safetensors"] {
        fs::copy(checkpoint.join(name), root.join("checkpoint").join(name))?;
    }
    Ok(())
}

pub fn command(root: &Path) -> Command {
    Command::new(root.join("fastchess"))
}

pub fn engine(command: &mut Command, root: &Path, name: &str, config: &Path, device: DeviceConfig) {
    command
        .arg("-engine")
        .arg(format!("cmd={}/ce5", root.display()))
        .arg(format!("name={name}"))
        .arg(format!(
            "args=uci {}/checkpoint --config {} --device {device}",
            root.display(),
            config.display()
        ));
}

// Each attempt restarts at the first incomplete pair. Replay old logs through
// the same scorer so interrupted runs preserve sequential stopping decisions.
pub fn play(
    command: &Command,
    root: &Path,
    clock: Clock,
    players: [&str; 2],
    pairs: usize,
    block: usize,
    mut record: impl FnMut([usize; 2]) -> Result<bool>,
) -> Result<Vec<Game>> {
    let text = fs::read_to_string(root.join("openings.epd"))?;
    let openings: Vec<_> = text.lines().collect();
    if openings.len() != pairs || pairs == 0 || block == 0 {
        return Err("invalid opening count".into());
    }
    let mut games = Vec::new();
    for index in 1.. {
        let dir = root.join(format!("part-{index}"));
        let done = games.len() / 2;
        let remaining = &openings[done..pairs.min(done + block)];
        let fresh = !dir.try_exists()?;
        if fresh {
            fs::create_dir(&dir)?;
            fs::write(dir.join("openings.epd"), remaining.join("\n") + "\n")?;
            println!(
                "{done} pairs complete, playing {} at {} in {}",
                remaining.len(),
                clock.tc(),
                dir.display()
            );
            run_match(command, &dir, clock, remaining.len())?;
        }
        let log = dir.join("events.jsonl");
        if log.try_exists()? {
            let part = read(BufReader::new(fs::File::open(log)?), remaining, players)?;
            games.extend(part);
            for n in done..games.len() / 2 {
                if !record([games[2 * n].score, games[2 * n + 1].score])? {
                    games.truncate(2 * n + 2);
                    return Ok(games);
                }
            }
        }
        if games.len() / 2 == pairs {
            return Ok(games);
        }
        if fresh && games.len() / 2 < done + remaining.len() {
            return Err("incomplete match, use experiment resume".into());
        }
    }
    unreachable!()
}

fn run_match(template: &Command, dir: &Path, clock: Clock, pairs: usize) -> Result<()> {
    let mut console = fs::File::create(dir.join("console.log"))?;
    let mut child = Command::new(template.get_program())
        .args(template.get_args())
        .current_dir(dir)
        .args(["-each", "proto=uci"])
        .arg(format!("tc={}", clock.tc()))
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

#[derive(Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
enum Event {
    GameStarted {
        game: usize,
        white: String,
        black: String,
        start_fen: String,
    },
    Move {
        engine: String,
        nodes: Option<u64>,
        time_ms: u64,
        wtime: u64,
        btime: u64,
    },
    GameFinished {
        game: usize,
        result: String,
        termination: String,
        plies: u64,
    },
    #[serde(other)]
    Other,
}

#[derive(Default)]
pub struct Game {
    pub score: usize,
    pub termination: String,
    pub plies: u64,
    pub players: [Player; 2],
}

#[derive(Default)]
pub struct Player {
    pub moves: u64,
    pub nodes: u64,
    pub elapsed_ms: u64,
    pub remaining_ms: u64,
}

#[derive(Serialize, Deserialize, Default)]
pub struct Stats {
    pub moves: u64,
    pub nodes: u64,
    pub elapsed_ms: u64,
    pub time_forfeits: usize,
    pub crashes: usize,
    pub illegal_moves: usize,
}

pub fn stats(games: &[Game]) -> [Stats; 2] {
    let mut totals = [Stats::default(), Stats::default()];
    for game in games {
        for (total, player) in totals.iter_mut().zip(&game.players) {
            total.moves += player.moves;
            total.nodes += player.nodes;
            total.elapsed_ms += player.elapsed_ms;
        }
        let loser = &mut totals[usize::from(game.score == 2)];
        match game.termination.as_str() {
            "time_forfeit" => loser.time_forfeits += 1,
            "disconnect" | "stall" => loser.crashes += 1,
            "illegal_move" => loser.illegal_moves += 1,
            _ => {}
        }
    }
    totals
}

pub fn read(mut log: impl BufRead, openings: &[&str], players: [&str; 2]) -> Result<Vec<Game>> {
    let mut games = Vec::new();
    let mut current = None;
    let mut line = String::new();
    loop {
        line.clear();
        if log.read_line(&mut line)? == 0 || !line.ends_with('\n') {
            break; // A killed process can leave a partial last record.
        }
        let white = games.len().is_multiple_of(2);
        match serde_json::from_str(&line)? {
            Event::GameStarted {
                game,
                white: w,
                black: b,
                start_fen,
            } => {
                let names = if white {
                    (players[0], players[1])
                } else {
                    (players[1], players[0])
                };
                if current.is_some()
                    || game != games.len() + 1
                    || (w.as_str(), b.as_str()) != names
                    || openings.get(games.len() / 2).copied() != Some(&start_fen)
                {
                    return Err(format!("unexpected game, colors or opening in game {game}").into());
                }
                current = Some(Game::default());
            }
            Event::Move {
                engine,
                nodes,
                time_ms,
                wtime,
                btime,
            } => {
                let index = players
                    .iter()
                    .position(|p| *p == engine)
                    .ok_or("unknown engine")?;
                let g = &mut current.as_mut().ok_or("move outside game")?.players[index];
                g.moves += 1;
                g.elapsed_ms += time_ms;
                g.remaining_ms = if white == (index == 0) { wtime } else { btime };
                g.nodes += nodes.unwrap_or(0);
            }
            Event::GameFinished { termination, .. } if termination == "interrupted" => break,
            Event::GameFinished {
                game,
                result,
                termination,
                plies,
            } => {
                if game != games.len() + 1 {
                    return Err("out-of-order game result".into());
                }
                let mut g = current.take().ok_or("result outside game")?;
                let points = match result.as_str() {
                    "1-0" => 2,
                    "0-1" => 0,
                    "1/2-1/2" => 1,
                    _ => return Err(format!("unknown game result {result}").into()),
                };
                g.score = if white { points } else { 2 - points };
                g.plies = plies;
                g.termination = termination;
                games.push(g);
            }
            _ => {}
        }
    }
    games.truncate(games.len() / 2 * 2);
    Ok(games)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resume_replays_only_complete_pairs_through_the_decision() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let root = tmp.path();
        fs::write(root.join("openings.epd"), "A\nB\nC\n")?;
        let game = |n: usize, opening: &str| {
            let (white, black) = if n % 2 == 1 { ("A", "B") } else { ("B", "A") };
            format!(
                r#"{{"event":"game_started","game":{n},"white":"{white}","black":"{black}","start_fen":"{opening}"}}
{{"event":"game_finished","game":{n},"result":"1-0","termination":"normal","plies":10}}
"#
            )
        };
        let first = game(1, "A") + &game(2, "A") + &game(3, "B");
        let second = game(1, "B") + &game(2, "B") + &game(3, "C") + &game(4, "C");
        for (name, log) in [("part-1", first), ("part-2", second)] {
            let dir = root.join(name);
            fs::create_dir(&dir)?;
            fs::write(dir.join("events.jsonl"), log)?;
        }
        let clock = toml::from_str("initial_ms=3000\nincrement_ms=30")?;
        let mut pairs = Vec::new();
        let games = play(&command(root), root, clock, ["A", "B"], 3, 3, |pair| {
            pairs.push(pair);
            Ok(pairs.len() < 2)
        })?;
        assert_eq!(pairs, [[2, 0], [2, 0]]);
        assert_eq!(games.len(), 4);
        Ok(())
    }
}
