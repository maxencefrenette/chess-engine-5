//! UCI session for a single game at a time. Only the input thread blocks on stdin.
mod clock;

use crate::{
    chess::{Color, Game, Move},
    mcts::Search,
    model_evaluator::ModelEvaluator,
    settings::{EngineConfig, SearchSettings},
};
use chess_config::DeviceConfig;
use clock::Limits;
use std::{
    io::{self, BufRead},
    num::NonZeroU32,
    path::Path,
    sync::mpsc::{self, Receiver, TryRecvError},
    time::Instant,
};

pub fn run(path: &Path, device: DeviceConfig, engine: EngineConfig) -> io::Result<()> {
    let batch = usize::from(engine.uci.batch_size.get());
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        for line in io::stdin().lock().lines().map_while(Result::ok) {
            if tx.send(line).is_err() {
                break;
            }
        }
    });
    let model = ModelEvaluator::load(path, device)?;
    let mut session = Session::new();
    // Compile CUDA kernels and capture the usual batch shapes before readyok.
    let mut count = 1;
    loop {
        session.step(&model, &engine.search, count, u32::MAX)?;
        if count == batch {
            break;
        }
        count = (count * 2).min(batch);
    }
    session = Session::new();
    while let Ok(line) = rx.recv() {
        let tokens = line.split_whitespace().collect::<Vec<_>>();
        match tokens.as_slice() {
            ["uci"] => println!("id name Chess Engine 5\nid author Maxence Frenette\nuciok"),
            ["isready"] => println!("readyok"),
            ["ucinewgame"] => session = Session::new(),
            ["position", args @ ..] => {
                if let Err(message) = session.position(args, engine.search.reuse_subtree) {
                    println!("info string {message}");
                }
            }
            ["go", args @ ..] => match Limits::parse(
                args,
                session.game.turn(),
                session.ply,
                engine.uci.time_management,
            ) {
                Ok(limits) => {
                    if !session.think(&model, &engine, limits, &rx)? {
                        break;
                    }
                }
                Err(message) => println!("info string {message}\nbestmove 0000"),
            },
            ["quit"] => break,
            _ => {}
        }
    }
    Ok(())
}

struct Session {
    start: String,
    moves: Vec<Move>,
    game: Game,
    ply: u64,
    search: Search,
}

impl Session {
    fn new() -> Self {
        Self {
            start: "startpos".into(),
            moves: Vec::new(),
            game: Game::default(),
            ply: 0,
            search: Search::new(),
        }
    }

    fn position(&mut self, args: &[&str], mut reuse: bool) -> Result<(), &'static str> {
        let split = args
            .iter()
            .position(|&s| s == "moves")
            .unwrap_or(args.len());
        let (base, suffix) = args.split_at(split);
        let start = base.join(" ");
        let (mut game, mut ply) = match base {
            ["startpos"] => (Game::default(), 0),
            ["fen", fields @ ..] => {
                let game = Game::from_fen(&fields.join(" "))?;
                let fullmove = fields
                    .get(5)
                    .unwrap_or(&"1")
                    .parse::<u32>()
                    .map_err(|_| "bad move number")?;
                let ply = 2 * u64::from(fullmove - 1) + u64::from(game.turn() == Color::Black);
                (game, ply)
            }
            _ => return Err("expected startpos or fen"),
        };
        let mut moves = Vec::new();
        for name in suffix.iter().skip(1) {
            let legal = game.legal_moves();
            // The GUI can continue past a draw that ends our search tree.
            reuse &= game.outcome_with_moves(&legal).is_none();
            let mv = legal
                .into_iter()
                .find(|mv| mv.to_string() == *name)
                .ok_or("illegal move")?;
            game.play_legal(mv);
            moves.push(mv);
            ply += 1;
        }
        if reuse && start == self.start && moves.starts_with(&self.moves) {
            for &mv in &moves[self.moves.len()..] {
                self.search.advance_root(mv);
            }
        } else {
            self.search = Search::new();
        }
        self.start = start;
        self.game = game;
        self.moves = moves;
        self.ply = ply;
        Ok(())
    }

    fn step(
        &mut self,
        model: &ModelEvaluator,
        settings: &SearchSettings,
        batch: usize,
        limit: u32,
    ) -> io::Result<()> {
        // Even an entirely terminal subtree must give control back to the clock.
        let ceiling = limit.min(
            self.search
                .committed_visits()
                .saturating_add(32.max(batch as u32)),
        );
        let mut leaves = Vec::with_capacity(batch);
        self.search.collect_leaves(
            &self.game,
            NonZeroU32::new(ceiling).unwrap(),
            settings,
            batch,
            |leaf| leaves.push(leaf),
        );
        let predictions = model.evaluate(leaves.iter().map(|leaf| leaf.input()).collect())?;
        for (leaf, result) in leaves.into_iter().zip(predictions) {
            self.search.evaluate(
                leaf,
                result.value,
                result.draw,
                &result.priors,
                settings.policy_temperature,
            );
        }
        Ok(())
    }

    fn think(
        &mut self,
        model: &ModelEvaluator,
        engine: &EngineConfig,
        limits: Limits,
        rx: &Receiver<String>,
    ) -> io::Result<bool> {
        let start = Instant::now();
        let settings = &engine.search;
        let batch = usize::from(engine.uci.batch_size.get());
        let legal = self.game.legal_moves();
        if self.game.outcome_with_moves(&legal).is_some() {
            // Only mate and stalemate have no legal reply. The GUI adjudicates draws.
            match legal.first() {
                Some(mv) => println!("bestmove {mv}"),
                None => println!("bestmove 0000"),
            }
            return Ok(true);
        }
        let initial = self.search.committed_visits();
        let limit = initial.saturating_add(limits.nodes);
        while self.search.committed_visits() < limit
            && limits.time.is_none_or(|time| start.elapsed() < time)
        {
            match rx.try_recv() {
                Ok(line) => match line.trim() {
                    "quit" => return Ok(false),
                    "stop" => break,
                    "isready" => println!("readyok"),
                    _ => {}
                },
                Err(TryRecvError::Disconnected)
                    if limits.time.is_none() && limits.nodes == u32::MAX =>
                {
                    break;
                }
                Err(_) => {}
            }
            self.step(model, settings, batch, limit)?;
        }
        let visits = self.search.committed_visits();
        let (best, q) = if visits > 0 {
            (
                self.search.best_move(settings.root_move),
                self.search.root_value(),
            )
        } else {
            (legal[0], 0.)
        };
        let elapsed = start.elapsed();
        let nodes = visits - initial;
        let nps = (f64::from(nodes) / elapsed.as_secs_f64()) as u64;
        // A display-only log-odds score. Search uses WDL directly.
        let cp =
            (800. * q.clamp(-0.99999, 0.99999).atanh() / std::f32::consts::LN_10).round() as i32;
        println!(
            "info time {} nodes {nodes} nps {nps} score cp {cp} pv {best}",
            elapsed.as_millis()
        );
        println!("bestmove {best}");
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gui_can_continue_after_a_promotion_to_same_color_bishops() -> Result<(), &'static str> {
        let mut session = Session::new();
        let line = "fen 4K3/5Pb1/4k3/2B5/8/8/8/8 w - - 79 152 moves f7f8b g7f8";
        let args: Vec<_> = line.split_whitespace().collect();
        session.position(&args[..args.len() - 1], true)?;
        assert_eq!(session.game.outcome(), Some(crate::chess::Outcome::Draw));
        session.position(&args, true)?;
        assert_eq!(session.ply, 304);
        Ok(())
    }

    #[test]
    fn position_tracks_history_and_fen_ply() -> Result<(), &'static str> {
        let mut session = Session::new();
        session.position(&["startpos", "moves", "e2e4", "c7c5"], true)?;
        assert_eq!(session.ply, 2);
        assert!(
            session
                .position(&["startpos", "moves", "e2e5"], true)
                .is_err()
        );
        assert_eq!(session.moves.len(), 2);
        session.position(
            &"fen 3r2k1/p5n1/1pq1p2p/2p3p1/2P1P1n1/1P1P2pP/PN1Q2K1/5R2 w - - 0 27"
                .split_whitespace()
                .collect::<Vec<_>>(),
            true,
        )?;
        assert_eq!(session.ply, 52);
        assert!(session.moves.is_empty());
        Ok(())
    }
}
