use crate::fastchess::Game;
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
pub(super) struct Summary {
    pub pairs: usize,
    pub wdl: [usize; 3],
    pub counts: [u64; 5],
    pub score: f64,
    #[serde(rename = "nElo")]
    pub nelo: Option<f64>,
    pub ci95: Option<[f64; 2]>,
    pub stockfish_equivalent: Option<f64>,
    pub stockfish_equivalent_ci95: Option<[f64; 2]>,
    pub mean_game_plies: f64,
    pub visits_per_move: f64,
    pub visits_per_second: f64,
    pub mean_final_clock_ms: f64,
    pub time_forfeits: [usize; 2],
    pub crashes: [usize; 2],
    pub illegal_moves: [usize; 2],
}

pub(super) fn summarize(games: &[Game], level: u16) -> Summary {
    let mut wdl = [0; 3];
    let mut counts = [0; 5];
    let stats = crate::fastchess::stats(games);
    for pair in games.chunks_exact(2) {
        counts[pair[0].score + pair[1].score] += 1;
        for game in pair {
            wdl[2 - game.score] += 1;
        }
    }
    let estimate = chess_engine::matches::fixed_score(counts);
    let n = games.len() as f64;
    let score = (wdl[0] as f64 + wdl[1] as f64 / 2.) / n;
    // UCI_Elo is a logistic rating. Never add a normalized match difference to it.
    let rating = |p: f64| f64::from(level) + 400. * (p / (1. - p)).log10();
    let proxy = rating(score);
    let stockfish_equivalent_ci95 = estimate
        .as_ref()
        .map(|s| s.score_interval.map(rating))
        .filter(|limits| limits.iter().all(|v| v.is_finite()));
    let sum = |f: fn(&Game) -> u64| games.iter().map(f).sum::<u64>() as f64;
    let visits = stats[0].nodes as f64;
    Summary {
        pairs: games.len() / 2,
        wdl,
        counts,
        score,
        nelo: estimate.as_ref().map(|s| s.normalized.nelo),
        ci95: estimate.map(|s| s.normalized.interval),
        stockfish_equivalent: proxy.is_finite().then_some(proxy),
        stockfish_equivalent_ci95,
        mean_game_plies: sum(|g| g.plies) / n,
        visits_per_move: visits / stats[0].moves.max(1) as f64,
        visits_per_second: visits * 1000. / stats[0].elapsed_ms.max(1) as f64,
        mean_final_clock_ms: sum(|g| g.players[0].remaining_ms) / n,
        time_forfeits: stats.each_ref().map(|s| s.time_forfeits),
        crashes: stats.each_ref().map(|s| s.crashes),
        illegal_moves: stats.each_ref().map(|s| s.illegal_moves),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Result, fastchess::read};

    #[test]
    fn the_rating_proxy_uses_score_and_preserves_pairing() {
        // Both matches score 55%. Keeping wins together increases match uncertainty.
        let pair = |white, black| {
            [white, black].map(|score| Game {
                score,
                ..Game::default()
            })
        };
        let concentrated = (0..100)
            .flat_map(|i| if i < 60 { pair(2, 1) } else { pair(0, 1) })
            .collect::<Vec<_>>();
        let spread = (0..100)
            .flat_map(|i| if i < 55 { pair(2, 2) } else { pair(0, 0) })
            .collect::<Vec<_>>();
        let a = summarize(&concentrated, 2400);
        let b = summarize(&spread, 2400);
        assert_eq!(a.stockfish_equivalent, b.stockfish_equivalent);
        assert_eq!(a.stockfish_equivalent.unwrap().round(), 2435.);
        assert!(a.nelo.unwrap() > b.nelo.unwrap());
        assert!(a.stockfish_equivalent_ci95.unwrap()[0] > b.stockfish_equivalent_ci95.unwrap()[0]);
    }

    #[test]
    fn paired_results_use_ce5_perspective_and_ignore_a_torn_tail() -> Result<()> {
        let log =
            br#"{"event":"game_started","game":1,"white":"CE5","black":"Stockfish","start_fen":"A"}
{"event":"move","engine":"CE5","nodes":42,"time_ms":12,"wtime":70,"btime":20}
{"event":"game_finished","game":1,"result":"1-0","termination":"normal","plies":5}
{"event":"game_started","game":2,"white":"Stockfish","black":"CE5","start_fen":"A"}
{"event":"move","engine":"CE5","nodes":58,"time_ms":8,"wtime":14,"btime":30}
{"event":"game_finished","game":2,"result":"0-1","termination":"time_forfeit","plies":8}
{"event":"game_started","game":3,"white":"CE5","black":"Stockfish","start_fen":"B"}
{"event":"game_finished","game":3,"result":"0-1","termination":"normal","plies":9}
{"event":"game_st"#;
        let games = read(&log[..], &["A", "B"], ["CE5", "Stockfish"])?;
        let stats = summarize(&games, 2400);
        assert_eq!(stats.wdl, [2, 0, 0]);
        assert_eq!(stats.counts, [0, 0, 0, 0, 1]);
        assert_eq!(stats.time_forfeits, [0, 1]);
        assert_eq!(stats.visits_per_second, 5000.);
        assert_eq!(stats.mean_final_clock_ms, 50.);
        assert!(stats.nelo.is_none() && stats.stockfish_equivalent.is_none());
        assert!(read(&log[..], &["B", "A"], ["CE5", "Stockfish"]).is_err());
        Ok(())
    }
}
