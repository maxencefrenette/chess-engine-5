use super::openings::{Opening, scaled_visits};
use crate::{
    chess::{Color, Game, Outcome},
    mcts::{Leaf, Search},
    model_evaluator::Input,
    settings::SearchSettings,
};
use chess_network::inference::Prediction;
use std::{
    collections::BTreeMap,
    num::{NonZeroU16, NonZeroU32},
    ops::Range,
    sync::Mutex,
};

struct ActiveGame {
    visits: [NonZeroU32; 2],
    id: u64,
    game: Game,
    // Each player can reuse only predictions from its own searches.
    searches: [Search; 2],
}

impl ActiveGame {
    fn new(id: u64, openings: &[Opening], ratio: f64) -> Self {
        let opening = &openings[(id / 2) as usize];
        Self {
            id,
            game: opening.game.clone(),
            visits: [opening.visits, scaled_visits(opening.visits, ratio)],
            searches: std::array::from_fn(|_| Search::new()),
        }
    }

    fn candidate_color(&self) -> Color {
        if self.id.is_multiple_of(2) {
            Color::White
        } else {
            Color::Black
        }
    }

    fn player(&self) -> usize {
        usize::from(self.game.turn() == self.candidate_color())
    }

    fn play(&mut self, settings: &[SearchSettings; 2]) -> Option<Outcome> {
        let player = self.player();
        let mv = self.searches[player].best_move(settings[player].root_move);
        self.game.play_legal(mv);
        let outcome = self.game.outcome();
        if outcome.is_none() {
            for (side, tree) in self.searches.iter_mut().enumerate() {
                if settings[side].reuse_subtree {
                    tree.advance_root(mv);
                } else if side == player {
                    *tree = Search::new();
                }
            }
        }
        outcome
    }
}

pub(super) struct Work {
    ids: Range<u64>,
    results: BTreeMap<u64, usize>,
}

impl Work {
    pub fn new(limit: u64) -> Self {
        Self {
            ids: 0..limit,
            results: BTreeMap::new(),
        }
    }

    // Keep stopping decisions independent of game completion order.
    pub fn score_ready_pairs(
        &mut self,
        score: &mut super::MatchScore<'_>,
    ) -> std::io::Result<bool> {
        while let Some(pair) = score.next_pair() {
            let Some(points) = self.take_pair(pair) else {
                return Ok(false);
            };
            score.record(points)?;
            // An early gainer only needs enough additional pairs to reach the floor.
            self.ids.end = 2 * score.max_pairs();
        }
        Ok(true)
    }

    fn take_pair(&mut self, pair: u64) -> Option<[usize; 2]> {
        let first = 2 * pair;
        self.results.get(&first)?;
        let second = self.results.remove(&(first + 1))?;
        Some([self.results.remove(&first).unwrap(), second])
    }
}

pub(super) struct Group {
    games: Vec<Option<ActiveGame>>,
    pending: Vec<(usize, Leaf)>,
}

impl Group {
    pub fn new(n: usize, work: &Mutex<Work>, openings: &[Opening], ratio: f64) -> Self {
        let games = work
            .lock()
            .unwrap()
            .ids
            .by_ref()
            .take(n)
            .map(|id| Some(ActiveGame::new(id, openings, ratio)))
            .collect();
        Self {
            games,
            pending: Vec::new(),
        }
    }

    pub fn advance(
        &mut self,
        predictions: Vec<Prediction>,
        work: &Mutex<Work>,
        openings: &[Opening],
        ratio: f64,
        settings: &[SearchSettings; 2],
        leaves_per_game: NonZeroU16,
    ) -> Option<(usize, Vec<Input>)> {
        for ((i, leaf), result) in self.pending.drain(..).zip(predictions) {
            let game = self.games[i].as_mut().unwrap();
            let side = game.player();
            game.searches[side].evaluate(
                leaf,
                result.value,
                result.draw,
                &result.priors,
                settings[side].policy_temperature,
            );
        }
        // Following the first active game keeps more of the group on the same checkpoint.
        while let Some(first) = self.games.iter().flatten().next() {
            let side = first.player();
            for (i, slot) in self.games.iter_mut().enumerate() {
                let Some(game) = slot else { continue };
                if game.player() != side {
                    continue;
                }
                let count = game.searches[side].collect_leaves(
                    &game.game,
                    game.visits[side],
                    &settings[side],
                    leaves_per_game.get().into(),
                    |leaf| self.pending.push((i, leaf)),
                );
                if count == 0
                    && let Some(outcome) = game.play(settings)
                {
                    let points = match outcome {
                        Outcome::Win(color) if color == game.candidate_color() => 2,
                        Outcome::Win(_) => 0,
                        Outcome::Draw => 1,
                    };
                    let mut work = work.lock().unwrap();
                    work.results.insert(game.id, points);
                    *slot = work
                        .ids
                        .next()
                        .map(|id| ActiveGame::new(id, openings, ratio));
                }
            }
            if !self.pending.is_empty() {
                let inputs = self.pending.iter().map(|(_, l)| l.input()).collect();
                return Some((side, inputs));
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paired_games_start_from_the_same_opening_with_colors_swapped() {
        let opening = Game::from_fen("r3k2r/8/8/8/3pP3/8/8/R3K2R b KQkq e3 0 15").unwrap();
        let openings = [601, 999].map(|n| Opening {
            game: opening.clone(),
            visits: NonZeroU32::new(n).unwrap(),
        });
        for id in 0..4 {
            let expected = [601, 999][id as usize / 2];
            let equal = ActiveGame::new(id, &openings, 1.0);
            assert_eq!(equal.visits.map(NonZeroU32::get), [expected; 2]);
            let scaled = ActiveGame::new(id, &openings, 2.0);
            assert_eq!(scaled.visits.map(NonZeroU32::get), [expected, expected * 2]);
        }
        let mut first = ActiveGame::new(0, &openings, 1.0);
        let second = ActiveGame::new(1, &openings, 1.0);
        assert_eq!(first.game.turn(), Color::Black);
        assert_eq!(second.game.turn(), Color::Black);
        assert_eq!(first.player(), 0);
        assert_eq!(second.player(), 1);
        assert_eq!(
            first.game.snapshot(&first.game.legal_moves()),
            second.game.snapshot(&second.game.legal_moves())
        );
        let mv = first.game.legal_moves()[0];
        first.game.play_legal(mv);
        assert_eq!(second.game.turn(), Color::Black);
        assert_eq!(openings[0].game.turn(), Color::Black);
    }

    #[test]
    fn early_gainer_keeps_its_pass_and_reports_all_pairs_at_the_floor()
    -> Result<(), Box<dyn std::error::Error>> {
        use crate::{
            matches::{MatchScore, Mode, Options, score::nelo_summary},
            sprt,
        };
        use chess_config::TomlConfig;
        let mut options = Options::from_repo_file("eval-model.toml")?;
        options.max_pairs = 20;
        options.min_passed_gainer_pairs = 6;
        options.sprt.gainer = sprt::Config {
            lower_nelo: 0.,
            upper_nelo: 20.,
            alpha: 0.49,
            beta: 0.49,
        };
        let mut score = MatchScore::new(&options, Mode::Gainer)?;
        let mut work = Work::new(2 * options.max_pairs);
        work.results.extend([(0, 2), (1, 2)]);
        assert!(!work.score_ready_pairs(&mut score)?);
        assert_eq!(work.ids.end, 12);

        // Later losses would reverse the verdict if the SPRT were still active.
        work.results.extend((2..14).map(|id| (id, 0)));
        assert!(work.score_ready_pairs(&mut score)?);
        assert_eq!(work.results.len(), 2);
        let counts = [5, 0, 0, 0, 1];
        assert!(options.sprt.gainer.llr(counts)? < options.sprt.gainer.boundaries().0);
        assert!(score.summary([0; 2]).starts_with(&format!(
            "accepted H1 (+20 nElo) at pair 1: pairs=6 candidate W/D/L=[2, 0, 10] nElo={}",
            nelo_summary(counts, None)
        )));
        let result = score.finish([0; 2], [NonZeroU32::MIN; 2])?;
        assert_eq!(result.counts, counts);
        Ok(())
    }

    #[test]
    fn score_waits_for_both_games_of_the_next_pair() {
        let mut work = Work {
            ids: 0..4,
            results: [(3, 1), (2, 0), (1, 2)].into(),
        };
        assert_eq!(work.take_pair(0), None);
        work.results.insert(0, 1);
        assert_eq!(work.take_pair(0), Some([1, 2]));
        assert_eq!(work.take_pair(1), Some([0, 1]));
        assert!(work.results.is_empty());
    }

    #[test]
    fn search_settings_and_reused_visits_follow_the_player_across_colors() {
        let openings = [Opening {
            game: Game::default(),
            visits: NonZeroU32::new(2).unwrap(),
        }];
        let visits = [2, 7].map(|n| NonZeroU32::new(n).unwrap());
        let control = SearchSettings {
            root_move: crate::settings::RootMove::Visits {},
            exploration: 1.4,
            root_exploration: 1.4,
            root_mobility_weight: 0.,
            reuse_subtree: true,
            first_play: crate::settings::FirstPlay::Zero {},
            pending_value: crate::settings::PendingValue::Loss { amount: 1.0 },
            policy_temperature: 1.0,
        };
        let settings = [
            SearchSettings {
                exploration: 0.0,
                root_exploration: 0.0,
                reuse_subtree: false,
                ..control
            },
            control,
        ];
        for id in 0..2 {
            let work = Mutex::new(Work {
                ids: id..id + 1,
                results: Default::default(),
            });
            let mut group = Group::new(1, &work, &openings, 3.5);
            let mut predictions = Vec::new();
            let mut expected_game = openings[0].game.clone();
            let candidate_color = group.games[0].as_ref().unwrap().candidate_color();
            for ply in 0..5 {
                let expected = usize::from(expected_game.turn() == candidate_color);
                // Replaying the candidate's predicted line advances its tree two plies.
                let calls = if expected == 1 && ply >= 2 {
                    2
                } else {
                    1 + visits[expected].get()
                };
                for _ in 0..calls {
                    let (side, inputs) = group
                        .advance(
                            std::mem::take(&mut predictions),
                            &work,
                            &openings,
                            3.5,
                            &settings,
                            NonZeroU16::MIN,
                        )
                        .unwrap();
                    assert_eq!(side, expected);
                    let actual = &group.games[0].as_ref().unwrap().game;
                    assert_eq!(
                        actual.snapshot(&actual.legal_moves()),
                        expected_game.snapshot(&expected_game.legal_moves())
                    );
                    assert_eq!(inputs.len(), 1);
                    predictions = inputs
                        .into_iter()
                        .map(|((_, black), moves)| {
                            let mut priors = vec![0.0; moves.len()];
                            let candidate_turn =
                                black == (candidate_color == crate::chess::Color::Black);
                            // The baseline ignores the last-move prior at zero exploration.
                            let preferred = if side == 0 || candidate_turn {
                                moves.len() - 1
                            } else {
                                0
                            };
                            priors[preferred] = 1.0;
                            Prediction {
                                value: 0.0,
                                draw: 0.5,
                                priors,
                            }
                        })
                        .collect();
                }
                let moves = expected_game.legal_moves();
                expected_game.play_legal(if expected == 1 {
                    *moves.last().unwrap()
                } else {
                    moves[0]
                });
            }
        }
    }
}
