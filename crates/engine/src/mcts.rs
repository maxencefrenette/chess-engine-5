use crate::{
    chess::{Game, Move, Outcome},
    settings::{RootMove, SearchSettings},
};
use rand::Rng;
use std::num::NonZeroU32;

mod tree;
use tree::{NodeState, Tree};

#[derive(Clone, Copy, Debug)]
pub struct MoveVisits {
    pub mv: Move,
    pub visits: u32,
}

pub(crate) struct Leaf {
    pub game: Game,
    pub moves: Vec<Move>,
    path: Vec<usize>,
}

pub(crate) struct Search {
    tree: Tree,
    path: Vec<usize>,
}

impl Search {
    pub fn new() -> Self {
        Self {
            tree: Tree::new(),
            path: Vec::new(),
        }
    }

    pub(crate) fn advance_root(&mut self, played: Move) {
        self.tree.advance_root(played);
        self.path.clear();
    }

    /// Reserve up to `limit` leaves for evaluation and return the number collected.
    pub fn collect_leaves(
        &mut self,
        game: &Game,
        budget: NonZeroU32,
        settings: &SearchSettings,
        limit: usize,
        mut collect: impl FnMut(Leaf),
    ) -> usize {
        for count in 0..limit {
            let Some(leaf) = self.next_leaf(game, budget, settings) else {
                return count;
            };
            collect(leaf);
        }
        limit
    }

    /// Advance through terminal simulations until there is an evaluation to do.
    pub fn next_leaf(
        &mut self,
        game: &Game,
        budget: NonZeroU32,
        settings: &SearchSettings,
    ) -> Option<Leaf> {
        while self.tree.committed_visits() < budget.get() {
            self.path.clear();
            let mut position = game.clone();
            let mut index = 0;
            let value = loop {
                self.path.push(index);
                match self.tree.state(index) {
                    NodeState::Branch(children) => {
                        index = self.tree.select(index, children.clone(), settings)?;
                        position.play_legal(self.tree.move_at(index));
                    }
                    NodeState::Terminal(value) => break *value,
                    NodeState::Pending => return None,
                    NodeState::Unexpanded => {
                        let moves = position.legal_moves();
                        if let Some(outcome) = position.outcome_with_moves(&moves) {
                            let value = match outcome {
                                Outcome::Draw => 0.0,
                                Outcome::Win(color) if color == position.turn() => 1.0,
                                Outcome::Win(_) => -1.0,
                            };
                            self.tree.mark_terminal(index, value);
                            break value;
                        }
                        self.tree.reserve(&self.path);
                        return Some(Leaf {
                            game: position,
                            moves,
                            path: std::mem::take(&mut self.path),
                        });
                    }
                }
            };
            self.tree.backup(&self.path, value, f32::from(value == 0.0));
        }
        None
    }

    pub fn evaluate(
        &mut self,
        leaf: Leaf,
        value: f32,
        draw: f32,
        priors: &[f32],
        policy_temperature: f32,
    ) {
        self.tree.complete(
            &leaf.path,
            leaf.moves,
            value,
            draw,
            priors,
            policy_temperature,
        );
        self.path = leaf.path;
    }

    pub fn best_move(&self, rule: RootMove) -> Move {
        self.tree.best_move(rule)
    }

    pub fn choose_move(&self, temperature: f64, rule: RootMove, rng: &mut impl Rng) -> Move {
        self.tree.choose_move(temperature, rule, rng)
    }

    pub(crate) fn committed_visits(&self) -> u32 {
        self.tree.committed_visits()
    }

    pub fn root_value(&self) -> f32 {
        self.tree.root_value()
    }

    pub fn root_draw(&self) -> f32 {
        self.tree.root_draw()
    }

    pub fn visits(&self) -> impl DoubleEndedIterator<Item = MoveVisits> + '_ {
        self.tree.visits()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::{FirstPlay, PendingValue};
    pub(super) fn settings(exploration: f32) -> SearchSettings {
        SearchSettings {
            root_move: RootMove::Visits {},
            exploration,
            root_exploration: exploration,
            first_play: FirstPlay::Zero {},
            pending_value: PendingValue::Loss { amount: 1.0 },
            policy_temperature: 1.0,
            reuse_subtree: true,
        }
    }

    #[test]
    fn a_root_prior_guides_the_first_visit_without_using_the_budget() {
        let game = Game::default();
        let budget = NonZeroU32::new(1).unwrap();
        let mut search = Search::new();
        let root = search.next_leaf(&game, budget, &settings(1.4)).unwrap();
        let mut priors = vec![0.; root.moves.len()];
        *priors.last_mut().unwrap() = 1.;
        let expected = *root.moves.last().unwrap();
        search.evaluate(root, 0., 0.5, &priors, 1.0);
        let child = search.next_leaf(&game, budget, &settings(1.4)).unwrap();
        let priors = vec![1. / child.moves.len() as f32; child.moves.len()];
        search.evaluate(child, 0., 0.5, &priors, 1.0);
        assert!(search.next_leaf(&game, budget, &settings(1.4)).is_none());
        let visited: Vec<_> = search.visits().filter(|entry| entry.visits != 0).collect();
        assert_eq!(visited.len(), 1);
        assert_eq!(visited[0].mv, expected);
        assert_eq!(visited[0].visits, 1);
    }

    #[test]
    fn search_prefers_mate_with_a_neutral_evaluator() {
        let mut game = Game::default();
        for name in ["f2f3", "e7e5", "g2g4"] {
            let mv = game
                .legal_moves()
                .into_iter()
                .find(|mv| mv.to_string() == name)
                .unwrap();
            assert!(game.play(mv));
        }

        let budget = NonZeroU32::new(128).unwrap();
        let mut search = Search::new();
        while let Some(leaf) = search.next_leaf(&game, budget, &settings(1.4)) {
            let priors = vec![1. / leaf.moves.len() as f32; leaf.moves.len()];
            search.evaluate(leaf, 0., 0.5, &priors, 1.0);
        }
        let visits: Vec<_> = search.visits().collect();
        assert_eq!(
            visits.iter().map(|entry| entry.visits).sum::<u32>(),
            budget.get()
        );
        let best = visits.into_iter().max_by_key(|entry| entry.visits).unwrap();
        assert_eq!(best.mv.to_string(), "d8h4");
    }
}
