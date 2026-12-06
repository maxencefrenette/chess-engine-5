use std::{num::NonZeroU32, ops::Range};

use crate::chess::{Game, Move, Outcome};

use crate::settings::{FirstPlay, PendingValue, RootMove, SearchSettings};
use rand::Rng;

#[derive(Clone, Copy, Debug)]
pub struct MoveVisits {
    pub mv: Move,
    pub visits: u32,
}

#[derive(Default)]
struct Node {
    visits: u32,
    pending: u32,
    prior: f32,
    value_sum: f32,
    draw_sum: f32,
    state: NodeState,
}

#[derive(Default)]
enum NodeState {
    #[default]
    Unexpanded,
    Pending,
    Terminal(f32),
    Branch(Range<usize>),
}

#[derive(Default)]
struct Tree {
    nodes: Vec<Node>,
    moves: Vec<Move>,
}

impl Tree {
    fn expand(&mut self, index: usize, moves: Vec<Move>, priors: &[f32], policy_temperature: f32) {
        let start = self.nodes.len();
        self.nodes.resize_with(start + moves.len(), Node::default);
        assert_eq!(moves.len(), priors.len());
        for (child, &prior) in self.nodes[start..].iter_mut().zip(priors) {
            child.prior = prior;
        }
        if policy_temperature != 1.0 {
            let children = &mut self.nodes[start..];
            // Rescale before exponentiation so at least one move retains unit weight.
            let max = priors.iter().copied().fold(0.0_f32, f32::max);
            let mut sum = 0.0;
            for child in &mut *children {
                child.prior = (child.prior / max).powf(policy_temperature.recip());
                sum += child.prior;
            }
            for child in children {
                child.prior /= sum;
            }
        }
        self.moves.extend(moves);
        let children = start..self.nodes.len();
        self.nodes[index].state = NodeState::Branch(children);
    }

    fn select(
        &self,
        parent: usize,
        children: Range<usize>,
        settings: &SearchSettings,
        root_initial_value: f32,
    ) -> Option<usize> {
        let exploration = if parent == 0 {
            if settings.root_mobility_weight == 0. {
                settings.root_exploration
            } else {
                let mobility = (children.len() as f32 / 32.).sqrt().clamp(0.5, 1.5);
                settings.root_exploration * (1. + settings.root_mobility_weight * (mobility - 1.))
            }
        } else {
            settings.exploration
        };
        let parent = &self.nodes[parent];
        let parent_scale = exploration * ((parent.visits + parent.pending).max(1) as f32).sqrt();
        let first_play = match settings.first_play {
            FirstPlay::Zero {} => 0.0,
            FirstPlay::Parent { reduction } => {
                let q = if parent.visits == 0 {
                    root_initial_value
                } else {
                    parent.value_sum / parent.visits as f32
                };
                (q - reduction).max(-1.0)
            }
        };
        children
            .filter(|&child| !matches!(self.nodes[child].state, NodeState::Pending))
            .max_by(|&left, &right| {
                self.score(left, settings, parent_scale, first_play)
                    .total_cmp(&self.score(right, settings, parent_scale, first_play))
                    .then_with(|| right.cmp(&left))
            })
    }

    fn score(
        &self,
        child: usize,
        settings: &SearchSettings,
        parent_scale: f32,
        first_play: f32,
    ) -> f32 {
        let node = &self.nodes[child];
        let visits = node.visits + node.pending;
        let value = if visits == 0 {
            first_play
        } else {
            // Stored child values are from the opponent's perspective.
            match settings.pending_value {
                PendingValue::Loss { amount } => {
                    -(node.value_sum + amount * node.pending as f32) / visits as f32
                }
                PendingValue::Mean {} => -node.value_sum / node.visits as f32,
            }
        };
        value + node.prior * parent_scale / (1.0 + visits as f32)
    }

    fn backup(&mut self, path: &[usize], mut value: f32, draw: f32) {
        for &index in path.iter().rev() {
            self.nodes[index].visits += 1;
            self.nodes[index].value_sum += value;
            self.nodes[index].draw_sum += draw;
            value = -value;
        }
    }

    /// Return the best eligible move and its value for the player to move.
    /// Depth one ranks MCTS means. Each further ply blends in the best reply.
    fn negamax(
        &self,
        children: Range<usize>,
        depth: usize,
        blend: f32,
        min_visit_fraction: f32,
        uncertainty: f32,
    ) -> Option<(usize, f32)> {
        let leader_visits = self.nodes[children.clone()]
            .iter()
            .map(|n| n.visits)
            .max()?;
        let minimum = ((leader_visits as f32 * min_visit_fraction).ceil() as u32).max(1);
        children
            .rev()
            .filter(|&i| self.nodes[i].visits >= minimum)
            .map(|i| {
                let node = &self.nodes[i];
                let mut value = -node.value_sum / node.visits as f32;
                if depth > 1
                    && blend > 0.
                    && let NodeState::Branch(replies) = &node.state
                    && let Some((_, reply)) =
                        self.negamax(replies.clone(), depth - 1, blend, min_visit_fraction, 0.0)
                {
                    value += blend * (-reply - value);
                }
                if uncertainty > 0.0 {
                    let visits = node.visits as f32;
                    let mean = node.value_sum / visits;
                    let variance = (1.0 - node.draw_sum / visits - mean * mean).max(0.0);
                    value -= uncertainty * (variance / visits).sqrt();
                }
                (i, value)
            })
            .max_by(|(a, va), (b, vb)| {
                va.total_cmp(vb)
                    .then_with(|| self.nodes[*a].visits.cmp(&self.nodes[*b].visits))
            })
    }
}

pub(crate) struct Leaf {
    pub game: Game,
    pub moves: Vec<Move>,
    path: Vec<usize>,
}

pub(crate) struct Search {
    root_initial_value: f32,
    tree: Tree,
    path: Vec<usize>,
}

impl Search {
    pub fn new() -> Self {
        Self {
            root_initial_value: 0.0,
            tree: Tree {
                nodes: vec![Node::default()],
                moves: Vec::new(),
            },
            path: Vec::new(),
        }
    }

    /// Promote the played child after all outstanding leaves have been backed up.
    pub(crate) fn advance_root(&mut self, played: Move) {
        let old = &mut self.tree;
        debug_assert_eq!(old.nodes[0].pending, 0);
        // The opponent can play from a position this player never searched.
        if matches!(old.nodes[0].state, NodeState::Unexpanded) {
            return;
        }
        let NodeState::Branch(children) = &old.nodes[0].state else {
            unreachable!("played root must be expanded");
        };
        let child = children
            .clone()
            .find(|&i| old.moves[i - 1] == played)
            .expect("played root move");
        // Compact just this subtree, preserving the order of each node's children.
        let mut nodes = vec![std::mem::take(&mut old.nodes[child])];
        let mut moves = Vec::new();
        let mut index = 0;
        while index < nodes.len() {
            let start = nodes.len();
            if let NodeState::Branch(children) = &mut nodes[index].state {
                let previous = children.clone();
                *children = start..start + previous.len();
                moves.extend_from_slice(&old.moves[previous.start - 1..previous.end - 1]);
                nodes.extend(old.nodes[previous].iter_mut().map(std::mem::take));
            }
            index += 1;
        }
        // A root counts only outgoing visits. Exclude its own initial network
        // evaluation and reconstruct WDL in the new side-to-move perspective.
        if let NodeState::Branch(children) = &nodes[0].state {
            let mut visits = 0;
            let mut value_sum = 0.;
            let mut draw_sum = 0.;
            for child in &nodes[children.clone()] {
                visits += child.visits;
                value_sum -= child.value_sum;
                draw_sum += child.draw_sum;
            }
            let root = &mut nodes[0];
            self.root_initial_value = root.value_sum / root.visits as f32;
            root.visits = visits;
            root.value_sum = value_sum;
            root.draw_sum = draw_sum;
        }
        self.tree = Tree { nodes, moves };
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
        while self.tree.nodes[0].visits + self.tree.nodes[0].pending < budget.get() {
            self.path.clear();
            let mut position = game.clone();
            let mut index = 0;
            let value = loop {
                self.path.push(index);
                match &self.tree.nodes[index].state {
                    NodeState::Branch(children) => {
                        index = self.tree.select(
                            index,
                            children.clone(),
                            settings,
                            self.root_initial_value,
                        )?;
                        position.play_legal(self.tree.moves[index - 1]);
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
                            self.tree.nodes[index].state = NodeState::Terminal(value);
                            break value;
                        }
                        self.tree.nodes[index].state = NodeState::Pending;
                        for &node in &self.path {
                            self.tree.nodes[node].pending += 1;
                        }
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
        let index = *leaf.path.last().expect("a leaf has a path");
        for &node in &leaf.path {
            self.tree.nodes[node].pending -= 1;
        }
        self.tree
            .expand(index, leaf.moves, priors, policy_temperature);
        if index == 0 {
            self.root_initial_value = value;
        } else {
            self.tree.backup(&leaf.path, value, draw);
        }
        self.path = leaf.path;
    }

    /// Resolve ties in the temperature-zero move ranking by legal move order.
    pub fn best_move(&self, rule: RootMove) -> Move {
        let most_visited = || {
            self.root_children()
                .rev()
                .max_by_key(|&i| self.tree.nodes[i].visits)
                .unwrap()
        };
        let index = match rule {
            RootMove::Visits {} => most_visited(),
            RootMove::Negamax {
                depth,
                blend,
                min_visit_fraction,
                uncertainty,
            } => self
                .tree
                .negamax(
                    self.root_children(),
                    depth.get(),
                    blend,
                    min_visit_fraction,
                    uncertainty,
                )
                .map_or_else(most_visited, |(index, _)| index),
        };
        self.tree.moves[index - 1]
    }

    pub fn choose_move(&self, temperature: f64, rule: RootMove, rng: &mut impl Rng) -> Move {
        if temperature == 1.0 {
            let mut ticket = rng.random_range(0..self.tree.nodes[0].visits);
            for entry in self.visits() {
                if ticket < entry.visits {
                    return entry.mv;
                }
                ticket -= entry.visits;
            }
            unreachable!("root visits sum to the search budget");
        }

        if temperature == 0.0 {
            return self.best_move(rule);
        }
        let best = self
            .visits()
            .rev()
            .max_by_key(|entry| entry.visits)
            .unwrap();

        // Scaling by the maximum keeps at least one weight at 1, even at low temperatures.
        let weight = |visits| {
            if visits == best.visits {
                1.0
            } else {
                (f64::from(visits) / f64::from(best.visits)).powf(temperature.recip())
            }
        };
        let total: f64 = self.visits().map(|entry| weight(entry.visits)).sum();
        let mut ticket = rng.random_range(0.0..total);
        for entry in self.visits() {
            ticket -= weight(entry.visits);
            if ticket < 0.0 {
                return entry.mv;
            }
        }
        best.mv
    }

    pub fn root_value(&self) -> f32 {
        let root = &self.tree.nodes[0];
        root.value_sum / root.visits as f32
    }

    pub fn root_draw(&self) -> f32 {
        let root = &self.tree.nodes[0];
        root.draw_sum / root.visits as f32
    }

    fn root_children(&self) -> Range<usize> {
        let NodeState::Branch(children) = &self.tree.nodes[0].state else {
            unreachable!("root must be expanded");
        };
        children.clone()
    }

    pub fn visits(&self) -> impl DoubleEndedIterator<Item = MoveVisits> + '_ {
        self.root_children().map(|index| MoveVisits {
            mv: self.tree.moves[index - 1],
            visits: self.tree.nodes[index].visits,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::num::NonZeroUsize;

    fn settings(exploration: f32) -> SearchSettings {
        SearchSettings {
            root_move: RootMove::Visits {},
            exploration,
            root_exploration: exploration,
            root_mobility_weight: 0.,
            first_play: FirstPlay::Zero {},
            pending_value: PendingValue::Loss { amount: 1.0 },
            policy_temperature: 1.0,
            reuse_subtree: true,
        }
    }

    #[test]
    fn root_exploration_changes_only_root_selection() {
        let mut tree = Tree::default();
        tree.nodes.resize_with(4, Node::default);
        tree.nodes[2].visits = 1;
        tree.nodes[2].value_sum = -0.5;
        tree.nodes[3].prior = 1.;
        let mut settings = settings(3.);
        settings.root_exploration = 0.25;
        assert_eq!(tree.select(0, 2..4, &settings, 0.), Some(2));
        assert_eq!(tree.select(1, 2..4, &settings, 0.), Some(3));

        settings.root_exploration = 0.75;
        assert_eq!(tree.select(0, 2..4, &settings, 0.), Some(3));
        settings.root_mobility_weight = 1.;
        assert_eq!(tree.select(0, 2..4, &settings, 0.), Some(2));
        assert_eq!(tree.select(1, 2..4, &settings, 0.), Some(3));
    }

    #[test]
    fn parent_first_play_uses_the_parents_perspective() {
        let mut tree = Tree::default();
        tree.nodes.resize_with(3, Node::default);
        tree.nodes[0].visits = 1;
        tree.nodes[0].value_sum = 0.6;
        tree.nodes[1].visits = 1;
        tree.nodes[1].value_sum = -0.4;
        let mut settings = settings(0.0);
        assert_eq!(tree.select(0, 1..3, &settings, 0.), Some(1));
        settings.first_play = FirstPlay::Parent { reduction: 0.15 };
        assert_eq!(tree.select(0, 1..3, &settings, 0.), Some(2));
        settings.first_play = FirstPlay::Parent { reduction: 0.30 };
        assert_eq!(tree.select(0, 1..3, &settings, 0.), Some(1));
    }

    #[test]
    fn reserving_a_visit_can_keep_the_observed_mean() {
        let mut tree = Tree::default();
        tree.nodes.push(Node {
            visits: 1,
            pending: 1,
            value_sum: -0.5,
            ..Node::default()
        });
        let mut settings = settings(0.);
        assert_eq!(tree.score(0, &settings, 1., 0.), -0.25);
        settings.pending_value = PendingValue::Loss { amount: 0.5 };
        assert_eq!(tree.score(0, &settings, 1., 0.), 0.);
        settings.pending_value = PendingValue::Mean {};
        assert_eq!(tree.score(0, &settings, 1., 0.), 0.5);
    }

    #[test]
    fn highest_value_choice_requires_sufficient_visits() {
        let mut search = Search::new();
        search.tree.nodes[0].state = NodeState::Branch(1..4);
        search.tree.moves = Game::default().legal_moves()[..3].to_vec();
        for (visits, value_sum) in [(20, 0.), (10, -5.), (1, -1.)] {
            search.tree.nodes.push(Node {
                visits,
                value_sum,
                ..Node::default()
            });
        }
        assert_eq!(search.best_move(RootMove::Visits {}), search.tree.moves[0]);
        for (min_visit_fraction, expected) in [(0.5, 1), (0.75, 0)] {
            assert_eq!(
                search.best_move(RootMove::Negamax {
                    depth: NonZeroUsize::MIN,
                    blend: 0.7,
                    min_visit_fraction,
                    uncertainty: 0.0,
                }),
                search.tree.moves[expected]
            );
        }
    }

    #[test]
    fn negamax_accounts_for_the_opponents_reply_and_our_response() {
        let mut search = Search::new();
        search.tree.moves = Game::default().legal_moves()[..7].to_vec();
        search.tree.nodes[0].state = NodeState::Branch(1..3);
        for (visits, value_sum, state) in [
            (20, -4., NodeState::Branch(3..5)),
            (20, -2., NodeState::Branch(7..8)),
            (6, -3., NodeState::Branch(5..7)),
            (13, 6., NodeState::Unexpanded),
            (1, -1., NodeState::Terminal(-1.)),
            (4, 4., NodeState::Terminal(1.)),
            (0, 0., NodeState::Unexpanded),
        ] {
            search.tree.nodes.push(Node {
                visits,
                value_sum,
                state,
                ..Node::default()
            });
        }
        for (depth, blend, min_visit_fraction, expected) in [
            (1, 0.7, 0.25, 0),
            (2, 0.0, 0.25, 0),
            (2, 0.7, 0.25, 1),
            (2, 0.7, 0.75, 0),
            (3, 0.7, 0.25, 0),
        ] {
            assert_eq!(
                search.best_move(RootMove::Negamax {
                    depth: NonZeroUsize::new(depth).unwrap(),
                    blend,
                    min_visit_fraction,
                    uncertainty: 0.0,
                }),
                search.tree.moves[expected]
            );
        }
    }

    #[test]
    fn root_uncertainty_uses_draws_and_visit_counts() {
        let mut tree = Tree {
            nodes: vec![
                Node {
                    visits: 100,
                    value_sum: -20.0,
                    ..Node::default()
                },
                Node {
                    visits: 25,
                    value_sum: -6.25,
                    ..Node::default()
                },
            ],
            ..Tree::default()
        };
        assert_eq!(tree.negamax(0..2, 1, 0.0, 0.25, 0.0).unwrap().0, 1);
        assert_eq!(tree.negamax(0..2, 1, 0.0, 0.25, 1.0).unwrap().0, 0);
        tree.nodes[1].draw_sum = 18.75;
        assert_eq!(tree.negamax(0..2, 1, 0.0, 0.25, 1.0).unwrap().0, 1);
    }

    #[test]
    fn policy_temperature_normalizes_legal_priors() {
        let mut tree = Tree::default();
        tree.nodes.push(Node::default());
        let moves = Game::default().legal_moves()[..2].to_vec();
        tree.expand(0, moves, &[0.8, 0.2], 2.0);
        assert!((tree.nodes[1].prior - 2.0 / 3.0).abs() < 1e-6);
        assert!((tree.nodes[2].prior - 1.0 / 3.0).abs() < 1e-6);
    }

    #[test]
    fn promoting_a_child_preserves_its_subtree_and_backs_up_only_outgoing_visits() {
        let mut game = Game::default();
        let mut search = Search::new();
        let budget = NonZeroU32::new(8).unwrap();
        // Force a single principal variation for the first three simulations.
        for (value, draw) in [(0., 0.), (0.75, 0.125), (0.25, 0.5), (-0.5, 0.25)] {
            let leaf = search.next_leaf(&game, budget, &settings(10.)).unwrap();
            let mut priors = vec![0.; leaf.moves.len()];
            priors[0] = 1.;
            search.evaluate(leaf, value, draw, &priors, 1.0);
        }
        let played = search.best_move(RootMove::Visits {});
        let before = search.tree.nodes.len();
        game.play_legal(played);
        search.advance_root(played);
        assert!(search.tree.nodes.len() < before);
        assert_eq!(search.tree.nodes[0].visits, 2);
        assert_eq!(search.root_value(), (-0.25 - 0.5) / 2.);
        assert_eq!(search.root_draw(), (0.5 + 0.25) / 2.);
        assert_eq!(
            search.visits().map(|v| v.mv).collect::<Vec<_>>(),
            game.legal_moves()
        );
        let mut fresh = 0;
        while let Some(leaf) = search.next_leaf(&game, budget, &settings(1.4)) {
            let priors = vec![1. / leaf.moves.len() as f32; leaf.moves.len()];
            search.evaluate(leaf, 0., 0.5, &priors, 1.0);
            fresh += 1;
        }
        assert_eq!(fresh, 6);
        assert_eq!(search.visits().map(|v| v.visits).sum::<u32>(), 8);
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
    fn backup_changes_score_perspective_and_preserves_draws() {
        let mut tree = Tree::default();
        tree.nodes.resize_with(3, Node::default);
        tree.backup(&[0, 1, 2], 0.25, 0.5);
        for (node, score) in tree.nodes.iter().zip([0.25, -0.25, 0.25]) {
            assert_eq!((node.value_sum, node.draw_sum), (score, 0.5));
        }
        for (fen, q, d) in [
            ("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", 0., 1.),
            ("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1", -1., 0.),
        ] {
            let mut search = Search::new();
            let game = Game::from_fen(fen).unwrap();
            assert!(
                search
                    .next_leaf(&game, NonZeroU32::new(4).unwrap(), &settings(1.4))
                    .is_none()
            );
            assert_eq!((search.root_value(), search.root_draw()), (q, d));
        }
    }

    #[test]
    fn pending_leaves_are_distinct_and_reserve_the_visit_budget() {
        let game = Game::default();
        let budget = NonZeroU32::new(2).unwrap();
        let mut search = Search::new();
        let root = search.next_leaf(&game, budget, &settings(1.4)).unwrap();
        assert!(search.next_leaf(&game, budget, &settings(1.4)).is_none());
        let uniform = |leaf: &Leaf| vec![1.0 / leaf.moves.len() as f32; leaf.moves.len()];
        let priors = uniform(&root);
        search.evaluate(root, 0.0, 0.5, &priors, 1.0);

        let first = search.next_leaf(&game, budget, &settings(1.4)).unwrap();
        let second = search.next_leaf(&game, budget, &settings(1.4)).unwrap();
        assert_ne!(first.path, second.path);
        assert!(search.next_leaf(&game, budget, &settings(1.4)).is_none());
        assert_eq!(search.visits().map(|entry| entry.visits).sum::<u32>(), 0);
        for leaf in [second, first] {
            let priors = uniform(&leaf);
            search.evaluate(leaf, 0.25, 0.5, &priors, 1.0);
        }

        assert!(search.next_leaf(&game, budget, &settings(1.4)).is_none());
        assert_eq!(search.visits().filter(|entry| entry.visits == 1).count(), 2);
        assert!(search.tree.nodes.iter().all(|node| node.pending == 0));
        assert_eq!(search.root_value(), -0.25);
        assert_eq!(search.root_draw(), 0.5);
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
