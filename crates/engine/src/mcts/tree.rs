use crate::{
    chess::Move,
    settings::{FirstPlay, PendingValue, SearchSettings},
};
use std::ops::Range;

mod root;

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
pub(super) enum NodeState {
    #[default]
    Unexpanded,
    Pending,
    Terminal(f32),
    Branch(Range<usize>),
}

pub(super) struct Tree {
    root_initial_value: f32,
    nodes: Vec<Node>,
    moves: Vec<Move>,
}

impl Tree {
    pub(super) fn new() -> Self {
        Self {
            nodes: vec![Node::default()],
            moves: Vec::new(),
            root_initial_value: 0.,
        }
    }

    pub(super) fn committed_visits(&self) -> u32 {
        let root = &self.nodes[0];
        root.visits + root.pending
    }

    pub(super) fn state(&self, index: usize) -> &NodeState {
        &self.nodes[index].state
    }

    pub(super) fn move_at(&self, index: usize) -> Move {
        // Only non-root nodes have an incoming move.
        self.moves[index - 1]
    }

    pub(super) fn mark_terminal(&mut self, index: usize, value: f32) {
        self.nodes[index].state = NodeState::Terminal(value);
    }

    pub(super) fn reserve(&mut self, path: &[usize]) {
        self.nodes[*path.last().unwrap()].state = NodeState::Pending;
        for &index in path {
            self.nodes[index].pending += 1;
        }
    }

    pub(super) fn complete(
        &mut self,
        path: &[usize],
        moves: Vec<Move>,
        value: f32,
        draw: f32,
        priors: &[f32],
        policy_temperature: f32,
    ) {
        let index = *path.last().unwrap();
        for &node in path {
            self.nodes[node].pending -= 1;
        }
        self.expand(index, moves, priors, policy_temperature);
        if index == 0 {
            self.root_initial_value = value;
        } else {
            self.backup(path, value, draw);
        }
    }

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

    pub(super) fn select(
        &self,
        parent: usize,
        children: Range<usize>,
        settings: &SearchSettings,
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
                    self.root_initial_value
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

    pub(super) fn backup(&mut self, path: &[usize], mut value: f32, draw: f32) {
        for &index in path.iter().rev() {
            self.nodes[index].visits += 1;
            self.nodes[index].value_sum += value;
            self.nodes[index].draw_sum += draw;
            value = -value;
        }
    }

    /// Promote the played child after all outstanding leaves have been backed up.
    pub(super) fn advance_root(&mut self, played: Move) {
        debug_assert_eq!(self.nodes[0].pending, 0);
        // The opponent can play from a position this player never searched.
        if matches!(self.nodes[0].state, NodeState::Unexpanded) {
            return;
        }
        let NodeState::Branch(children) = &self.nodes[0].state else {
            unreachable!("played root must be expanded");
        };
        let child = children
            .clone()
            .find(|&i| self.move_at(i) == played)
            .expect("played root move");
        // Compact just this subtree, preserving the order of each node's children.
        let mut nodes = vec![std::mem::take(&mut self.nodes[child])];
        let mut moves = Vec::new();
        let mut index = 0;
        while index < nodes.len() {
            let start = nodes.len();
            if let NodeState::Branch(children) = &mut nodes[index].state {
                let previous = children.clone();
                *children = start..start + previous.len();
                moves.extend_from_slice(&self.moves[previous.start - 1..previous.end - 1]);
                nodes.extend(self.nodes[previous].iter_mut().map(std::mem::take));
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
        self.nodes = nodes;
        self.moves = moves;
    }

    pub(super) fn root_value(&self) -> f32 {
        let root = &self.nodes[0];
        root.value_sum / root.visits as f32
    }

    pub(super) fn root_draw(&self) -> f32 {
        let root = &self.nodes[0];
        root.draw_sum / root.visits as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        chess::Game,
        mcts::{Leaf, Search, tests::settings},
        settings::RootMove,
    };
    use std::num::NonZeroU32;
    #[test]
    fn root_exploration_changes_only_root_selection() {
        let mut tree = Tree::new();
        tree.nodes.resize_with(4, Node::default);
        tree.nodes[2].visits = 1;
        tree.nodes[2].value_sum = -0.5;
        tree.nodes[3].prior = 1.;
        let mut settings = settings(3.);
        settings.root_exploration = 0.25;
        assert_eq!(tree.select(0, 2..4, &settings), Some(2));
        assert_eq!(tree.select(1, 2..4, &settings), Some(3));

        settings.root_exploration = 0.75;
        assert_eq!(tree.select(0, 2..4, &settings), Some(3));
        settings.root_mobility_weight = 1.;
        assert_eq!(tree.select(0, 2..4, &settings), Some(2));
        assert_eq!(tree.select(1, 2..4, &settings), Some(3));
    }

    #[test]
    fn parent_first_play_uses_the_parents_perspective() {
        let mut tree = Tree::new();
        tree.nodes.resize_with(3, Node::default);
        tree.nodes[0].visits = 1;
        tree.nodes[0].value_sum = 0.6;
        tree.nodes[1].visits = 1;
        tree.nodes[1].value_sum = -0.4;
        let mut settings = settings(0.0);
        assert_eq!(tree.select(0, 1..3, &settings), Some(1));
        settings.first_play = FirstPlay::Parent { reduction: 0.15 };
        assert_eq!(tree.select(0, 1..3, &settings), Some(2));
        settings.first_play = FirstPlay::Parent { reduction: 0.30 };
        assert_eq!(tree.select(0, 1..3, &settings), Some(1));
    }

    #[test]
    fn reserving_a_visit_can_keep_the_observed_mean() {
        let mut tree = Tree::new();
        tree.nodes[0] = Node {
            visits: 1,
            pending: 1,
            value_sum: -0.5,
            ..Node::default()
        };
        let mut settings = settings(0.);
        assert_eq!(tree.score(0, &settings, 1., 0.), -0.25);
        settings.pending_value = PendingValue::Loss { amount: 0.5 };
        assert_eq!(tree.score(0, &settings, 1., 0.), 0.);
        settings.pending_value = PendingValue::Mean {};
        assert_eq!(tree.score(0, &settings, 1., 0.), 0.5);
    }

    #[test]
    fn policy_temperature_normalizes_legal_priors() {
        let mut tree = Tree::new();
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
    fn backup_changes_score_perspective_and_preserves_draws() {
        let mut tree = Tree::new();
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
}
