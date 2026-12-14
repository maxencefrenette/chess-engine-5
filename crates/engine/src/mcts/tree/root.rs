use super::{NodeState, Tree};
use crate::{chess::Move, mcts::MoveVisits, settings::RootMove};
use rand::Rng;
use std::ops::Range;

impl Tree {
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

    /// Resolve ties in the temperature-zero move ranking by legal move order.
    pub(in crate::mcts) fn best_move(&self, rule: RootMove) -> Move {
        let most_visited = || {
            self.root_children()
                .rev()
                .max_by_key(|&i| self.nodes[i].visits)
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
                .negamax(
                    self.root_children(),
                    depth.get(),
                    blend,
                    min_visit_fraction,
                    uncertainty,
                )
                .map_or_else(most_visited, |(index, _)| index),
        };
        self.move_at(index)
    }

    pub(in crate::mcts) fn choose_move(
        &self,
        temperature: f64,
        rule: RootMove,
        rng: &mut impl Rng,
    ) -> Move {
        if temperature == 1.0 {
            let mut ticket = rng.random_range(0..self.nodes[0].visits);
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

    fn root_children(&self) -> Range<usize> {
        let NodeState::Branch(children) = &self.nodes[0].state else {
            unreachable!("root must be expanded");
        };
        children.clone()
    }

    pub(in crate::mcts) fn visits(&self) -> impl DoubleEndedIterator<Item = MoveVisits> + '_ {
        self.root_children().map(|index| MoveVisits {
            mv: self.move_at(index),
            visits: self.nodes[index].visits,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::Node;
    use super::*;
    use crate::chess::Game;
    use std::num::NonZeroUsize;
    #[test]
    fn highest_value_choice_requires_sufficient_visits() {
        let mut tree = Tree::new();
        tree.nodes[0].state = NodeState::Branch(1..4);
        tree.moves = Game::default().legal_moves()[..3].to_vec();
        for (visits, value_sum) in [(20, 0.), (10, -5.), (1, -1.)] {
            tree.nodes.push(Node {
                visits,
                value_sum,
                ..Node::default()
            });
        }
        assert_eq!(tree.best_move(RootMove::Visits {}), tree.moves[0]);
        for (min_visit_fraction, expected) in [(0.5, 1), (0.75, 0)] {
            assert_eq!(
                tree.best_move(RootMove::Negamax {
                    depth: NonZeroUsize::MIN,
                    blend: 0.7,
                    min_visit_fraction,
                    uncertainty: 0.0,
                }),
                tree.moves[expected]
            );
        }
    }

    #[test]
    fn negamax_accounts_for_the_opponents_reply_and_our_response() {
        let mut tree = Tree::new();
        tree.moves = Game::default().legal_moves()[..7].to_vec();
        tree.nodes[0].state = NodeState::Branch(1..3);
        for (visits, value_sum, state) in [
            (20, -4., NodeState::Branch(3..5)),
            (20, -2., NodeState::Branch(7..8)),
            (6, -3., NodeState::Branch(5..7)),
            (13, 6., NodeState::Unexpanded),
            (1, -1., NodeState::Terminal(-1.)),
            (4, 4., NodeState::Terminal(1.)),
            (0, 0., NodeState::Unexpanded),
        ] {
            tree.nodes.push(Node {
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
                tree.best_move(RootMove::Negamax {
                    depth: NonZeroUsize::new(depth).unwrap(),
                    blend,
                    min_visit_fraction,
                    uncertainty: 0.0,
                }),
                tree.moves[expected]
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
            ..Tree::new()
        };
        assert_eq!(tree.negamax(0..2, 1, 0.0, 0.25, 0.0).unwrap().0, 1);
        assert_eq!(tree.negamax(0..2, 1, 0.0, 0.25, 1.0).unwrap().0, 0);
        tree.nodes[1].draw_sum = 18.75;
        assert_eq!(tree.negamax(0..2, 1, 0.0, 0.25, 1.0).unwrap().0, 1);
    }
}
