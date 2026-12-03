use rand::{SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;

pub(crate) struct Source<'a, T> {
    pub rows: &'a [T],
    pub steps: usize,
    pub positions_seen: usize,
    batch_size: usize,
}

impl<'a, T> Source<'a, T> {
    pub fn new(rows: &'a [T], epochs: f64, batch_size: usize) -> Result<Self, &'static str> {
        let steps_per_epoch = rows.len().div_ceil(batch_size);
        let steps = (epochs * steps_per_epoch as f64).floor();
        if !(1.0..usize::MAX as f64).contains(&steps) {
            return Err("epochs must schedule at least one batch and fit in usize");
        }
        let steps = steps as usize;
        let tail = (steps % steps_per_epoch) * batch_size;
        let positions_seen = (steps / steps_per_epoch)
            .checked_mul(rows.len())
            .and_then(|full| full.checked_add(tail))
            .ok_or("training position count overflow")?;
        Ok(Self {
            rows,
            steps,
            positions_seen,
            batch_size,
        })
    }

    pub fn batch_sizes(&self) -> impl Iterator<Item = usize> {
        self.rows
            .chunks(self.batch_size)
            .map(<[T]>::len)
            .cycle()
            .take(self.steps)
    }

    fn passes(&self) -> usize {
        self.positions_seen.div_ceil(self.rows.len())
    }
}

fn shuffled<T>(rows: &[T], mut rng: ChaCha8Rng) -> impl Iterator<Item = &T> {
    let mut rows: Vec<_> = rows.iter().collect();
    let mut next = rows.len();
    std::iter::repeat_with(move || {
        if next == rows.len() {
            rows.shuffle(&mut rng);
            next = 0;
        }
        let row = rows[next];
        next += 1;
        row
    })
}

/// Spread each source's presentations across the run, shuffling individual examples each round.
pub(crate) fn examples<'a, T>(sources: &[Source<'a, T>], seed: u64) -> impl Iterator<Item = &'a T> {
    let rounds = sources.iter().map(Source::passes).max().unwrap_or(0);
    let mut mix_rng = ChaCha8Rng::seed_from_u64(seed);
    mix_rng.set_stream(u64::MAX);
    let mut streams: Vec<_> = sources
        .iter()
        .enumerate()
        .map(|(i, source)| {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            rng.set_stream(i as u64);
            (source.positions_seen, shuffled(source.rows, rng))
        })
        .collect();
    (0..rounds).flat_map(move |round| {
        let mut rows = Vec::new();
        for (count, stream) in &mut streams {
            let through = |n: usize| (n as u128 * *count as u128 / rounds as u128) as usize;
            rows.extend(stream.take(through(round + 1) - through(round)));
        }
        if streams.len() > 1 {
            rows.shuffle(&mut mix_rng);
        }
        rows
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_epoch_mixes_both_sources_and_visits_every_row_once() {
        let rows: Vec<_> = (0..104).collect();
        let sources = [
            Source::new(&rows[..67], 3., 16).unwrap(),
            Source::new(&rows[67..], 3., 16).unwrap(),
        ];
        let mut order = examples(&sources, 42);
        for _ in 0..3 {
            let mut epoch: Vec<_> = order.by_ref().take(104).copied().collect();
            assert!(
                epoch
                    .chunks_exact(16)
                    .all(|batch| batch.iter().any(|&i| i < 67) && batch.iter().any(|&i| i >= 67))
            );
            epoch.sort_unstable();
            assert_eq!(epoch, rows);
        }
        assert_eq!(order.next(), None);
    }

    #[test]
    fn unequal_epochs_spread_fractional_source_across_the_run() {
        let rows: Vec<_> = (0..18).collect();
        assert!(Source::new(&rows[..13], 0.25, 8).is_err());
        let sources = [
            Source::new(&rows[..13], 2.75, 8).unwrap(),
            Source::new(&rows[13..], 4., 8).unwrap(),
        ];
        let sizes: Vec<_> = sources.iter().flat_map(Source::batch_sizes).collect();
        assert_eq!(sizes, [8, 5, 8, 5, 8, 5, 5, 5, 5]);
        let mut order = examples(&sources, 42);
        let mut visits = [0; 18];
        for low in [8, 9, 8, 9] {
            let round: Vec<_> = order.by_ref().take(low + 5).copied().collect();
            assert_eq!(round.iter().filter(|&&i| i < 13).count(), low);
            for i in round {
                visits[i] += 1;
            }
        }
        visits[..13].sort_unstable();
        assert_eq!(visits[..5], [2; 5]);
        assert_eq!(visits[5..13], [3; 8]);
        assert_eq!(visits[13..], [4; 5]);
        assert_eq!(order.next(), None);
    }
}
