use candle_core::Device;
use rand::{SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;

use crate::{
    batch::Batch,
    config::TrainingConfig,
    data::{Dataset, Result},
};

pub struct TrainingPlan<'a> {
    pub datasets: &'a [Dataset],
    pub held_out: &'a Dataset,
    pub steps: usize,
}

impl<'a> TrainingPlan<'a> {
    pub fn new(config: &TrainingConfig, datasets: &'a [Dataset]) -> Result<Self> {
        let held_out = datasets
            .get(config.evaluation_index()?)
            .ok_or("missing evaluation dataset")?;
        let positions = datasets.iter().map(|s| s.train.len()).sum();
        let steps = common_steps(positions, config.batch_size.get(), config.epochs)?;
        Ok(Self {
            datasets,
            held_out,
            steps,
        })
    }

    pub fn batches(
        &self,
        config: &TrainingConfig,
        model: chess_network::ModelConfig,
        seed: u64,
        device: &Device,
    ) -> impl Iterator<Item = candle_core::Result<Batch>> {
        let rows = self.datasets.iter().flat_map(|s| &s.train).collect();
        shuffled_batches(
            rows,
            config.batch_size.get(),
            self.steps,
            seed,
            move |batch| Batch::training(batch, device, config, model),
        )
    }
}

fn common_steps(positions: usize, batch: usize, epochs: f64) -> Result<usize> {
    let steps = (epochs * positions.div_ceil(batch) as f64).floor();
    if !(1.0..usize::MAX as f64).contains(&steps) {
        return Err("epochs must schedule at least one batch and fit in usize".into());
    }
    Ok(steps as usize)
}

fn shuffled_batches<T, U>(
    mut rows: Vec<&T>,
    batch: usize,
    steps: usize,
    seed: u64,
    mut make: impl FnMut(&[&T]) -> U,
) -> impl Iterator<Item = U> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut offset = rows.len();
    (0..steps).map(move |_| {
        if offset == rows.len() {
            rows.shuffle(&mut rng);
            offset = 0;
        }
        let from = offset;
        offset = (from + batch).min(rows.len());
        make(&rows[from..offset])
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn each_pass_uses_each_position_once(
            count in 1usize..256, batch in 1usize..64, quarter_passes in 1usize..=16, seed in any::<u64>(),
        ) {
            let rows: Vec<_> = (0..count).collect();
            let batches = count.div_ceil(batch);
            let steps = common_steps(count, batch, quarter_passes as f64 / 4.);
            let expected = batches * quarter_passes / 4;
            if expected == 0 {
                prop_assert!(steps.is_err());
                return Ok(());
            }
            let steps = steps.unwrap();
            prop_assert_eq!(steps, expected);
            let order: Vec<_> = shuffled_batches(rows.iter().collect(), batch, steps, seed, |r| {
                r.iter().map(|&&n| n).collect::<Vec<_>>()
            }).collect();
            prop_assert_eq!(order.len(), steps);
            for pass in order.chunks(batches) {
                let mut sampled: Vec<_> = pass.iter().flatten().copied().collect();
                prop_assert_eq!(sampled.len(), count.min(batch * pass.len()));
                sampled.sort_unstable();
                sampled.dedup();
                prop_assert_eq!(sampled.len(), count.min(batch * pass.len()));
            }
        }
    }
}
