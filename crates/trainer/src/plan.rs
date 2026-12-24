use candle_core::Device;

use crate::{
    batch::Batch,
    config::TrainingConfig,
    data::{Dataset, Result, Row},
    interleave::{self, Source},
};

pub struct TrainingPlan<'a> {
    pub datasets: &'a [Dataset],
    pub held_out: &'a Dataset,
    pub sources: Vec<Source<'a, Row>>,
    pub steps: usize,
}

impl<'a> TrainingPlan<'a> {
    pub fn new(config: &TrainingConfig, datasets: &'a [Dataset]) -> Result<Self> {
        let held_out = datasets
            .get(config.evaluation_index()?)
            .ok_or("missing evaluation dataset")?;
        let mut sources = Vec::with_capacity(datasets.len());
        let mut steps = 0usize;
        for (source, data) in config.sources.values().zip(datasets) {
            let plan = Source::new(&data.train, source.epochs, config.batch_size.get())
                .map_err(|error| format!("dataset {}: {error}", source.dataset.display()))?;
            steps = steps
                .checked_add(plan.steps)
                .ok_or("total optimizer steps overflow")?;
            sources.push(plan);
        }
        Ok(Self {
            datasets,
            held_out,
            sources,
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
        let mut rows = Vec::with_capacity(config.batch_size.get());
        let mut examples = interleave::examples(&self.sources, seed);
        // Each source contributes its batch sizes, including tails. Examples come from the mix.
        self.sources
            .iter()
            .flat_map(Source::batch_sizes)
            .map(move |size| {
                rows.clear();
                rows.extend(examples.by_ref().take(size));
                assert_eq!(rows.len(), size);
                Batch::training(&rows, device, config, model)
            })
    }
}
