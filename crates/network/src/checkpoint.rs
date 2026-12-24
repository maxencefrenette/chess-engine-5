use std::{collections::HashMap, fs, io, path::Path};

use candle_core::{Device, Tensor, safetensors};
use candle_nn::VarBuilder;
use serde::{Deserialize, Serialize};

use crate::{InferenceConfig, ModelConfig, Net};

const CONFIG_FILE: &str = "config.toml";
const METRICS_FILE: &str = "metrics.toml";
const WEIGHTS_FILE: &str = "weights.safetensors";

#[derive(Deserialize)]
struct ModelSettings {
    inference: InferenceConfig,
    model: ModelConfig,
}

pub struct Checkpoint {
    tensors: HashMap<String, Tensor>,
    inference: InferenceConfig,
    model: ModelConfig,
}

impl Checkpoint {
    pub fn load(directory: &Path, device: &Device) -> io::Result<Self> {
        let path = directory.join(CONFIG_FILE);
        let text = fs::read_to_string(&path).map_err(|error| {
            io::Error::new(error.kind(), format!("{}: {error}", path.display()))
        })?;
        let config: ModelSettings = toml::from_str(&text)
            .map_err(|error| io::Error::other(format!("{}: {error}", path.display())))?;
        let tensors =
            safetensors::load(directory.join(WEIGHTS_FILE), device).map_err(io::Error::other)?;
        Ok(Self {
            tensors,
            model: config.model,
            inference: config.inference,
        })
    }

    pub fn into_model(self, device: &Device) -> candle_core::Result<Net> {
        Net::new(
            VarBuilder::from_tensors(self.tensors, self.inference.precision.dtype(), device),
            self.model,
        )
    }
}

/// Save network weights and training settings. Publish config last.
pub fn save(
    directory: &Path,
    tensors: HashMap<String, Tensor>,
    recipe: impl Serialize,
    metrics: impl Serialize,
) -> io::Result<()> {
    let config = toml::to_string_pretty(&recipe).map_err(io::Error::other)?;
    let metrics = toml::to_string_pretty(&metrics).map_err(io::Error::other)?;
    fs::create_dir(directory)?;
    safetensors::save(&tensors, directory.join(WEIGHTS_FILE)).map_err(io::Error::other)?;
    fs::write(directory.join(METRICS_FILE), metrics)?;
    fs::write(directory.join(CONFIG_FILE), config)
}
