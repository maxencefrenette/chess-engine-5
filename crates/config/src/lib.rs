use std::{error::Error, fs, marker::PhantomData};

pub use chess_config_derive::{TomlConfig, toml_config};
use serde::de::DeserializeOwned;
use toml::{Table, Value};

/// A TOML table that replaces the supplied fields of a baseline config.
#[derive(serde::Deserialize)]
#[serde(transparent)]
pub struct PartialConfig<T> {
    fields: Table,
    #[serde(skip)]
    config_type: PhantomData<T>,
}

impl<T: TomlConfig + serde::Serialize> PartialConfig<T> {
    pub fn apply(self, baseline: &T) -> Result<T, Box<dyn Error>> {
        let mut fields = Table::try_from(baseline)?;
        fields.extend(self.fields);
        Ok(fields.try_into()?)
    }
}

pub fn repo_config_path(name: &str) -> String {
    format!("{}/../../config/{name}", env!("CARGO_MANIFEST_DIR"))
}

#[derive(clap::Args)]
pub struct ConfigArgs {
    /// Path to the TOML configuration.
    #[arg(long, global = true, value_name = "PATH")]
    pub config: Option<String>,
    /// Override a configuration field. May be repeated.
    #[arg(long, global = true, value_name = "KEY=VALUE")]
    pub set: Vec<String>,
}

impl ConfigArgs {
    pub fn load<T: TomlConfig>(&self, default: &str) -> Result<T, Box<dyn Error>> {
        T::from_overrides(self.config.as_deref().unwrap_or(default), &self.set)
    }
}

pub trait TomlConfig: DeserializeOwned {
    fn from_repo_file(name: &str) -> Result<Self, Box<dyn Error>> {
        Self::from_file(&repo_config_path(name))
    }

    fn from_file(path: &str) -> Result<Self, Box<dyn Error>> {
        Self::from_overrides(path, &[])
    }

    fn from_overrides(path: &str, overrides: &[String]) -> Result<Self, Box<dyn Error>> {
        let text = fs::read_to_string(path).map_err(|error| format!("{path}: {error}"))?;
        let mut config: Value =
            toml::from_str(&text).map_err(|error| format!("{path}: {error}"))?;
        for entry in overrides {
            let (key, raw) = entry.split_once('=').ok_or("--set needs KEY=VALUE")?;
            let target = config_field(&mut config, key)
                .ok_or_else(|| format!("unknown config key {key}"))?;
            *target = if target.is_str() {
                Value::String(raw.into())
            } else {
                let mut parsed: Table = toml::from_str(&format!("value = {raw}"))
                    .map_err(|error| format!("invalid override for {key}: {error}"))?;
                if parsed.len() != 1 {
                    return Err(format!("override for {key} must contain one TOML value").into());
                }
                parsed.remove("value").ok_or("missing override value")?
            };
        }
        config
            .try_into()
            .map_err(|error| format!("{path}: {error}").into())
    }
}

fn config_field<'a>(config: &'a mut Value, key: &str) -> Option<&'a mut Value> {
    key.split('.').try_fold(config, |node, part| match node {
        Value::Array(items) => items.get_mut(part.parse::<usize>().ok()?),
        _ => node.get_mut(part),
    })
}

#[derive(clap::Args, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct RunArgs {
    #[arg(long, default_value = "cuda")]
    pub device: DeviceConfig,
    /// Random when omitted. TOML integers must fit in i64.
    #[arg(
        long,
        default_value_t = rand::random_range(0..=i64::MAX as u64),
        hide_default_value = true,
        value_parser = clap::value_parser!(u64).range(..=i64::MAX as u64)
    )]
    pub seed: u64,
}

#[derive(clap::Args)]
pub struct OutputArgs {
    #[command(flatten)]
    pub run: RunArgs,
    #[arg(long)]
    pub output_dir: std::path::PathBuf,
}

#[derive(Clone, Copy, PartialEq, Eq, serde::Deserialize, serde::Serialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum DeviceConfig {
    Cpu,
    Cuda,
}

impl TryFrom<DeviceConfig> for candle_core::Device {
    type Error = candle_core::Error;

    fn try_from(config: DeviceConfig) -> Result<Self, Self::Error> {
        match config {
            DeviceConfig::Cpu => Ok(Self::Cpu),
            DeviceConfig::Cuda => Self::new_cuda(0),
        }
    }
}

impl std::fmt::Display for DeviceConfig {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
        })
    }
}

pub use chess_config_derive::Compare;

/// A behavior flag describes which computation consumes the changed setting.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Effects {
    pub training: bool,
    pub inference: bool,
    pub changes_loss: bool,
    pub training_speed: bool,
    pub inference_speed: bool,
}

impl Effects {
    pub fn include(&mut self, other: Self) {
        self.training |= other.training;
        self.inference |= other.inference;
        self.changes_loss |= other.changes_loss;
        self.training_speed |= other.training_speed;
        self.inference_speed |= other.inference_speed;
    }
}

pub trait Compare {
    const TRAINING: bool;
    const INFERENCE: bool;
    fn effects(&self, other: &Self) -> Effects;
}

/// Preserve the configured game and training stream order across TOML round trips.
pub type Sources<T> = indexmap::IndexMap<String, T>;

impl<T: Compare> Compare for Sources<T> {
    const TRAINING: bool = T::TRAINING;
    const INFERENCE: bool = T::INFERENCE;

    fn effects(&self, other: &Self) -> Effects {
        let mut effects = Effects::default();
        for (name, left) in self {
            if let Some(right) = other.get(name) {
                effects.include(left.effects(right));
            }
        }
        if self.keys().ne(other.keys()) {
            effects.training |= T::TRAINING;
            effects.training_speed |= T::TRAINING;
            effects.inference |= T::INFERENCE;
            effects.inference_speed |= T::INFERENCE;
        }
        effects
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indexed_override_changes_only_the_selected_entry() -> Result<(), Box<dyn Error>> {
        let mut config: Value = toml::from_str("items = [{n=1}, {n=2}]")?;
        *config_field(&mut config, "items.1.n").unwrap() = Value::Integer(3);
        assert_eq!(config, toml::from_str("items = [{n=1}, {n=3}]")?);
        assert!(config_field(&mut config, "items.2.n").is_none());
        Ok(())
    }
}
