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

pub trait TomlConfig: DeserializeOwned {
    fn from_repo_file(name: &str) -> Result<Self, Box<dyn Error>> {
        Self::from_file(&repo_config_path(name))
    }

    fn from_file(path: &str) -> Result<Self, Box<dyn Error>> {
        Self::load(path, std::iter::empty())
    }

    fn load(default: &str, mut args: impl Iterator<Item = String>) -> Result<Self, Box<dyn Error>> {
        let mut path = None;
        let mut overrides = Vec::new();
        while let Some(flag) = args.next() {
            match flag.as_str() {
                "--config" if path.is_none() => {
                    path = Some(args.next().ok_or("--config needs a path")?)
                }
                "--set" => overrides.push(args.next().ok_or("--set needs KEY=VALUE")?),
                _ => return Err(format!("unexpected argument {flag}").into()),
            }
        }
        let path = path.as_deref().unwrap_or(default);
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

#[derive(Clone, Copy, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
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
