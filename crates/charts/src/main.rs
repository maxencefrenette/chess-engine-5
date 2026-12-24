use chess_charts::{Calibration, Gauntlet, Result};
use chess_config::TomlConfig;
use serde::de::DeserializeOwned;
use std::{env, path::Path};

const USAGE: &str = "usage: chess-charts TYPE [model|search] OUTPUT.svg X_LABEL INPUT.csv

TYPE               CSV columns
nelo-numeric       x,nelo,lower,upper
nelo-categorical   label,nelo,lower,upper
loss-numeric       x,loss
loss-categorical   label,loss

Numeric x values must be finite. Categories follow CSV order.
For nElo, specify model or search and supply match-only 95% bounds.
Model adds training variance for one run against a fixed checkpoint.
Search retains the supplied bounds. For single-run total loss, charts use
approximate 95% bounds of loss ± 1.96 × loss_stddev from config/eval-model.toml.";

fn read_csv<T: DeserializeOwned>(path: &str) -> Result<Vec<T>> {
    let mut reader = csv::Reader::from_path(path)?;
    Ok(reader.deserialize().collect::<csv::Result<_>>()?)
}

fn run() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let args: Vec<_> = args.iter().map(String::as_str).collect();
    let calibration = || Calibration::from_repo_file("eval-model.toml");
    match args.as_slice() {
        [] | ["--help"] => {
            println!("{USAGE}");
            Ok(())
        }
        [
            kind @ ("nelo-numeric" | "nelo-categorical"),
            mode,
            output,
            label,
            input,
        ] => {
            let gauntlet = match *mode {
                "model" => Gauntlet::Model,
                "search" => Gauntlet::Search,
                _ => return Err(USAGE.into()),
            };
            if *kind == "nelo-numeric" {
                calibration()?.nelo_numeric(Path::new(output), label, gauntlet, &read_csv(input)?)
            } else {
                calibration()?.nelo_categorical(
                    Path::new(output),
                    label,
                    gauntlet,
                    &read_csv(input)?,
                )
            }
        }
        ["loss-numeric", output, label, input] => {
            calibration()?.loss_numeric(Path::new(output), label, &read_csv(input)?)
        }
        ["loss-categorical", output, label, input] => {
            calibration()?.loss_categorical(Path::new(output), label, &read_csv(input)?)
        }
        _ => Err(USAGE.into()),
    }
}

fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}
