use std::{error::Error, process::ExitCode};

use clap::Parser;

#[derive(Parser)]
struct Cli {
    #[command(flatten)]
    config: chess_config::ConfigArgs,
}

mod batch;
mod config;
mod data;
mod interleave;
mod metrics;
mod model;
mod packed_adamw;
mod plan;
mod reply;
mod train;

fn run() -> Result<(), Box<dyn Error>> {
    let config: config::Config = Cli::parse().config.load("config/training.toml")?;
    let device = config.device.try_into()?;
    train::run(config, &device)
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
