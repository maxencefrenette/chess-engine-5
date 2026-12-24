use std::{error::Error, process::ExitCode};

use clap::Parser;

#[derive(Parser)]
struct Cli {
    #[command(flatten)]
    config: chess_config::ConfigArgs,
    #[command(flatten)]
    output: chess_config::OutputArgs,
}

fn run() -> Result<(), Box<dyn Error>> {
    let cli = Cli::parse();
    let recipe = cli
        .config
        .load(&chess_config::repo_config_path("model.toml"))?;
    chess_trainer::run(&recipe, &cli.output)?;
    Ok(())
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
