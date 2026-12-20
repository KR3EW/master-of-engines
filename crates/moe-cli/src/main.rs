//! The `moe` command line tool.

mod inspect;

use std::io::Write as _;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};

/// MoE: an inference engine for mixture-of-experts models.
#[derive(Parser)]
#[command(name = "moe", version, about, propagate_version = true)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Summarise a checkpoint directory: files, tensors, formats, parameters, bytes per token.
    ///
    /// Reads params.json and the headers of the weight files only; tensor data is not touched.
    Inspect {
        /// Directory with params.json and the consolidated*.safetensors files.
        dir: PathBuf,
        /// Print machine readable JSON instead of text.
        #[arg(long)]
        json: bool,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let result = match &cli.command {
        Command::Inspect { dir, json } => inspect::run(dir, *json),
    };
    match result {
        Ok(text) => {
            // A closed pipe (`moe inspect ... | head`) is not an error worth a panic.
            let _ = writeln!(std::io::stdout(), "{}", text.trim_end());
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("moe: {error}");
            ExitCode::FAILURE
        }
    }
}
