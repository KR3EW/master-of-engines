//! The `moe` command line tool.

mod ahead;
mod batch;
mod begin;
mod calibrate;
mod check;
mod doctor;
mod generate;
mod inspect;
mod kernels;
mod limit;
mod logits;
mod masks;
mod model;
mod oom;
mod prepare;
mod profile;
mod ready;
mod rehearse;
mod serve;
mod tune;
mod tune_rules;
mod tuned;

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
    /// Answer one prompt: applies the prompt format, streams the text to stdout and prints
    /// counters to stderr.
    ///
    /// Runs on the scalar CPU reference backend, which is exact and slow.
    Generate(generate::Args),
    /// Serve the OpenAI-compatible HTTP interface.
    ///
    /// Use --device-profile for both inference paths. Optional server settings (docs/server.md)
    /// can override the default loopback binding. On SIGINT or SIGTERM it
    /// takes no new requests and lets running answers finish for MOE_SHUTDOWN_GRACE_S seconds
    /// (default 30); a second signal stops at once. Refuses to start, naming the missing files,
    /// if the model directory is incomplete.
    Serve(Box<serve::Args>),
    /// Make the files `moe serve` otherwise makes while it is idle, so that already its first start
    /// has the closer weights and writes faster. Needs no device; best while no server runs.
    Prepare(ahead::Args),
    /// Write every logit at chosen places of given token sequences, computed as a server with the same
    /// options computes them: for comparing the accuracy with other engines (docs/measure-accuracy.md).
    Logits(Box<logits::Args>),
    /// Load a model once and answer a list of prompts with different draft settings, one JSON
    /// line per run (Vulkan backend; for measurements).
    Batch(batch::Args),
    /// Write the sources of every kernel the device profile can ask for.
    ///
    /// Opens no device, starts no compiler and needs no model: for building the kernel cache
    /// of a release and for checking where its modules come from (docs/device-profile.md).
    Kernels(kernels::Args),
    /// Go through the start of a server with the device profile and switches of it, on a driver
    /// that computes nothing. For tests: needs no GPU, no weights and no kernel cache.
    #[command(hide = true)]
    Rehearse(rehearse::Args),
    /// Measure on this machine which switches of the device profile make it faster, for
    /// `moe serve --tuned`. No device has run them yet, that is what this is for. Takes up to 45
    /// minutes, can be stopped and goes on where it was. Sends nothing.
    Tune(tune::Args),
    /// Compare the weight files with their checksums: the published ones if they lie beside the
    /// files, and those of an earlier check. Reads everything; needs no device.
    Check(check::Args),
    /// Say what is known about the version of Linux this machine runs: some can hang the GPU. And
    /// whether a container or service limits the memory.
    /// Opens no device and changes nothing.
    Doctor,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let result = match &cli.command {
        Command::Inspect { dir, json } => inspect::run(dir, *json).map_err(|e| e.to_string()),
        Command::Generate(args) => generate::run(args),
        Command::Serve(args) => serve::run(args),
        Command::Prepare(args) => ahead::run(args),
        Command::Logits(args) => logits::run(args),
        Command::Batch(args) => batch::run(args),
        Command::Kernels(args) => kernels::run(args),
        Command::Rehearse(args) => rehearse::run(args),
        Command::Tune(args) => tune::run(args),
        Command::Check(args) => check::run(args),
        Command::Doctor => Ok(doctor::run()),
    };
    match result {
        Ok(text) => {
            // A closed pipe (`moe inspect ... | head`) is not an error worth a panic.
            // `generate` and `serve` write their own output and return nothing.
            if !text.is_empty() {
                let _ = writeln!(std::io::stdout(), "{}", text.trim_end());
            }
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("moe: {error}");
            if error.contains("kernel compile:") || profile::is_cache_error(&error) {
                ExitCode::from(2)
            } else {
                ExitCode::FAILURE
            }
        }
    }
}
