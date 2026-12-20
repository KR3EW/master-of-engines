//! Prints the logits of a token sequence and counts how many inner activations of the
//! feed-forward parts are exactly zero after the squared ReLU.
//!
//! ```text
//! cargo run --release -p moe-ref --example logits -- /path/to/model 1,5,9,200 [--bf16] [--top 5]
//! cargo run --release -p moe-ref --example logits -- /path/to/model /path/to/tokens.i32
//! ```
//!
//! The tokens are a comma-separated list of IDs or a file of little-endian `i32` values (the
//! format of the golden `*.tokens.i32` files). `--bf16` uses the stored BF16 weights instead
//! of the FP8 grid (see `WeightMode`), `--top N` sets how many logits are printed per position
//! and `--quiet` prints only the summary.
//!
//! Why the zero count: an expert's inner width is `M` values per token and expert; every
//! exact zero after the activation is a column of `w2` that need not be read. The share per
//! sublayer tells how much a sparse second matrix product could save on the real model.

use std::process::ExitCode;

use moe_core::{Backend, PassOptions, Row, RowRequest};
use moe_ref::{ActivationSite, RefBackend, RefModel, WeightMode, ZeroCount};

struct Args {
    model: String,
    tokens: Vec<u32>,
    mode: WeightMode,
    top: usize,
    quiet: bool,
}

fn parse_tokens(text: &str) -> Result<Vec<u32>, String> {
    if text.contains(',') || text.chars().all(|c| c.is_ascii_digit()) {
        return text
            .split(',')
            .map(|part| {
                part.trim()
                    .parse::<u32>()
                    .map_err(|e| format!("token {part:?}: {e}"))
            })
            .collect();
    }
    let bytes = std::fs::read(text).map_err(|e| format!("{text}: {e}"))?;
    let (quads, rest) = bytes.as_chunks::<4>();
    if !rest.is_empty() {
        return Err(format!("{text}: length is not a multiple of 4 bytes"));
    }
    quads
        .iter()
        .map(|b| {
            u32::try_from(i32::from_le_bytes(*b)).map_err(|_| format!("{text}: negative token ID"))
        })
        .collect()
}

fn parse_args() -> Result<Args, String> {
    let mut positional = Vec::new();
    let mut mode = WeightMode::Fp8;
    let mut top = 5;
    let mut quiet = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--bf16" => mode = WeightMode::Bf16,
            "--quiet" => quiet = true,
            "--top" => {
                top = args
                    .next()
                    .and_then(|v| v.parse().ok())
                    .ok_or("--top needs a number")?;
            }
            other if other.starts_with("--") => return Err(format!("unknown option {other}")),
            _ => positional.push(arg),
        }
    }
    let [model, tokens] = positional.as_slice() else {
        return Err("usage: logits <model-dir> <tokens> [--bf16] [--top N] [--quiet]".into());
    };
    let tokens = parse_tokens(tokens)?;
    if tokens.is_empty() {
        return Err("no tokens given".into());
    }
    Ok(Args {
        model: model.clone(),
        tokens,
        mode,
        top,
        quiet,
    })
}

fn run(args: &Args) -> Result<(), Box<dyn std::error::Error>> {
    let model = RefModel::load(&args.model, args.mode)?;
    let mut backend = RefBackend::new(model);
    backend.open(0)?;
    println!(
        "model {} | weights {} | {} tokens",
        args.model,
        args.mode.name(),
        args.tokens.len()
    );
    // One row per pass: a row keeps a private copy of the recurrent state until it is
    // committed, and for the real model that copy is 32 MB.
    for (position, &token) in args.tokens.iter().enumerate() {
        let request = RowRequest {
            row: Row {
                conversation: 0,
                position: position as u64,
                parent: None,
            },
            token,
            logits: !args.quiet,
        };
        let out = backend.forward(&[request], &PassOptions::default())?;
        backend.commit(&[0])?;
        if args.quiet {
            continue;
        }
        let logits = out.logits(0).unwrap_or(&[]);
        let mut order: Vec<usize> = (0..logits.len()).collect();
        let by_logit = |x: &usize, y: &usize| logits[*y].total_cmp(&logits[*x]).then(x.cmp(y));
        let top = args.top.min(order.len());
        if top > 0 {
            order.select_nth_unstable_by(top - 1, by_logit);
            order.truncate(top);
            order.sort_by(by_logit);
        }
        let peak = logits.iter().fold(f32::NEG_INFINITY, |m, v| m.max(*v)) as f64;
        let log_sum_exp = peak
            + logits
                .iter()
                .map(|v| (*v as f64 - peak).exp())
                .sum::<f64>()
                .ln();
        let listed: Vec<String> = order
            .iter()
            .map(|id| format!("{id}:{:.6}", logits[*id]))
            .collect();
        println!(
            "pos {position:>6} token {token:>6} logsumexp {log_sum_exp:.6} top {}",
            listed.join(" ")
        );
    }

    println!("\nvalues exactly zero after the squared ReLU");
    println!(
        "{:<28} {:>14} {:>14} {:>9}",
        "site", "zeros", "values", "share"
    );
    let line = |name: &str, count: &ZeroCount| {
        println!(
            "{name:<28} {:>14} {:>14} {:>8.3}%",
            count.zeros,
            count.total,
            100.0 * count.fraction()
        );
    };
    let stats = backend.activation_stats();
    for (site, count) in &stats.sites {
        let name = match site {
            ActivationSite::Routed(p) => format!("routed experts, sublayer {p}"),
            ActivationSite::Shared(p) => format!("shared expert, sublayer {p}"),
            ActivationSite::Dense(p) => format!("dense ffn, sublayer {p}"),
            ActivationSite::MtpRouted => "routed experts, MTP".to_string(),
            ActivationSite::MtpShared => "shared expert, MTP".to_string(),
        };
        line(&name, count);
    }
    line("routed experts, all", &stats.routed_total());
    Ok(())
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(args) => args,
        Err(message) => {
            eprintln!("{message}");
            return ExitCode::from(2);
        }
    };
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}
