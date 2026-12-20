//! Compares two backends on the evaluation corpus and writes an accuracy manifest.
//!
//! This example runs with the toy backend of the crate: the reference is the toy model, the
//! candidate is the same model with Gaussian noise on its logits. Replace the two backends,
//! the tokenizer and the chooser to measure a real model; everything else stays.
//!
//! ```sh
//! cargo run --release -p moe-eval --example compare -- eval/corpus \
//!     --set small --sigma 0.05 --out accuracy.json --pack reference.refpack
//! ```

use std::path::PathBuf;
use std::process::ExitCode;

use moe_eval::corpus::{ByteTokenizer, Tokenizer, load_corpus};
use moe_eval::describe::{Approximation, CorpusInfo, FileRef, ModelInfo, SideInfo};
use moe_eval::manifest::{AccuracyManifest, WriteSection};
use moe_eval::pack::{Encoding, PackMeta, compare_read_pack, write_reference_pack};
use moe_eval::read::{PositionSelect, ReadConfig, compare_read};
use moe_eval::stats::Summary;
use moe_eval::toy::{KeyedGumbel, Perturbation, ToyBackend};
use moe_eval::write::{Chooser, DraftWriter, StepWriter, WriteConfig, compare_write, prompts_from};

struct Args {
    corpus: PathBuf,
    set: String,
    sigma: f32,
    max_tokens: Option<usize>,
    out: Option<PathBuf>,
    pack: Option<PathBuf>,
}

fn parse_args() -> Result<Args, String> {
    let mut args = std::env::args().skip(1);
    let corpus = args.next().ok_or("missing corpus directory")?;
    let mut parsed = Args {
        corpus: PathBuf::from(corpus),
        set: String::from("small"),
        sigma: 0.05,
        max_tokens: None,
        out: None,
        pack: None,
    };
    while let Some(flag) = args.next() {
        let value = args.next().ok_or(format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--set" => parsed.set = value,
            "--sigma" => parsed.sigma = value.parse().map_err(|_| "--sigma needs a number")?,
            "--max-tokens" => {
                parsed.max_tokens = Some(value.parse().map_err(|_| "--max-tokens needs a number")?);
            }
            "--out" => parsed.out = Some(PathBuf::from(value)),
            "--pack" => parsed.pack = Some(PathBuf::from(value)),
            other => return Err(format!("unknown option {other}")),
        }
    }
    Ok(parsed)
}

/// A miniature of drafting by lookup: propose what followed the last earlier occurrence of
/// the two newest tokens.
fn lookup_draft(text: &[u32], max: usize) -> Vec<u32> {
    let Some(tail) = text.len().checked_sub(2).map(|start| &text[start..]) else {
        return Vec::new();
    };
    (0..text.len() - 2)
        .rev()
        .find(|&i| &text[i..i + 2] == tail)
        .map(|i| text[i + 2..].iter().take(max).copied().collect())
        .unwrap_or_default()
}

fn print_summary(title: &str, s: &Summary) {
    let ci = s.ci.as_ref();
    let range = |i: Option<moe_eval::Interval>| match i {
        Some(i) => format!("  [{:.6}, {:.6}]", i.lo, i.hi),
        None => String::new(),
    };
    println!("{title}");
    println!("  texts / positions        {} / {}", s.texts, s.positions);
    println!(
        "  KL mean (nats)           {:.6}{}",
        s.kl_mean,
        range(ci.map(|c| c.kl_mean))
    );
    println!(
        "  KL median / p99 / max    {:.6} / {:.6} / {:.6}",
        s.kl_median, s.kl_p99, s.kl_max
    );
    println!(
        "  top-1 agreement          {:.4}{}",
        s.top1_agreement,
        range(ci.map(|c| c.top1_agreement))
    );
    println!(
        "  top-1, decided positions {}",
        s.top1_agreement_decided
            .map_or("n/a".into(), |v| format!("{v:.4}"))
    );
    println!(
        "  near-ties (margin < {})  {:.4} of positions, top-1 there {}",
        s.near_tie_margin,
        s.near_tie_share,
        s.top1_agreement_near_tie
            .map_or("n/a".into(), |v| format!("{v:.4}"))
    );
    println!(
        "  top-{} overlap            {:.4}",
        s.top_k, s.topk_agreement
    );
    println!(
        "  logit error max / mean   {:.5} / {:.5} (centred max {:.5})",
        s.logit_err_max, s.logit_err_mean, s.logit_err_centered_max
    );
    if let (Some(a), Some(b), Some(r)) = (s.ppl_reference, s.ppl_candidate, s.ppl_ratio) {
        println!("  perplexity ref / cand    {a:.4} / {b:.4} (ratio {r:.6})");
    }
}

fn run(args: &Args) -> moe_eval::Result<()> {
    let set = load_corpus(&args.corpus, &args.set)?;
    let tokenizer = ByteTokenizer;
    let texts = set.tokenize(&tokenizer, args.max_tokens)?;
    let vocab = 512;
    let seed: u64 = 0x004D_6F45;
    let toy = || ToyBackend::new(vocab, 32, seed);
    let disturbed = || {
        toy().perturbed(Perturbation::LogitNoise {
            sigma: args.sigma,
            seed: 1,
        })
    };

    let side = |tier: &str, approximations: Vec<Approximation>| SideInfo {
        engine: "moe-eval-toy".into(),
        engine_version: env!("CARGO_PKG_VERSION").into(),
        backend: "toy".into(),
        tier: tier.into(),
        recipe: String::new(),
        approximations,
    };
    let model = ModelInfo {
        id: "toy-512".into(),
        // A real run lists the model files here: FileRef::of_file(path) for each of them.
        files: vec![FileRef {
            name: "toy-seed".into(),
            bytes: 8,
            sha256: moe_eval::corpus::sha256_hex(&seed.to_le_bytes()),
        }],
    };
    let corpus = CorpusInfo::of(&set, &tokenizer.id(), &texts);
    let noise = Approximation {
        name: "toy-logit-noise".into(),
        value: format!("sigma={}", args.sigma),
    };
    let mut manifest = AccuracyManifest::new(
        model.clone(),
        vocab,
        side("exact", Vec::new()),
        side("fast", vec![noise]),
        corpus.clone(),
    );

    // Read path: both backends in step, or the candidate against a stored reference.
    let config = ReadConfig::default();
    let read = match &args.pack {
        None => compare_read(&mut toy(), &mut disturbed(), &texts, &config)?,
        Some(path) => {
            let meta = PackMeta {
                model,
                reference: manifest.reference.clone(),
                corpus,
            };
            let info = write_reference_pack(
                &mut toy(),
                &texts,
                &meta,
                Encoding::F32Logits,
                PositionSelect::default(),
                config.chunk,
                path,
            )?;
            println!(
                "reference pack: {} rows, {} bytes, content {}",
                info.rows, info.bytes, info.content_sha256
            );
            let (report, header, content) =
                compare_read_pack(path, &mut disturbed(), &texts, &config)?;
            manifest.set_reference_pack(&header, &content);
            report
        }
    };
    print_summary("read path (teacher forcing)", &read.summary);
    manifest.read = Some(read);

    // Write path: the reference writes one token at a time; the candidate drafts by lookup
    // and verifies in bundles of up to eight rows, with its disturbed logits.
    let chooser = KeyedGumbel {
        seed: 7,
        temperature: 1.0,
    };
    let prompt_tokens = 96;
    let prompts = prompts_from(&texts, prompt_tokens);
    let mut reference = StepWriter::new(toy(), chooser);
    let mut candidate = DraftWriter::new(disturbed(), chooser, lookup_draft, 8);
    let write = compare_write(
        &mut reference,
        &mut candidate,
        &prompts,
        &chooser.id(),
        &WriteConfig {
            new_tokens: 96,
            ..WriteConfig::default()
        },
    )?;
    println!();
    print_summary("write path (forced reference prefix)", &write.summary);
    println!(
        "  token mismatches         {} of {} ({:.4}), identical texts {} of {}",
        write.token_mismatches,
        write.summary.positions,
        write.token_mismatch_rate,
        write.identical_texts,
        write.per_text.len()
    );
    println!(
        "  KL at mismatches         {}",
        write
            .kl_at_mismatch_mean
            .map_or("n/a".into(), |v| format!("{v:.6}"))
    );
    println!(
        "  candidate rounds         {} ({:.2} tokens per round, {} discarded)",
        write.candidate_rounds, write.candidate_tokens_per_round, write.candidate_tokens_discarded
    );
    manifest.write = Some(WriteSection {
        prompt_tokens,
        report: write,
    });

    if let Some(out) = &args.out {
        manifest.write(out)?;
        println!("\nmanifest written to {}", out.display());
        println!(
            "leaderboard accuracy block:\n{}",
            serde_json::to_string_pretty(&manifest.leaderboard_accuracy("toy-512-exact")?)
                .unwrap_or_default()
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(args) => args,
        Err(message) => {
            eprintln!("error: {message}");
            eprintln!(
                "usage: compare <corpus-directory> [--set small|full] [--sigma S] [--max-tokens N] \
                 [--out manifest.json] [--pack file]"
            );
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
