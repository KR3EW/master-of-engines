//! How far a prefill with FP16 matrix products moves the model: the logits of every prompt
//! position and of the tokens written after the prompt, against the same computation with
//! `f32` products, as KL divergence and greedy agreement.
//!
//! ```text
//! cargo run --release -p moe-ref --example prefill_rounding -- /path/to/model --out DIR \
//!     --tokens a.tokens.txt --tokens b.tokens.txt ... --config CONFIG \
//!     [--recipe fast-v0] [--prompt 512] [--write 32] [--top 16384] [--time-limit SECONDS]
//! ```
//!
//! A configuration is a recipe and a product rounding of the prompt rows
//! ([`moe_ref::math::ProductRounding`]):
//!
//! * `exact-f32`: recipe `exact`, `f32` products: the definition of the model.
//! * `recipe-f32`: the recipe of `--recipe`, `f32` products (the tier's own deviation).
//! * `recipe-fp16`, `recipe-fp16-split`: the same recipe, the prompt rows with FP16 products
//!   (activations rounded once, or split into two FP16 parts).
//!
//! Per token file, the first `--prompt` tokens are the prompt; the next `--write` tokens of the
//! file are fed one row at a time after it, always with `f32` products (the rows a write path
//! computes after the prefill). Every position yields logits.
//!
//! The two `f32` configurations keep the `--top` largest logits of every position and the
//! log-sum-exp (`<name>.<config>.top.bin`); every configuration is compared with each kept
//! one that differs from it: `KLD(kept ‖ this)` summed over the kept top entries (the mass
//! they leave out is reported), and whether both pick the same greedy token. Run
//! `exact-f32` first, then `recipe-f32`, then the FP16 configurations; one model is in memory
//! at a time.
//!
//! The run can be repeated: a sequence whose `<name>.<config>.json` exists is skipped. With
//! `--time-limit`, no new sequence starts after that many seconds (exit status 3: run again
//! to continue). `summary.json` collects what is there after every sequence.

#[path = "shared/compare.rs"]
mod compare;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use moe_core::{Backend, PassOptions, Row, RowRequest};
use moe_pack::Recipe;
use moe_ref::math::ProductRounding;
use moe_ref::{RefBackend, RefModel, WeightSource};
use serde_json::{Value, json};

type AnyError = Box<dyn std::error::Error>;

const USAGE: &str = "usage: prefill_rounding <model-dir> --out <dir> --tokens <file>... \
--config exact-f32|recipe-f32|recipe-fp16|recipe-fp16-split [--recipe R] [--prompt N] \
[--write N] [--top N] [--time-limit S]";

/// The configurations, in the order they are meant to run.
const CONFIGS: [&str; 4] = [
    "exact-f32",
    "recipe-f32",
    "recipe-fp16",
    "recipe-fp16-split",
];
/// The configurations whose logits are kept for the others.
const KEPT: [&str; 2] = ["exact-f32", "recipe-f32"];

struct Sequence {
    name: String,
    tokens: Vec<u32>,
}

struct Args {
    model: String,
    out: PathBuf,
    sequences: Vec<Sequence>,
    config: String,
    recipe: String,
    prompt: usize,
    write: usize,
    top: usize,
    time_limit: Option<f64>,
}

fn parse_args() -> Result<Args, String> {
    let mut model = None;
    let mut out = None;
    let mut sequences = Vec::new();
    let mut config = None;
    let mut recipe = "fast-v0".to_string();
    let (mut prompt, mut write, mut top) = (512usize, 32usize, 16384usize);
    let mut time_limit = None;
    let mut args = std::env::args().skip(1);
    let number = |value: Option<String>, what: &str| -> Result<f64, String> {
        value
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0)
            .ok_or(format!("{what} needs a number"))
    };
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out" => out = Some(PathBuf::from(args.next().ok_or("--out needs a directory")?)),
            "--tokens" => {
                let path = args.next().ok_or("--tokens needs a file")?;
                let tokens = compare::parse_tokens(&path)?;
                let name = Path::new(&path)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .and_then(|n| n.split('.').next())
                    .filter(|n| !n.is_empty())
                    .ok_or(format!("{path}: no name"))?
                    .to_string();
                sequences.push(Sequence { name, tokens });
            }
            "--config" => config = Some(args.next().ok_or("--config needs a name")?),
            "--recipe" => recipe = args.next().ok_or("--recipe needs a name")?,
            "--prompt" => prompt = number(args.next(), "--prompt")? as usize,
            "--write" => write = number(args.next(), "--write")? as usize,
            "--top" => top = number(args.next(), "--top")? as usize,
            "--time-limit" => time_limit = Some(number(args.next(), "--time-limit")?),
            "-h" | "--help" => return Err(USAGE.to_string()),
            other if other.starts_with("--") => {
                return Err(format!("unknown option {other}\n{USAGE}"));
            }
            other => {
                if model.is_some() {
                    return Err(format!("unexpected argument {other}\n{USAGE}"));
                }
                model = Some(other.to_string());
            }
        }
    }
    let model = model.ok_or(USAGE)?;
    let out = out.ok_or(USAGE)?;
    let config = config.ok_or(USAGE)?;
    if !CONFIGS.contains(&config.as_str()) {
        return Err(format!("unknown configuration {config}\n{USAGE}"));
    }
    if sequences.is_empty() {
        return Err(format!("no --tokens\n{USAGE}"));
    }
    let mut names: Vec<&str> = sequences.iter().map(|s| s.name.as_str()).collect();
    names.sort_unstable();
    names.dedup();
    if names.len() != sequences.len() {
        return Err("two token files have the same name before the first dot".to_string());
    }
    if prompt == 0 || top == 0 {
        return Err("--prompt and --top must be at least 1".to_string());
    }
    for s in &sequences {
        if s.tokens.len() < prompt + write {
            return Err(format!(
                "{}: {} tokens, {} needed (--prompt + --write)",
                s.name,
                s.tokens.len(),
                prompt + write
            ));
        }
    }
    Ok(Args {
        model,
        out,
        sequences,
        config,
        recipe,
        prompt,
        write,
        top,
        time_limit,
    })
}

fn write_json(path: &Path, value: &Value) -> Result<(), AnyError> {
    let mut text = serde_json::to_string_pretty(value)?;
    text.push('\n');
    let temporary = path.with_extension("json.tmp");
    std::fs::write(&temporary, text).map_err(|e| format!("{}: {e}", temporary.display()))?;
    std::fs::rename(&temporary, path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(())
}

/// The kept part of one position's logits.
struct Kept {
    lse: f64,
    top: Vec<(u32, f32)>,
}

/// File of kept logits: per position `u32` count, `f64` log-sum-exp, then `count` pairs of
/// `u32` token and `f32` logit, little-endian.
fn write_kept(path: &Path, rows: &[Kept]) -> Result<(), AnyError> {
    let mut bytes = Vec::new();
    for row in rows {
        bytes.extend((row.top.len() as u32).to_le_bytes());
        bytes.extend(row.lse.to_le_bytes());
        for &(token, logit) in &row.top {
            bytes.extend(token.to_le_bytes());
            bytes.extend(logit.to_le_bytes());
        }
    }
    let temporary = path.with_extension("bin.tmp");
    std::fs::write(&temporary, bytes).map_err(|e| format!("{}: {e}", temporary.display()))?;
    std::fs::rename(&temporary, path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(())
}

fn read_kept(path: &Path) -> Result<Vec<Kept>, AnyError> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut rows = Vec::new();
    let mut at = 0usize;
    let take = |at: &mut usize, n: usize| -> Result<&[u8], AnyError> {
        let part = bytes
            .get(*at..*at + n)
            .ok_or_else(|| format!("{}: truncated", path.display()))?;
        *at += n;
        Ok(part)
    };
    while at < bytes.len() {
        let count = u32::from_le_bytes(take(&mut at, 4)?.try_into()?) as usize;
        let lse = f64::from_le_bytes(take(&mut at, 8)?.try_into()?);
        let mut top = Vec::with_capacity(count);
        for _ in 0..count {
            let token = u32::from_le_bytes(take(&mut at, 4)?.try_into()?);
            let logit = f32::from_le_bytes(take(&mut at, 4)?.try_into()?);
            top.push((token, logit));
        }
        rows.push(Kept { lse, top });
    }
    Ok(rows)
}

/// `KLD(kept ‖ other)` over the kept entries, the probability mass they hold, and whether the
/// greedy tokens agree.
fn compare_kept(kept: &Kept, other: &[f32]) -> (f64, f64, bool) {
    let lq = compare::log_sum_exp(other);
    let (mut kld, mut mass) = (0f64, 0f64);
    for &(token, logit) in &kept.top {
        let log_p = f64::from(logit) - kept.lse;
        let p = log_p.exp();
        mass += p;
        let log_q = f64::from(other[token as usize]) - lq;
        kld += p * (log_p - log_q);
    }
    let greedy_kept = kept.top.first().map(|t| t.0);
    (kld, mass, greedy_kept == Some(compare::argmax(other)))
}

fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<f64>() / values.len() as f64
    }
}

/// KLD and agreement of one part of the positions.
#[derive(Default)]
struct Part {
    kld: Vec<f64>,
    mass_min: Option<f64>,
    agree: usize,
}

impl Part {
    fn add(&mut self, (kld, mass, agree): (f64, f64, bool)) {
        self.kld.push(kld);
        self.mass_min = Some(self.mass_min.map_or(mass, |m| m.min(mass)));
        self.agree += usize::from(agree);
    }

    fn json(&self) -> Value {
        let mut sorted = self.kld.clone();
        sorted.sort_by(f64::total_cmp);
        let quantile = |q: f64| -> Value {
            if sorted.is_empty() {
                Value::Null
            } else {
                json!(sorted[((sorted.len() - 1) as f64 * q).round() as usize])
            }
        };
        json!({
            "positions": self.kld.len(),
            "kld_mean": mean(&self.kld),
            "kld_median": quantile(0.5),
            "kld_p99": quantile(0.99),
            "kld_max": quantile(1.0),
            "top1_agreement": if self.kld.is_empty() { Value::Null } else { json!(self.agree as f64 / self.kld.len() as f64) },
            "kept_mass_min": self.mass_min,
        })
    }
}

fn rounding_of(config: &str) -> ProductRounding {
    match config {
        "recipe-fp16" => ProductRounding::Fp16,
        "recipe-fp16-split" => ProductRounding::Fp16Split,
        _ => ProductRounding::F32,
    }
}

fn one_row(position: usize, token: u32) -> RowRequest {
    RowRequest {
        row: Row {
            conversation: 0,
            position: position as u64,
            parent: None,
        },
        token,
        logits: true,
    }
}

/// One sequence under the configuration of the backend.
fn run_sequence(
    backend: &mut RefBackend,
    sequence: &Sequence,
    args: &Args,
    kept_refs: &[(String, Vec<Kept>)],
) -> Result<(Value, Option<Vec<Kept>>), AnyError> {
    let rounding = rounding_of(&args.config);
    let keep = KEPT.contains(&args.config.as_str());
    let total = args.prompt + args.write;
    let mut kept = Vec::with_capacity(if keep { total } else { 0 });
    let mut parts: BTreeMap<(String, &str), Part> = BTreeMap::new();
    let mut seconds = Vec::with_capacity(total);
    backend.open(0)?;
    for position in 0..total {
        let started = Instant::now();
        let prompt = position < args.prompt;
        backend.set_product_rounding(if prompt {
            rounding
        } else {
            ProductRounding::F32
        });
        let token = sequence.tokens[position];
        let out = backend.forward(&[one_row(position, token)], &PassOptions::default())?;
        backend.commit(&[0])?;
        let logits = out.logits(0).ok_or("the backend returned no logits")?;
        let part = if prompt { "prompt" } else { "written" };
        let mut line = String::new();
        for (name, rows) in kept_refs {
            let c = compare_kept(&rows[position], logits);
            line.push_str(&format!(" KLD vs {name} {:.3e}", c.0));
            parts.entry((name.clone(), part)).or_default().add(c);
        }
        if keep {
            let top = compare::top(logits, args.top);
            kept.push(Kept {
                lse: compare::log_sum_exp(logits),
                top,
            });
        }
        let s = started.elapsed().as_secs_f64();
        seconds.push(s);
        eprintln!(
            "[{}] {} position {position}/{total} ({part}){line} {s:.2} s",
            sequence.name, args.config
        );
    }
    backend.set_product_rounding(ProductRounding::F32);
    backend.close(0)?;
    let mut against = serde_json::Map::new();
    for ((name, part), p) in &parts {
        against
            .entry(name.clone())
            .or_insert_with(|| json!({}))
            .as_object_mut()
            .map(|o| o.insert(part.to_string(), p.json()));
    }
    let report = json!({
        "sequence": sequence.name,
        "config": args.config,
        "recipe": if args.config == "exact-f32" { "exact".to_string() } else { args.recipe.clone() },
        "prompt_rounding": rounding.name(),
        "prompt": args.prompt,
        "written": args.write,
        "weights": backend.model().weights_label(),
        "seconds_per_position_mean": mean(&seconds),
        "against": against,
        "complete": true,
    });
    Ok((report, keep.then_some(kept)))
}

/// Collects every finished report of the output directory.
fn summarize(args: &Args) -> Result<Value, AnyError> {
    let mut per: BTreeMap<String, BTreeMap<String, BTreeMap<String, Vec<Value>>>> = BTreeMap::new();
    let mut done: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for sequence in &args.sequences {
        for config in CONFIGS {
            let path = args.out.join(format!("{}.{config}.json", sequence.name));
            let Ok(text) = std::fs::read_to_string(&path) else {
                continue;
            };
            let report: Value = serde_json::from_str(&text)?;
            done.entry(config.to_string())
                .or_default()
                .push(sequence.name.clone());
            if let Some(against) = report["against"].as_object() {
                for (reference, parts) in against {
                    for part in ["prompt", "written"] {
                        per.entry(config.to_string())
                            .or_default()
                            .entry(reference.clone())
                            .or_default()
                            .entry(part.to_string())
                            .or_default()
                            .push(parts[part].clone());
                    }
                }
            }
        }
    }
    // Position-weighted means over the sequences.
    let mut table = serde_json::Map::new();
    let mut kld_of = BTreeMap::new();
    for (config, refs) in &per {
        let mut rj = serde_json::Map::new();
        for (reference, parts) in refs {
            let mut pj = serde_json::Map::new();
            for (part, list) in parts {
                let n: f64 = list.iter().filter_map(|v| v["positions"].as_f64()).sum();
                let weighted = |key: &str| -> f64 {
                    list.iter()
                        .filter_map(|v| Some(v[key].as_f64()? * v["positions"].as_f64()?))
                        .sum::<f64>()
                        / n.max(1.0)
                };
                let kld = weighted("kld_mean");
                kld_of.insert((config.clone(), reference.clone(), part.clone()), kld);
                pj.insert(
                    part.clone(),
                    json!({
                        "positions": n,
                        "kld_mean": kld,
                        "top1_agreement": weighted("top1_agreement"),
                        "kld_max": list.iter().filter_map(|v| v["kld_max"].as_f64()).fold(0.0, f64::max),
                        "kept_mass_min": list.iter().filter_map(|v| v["kept_mass_min"].as_f64()).fold(1.0, f64::min),
                    }),
                );
            }
            rj.insert(reference.clone(), Value::Object(pj));
        }
        table.insert(config.clone(), Value::Object(rj));
    }
    // The rule: the FP16 prefill moves the tier by no more than the tier moves the model.
    let mut verdict = serde_json::Map::new();
    let stage = kld_of.get(&("recipe-f32".into(), "exact-f32".into(), "prompt".into()));
    for config in ["recipe-fp16", "recipe-fp16-split"] {
        let own = kld_of.get(&(config.into(), "recipe-f32".into(), "prompt".into()));
        let total = kld_of.get(&(config.into(), "exact-f32".into(), "prompt".into()));
        if let (Some(stage), Some(own)) = (stage, own) {
            verdict.insert(
                config.to_string(),
                json!({
                    "kld_tier_vs_exact": stage,
                    "kld_rounding_vs_tier": own,
                    "kld_total_vs_exact": total,
                    "rounding_not_above_tier": own <= stage,
                }),
            );
        }
    }
    Ok(json!({
        "recipe": args.recipe,
        "prompt": args.prompt,
        "written": args.write,
        "top_kept": args.top,
        "done": done,
        "means": table,
        "verdict_prompt_positions": verdict,
    }))
}

fn run(args: &Args) -> Result<bool, AnyError> {
    std::fs::create_dir_all(&args.out).map_err(|e| format!("{}: {e}", args.out.display()))?;
    let started = Instant::now();
    let todo: Vec<&Sequence> = args
        .sequences
        .iter()
        .filter(|s| {
            !args
                .out
                .join(format!("{}.{}.json", s.name, args.config))
                .exists()
        })
        .collect();
    if todo.is_empty() {
        write_json(&args.out.join("summary.json"), &summarize(args)?)?;
        eprintln!("{}: nothing left to do", args.config);
        return Ok(true);
    }
    let recipe = if args.config == "exact-f32" {
        Recipe::exact()
    } else {
        Recipe::builtin(&args.recipe).ok_or(format!("unknown recipe {}", args.recipe))?
    };
    let model = RefModel::load_from(&args.model, WeightSource::Recipe(&recipe))?;
    let vocab = model.desc().vocab;
    if let Some(s) = todo.iter().find(|s| {
        s.tokens[..args.prompt + args.write]
            .iter()
            .any(|&t| t as usize >= vocab)
    }) {
        return Err(format!("{}: a token is outside the vocabulary", s.name).into());
    }
    eprintln!(
        "loaded {} in {:.1} s, {} threads",
        recipe.name,
        started.elapsed().as_secs_f64(),
        rayon::current_num_threads()
    );
    let mut backend = RefBackend::new(model);
    for sequence in todo {
        if let Some(limit) = args.time_limit
            && started.elapsed().as_secs_f64() > limit
        {
            eprintln!("time limit reached; run again to continue");
            return Ok(false);
        }
        // The kept logits of the configurations this one is compared with.
        let mut refs = Vec::new();
        for name in KEPT {
            if name == args.config {
                continue;
            }
            let path = args.out.join(format!("{}.{name}.top.bin", sequence.name));
            if path.exists() {
                let rows = read_kept(&path)?;
                if rows.len() == args.prompt + args.write {
                    refs.push((name.to_string(), rows));
                }
            }
        }
        let (report, kept) = run_sequence(&mut backend, sequence, args, &refs)?;
        if let Some(kept) = kept {
            write_kept(
                &args
                    .out
                    .join(format!("{}.{}.top.bin", sequence.name, args.config)),
                &kept,
            )?;
        }
        write_json(
            &args
                .out
                .join(format!("{}.{}.json", sequence.name, args.config)),
            &report,
        )?;
        write_json(&args.out.join("summary.json"), &summarize(args)?)?;
    }
    eprintln!(
        "{} done in {:.1} s",
        args.config,
        started.elapsed().as_secs_f64()
    );
    Ok(true)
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
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(3),
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}
