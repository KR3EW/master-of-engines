//! A measuring run of the reference backend over fixed token sequences, written for the real
//! model: reference logits in short form, exact zeros after the squared ReLU, expert overlap
//! between neighbouring positions, the hit rate of the MTP draft head, and the distance of
//! lossy precision recipes from tier `exact`.
//!
//! ```text
//! cargo run --release -p moe-ref --example reference_run -- /path/to/model --out /path/to/results \
//!     --tokens german.tokens.txt --tokens english.tokens.txt \
//!     [--prefix 32] [--generate 32] [--recipe fast-v0] [--recipe dense8-v0] [--top 64] [--no-mtp]
//! ```
//!
//! Per token file (a list of token IDs, see `shared/compare.rs` for the formats):
//!
//! 1. With the weights of recipe `exact`, the first `--prefix` tokens of the file are fed as
//!    they are, then `--generate` tokens are generated greedily. One row per pass, committed
//!    at once. Written to `<name>.exact.json`.
//! 2. For every `--recipe`, the model is loaded again with that recipe and the same token
//!    sequence (prefix plus what `exact` generated) is fed; every position is compared with
//!    the logits of `exact`. Written to `<name>.vs-<recipe>.json`.
//!
//! One model is in memory at a time. `summary.json` collects the headline numbers. Progress
//! goes to standard error, one line per position. Nothing is written outside `--out`.

#[path = "shared/compare.rs"]
mod compare;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use moe_core::{Backend, PassOptions, Row, RowRequest};
use moe_pack::{Digest, Recipe};
use moe_ref::{ActivationSite, RefBackend, RefModel, RowStats, WeightSource};
use serde_json::{Value, json};

type AnyError = Box<dyn std::error::Error>;

struct Sequence {
    name: String,
    tokens: Vec<u32>,
}

struct Args {
    model: String,
    out: PathBuf,
    sequences: Vec<Sequence>,
    prefix: usize,
    generate: usize,
    recipes: Vec<String>,
    top: usize,
    mtp: bool,
}

const USAGE: &str = "usage: reference_run <model-dir> --out <dir> --tokens <file>... \
[--prefix N] [--generate N] [--recipe R]... [--top N] [--no-mtp]";

fn parse_args() -> Result<Args, String> {
    let mut model = None;
    let mut out = None;
    let mut sequences = Vec::new();
    let (mut prefix, mut generate, mut top, mut mtp) = (32usize, 32usize, 64usize, true);
    let mut recipes = Vec::new();
    let mut args = std::env::args().skip(1);
    let number = |value: Option<String>, what: &str| -> Result<usize, String> {
        value
            .and_then(|v| v.parse().ok())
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
                    .ok_or(format!("{path}: no file name"))?
                    .to_string();
                sequences.push(Sequence { name, tokens });
            }
            "--prefix" => prefix = number(args.next(), "--prefix")?,
            "--generate" => generate = number(args.next(), "--generate")?,
            "--top" => top = number(args.next(), "--top")?,
            "--recipe" => recipes.push(args.next().ok_or("--recipe needs a recipe")?),
            "--no-mtp" => mtp = false,
            other if other.starts_with("--") => return Err(format!("unknown option {other}")),
            _ if model.is_none() => model = Some(arg),
            _ => return Err(USAGE.to_string()),
        }
    }
    let (Some(model), Some(out)) = (model, out) else {
        return Err(USAGE.to_string());
    };
    if sequences.is_empty() {
        return Err("no --tokens file given".to_string());
    }
    for sequence in &sequences {
        if sequence.tokens.is_empty() {
            return Err(format!("{}: no tokens", sequence.name));
        }
    }
    let mut names: Vec<&str> = sequences.iter().map(|s| s.name.as_str()).collect();
    names.sort_unstable();
    names.dedup();
    if names.len() != sequences.len() {
        return Err("two token files have the same name before the first dot".to_string());
    }
    if prefix == 0 {
        return Err("--prefix must be at least 1".to_string());
    }
    Ok(Args {
        model,
        out,
        sequences,
        prefix,
        generate,
        recipes,
        top,
        mtp,
    })
}

/// A built-in recipe by name, or a recipe file.
fn load_recipe(spec: &str) -> Result<Recipe, AnyError> {
    if let Some(recipe) = Recipe::builtin(spec) {
        return Ok(recipe);
    }
    let json = std::fs::read_to_string(spec).map_err(|e| format!("recipe {spec}: {e}"))?;
    Ok(Recipe::from_json(&json)?)
}

fn write_json(path: &Path, value: &Value) -> Result<(), AnyError> {
    let mut text = serde_json::to_string_pretty(value)?;
    text.push('\n');
    // Written under a temporary name first, so that a reader never sees half a file.
    let temporary = path.with_extension("json.tmp");
    std::fs::write(&temporary, text).map_err(|e| format!("{}: {e}", temporary.display()))?;
    std::fs::rename(&temporary, path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(())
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

/// What the run with the `exact` weights keeps of a sequence.
struct ExactRun {
    /// The prefix followed by the generated tokens.
    tokens: Vec<u32>,
    /// Number of tokens taken from the file.
    prefix: usize,
    /// Logits of every position.
    logits: Vec<Vec<f32>>,
    /// Greedy token of every position (the model's choice for the next position).
    greedy: Vec<u32>,
    /// Feed-forward records of every position.
    rows: Vec<RowStats>,
    /// Draft tokens of the MTP head after every position but the last; empty without MTP.
    drafts: Vec<Vec<u32>>,
    /// Seconds per position, drafting included.
    seconds: Vec<f64>,
}

fn run_exact(
    backend: &mut RefBackend,
    sequence: &Sequence,
    args: &Args,
    mtp_depth: usize,
) -> Result<ExactRun, AnyError> {
    let prefix = args.prefix.min(sequence.tokens.len());
    let total = prefix + args.generate;
    let mut run = ExactRun {
        tokens: Vec::with_capacity(total),
        prefix,
        logits: Vec::with_capacity(total),
        greedy: Vec::with_capacity(total),
        rows: Vec::with_capacity(total),
        drafts: Vec::new(),
        seconds: Vec::with_capacity(total),
    };
    backend.open(0)?;
    backend.set_row_stats(true);
    let options = PassOptions {
        mtp_context: mtp_depth > 0,
    };
    for position in 0..total {
        let started = Instant::now();
        let token = if position < prefix {
            sequence.tokens[position]
        } else {
            run.greedy[position - 1]
        };
        let out = backend.forward(&[one_row(position, token)], &options)?;
        backend.commit(&[0])?;
        let logits = out.logits(0).ok_or("the backend returned no logits")?;
        let greedy = compare::argmax(logits);
        run.tokens.push(token);
        run.greedy.push(greedy);
        run.logits.push(logits.to_vec());
        run.rows.extend(backend.take_row_stats());
        if mtp_depth > 0 && position + 1 < total {
            // The draft starts from the token that really follows this position.
            let next = if position + 1 < prefix {
                sequence.tokens[position + 1]
            } else {
                greedy
            };
            run.drafts
                .push(backend.mtp_draft(0, next, mtp_depth)?.tokens);
        }
        let seconds = started.elapsed().as_secs_f64();
        run.seconds.push(seconds);
        eprintln!(
            "[{}] exact position {position}/{total} token {token} greedy {greedy} {seconds:.2} s",
            sequence.name
        );
    }
    backend.set_row_stats(false);
    backend.close(0)?;
    if run.rows.len() != total {
        return Err("row statistics are incomplete".into());
    }
    Ok(run)
}

fn site_name(site: ActivationSite) -> String {
    match site {
        ActivationSite::Routed(p) => format!("routed.{p}"),
        ActivationSite::Shared(p) => format!("shared.{p}"),
        ActivationSite::Dense(p) => format!("dense.{p}"),
        ActivationSite::MtpRouted => "mtp.routed".to_string(),
        ActivationSite::MtpShared => "mtp.shared".to_string(),
    }
}

fn fraction(part: u64, whole: u64) -> Value {
    if whole == 0 {
        Value::Null
    } else {
        json!(part as f64 / whole as f64)
    }
}

/// Exact zeros per site and per kind of site, over all rows.
fn zero_shares(rows: &[RowStats]) -> Value {
    let mut sites: BTreeMap<ActivationSite, (u64, u64)> = BTreeMap::new();
    for record in rows.iter().flat_map(|row| &row.records) {
        let entry = sites.entry(record.site).or_default();
        entry.0 += record.zeros() as u64;
        entry.1 += record.width as u64;
    }
    let mut kinds: BTreeMap<&str, (u64, u64)> = BTreeMap::new();
    let mut per_site = Vec::new();
    for (site, (zeros, total)) in &sites {
        let kind = match site {
            ActivationSite::Routed(_) => "routed",
            ActivationSite::Shared(_) => "shared",
            ActivationSite::Dense(_) => "dense",
            ActivationSite::MtpRouted => "mtp_routed",
            ActivationSite::MtpShared => "mtp_shared",
        };
        let entry = kinds.entry(kind).or_default();
        entry.0 += zeros;
        entry.1 += total;
        per_site.push(json!({
            "site": site_name(*site),
            "zeros": zeros,
            "values": total,
            "share": fraction(*zeros, *total),
        }));
    }
    let totals: BTreeMap<&str, Value> = kinds
        .iter()
        .map(|(kind, (zeros, total))| {
            let value = json!({
                "zeros": zeros, "values": total, "share": fraction(*zeros, *total)
            });
            (*kind, value)
        })
        .collect();
    json!({ "total": totals, "per_site": per_site })
}

fn and_into(mask: &mut [u64], other: &[u64]) {
    for (word, other) in mask.iter_mut().zip(other) {
        *word &= other;
    }
}

fn ones(mask: &[u64]) -> u64 {
    mask.iter().map(|word| word.count_ones() as u64).sum()
}

/// For groups of `group` consecutive rows computed together: which columns of the second
/// matrices are zero in every row of the group that reads them.
///
/// Routed experts: an expert is read if at least one row of the group chose it; a column of
/// its `w2` can be skipped if the activation is zero in all rows that chose it. Shared experts
/// and dense layers are read by every row. The MTP block is left out.
fn group_columns(rows: &[RowStats], group: usize) -> Value {
    #[derive(Default)]
    struct Sum {
        columns: u64,
        zero_in_all: u64,
    }
    /// Columns zero in all rows so far, number of rows, number of columns.
    type Seen = (Vec<u64>, usize, u64);
    let (mut routed, mut routed_by_all, mut shared, mut dense) = (
        Sum::default(),
        Sum::default(),
        Sum::default(),
        Sum::default(),
    );
    let (mut site_groups, mut experts_read, mut experts_of_all, mut choices) =
        (0u64, 0u64, 0u64, 0u64);
    for window in rows.chunks_exact(group) {
        // (site, expert) -> (mask of columns zero in all rows so far, number of rows).
        let mut seen: BTreeMap<(ActivationSite, Option<u32>), Seen> = BTreeMap::new();
        for record in window.iter().flat_map(|row| &row.records) {
            if matches!(
                record.site,
                ActivationSite::MtpRouted | ActivationSite::MtpShared
            ) {
                continue;
            }
            seen.entry((record.site, record.expert))
                .and_modify(|(mask, users, _)| {
                    and_into(mask, &record.zero_mask);
                    *users += 1;
                })
                .or_insert_with(|| (record.zero_mask.clone(), 1, record.width as u64));
        }
        let mut sites = std::collections::BTreeSet::new();
        for ((site, _), (mask, users, width)) in &seen {
            let sum = match site {
                ActivationSite::Routed(_) => {
                    sites.insert(*site);
                    experts_read += 1;
                    choices += *users as u64;
                    if *users == group {
                        experts_of_all += 1;
                        routed_by_all.columns += width;
                        routed_by_all.zero_in_all += ones(mask);
                    }
                    &mut routed
                }
                ActivationSite::Shared(_) => &mut shared,
                _ => &mut dense,
            };
            sum.columns += width;
            sum.zero_in_all += ones(mask);
        }
        site_groups += sites.len() as u64;
    }
    let part = |sum: &Sum| {
        json!({
            "columns": sum.columns,
            "zero_in_all_rows": sum.zero_in_all,
            "share": fraction(sum.zero_in_all, sum.columns),
        })
    };
    let mean = |count: u64| fraction(count, site_groups);
    json!({
        "rows_per_group": group,
        "groups": rows.len() / group,
        "routed_experts_read": part(&routed),
        "routed_experts_chosen_by_all_rows": part(&routed_by_all),
        "shared_experts": part(&shared),
        "dense_ffn": part(&dense),
        "mean_experts_read_per_sublayer": mean(experts_read),
        "mean_experts_chosen_by_all_rows_per_sublayer": mean(experts_of_all),
        "mean_expert_choices_per_sublayer": mean(choices),
    })
}

/// Share of the experts of a position that the next position chooses again, per routed
/// sublayer and over all of them.
fn expert_overlap(rows: &[RowStats]) -> Value {
    let mut sites: BTreeMap<ActivationSite, (u64, u64, u64)> = BTreeMap::new();
    for pair in rows.windows(2) {
        let routed = pair[0].records.iter().filter_map(|r| match r.site {
            ActivationSite::Routed(_) => Some(r.site),
            _ => None,
        });
        for site in routed.collect::<std::collections::BTreeSet<_>>() {
            let (a, b) = (pair[0].experts(site), pair[1].experts(site));
            let common = a.iter().filter(|e| b.contains(e)).count() as u64;
            let entry = sites.entry(site).or_default();
            entry.0 += common;
            entry.1 += a.len() as u64;
            entry.2 += 1;
        }
    }
    let (mut common, mut chosen) = (0u64, 0u64);
    let per_site: Vec<Value> = sites
        .iter()
        .map(|(site, (c, n, pairs))| {
            common += c;
            chosen += n;
            json!({ "site": site_name(*site), "pairs": pairs, "share": fraction(*c, *n) })
        })
        .collect();
    json!({
        "neighbouring_pairs": rows.len().saturating_sub(1),
        "share": fraction(common, chosen),
        "per_site": per_site,
    })
}

/// How often the MTP draft agrees with the main model, per draft depth.
///
/// The draft after position `t` starts from the token at `t + 1` and proposes the tokens at
/// `t + 2`, `t + 3`, ... Draft `k` is compared with the main model's greedy choice after
/// position `t + k`. It counts as a trial only if all earlier drafts of the same start equal
/// the tokens that really stand at their positions: otherwise the draft head continued from a
/// different text than the main model saw. In the generated part the real tokens are the
/// greedy ones, so the hit rate there is the rate at which a draft would be accepted.
fn mtp_hits(run: &ExactRun, depth: usize) -> Value {
    let total = run.tokens.len();
    // [region][depth] -> (trials, hits, hits regardless of the chain, comparisons in range)
    let mut counts = vec![vec![(0u64, 0u64, 0u64, 0u64); depth]; 2];
    let mut accepted = (0u64, 0u64);
    for (start, draft) in run.drafts.iter().enumerate() {
        let mut chain_valid = true;
        let mut run_length = 0u64;
        for (k, &proposed) in draft.iter().enumerate().take(depth) {
            // The main model's choice for position `start + k + 2`.
            let judge = start + k + 1;
            if judge >= total {
                break;
            }
            // Generated part: the judged choice became the next token of the sequence.
            let region = (judge + 1 >= run.prefix) as usize;
            let hit = proposed == run.greedy[judge];
            let entry = &mut counts[region][k];
            entry.3 += 1;
            entry.2 += hit as u64;
            if chain_valid {
                entry.0 += 1;
                entry.1 += hit as u64;
            }
            // The token that really stands at the proposed position, if the run got there.
            let real = run.tokens.get(judge + 1).copied();
            let matches_text = real == Some(proposed);
            if chain_valid && matches_text {
                run_length += 1;
            }
            chain_valid &= matches_text;
        }
        if start + 1 >= run.prefix && start + depth + 1 < total {
            accepted.0 += run_length;
            accepted.1 += 1;
        }
    }
    let region = |index: usize| -> Vec<Value> {
        counts[index]
            .iter()
            .enumerate()
            .map(|(k, (trials, hits, any, in_range))| {
                json!({
                    "depth": k + 1,
                    "trials": trials,
                    "hits": hits,
                    "hit_rate": fraction(*hits, *trials),
                    "comparisons": in_range,
                    "hits_ignoring_earlier_drafts": any,
                })
            })
            .collect()
    };
    json!({
        "depth": depth,
        "prefix_part": region(0),
        "generated_part": region(1),
        "generated_part_mean_accepted_drafts": fraction(accepted.0, accepted.1),
        "generated_part_starts": accepted.1,
    })
}

fn short_logits(logits: &[f32], top: usize) -> Value {
    let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
    let listed: Vec<Value> = compare::top(logits, top)
        .into_iter()
        .map(|(token, logit)| json!([token, logit]))
        .collect();
    json!({
        "logsumexp": compare::log_sum_exp(logits),
        "sha256_f32le": Digest::of(&bytes).to_string(),
        "top": listed,
    })
}

fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<f64>() / values.len() as f64
    }
}

fn exact_report(run: &ExactRun, args: &Args, depth: usize, model: &RefModel) -> Value {
    let positions: Vec<Value> = (0..run.tokens.len())
        .map(|p| {
            let mut entry = short_logits(&run.logits[p], args.top);
            entry["position"] = json!(p);
            entry["token"] = json!(run.tokens[p]);
            entry["greedy_next"] = json!(run.greedy[p]);
            entry["from_file"] = json!(p < run.prefix);
            entry["seconds"] = json!(run.seconds[p]);
            if let Some(draft) = run.drafts.get(p) {
                entry["mtp_draft"] = json!(draft);
            }
            entry
        })
        .collect();
    let groups: Vec<Value> = [1usize, 2, 4, 8]
        .into_iter()
        .filter(|g| *g <= run.rows.len())
        .map(|g| group_columns(&run.rows, g))
        .collect();
    json!({
        "weights": model.weights_label(),
        "tokens": run.tokens,
        "tokens_from_file": run.prefix,
        "tokens_generated": run.tokens.len() - run.prefix,
        "zeros_after_squared_relu": zero_shares(&run.rows),
        "zero_columns_by_group": groups,
        "expert_overlap": expert_overlap(&run.rows),
        "mtp": if depth > 0 { mtp_hits(run, depth) } else { Value::Null },
        "seconds_per_position_mean": mean(&run.seconds),
        "positions": positions,
    })
}

/// Feeds the sequence of `exact` with another recipe and compares every position.
fn run_comparison(
    backend: &mut RefBackend,
    name: &str,
    recipe: &str,
    reference: &ExactRun,
    top: usize,
) -> Result<Value, AnyError> {
    backend.open(0)?;
    let total = reference.tokens.len();
    let (mut klds, mut positions) = (Vec::with_capacity(total), Vec::with_capacity(total));
    let (mut equal, mut largest) = (0usize, 0f32);
    for (position, &token) in reference.tokens.iter().enumerate() {
        let started = Instant::now();
        let out = backend.forward(&[one_row(position, token)], &PassOptions::default())?;
        backend.commit(&[0])?;
        let logits = out.logits(0).ok_or("the backend returned no logits")?;
        let diff = compare::compare_logits(&reference.logits[position], logits);
        klds.push(diff.kld);
        equal += diff.top1_equal() as usize;
        largest = largest.max(diff.max_abs_diff);
        let mut entry = short_logits(logits, top.min(8));
        entry["position"] = json!(position);
        entry["kld"] = json!(diff.kld);
        entry["top1_exact"] = json!(diff.top1_reference);
        entry["top1"] = json!(diff.top1_other);
        entry["max_abs_logit_diff"] = json!(diff.max_abs_diff);
        positions.push(entry);
        eprintln!(
            "[{name}] {recipe} position {position}/{total} KLD {:.3e} {:.2} s",
            diff.kld,
            started.elapsed().as_secs_f64()
        );
    }
    backend.close(0)?;
    let worst = klds.iter().fold(0f64, |m, &v| m.max(v));
    Ok(json!({
        "weights": backend.model().weights_label(),
        "reference": "recipe:exact",
        "positions_compared": total,
        "kld_mean": mean(&klds),
        "kld_max": worst,
        "top1_agreement": equal as f64 / total.max(1) as f64,
        "max_abs_logit_diff": largest,
        "positions": positions,
    }))
}

fn run(args: &Args) -> Result<(), AnyError> {
    std::fs::create_dir_all(&args.out).map_err(|e| format!("{}: {e}", args.out.display()))?;
    let recipes: Vec<Recipe> = args
        .recipes
        .iter()
        .map(|spec| load_recipe(spec))
        .collect::<Result<_, _>>()?;
    let started = Instant::now();
    let mut summary = json!({
        "model": Path::new(&args.model).file_name().and_then(|n| n.to_str()),
        "threads": rayon::current_num_threads(),
        "sequences": {},
    });

    // Tier exact: reference values, zeros, overlap, MTP.
    let exact = Recipe::exact();
    let model = RefModel::load_from(&args.model, WeightSource::Recipe(&exact))?;
    let depth = match (&model.desc().mtp, args.mtp) {
        (Some(mtp), true) => mtp.depth,
        _ => 0,
    };
    let vocab = model.desc().vocab;
    for sequence in &args.sequences {
        let limit = sequence.tokens.iter().take(args.prefix).max().copied();
        if limit.is_some_and(|token| token as usize >= vocab) {
            return Err(format!("{}: a token is outside the vocabulary", sequence.name).into());
        }
    }
    summary["exact_load_seconds"] = json!(started.elapsed().as_secs_f64());
    summary["decoded_weight_bytes"] = json!(model.heap_weight_bytes());
    let mut backend = RefBackend::new(model);
    eprintln!(
        "loaded exact in {:.1} s: {:.2} GiB of decoded weights, {:.1} MiB per uncommitted row, {} threads",
        started.elapsed().as_secs_f64(),
        backend.model().heap_weight_bytes() as f64 / (1u64 << 30) as f64,
        backend.pending_row_bytes(true) as f64 / (1u64 << 20) as f64,
        rayon::current_num_threads()
    );
    let mut runs = Vec::with_capacity(args.sequences.len());
    for sequence in &args.sequences {
        let run = run_exact(&mut backend, sequence, args, depth)?;
        let report = exact_report(&run, args, depth, backend.model());
        write_json(
            &args.out.join(format!("{}.exact.json", sequence.name)),
            &report,
        )?;
        summary["sequences"][&sequence.name] = json!({
            "positions": run.tokens.len(),
            "seconds_per_position_mean": report["seconds_per_position_mean"],
            "zeros_after_squared_relu": report["zeros_after_squared_relu"]["total"],
            "zero_columns_by_group": report["zero_columns_by_group"],
            "expert_overlap_share": report["expert_overlap"]["share"],
            "mtp": report["mtp"],
            "recipes": {},
        });
        write_json(&args.out.join("summary.json"), &summary)?;
        runs.push(run);
    }
    drop(backend);

    // The lossy recipes against exact, one model at a time.
    for recipe in &recipes {
        let loading = Instant::now();
        let model = RefModel::load_from(&args.model, WeightSource::Recipe(recipe))?;
        eprintln!(
            "loaded {} in {:.1} s",
            recipe.name,
            loading.elapsed().as_secs_f64()
        );
        let mut backend = RefBackend::new(model);
        for (sequence, reference) in args.sequences.iter().zip(&runs) {
            let report = run_comparison(
                &mut backend,
                &sequence.name,
                &recipe.name,
                reference,
                args.top,
            )?;
            let file = format!("{}.vs-{}.json", sequence.name, recipe.name);
            write_json(&args.out.join(file), &report)?;
            summary["sequences"][&sequence.name]["recipes"][&recipe.name] = json!({
                "kld_mean": report["kld_mean"],
                "kld_max": report["kld_max"],
                "top1_agreement": report["top1_agreement"],
                "max_abs_logit_diff": report["max_abs_logit_diff"],
            });
            write_json(&args.out.join("summary.json"), &summary)?;
        }
    }
    summary["total_seconds"] = json!(started.elapsed().as_secs_f64());
    summary["complete"] = json!(true);
    write_json(&args.out.join("summary.json"), &summary)?;
    eprintln!("done in {:.1} s", started.elapsed().as_secs_f64());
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
