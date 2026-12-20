//! Packs a checkpoint with one or more recipes and prints sizes, error measures and speed.
//!
//! ```text
//! cargo run --release -p moe-pack --example pack_report -- /path/to/model \
//!     [--recipe exact|dense8-v0|fast-v0|recipe.json]... [--out DIR] [--plan] [--no-measure] \
//!     [--full-fingerprint] [--json] [--print-recipe]
//! ```
//!
//! - With `--print-recipe` the chosen recipes are printed as JSON and nothing else happens (the
//!   model directory is not opened). A starting point for own recipes.
//! - Without `--plan` the checkpoint is packed into `--out` (default: the model directory) and
//!   the cache is opened again and verified.
//! - With `--plan` only the headers are read: the table shows what the cache would contain and
//!   how many bytes a decoder reads per token. This works on header-only placeholder files.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use moe_format::mistral::Group;
use moe_format::{MistralCheckpoint, Summary};
use moe_pack::{
    CacheKey, FingerprintMode, PackCache, PackFormat, PackOptions, PackPlan, Recipe,
    pack_checkpoint,
};

struct Args {
    model: PathBuf,
    recipes: Vec<String>,
    out: Option<PathBuf>,
    plan: bool,
    measure: bool,
    fingerprint: FingerprintMode,
    json: bool,
    print_recipe: bool,
}

fn parse_args() -> Result<Args, String> {
    let mut args = std::env::args().skip(1);
    let mut parsed = Args {
        model: PathBuf::new(),
        recipes: Vec::new(),
        out: None,
        plan: false,
        measure: true,
        fingerprint: FingerprintMode::Quick,
        json: false,
        print_recipe: false,
    };
    let mut model = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--recipe" => parsed
                .recipes
                .push(args.next().ok_or("--recipe needs a value")?),
            "--out" => parsed.out = Some(args.next().ok_or("--out needs a value")?.into()),
            "--plan" => parsed.plan = true,
            "--no-measure" => parsed.measure = false,
            "--full-fingerprint" => parsed.fingerprint = FingerprintMode::Full,
            "--json" => parsed.json = true,
            "--print-recipe" => parsed.print_recipe = true,
            other if other.starts_with("--") => return Err(format!("unknown option {other}")),
            other => model = Some(PathBuf::from(other)),
        }
    }
    parsed.model = model.ok_or("usage: pack_report <model dir> [--recipe NAME|FILE]... [--out DIR] [--plan] [--no-measure] [--full-fingerprint] [--json] [--print-recipe]")?;
    if parsed.recipes.is_empty() {
        parsed.recipes = Recipe::BUILTIN.iter().map(|s| s.to_string()).collect();
    }
    Ok(parsed)
}

fn load_recipe(spec: &str) -> Result<Recipe, String> {
    if let Some(recipe) = Recipe::builtin(spec) {
        return Ok(recipe);
    }
    let text = std::fs::read_to_string(spec)
        .map_err(|e| format!("{spec}: not a built-in recipe and not readable as a file: {e}"))?;
    Recipe::from_json(&text).map_err(|e| format!("{spec}: {e}"))
}

fn mb(bytes: u64) -> f64 {
    bytes as f64 / 1e6
}

fn print_plan(checkpoint: &MistralCheckpoint, plan: &PackPlan) {
    println!(
        "\n== recipe {} (hash {}) : plan ==",
        plan.recipe.name,
        plan.recipe.hash().short()
    );
    println!(
        "{:<30} {:<18} {:<9} {:>7} {:>15} {:>12} {:>12} {:>6}",
        "group", "class", "format", "tensors", "weights", "source MB", "recipe MB", "bits"
    );
    for size in &plan.sizes {
        let bits = if size.elements > 0 {
            size.recipe_bytes as f64 * 8.0 / size.elements as f64
        } else {
            0.0
        };
        println!(
            "{:<30} {:<18} {:<9} {:>7} {:>15} {:>12.1} {:>12.1} {:>6.2}",
            size.group.label(),
            size.class.label(),
            size.format.label(),
            size.tensors,
            size.elements,
            mb(size.source_bytes),
            mb(size.recipe_bytes),
            bits
        );
    }
    let sum = |keep: &dyn Fn(Group) -> bool| -> (u64, u64) {
        plan.sizes
            .iter()
            .filter(|s| keep(s.group))
            .fold((0, 0), |acc, s| {
                (acc.0 + s.source_bytes, acc.1 + s.recipe_bytes)
            })
    };
    let trunk = sum(&|g| g.is_dense_trunk());
    let head = sum(&|g| g == Group::OutputHead);
    let per_token = Summary::new(checkpoint).per_token;
    let experts = per_token.expert_bytes;
    println!("bytes read per token (dense trunk and head completely, top-k routed experts):");
    println!(
        "  dense trunk   {:>10.1} MB  (as stored {:>10.1} MB)",
        mb(trunk.1),
        mb(trunk.0)
    );
    println!(
        "  output head   {:>10.1} MB  (as stored {:>10.1} MB)",
        mb(head.1),
        mb(head.0)
    );
    println!("  routed experts{:>10.1} MB  (unchanged)", mb(experts));
    println!(
        "  total         {:>10.1} MB  (as stored {:>10.1} MB)",
        mb(trunk.1 + head.1 + experts),
        mb(trunk.0 + head.0 + experts)
    );
    println!(
        "cache: {} tensors, {} part(s), {:.1} MB in files ({:.1} MB planes), packed from {:.1} MB of source weights",
        plan.tensors.len(),
        plan.parts.len(),
        mb(plan.file_bytes()),
        mb(plan.packed_bytes()),
        mb(plan.source_bytes())
    );
    let nominal: f64 = plan
        .tensors
        .iter()
        .map(|t| t.elements as f64 * t.format.bits_per_weight() / 8.0)
        .sum();
    println!(
        "  row padding (codes to 64 bytes, scales to 8): {:.1} MB of the planes ({:.2} %)",
        (plan.packed_bytes() as f64 - nominal) / 1e6,
        (plan.packed_bytes() as f64 / nominal.max(1.0) - 1.0) * 100.0
    );
    for (name, part) in plan.file_names().iter().zip(&plan.parts) {
        println!(
            "  {name}: {} bytes, header {} bytes, {} tensors",
            part.file_len, part.header_len, part.count
        );
    }
}

fn run() -> Result<(), String> {
    let args = parse_args()?;
    if args.print_recipe {
        for spec in &args.recipes {
            println!("{}", load_recipe(spec)?.to_json());
        }
        return Ok(());
    }
    let checkpoint = MistralCheckpoint::open(&args.model).map_err(|e| e.to_string())?;
    let out = args.out.clone().unwrap_or_else(|| args.model.clone());
    for spec in &args.recipes {
        let recipe = load_recipe(spec)?;
        if args.plan {
            let started = Instant::now();
            let key = CacheKey::for_checkpoint(&checkpoint, &recipe, args.fingerprint)
                .map_err(|e| e.to_string())?;
            let plan = PackPlan::new(
                &checkpoint,
                &recipe,
                key,
                moe_pack::pack::DEFAULT_MAX_PART_BYTES,
            )
            .map_err(|e| e.to_string())?;
            let seconds = started.elapsed().as_secs_f64();
            if args.json {
                let json = serde_json::json!({
                    "recipe": plan.recipe,
                    "recipe_hash": plan.recipe.hash(),
                    "key_id": plan.key.id(),
                    "sizes": plan.sizes,
                    "parts": plan.parts,
                    "file_bytes": plan.file_bytes(),
                    "packed_bytes": plan.packed_bytes(),
                    "source_bytes": plan.source_bytes(),
                });
                println!("{json}");
            } else {
                print_plan(&checkpoint, &plan);
                println!(
                    "planned in {:.1} ms (fingerprint and layout)",
                    seconds * 1e3
                );
            }
            continue;
        }

        let options = PackOptions {
            measure: args.measure,
            fingerprint: args.fingerprint,
            ..PackOptions::default()
        };
        let outcome =
            pack_checkpoint(&checkpoint, &recipe, &out, &options).map_err(|e| e.to_string())?;
        let report = &outcome.report;
        let started = Instant::now();
        let cache = PackCache::open(&out, &recipe, &outcome.key).map_err(|e| e.to_string())?;
        let open_seconds = started.elapsed().as_secs_f64();
        let started = Instant::now();
        cache.verify().map_err(|e| e.to_string())?;
        let verify_seconds = started.elapsed().as_secs_f64();
        if args.json {
            println!(
                "{}",
                serde_json::to_string(report).map_err(|e| e.to_string())?
            );
            continue;
        }
        println!(
            "\n== recipe {} (hash {}, key {}) ==",
            report.recipe,
            report.recipe_hash.short(),
            report.key_id.short()
        );
        println!(
            "{:<18} {:<9} {:>7} {:>12} {:>10} {:>10} | {:>10} {:>10} {:>10} {:>8} | {:>10} {:>8}",
            "class",
            "format",
            "tensors",
            "weights",
            "source MB",
            "packed MB",
            "relSqErr",
            "worst",
            "max/rms",
            "changed",
            "relSq(st)",
            "chg(st)"
        );
        let row = |label: &str,
                   format: &str,
                   tensors: u64,
                   elements: u64,
                   source: u64,
                   packed: u64,
                   normative: &moe_pack::ErrorStats,
                   worst: f64,
                   stored: &moe_pack::ErrorStats| {
            println!(
                "{:<18} {:<9} {:>7} {:>12} {:>10.2} {:>10.2} | {:>10.3e} {:>10.3e} {:>10.3} {:>7.1}% | {:>10.3e} {:>7.1}%",
                label,
                format,
                tensors,
                elements,
                mb(source),
                mb(packed),
                normative.relative_sq_error(),
                worst,
                normative.max_error_over_rms(),
                normative.changed_fraction() * 100.0,
                stored.relative_sq_error(),
                stored.changed_fraction() * 100.0
            );
        };
        let classes = report.by_class();
        for class in &classes {
            row(
                class.class.label(),
                class.format.label(),
                class.tensors,
                class.elements,
                class.source_bytes,
                class.packed_bytes,
                &class.vs_normative,
                class.worst_tensor_relative_sq_error,
                &class.vs_stored,
            );
        }
        let (stored, normative) = report.totals();
        let worst = classes
            .iter()
            .fold(0f64, |m, c| m.max(c.worst_tensor_relative_sq_error));
        row(
            "all packed",
            "",
            report.tensors.len() as u64,
            report.tensors.iter().map(|t| t.elements).sum(),
            report.source_bytes,
            report.packed_bytes,
            &normative,
            worst,
            &stored,
        );
        println!(
            "(left block: against the normative weights = tier exact; right block: against the stored BF16 values)"
        );
        let formats: Vec<String> = PackFormat::PACKED
            .iter()
            .filter(|f| report.tensors.iter().any(|t| t.format == **f))
            .map(|f| f.label().to_string())
            .collect();
        println!(
            "packed {:.3} GB of source weights in {:.3} s: {:.3} GB/s ({}; formats: {}), cache files {:.2} MB in {} part(s)",
            report.source_bytes as f64 / 1e9,
            report.seconds,
            report.source_gb_per_second(),
            if report.measured {
                "with error measurement"
            } else {
                "without error measurement"
            },
            formats.join(", "),
            mb(report.file_bytes),
            outcome.files.len()
        );
        println!(
            "opened and checked headers in {:.2} ms, verified all checksums in {:.1} ms",
            open_seconds * 1e3,
            verify_seconds * 1e3
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("error: {message}");
            ExitCode::FAILURE
        }
    }
}
