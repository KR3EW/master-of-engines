//! Runs a token sequence with the weights of two precision recipes and prints, per position,
//! how far the second is from the first: KLD, greedy token, largest logit difference.
//!
//! ```text
//! cargo run --release -p moe-ref --example compare_recipes -- /path/to/model 1,5,9,200
//! cargo run --release -p moe-ref --example compare_recipes -- /path/to/model tokens.i32 \
//!     --reference exact --recipe fast-v0 [--recipe dense8-v0] [--recipe my-recipe.json]
//! ```
//!
//! A recipe is the name of a built-in recipe of `moe-pack` (`exact`, `dense8-v0`, `fast-v0`) or
//! a recipe file. The weights are packed in memory and decoded again; no cache file is
//! written. The models are loaded one after the other, so the memory need is that of one
//! model plus the reference logits (4 bytes times vocabulary times positions).
//!
//! This is a small tool for a single sequence. Corpus handling and reporting live in the
//! evaluation crate.

#[path = "shared/compare.rs"]
mod compare;

use std::process::ExitCode;

use moe_core::{Backend, PassOptions, Row, RowRequest};
use moe_pack::Recipe;
use moe_ref::{RefBackend, RefModel, WeightSource};

struct Args {
    model: String,
    tokens: Vec<u32>,
    reference: String,
    recipes: Vec<String>,
}

fn parse_args() -> Result<Args, String> {
    let mut positional = Vec::new();
    let mut reference = "exact".to_string();
    let mut recipes = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--reference" => reference = args.next().ok_or("--reference needs a recipe")?,
            "--recipe" => recipes.push(args.next().ok_or("--recipe needs a recipe")?),
            other if other.starts_with("--") => return Err(format!("unknown option {other}")),
            _ => positional.push(arg),
        }
    }
    let [model, tokens] = positional.as_slice() else {
        return Err(
            "usage: compare_recipes <model-dir> <tokens> [--reference R] [--recipe R]...".into(),
        );
    };
    let tokens = compare::parse_tokens(tokens)?;
    if tokens.is_empty() {
        return Err("no tokens given".into());
    }
    if recipes.is_empty() {
        recipes.push("fast-v0".to_string());
    }
    Ok(Args {
        model: model.clone(),
        tokens,
        reference,
        recipes,
    })
}

/// A built-in recipe by name, or a recipe file.
fn load_recipe(spec: &str) -> Result<Recipe, Box<dyn std::error::Error>> {
    if let Some(recipe) = Recipe::builtin(spec) {
        return Ok(recipe);
    }
    let json = std::fs::read_to_string(spec).map_err(|e| format!("recipe {spec}: {e}"))?;
    Ok(Recipe::from_json(&json)?)
}

/// The logits of every position, one committed row after the other.
fn logits_of(
    model_dir: &str,
    recipe: &Recipe,
    tokens: &[u32],
) -> Result<Vec<Vec<f32>>, Box<dyn std::error::Error>> {
    let model = RefModel::load_from(model_dir, WeightSource::Recipe(recipe))?;
    let mut backend = RefBackend::new(model);
    backend.open(0)?;
    let mut rows = Vec::with_capacity(tokens.len());
    for (position, &token) in tokens.iter().enumerate() {
        let request = RowRequest {
            row: Row {
                conversation: 0,
                position: position as u64,
                parent: None,
            },
            token,
            logits: true,
        };
        let out = backend.forward(&[request], &PassOptions::default())?;
        backend.commit(&[0])?;
        rows.push(out.logits(0).unwrap_or(&[]).to_vec());
    }
    Ok(rows)
}

fn run(args: &Args) -> Result<(), Box<dyn std::error::Error>> {
    let reference_recipe = load_recipe(&args.reference)?;
    let reference = logits_of(&args.model, &reference_recipe, &args.tokens)?;
    for spec in &args.recipes {
        let recipe = load_recipe(spec)?;
        let other = logits_of(&args.model, &recipe, &args.tokens)?;
        println!(
            "\n{} against {} ({} positions)",
            recipe.name,
            reference_recipe.name,
            args.tokens.len()
        );
        println!(
            "{:>6} {:>8} {:>12} {:>10} {:>10} {:>12}",
            "pos", "token", "KLD", "top-1 ref", "top-1", "max |diff|"
        );
        let (mut sum, mut worst, mut equal, mut largest) = (0f64, 0f64, 0usize, 0f32);
        for (position, (p, q)) in reference.iter().zip(&other).enumerate() {
            let diff = compare::compare_logits(p, q);
            sum += diff.kld;
            worst = worst.max(diff.kld);
            equal += diff.top1_equal() as usize;
            largest = largest.max(diff.max_abs_diff);
            println!(
                "{position:>6} {:>8} {:>12.4e} {:>10} {:>10}{} {:>11.4e}",
                args.tokens[position],
                diff.kld,
                diff.top1_reference,
                diff.top1_other,
                if diff.top1_equal() { " " } else { "*" },
                diff.max_abs_diff
            );
        }
        let n = reference.len();
        println!(
            "mean KLD {:.4e} | max KLD {worst:.4e} | top-1 equal {equal}/{n} ({:.1} %) | max |logit diff| {largest:.4e}",
            sum / n as f64,
            100.0 * equal as f64 / n as f64
        );
    }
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
