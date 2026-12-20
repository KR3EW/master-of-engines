//! `moe-eval`: accuracy of a precision tier or backend against tier `exact`.
//!
//! ```text
//! moe-eval compare --model DIR --reference exact --candidate fast-v0 --set small \
//!     [--path read|write|both] [--stride N] [--threads N] --out accuracy.json
//! moe-eval reference-pack --model DIR --reference exact --set small \
//!     --out-read small.refpack [--out-write small.write.refpack]
//! moe-eval check accuracy.json
//! ```
//!
//! Run `moe-eval help` for every option. Progress goes to stderr; an interrupted run continues
//! where it stopped when it is started again with the same arguments.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use moe_draft::Policy;
use moe_eval::draft::DraftSettings;
use moe_eval::pack::Encoding;
use moe_eval::run::{
    ChooserSpec, Common, CompareArgs, PackArgs, Paths, check, compare, reference_pack,
};

const HELP: &str = "\
moe-eval: accuracy of a precision tier or backend against tier `exact`

USAGE
  moe-eval compare --model DIR --candidate WEIGHTS --out FILE [options]
  moe-eval reference-pack --model DIR [--out-read FILE] [--out-write FILE] [options]
  moe-eval check FILE [--reference-id ID]

WEIGHTS is a built-in recipe (exact, dense8-v0, fast-v0), a recipe file (*.json) or a
pack cache file built from the model.

COMMON OPTIONS
  --model DIR           model directory: params.json, tekken.json, *.safetensors
  --model-id ID         name of the model in result files (default: directory name)
  --reference WEIGHTS   weights of the reference (default: exact)
  --corpus DIR          evaluation corpus (default: eval/corpus)
  --set small|full      corpus set (default: small)
  --max-tokens N        cut every text after N tokens
  --neutral-chats       encode chats as a neutral transcript instead of the prompt format
  --path read|write|both  which paths (default: both)
  --stride N            score every N-th position on the read path (default: 1)
  --chunk N             rows per pass on the read path (default: 16)
  --prompt-tokens N     prompt tokens per text on the write path (default: 64)
  --new-tokens N        tokens written per prompt (default: 96)
  --chooser greedy|sample:SEED  token choice on the write path (default: sample:20261220,
                        the vendor's settings: temperature 1.0, min_p 0.005)
  --threads N           threads of the reference backend (default: all; the numbers do not
                        depend on it)

COMPARE
  --candidate WEIGHTS   weights of the candidate
  --reference-pack FILE read pack that replaces the reference on the read path
  --write-pack FILE     write pack that replaces the reference on the write path
  --draft gate|off|all|fixed:N  how the candidate drafts (default: gate, as the engine)
  --no-lookup           no drafts from the context
  --no-mtp              no drafts from the model's prediction head
  --max-rows N          rows per pass while writing (default: 16)
  --out FILE            the accuracy manifest

REFERENCE-PACK
  --out-read FILE       read pack: the reference's rows on the corpus texts
  --out-write FILE      write pack: what the reference writes after every prompt, with rows
  --encoding f32|f16    f32 logits (exact) or f16 log-probabilities (half size; default f32)

CHECK
  --reference-id ID     name of the reference for the leaderboard object (default:
                        <model-id>-exact)
";

struct Parsed {
    command: String,
    common: Common,
    reference: String,
    candidate: Option<String>,
    reference_pack: Option<PathBuf>,
    write_pack: Option<PathBuf>,
    draft: DraftSettings,
    out: Option<PathBuf>,
    out_read: Option<PathBuf>,
    out_write: Option<PathBuf>,
    encoding: Encoding,
    threads: Option<usize>,
    file: Option<PathBuf>,
    reference_id: Option<String>,
}

fn number(flag: &str, value: &str) -> Result<usize, String> {
    value
        .parse()
        .map_err(|_| format!("{flag} needs a whole number, found `{value}`"))
}

fn parse(args: Vec<String>) -> Result<Parsed, String> {
    let mut args = args.into_iter();
    let command = args.next().ok_or("no command; see `moe-eval help`")?;
    let mut parsed = Parsed {
        command,
        common: Common::new(PathBuf::new(), PathBuf::from("eval/corpus")),
        reference: String::from("exact"),
        candidate: None,
        reference_pack: None,
        write_pack: None,
        draft: DraftSettings::default(),
        out: None,
        out_read: None,
        out_write: None,
        encoding: Encoding::F32Logits,
        threads: None,
        file: None,
        reference_id: None,
    };
    let mut model: Option<PathBuf> = None;
    let mut model_id: Option<String> = None;
    while let Some(flag) = args.next() {
        if !flag.starts_with("--") {
            if parsed.file.is_some() {
                return Err(format!("unexpected argument `{flag}`"));
            }
            parsed.file = Some(PathBuf::from(flag));
            continue;
        }
        let switch = matches!(
            flag.as_str(),
            "--no-lookup" | "--no-mtp" | "--neutral-chats"
        );
        let value = if switch {
            String::new()
        } else {
            args.next().ok_or(format!("{flag} needs a value"))?
        };
        let c = &mut parsed.common;
        match flag.as_str() {
            "--model" => model = Some(PathBuf::from(value)),
            "--model-id" => model_id = Some(value),
            "--reference" => parsed.reference = value,
            "--candidate" => parsed.candidate = Some(value),
            "--corpus" => c.corpus = PathBuf::from(value),
            "--set" => c.set = value,
            "--max-tokens" => c.max_tokens = Some(number(&flag, &value)?),
            "--neutral-chats" => c.chat_template = false,
            "--path" => c.paths = Paths::parse(&value).map_err(|e| e.to_string())?,
            "--stride" => c.stride = number(&flag, &value)?.max(1),
            "--chunk" => c.chunk = number(&flag, &value)?.max(1),
            "--prompt-tokens" => c.prompt_tokens = number(&flag, &value)?.max(1),
            "--new-tokens" => c.new_tokens = number(&flag, &value)?.max(1),
            "--chooser" => c.chooser = ChooserSpec::parse(&value).map_err(|e| e.to_string())?,
            "--threads" => parsed.threads = Some(number(&flag, &value)?.max(1)),
            "--reference-pack" => parsed.reference_pack = Some(PathBuf::from(value)),
            "--write-pack" => parsed.write_pack = Some(PathBuf::from(value)),
            "--draft" => {
                parsed.draft.policy = match value.as_str() {
                    "gate" => Policy::Gate,
                    "off" => Policy::Off,
                    "all" => Policy::All,
                    other => match other.strip_prefix("fixed:") {
                        Some(depth) => Policy::FixedDepth(number(&flag, depth)?),
                        None => return Err(format!("--draft: unknown policy `{other}`")),
                    },
                }
            }
            "--no-lookup" => parsed.draft.lookup = false,
            "--no-mtp" => parsed.draft.mtp = false,
            "--max-rows" => parsed.draft.max_rows_per_pass = number(&flag, &value)?.max(1),
            "--out" => parsed.out = Some(PathBuf::from(value)),
            "--out-read" => parsed.out_read = Some(PathBuf::from(value)),
            "--out-write" => parsed.out_write = Some(PathBuf::from(value)),
            "--encoding" => {
                parsed.encoding = match value.as_str() {
                    "f32" => Encoding::F32Logits,
                    "f16" => Encoding::F16Logprobs,
                    other => return Err(format!("--encoding must be f32 or f16, found `{other}`")),
                }
            }
            "--reference-id" => parsed.reference_id = Some(value),
            other => return Err(format!("unknown option {other}; see `moe-eval help`")),
        }
    }
    if let Some(model) = model {
        let defaults = Common::new(model.clone(), PathBuf::new());
        parsed.common.model = model;
        parsed.common.model_id = model_id.unwrap_or(defaults.model_id);
    } else if let Some(id) = model_id {
        parsed.common.model_id = id;
    }
    Ok(parsed)
}

fn run(parsed: Parsed) -> Result<(), String> {
    if let Some(threads) = parsed.threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global()
            .map_err(|e| format!("--threads: {e}"))?;
    }
    let started = Instant::now();
    let mut progress = |line: &str| {
        eprintln!("[{:>9.1} s] {line}", started.elapsed().as_secs_f64());
    };
    let need_model = |p: &Parsed| {
        if p.common.model.as_os_str().is_empty() {
            Err(String::from("--model is missing"))
        } else {
            Ok(())
        }
    };
    match parsed.command.as_str() {
        "compare" => {
            need_model(&parsed)?;
            let args = CompareArgs {
                common: parsed.common,
                reference: parsed.reference,
                candidate: parsed.candidate.ok_or("--candidate is missing")?,
                reference_pack: parsed.reference_pack,
                write_pack: parsed.write_pack,
                draft: parsed.draft,
                out: parsed.out.ok_or("--out is missing")?,
            };
            compare(&args, &mut progress).map_err(|e| e.to_string())?;
            Ok(())
        }
        "reference-pack" => {
            need_model(&parsed)?;
            let args = PackArgs {
                common: parsed.common,
                reference: parsed.reference,
                encoding: parsed.encoding,
                out_read: parsed.out_read,
                out_write: parsed.out_write,
            };
            reference_pack(&args, &mut progress).map_err(|e| e.to_string())?;
            Ok(())
        }
        "check" => {
            let file = parsed.file.ok_or("check needs a manifest file")?;
            let reference_id = parsed
                .reference_id
                .unwrap_or_else(|| format!("{}-exact", parsed.common.model_id));
            let (lines, accuracy) = check(&file, &reference_id).map_err(|e| e.to_string())?;
            for line in lines {
                println!("{line}");
            }
            if let Some(accuracy) = accuracy {
                println!("leaderboard accuracy object (schema 0.2):");
                println!(
                    "{}",
                    serde_json::to_string_pretty(&accuracy).map_err(|e| e.to_string())?
                );
            }
            Ok(())
        }
        "help" | "--help" | "-h" => {
            print!("{HELP}");
            Ok(())
        }
        other => Err(format!("unknown command `{other}`; see `moe-eval help`")),
    }
}

fn main() -> ExitCode {
    let parsed = match parse(std::env::args().skip(1).collect()) {
        Ok(parsed) => parsed,
        Err(message) => {
            eprintln!("moe-eval: {message}");
            return ExitCode::from(2);
        }
    };
    match run(parsed) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("moe-eval: {message}");
            ExitCode::FAILURE
        }
    }
}
