//! `moe generate`: one prompt, one answer.

use std::io::Write as _;
use std::path::PathBuf;

use moe_engine::{Event, Finish, Policy, Request, SamplerParams};
use moe_tokenizer::{ChatRequest, Message, PromptFormat, SpecialTokenPolicy};
use serde_json::json;

use crate::model;

/// Arguments of `moe generate`.
#[derive(clap::Args)]
pub struct Args {
    /// Directory with params.json, the weight files and tekken.json.
    #[arg(long)]
    model: PathBuf,
    /// The user message.
    #[arg(long)]
    prompt: String,
    /// Largest number of tokens to generate.
    #[arg(long, default_value_t = 64)]
    max_tokens: u32,
    /// Seed of the sampler; without it the engine chooses one and reports it.
    #[arg(long)]
    seed: Option<u64>,
    /// Temperature; 0 is greedy. Default: the vendor's recommendation for the model (1.0 for
    /// Mistral 5 Nano).
    #[arg(long, allow_negative_numbers = true)]
    temperature: Option<f32>,
    /// Nucleus mass in (0, 1]; 1 turns the filter off. Default: the vendor's recommendation
    /// (off for Mistral 5 Nano).
    #[arg(long)]
    top_p: Option<f32>,
    /// Keep the k most likely tokens; 0 turns the filter off. Default: the vendor's
    /// recommendation (off for Mistral 5 Nano).
    #[arg(long)]
    top_k: Option<u32>,
    /// Keep tokens at least this likely relative to the most likely one. Default: the vendor's
    /// recommendation (0.005 for Mistral 5 Nano).
    #[arg(long)]
    min_p: Option<f32>,
    /// Write one token per pass, without drafts.
    #[arg(long)]
    no_draft: bool,
    /// How draft rows are chosen: gate, off, all, 1-2 (one row, or two where the second
    /// pays) or a fixed depth. The output is the same for every setting.
    #[arg(long, default_value = "gate", conflicts_with = "no_draft")]
    draft: String,
    /// Where drafts come from: `all` (every source the model and backend offer), `mtp` (only the
    /// MTP block) or `lookup` (only earlier occurrences in the conversation).
    #[arg(long, default_value = "all")]
    draft_sources: String,
    /// Print one JSON object instead of streaming text: text, tokens, finish reason, seed, the
    /// sampler settings and where they come from, usage, timings and the engine counters.
    #[arg(long)]
    json: bool,
    #[command(flatten)]
    backend: model::BackendArgs,
}

pub fn run(args: &Args) -> Result<String, String> {
    if args.backend.device_profile.is_some() {
        return Err("device profiles are available with serve and batch".into());
    }
    let draft = if args.no_draft {
        Policy::Off
    } else {
        model::parse_draft(&args.draft)?
    };
    let loaded = model::load(&args.model, None, &args.backend)?;
    let mut config = model::engine_config(&loaded, draft);
    match args.draft_sources.trim() {
        "all" => {}
        "mtp" => config.lookup = false,
        "lookup" => config.mtp = false,
        other => {
            return Err(format!(
                "draft sources: expected all, mtp or lookup, got {other:?}"
            ));
        }
    }
    let model::Loaded {
        backend, tokenizer, ..
    } = loaded;

    let format = PromptFormat::new(&tokenizer).map_err(|e| format!("prompt format: {e}"))?;
    let prompt = format
        .encode_chat(&ChatRequest {
            messages: vec![Message::user(args.prompt.as_str())],
            ..ChatRequest::default()
        })
        .map_err(|e| format!("cannot encode the prompt: {e}"))?;

    let engine = backend
        .start(config)
        .map_err(|e| format!("cannot start the engine: {e}"))?;
    let mut sampler = engine
        .recommended_sampling()
        .cloned()
        .unwrap_or_else(SamplerParams::default);
    let sampling_source = engine
        .recommended_sampling_source()
        .unwrap_or("sampler defaults")
        .to_owned();
    if let Some(temperature) = args.temperature {
        sampler.temperature = temperature;
    }
    if let Some(top_p) = args.top_p {
        sampler.top_p = top_p;
    }
    if let Some(top_k) = args.top_k {
        sampler.top_k = top_k;
    }
    if let Some(min_p) = args.min_p {
        sampler.min_p = min_p;
    }

    let generation = engine
        .generate(Request {
            prompt: prompt.tokens,
            sampler: sampler.clone(),
            seed: args.seed,
            max_tokens: args.max_tokens,
            stop_sequences: Vec::new(),
            logprobs: None,
            prediction: Vec::new(),
            copy_texts: Vec::new(),
            opening: None,
            cache_key: None,
            common: false,
            draft: None,
            pass_rule: None,
            background: false,
            urgent: false,
            pictures: Vec::new(),
            mask: None,
        })
        .map_err(|e| e.to_string())?;

    let mut decoder = tokenizer.stream_decoder(SpecialTokenPolicy::Ignore);
    let mut stdout = std::io::stdout();
    let mut text = String::new();
    let mut tokens = Vec::new();
    let mut summary = None;
    while let Some(event) = generation.recv() {
        match event {
            Event::Prompt { .. } => {}
            Event::Token { id, .. } => {
                tokens.push(id);
                let piece = decoder
                    .push(id)
                    .map_err(|e| format!("cannot decode token {id}: {e}"))?;
                if !args.json && !piece.is_empty() {
                    // A closed pipe ends the generation quietly.
                    if stdout
                        .write_all(piece.as_bytes())
                        .and_then(|()| stdout.flush())
                        .is_err()
                    {
                        generation.cancel();
                    }
                }
                text.push_str(&piece);
            }
            Event::End(end) => {
                summary = Some(end);
                break;
            }
        }
    }
    let Some(summary) = summary else {
        return Err("the engine stopped before the generation ended".to_owned());
    };
    let rest = decoder.finish();
    text.push_str(&rest);
    let finish = match &summary.finish {
        Finish::Eos | Finish::StopSequence(_) => "stop".to_owned(),
        Finish::Length => "length".to_owned(),
        Finish::Cancelled => "cancelled".to_owned(),
        Finish::Error(message) => return Err(format!("generation failed: {message}")),
    };
    let stats = engine.stats();
    let seconds = summary.generation_time.as_secs_f64();
    let rate = if seconds > 0.0 {
        f64::from(summary.completion_tokens) / seconds
    } else {
        0.0
    };

    if args.json {
        let given = |set: bool| {
            if set {
                "command line"
            } else {
                sampling_source.as_str()
            }
        };
        let object = json!({
            "model": engine.config().model_id,
            "backend": engine.backend_name(),
            "draft": draft_name(draft),
            "text": text,
            "tokens": tokens,
            "finish_reason": finish,
            "seed": summary.seed,
            "seed_chosen_by_engine": args.seed.is_none(),
            "sampler": {
                "temperature": shortest(sampler.temperature),
                "top_p": shortest(sampler.top_p),
                "top_k": sampler.top_k,
                "min_p": shortest(sampler.min_p),
                "source": {
                    "temperature": given(args.temperature.is_some()),
                    "top_p": given(args.top_p.is_some()),
                    "top_k": given(args.top_k.is_some()),
                    "min_p": given(args.min_p.is_some()),
                },
            },
            "usage": {
                "prompt_tokens": summary.prompt_tokens,
                "cached_tokens": summary.cached_tokens,
                "completion_tokens": summary.completion_tokens,
            },
            "timings": {
                "prompt_s": summary.prompt_time.as_secs_f64(),
                "generation_s": seconds,
                "tokens_per_second": rate,
            },
            "engine": stats.to_json(),
        });
        return serde_json::to_string_pretty(&object).map_err(|e| e.to_string());
    }

    if !rest.is_empty() {
        let _ = stdout.write_all(rest.as_bytes());
    }
    let _ = stdout.write_all(b"\n").and_then(|()| stdout.flush());
    eprintln!(
        "prompt: {} tokens ({} cached) in {:.3} s",
        summary.prompt_tokens,
        summary.cached_tokens,
        summary.prompt_time.as_secs_f64()
    );
    eprintln!(
        "generated: {} tokens in {:.3} s ({:.1} tokens/s), finish: {}, seed: {}",
        summary.completion_tokens, seconds, rate, finish, summary.seed
    );
    eprintln!(
        "passes: {} writing ({} rows: {} mandatory, {} draft, {} draft accepted, {} discarded), {} reading ({} rows)",
        stats.passes,
        stats.rows,
        stats.mandatory_rows,
        stats.draft_rows,
        stats.accepted_draft_rows,
        stats.discarded_rows,
        stats.prefill_passes,
        stats.prefill_rows
    );
    for source in &stats.sources {
        eprintln!(
            "draft source {}: {} proposals, {} rows, {} tokens accepted",
            source.name, source.proposals, source.rows, source.accepted
        );
    }
    Ok(String::new())
}

/// The draft setting as the command line spells it.
fn draft_name(policy: Policy) -> String {
    match policy {
        Policy::Gate => "gate".to_owned(),
        Policy::Off => "off".to_owned(),
        Policy::All => "all".to_owned(),
        Policy::OneOrTwo => "1-2".to_owned(),
        Policy::FixedDepth(depth) => depth.to_string(),
    }
}

/// An `f32` as the `f64` with the same shortest decimal form (`0.005`, not
/// `0.004999999888241291`).
fn shortest(value: f32) -> f64 {
    value.to_string().parse().unwrap_or(f64::from(value))
}
