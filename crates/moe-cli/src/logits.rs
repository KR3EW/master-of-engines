//! `moe logits`: every logit the model gives at chosen places of given token sequences, so that
//! anybody can compare them with those of another engine or of the original model.
//!
//! The tokens go the way they go in a server: what stands before the first place is read as a
//! prompt, its last token and all that follow are computed by the write path, with the next token
//! given instead of drawn. So the numbers are those of the weights, switches and kernels a server
//! with the same options has. `docs/measure-accuracy.md` describes the files.

use std::io::{BufWriter, Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::time::Instant;

use moe_core::{Backend, ConversationId, PassOptions, PrefillRequest, Row, RowRequest};
use serde_json::{Value, json};
use sha2::{Digest as _, Sha256};

use crate::model::{self, AnyBackend};

/// Name of the format in `manifest.json`.
const FORMAT: &str = "moe-logits";
const FORMAT_VERSION: u32 = 1;
const CONVERSATION: ConversationId = 1 << 42;

/// Arguments of `moe logits`.
#[derive(clap::Args)]
pub struct Args {
    /// Directory with params.json, tekken.json and the consolidated*.safetensors files.
    #[arg(long)]
    pub(crate) model: PathBuf,
    /// The sequences: a JSON array, or one JSON object per line. Each has `ids`, its token ids, and
    /// may have `positions`, ascending: for position P the logits after the first P tokens are
    /// written, those that predict token P (counted from 0). Default: all from 1 on. Other fields
    /// are ignored. No token is added.
    #[arg(long)]
    pub(crate) input: PathBuf,
    /// Directory for the files: `window-000.f32` and so on, and `manifest.json`. The same call goes
    /// on where an earlier one ended.
    #[arg(long)]
    pub(crate) out: PathBuf,
    /// Tokens per write pass: 1, as without drafts, up to 8. A server verifies drafts in passes of
    /// several tokens, whose kernels add in another order.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..=8))]
    pub(crate) rows: u32,
    #[command(flatten)]
    pub(crate) backend: model::BackendArgs,
}

/// One sequence and the places wanted of it.
#[derive(Debug, PartialEq)]
struct Window {
    ids: Vec<u32>,
    positions: Vec<usize>,
}

fn windows(text: &str, vocab: u32) -> Result<Vec<Window>, String> {
    let list: Vec<Value> = if text.trim_start().starts_with('[') {
        serde_json::from_str(text).map_err(|e| e.to_string())?
    } else {
        let lines = text.lines().enumerate();
        lines
            .filter(|(_, l)| !l.trim().is_empty())
            .map(|(i, l)| serde_json::from_str(l).map_err(|e| format!("line {}: {e}", i + 1)))
            .collect::<Result<_, _>>()?
    };
    if list.is_empty() {
        return Err("no sequence".into());
    }
    list.iter()
        .enumerate()
        .map(|(i, v)| window(v, vocab).map_err(|e| format!("sequence {i}: {e}")))
        .collect()
}

fn window(v: &Value, vocab: u32) -> Result<Window, String> {
    let ids = v["ids"].as_array().ok_or("no array `ids`")?;
    let ids: Vec<u32> = ids
        .iter()
        .map(|id| {
            let id = id.as_u64().and_then(|id| u32::try_from(id).ok());
            id.filter(|id| *id < vocab)
                .ok_or_else(|| format!("a token id is not a number below {vocab}"))
        })
        .collect::<Result<_, _>>()?;
    if ids.is_empty() {
        return Err("`ids` is empty".into());
    }
    let positions: Vec<usize> = match &v["positions"] {
        Value::Null => (1..=ids.len()).collect(),
        Value::Array(list) => list
            .iter()
            .map(|p| p.as_u64().and_then(|p| usize::try_from(p).ok()))
            .collect::<Option<_>>()
            .ok_or("a position is not a number")?,
        _ => return Err("`positions` is not an array".into()),
    };
    let inside = positions.iter().all(|p| (1..=ids.len()).contains(p));
    if positions.is_empty() || !inside || !positions.is_sorted_by(|a, b| a < b) {
        return Err(format!(
            "`positions` has to be ascending, from 1 to {} (the number of tokens)",
            ids.len()
        ));
    }
    Ok(Window { ids, positions })
}

/// Computes a window and hands every wanted row to `sink`, in order.
fn compute<B: Backend>(
    backend: &mut B,
    window: &Window,
    chunk: usize,
    rows: usize,
    sink: &mut dyn FnMut(&[f32]) -> Result<(), String>,
) -> Result<(), String>
where
    B::Error: std::fmt::Display,
{
    let said = |e: B::Error| e.to_string();
    // As a server with drafts has it.
    let options = PassOptions {
        mtp_context: backend.desc().mtp.is_some(),
    };
    let (first, last) = (
        window.positions[0],
        window.positions[window.positions.len() - 1],
    );
    backend.open(CONVERSATION).map_err(said)?;
    // A server reads all but the last token of a prompt; that one gives the first logits.
    let mut at = first - 1;
    if at > 0 {
        let request = PrefillRequest {
            conversation: CONVERSATION,
            tokens: window.ids[..at].to_vec(),
            options,
            chunk,
            ..PrefillRequest::default()
        };
        let mut task = backend.prefill_begin(request).map_err(said)?;
        while !backend.prefill_step(&mut task).map_err(said)?.done {}
    }
    let mut wanted = window.positions.iter().copied().peekable();
    while at < last {
        let end = (at + rows).min(last);
        let pass: Vec<RowRequest> = (at..end)
            .map(|i| RowRequest {
                row: Row {
                    conversation: CONVERSATION,
                    position: i as u64,
                    parent: (i - at).checked_sub(1).map(|p| p as u32),
                },
                token: window.ids[i],
                logits: wanted.next_if_eq(&(i + 1)).is_some(),
            })
            .collect();
        let output = backend.forward(&pass, &options).map_err(said)?;
        for (i, row) in pass.iter().enumerate().filter(|(_, r)| r.logits) {
            let logits = output.logits(i).ok_or("the pass returned no logits")?;
            if let Some(bad) = logits.iter().find(|v| !v.is_finite()) {
                let place = row.row.position + 1;
                return Err(format!("position {place}: a logit is {bad}"));
            }
            sink(logits)?;
        }
        let all: Vec<u32> = (0..pass.len() as u32).collect();
        backend.commit(&all).map_err(said)?;
        at = end;
    }
    backend.close(CONVERSATION).map_err(said)
}

fn hex(hash: Sha256) -> String {
    moe_pack::Digest(hash.finalize().into()).to_string()
}

fn hash_of(file: &Path) -> std::io::Result<String> {
    let mut hash = Sha256::new();
    let mut open = std::fs::File::open(file)?;
    let mut piece = vec![0u8; 1 << 20];
    loop {
        match open.read(&mut piece)? {
            0 => return Ok(hex(hash)),
            n => hash.update(&piece[..n]),
        }
    }
}

/// Writes a window so that its file is complete or absent; the SHA-256 of the file.
fn write_window<B: Backend>(
    backend: &mut B,
    window: &Window,
    (chunk, rows): (usize, usize),
    file: &Path,
) -> Result<String, String>
where
    B::Error: std::fmt::Display,
{
    let part = file.with_extension("part");
    let named = |e: std::io::Error| format!("{}: {e}", part.display());
    let mut out = BufWriter::with_capacity(1 << 20, std::fs::File::create(&part).map_err(named)?);
    let mut hash = Sha256::new();
    let mut bytes = Vec::new();
    compute(backend, window, chunk, rows, &mut |logits| {
        bytes.clear();
        bytes.extend(logits.iter().flat_map(|v| v.to_le_bytes()));
        hash.update(&bytes);
        out.write_all(&bytes).map_err(named)
    })?;
    let done = out.into_inner().map_err(|e| named(e.into_error()))?;
    done.sync_all().map_err(named)?;
    std::fs::rename(&part, file).map_err(named)?;
    Ok(hex(hash))
}

/// Names and sizes of the files that decide what the model computes.
fn model_files(dir: &Path) -> Result<Value, String> {
    let named = |e: std::io::Error| format!("{}: {e}", dir.display());
    let mut files = std::collections::BTreeMap::new();
    for entry in std::fs::read_dir(dir).map_err(named)? {
        let path = entry.map_err(named)?.path();
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        if name == "params.json" || name.ends_with(".safetensors") {
            let bytes = std::fs::metadata(&path).map_err(named)?.len();
            files.insert(name.into_owned(), bytes);
        }
    }
    Ok(json!(files))
}

/// The entries of the windows that are finished in `out`. An error if the directory belongs to
/// another measurement: rows of two of them must never stand side by side.
fn finished(out: &Path, settings: &Value, windows: usize) -> Result<Vec<Value>, String> {
    let file = out.join("manifest.json");
    let mut done = vec![Value::Null; windows];
    let text = match std::fs::read_to_string(&file) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(done),
        Err(e) => return Err(format!("{}: {e}", file.display())),
    };
    let old: Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", file.display()))?;
    if old["settings"] != *settings {
        let keys = settings.as_object().into_iter().flatten().map(|(k, _)| k);
        let other: Vec<&String> = keys.filter(|k| old["settings"][k] != settings[k]).collect();
        return Err(format!(
            "{} holds another measurement (different: {}). Name another directory",
            out.display(),
            other
                .iter()
                .map(|k| k.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    for entry in old["windows"].as_array().into_iter().flatten() {
        let (Some(i), Some(name)) = (entry["index"].as_u64(), entry["file"].as_str()) else {
            continue;
        };
        let same = hash_of(&out.join(name)).is_ok_and(|h| entry["sha256"] == h.as_str());
        if let Some(place) = done.get_mut(i as usize).filter(|_| same) {
            *place = entry.clone();
        }
    }
    Ok(done)
}

fn say(event: &Value) {
    eprintln!("{event}");
}

pub fn run(args: &Args) -> Result<String, String> {
    model::check_dir(&args.model)?;
    let text = std::fs::read(&args.input).map_err(|e| format!("{}: {e}", args.input.display()))?;
    let input_sha = moe_pack::Digest::of(&text).to_string();
    let text = String::from_utf8(text).map_err(|e| format!("{}: {e}", args.input.display()))?;
    let vocab = crate::prepare::vocab(&args.model)?;
    let windows = windows(&text, vocab).map_err(|e| format!("{}: {e}", args.input.display()))?;
    let mut line = args.backend.clone();
    if line.users.is_some_and(|n| n > 1) {
        return Err("--users: one sequence is computed at a time".into());
    }
    // It draws tokens without all logits; here all are wanted.
    line.head_screen = Some("off".into());
    line.resolve_profile()?;
    let longest = windows.iter().map(|w| w.ids.len()).max().unwrap_or(0);
    if longest > line.max_context as usize {
        return Err(format!(
            "a sequence has {longest} tokens, --max-context is {}",
            line.max_context
        ));
    }
    std::fs::create_dir_all(&args.out).map_err(|e| format!("{}: {e}", args.out.display()))?;
    let row = u64::from(vocab) * 4;
    let size = |w: &Window| w.positions.len() as u64 * row;
    // Before the model is loaded; what is finished already is only known after it.
    let there = |i: usize, w: &Window| {
        let file = args.out.join(format!("window-{i:03}.f32"));
        std::fs::metadata(file).is_ok_and(|m| m.len() == size(w))
    };
    let missing = windows.iter().enumerate().filter(|(i, w)| !there(*i, w));
    let bytes: u64 = missing.map(|(_, w)| size(w)).sum();
    crate::calibrate::has_room(crate::prepare::free_bytes(&args.out), bytes)
        .map_err(|e| format!("{}: {e}", args.out.display()))?;
    crate::calibrate::choose_exactly(&args.model, &mut line)?;
    if !line.rehearsal && line.backend != model::BackendKind::Reference {
        moe_vk::audit::start_guarded(None, line.profile.as_ref().is_some_and(|p| p.direct))?;
    }
    let mut loaded = model::load(&args.model, None, &line)?;
    let chunk = match loaded.prefill_chunk {
        Some(n) if n > 0 => n,
        _ => match &loaded.backend {
            AnyBackend::Reference(b) => b.prefill_chunk(),
            AnyBackend::Vulkan(b) => b.prefill_chunk(),
        }
        .unwrap_or(moe_core::DEFAULT_PREFILL_CHUNK),
    };
    let profile = match &line.device_profile {
        None => Value::Null,
        Some(name) if name == crate::profile::NAME => json!(name),
        Some(file) => {
            let text = std::fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?;
            serde_json::from_str(&text).map_err(|e| format!("{file}: {e}"))?
        }
    };
    let settings = json!({
        "moe": env!("CARGO_PKG_VERSION"),
        "backend": loaded.backend_name,
        "driver": crate::serve::driver_of(&loaded.backend).trim().trim_start_matches("driver: "),
        "device_profile": profile,
        "weights": line.packed.as_ref().map_or_else(
            || {
                let recipe = model::recipe(&line.tier).ok().flatten();
                json!({"recipe": line.tier, "sha256": recipe.map(|r| r.hash().to_string())})
            },
            |p| json!({"recipe": p.recipe.name, "sha256": p.recipe.hash().to_string()}),
        ),
        "prompts": crate::serve::prompts_of(&line).trim(),
        "prompt_rounding": line.prefill_rounding,
        "conversation_format": line.conversation_format(),
        "prompt_chunk": chunk,
        "tokens_per_pass": args.rows,
        "model_files": model_files(&args.model)?,
        "model_identity": model::identity(&args.model)?,
        "input_sha256": input_sha,
        "vocab": vocab,
    });
    let mut done = finished(&args.out, &settings, windows.len())?;
    let store = |done: &[Value]| {
        let complete = done.iter().all(|d| !d.is_null());
        let list: Vec<&Value> = done.iter().filter(|d| !d.is_null()).collect();
        let manifest = json!({"format": FORMAT, "version": FORMAT_VERSION, "dtype": "f32le",
            "complete": complete, "settings": settings, "windows": list});
        let text = serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?;
        let file = args.out.join("manifest.json");
        crate::prepare::store(&file, text.as_bytes())
            .map_err(|e| format!("{}: {e}", file.display()))
    };
    store(&done)?;
    let left = |done: &[Value]| -> usize {
        let open = windows.iter().zip(done).filter(|(_, d)| d.is_null());
        open.map(|(w, _)| w.positions.len()).sum()
    };
    let all = left(&done);
    say(
        &json!({"event": "logits", "state": "begun", "backend": settings["backend"],
        "windows": windows.len(), "rows": all, "bytes": all as u64 * row,
        "message": "What is finished stays: the same call goes on after an interruption."}),
    );
    let clock = Instant::now();
    for (i, w) in windows.iter().enumerate() {
        if !done[i].is_null() {
            continue;
        }
        let name = format!("window-{i:03}.f32");
        let (file, how) = (args.out.join(&name), (chunk, args.rows as usize));
        let sha = match &mut loaded.backend {
            AnyBackend::Reference(b) => write_window(&mut **b, w, how, &file),
            AnyBackend::Vulkan(b) => write_window(&mut **b, w, how, &file),
        }
        .map_err(|e| format!("sequence {i}: {e}"))?;
        done[i] = json!({"index": i, "file": name, "rows": w.positions.len(),
            "positions": w.positions, "sha256": sha});
        store(&done)?;
        let rest = left(&done);
        let seconds = clock.elapsed().as_secs_f64();
        say(
            &json!({"event": "logits", "state": "written", "file": name, "rows_left": rest,
            "seconds": seconds,
            "minutes_left": (seconds / (all - rest) as f64 * rest as f64 / 60.0).ceil()}),
        );
    }
    Ok(
        json!({"event": "logits", "state": "done", "directory": args.out,
        "windows": windows.len(), "computed_rows": all})
        .to_string(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sequences_are_an_array_or_lines() {
        let want = vec![
            Window {
                ids: vec![5, 6, 7],
                positions: vec![2, 3],
            },
            Window {
                ids: vec![8, 9],
                positions: vec![1, 2],
            },
        ];
        let lines = "{\"w\":0,\"ids\":[5,6,7],\"positions\":[2,3]}\n\n{\"ids\":[8,9]}\n";
        assert_eq!(windows(lines, 10).unwrap(), want);
        let array = r#" [{"ids":[5,6,7],"positions":[2,3]},{"ids":[8,9]}]"#;
        assert_eq!(windows(array, 10).unwrap(), want);
    }

    #[test]
    fn what_cannot_be_computed_is_refused_with_its_place() {
        for (text, why) in [
            ("", "no sequence"),
            ("[]", "no sequence"),
            ("{\"ids\":[1]}\nx", "line 2"),
            ("{\"ids\":[]}", "sequence 0: `ids` is empty"),
            (
                "{\"ids\":[1]}\n{\"tokens\":[1]}",
                "sequence 1: no array `ids`",
            ),
            ("{\"ids\":[10]}", "below 10"),
            ("{\"ids\":[-1]}", "below 10"),
            ("{\"ids\":[1,2],\"positions\":[]}", "ascending"),
            ("{\"ids\":[1,2],\"positions\":[0]}", "ascending"),
            ("{\"ids\":[1,2],\"positions\":[3]}", "ascending"),
            ("{\"ids\":[1,2],\"positions\":[2,2]}", "ascending"),
            ("{\"ids\":[1,2],\"positions\":[1.5]}", "not a number"),
        ] {
            let e = windows(text, 10).unwrap_err();
            assert!(e.contains(why), "{text}: {e}");
        }
    }
}
