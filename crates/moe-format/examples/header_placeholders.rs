//! Builds header-only placeholders of a Hugging Face checkpoint, without downloading weights.
//!
//! For every `*.safetensors` file of a repository this tool fetches two byte ranges over HTTP:
//! the 8-byte length prefix and the JSON header. It then writes a sparse local file of the real
//! size whose header is real and whose tensor data reads as zeros. `params.json` is downloaded in
//! full. The result is a directory that `moe inspect` and the header-level tests of this crate
//! accept like the real checkpoint, at a cost of a few megabytes of traffic and disk space.
//!
//! ```text
//! cargo run -p moe-format --example header_placeholders -- \
//!     --repo mistralai/NemoChonk-Nano-95B-A7B-Preview --out /path/to/placeholders
//! MOE_NANO_HEADERS_DIR=/path/to/placeholders cargo test -p moe-format --test real_headers
//! ```
//!
//! Requires the `curl` command (7.83 or newer for the exact file sizes). Only public, ungated
//! repositories work; no credentials are sent.

use std::path::{Path, PathBuf};
use std::process::Command;

use moe_format::mistral::MistralCheckpoint;
use moe_format::testing::write_header_placeholder;

const DEFAULT_REPO: &str = "mistralai/NemoChonk-Nano-95B-A7B-Preview";
const DEFAULT_REV: &str = "main";
/// Refuse headers beyond this size; the largest known one has 2.5 MB.
const MAX_HEADER_LEN: u64 = 64 * 1024 * 1024;

type AnyResult<T> = Result<T, Box<dyn std::error::Error>>;

struct Args {
    repo: String,
    rev: String,
    out: PathBuf,
}

fn parse_args() -> AnyResult<Args> {
    let mut repo = DEFAULT_REPO.to_string();
    let mut rev = DEFAULT_REV.to_string();
    let mut out = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} needs a value"));
        match arg.as_str() {
            "--repo" => repo = value()?,
            "--rev" => rev = value()?,
            "--out" => out = Some(PathBuf::from(value()?)),
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    let safe = |text: &str| {
        !text.is_empty()
            && !text.starts_with('-')
            && !text.contains("..")
            && text
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || "._-/".contains(c))
    };
    if !safe(&repo) || !safe(&rev) {
        return Err("--repo and --rev may only contain letters, digits and . _ - /".into());
    }
    let out =
        out.ok_or("usage: header_placeholders --out <dir> [--repo <org/name>] [--rev <rev>]")?;
    Ok(Args { repo, rev, out })
}

/// Runs curl and returns its standard output.
fn curl(args: &[&str]) -> AnyResult<Vec<u8>> {
    let output = Command::new("curl")
        .args([
            "--silent",
            "--show-error",
            "--fail",
            "--location",
            "--retry",
            "3",
        ])
        .args(args)
        .output()
        .map_err(|e| format!("cannot run curl: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "curl {} failed: {}",
            args.last().unwrap_or(&""),
            String::from_utf8_lossy(&output.stderr).trim()
        )
        .into());
    }
    Ok(output.stdout)
}

/// Fetches the length prefix and the JSON header of a remote safetensors file.
///
/// Returns the header prefix (8 + N bytes) and, if the server reported it, the total file size.
fn fetch_header(url: &str) -> AnyResult<(Vec<u8>, Option<u64>)> {
    // The response body (8 bytes) is followed by the Content-Range header, e.g.
    // "bytes 0-7/19998636842", which carries the total size.
    let first = curl(&[
        "--range",
        "0-7",
        "--write-out",
        "%header{content-range}",
        url,
    ])?;
    if first.len() < 8 {
        return Err(format!("{url}: got {} bytes instead of 8", first.len()).into());
    }
    let (prefix, content_range) = first.split_at(8);
    let total = String::from_utf8_lossy(content_range)
        .rsplit_once('/')
        .and_then(|(_, total)| total.trim().parse::<u64>().ok());
    let header_len = u64::from_le_bytes(prefix.try_into()?);
    if header_len == 0 || header_len > MAX_HEADER_LEN {
        return Err(format!("{url}: implausible header length {header_len}").into());
    }
    let range = format!("8-{}", 7 + header_len);
    let json = curl(&["--range", &range, url])?;
    if json.len() as u64 != header_len {
        return Err(format!(
            "{url}: got {} header bytes instead of {header_len}",
            json.len()
        )
        .into());
    }
    let mut bytes = prefix.to_vec();
    bytes.extend_from_slice(&json);
    Ok((bytes, total))
}

fn run(args: &Args) -> AnyResult<()> {
    std::fs::create_dir_all(&args.out)?;
    let tree_url = format!(
        "https://huggingface.co/api/models/{}/tree/{}?recursive=true",
        args.repo, args.rev
    );
    let tree: serde_json::Value = serde_json::from_slice(&curl(&[&tree_url])?)?;
    let entries = tree.as_array().ok_or("unexpected answer of the tree API")?;
    let mut weight_files = Vec::new();
    for entry in entries {
        let path = entry["path"].as_str().unwrap_or_default();
        // Only files at the top level, with harmless names.
        let plain = !path.contains('/') && !path.contains("..") && !path.starts_with('.');
        if plain && path.ends_with(".safetensors") {
            weight_files.push((path.to_string(), entry["size"].as_u64()));
        }
    }
    if weight_files.is_empty() {
        return Err("the repository has no .safetensors files at its top level".into());
    }
    weight_files.sort();

    let resolve = |file: &str| {
        format!(
            "https://huggingface.co/{}/resolve/{}/{file}",
            args.repo, args.rev
        )
    };
    let params = curl(&[&resolve("params.json")])?;
    std::fs::write(args.out.join("params.json"), &params)?;
    println!("params.json: {} bytes", params.len());

    for (name, listed_size) in &weight_files {
        let (header, reported_size) = fetch_header(&resolve(name))?;
        // Prefer the size from the range response, then the one from the file listing; without
        // either the size follows from the header itself.
        let size = reported_size.or(*listed_size);
        let written = write_header_placeholder(args.out.join(name), &header, size)?;
        println!(
            "{name}: header {} bytes, placeholder of {written} bytes",
            header.len() - 8
        );
    }
    check(&args.out)
}

/// Opens the placeholders like a real checkpoint, which validates every header.
fn check(dir: &Path) -> AnyResult<()> {
    let checkpoint = MistralCheckpoint::open(dir)?;
    let catalog = checkpoint.catalog();
    println!(
        "ok: {} files, {} tensors, {} tensor bytes, {} layout deviations",
        catalog.files().len(),
        catalog.len(),
        catalog.data_bytes(),
        checkpoint.check_layout().len()
    );
    Ok(())
}

fn main() {
    let result = parse_args().and_then(|args| run(&args));
    if let Err(error) = result {
        eprintln!("header_placeholders: {error}");
        std::process::exit(1);
    }
}
