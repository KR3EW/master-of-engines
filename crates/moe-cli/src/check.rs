//! `moe check`: compares the weight files with their checksums, without a device.

use std::path::PathBuf;

use moe_format::readahead::{Inspect, READERS, WINDOW, read_ahead_inspected};
use moe_pack::check::WeightCheck;

/// Arguments of `moe check`.
#[derive(clap::Args)]
pub struct Args {
    /// Directory with params.json and the consolidated*.safetensors files.
    dir: PathBuf,
    /// Where the checksums are kept, as with `moe serve --check-weights`. Default:
    /// `$XDG_CACHE_HOME/moe` or `~/.cache/moe`.
    #[arg(long)]
    keep: Option<PathBuf>,
}

pub fn run(args: &Args) -> Result<String, String> {
    let checkpoint = moe_format::MistralCheckpoint::open(&args.dir)
        .map_err(|e| format!("model directory: {e}"))?;
    let keep = match &args.keep {
        Some(dir) => dir.clone(),
        None => crate::model::own_cache_dir()?,
    };
    let files = checkpoint.catalog().files();
    let check = WeightCheck::new(files, &keep).map_err(|e| e.to_string())?;
    let spans: Vec<&[u8]> = files.iter().map(|f| f.file_bytes()).collect();
    let start = std::time::Instant::now();
    let inspect: &dyn Inspect = &check;
    let refused = read_ahead_inspected(files, &spans, READERS, WINDOW, Some(inspect), |gate| {
        gate.wait(spans.iter().copied());
        gate.refused()
    });
    if refused {
        let unread = || "a weight file could not be read".into();
        return Err(check.fault().unwrap_or_else(unread));
    }
    let checked = check.finish().map_err(|e| e.to_string())?;
    let mut out = crate::model::checked_json(&checked);
    out["seconds"] = start.elapsed().as_secs_f64().into();
    Ok(out.to_string())
}
