//! `moe prepare`: the files a server otherwise makes while it is idle, before it starts for the
//! first time. Without a device, with all cores, and with an answer whether it worked.

use std::path::PathBuf;

use clap::Parser as _;
use serde_json::json;

use crate::calibrate::{self, Accuracy};
use crate::model::BackendArgs;

/// Arguments of `moe prepare`.
#[derive(clap::Args)]
pub struct Args {
    /// Directory with params.json, tekken.json and the consolidated*.safetensors files.
    #[arg(long)]
    model: PathBuf,
    /// The weights to pack: that of `moe serve`. Default: what the server has without the option.
    #[arg(long, value_enum)]
    accuracy: Option<Accuracy>,
    /// Where the packed weights go, if the server gets `--pack-cache`. Default:
    /// `$XDG_CACHE_HOME/moe` or `~/.cache/moe`.
    #[arg(long)]
    pack_cache: Option<PathBuf>,
    /// The same for `--head-screen`; `off`: without that file.
    #[arg(long, value_name = "DIR")]
    head_screen: Option<PathBuf>,
}

/// The arguments a server with the device profile would have. Only what the files depend on
/// matters here.
fn server(args: &Args) -> Result<BackendArgs, String> {
    #[derive(clap::Parser)]
    struct Line {
        #[command(flatten)]
        backend: BackendArgs,
    }
    let line = ["prepare", "--device-profile", crate::profile::NAME];
    let mut backend = Line::try_parse_from(line)
        .map_err(|e| e.to_string())?
        .backend;
    backend.accuracy = args.accuracy;
    backend.pack_cache = args.pack_cache.clone();
    backend.head_screen = args.head_screen.clone();
    backend.resolve_profile()?;
    Ok(backend)
}

pub fn run(args: &Args) -> Result<String, String> {
    crate::model::check_dir(&args.model)?;
    let mut backend = server(args)?;
    eprintln!(
        "{}",
        json!({"event": "preparation", "state": "begun",
            "message": "Makes what is missing of the files a server reads at its start: closer weights (about 3 GB) and a file for faster writing (0.5 GB). Takes ten minutes to an hour with all cores, and 8 GB of memory; best while no server runs. If it is ended, it begins anew."})
    );
    let mut done = calibrate::make_all(&args.model, &mut backend)
        .map_err(|e| format!("not everything is prepared: {e}. `moe serve` starts all the same"))?;
    done["message"] = "Everything is there. The next start of the server uses it.".into();
    Ok(done.to_string())
}
