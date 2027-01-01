//! `moe kernels`: the sources of every kernel the device profile can ask for.
//!
//! The kernels are generated at run time from the shapes of the model, the
//! settings of the profile and the properties of the device. This command goes
//! through all of it with a driver that computes nothing
//! ([`moe_vk::null_driver`]) and a checkpoint that consists of headers, and
//! writes down what was asked for. It needs neither a GPU nor a shader compiler
//! nor weights. The list of modules in this repository must name exactly these
//! kernels; a test compares them.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::{Value, json};

use crate::model::BackendArgs;
use crate::profile;

/// Names, formats and shapes of the tensors of Mistral 5 Nano, and its parameters.
const SHAPES: &str = include_str!("nemochonk-nano-shapes.json");

/// Arguments of `moe kernels`.
#[derive(clap::Args)]
pub struct Args {
    /// New directory for the sources (`<module>.glsl`) and `kernels.json`, which names the
    /// generator keys and the settings of each.
    #[arg(long)]
    out: PathBuf,
    /// Only the settings whose name contains this text (for a quick look; not the full set).
    #[arg(long)]
    only: Option<String>,
    /// Only part K of N of all settings: every Nth, beginning with the Kth. The parts have no
    /// setting in common and are together the full set.
    #[arg(long, value_name = "K/N", value_parser = parse_part, conflicts_with = "only")]
    part: Option<Part>,
    /// Goes through all rounds of the warm-up for this many users and fails if the last one uses
    /// a kernel that the first two did not both run alone.
    #[arg(long, value_name = "USERS")]
    rounds: Option<u32>,
    /// With --rounds: as a server with `moe serve --open-at` goes through them, with requests
    /// in between.
    #[arg(long, value_name = "TOKENS", requires = "rounds")]
    open_at: Option<u32>,
    /// The translated modules of this version: reads from them what every kernel reads and
    /// writes, checks the barriers of all settings with it and writes it to `access.txt`,
    /// from which `radeon-8060s.access` comes. Without it that table is used. The check runs
    /// in builds with debug assertions, or with `MOE_VK_CHECK_BARRIERS=1`. The same for how far
    /// apart the rows of matrix operands lie: `rows.txt` and `radeon-8060s.rows`.
    #[arg(long, value_name = "DIR")]
    modules: Option<PathBuf>,
}

/// Part `k` of `n`, counted from 1.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Part {
    k: usize,
    n: usize,
}

impl Part {
    fn has(self, setting: usize) -> bool {
        setting % self.n == self.k - 1
    }

    /// The same for what has an order that counts: this part of `len` in one piece.
    pub(crate) fn piece(self, len: usize) -> std::ops::Range<usize> {
        (self.k - 1) * len / self.n..self.k * len / self.n
    }
}

pub(crate) fn parse_part(text: &str) -> Result<Part, String> {
    let numbers = text.split_once('/');
    let numbers = numbers.and_then(|(k, n)| Some((k.parse().ok()?, n.parse().ok()?)));
    match numbers {
        Some((k, n)) if (1..=n).contains(&k) => Ok(Part { k, n }),
        _ => Err("expected K/N with K from 1 to N".into()),
    }
}

#[derive(clap::Parser)]
struct Options {
    #[command(flatten)]
    backend: BackendArgs,
}

struct Kernel {
    glsl: String,
    keys: Vec<String>,
    /// The first settings that asked for it, and how many did.
    first: String,
    settings: usize,
}

/// A directory that goes away with the value.
pub(crate) struct Scratch(pub(crate) PathBuf);
impl Scratch {
    /// Not created yet. With the time in the name: a process that was ended leaves its directory,
    /// and the number of a process comes again.
    pub(crate) fn new(name: &str) -> Scratch {
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
        let now = now.map_or(0, |d| d.as_nanos());
        let name = format!("{name}-{}-{now}", std::process::id());
        Scratch(std::env::temp_dir().join(name))
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub fn run(args: &Args) -> Result<String, String> {
    std::fs::create_dir(&args.out).map_err(|e| format!("{}: {e}", args.out.display()))?;
    let (table, rows) = match &args.modules {
        None => (profile::ACCESS.to_owned(), profile::ROWS.to_owned()),
        Some(dir) => {
            let write = |name: &str, table: moe_vk::Result<String>| -> Result<String, String> {
                let table = table.map_err(|e| e.to_string())?;
                let file = args.out.join(name);
                std::fs::write(&file, &table).map_err(|e| format!("{}: {e}", file.display()))?;
                Ok(table)
            };
            use moe_vk::cache_list::{access_table, row_table};
            (
                write("access.txt", access_table(dir, profile::KEYS))?,
                write("rows.txt", row_table(dir, profile::KEYS))?,
            )
        }
    };
    let rows = moe_vk::cache_list::parse_rows(&rows).map_err(|e| e.to_string())?;
    let access = moe_vk::cache_list::parse_access(&table).map_err(|e| e.to_string())?;
    let access = std::sync::Arc::new(access);
    moe_vk::null_driver::enable(moe_vk::device::WALK_DEVICES[0]);
    let dir = Scratch::new("moe-kernels");
    write_headers(&dir.0)?;
    let mut settings = profile::settings()?;
    settings.retain(|s| match &args.only {
        Some(only) => s.0.contains(only),
        // The kernels of the image encoder have not run on the device yet, so they are not in
        // the list of its profile either: `--only vision-` writes them.
        None => !s.0.starts_with(profile::SEEING),
    });
    if settings.is_empty() {
        return Err("--only: no setting has this in its name".into());
    }
    let in_all = settings.len();
    if let Some(part) = args.part {
        let mut i = 0..;
        settings.retain(|_| i.next().is_some_and(|i| part.has(i)));
    }
    // Every setting is a backend of its own; the results are merged in the order of the list.
    let next = AtomicUsize::new(0);
    let done = Mutex::new(BTreeMap::new());
    // A setting with a million tokens takes more than 1 GB; eight at once came to 8.3 GB. What a
    // setting reads of a stand-in file counts too ([`moe_vk::head::screen::ScreenData::upload`]).
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(6));
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some((name, text, context, chunk)) = settings.get(i) else {
                        break;
                    };
                    let file = dir.0.join(format!("profile-{i}.json"));
                    let result = std::fs::write(&file, text)
                        .map_err(|e| format!("{}: {e}", file.display()))
                        .and_then(|()| {
                            use crate::calibrate::Accuracy;
                            let screened = name.starts_with(profile::SCREENED)
                                || name.starts_with(profile::STREAM);
                            let accuracy = if name.starts_with(profile::CLOSE) {
                                Some(Accuracy::Close)
                            } else if name.starts_with(profile::NEAR) {
                                Some(Accuracy::Near)
                            } else {
                                name.starts_with(profile::FAST).then_some(Accuracy::Fast)
                            };
                            let rest = name.strip_prefix(profile::SEEING);
                            let form = rest.and_then(|r| r.split('/').next());
                            walk(
                                &dir.0,
                                &file,
                                *context,
                                *chunk,
                                (screened, accuracy, form),
                                (args.rounds, args.open_at),
                                &access,
                            )
                        })
                        .map_err(|e| format!("settings {name}: {e}"));
                    if result.is_err() {
                        next.store(settings.len(), Ordering::Relaxed);
                    }
                    let mut done = done.lock().unwrap_or_else(|e| e.into_inner());
                    done.insert(i, result);
                }
            });
        }
    });
    let mut all: BTreeMap<String, Kernel> = BTreeMap::new();
    let walked = settings.len();
    let mut results: Vec<(usize, Recorded)> = Vec::new();
    let mut crooked = std::collections::BTreeSet::new();
    for (i, result) in done.into_inner().unwrap_or_else(|e| e.into_inner()) {
        let result = result?;
        let text: Value = serde_json::from_str(&settings[i].1).map_err(|e| e.to_string())?;
        let even = text["prefill"]["even_rows"] == true;
        crooked.extend(crooked_rows(even, &result, &rows));
        results.push((i, result));
    }
    if args.only.is_none() {
        // The checks `moe tune` begins with.
        let target = moe_vk::device::WalkDevice::Named(moe_vk::device::WALK_DEVICES[0].name.into());
        let sources =
            moe_vk::selfcheck::sources(target, access.clone()).map_err(|e| e.to_string())?;
        crooked.extend(crooked_rows(true, &sources, &rows));
        results.push((settings.len(), sources));
        settings.push(("checks of moe tune".into(), String::new(), 0, 0));
    }
    for (i, result) in results {
        for (source, keys) in result {
            let k = all.entry(source.module).or_insert_with(|| Kernel {
                glsl: source.glsl,
                keys: Vec::new(),
                first: settings[i].0.clone(),
                settings: 0,
            });
            k.settings += 1;
            for key in keys {
                if !k.keys.contains(&key) {
                    k.keys.push(key);
                }
            }
        }
    }
    // A stand-in without its accesses looks like a kernel that touches nothing.
    let blind: Vec<&String> = all.keys().filter(|m| !access.contains_key(*m)).collect();
    if !moe_vk::hazard::enabled() {
        eprintln!("barriers: not checked");
    } else if blind.is_empty() {
        eprintln!(
            "barriers: checked with what all {} kernels read and write",
            all.len()
        );
    } else {
        let text = format!(
            "barriers: NOT checked, nothing says what {} of {} kernels read and write, such as {}",
            blind.len(),
            all.len(),
            blind[0]
        );
        // Asked for by name, this is an error. New kernels get their lines when they are listed.
        if std::env::var_os(moe_vk::hazard::CHECK_ENV).is_some() {
            return Err(text);
        }
        eprintln!("{text}");
    }
    // Writes beside other work of which nobody knows whether they meet it: a kernel is missing in
    // `hazard_ranges`.
    let unknown = moe_vk::hazard::unknown_pairs();
    if !unknown.is_empty() {
        let text = format!(
            "barriers: {} pairs of kernels write one buffer without a barrier, ranges unknown:\n{}",
            unknown.len(),
            unknown.join("\n")
        );
        if std::env::var_os(moe_vk::hazard::CHECK_ENV).is_some() {
            return Err(text);
        }
        eprintln!("{text}");
    }
    if !crooked.is_empty() {
        let list: Vec<String> = crooked.into_iter().collect();
        return Err(format!(
            "matrix rows not a multiple of 16 bytes apart:\n{}",
            list.join("\n")
        ));
    }
    let mut list = Vec::new();
    for (module, k) in &mut all {
        k.keys.sort();
        let file = args.out.join(format!("{module}.glsl"));
        std::fs::write(&file, &k.glsl).map_err(|e| format!("{}: {e}", file.display()))?;
        list.push(json!({
            "module": module,
            "generator_keys": k.keys,
            "first_settings": k.first,
            "settings": k.settings,
        }));
    }
    let report = json!({
        "format": 1,
        "profile": profile::NAME,
        "moe_version": env!("CARGO_PKG_VERSION"),
        "settings": walked,
        "settings_in_all": in_all,
        "kernels": list,
    });
    let file = args.out.join("kernels.json");
    let text = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
    std::fs::write(&file, text + "\n").map_err(|e| format!("{}: {e}", file.display()))?;
    Ok(format!("{} kernels from {walked} settings", all.len()))
}

/// The kernels of one setting whose matrix loads or stores have addresses Vulkan does not allow
/// ([`moe_vk::matrix_rows`]): with `even_rows` those made with odd distances, and always those
/// that got push constants which make them wrong. A kernel without a line in the table is not
/// judged; a test requires a line of every one that is listed.
fn crooked_rows(
    even: bool,
    made: &Recorded,
    rows: &std::collections::HashMap<String, moe_vk::matrix_rows::Rows>,
) -> Vec<String> {
    let mut out = Vec::new();
    for (source, keys) in made {
        let Some(r) = rows.get(&source.module) else {
            continue;
        };
        let name = format!("{} ({})", source.module, keys.join(", "));
        if even && r.odd {
            out.push(format!("{name}: odd distances with `even_rows`"));
        }
        let wrong = source.uneven & r.words;
        if wrong != 0 {
            let words: Vec<_> = (0..16).filter(|w| wrong >> w & 1 == 1).collect();
            out.push(format!(
                "{name}: push constants {words:?} are not always multiples of four"
            ));
        }
    }
    out
}

type Recorded = Vec<(moe_vk::compile::KernelSource, Vec<String>)>;

/// Opens the backend for one setting, runs the same warm-up as a server and
/// reads prompts of every kind of length.
fn walk(
    dir: &Path,
    file: &Path,
    context: u32,
    chunk: usize,
    (screened, accuracy, vision): (bool, Option<crate::calibrate::Accuracy>, Option<&str>),
    (rounds, open_at): (Option<u32>, Option<u32>),
    access: &std::sync::Arc<moe_vk::compile::AccessTable>,
) -> Result<Recorded, String> {
    use clap::Parser as _;
    let grow = profile::GROWN
        .contains(&context)
        .then(|| "--grow-context".as_ref());
    let (context_text, chunk_text) = (context.to_string(), chunk.to_string());
    let line = [
        "kernels".as_ref(),
        "--device-profile".as_ref(),
        file.as_os_str(),
        "--max-context".as_ref(),
        context_text.as_ref(),
        "--prefill-chunk".as_ref(),
        chunk_text.as_ref(),
        "--max-pass-rows".as_ref(),
        "32".as_ref(),
    ]
    .into_iter()
    .chain(grow);
    let mut args = Options::try_parse_from(line)
        .map_err(|e| e.to_string())?
        .backend;
    // By name: the default of a server must not move what a setting stands for.
    args.accuracy = accuracy.or(Some(crate::calibrate::Accuracy::Plain));
    args.resolve_profile()?;
    args.kernel_cache = None;
    args.kernel_access = access.clone();
    args.writes_list = true;
    // Not the file of this machine: settings with the screen get a blank one below.
    args.head_screen = None;
    args.all_rounds = rounds.is_some();
    args.users = rounds.or(args.users);
    args.open_at = open_at;
    crate::model::check_open_at(&args)?;
    if open_at.is_some() {
        // A server without places for the later rounds does not open early.
        args.hold = Some(args.users.unwrap_or(1) + 3);
    }
    args.vision = vision.map(str::to_owned);
    if screened {
        let vocab = crate::prepare::vocab(dir)?;
        args.screen = Some(std::sync::Arc::new(
            moe_vk::head::screen::ScreenData::blank(vocab),
        ));
    }
    if accuracy.is_some() {
        args.packed = crate::calibrate::planned(&args)?;
    }
    args.cache_walk = Some(moe_vk::device::WalkDevice::Named(
        moe_vk::device::WALK_DEVICES[0].name.to_owned(),
    ));
    crate::model::record_kernels(dir, &args, context)
}

/// Writes the checkpoint: the parameters, and one file of the real size whose
/// header is complete and whose data is a hole.
pub(crate) fn write_headers(dir: &Path) -> Result<(), String> {
    let bad = || "invalid table of shapes".to_owned();
    let io = |e: std::io::Error| format!("{}: {e}", dir.display());
    let shapes: Value = serde_json::from_str(SHAPES).map_err(|e| e.to_string())?;
    let experts = shapes["experts"].as_u64().ok_or_else(bad)?;
    let mut header = serde_json::Map::new();
    let mut at = 0u64;
    for t in shapes["tensors"].as_array().ok_or_else(bad)? {
        let name = t[0].as_str().ok_or_else(bad)?;
        let dtype = t[1].as_str().ok_or_else(bad)?;
        let elements: u64 = t[2]
            .as_array()
            .ok_or_else(bad)?
            .iter()
            .filter_map(Value::as_u64)
            .product();
        let bytes = elements
            * match dtype {
                "F32" => 4,
                "BF16" => 2,
                "U8" => 1,
                _ => return Err(bad()),
            };
        let layers = match t[3].as_str() {
            Some(ranges) => numbers(ranges).ok_or_else(bad)?,
            None => vec![0],
        };
        for layer in layers {
            let name = name.replace('#', &layer.to_string());
            let copies = if name.contains('*') { experts } else { 1 };
            for e in 0..copies {
                header.insert(
                    name.replace('*', &e.to_string()),
                    json!({"dtype": dtype, "shape": t[2], "data_offsets": [at, at + bytes]}),
                );
                at += bytes;
            }
        }
    }
    std::fs::create_dir(dir).map_err(io)?;
    std::fs::write(dir.join("params.json"), shapes["params"].to_string()).map_err(io)?;
    let mut text = serde_json::to_vec(&header).map_err(|e| e.to_string())?;
    // The data of a safetensors file starts at a multiple of eight bytes.
    text.resize(text.len().next_multiple_of(8), b' ');
    let mut file = (text.len() as u64).to_le_bytes().to_vec();
    file.append(&mut text);
    moe_format::testing::write_header_placeholder(
        dir.join("consolidated.safetensors"),
        &file,
        None,
    )
    .map_err(|e| e.to_string())?;
    Ok(())
}

/// `1,4-6` is 1, 4, 5, 6.
fn numbers(ranges: &str) -> Option<Vec<u64>> {
    let mut out = Vec::new();
    for r in ranges.split(',') {
        let (a, b) = r.split_once('-').unwrap_or((r, r));
        out.extend(a.parse::<u64>().ok()?..=b.parse::<u64>().ok()?);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_setting_is_in_exactly_one_part() {
        for n in 1..=5 {
            for setting in 0..100 {
                let parts = (1..=n).filter(|k| Part { k: *k, n }.has(setting));
                assert_eq!(parts.count(), 1);
            }
            for len in 0..20 {
                let pieces = (1..=n).flat_map(|k| Part { k, n }.piece(len));
                assert!(pieces.eq(0..len));
            }
        }
        for wrong in ["", "1", "0/4", "5/4", "1/0", "a/b", "1/4/2"] {
            assert!(parse_part(wrong).is_err(), "{wrong}");
        }
        assert!(parse_part("4/4").is_ok_and(|p| (p.k, p.n) == (4, 4)));
    }

    #[test]
    fn crooked_rows_are_named() {
        use moe_vk::matrix_rows::Rows;
        let made = |uneven| {
            let source = moe_vk::compile::KernelSource {
                module: "m".into(),
                glsl: String::new(),
                uneven,
            };
            vec![(source, vec!["key".to_owned()])]
        };
        let found = |even, uneven, odd, words| {
            let rows = [("m".to_owned(), Rows { odd, words })].into();
            crooked_rows(even, &made(uneven), &rows).len()
        };
        assert_eq!(found(true, 0b1000, false, 0b0110), 0);
        assert_eq!(found(true, 0b0100, false, 0b0110), 1);
        assert_eq!(found(false, 0b0100, true, 0b0110), 1);
        assert_eq!(found(false, 0, true, 0b0110), 0);
        assert_eq!(found(true, 0b0100, true, 0b0110), 2);
    }

    /// The driver that computes nothing changes what the whole process says of its disk and
    /// memory, so a test with it runs in a process of its own. Whether this is that one.
    fn alone(test: &str) -> bool {
        const ALONE: &str = "MOE_TEST_ALONE";
        if std::env::var_os(ALONE).is_some() {
            return true;
        }
        let done = std::process::Command::new(std::env::current_exe().unwrap())
            .args([&format!("kernels::tests::{test}"), "--exact"])
            .env(ALONE, "1")
            .output()
            .unwrap();
        let said = String::from_utf8_lossy(&done.stdout);
        let ran = done.status.success() && said.contains("1 passed");
        assert!(ran, "{said}{}", String::from_utf8_lossy(&done.stderr));
        false
    }

    /// A backend at the real shape on the driver that computes nothing, whose finished chunks are
    /// described in a file.
    struct Traced {
        vk: moe_vk::backend::VkBackend,
        trace: PathBuf,
        seen: usize,
        _dir: moe_format::testing::TempDir,
    }

    impl Traced {
        fn open(direct: bool, more: &[&str]) -> Traced {
            Self::start(direct, false, more, None)
        }

        fn start(direct: bool, compact: bool, more: &[&str], open_at: Option<u32>) -> Traced {
            let keys = [
                ("direct_kv", direct),
                ("compact_experts", compact),
                ("expert_space", compact),
            ];
            let text = Self::preset_with(&keys.map(|(k, on)| (k, on.into())));
            Self::with_text(&text, more, |args| args.open_at = open_at)
        }

        /// Every switch of the prompt path that goes with the others.
        fn with_all(more: &[&str]) -> Traced {
            let all = include_str!("../../../scripts/radeon-8060s-all.json");
            let mut text: Value = serde_json::from_str(all).unwrap();
            text["prefill"]["direct_kv"] = true.into();
            text["prefill"]["compact_experts"] = true.into();
            Self::with_text(&text, more, |_| {})
        }

        /// The preset with these keys of `prefill`, with halves in the buffers.
        fn with_profile(keys: &[(&str, Value)], more: &[&str]) -> Traced {
            Self::with_text(&Self::preset_with(keys), more, |a| a.half_buffers = true)
        }

        /// The settings of [`Traced::with_profile`]; its files go to `root`.
        fn settings(
            root: &Path,
            keys: &[(&str, Value)],
            more: &[&str],
        ) -> crate::model::BackendArgs {
            let mut args = Self::settings_of(root, &Self::preset_with(keys), more);
            args.half_buffers = true;
            args
        }

        fn preset_with(keys: &[(&str, Value)]) -> Value {
            let mut text = profile::preset().unwrap();
            for (key, value) in keys {
                text["prefill"][*key] = value.clone();
            }
            text
        }

        fn settings_of(root: &Path, text: &Value, more: &[&str]) -> crate::model::BackendArgs {
            use clap::Parser as _;
            let file = root.join("profile.json");
            std::fs::write(&file, text.to_string()).unwrap();
            let line = ["x".as_ref(), "--device-profile".as_ref(), file.as_os_str()];
            let line = line.into_iter().chain(more.iter().map(AsRef::as_ref));
            let mut args = Options::try_parse_from(line).unwrap().backend;
            args.accuracy = Some(crate::calibrate::Accuracy::Plain);
            args.resolve_profile().unwrap();
            args.kernel_cache = None;
            args.head_screen = None;
            args.prefill_trace = Some(root.join("trace.jsonl"));
            args.kernel_access =
                std::sync::Arc::new(moe_vk::cache_list::parse_access(profile::ACCESS).unwrap());
            let device = moe_vk::device::WALK_DEVICES[0].name.to_owned();
            args.cache_walk = Some(moe_vk::device::WalkDevice::Named(device));
            args
        }

        fn with_text(
            text: &Value,
            more: &[&str],
            change: impl FnOnce(&mut crate::model::BackendArgs),
        ) -> Traced {
            moe_vk::null_driver::enable(moe_vk::device::WALK_DEVICES[0]);
            let root = moe_format::testing::TempDir::new("direct-kv").unwrap();
            let dir = root.path().join("headers");
            write_headers(&dir).unwrap();
            let mut args = Self::settings_of(root.path(), text, more);
            change(&mut args);
            crate::model::check_open_at(&args).unwrap();
            let trace = root.path().join("trace.jsonl");
            let (vk, _) = crate::model::load_vulkan(&dir, &args, args.max_context).unwrap();
            let mut out = Traced {
                vk,
                trace,
                seen: 0,
                _dir: root,
            };
            out.chunks();
            out
        }

        fn request(&self, conversation: u64, n: usize) -> moe_core::prefill::PrefillRequest {
            moe_core::prefill::PrefillRequest {
                conversation,
                tokens: (0..n as u32).map(|i| 1000 + i * 7919 % 60_000).collect(),
                checkpoints_at: Vec::new(),
                outputs: Vec::new(),
                options: moe_core::PassOptions { mtp_context: true },
                chunk: 4096,
            }
        }

        fn read(&mut self, conversation: u64, n: usize) -> Vec<Value> {
            use moe_core::Backend as _;
            let request = self.request(conversation, n);
            let mut task = self.vk.prefill_begin(request).unwrap();
            while !self.vk.prefill_step(&mut task).unwrap().done {}
            self.chunks()
        }

        /// First position, rows and `direct_kv` of the chunks finished since the last call.
        fn chunks(&mut self) -> Vec<Value> {
            let text = std::fs::read_to_string(&self.trace).unwrap_or_default();
            let lines: Vec<&str> = text.lines().collect();
            let new = lines[self.seen..].iter().map(|l| {
                let v: Value = serde_json::from_str(l).unwrap();
                json!([v["base"], v["rows"], v["direct_kv"]])
            });
            let new = new.collect();
            self.seen = lines.len();
            new
        }
    }

    /// A walk sees what its dispatches have as push constants: they fit the table, and not one
    /// that asks for more.
    #[test]
    fn a_walk_compares_its_push_constants() {
        if !alone("a_walk_compares_its_push_constants") {
            return;
        }
        moe_vk::null_driver::enable(moe_vk::device::WALK_DEVICES[0]);
        let root = moe_format::testing::TempDir::new("crooked").unwrap();
        let (dir, file) = (root.path().join("headers"), root.path().join("p.json"));
        write_headers(&dir).unwrap();
        std::fs::write(&file, profile::preset().unwrap().to_string()).unwrap();
        let access = moe_vk::cache_list::parse_access(profile::ACCESS).unwrap();
        let access = std::sync::Arc::new(access);
        let kinds = (false, None, None);
        let made = walk(&dir, &file, 24576, 4096, kinds, (None, None), &access).unwrap();
        let mut rows = moe_vk::cache_list::parse_rows(profile::ROWS).unwrap();
        assert!(crooked_rows(false, &made, &rows).is_empty());
        assert!(!crooked_rows(true, &made, &rows).is_empty());
        for r in rows.values_mut() {
            r.words = u16::MAX;
        }
        assert!(!crooked_rows(false, &made, &rows).is_empty());
    }

    /// A start that cannot have the selection in one kernel says so, and only such a start.
    #[test]
    fn a_start_says_when_the_selection_stays_in_several_kernels() {
        if !alone("a_start_says_when_the_selection_stays_in_several_kernels") {
            return;
        }
        moe_vk::null_driver::enable(moe_vk::device::WALK_DEVICES[0]);
        let root = moe_format::testing::TempDir::new("select").unwrap();
        let (dir, file) = (root.path().join("headers"), root.path().join("p.json"));
        write_headers(&dir).unwrap();
        let access = moe_vk::cache_list::parse_access(profile::ACCESS).unwrap();
        let access = std::sync::Arc::new(access);
        for (context, format, one, says) in [
            (24576, "f32", true, None),
            (32768, "f32", true, None),
            (49152, "f32", true, Some("--max-context 32768")),
            (131_072, "f32", true, Some("--grow-context")),
            (262_144, "fp8", true, Some("--grow-context")),
            (49152, "f32", false, None),
        ] {
            let mut text = profile::preset().unwrap();
            text["long_conversation_format"] = format.into();
            if one {
                text["write"]["fast"]["index_select"] = "one".into();
            }
            std::fs::write(&file, text.to_string()).unwrap();
            let context_text = context.to_string();
            let mut more = vec!["--max-context", &context_text];
            if profile::GROWN.contains(&context) {
                more.push("--grow-context");
            }
            let args = Traced::settings_of(root.path(), &text, &more);
            let said = args.index_select_unused();
            let what = format!("{context} {format} {one}: {said:?}");
            assert_eq!(said.is_some(), says.is_some(), "{what}");
            assert!(said.iter().all(|s| s.contains(says.unwrap())), "{what}");
            // What it says is what the walk of this start uses.
            let kinds = (false, None, None);
            let made = walk(&dir, &file, context, 4096, kinds, (None, None), &access).unwrap();
            let used = made.iter().any(|(s, _)| s.glsl.contains("idx-select/"));
            assert_eq!(used, one && said.is_none(), "{what}");
        }
    }

    /// The modules of a start as it is from the second one on, with these switches of `moe tune`:
    /// the default weights and the screened head.
    fn modules_with(dir: &Path, names: &[&str]) -> std::collections::BTreeSet<String> {
        let file = dir.with_extension("json");
        let mut profile = profile::preset().unwrap();
        crate::tune_rules::apply(&mut profile, names);
        std::fs::write(&file, profile.to_string()).unwrap();
        let access = moe_vk::cache_list::parse_access(profile::ACCESS).unwrap();
        let kinds = (true, Some(crate::calibrate::Accuracy::Fast), None);
        let none = (None, None);
        let made = walk(dir, &file, 24576, 4096, kinds, none, &access.into()).unwrap();
        made.into_iter().map(|(source, _)| source.module).collect()
    }

    /// What the built-in profile may take along before a device has run it ([`crate::ready`]):
    /// the very modules it has without, and passes and drafts cut and ordered as they are.
    #[test]
    fn ready_switches_bring_no_kernel() {
        if !alone("ready_switches_bring_no_kernel") {
            return;
        }
        moe_vk::null_driver::enable(moe_vk::device::WALK_DEVICES[0]);
        let root = moe_format::testing::TempDir::new("ready").unwrap();
        let dir = root.path().join("headers");
        write_headers(&dir).unwrap();
        let usual = modules_with(&dir, &[]);
        assert!(usual.len() > 100, "{}", usual.len());
        assert_eq!(modules_with(&dir, crate::ready::LIST), usual);
        // The comparison sees a switch that does bring some.
        assert_ne!(modules_with(&dir, &["head_scan"]), usual);

        let plans = |names: &[&str]| {
            let mut text = profile::preset().unwrap();
            crate::tune_rules::apply(&mut text, names);
            let more = ["--max-context", "24576", "--users", "8"];
            let t = Traced::with_text(&text, &more, |_| {});
            let gpu = t.vk.gpu().allocated_bytes();
            (t.vk.write_plans(), t.vk.draft_plans(), gpu)
        };
        let usual = plans(&[]);
        assert!(!usual.0.is_empty() && !usual.1.is_empty());
        assert_eq!(plans(crate::ready::LIST), usual);
        assert_ne!(plans(&["draft_order"]).1, usual.1);
    }

    /// Records of the eight attention layers, and their bytes.
    const LAYERS: u64 = 8;
    const RECORD: u64 = 2048;

    /// Of `runs` stretches per layer with `base` records, and `new` rows. The draft layer keeps
    /// rows too, but none for position 0.
    fn direct(runs: u64, base: u64, new: u64) -> Value {
        let drafts = new - u64::from(base == 0);
        json!({"page_dispatches": runs * LAYERS, "page_rows": base * LAYERS,
               "mirror_rows": new * LAYERS, "kv_bytes_copied": 0,
               "kv_bytes_written_back": (new * LAYERS + drafts) * RECORD, "fallback": null})
    }

    /// The same with copies, where the one kernel packs `packed` records from the mirror.
    fn copied(base: u64, new: u64, packed: u64, why: &str) -> Value {
        json!({"page_dispatches": 0, "page_rows": 0,
               "mirror_rows": packed * LAYERS, "kv_bytes_copied": base * LAYERS * RECORD,
               "kv_bytes_written_back": new * (LAYERS + 1) * RECORD, "fallback": why})
    }

    /// `prefill.direct_kv` at the real shape: which chunks read their pages, and that no earlier
    /// key or value is copied then; also after a prompt that was given up.
    #[test]
    fn earlier_keys_and_values_come_from_their_pages() {
        use moe_core::Backend as _;
        if !alone("earlier_keys_and_values_come_from_their_pages") {
            return;
        }
        let mut t = Traced::open(true, &["--max-context", "24576", "--users", "2"]);
        t.vk.open(1).unwrap();
        let got = t.read(1, 5000);
        assert_eq!(
            got,
            [
                json!([0, 4096, direct(0, 0, 4096)]),
                json!([4096, 904, direct(1, 4096, 904)])
            ]
        );
        // In the middle of a page, and of a group of 16.
        assert_eq!(t.read(1, 77), [json!([5000, 77, direct(1, 5000, 77)])]);
        // Another conversation takes the pages behind it: two stretches from then on.
        t.vk.open(2).unwrap();
        t.read(2, 600);
        assert_eq!(t.read(1, 300), [json!([5077, 300, direct(1, 5077, 300)])]);
        let [last] = &t.read(1, 80)[..] else {
            panic!("one chunk")
        };
        assert_eq!(*last, json!([5377, 80, direct(2, 5377, 80)]));
        // Given up between two submissions: the rows go back, and the next prompt is whole.
        let request = t.request(1, 900);
        let mut task = t.vk.prefill_begin(request).unwrap();
        for _ in 0..6 {
            assert!(!t.vk.prefill_step(&mut task).unwrap().done);
        }
        assert_eq!(t.vk.prefill_abort(task).unwrap(), 5457);
        assert!(t.chunks().is_empty());
        let [again] = &t.read(1, 900)[..] else {
            panic!("one chunk")
        };
        assert_eq!(*again, json!([5457, 900, direct(2, 5457, 900)]));
        // Two prompts in one chunk take the copies.
        for (c, n) in [(3, 100), (4, 200)] {
            t.vk.open(c).unwrap();
            t.read(c, n);
        }
        let both = [t.request(3, 40), t.request(4, 50)];
        let mut tasks = t.vk.prefill_begin_joint(&both).unwrap().expect("one chunk");
        while !t.vk.prefill_step_joint(&mut tasks).unwrap()[0].done {}
        assert_eq!(t.chunks()[0][2], copied(300, 90, 390, "parts"));
    }

    /// One prefix with the smaller expert buffer, including the spaced variant.
    #[test]
    fn direct_kv_and_compact_experts_share_a_chunk() {
        use moe_core::Backend as _;
        if !alone("direct_kv_and_compact_experts_share_a_chunk") {
            return;
        }
        let mut t = Traced::start(true, true, &["--max-context", "24576"], None);
        t.vk.open(1).unwrap();
        assert_eq!(t.read(1, 5000)[1], json!([4096, 904, direct(1, 4096, 904)]));
        assert_eq!(t.read(1, 77), [json!([5000, 77, direct(1, 5000, 77)])]);
    }

    /// Whether two commands are the same but for the places of whole states in their pool, which
    /// are handed out in no fixed order. `slots`: which place stands for which, one to one.
    fn alike(a: &str, b: &str, state: u32, slots: &mut Vec<(u64, u64)>) -> bool {
        let digit = |c: char| c.is_ascii_digit();
        let texts = a.split(digit).filter(|t| !t.is_empty());
        if !texts.eq(b.split(digit).filter(|t| !t.is_empty())) {
            return false;
        }
        let numbers = |s: &str| -> Vec<u64> {
            let list = s.split(|c| !digit(c)).filter(|n| !n.is_empty());
            list.map(|n| n.parse().unwrap()).collect()
        };
        let (a, b, state) = (numbers(a), numbers(b), u64::from(state));
        a.len() == b.len()
            && a.into_iter().zip(b).filter(|(a, b)| a != b).all(|(a, b)| {
                let pair = (a / state, b / state);
                if !slots.contains(&pair) {
                    if slots.iter().any(|s| s.0 == pair.0 || s.1 == pair.1) {
                        return false;
                    }
                    slots.push(pair);
                }
                a % state == b % state
            })
    }

    /// `prefill.small_experts_rows` at the real shape: a chunk up to the limit has the commands it
    /// has with small tiles everywhere, a longer one those it has without any, down to the last
    /// constant, buffer and barrier. Also a short rest behind a long chunk, a few rows behind a
    /// long conversation, and two prompts in a chunk, which count together. The buffers have the
    /// same sizes.
    #[test]
    fn a_chunk_has_small_expert_tiles_by_its_length() {
        use moe_core::Backend as _;
        if !alone("a_chunk_has_small_expert_tiles_by_its_length") {
            return;
        }
        const LIMIT: usize = 768;
        // Rows of the chunk that decide, and its commands.
        type Chunks = Vec<(usize, Vec<String>)>;
        let limit = || ("small_experts_rows", Value::from(LIMIT));
        let read = |keys: &[(&str, Value)]| -> ((u64, u32), Chunks) {
            let line = ["--max-context", "24576", "--users", "2"];
            // All begin with the same warm-up, so that states and pages are handed out alike.
            let mut t = Traced::with_profile(&[limit()], &line);
            let args = Traced::settings(t._dir.path(), keys, &line);
            let to = crate::model::vulkan_options(&args, args.max_context).unwrap();
            t.vk.switch_to(&to).unwrap();
            t.vk.chunk_commands();
            let mut out = Vec::new();
            for c in 1..=3 {
                t.vk.open(c).unwrap();
            }
            for (c, n) in [
                (1, 40),
                (2, LIMIT),
                (3, LIMIT + 1),
                (1, 4095),
                (1, 40),
                (3, 5000),
            ] {
                let got = t.read(c, n);
                let rows = got.iter().map(|c| c[1].as_u64().unwrap() as usize);
                let rows: Vec<usize> = rows.collect();
                let commands = t.vk.chunk_commands();
                // One text for all chunks of a prompt: cut where the tokens are taken in.
                let starts = commands.iter().enumerate();
                let starts = starts.filter(|(_, c)| c.contains("label: \"embedding\""));
                let mut starts: Vec<usize> = starts.map(|(i, _)| i).collect();
                assert_eq!(starts.len(), rows.len(), "{n}");
                starts.push(commands.len());
                let parts = starts.windows(2).map(|w| commands[w[0]..w[1]].to_vec());
                out.extend(rows.into_iter().zip(parts));
            }
            for (a, b) in [(300, 400), (400, 400)] {
                for c in [2, 3] {
                    t.vk.close(c).unwrap();
                    t.vk.open(c).unwrap();
                }
                let both = [t.request(2, a), t.request(3, b)];
                let mut tasks = t.vk.prefill_begin_joint(&both).unwrap().expect("one chunk");
                while !t.vk.prefill_step_joint(&mut tasks).unwrap()[0].done {}
                out.push((a + b, t.vk.chunk_commands()));
            }
            ((t.vk.gpu().allocated_bytes(), t.vk.state_words()), out)
        };
        let on = || Value::from(true);
        let small = read(&[("small_experts", on())]);
        // The last as `scripts/serve.sh` has them.
        let all = [
            "expert_space",
            "expert_lean",
            "expert_blocks",
            "even_rows",
            "dense_blocks",
            "pdense_live",
            "gdp_beside",
            "moe_beside",
            "half_gdp",
            "half_streams",
            "half_experts",
        ];
        for more in [&[][..], &["expert_space"], &all] {
            let more: Vec<(&str, Value)> = more.iter().map(|k| (*k, on())).collect();
            let long = read(&more);
            let short = if more.len() > 1 {
                read(&[&more[1..], &[("small_experts", on())]].concat())
            } else {
                small.clone()
            };
            let both = read(&[&more[..], &[limit()]].concat());
            assert_eq!((both.0, both.0), (short.0, long.0));
            let sizes: Vec<usize> = both.1.iter().map(|c| c.0).collect();
            assert_eq!(sizes, [40, 768, 769, 4095, 40, 4096, 904, 700, 800]);
            for (i, (rows, commands)) in both.1.iter().enumerate() {
                let (want, other) = if *rows <= LIMIT {
                    (&short, &long)
                } else {
                    (&long, &short)
                };
                let what = format!("{more:?}, chunk {i} of {rows} rows");
                assert_eq!(commands.len(), want.1[i].1.len(), "{what}");
                let mut slots = Vec::new();
                for (got, want) in commands.iter().zip(&want.1[i].1) {
                    assert!(
                        alike(got, want, both.0.1, &mut slots),
                        "{what}: {got}\n{want}"
                    );
                }
                assert!(commands.len() > 100 && *commands != other.1[i].1, "{what}");
            }
        }
    }

    /// Off, nothing is said of it; and pages of another format take the copies.
    #[test]
    fn direct_kv_is_asked_for_and_says_when_it_is_not_used() {
        use moe_core::Backend as _;
        if !alone("direct_kv_is_asked_for_and_says_when_it_is_not_used") {
            return;
        }
        let mut t = Traced::open(false, &["--max-context", "24576"]);
        t.vk.open(1).unwrap();
        let off = [json!([0, 4096, null]), json!([4096, 904, null])];
        assert_eq!(t.read(1, 5000), off);
        for (format, want) in [
            ("f32", direct(1, 4096, 904)),
            ("fp8", copied(4096, 904, 0, "format")),
        ] {
            let more = ["--max-context", "131072", "--grow-context"];
            let more = [&more[..], &["--conversation-format", format]].concat();
            let mut t = Traced::open(true, &more);
            t.vk.open(1).unwrap();
            assert_eq!(t.read(1, 5000)[1], json!([4096, 904, want]), "{format}");
        }
    }

    /// Every switch of the prompt path at once, at the lengths where something is cut: one row,
    /// the last group of 16, a whole chunk, a chunk with its rest and one row more. From nothing,
    /// from the middle of a page, and where the first rows begin to select.
    #[test]
    fn prompts_of_odd_lengths_with_every_switch() {
        use moe_core::Backend as _;
        if !alone("prompts_of_odd_lengths_with_every_switch") {
            return;
        }
        // Tokens, and the rows of the chunks they are read in.
        let lengths: [(usize, &[u64]); 9] = [
            (1, &[1]),
            (15, &[15]),
            (16, &[16]),
            (17, &[17]),
            (513, &[513]),
            (10_240, &[10_240]),
            (10_241, &[10_241]),
            (10_752, &[10_752]),
            (10_753, &[10_240, 513]),
        ];
        // Growing memory: a short rest takes the path of the prompt it goes on from.
        let mut t = Traced::with_all(&[
            "--max-context",
            "131072",
            "--grow-context",
            "--conversation-format",
            "f32",
        ]);
        let least = t.vk.prefill_threshold() as usize;
        for base in [0, 33, 2040] {
            for (n, want) in lengths {
                // Whole prompts this short are read like generated tokens.
                let want = if base + n < least { &[] } else { want };
                t.vk.open(1).unwrap();
                if base > 0 {
                    t.read(1, base);
                }
                let mut request = t.request(1, n);
                request.chunk = 10_240;
                let mut task = t.vk.prefill_begin(request).unwrap();
                loop {
                    match t.vk.prefill_step(&mut task) {
                        Ok(step) if step.done => break,
                        Ok(_) => {}
                        Err(e) => panic!("{n} tokens after {base}: {e}"),
                    }
                }
                let mut at = base as u64;
                let want: Vec<Value> = want
                    .iter()
                    .map(|&rows| {
                        at += rows;
                        let first = at - rows;
                        let runs = u64::from(first > 0);
                        json!([first, rows, direct(runs, first, rows)])
                    })
                    .collect();
                assert_eq!(t.chunks(), want, "{n} tokens after {base}");
                t.vk.close(1).unwrap();
            }
        }
    }

    /// The buffers of a longer context are refused one after the other: whatever was made before
    /// goes back.
    #[test]
    fn a_longer_context_that_is_refused_keeps_no_memory() {
        if !alone("a_longer_context_that_is_refused_keeps_no_memory") {
            return;
        }
        let mut t = Traced::with_all(&[
            "--max-context",
            "262144",
            "--grow-context",
            "--conversation-format",
            "f32",
        ]);
        let mut without = None;
        let mut refused = 0;
        for more in 0..40 {
            t.vk.release_prefill().unwrap();
            t.vk.warm_prefill_class(24_576).unwrap();
            moe_vk::null_driver::let_memory_run_out_after(more);
            let grown = t.vk.warm_prefill_class(262_144);
            moe_vk::null_driver::let_memory_run_out_after(u64::MAX);
            let ok = grown.is_ok();
            t.vk.release_prefill().unwrap();
            let left = t.vk.gpu().allocated_bytes();
            println!("refused after {more}: {}, {left} bytes left", !ok);
            assert_eq!(left, *without.get_or_insert(left), "after {more} buffers");
            if ok {
                break;
            }
            refused += 1;
        }
        assert!((8..39).contains(&refused), "{refused} buffers");
    }

    /// Rows on both sides of the length from which the indexer keeps bits instead of scores, in
    /// buffers made for longer contexts.
    #[test]
    fn a_chunk_goes_on_into_the_long_contexts() {
        use moe_core::Backend as _;
        if !alone("a_chunk_goes_on_into_the_long_contexts") {
            return;
        }
        let mut t = Traced::with_all(&[
            "--max-context",
            "262144",
            "--grow-context",
            "--conversation-format",
            "f32",
        ]);
        t.vk.open(1).unwrap();
        let mut base = 0;
        for n in [130_900, 171, 1, 1, 10_753, 17] {
            let mut request = t.request(1, n);
            request.chunk = 10_240;
            let mut task = t.vk.prefill_begin(request).unwrap();
            while !t.vk.prefill_step(&mut task).unwrap().done {}
            for chunk in t.chunks() {
                assert_eq!(chunk[0], base);
                let rows = chunk[1].as_u64().unwrap();
                assert!((1..=10_752).contains(&rows), "{chunk}");
                assert_eq!(chunk[2]["page_rows"], base * LAYERS, "{chunk}");
                assert_eq!(chunk[2]["mirror_rows"], rows * LAYERS, "{chunk}");
                assert_eq!(chunk[2]["kv_bytes_copied"], 0, "{chunk}");
                base += rows;
            }
            assert_eq!(t.vk.committed_len(1), Some(base));
        }
        assert_eq!(base, 141_843);
    }

    /// The buffers for one longer size and back, as a round of the later proof has them.
    struct OneClass(u32);
    impl moe_vk::backend::LaterProof for OneClass {
        fn round(&mut self, vk: &mut moe_vk::backend::VkBackend) -> moe_vk::Result<bool> {
            vk.warm_prefill_class(self.0)?;
            vk.end_warm_classes()?;
            Ok(false)
        }
        fn serve(&mut self, vk: &mut moe_vk::backend::VkBackend) -> moe_vk::Result<()> {
            vk.warm_mode(false);
            Ok(())
        }
    }

    /// `--open-at` with growing memory at the real shape: the rounds wait for memory that others
    /// have, go on where they were, and leave nothing of a longer size to short prompts.
    #[test]
    fn a_growing_server_proves_its_longer_sizes_when_there_is_memory() {
        use moe_core::Backend as _;
        if !alone("a_growing_server_proves_its_longer_sizes_when_there_is_memory") {
            return;
        }
        const FIRST: u32 = 24_576;
        const NO_ROOM: &str = "out of conversation memory";
        let more = ["--max-context", "262144", "--grow-context"];
        let mut t = Traced::start(false, false, &more, Some(FIRST));
        let context = |t: &Traced| t.vk.memory_state().unwrap().prefill_context;
        let machine = t.vk.machine().unwrap();
        let plenty = machine.bytes();
        assert_eq!((t.vk.proven_len(), context(&t)), (Some(24_576), FIRST));
        t.vk.open(1).unwrap();
        t.read(1, 5000);
        assert!(t.vk.prefill_begin(t.request(1, 20_000)).is_err());
        // Others have the memory: nothing begins, and short prompts are served.
        machine.set(machine.taken());
        let no = t.vk.prove_longer().unwrap_err().to_string();
        assert!(no.starts_with(NO_ROOM), "{no}");
        machine.set(plenty);
        t.vk.prove_longer().unwrap();
        assert_eq!((t.vk.proven_len(), context(&t)), (Some(24_576), FIRST));
        t.read(1, 100);
        // They take it while a round runs: after its first prompt.
        t.chunks();
        let (trace, seen, others) = (t.trace.clone(), t.seen, machine.clone());
        let others = std::thread::spawn(move || {
            while std::fs::read_to_string(&trace).unwrap().lines().count() <= seen {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            others.set(others.taken());
        });
        let no = t.vk.prove_longer().unwrap_err().to_string();
        others.join().unwrap();
        assert!(no.starts_with(NO_ROOM), "{no}");
        assert_eq!((t.vk.proven_len(), context(&t)), (Some(24_576), FIRST));
        machine.set(plenty);
        t.read(1, 100);
        // The rounds two and three. Until then conversations leave free what the proof takes.
        machine.set(machine.taken() + (40 << 30));
        let before = t.vk.tokens_left();
        for left in [Some(24_576), None] {
            t.vk.prove_longer().unwrap();
            assert_eq!(t.vk.proven_len(), left);
        }
        let after = t.vk.tokens_left();
        assert!(before < after, "{before}, {after}");
        machine.set(plenty);
        // Then prompts of every length.
        t.read(1, 30_000);
        assert_eq!(context(&t), 131_072);
        // Beside a conversation that long, back from disk, a proof keeps the first size as well.
        t.vk.prove_later(24_576, 1, Box::new(OneClass(131_072)));
        t.vk.prove_longer().unwrap();
        assert_eq!(context(&t), FIRST);
    }
}
