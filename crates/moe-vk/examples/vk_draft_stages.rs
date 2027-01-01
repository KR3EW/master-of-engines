//! Where the time of a draft step goes: the chain of one and of two steps with a timestamp at
//! every barrier, the same with two timestamps around it, for two sizes of the panel and both
//! orders of the block. The weights may be those of a synthetic checkpoint in the real form
//! (`nano_synth`): times need no meaning in the text.
//!
//! ```text
//! vk_draft_stages <model-dir> --tuning FILE [--context 1400] [--steps 200] [--rounds 4]
//! vk_draft_stages <headers-dir> --tuning FILE --walk     the kernels a run asks for; no device
//! ```
//!
//! Lines: `CHAIN arm depth round wall_us gpu_us` (two timestamps), `SUM arm depth round wall_us
//! gpu_us` (all timestamps: how much they cost), `STAGE arm depth round gpu_us name`, each the
//! median of the steps; `BITS`, `DONE`.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use moe_core::{Backend, DraftPick, DraftPicker, PassOptions, PickedDraft, PrefillRequest};
use moe_sample::SamplerParams;
use moe_vk::backend::{VkBackend, VkOptions};
use moe_vk::kernel_choice::KernelTuning;
use moe_vk::model::{LoadOptions, Precision};

/// Name, `draft_panel`, `draft_order`.
const ARMS: [(&str, &str, &str); 3] = [
    ("std", "32768", "std"),
    ("chains", "32768", "chains"),
    ("half-panel", "16384", "std"),
];
const WARM: usize = 8;

type Fault = Box<dyn std::error::Error>;

struct Greedy;

impl DraftPicker for Greedy {
    fn pick(&mut self, _: u64, _: u64, _: &[f32]) -> Option<DraftPick> {
        None
    }
    fn sampling(&self, _: u64) -> Option<(SamplerParams, u64)> {
        Some((SamplerParams::greedy(), 5))
    }
}

struct Args {
    dir: PathBuf,
    tuning: PathBuf,
    context: usize,
    steps: usize,
    rounds: usize,
    walk: bool,
}

fn parse() -> Result<Args, Fault> {
    let mut it = std::env::args().skip(1);
    let usage = "usage: vk_draft_stages <dir> --tuning FILE";
    let mut a = Args {
        dir: it.next().ok_or(usage)?.into(),
        tuning: PathBuf::new(),
        context: 1400,
        steps: 200,
        rounds: 4,
        walk: false,
    };
    while let Some(name) = it.next() {
        let mut value = || it.next().ok_or(format!("{name} needs a value"));
        match name.as_str() {
            "--tuning" => a.tuning = value()?.into(),
            "--context" => a.context = value()?.parse()?,
            "--steps" => a.steps = value()?.parse()?,
            "--rounds" => a.rounds = value()?.parse()?,
            "--walk" => a.walk = true,
            _ => return Err(format!("unknown option {name}").into()),
        }
    }
    if a.steps == 0 || a.rounds == 0 || a.context < 2 {
        return Err(usage.into());
    }
    Ok(a)
}

fn token(at: usize) -> u32 {
    let x = (at as u64 + 7919).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    2000 + (x >> 40) as u32 % 30_000
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn bits(d: &PickedDraft) -> Vec<u32> {
    let f = d.hidden.iter().chain(&d.probabilities);
    f.map(|v| v.to_bits())
        .chain(d.tokens.iter().copied())
        .collect()
}

fn run(a: &Args) -> Result<(), Fault> {
    let base: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&a.tuning)?)?;
    let tuning = |(_, panel, order): (&str, &str, &str)| -> Result<KernelTuning, Fault> {
        let mut v = base.clone();
        v["fast"]["draft_panel"] = panel.into();
        v["fast"]["draft_order"] = order.into();
        Ok(KernelTuning::from_json(&v)?)
    };
    let mut opts = VkOptions {
        load: LoadOptions {
            recipe: Some(moe_pack::Recipe::builtin("fast-v0").ok_or("unknown tier")?),
            precision: Precision {
                name: "fast-v0".into(),
                classes: Vec::new(),
            },
            ..LoadOptions::default()
        },
        max_context: 8192,
        max_conversations: 1,
        cache_dir: std::env::var_os("MOE_VK_CACHE_DIR").map(PathBuf::from),
        kernels: Some(tuning(ARMS[0])?),
        draft_shortlist: true,
        gpu_timestamps: true,
        ..VkOptions::default()
    };
    // No submission may take longer, whatever the defaults say.
    opts.device.abort_s = 0.3;
    opts.device.max_abort_s = Some(0.3);
    opts.device.fence_timeout_s = 0.3;
    opts.device.budget_s = 0.1;
    if a.walk {
        let device = moe_vk::device::WALK_DEVICES[0];
        moe_vk::null_driver::enable(device);
        opts.device.cache_walk = Some(moe_vk::device::WalkDevice::Named(device.name.to_owned()));
        opts.record_sources = true;
    }
    let mut vk = VkBackend::open(&a.dir, opts)?;
    vk.set_draft_chain(true);
    vk.set_draft_shortlist_in_step(true);
    vk.open(1)?;
    let mut task = vk.prefill_begin(PrefillRequest {
        conversation: 1,
        tokens: (0..a.context).map(token).collect(),
        checkpoints_at: Vec::new(),
        outputs: Vec::new(),
        options: PassOptions { mtp_context: true },
        chunk: 2048,
    })?;
    while !vk.prefill_step(&mut task)?.done {}
    let list: Vec<u32> = std::iter::once(0)
        .chain(2000..4048)
        .chain((0..8).map(|i| 200_000 + i * 37))
        .collect();
    vk.set_draft_shortlist(1, &list);
    let mut first: BTreeMap<(usize, usize), Vec<u32>> = BTreeMap::new();
    let (mut compared, mut other) = (0u32, 0u32);
    for round in 0..a.rounds {
        // There and back, so that a drift of the clock meets every arm.
        let mut arms: Vec<usize> = (0..ARMS.len()).collect();
        if round % 2 == 1 {
            arms.reverse();
        }
        for arm in arms {
            vk.set_kernel_tuning(tuning(ARMS[arm])?)?;
            for fine in [false, true] {
                vk.set_gpu_timestamps_fine(fine)?;
                for depth in [1, 2] {
                    let (mut wall, mut gpu) = (Vec::new(), Vec::new());
                    let mut stages: BTreeMap<String, Vec<f64>> = BTreeMap::new();
                    for step in 0..WARM + a.steps {
                        let before = vk.chain_steps();
                        let started = Instant::now();
                        let got = vk.mtp_draft_with(1, token(step % 16), depth, &mut Greedy)?;
                        let took = started.elapsed().as_secs_f64() * 1e6;
                        if vk.chain_steps() - before != depth as u64 {
                            return Err("a draft did not go through the chain".into());
                        }
                        if step < WARM {
                            continue;
                        }
                        wall.push(took);
                        for (name, s) in &vk.last.gpu_seconds {
                            if name == "draft_step" {
                                gpu.push(s * 1e6);
                            } else if let Some(name) = name.strip_prefix("draft_step/") {
                                stages.entry(name.to_owned()).or_default().push(s * 1e6);
                            }
                        }
                        if step < WARM + 16 {
                            // The panel chooses what is drawn from, the order changes no bit.
                            let panel = usize::from(ARMS[arm].1 == "16384");
                            let key = (panel * 1000 + depth, step);
                            let want = first.entry(key).or_insert_with(|| bits(&got));
                            compared += 1;
                            other += u32::from(*want != bits(&got));
                        }
                    }
                    let (wall, gpu) = (median(wall), median(gpu));
                    let (kind, name) = (if fine { "SUM" } else { "CHAIN" }, ARMS[arm].0);
                    println!("{kind} {name} {depth} {round} {wall:.1} {gpu:.1}");
                    if fine == stages.is_empty() {
                        return Err("the timestamps are not those asked for".into());
                    }
                    for (stage, v) in stages {
                        println!("STAGE {name} {depth} {round} {:.2} {stage}", median(v));
                    }
                }
            }
        }
    }
    println!("BITS {compared} compared, {other} different");
    if a.walk {
        println!("WALK {} kernels", vk.recorded_kernels().len());
    }
    println!("DONE");
    if other > 0 {
        return Err("a draft depends on the order of its kernels".into());
    }
    Ok(())
}

fn main() -> ExitCode {
    match parse().and_then(|a| run(&a)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("vk_draft_stages: {e}");
            ExitCode::FAILURE
        }
    }
}
