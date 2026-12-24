//! What a draft step costs where two, three or four conversations draft: one after the other as
//! ever, the same with packed rows kept on the host, and all in one step
//! (`write.fast.draft_group`). Goes through [`VkBackend`], so the time of the host counts as
//! well. The weights may be those of a synthetic checkpoint in the real form (`nano_synth`):
//! times need no meaning in the text.
//!
//! ```text
//! vk_draft_group <model-dir> --tuning FILE [--tier fast-v0] [--context 2600] [--steps 200]
//! vk_draft_group <headers-dir> --tuning FILE --walk [--sources DIR]
//!     the plan and, in DIR, the sources of the kernels a run asks for; no device
//! ```
//!
//! Lines: `PLAN rows submissions dispatches barriers`, `STEP arm users round ms`, `BITS`, `DONE`.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use moe_core::{
    Backend, DraftAsk, DraftPick, DraftPicker, PassOptions, PickedDraft, PrefillRequest,
};
use moe_sample::SamplerParams;
use moe_vk::backend::{VkBackend, VkOptions};
use moe_vk::kernel_choice::KernelTuning;
use moe_vk::model::{LoadOptions, Precision};

const ARMS: [&str; 3] = ["std", "kept", "together"];
/// There and back, so that a drift of the clock meets every arm.
const ORDER: [usize; 6] = [0, 1, 2, 2, 1, 0];

type Fault = Box<dyn std::error::Error>;

struct Known(SamplerParams);

impl DraftPicker for Known {
    fn pick(&mut self, _: u64, _: u64, _: &[f32]) -> Option<DraftPick> {
        None
    }
    fn sampling(&self, c: u64) -> Option<(SamplerParams, u64)> {
        Some((self.0.clone(), c * 31 + 5))
    }
}

struct Args {
    dir: PathBuf,
    tuning: PathBuf,
    tier: String,
    context: usize,
    steps: usize,
    walk: bool,
    sources: Option<PathBuf>,
}

fn parse() -> Result<Args, Fault> {
    let mut it = std::env::args().skip(1);
    let mut a = Args {
        dir: it
            .next()
            .ok_or("usage: vk_draft_group <dir> --tuning FILE")?
            .into(),
        tuning: PathBuf::new(),
        tier: "fast-v0".into(),
        context: 2600,
        steps: 200,
        walk: false,
        sources: None,
    };
    while let Some(name) = it.next() {
        let mut value = || it.next().ok_or(format!("{name} needs a value"));
        match name.as_str() {
            "--tuning" => a.tuning = value()?.into(),
            "--tier" => a.tier = value()?,
            "--context" => a.context = value()?.parse()?,
            "--steps" => a.steps = value()?.parse()?,
            "--walk" => a.walk = true,
            "--sources" => a.sources = Some(value()?.into()),
            _ => return Err(format!("unknown option {name}").into()),
        }
    }
    Ok(a)
}

fn token(c: u64, at: usize) -> u32 {
    let x = (c.wrapping_mul(7919) + at as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    2000 + (x >> 40) as u32 % 30_000
}

/// The list of a conversation: frequent tokens, and `own` rare ones nobody else has. Real
/// conversations have 4 to 19 tokens outside the panel.
fn list(c: u64, own: u32) -> Vec<u32> {
    let rare = 200_000 + c as u32 * 5_000;
    std::iter::once(0)
        .chain(2000..4048)
        .chain((0..own).map(|i| rare + i * 37))
        .collect()
}

fn draft(
    vk: &mut VkBackend,
    users: u64,
    step: usize,
    params: &SamplerParams,
) -> Result<(Vec<PickedDraft>, f64), Fault> {
    let asks: Vec<DraftAsk> = (1..=users)
        .map(|c| DraftAsk {
            conversation: c,
            first_token: token(c, 100_000 + step),
            steps: 1,
        })
        .collect();
    let mut picker = Known(params.clone());
    let started = Instant::now();
    // As the engine does: together where the backend can, else one call for each.
    let out = if vk.drafts_together() > 1 {
        vk.mtp_draft_group(&asks, &mut picker)?
    } else {
        asks.iter()
            .map(|a| vk.mtp_draft_with(a.conversation, a.first_token, 1, &mut picker))
            .collect::<Result<_, _>>()?
    };
    Ok((out, started.elapsed().as_secs_f64() * 1e3))
}

fn run(a: &Args) -> Result<(), Fault> {
    let base: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&a.tuning)?)?;
    let tuning = |arm: &str| -> Result<KernelTuning, Fault> {
        let mut v = base.clone();
        v["fast"]["draft_group"] = arm.into();
        Ok(KernelTuning::from_json(&v)?)
    };
    let mut opts = VkOptions {
        load: LoadOptions {
            recipe: Some(moe_pack::Recipe::builtin(&a.tier).ok_or("unknown tier")?),
            precision: Precision {
                name: a.tier.clone(),
                classes: Vec::new(),
            },
            ..LoadOptions::default()
        },
        max_context: 8192,
        max_conversations: 4,
        cache_dir: std::env::var_os("MOE_VK_CACHE_DIR").map(PathBuf::from),
        // The plan has room for the panel of all arms.
        kernels: Some(tuning("together")?),
        draft_shortlist: true,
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
    let options = PassOptions { mtp_context: true };
    for c in 1..=4u64 {
        vk.open(c)?;
        let mut task = vk.prefill_begin(PrefillRequest {
            conversation: c,
            tokens: (0..a.context + c as usize * 7)
                .map(|i| token(c, i))
                .collect(),
            checkpoints_at: Vec::new(),
            outputs: Vec::new(),
            options,
            chunk: 2048,
        })?;
        while !vk.prefill_step(&mut task)?.done {}
        vk.set_draft_shortlist(c, &list(c, 4 + 5 * c as u32));
    }
    let samplers = [SamplerParams::greedy(), SamplerParams::default()];
    let (mut compared, mut other) = (0u32, 0u32);
    for users in 2..=4u64 {
        let mut want: Vec<Vec<PickedDraft>> = Vec::new();
        for (round, arm) in ORDER.into_iter().enumerate() {
            vk.set_kernel_tuning(tuning(ARMS[arm])?)?;
            // Every kernel runs twice before its time counts.
            for step in 0..8 {
                draft(&mut vk, users, step, &samplers[step % 2])?;
            }
            if round < 3 {
                for (rows, p) in vk.draft_plans() {
                    println!(
                        "PLAN {} {rows} {} {} {}",
                        ARMS[arm], p.submissions, p.dispatches, p.barriers
                    );
                }
            }
            let before = vk.grouped_drafts().1;
            for step in 0..a.steps {
                let (got, ms) = draft(&mut vk, users, step, &samplers[step % 2])?;
                println!("STEP {} {users} {round} {ms:.4}", ARMS[arm]);
                if step >= 40 {
                    continue;
                }
                if round == 0 {
                    want.push(got);
                    continue;
                }
                // The numbers of a draft do not depend on the arm; the walk computes none.
                for (x, y) in want[step].iter().zip(&got) {
                    let bits = |d: &PickedDraft| -> Vec<u32> {
                        let f = d.hidden.iter().chain(&d.probabilities);
                        f.map(|v| v.to_bits())
                            .chain(d.tokens.iter().copied())
                            .collect()
                    };
                    compared += 1;
                    other += u32::from(bits(x) != bits(y) || x.tokens.is_empty());
                }
            }
            let steps = vk.grouped_drafts().1 - before;
            let expected = if ARMS[arm] == "together" {
                a.steps as u64
            } else {
                0
            };
            if steps != expected {
                return Err(format!("{}: {steps} steps for several", ARMS[arm]).into());
            }
        }
    }
    println!("BITS {compared} compared, {other} different bits");
    if a.walk {
        let kernels = vk.recorded_kernels();
        if let Some(dir) = &a.sources {
            std::fs::create_dir_all(dir)?;
            for (k, _) in &kernels {
                std::fs::write(dir.join(format!("{}.glsl", k.module)), &k.glsl)?;
            }
        }
        println!("WALK {} kernels", kernels.len());
    }
    println!("DONE");
    if other > 0 {
        return Err("a draft depends on how it was computed".into());
    }
    Ok(())
}

fn main() -> ExitCode {
    match parse().and_then(|a| run(&a)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("vk_draft_group: {e}");
            ExitCode::FAILURE
        }
    }
}
