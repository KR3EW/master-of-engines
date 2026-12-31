//! Every switch of the prompt path at the shape of the tiny model, on the driver that computes
//! nothing: prompts shorter and longer than a chunk, going on after what a conversation holds,
//! with checkpoints, and prompts of two conversations in one chunk. A program refuses units it
//! was not recorded for before anything runs, so this needs no device. `live_units` does the
//! same for the write path.
//!
//! The products by matrix instructions (the class `device-f16`) exist at the width of the real
//! model only, and with them the switches in [`REFUSED`]. The walks over the settings of the
//! device profile (`moe kernels`, `moe rehearse`) read prompts with those, and programs are asked
//! the same question there when they are recorded.
//!
//! Needs `MOE_TINY_MODEL_DIR`; skips otherwise.

mod backend_support;

use std::collections::BTreeSet;

use backend_support::Checkpoint;
use moe_core::{Backend, PassOptions, PrefillRequest, Row, RowRequest};
use moe_vk::backend::{VkBackend, VkOptions};
use moe_vk::device::{WALK_DEVICES, WalkDevice};
use moe_vk::kernel_choice::KernelTuning;
use moe_vk::kvstore::StorePrecision;
use moe_vk::prefill::f16::PrefillRounding;
use moe_vk::prefill::f16::attn::UnionOptions;
use moe_vk::prefill::f16::pair::Choice;
use moe_vk::prefill::gdpconv::ConvKernel;
use moe_vk::prefill::gdpseq::GdpKernel;
use moe_vk::prefill::run::PrefillOptions;
use moe_vk::prefill::run::kern2::ExpertKernels;

const OPTIONS: PassOptions = PassOptions { mtp_context: true };
const CHUNK: usize = 512;

type Set = fn(&mut PrefillOptions);

/// Switches this shape has no kernels for, with a part of what they are refused with.
const REFUSED: &[(&str, &str)] = &[
    ("attn_union=128", "belongs to the rounding class device-f16"),
    ("attn_union=64", "belongs to the rounding class device-f16"),
    ("attn_union=p64", "belongs to the rounding class device-f16"),
    (
        "attn_union=p64m",
        "belongs to the rounding class device-f16",
    ),
    (
        "attn_union=p128",
        "belongs to the rounding class device-f16",
    ),
    ("index_coop", "belongs to the rounding class device-f16"),
    ("pair=s96", "expert pair requires device-f16"),
    ("pair=h128", "expert pair requires device-f16"),
    ("pair=h128x", "expert pair requires device-f16"),
    ("pair=h128r", "expert pair requires device-f16"),
    ("pair=h128v", "expert pair requires device-f16"),
    ("small_experts", "expert pair requires device-f16"),
    ("small_experts_rows", "expert pair requires device-f16"),
    ("expert_lean", "expert pair requires device-f16"),
    ("expert_space", "expert pair requires device-f16"),
    ("compact_experts", "expert pair requires device-f16"),
    ("expert_blocks", "expert pair requires device-f16"),
    ("pdense_resident", "resident copies require device-f16"),
    ("pdense_next", "resident copies require device-f16"),
    ("pdense_x", "pdense_x incompatible configuration"),
    ("pdense_wide", "pdense_wide requires pdense_x"),
    ("gdp_beside", "folded GDP preparation"),
    ("pgdp_fold", "folded GDP preparation"),
    ("pgdp8", "GDP eight: Nano only"),
    ("half_gdp", "halves between kernels need the packed"),
    ("half_streams", "halves between kernels need the packed"),
    ("half_experts", "halves between kernels need the packed"),
    ("direct_kv", "direct_kv needs the attention over packed"),
];

/// Switches that are taken here and change neither a kernel nor the number of starts: they are
/// about stages of the class above, or about when and where something is computed.
const WITHOUT_EFFECT: &[&str] = &[
    "gdp_conv",
    "capture_streams",
    "expert_listed",
    "expert_tile_rows=32",
    "expert_tile_rows=64",
    "expert_tile_rows=96",
    "expert_tile_rows=128",
    "expert_units",
    "reuse_full",
    "pdense",
    "pdense_pair",
    "pdense_live",
    "pdense_blocks",
    "moe_beside",
    "experts_beside",
    "pstream",
    "pmix",
    "ppair",
    "last_only",
    "even_rows",
];

/// Every switch with the values it can have beside its default. A new field of the options does
/// not compile here until somebody decides which of the two lists it belongs to.
fn switches() -> Vec<(&'static str, Set)> {
    let PrefillOptions {
        // Sizes, prices and limits: they cut the same stages elsewhere.
        max_rows: _,
        max_context: _,
        query_batch: _,
        dense: _,
        expert: _,
        down_tm: _,
        down_tqt: _,
        down_tnt: _,
        cost: _,
        budget_s: _,
        fill: _,
        cost_from_device: _,
        max_submissions: _,
        adapt: _,
        index_long_from: _,
        // Set by the backend from its own options and the layout of the experts.
        expert_slice: _,
        // Copies for a comparison on a device.
        audit: _,
        // Both classes run every switch below.
        rounding: _,
        // The switches.
        indexer_tile: _,
        strict: _,
        gdp_registers: _,
        gdp_split: _,
        gdp_kernel: _,
        gdp_conv: _,
        capture_streams: _,
        profile: _,
        expert_kernels: _,
        attn_tile_rows: _,
        attn_union: _,
        expert_listed: _,
        index_coop: _,
        tail_rows: _,
        expert_tile_rows: _,
        expert_units: _,
        store: _,
        reuse_full: _,
        pair: _,
        pdense: _,
        pdense_pair: _,
        pdense_resident: _,
        pdense_next: _,
        pdense_x: _,
        pdense_wide: _,
        pdense_live: _,
        pdense_blocks: _,
        gdp_beside: _,
        moe_beside: _,
        experts_beside: _,
        small_experts: _,
        small_experts_rows: _,
        pgdp8: _,
        pgdp_fold: _,
        pstream: _,
        pmix: _,
        ppair: _,
        last_only: _,
        expert_lean: _,
        expert_space: _,
        compact_experts: _,
        expert_blocks: _,
        even_rows: _,
        half_gdp: _,
        half_streams: _,
        half_experts: _,
        direct_kv: _,
    } = PrefillOptions::default();
    fn union(o: &mut PrefillOptions, text: &str) {
        o.attn_union = Some(UnionOptions::parse(text).unwrap());
    }
    vec![
        ("indexer_tile", |o| o.indexer_tile = 0),
        ("strict", |o| o.strict = false),
        // These two are about the kernel with a workgroup per head.
        ("gdp_registers", |o| {
            o.gdp_kernel = GdpKernel::Head;
            o.gdp_registers = false;
        }),
        ("gdp_split", |o| {
            o.gdp_kernel = GdpKernel::Head;
            o.gdp_split = true;
        }),
        ("gdp_kernel", |o| o.gdp_kernel = GdpKernel::Head),
        ("gdp_conv", |o| o.gdp_conv = ConvKernel::Rows),
        ("capture_streams", |o| o.capture_streams = true),
        ("profile", |o| o.profile = true),
        ("expert_kernels", |o| {
            o.expert_kernels = ExpertKernels::Standard;
        }),
        ("attn_tile_rows", |o| o.attn_tile_rows = 8),
        ("attn_union=128", |o| union(o, "4,256,128")),
        ("attn_union=64", |o| union(o, "4,256,64")),
        ("attn_union=g64", |o| union(o, "4,256,g64")),
        ("attn_union=p64", |o| union(o, "4,256,p64")),
        ("attn_union=p64m", |o| union(o, "4,256,p64m")),
        ("attn_union=p128", |o| union(o, "4,256,p128")),
        ("expert_listed", |o| o.expert_listed = true),
        ("index_coop", |o| {
            union(o, "4,256,p64");
            o.index_coop = true;
        }),
        ("tail_rows", |o| o.tail_rows = 128),
        ("expert_tile_rows=32", |o| o.expert_tile_rows = 32),
        ("expert_tile_rows=64", |o| o.expert_tile_rows = 64),
        ("expert_tile_rows=96", |o| o.expert_tile_rows = 96),
        ("expert_tile_rows=128", |o| o.expert_tile_rows = 128),
        ("expert_units", |o| o.expert_units = true),
        ("store=f16", |o| o.store = StorePrecision::F16),
        ("store=fp8", |o| o.store = StorePrecision::Fp8),
        ("reuse_full", |o| o.reuse_full = true),
        ("pair=s96", |o| o.pair = Some(Choice::S96)),
        ("pair=h128", |o| o.pair = Some(Choice::H128)),
        ("pair=h128x", |o| o.pair = Some(Choice::H128x)),
        ("pair=h128r", |o| o.pair = Some(Choice::H128r)),
        ("pair=h128v", |o| o.pair = Some(Choice::H128v)),
        ("pdense", |o| o.pdense = Some("mixed")),
        ("pdense_pair", |o| {
            o.pdense = Some("mixed");
            o.pdense_pair = true;
        }),
        ("pdense_resident", |o| {
            o.pdense = Some("mixed");
            o.pdense_resident = true;
        }),
        ("pdense_next", |o| {
            o.pdense = Some("mixed");
            o.pdense_resident = true;
            o.pdense_next = true;
        }),
        ("pdense_x", |o| o.pdense_x = true),
        ("pdense_wide", |o| o.pdense_wide = true),
        ("pdense_live", |o| o.pdense_live = true),
        ("pdense_blocks", |o| o.pdense_blocks = true),
        ("gdp_beside", |o| {
            o.pgdp_fold = true;
            o.gdp_beside = true;
        }),
        ("moe_beside", |o| o.moe_beside = true),
        ("experts_beside", |o| o.experts_beside = true),
        ("small_experts", |o| {
            o.pair = Some(Choice::H128x);
            o.small_experts = true;
        }),
        ("small_experts_rows", |o| {
            o.pair = Some(Choice::H128x);
            o.small_experts_rows = 768;
        }),
        ("pgdp8", |o| o.pgdp8 = true),
        ("pgdp_fold", |o| o.pgdp_fold = true),
        ("pstream", |o| o.pstream = true),
        ("pmix", |o| o.pmix = true),
        ("ppair", |o| o.ppair = true),
        ("last_only", |o| o.last_only = true),
        ("expert_lean", |o| {
            o.pair = Some(Choice::H128v);
            o.expert_lean = true;
        }),
        ("expert_space", |o| {
            o.pair = Some(Choice::H128v);
            o.expert_space = true;
        }),
        ("compact_experts", |o| {
            o.pair = Some(Choice::H128v);
            o.compact_experts = true;
        }),
        ("expert_blocks", |o| {
            o.pair = Some(Choice::H128v);
            o.expert_blocks = true;
        }),
        ("even_rows", |o| o.even_rows = true),
        ("half_gdp", |o| o.half_gdp = true),
        ("half_streams", |o| o.half_streams = true),
        ("half_experts", |o| o.half_experts = true),
        ("direct_kv", |o| o.direct_kv = true),
    ]
}

fn open(set: Set, rounding: PrefillRounding) -> Result<VkBackend, String> {
    open_with(set, rounding, 16)
}

fn open_with(
    set: Set,
    rounding: PrefillRounding,
    max_checkpoints: u32,
) -> Result<VkBackend, String> {
    let dir = Checkpoint::TinyX32.dir().unwrap();
    let mut options = VkOptions {
        max_context: 4096,
        max_conversations: 6,
        max_checkpoints,
        prefill_chunk: CHUNK as u32,
        device: moe_vk::DeviceConfig::for_test(64 << 20),
        ..VkOptions::default()
    };
    // The layout of the experts every kernel of this shape reads.
    let plain = serde_json::json!({"moe_kernel_tuning": 1});
    options.kernels = Some(KernelTuning::from_json(&plain).unwrap());
    options.device.cache_walk = Some(WalkDevice::from_name(WALK_DEVICES[0].name).unwrap());
    options.device.cooperative = true;
    // The names of the kernels, and no compiler.
    options.record_sources = true;
    options.prefill.rounding = rounding;
    set(&mut options.prefill);
    // The backend hands these two on from its own options.
    options.store_precision = options.prefill.store;
    options.strict = options.prefill.strict;
    VkBackend::open(&dir, options).map_err(|e| e.to_string())
}

fn tokens(n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| 1000 + i * 7919 % 60_000).collect()
}

fn request(c: u64, n: usize, checkpoints_at: Vec<u64>) -> PrefillRequest {
    PrefillRequest {
        conversation: c,
        tokens: tokens(n),
        checkpoints_at,
        outputs: Vec::new(),
        options: OPTIONS,
        chunk: CHUNK,
    }
}

/// What a switch can change: kernels, and starts and submissions per prompt.
type Seen = (BTreeSet<String>, Vec<u32>);

/// Reads prompts of every kind.
fn read(b: &mut VkBackend) -> Result<Seen, String> {
    let mut starts = Vec::new();
    for c in 1..=3 {
        b.open(c).unwrap();
    }
    // Short, a whole chunk, a chunk with a short rest, several; each after the ones before, so
    // that the later ones select what they attend to.
    for (n, at) in [
        (40, vec![]),
        (CHUNK, vec![141]),
        (CHUNK + 21, vec![]),
        (3 * CHUNK + 200, vec![1200, 2000]),
    ] {
        let what = |e: moe_vk::Error| format!("a prompt of {n} tokens: {e}");
        let mut task = b.prefill_begin(request(1, n, at)).map_err(what)?;
        if !task.is_native() {
            return Err(format!("a prompt of {n} tokens: not by the prompt path"));
        }
        loop {
            let step = b.prefill_step(&mut task).map_err(what)?;
            if step.done {
                break;
            }
        }
        starts.extend([b.last.dispatches, b.last.prefill_submissions]);
        let row = RowRequest {
            row: Row {
                conversation: 1,
                position: b.committed_len(1).unwrap(),
                parent: None,
            },
            token: 7,
            logits: false,
        };
        b.forward(&[row], &OPTIONS).map_err(what)?;
        b.commit(&[0]).map_err(what)?;
    }
    let what = |e: moe_vk::Error| format!("two prompts in a chunk: {e}");
    let both = vec![request(2, 90, vec![]), request(3, 200, vec![64])];
    if let Some(mut task) = b.prefill_begin_joint(&both).map_err(what)? {
        loop {
            let steps = b.prefill_step_joint(&mut task).map_err(what)?;
            if steps.iter().all(|s| s.done) {
                break;
            }
        }
    }
    let kernels = b.recorded_kernels().into_iter().map(|(k, _)| k.module);
    Ok((kernels.collect(), starts))
}

#[test]
fn no_switch_counts_units_nothing_was_recorded_for() {
    if Checkpoint::TinyX32.dir().is_none() {
        return;
    }
    moe_vk::null_driver::enable(WALK_DEVICES[0]);
    let usual = open(|_| {}, PrefillRounding::Exact)
        .and_then(|mut b| read(&mut b))
        .unwrap();
    let (mut wrong, mut ran) = (Vec::new(), 0);
    for (name, set) in switches() {
        let refused = REFUSED.iter().find(|(n, _)| *n == name);
        let got = open(set, PrefillRounding::Exact).and_then(|mut b| read(&mut b));
        match (got, refused) {
            (Ok(seen), None) => {
                ran += 1;
                if (seen == usual) != WITHOUT_EFFECT.contains(&name) {
                    wrong.push(format!("{name}: changed something: {}", seen != usual));
                }
            }
            (Err(e), Some((_, why))) if e.contains(why) => {}
            (Ok(_), Some(_)) => wrong.push(format!("{name}: is no longer refused")),
            (Err(e), _) => wrong.push(format!("{name}: {e}")),
        }
    }
    // The other class as a whole: when this shape gets it, its switches belong above.
    let other = open(|_| {}, PrefillRounding::DeviceF16).and_then(|mut b| read(&mut b));
    if !matches!(&other, Err(e) if e.contains("is not supported")) {
        wrong.push(format!("device-f16: {:?}", other.err()));
    }
    println!(
        "live_prompts: {ran} switches ran, {} of them without effect here, {} refused",
        WITHOUT_EFFECT.len(),
        REFUSED.len()
    );
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// A chunk keeps 16 states at most. A prompt that asks for more is read all the same, with the
/// last ones of the chunk; and the states nobody got are free again.
#[test]
fn more_checkpoints_than_a_chunk_keeps_do_not_fail_the_prompt() {
    if Checkpoint::TinyX32.dir().is_none() {
        return;
    }
    moe_vk::null_driver::enable(WALK_DEVICES[0]);
    let mut b = open_with(|_| {}, PrefillRounding::Exact, 64).unwrap();
    for (c, points) in [(1, 15u64), (2, 16), (3, 17), (4, 30)] {
        b.open(c).unwrap();
        let at: Vec<u64> = (1..=points).map(|i| i * 16).collect();
        let mut task = b.prefill_begin(request(c, CHUNK, at.clone())).unwrap();
        assert!(task.is_native());
        let mut got = Vec::new();
        loop {
            let step = b
                .prefill_step(&mut task)
                .unwrap_or_else(|e| panic!("{points} checkpoints in a chunk: {e}"));
            got.extend(step.checkpoints.iter().map(|(at, _)| *at));
            if step.done {
                break;
            }
        }
        assert_eq!(got, at[at.len().saturating_sub(16)..]);
        assert_eq!(b.committed_len(c), Some(CHUNK as u64));
    }
}
