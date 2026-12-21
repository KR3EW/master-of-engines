//! The prefill path against the write path, end to end: a prompt read in
//! chunks by the prefill kernels must leave, row for row, the bits the write
//! kernels leave when the same tokens go through them token by token
//! (chains of rows in passes of up to eight): residual streams after every
//! sublayer, final hidden states, GDP states, keys, values and indexer keys
//! (up to the sign of a zero). Also against the golden values within the
//! tolerance of the model specification.
//!
//! Needs a Vulkan device, `glslc` (or a filled `MOE_VK_CACHE_DIR`) and
//! `MOE_TINY_MODEL_DIR`; skips itself otherwise. `--nocapture` prints the
//! counters of every chunk.

mod backend_support;

use std::collections::BTreeMap;

use backend_support::{Checkpoint, Golden};
use moe_core::{Backend, ConversationState, PassOptions, Row, RowRequest, SublayerKind};
use moe_vk::backend::{VkBackend, VkOptions};
use moe_vk::gdp::GdpStatePool;
use moe_vk::kvstore::{KvStore, StorePrecision, StoreShape};
use moe_vk::model::{DeviceModel, LoadOptions};
use moe_vk::prefill::gdpconv::{ConvKernel, ConvParPlan};
use moe_vk::prefill::gdpseq::{GdpKernel, GdpSeqPlan};
use moe_vk::prefill::plan::Interruption;
use moe_vk::prefill::run::{ChunkReport, Prefill, PrefillOptions};
use moe_vk::{DeviceConfig, Gpu, Kernels};

/// The write path, token by token: streams after every sublayer (per row),
/// final hidden states and the exported state.
struct Reference {
    streams: BTreeMap<String, Vec<f32>>,
    hidden: Vec<f32>,
    state: ConversationState,
}

fn cache_dir() -> std::path::PathBuf {
    std::env::var_os("MOE_VK_CACHE_DIR")
        .filter(|d| !d.is_empty())
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("moe-vk-test-cache"))
}

fn device(test: &str) -> Option<(Gpu, Kernels)> {
    let gpu = match Gpu::new(DeviceConfig::for_test(
        backend_support::TINY_MIN_BUFFER_BYTES,
    )) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("SKIP {test}: no usable Vulkan device ({e})");
            return None;
        }
    };
    let kernels = Kernels::new(Some(cache_dir()));
    let given = std::env::var_os("MOE_VK_CACHE_DIR").filter(|d| !d.is_empty());
    if !kernels.compiler.glslc_available() && given.is_none() {
        eprintln!("SKIP {test}: no `glslc` and no MOE_VK_CACHE_DIR");
        return None;
    }
    Some((gpu, kernels))
}

fn reference(checkpoint: Checkpoint, test: &str, tokens: &[u32]) -> Option<Reference> {
    let opts = VkOptions {
        max_context: 4096,
        max_pass_rows: 128,
        ..VkOptions::default()
    };
    let mut b: VkBackend = backend_support::backend(checkpoint, test, opts)?;
    b.set_trace(true);
    b.open(1).expect("open");
    let mut hidden = Vec::new();
    for (ci, chunk) in tokens.chunks(128).enumerate() {
        let start = ci * 128;
        let rows: Vec<RowRequest> = chunk
            .iter()
            .enumerate()
            .map(|(i, &token)| RowRequest {
                row: Row {
                    conversation: 1,
                    position: (start + i) as u64,
                    parent: (i > 0).then(|| i as u32 - 1),
                },
                token,
                logits: false,
            })
            .collect();
        let out = b.forward(&rows, &PassOptions::default()).expect("forward");
        for r in 0..rows.len() {
            hidden.extend_from_slice(out.hidden(r));
        }
        let all: Vec<u32> = (0..rows.len() as u32).collect();
        b.commit(&all).expect("commit");
    }
    let trace = b.take_trace();
    let streams = trace
        .floats
        .into_iter()
        .filter(|(k, _)| k.starts_with("streams."))
        .collect();
    let state = b.export_state(1).expect("export");
    Some(Reference {
        streams,
        hidden,
        state,
    })
}

/// Same bits up to the sign of a zero; returns the number of differences.
fn diff(a: &[f32], b: &[f32]) -> usize {
    assert_eq!(a.len(), b.len(), "lengths");
    a.iter()
        .zip(b)
        .filter(|(x, y)| !(x.to_bits() == y.to_bits() || (**x == 0.0 && **y == 0.0)))
        .count()
}

fn rel_to_rms(mine: &[f32], golden: &[f32]) -> f64 {
    let rms = (golden.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / golden.len() as f64)
        .sqrt()
        .max(1e-30);
    mine.iter()
        .zip(golden)
        .map(|(a, b)| (f64::from(*a) - f64::from(*b)).abs())
        .fold(0.0, f64::max)
        / rms
}

/// What the prefill left.
struct Prefilled {
    streams: BTreeMap<String, Vec<f32>>,
    hidden: Vec<f32>,
    gdp: Vec<moe_vk::gdp::GdpLayerData>,
    snapshot: Option<Vec<moe_vk::gdp::GdpLayerData>>,
    attn: Vec<moe_vk::kvstore::StoreExport>,
    reports: Vec<ChunkReport>,
    interruptions: u32,
    /// Whether time limits mean something on the device that ran it.
    timings_count: bool,
}

/// The fused convolution of the 2304-row cases.
const FUSE: moe_vk::prefill::gdpfuse::FusePlan = moe_vk::prefill::gdpfuse::FusePlan {
    block: 16,
    lanes: 4,
};

fn prefill(
    checkpoint: Checkpoint,
    test: &str,
    tokens: &[u32],
    chunk: u32,
    snapshot_at: Option<u64>,
    budget_s: Option<f64>,
) -> Option<Prefilled> {
    let dir = checkpoint.dir()?;
    let (mut gpu, mut kernels) = device(test)?;
    let model = DeviceModel::load(&mut gpu, &mut kernels, &dir, &LoadOptions::default())
        .unwrap_or_else(|e| panic!("load: {e}"));
    let desc = model.desc.clone();
    let n = tokens.len() as u32;
    let pf = Prefill::new(
        &mut gpu,
        &model,
        PrefillOptions {
            max_rows: chunk,
            max_context: 4096,
            capture_streams: true,
            budget_s,
            // The variant with the norms outside the sequential loop, on
            // the case in three chunks (same bits either way).
            gdp_split: chunk == 1000,
            // The per-head reference kernel on the case in three chunks, an
            // unpacked sequential plan with loops at 512 rows, the default
            // plan elsewhere (same bits every way).
            gdp_kernel: match chunk {
                1000 => GdpKernel::Head,
                512 => GdpKernel::Seq(GdpSeqPlan {
                    lanes: 2,
                    group_rows: 16,
                    packed: false,
                    unroll: false,
                    ahead: false,
                    wave: 0,
                    prepacked: false,
                }),
                // The fused convolution with a plan that expects packed keys.
                2304 => GdpKernel::Seq(moe_vk::prefill::gdpfuse::prepacked(
                    GdpSeqPlan::DEFAULT,
                    FUSE,
                )),
                _ => PrefillOptions::default().gdp_kernel,
            },
            // The row kernel of the convolution with the per-head kernel,
            // the row-parallel one elsewhere (same bits).
            gdp_conv: match chunk {
                1000 => ConvKernel::Rows,
                2304 => ConvKernel::Fused(FUSE),
                _ => ConvKernel::Par(ConvParPlan::DEFAULT),
            },
            ..PrefillOptions::default()
        },
    )
    .expect("prefill");
    let gdp_layers = desc.count(SublayerKind::Gdp) as u32;
    let pool = GdpStatePool::new(&mut gpu, model.gdp, gdp_layers.max(1), 4).expect("pool");
    pool.zero(&mut gpu, 0).expect("zero");
    let shape = StoreShape {
        key_dim: desc.attn.head_dim as u32,
        idx_dim: desc.attn.indexer_dim as u32,
        page_tokens: 256,
        pages_per_buffer: 64,
        max_rows: 8,
        precision: StorePrecision::F32,
    };
    let mut stores: Vec<KvStore> = (0..desc.count(SublayerKind::Attention))
        .map(|_| {
            let mut s = KvStore::new(&mut gpu, shape).expect("store");
            s.open(1).expect("open");
            s
        })
        .collect();
    let mut interruptions = 0u32;
    let mut last_done = 0usize;
    // Between two submissions the device is free for other work: the hook
    // runs a small job on it (a write round of another conversation would
    // go here) and counts the points of interruption.
    let mut hook = |gpu: &mut Gpu, at: &Interruption| -> moe_vk::Result<()> {
        assert!(at.done >= 1 && at.done < at.total);
        assert!(at.done == last_done + 1 || at.done == 1);
        last_done = at.done;
        interruptions += 1;
        pool_other(gpu)
    };
    let snaps: Vec<(u64, u32)> = snapshot_at.map(|p| vec![(p, 2)]).unwrap_or_default();
    let mut streams: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let mut hidden = Vec::new();
    let mut reports = Vec::new();
    // Chunk by chunk, so the captured streams of every chunk can be read.
    let mut src = 0u32;
    for (ci, part) in tokens.chunks(chunk as usize).enumerate() {
        let base = ci as u64 * u64::from(chunk);
        let r = pf
            .run_prompt(
                &mut gpu,
                &mut kernels,
                &model,
                &pool,
                src,
                1,
                &snaps,
                &mut stores,
                1,
                base,
                part,
                chunk,
                &mut hook,
            )
            .unwrap_or_else(|e| panic!("prefill chunk {ci}: {e}"));
        src = 1;
        reports.extend(r);
        let rows = part.len() as u32;
        let stride = pf.regions().streams.1 as usize;
        let width = desc.streams * desc.dim;
        for (i, p) in pf.capture_positions().iter().enumerate() {
            let all = pf.captured_streams(&gpu, i, rows).expect("capture");
            let e = streams.entry(format!("streams.{p}")).or_default();
            for row in all.chunks(stride) {
                e.extend_from_slice(&row[..width]);
            }
        }
        hidden.extend(pf.hidden(&gpu, rows).expect("hidden"));
    }
    let _ = n;
    let gdp = pool.export(&gpu, 1).expect("export");
    let snapshot = snapshot_at.map(|_| pool.export(&gpu, 2).expect("snapshot"));
    let attn = stores
        .iter()
        .map(|s| s.export(&gpu, 1).expect("store export"))
        .collect();
    for s in stores {
        s.free(&mut gpu);
    }
    pool.free(&mut gpu);
    pf.free(&mut gpu);
    model.free(&mut gpu);
    Some(Prefilled {
        streams,
        hidden,
        gdp,
        snapshot,
        attn,
        reports,
        interruptions,
        timings_count: backend_support::timings_count(&gpu),
    })
}

/// Other work on the device between two submissions.
fn pool_other(gpu: &mut Gpu) -> moe_vk::Result<()> {
    let b = gpu.create_buffer(4096)?;
    gpu.run_once(&[vec![moe_vk::device::Cmd::Fill {
        buffer: b,
        offset: 0,
        bytes: 4096,
        value: 7,
    }]])?;
    gpu.destroy_buffer(b);
    Ok(())
}

fn tokens_of(checkpoint: Checkpoint, n: usize) -> Vec<u32> {
    let mut g = Golden::open(checkpoint);
    let seq = if n <= 64 { "s64" } else { "s2304" };
    g.tokens(seq)[..n].to_vec()
}

/// The cases run one at a time: the time budget of a submission is a
/// statement about the device, which parallel tests would share.
static DEVICE: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn run_case(checkpoint: Checkpoint, n: usize, chunk: u32) {
    let _one = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let test = format!("prefill_{}_{n}_c{chunk}", checkpoint.name());
    let tokens = tokens_of(checkpoint, n);
    let snapshot_at = (n == 64).then_some(39u64);
    // Prefill first, then the write path (one device at a time).
    let Some(pf) = prefill(checkpoint, &test, &tokens, chunk, snapshot_at, None) else {
        return;
    };
    let Some(rf) = reference(checkpoint, &test, &tokens) else {
        return;
    };
    let mut failures = Vec::new();
    let mut compared = 0usize;
    for (name, mine) in &pf.streams {
        let want = rf
            .streams
            .get(name)
            .unwrap_or_else(|| panic!("{test}: the write path has no trace {name}"));
        let d = diff(mine, want);
        compared += mine.len();
        if d > 0 {
            failures.push(format!("{name}: {d} of {} differ", mine.len()));
        }
    }
    let d = diff(&pf.hidden, &rf.hidden);
    compared += pf.hidden.len();
    if d > 0 {
        failures.push(format!("hidden: {d} of {} differ", pf.hidden.len()));
    }
    for (i, (mine, want)) in pf.gdp.iter().zip(&rf.state.gdp).enumerate() {
        for (what, a, b) in [
            ("z", &mine.z, &want.z),
            ("window", &mine.window, &want.window),
        ] {
            let d = diff(a, b);
            compared += a.len();
            if d > 0 {
                failures.push(format!("gdp {i} {what}: {d} of {} differ", a.len()));
            }
        }
    }
    for (i, (mine, want)) in pf.attn.iter().zip(&rf.state.attn).enumerate() {
        for (what, a, b) in [
            ("k", &mine.k, &want.k),
            ("v", &mine.v, &want.v),
            ("ki", &mine.ki, &want.ki),
        ] {
            let d = diff(a, b);
            compared += a.len();
            if d > 0 {
                failures.push(format!("attention {i} {what}: {d} of {} differ", a.len()));
            }
        }
    }
    // Golden values (tolerance of the model specification: 2e-4 of the RMS).
    let mut g = Golden::open(checkpoint);
    let mut golden_worst = 0f64;
    let mut golden_lines = Vec::new();
    let mut check = |name: &str, mine: &[f32], g: &mut Golden| {
        if g.has(name) {
            let want = g.f32(name);
            let take = want.len().min(mine.len());
            let r = rel_to_rms(&mine[..take], &want[..take]);
            golden_lines.push(format!("{name}: {r:.2e}"));
            golden_worst = golden_worst.max(r);
        }
    };
    if n == 64 {
        for (name, mine) in &pf.streams {
            check(&format!("fp8.s64.{name}"), mine, &mut g);
        }
        check("fp8.s64.hidden", &pf.hidden, &mut g);
        let gdp_pos: Vec<usize> = rf_positions(checkpoint, SublayerKind::Gdp);
        for (i, p) in gdp_pos.iter().enumerate() {
            check(&format!("fp8.s64.gdp_state.{p}"), &pf.gdp[i].z, &mut g);
            check(&format!("fp8.s64.gdp_conv.{p}"), &pf.gdp[i].window, &mut g);
            if let Some(s) = &pf.snapshot {
                check(&format!("fp8.s64.at40.gdp_state.{p}"), &s[i].z, &mut g);
                check(&format!("fp8.s64.at40.gdp_conv.{p}"), &s[i].window, &mut g);
            }
        }
        for (i, p) in rf_positions(checkpoint, SublayerKind::Attention)
            .iter()
            .enumerate()
        {
            check(&format!("fp8.s64.kv_k.{p}"), &pf.attn[i].k, &mut g);
            check(&format!("fp8.s64.kv_v.{p}"), &pf.attn[i].v, &mut g);
            check(&format!("fp8.s64.indexer_k.{p}"), &pf.attn[i].ki, &mut g);
        }
    } else {
        check("fp8.s2304.hidden", &pf.hidden, &mut g);
    }
    for r in &pf.reports {
        println!("{test} chunk {}", r.to_json());
    }
    println!(
        "{test}: {compared} values compared, {} differ groups; golden worst {golden_worst:.2e} ({}); interruptions {}",
        failures.len(),
        golden_lines.join(", "),
        pf.interruptions
    );
    assert!(failures.is_empty(), "{test}: {failures:#?}");
    assert!(golden_worst <= 2e-4, "{test}: golden {golden_lines:?}");
    // One expert record read once per chunk and sublayer at most.
    for r in &pf.reports {
        assert!(
            !pf.timings_count || r.run.longest_s < 0.3,
            "{test}: a submission took {} s",
            r.run.longest_s
        );
        assert!(r.expert_padded >= r.expert_pairs);
    }
}

fn rf_positions(checkpoint: Checkpoint, kind: SublayerKind) -> Vec<usize> {
    let dir = checkpoint.dir().expect("dir");
    let ck = moe_format::MistralCheckpoint::open(&dir).expect("checkpoint");
    let desc = moe_core::desc::ModelDesc::from_params(ck.params()).expect("desc");
    desc.sublayers
        .iter()
        .filter(|s| s.kind == kind)
        .map(|s| s.position)
        .collect()
}

#[test]
fn tiny_64() {
    run_case(Checkpoint::Tiny, 64, 64);
}

#[test]
fn tiny_x32_64() {
    run_case(Checkpoint::TinyX32, 64, 64);
}

#[test]
fn tiny_512() {
    run_case(Checkpoint::Tiny, 512, 512);
}

#[test]
fn tiny_x32_512() {
    run_case(Checkpoint::TinyX32, 512, 512);
}

#[test]
fn tiny_2304() {
    run_case(Checkpoint::Tiny, 2304, 2304);
}

#[test]
fn tiny_x32_2304() {
    run_case(Checkpoint::TinyX32, 2304, 2304);
}

#[test]
fn tiny_x32_2304_in_three_chunks() {
    run_case(Checkpoint::TinyX32, 2304, 1000);
}

/// The planner cuts a chunk into short submissions and the hook runs
/// between every two of them; the result does not change.
#[test]
fn interleaving_points_change_no_bit() {
    let _one = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let test = "interleaving_points_change_no_bit";
    let tokens = tokens_of(Checkpoint::TinyX32, 512);
    let Some(whole) = prefill(Checkpoint::TinyX32, test, &tokens, 512, None, None) else {
        return;
    };
    let Some(cut) = prefill(Checkpoint::TinyX32, test, &tokens, 512, None, Some(0.004)) else {
        return;
    };
    let subs: u32 = cut.reports.iter().map(|r| r.run.submissions).sum();
    println!(
        "{test}: {} submissions without, {subs} with a budget of 4 ms; hook called {} times",
        whole.reports.iter().map(|r| r.run.submissions).sum::<u32>(),
        cut.interruptions
    );
    assert!(subs > 4, "{subs} submissions");
    assert_eq!(cut.interruptions, subs - 1);
    assert_eq!(diff(&whole.hidden, &cut.hidden), 0);
    for (name, v) in &whole.streams {
        assert_eq!(diff(v, &cut.streams[name]), 0, "{name}");
    }
    for (a, b) in whole.gdp.iter().zip(&cut.gdp) {
        assert_eq!(diff(&a.z, &b.z) + diff(&a.window, &b.window), 0);
    }
}
