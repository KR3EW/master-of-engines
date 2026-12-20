//! The trunk sublayers on a real device against the golden intermediate
//! values of both tiny checkpoints (`tests/golden/mistral5-nano/`), with the
//! tolerance of the model specification:
//! `max|x - golden| / rms(golden) <= 2e-4` for every float file.
//!
//! Every GDP mixer (pattern positions 0, 2, 5, 7) and every dense
//! feed-forward (1, 8) is fed with the golden streams of the sublayer before
//! it and must reproduce the golden read, update, streams and, for the
//! mixers, the state after 40 and after 64 tokens. The run `M-M` from the
//! embedding and the run `M-` at the end are computed as one program each.
//! Every row is also compared with the scalar twin (same bits).
//!
//! Needs a device, `glslc` and `MOE_TINY_MODEL_DIR`; `tiny-x32` is read from
//! `MOE_TINY_X32_MODEL_DIR` or derived from the tiny checkpoint with the
//! rescaling rule written out below. Without them the tests skip.

mod common;

use moe_core::ModelDesc;
use moe_core::weights::{Connection, DenseWeights, FfnWeights, GdpWeights, MixerWeights};
use moe_format::numeric::bf16;
use moe_format::{Dtype, MistralCheckpoint, SafetensorsFile, WeightFormat as Stored, WeightView};
use moe_vk::ffn::FfnParams;
use moe_vk::gdp::{GdpLayerData, GdpParams, GdpShape, PassRow, neg_exp, stream_factors};
use moe_vk::kernelgen::WeightFormat;
use moe_vk::pack::{PackedMatrix, ScaleData};
use moe_vk::trunk_ref::forward_ref;
use moe_vk::trunk_run::{
    FfnHost, GdpHost, HostSublayer, Trunk, TrunkModel, TrunkOptions, TrunkPlans,
};
use moe_vk::trunk_selftest::bits_equal;
use moe_vk::{CostModel, Gpu, Kernels, RunMode};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Relative bound of the model specification for every float golden file.
const TOLERANCE: f64 = 2e-4;

#[derive(Clone, Copy, PartialEq)]
enum Checkpoint {
    Tiny,
    TinyX32,
}

impl Checkpoint {
    fn name(self) -> &'static str {
        match self {
            Checkpoint::Tiny => "tiny",
            Checkpoint::TinyX32 => "tiny-x32",
        }
    }

    fn dir(self, test: &str) -> Option<PathBuf> {
        let tiny = std::env::var_os("MOE_TINY_MODEL_DIR").map(PathBuf::from);
        if self == Checkpoint::TinyX32
            && let Some(dir) = std::env::var_os("MOE_TINY_X32_MODEL_DIR")
        {
            return Some(PathBuf::from(dir));
        }
        let Some(tiny) = tiny else {
            eprintln!("SKIP {test}: MOE_TINY_MODEL_DIR is not set");
            return None;
        };
        match self {
            Checkpoint::Tiny => Some(tiny),
            Checkpoint::TinyX32 => {
                static DERIVED: OnceLock<PathBuf> = OnceLock::new();
                Some(DERIVED.get_or_init(|| derive_x32(&tiny)).clone())
            }
        }
    }
}

const NORM_GAIN_SUFFIXES: [&str; 4] = [
    "norm.weight",
    "norm_e.weight",
    "norm_h.weight",
    "ln_pre.weight",
];

/// The rescaling rule of the `tiny-x32` checkpoint for one tensor: norm gains
/// become `1 + w`, router biases `8 w`, other floats `32 w`, MXFP4 exponents
/// grow by 5, and the GDP decay parameters stay as they are.
fn stress_transform(name: &str, dtype: Dtype, raw: &[u8]) -> Vec<u8> {
    match dtype {
        Dtype::U8 if name.ends_with(".weight_scale") => raw
            .iter()
            .map(|e| e.checked_add(5).expect("MXFP4 exponent overflow"))
            .collect(),
        Dtype::U8 => raw.to_vec(),
        Dtype::F32 => {
            let factor = if name.ends_with("router_biases") {
                8.0
            } else {
                32.0
            };
            raw.as_chunks::<4>()
                .0
                .iter()
                .flat_map(|b| (f32::from_le_bytes(*b) * factor).to_le_bytes())
                .collect()
        }
        Dtype::Bf16 => {
            if name.ends_with("decay.A_log") || name.ends_with("decay.dt_bias") {
                return raw.to_vec();
            }
            let gain = NORM_GAIN_SUFFIXES.iter().any(|s| name.ends_with(s));
            raw.as_chunks::<2>()
                .0
                .iter()
                .flat_map(|b| {
                    let value = bf16::to_f32(u16::from_le_bytes(*b));
                    let new = if gain { 1.0 + value } else { value * 32.0 };
                    bf16::from_f32(new).to_le_bytes()
                })
                .collect()
        }
        other => panic!("unexpected dtype {other:?} for {name}"),
    }
}

/// Derives `tiny-x32` into the test temp directory (once; later runs reuse it).
fn derive_x32(tiny: &Path) -> PathBuf {
    let target = Path::new(env!("CARGO_TARGET_TMPDIR")).join("vk-tiny-x32");
    let source = tiny.join("consolidated.safetensors");
    let bytes = std::fs::read(&source).expect("read tiny checkpoint");
    let done = target.join("consolidated.safetensors");
    if std::fs::metadata(&done).is_ok_and(|m| m.len() == bytes.len() as u64)
        && target.join("params.json").exists()
    {
        return target;
    }
    let file = SafetensorsFile::open(&source).expect("open tiny checkpoint");
    let base = (file.file_len() - file.data_len()) as usize;
    let mut out = bytes.clone();
    for info in file.tensors() {
        let range = base + info.begin as usize..base + info.end as usize;
        let new = stress_transform(&info.name, info.dtype, &bytes[range.clone()]);
        assert_eq!(new.len(), range.len());
        out[range].copy_from_slice(&new);
    }
    // Write beside the target and rename, so that a test binary running at
    // the same time never sees a half-written file.
    let staging = target.with_extension(format!("{}.tmp", std::process::id()));
    std::fs::create_dir_all(&staging).expect("create staging directory");
    std::fs::write(staging.join("consolidated.safetensors"), &out).expect("write tiny-x32");
    std::fs::copy(tiny.join("params.json"), staging.join("params.json")).expect("copy params");
    if std::fs::rename(&staging, &target).is_err() && !done.exists() {
        std::fs::create_dir_all(&target).expect("create target directory");
        std::fs::copy(staging.join("params.json"), target.join("params.json")).expect("copy");
        std::fs::copy(staging.join("consolidated.safetensors"), &done).expect("copy");
    }
    target
}

fn golden(checkpoint: Checkpoint, name: &str) -> Vec<f32> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/golden/mistral5-nano")
        .join(checkpoint.name())
        .join(format!("{name}.f32"));
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn golden_tokens(checkpoint: Checkpoint, sequence: &str) -> Vec<u32> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/golden/mistral5-nano")
        .join(checkpoint.name())
        .join(format!("{sequence}.tokens.i32"));
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| i32::from_le_bytes(*b) as u32)
        .collect()
}

/// A BF16 tensor as stored: one code per element.
fn bf16_codes(view: &WeightView<'_>) -> Vec<u16> {
    assert_eq!(view.format(), Stored::Bf16, "{}", view.name());
    view.raw()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes(*b))
        .collect()
}

fn floats(view: &WeightView<'_>) -> Vec<f32> {
    view.decode_f32().expect("decode")
}

/// The stream factors of a connection, computed with the deterministic functions.
fn connection(c: &Connection<'_>, max_forget: f32) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let (read, write, keep) = stream_factors(
        &floats(&c.read_logit),
        &floats(&c.write_logit),
        &floats(&c.retention_logit),
        max_forget,
    );
    (read, write, keep, floats(&c.norm))
}

fn gdp_host(w: &GdpWeights<'_>, c: &Connection<'_>, desc: &ModelDesc) -> GdpHost {
    let shape = gdp_shape(desc);
    let d = desc.dim as u32;
    // The six input projections as one matrix, in channel order.
    let mut codes = Vec::new();
    for view in [&w.wq, &w.wk, &w.wv, &w.wo_gate, &w.w_decay, &w.w_beta] {
        codes.extend(bf16_codes(view));
    }
    let proj = PackedMatrix::pack(
        WeightFormat::BF16,
        shape.proj_rows(),
        d,
        &codes,
        &ScaleData::None,
    )
    .unwrap();
    let wo = PackedMatrix::pack(
        WeightFormat::BF16,
        d,
        shape.gate_len(),
        &bf16_codes(&w.wo),
        &ScaleData::None,
    )
    .unwrap();
    let mut taps = floats(&w.conv_q);
    taps.extend(floats(&w.conv_k));
    taps.extend(floats(&w.conv_v));
    let (read_factors, write, keep, norm_gain) = connection(c, desc.max_forget);
    GdpHost {
        proj,
        wo,
        params: GdpParams {
            read_factors,
            norm_gain,
            taps,
            neg_exp_a: neg_exp(&floats(&w.a_log)),
            dt_bias: floats(&w.dt_bias),
            out_gain: floats(&w.o_norm),
            keep,
            write,
        },
    }
}

/// A weight with a `qscale_weight` sidecar on its FP8 grid (the normative reading).
fn fp8_matrix(view: &WeightView<'_>) -> PackedMatrix {
    let fp8 = view.to_fp8().expect("FP8 grid");
    assert_eq!(fp8.block, 32);
    let shape = view.shape();
    let codes: Vec<u16> = fp8.codes.iter().map(|c| u16::from(*c)).collect();
    PackedMatrix::pack(
        WeightFormat::FP8,
        shape[0] as u32,
        shape[1] as u32,
        &codes,
        &ScaleData::E8m0(fp8.scales),
    )
    .unwrap()
}

fn ffn_host(w: &DenseWeights<'_>, c: &Connection<'_>, desc: &ModelDesc) -> FfnHost {
    let (read_factors, write, keep, norm_gain) = connection(c, desc.max_forget);
    FfnHost {
        w1: fp8_matrix(&w.w1),
        w2: fp8_matrix(&w.w2),
        params: FfnParams {
            read_factors,
            norm_gain,
            keep,
            write,
        },
    }
}

fn gdp_shape(desc: &ModelDesc) -> GdpShape {
    GdpShape {
        heads: desc.gdp.heads as u32,
        key_dim: desc.gdp.key_dim as u32,
        value_dim: desc.gdp.value_dim as u32,
        steps: desc.gdp.householder as u32,
        taps: desc.gdp.kernel as u32,
    }
}

/// The trunk sublayers of a checkpoint by pattern position.
struct Loaded {
    desc: ModelDesc,
    sublayers: Vec<(usize, HostSublayer)>,
    /// Embedding rows of the tokens asked for.
    embedding: Vec<Vec<f32>>,
}

fn load(dir: &Path, tokens: &[u32]) -> Loaded {
    let checkpoint = MistralCheckpoint::open(dir).expect("open checkpoint");
    let desc = ModelDesc::from_params(checkpoint.params()).expect("model description");
    let weights = moe_core::ModelWeights::bind(&checkpoint, &desc).expect("bind weights");
    let mut sublayers = Vec::new();
    for block in &weights.blocks {
        if let MixerWeights::Gdp(w) = &block.mixer {
            sublayers.push((
                block.mixer_position,
                HostSublayer::Gdp(gdp_host(w, &block.mixer_connection, &desc)),
            ));
        }
        if let Some((position, conn, FfnWeights::Dense(w))) = &block.ffn {
            sublayers.push((*position, HostSublayer::Dense(ffn_host(w, conn, &desc))));
        }
    }
    let embedding = tokens
        .iter()
        .map(|t| {
            let mut row = vec![0f32; desc.dim];
            weights
                .embedding
                .decode_rows_into(*t as usize, 1, &mut row)
                .expect("embedding row");
            row
        })
        .collect();
    Loaded {
        desc,
        sublayers,
        embedding,
    }
}

impl Loaded {
    fn model(&self, positions: &[usize]) -> TrunkModel {
        let sublayers = positions
            .iter()
            .map(|p| {
                self.sublayers
                    .iter()
                    .find(|(q, _)| q == p)
                    .unwrap_or_else(|| panic!("no trunk sublayer at position {p}"))
                    .1
                    .clone()
            })
            .collect();
        TrunkModel {
            d: self.desc.dim as u32,
            streams: self.desc.streams as u32,
            eps: self.desc.norm_eps,
            clamp: self.desc.act_clamp,
            gdp: Some(gdp_shape(&self.desc)),
            sublayers,
            plans: TrunkPlans::default(),
        }
    }
}

/// Largest deviations seen, per kind of quantity.
#[derive(Default)]
struct Report {
    lines: Vec<(String, f64, f64, bool)>,
}

impl Report {
    /// `max|x - golden| / rms(golden) <= TOLERANCE`.
    fn floats(&mut self, name: &str, mine: &[f32], want: &[f32]) {
        assert_eq!(mine.len(), want.len(), "{name}: length");
        let mut max_abs = 0f64;
        let mut square = 0f64;
        for (a, b) in mine.iter().zip(want) {
            let diff = (f64::from(*a) - f64::from(*b)).abs();
            max_abs = if diff.is_nan() {
                f64::NAN
            } else {
                max_abs.max(diff)
            };
            square += f64::from(*b) * f64::from(*b);
        }
        let rms = (square / want.len().max(1) as f64).sqrt();
        let scaled = if rms > 0.0 { max_abs / rms } else { max_abs };
        self.lines
            .push((name.to_string(), max_abs, scaled, scaled <= TOLERANCE));
    }

    fn worst(&self, kind: &str) -> f64 {
        self.lines
            .iter()
            .filter(|l| l.0.contains(kind))
            .map(|l| l.2)
            .fold(0.0, f64::max)
    }

    fn finish(&self, title: &str) {
        println!(
            "== {title}: {} comparisons with golden files",
            self.lines.len()
        );
        for kind in ["read", "update", "streams", "gdp_state", "gdp_conv"] {
            let n = self.lines.iter().filter(|l| l.0.contains(kind)).count();
            if n > 0 {
                println!(
                    "{kind:<10} {n:>3} files, largest deviation {:.2e} of the rms (bound {TOLERANCE:.0e})",
                    self.worst(kind)
                );
            }
        }
        let failed: Vec<_> = self.lines.iter().filter(|l| !l.3).collect();
        for l in &failed {
            println!("FAILED {}: max abs {:.3e}, scaled {:.3e}", l.0, l.1, l.2);
        }
        assert!(
            failed.is_empty(),
            "{title}: {} comparisons failed",
            failed.len()
        );
    }
}

fn chain(n: u32) -> Vec<PassRow> {
    (0..n)
        .map(|i| PassRow {
            conversation: 0,
            parent: i.checked_sub(1),
        })
        .collect()
}

/// What a run over a sequence produced, per token.
struct Run {
    read: Vec<f32>,
    update: Vec<f32>,
    streams: Vec<f32>,
    /// State after `mark` tokens and at the end.
    state_at_mark: Vec<GdpLayerData>,
    state: Vec<GdpLayerData>,
    dispatches: usize,
}

/// Feeds `inputs` (one `S * d` vector per token) through the sublayers of
/// `model` in passes of `stage` chained rows, committing after every pass.
fn run(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    model: &TrunkModel,
    inputs: &[Vec<f32>],
    stage: u32,
    mark: usize,
) -> Run {
    let mut trunk = Trunk::build(
        gpu,
        kernels,
        model,
        &TrunkOptions::new(stage),
        &CostModel::default(),
    )
    .unwrap();
    trunk.open(gpu, 0).unwrap();
    let mut out = Run {
        read: Vec::new(),
        update: Vec::new(),
        streams: Vec::new(),
        state_at_mark: Vec::new(),
        state: Vec::new(),
        dispatches: trunk.dispatches(),
    };
    let mut done = 0;
    for part in inputs.chunks(stage as usize) {
        for (i, x) in part.iter().enumerate() {
            trunk.write_streams(gpu, i as u32, x).unwrap();
        }
        let live = part.len() as u32;
        trunk.forward(gpu, &chain(live), RunMode::Batched).unwrap();
        for i in 0..live {
            out.read.extend(trunk.read_normed(gpu, i).unwrap());
            out.update.extend(trunk.read_update(gpu, i).unwrap());
            out.streams.extend(trunk.read_streams(gpu, i).unwrap());
        }
        trunk.commit(&(0..live).collect::<Vec<_>>()).unwrap();
        done += part.len();
        if done == mark {
            out.state_at_mark = trunk.rows.as_ref().unwrap().export(gpu, 0).unwrap();
        }
    }
    out.state = trunk.rows.as_ref().unwrap().export(gpu, 0).unwrap();
    trunk.free(gpu);
    out
}

/// The same run on the scalar twin.
fn run_twin(model: &TrunkModel, inputs: &[Vec<f32>]) -> (Vec<f32>, Vec<GdpLayerData>) {
    let mut state = model.zero_state();
    let mut streams = Vec::new();
    for x in inputs {
        let mut s = x.clone();
        forward_ref(model, &mut s, &mut state);
        streams.extend(s);
    }
    (streams, state)
}

fn split_rows(all: &[f32], width: usize) -> Vec<Vec<f32>> {
    all.chunks_exact(width).map(|c| c.to_vec()).collect()
}

fn check_checkpoint(checkpoint: Checkpoint, test: &str) {
    let Some(dir) = checkpoint.dir(test) else {
        return;
    };
    let Some((mut gpu, mut kernels)) = common::gpu(test) else {
        return;
    };
    let tokens = golden_tokens(checkpoint, "s64");
    let tokens3 = golden_tokens(checkpoint, "s3");
    let loaded = load(&dir, &[tokens.clone(), tokens3].concat());
    let desc = &loaded.desc;
    let (d, s) = (desc.dim, desc.streams);
    let width = s * d;
    let g = |name: &str| golden(checkpoint, name);
    let mut report = Report::default();
    let emb = g("fp8.s64.embedding");
    for (i, row) in loaded.embedding[..64].iter().enumerate() {
        assert!(
            bits_equal(row, &emb[i * d..(i + 1) * d]),
            "embedding row {i}"
        );
    }
    let embedded: Vec<Vec<f32>> = loaded.embedding[..64].iter().map(|r| r.repeat(s)).collect();

    // Every trunk sublayer on its own, fed with the golden streams before it.
    for (p, sub) in &loaded.sublayers {
        let p = *p;
        let inputs = if p == 0 {
            embedded.clone()
        } else {
            split_rows(&g(&format!("fp8.s64.streams.{}", p - 1)), width)
        };
        let model = loaded.model(&[p]);
        let is_gdp = matches!(sub, HostSublayer::Gdp(_));
        let (twin_streams, twin_state) = run_twin(&model, &inputs);
        let mut first: Option<Run> = None;
        for stage in [1u32, 2, 4, 8] {
            let r = run(&mut gpu, &mut kernels, &model, &inputs, stage, 40);
            assert_eq!(r.dispatches, if is_gdp { 4 } else { 3 });
            match &first {
                None => {
                    report.floats(
                        &format!("read.{p}"),
                        &r.read,
                        &g(&format!("fp8.s64.read.{p}")),
                    );
                    report.floats(
                        &format!("update.{p}"),
                        &r.update,
                        &g(&format!("fp8.s64.update.{p}")),
                    );
                    report.floats(
                        &format!("streams.{p}"),
                        &r.streams,
                        &g(&format!("fp8.s64.streams.{p}")),
                    );
                    if is_gdp {
                        for (tag, state) in [("at40.", &r.state_at_mark), ("", &r.state)] {
                            report.floats(
                                &format!("{tag}gdp_state.{p}"),
                                &state[0].z,
                                &g(&format!("fp8.s64.{tag}gdp_state.{p}")),
                            );
                            report.floats(
                                &format!("{tag}gdp_conv.{p}"),
                                &state[0].window,
                                &g(&format!("fp8.s64.{tag}gdp_conv.{p}")),
                            );
                        }
                    }
                    // The scalar twin gives the same bits.
                    assert!(
                        bits_equal(&r.streams, &twin_streams),
                        "position {p}: twin streams"
                    );
                    for (a, b) in r.state.iter().zip(&twin_state) {
                        assert!(bits_equal(&a.z, &b.z), "position {p}: twin state");
                        assert!(
                            bits_equal(&a.window, &b.window),
                            "position {p}: twin window"
                        );
                    }
                    first = Some(r);
                }
                Some(one) => {
                    // Chains of 2, 4 and 8 rows per pass: the same bits as
                    // one row per pass.
                    assert!(
                        bits_equal(&r.read, &one.read),
                        "position {p}, stage {stage}: read"
                    );
                    assert!(
                        bits_equal(&r.update, &one.update),
                        "position {p}, stage {stage}"
                    );
                    assert!(
                        bits_equal(&r.streams, &one.streams),
                        "position {p}, stage {stage}"
                    );
                    for (a, b) in r.state.iter().zip(&one.state) {
                        assert!(bits_equal(&a.z, &b.z), "position {p}, stage {stage}: state");
                        assert!(
                            bits_equal(&a.window, &b.window),
                            "position {p}, stage {stage}"
                        );
                    }
                    for (a, b) in r.state_at_mark.iter().zip(&one.state_at_mark) {
                        assert!(bits_equal(&a.z, &b.z), "position {p}, stage {stage}: at 40");
                    }
                }
            }
        }
    }

    // The first three sublayers `M-M` as one program, from the embedding.
    let model = loaded.model(&[0, 1, 2]);
    let r = run(&mut gpu, &mut kernels, &model, &embedded, 8, 40);
    assert_eq!(r.dispatches, 11);
    report.floats("run 0-2: read.2", &r.read, &g("fp8.s64.read.2"));
    report.floats("run 0-2: update.2", &r.update, &g("fp8.s64.update.2"));
    report.floats("run 0-2: streams.2", &r.streams, &g("fp8.s64.streams.2"));
    for (layer, p) in [(0usize, 0usize), (1, 2)] {
        report.floats(
            &format!("run 0-2: gdp_state.{p}"),
            &r.state[layer].z,
            &g(&format!("fp8.s64.gdp_state.{p}")),
        );
        report.floats(
            &format!("run 0-2: gdp_conv.{p}"),
            &r.state[layer].window,
            &g(&format!("fp8.s64.gdp_conv.{p}")),
        );
        report.floats(
            &format!("run 0-2: at40.gdp_state.{p}"),
            &r.state_at_mark[layer].z,
            &g(&format!("fp8.s64.at40.gdp_state.{p}")),
        );
    }
    let (twin_streams, _) = run_twin(&model, &embedded);
    assert!(
        bits_equal(&r.streams, &twin_streams),
        "run 0-2: twin streams"
    );

    // The last two sublayers `M-` as one program, from the golden streams before them.
    let model = loaded.model(&[7, 8]);
    let inputs = split_rows(&g("fp8.s64.streams.6"), width);
    let r = run(&mut gpu, &mut kernels, &model, &inputs, 4, 40);
    assert_eq!(r.dispatches, 7);
    report.floats("run 7-8: read.8", &r.read, &g("fp8.s64.read.8"));
    report.floats("run 7-8: update.8", &r.update, &g("fp8.s64.update.8"));
    report.floats("run 7-8: streams.8", &r.streams, &g("fp8.s64.streams.8"));
    report.floats(
        "run 7-8: gdp_state.7",
        &r.state[0].z,
        &g("fp8.s64.gdp_state.7"),
    );

    // The short sequence: three tokens through the first mixer, in one pass.
    let model = loaded.model(&[0]);
    let inputs: Vec<Vec<f32>> = loaded.embedding[64..].iter().map(|r| r.repeat(s)).collect();
    let r = run(&mut gpu, &mut kernels, &model, &inputs, 4, 0);
    report.floats(
        "s3: gdp_conv.0",
        &r.state[0].window,
        &g("fp8.s3.gdp_conv.0"),
    );

    report.finish(&format!(
        "{} on {}",
        checkpoint.name(),
        gpu.caps().device_name
    ));
}

#[test]
fn tiny_sublayers_match_the_golden_values() {
    check_checkpoint(Checkpoint::Tiny, "tiny_sublayers_match_the_golden_values");
}

#[test]
fn tiny_x32_sublayers_match_the_golden_values() {
    check_checkpoint(
        Checkpoint::TinyX32,
        "tiny_x32_sublayers_match_the_golden_values",
    );
}
