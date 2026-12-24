//! The image encoder on a device: every kernel against its twin, bit for bit, and the whole
//! encoder against the golden values and the scalar reference.

mod backend_support;
mod common;

use std::path::{Path, PathBuf};

use backend_support::Checkpoint;
use common::{SMALL_SHAPES_MIN_BUFFER_BYTES, gpu, gpu_with};
use moe_format::MistralCheckpoint;
use moe_image::testing::picture;
use moe_image::{Geometry, Limits, Rgb8, decode, preprocess};
use moe_ref::VisionTower;
use moe_twin::mathfn::same_bits;
use moe_twin::pvariant::fp16;
use moe_twin::vision as twin;
use moe_vk::device::{PC_WORDS, PipelineId, RunMode};
use moe_vk::prefill::f16;
use moe_vk::seq::{Program, Stage, Work};
use moe_vk::vision::kern::{Operands, VisionKey, queries};
use moe_vk::vision::{Extra, Form, VisionEncoder, VisionOptions, planned};
use moe_vk::{BufferId, DeviceConfig, Gpu, Kernels};

const EPS: f32 = 1e-5;

fn random_vec(seed: u64, len: usize, amp: f32) -> Vec<f32> {
    common::random_vec(len, amp, seed)
}

/// Runs one kernel over `units` with the words of bindings 1 to 5; returns bindings 4 and 5.
fn run(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    key: VisionKey,
    inputs: [&[u32]; 5],
    pc: &[(usize, u32)],
    units: u32,
    live: u32,
) -> [Vec<u32>; 2] {
    let spirv = kernels.compiler.spirv(&key.glsl().unwrap()).unwrap();
    let pipeline = gpu.pipeline(&key.id(), &spirv).unwrap();
    run_pipeline(gpu, &key.id(), pipeline, inputs, pc, units, live)
}

fn run_pipeline(
    gpu: &mut Gpu,
    label: &str,
    pipeline: PipelineId,
    inputs: [&[u32]; 5],
    pc: &[(usize, u32)],
    units: u32,
    live: u32,
) -> [Vec<u32>; 2] {
    let buffers: [BufferId; 5] = inputs.map(|words| {
        let b = gpu.create_buffer(words.len().max(1) as u64 * 4).unwrap();
        gpu.write_u32(b, 0, words).unwrap();
        b
    });
    let mut words = [0u32; PC_WORDS];
    for (i, v) in pc {
        words[*i] = *v;
    }
    let stage = Stage::Work(Work {
        label: label.to_owned(),
        pipeline,
        buffers,
        pc: words,
        x_groups: 1,
        max_units: units,
        seconds_per_unit: 1e-4,
        weight_bytes_per_unit: 0,
        barrier_before: true,
        count_source: 0,
    });
    let program = Program::build(gpu, &[stage], 0.0).unwrap();
    program.run(gpu, &[units], live, RunMode::Measured).unwrap();
    program.free(gpu);
    let out = [3, 4].map(|i: usize| gpu.read_u32(buffers[i], 0, inputs[i].len()).unwrap());
    buffers.into_iter().for_each(|b| gpu.destroy_buffer(b));
    out
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|v| v.to_bits()).collect()
}

fn same(name: &str, got: &[u32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{name}");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let g = f32::from_bits(*g);
        assert!(same_bits(g, *w), "{name} at {i}: {g:e}, twin {w:e}");
    }
}

/// The FP16 values of packed words.
fn halves(words: &[u32]) -> Vec<u32> {
    let value = |h: u32| {
        let (e, m) = ((h >> 10) & 31, h & 1023);
        let v = if e == 0 {
            m as f32 / 16_777_216.0
        } else {
            f32::from_bits(((e + 112) << 23) | (m << 13))
        };
        (if h & 0x8000 != 0 { -v } else { v }).to_bits()
    };
    words
        .iter()
        .flat_map(|w| [value(w & 0xffff), value(w >> 16)])
        .collect()
}

fn packed(v: &[f32]) -> Vec<u32> {
    let half = |v: f32| {
        let a = fp16(v).abs();
        let m = if a >= 2f32.powi(-14) {
            (a.to_bits() >> 13) - 0x1_c000
        } else {
            (a * 16_777_216.0) as u32
        };
        m | ((v.to_bits() >> 16) & 0x8000)
    };
    v.as_chunks::<2>()
        .0
        .iter()
        .map(|[a, b]| half(*a) | (half(*b) << 16))
        .collect()
}

#[test]
fn row_kernels_equal_their_twins() {
    let Some((mut gpu, mut kernels)) = gpu("row_kernels_equal_their_twins") else {
        return;
    };
    // Widths of the tiny and of a larger encoder, one not a multiple of the lanes.
    for d in [32usize, 300, 2048] {
        let n = 3;
        let list: Vec<u32> = (0..d as u32).step_by(3).take(8).collect();
        let wide = d + list.len();
        let x = random_vec(1, n * d, 40.0);
        let gain = random_vec(2, d, 3.0);
        let params: Vec<u32> = bits(&gain)
            .into_iter()
            .chain(list.iter().copied())
            .collect();
        let out = vec![0u32; n * d];
        let half_out = vec![0u32; n * wide / 2];
        let extra = list.len() as u32;
        let dw = d as u32;

        let normed: Vec<Vec<f32>> = x
            .chunks_exact(d)
            .map(|h| twin::norm(h, &gain, EPS))
            .collect();
        let key = |half| VisionKey::Norm {
            d: dw,
            extra: if half { extra } else { 0 },
            eps_bits: EPS.to_bits(),
            half,
        };
        let pc = [(2, dw), (4, dw), (6, dw)];
        let [got, _] = run(
            &mut gpu,
            &mut kernels,
            key(false),
            [&params, &bits(&x), &[0], &out, &[0]],
            &pc,
            3,
            3,
        );
        same("norm", &got, &normed.concat());
        let pc = [(2, dw), (4, dw), (6, wide as u32 / 2)];
        let [got, _] = run(
            &mut gpu,
            &mut kernels,
            key(true),
            [&params, &bits(&x), &[0], &half_out, &[0]],
            &pc,
            3,
            3,
        );
        let want: Vec<f32> = normed.iter().flat_map(|r| twin::widen(r, &list)).collect();
        same("norm to FP16", &halves(&got), &want);

        for size in [1e-3, 200.0] {
            let (a, b) = (random_vec(3, n * d, size), random_vec(4, n * d, size));
            // Both inputs in one buffer, row by row.
            let both: Vec<f32> = a
                .chunks_exact(d)
                .zip(b.chunks_exact(d))
                .flat_map(|(a, b)| [a, b].concat())
                .collect();
            let pc = [(2, 2 * dw), (3, dw), (4, dw), (6, wide as u32 / 2), (7, 0)];
            let key = VisionKey::Gate { d: dw, extra };
            let [got, scales] = run(
                &mut gpu,
                &mut kernels,
                key,
                [&params, &bits(&both), &[0], &half_out, &[0; 3]],
                &pc,
                3,
                3,
            );
            let rows: Vec<(Vec<f32>, f32)> = a
                .chunks_exact(d)
                .zip(b.chunks_exact(d))
                .map(|(a, b)| twin::gate(a, b))
                .collect();
            let want: Vec<f32> = rows
                .iter()
                .flat_map(|(r, _)| twin::widen(r, &list))
                .collect();
            same("gate", &halves(&got), &want);
            same(
                "gate scale",
                &scales,
                &rows.iter().map(|r| r.1).collect::<Vec<_>>(),
            );

            let mut h = x.clone();
            for (h, (y, (_, s))) in h.chunks_exact_mut(d).zip(a.chunks_exact(d).zip(&rows)) {
                twin::add(h, y, *s);
            }
            let key = VisionKey::Add { d: dw };
            let pc = [(2, dw), (6, dw)];
            let [got, _] = run(
                &mut gpu,
                &mut kernels,
                key,
                [&[0], &bits(&a), &scales, &bits(&x), &[0]],
                &pc,
                3,
                3,
            );
            same("add", &got, &h);
        }

        // Rows far below and far above what FP16 holds, which still need a scale themselves.
        let key = |gelu| VisionKey::Pack {
            d: dw,
            extra,
            merge: false,
            gelu,
        };
        for (gelu, size) in [(true, 0.125), (false, 1e-7), (false, 1e4)] {
            let up = [0.5, 1.0, 4.0];
            let small: Vec<f32> = x.iter().map(|v| v * size).collect();
            let pc = [(2, dw), (4, dw), (6, wide as u32 / 2), (7, 3), (8, 1)];
            let scales: Vec<u32> = bits(&up).into_iter().chain([0; 3]).collect();
            let [got, scales] = run(
                &mut gpu,
                &mut kernels,
                key(gelu),
                [&params, &bits(&small), &[0], &half_out, &scales],
                &pc,
                3,
                3,
            );
            let rows: Vec<(Vec<f32>, f32)> = small
                .chunks_exact(d)
                .zip(up)
                .map(|(r, up)| {
                    let row = r.iter().map(|v| v * up);
                    twin::level(row.map(|v| if gelu { twin::gelu(v) } else { v }).collect())
                })
                .collect();
            let want: Vec<f32> = rows
                .iter()
                .flat_map(|(r, _)| twin::widen(r, &list))
                .collect();
            same("pack", &halves(&got), &want);
            let ups: Vec<f32> = rows.iter().map(|r| r.1).collect();
            same("pack scale", &scales[3..], &ups);
        }
    }
}

#[test]
fn merging_takes_squares_of_patches() {
    let Some((mut gpu, mut kernels)) = gpu("merging_takes_squares_of_patches") else {
        return;
    };
    // 4 x 6 patches of 32 values: 2 x 3 tokens.
    let (d, cols, rows) = (32usize, 6usize, 4usize);
    let x: Vec<f32> = (0..d * cols * rows).map(|v| v as f32).collect();
    let key = VisionKey::Pack {
        d: 32,
        extra: 0,
        merge: true,
        gelu: false,
    };
    let out = vec![0u32; 6 * 64];
    let pc = [(2, 32), (3, 6), (6, 64)];
    let [got, scales] = run(
        &mut gpu,
        &mut kernels,
        key,
        [&[0], &bits(&x), &[0], &out, &[0; 6]],
        &pc,
        6,
        6,
    );
    let mut want = Vec::new();
    let mut ups = Vec::new();
    for y in (0..rows).step_by(2) {
        for c in (0..cols).step_by(2) {
            let four = [(0, 0), (0, 1), (1, 0), (1, 1)];
            let patch = |(i, j)| x[((y + i) * cols + c + j) * d..][..d].to_vec();
            let (row, up) = twin::level(four.into_iter().flat_map(patch).collect());
            want.extend(twin::widen(&row, &[]));
            ups.push(up);
        }
    }
    same("merge", &halves(&got), &want);
    same("merge scale", &scales, &ups);
}

/// Queries, keys and values of `n` patches from the products to the attention's output, with
/// the dimensions of every head in another order.
#[test]
fn attention_equals_its_twin() {
    let Some((mut gpu, mut kernels)) = gpu("attention_equals_its_twin") else {
        return;
    };
    let (heads, dh) = (2usize, 32usize);
    let d = heads * dh;
    let some = Operands::Halves {
        scores: 8,
        values: 16,
    };
    let forms = [
        Operands::F32,
        Operands::ROUNDED,
        Operands::SCORES,
        Operands::FULL,
        some,
    ];
    // One order for queries and keys, one for values, another one in every head.
    let order = |which: usize| -> Vec<u32> {
        let of_head = |h: usize| (0..dh).map(move |i| ((i * (5 + 2 * h) + 3 + which) % dh) as u32);
        (0..heads).flat_map(of_head).collect()
    };
    let orders = [order(0), order(1)];
    for (rows, cols) in [(1usize, 3usize), (8, 8), (10, 30)] {
        let n = rows * cols;
        let t = random_vec(7, n * 3 * d, 4.0);
        let quarter = dh / 4;
        let table = |count: usize, odd: usize| -> Vec<[f32; 2]> {
            let angle = |p: usize, u: usize| p as f32 * 0.3f32.powi((2 * u + odd) as i32);
            let row = |p| (0..quarter).map(move |u| [angle(p, u).cos(), angle(p, u).sin()]);
            (0..count).flat_map(row).collect()
        };
        let (of_rows, of_cols) = (table(rows, 0), table(cols, 1));
        let mut params = bits(&[of_rows.as_flattened(), of_cols.as_flattened()].concat());
        let at = params.len() as u32;
        params.extend(orders.concat());
        let at = [at, at + d as u32];
        // Region 0 queries, 1 keys, 2 values; one head, patch by patch, in its order.
        let head_of = |region: usize, h: usize| -> Vec<f32> {
            let one = |p: usize| {
                let mut row = t[p * 3 * d + region * d + h * dh..][..dh].to_vec();
                if region < 2 {
                    let y = &of_rows[p / cols * quarter..][..quarter];
                    let x = &of_cols[p % cols * quarter..][..quarter];
                    twin::turn(&mut row, &[y, x].concat());
                }
                let order = &orders[usize::from(region == 2)][h * dh..][..dh];
                order
                    .iter()
                    .map(move |&i| row[i as usize])
                    .collect::<Vec<f32>>()
            };
            (0..n).flat_map(one).collect()
        };
        for operands in forms {
            let (kw, vw) = operands.words(dh as u32);
            let (kw, vw) = (kw as usize, vw as usize);
            let (scores, values) = operands.split(dh as u32);
            let (scores, values) = (scores as usize, values as usize);
            let plain = operands == Operands::F32;
            let pc = [
                (2, 3 * d as u32),
                (3, d as u32),
                (4, 2 * d as u32),
                (8, 0),
                (9, (rows * quarter * 2) as u32),
                (10, cols as u32),
                (11, n as u32),
                (12, at[0]),
                (13, at[1]),
            ];
            let key = VisionKey::Heads {
                heads: heads as u32,
                head: dh as u32,
                operands,
            };
            let space = vec![0u32; (heads * n + 64) * (2 * kw + vw)];
            let inputs: [&[u32]; 5] = [&params, &bits(&t), &[0], &space, &[0]];
            let units = n as u32;
            let [att, _] = run(&mut gpu, &mut kernels, key, inputs, &pc, units, units);

            // Every row as (low part?, dimensions) one after the other.
            let split = |rows: &[f32], parts: &[(bool, usize)]| -> Vec<f32> {
                let one = |r: &[f32]| {
                    let part = |&(low, len): &(bool, usize)| {
                        let of = r[..len].iter();
                        of.map(|v| {
                            let (h, l) = twin::split(*v);
                            if plain {
                                *v
                            } else if low {
                                l
                            } else {
                                h
                            }
                        })
                        .collect::<Vec<f32>>()
                    };
                    parts.iter().flat_map(part).collect::<Vec<f32>>()
                };
                rows.chunks_exact(dh).flat_map(one).collect()
            };
            let mut want = vec![0f32; n * d];
            let mut stored = [Vec::new(), Vec::new(), Vec::new()];
            for h in 0..heads {
                let (q, k, v) = (head_of(0, h), head_of(1, h), head_of(2, h));
                let q = split(&q, &[(false, dh), (true, scores), (false, scores)]);
                let k = split(&k, &[(false, dh), (false, scores), (true, scores)]);
                let high = split(&v, &[(false, dh)]);
                let low = split(&v, &[(true, values)]);
                let w = q.len() / n;
                for p in 0..n {
                    let o = twin::attend(&q[p * w..][..w], &k, &high, &low, dh, !plain);
                    for (o, to) in o.iter().zip(&orders[1][h * dh..][..dh]) {
                        want[p * d + h * dh + *to as usize] = *o;
                    }
                }
                let v = split(&v, &[(false, dh), (true, values)]);
                for (all, one) in stored.iter_mut().zip([q, k, v]) {
                    all.extend(one);
                }
            }
            let stored = stored.concat();
            let got = if plain { att.clone() } else { halves(&att) };
            same("heads", &got[..stored.len()], &stored);

            let per_head = n.div_ceil(queries(false) as usize);
            let key = VisionKey::Attend {
                head: dh as u32,
                operands,
                lanes: 0,
            };
            let pc = [
                (3, (heads * n * kw) as u32),
                (4, (2 * heads * n * kw) as u32),
                (6, d as u32),
                (8, at[1]),
                (11, n as u32),
                (12, per_head as u32),
            ];
            let out = vec![0u32; n * d];
            let units = (heads * per_head) as u32;
            let inputs: [&[u32]; 5] = [&params, &att, &[0], &out, &[0]];
            let [got, _] = run(&mut gpu, &mut kernels, key, inputs, &pc, units, n as u32);
            same("attention", &got, &want);
        }
    }
}

#[test]
fn the_plain_product_equals_its_twin() {
    let Some((mut gpu, mut kernels)) = gpu("the_plain_product_equals_its_twin") else {
        return;
    };
    let (rows, cols, n) = (70usize, 128usize, 5usize);
    let half = |seed, len| -> Vec<f32> {
        random_vec(seed, len, 9.0)
            .iter()
            .map(|v| fp16(*v))
            .collect()
    };
    // The input runs over the matrix twice: high parts, then low parts.
    for stored in [cols, cols / 2] {
        let (w, x) = (half(11, rows * stored), half(12, n * cols));
        let pc = [(1, rows as u32), (7, cols as u32 / 2), (6, rows as u32)];
        let key = VisionKey::Product {
            cols: cols as u32,
            stored: stored as u32,
        };
        let out = vec![0; n * rows];
        let inputs: [&[u32]; 5] = [&packed(&w), &packed(&x), &[0], &out, &[0]];
        let [got, _] = run(&mut gpu, &mut kernels, key, inputs, &pc, n as u32, n as u32);
        let mut want = Vec::new();
        for x in x.chunks_exact(cols) {
            for w in w.chunks_exact(stored) {
                want.push(twin::dot4(&w.repeat(cols / stored), x));
            }
        }
        same("product", &got, &want);
    }
}

/// `MOE_VISION_GOLDEN_DIR`: where the golden values lie if the test runs away from its source.
fn golden(name: &str) -> Vec<f32> {
    let dir = std::env::var_os("MOE_VISION_GOLDEN_DIR").map_or_else(
        || Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/golden/mistral5-nano/vision"),
        PathBuf::from,
    );
    let file = dir.join(format!("{name}.f32"));
    let bytes = std::fs::read(file).unwrap_or_else(|e| panic!("{name}: {e}"));
    let words = bytes.as_chunks::<4>().0;
    words.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

/// How far a stage may be from the scalar reference, over the RMS of the stage: the largest
/// deviation, and the RMS of all.
#[derive(Clone, Copy)]
struct Limit {
    most: f64,
    rms: f64,
}

/// The scalar reference is 32-bit arithmetic as well. Against 64-bit arithmetic its own largest
/// deviation grows with the picture: 2e-5 on the tiny models and 1e-4 on the wide one at 300 x
/// 200, where the kernels are at 3e-5 and 2e-4. The limits of single values leave room for both
/// errors; the RMS and, at 84 x 56, the golden values (2e-5) are what is strict.
const NEAR: Limit = Limit {
    most: 5e-5,
    rms: 5e-6,
};
/// The wide model has a column eleven times as large as the others, and its scores are large.
const NEAR_WIDE: Limit = Limit {
    most: 4e-4,
    rms: 1e-5,
};
/// Attention with operands rounded once, which is what these forms are about.
const ROUGH: Limit = Limit {
    most: 1e-1,
    rms: 5e-3,
};

/// Largest deviation over the RMS of the expected values.
fn deviation(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let square: f64 = want.iter().map(|v| f64::from(*v).powi(2)).sum();
    let pairs = got.iter().zip(want);
    let most = pairs
        .map(|(a, b)| f64::from((a - b).abs()))
        .fold(0.0, f64::max);
    most / (square / want.len() as f64).sqrt()
}

/// An encoder with heads of 128 like the real one, which the tiny model does not have, over the
/// parameters of the tiny model. Random weights of the size that keeps rows near 1.
fn wide_model(tiny: &Path) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("moe-vision-wide-{}", std::process::id()));
    if dir.join("consolidated.safetensors").exists() {
        return dir;
    }
    std::fs::create_dir_all(&dir).unwrap();
    let text = std::fs::read(tiny.join("params.json")).unwrap();
    let mut params: serde_json::Value = serde_json::from_slice(&text).unwrap();
    let out = params["dim"].as_u64().unwrap() as usize;
    let (d, inner, layers) = (256usize, 768usize, 3usize);
    let v = &mut params["vision_encoder"];
    v["hidden_size"] = d.into();
    v["intermediate_size"] = inner.into();
    v["num_hidden_layers"] = layers.into();
    v["num_attention_heads"] = 2.into();
    std::fs::write(dir.join("params.json"), params.to_string()).unwrap();
    let mut tensors: Vec<(String, Vec<usize>)> = vec![
        (
            "vision_encoder.patch_conv.weight".into(),
            vec![d, 3, 14, 14],
        ),
        ("vision_encoder.ln_pre.weight".into(), vec![d]),
        ("pre_mm_projector_norm.weight".into(), vec![d]),
        ("patch_merger.merging_layer.weight".into(), vec![d, 4 * d]),
        ("vision_language_adapter.w_in.weight".into(), vec![out, d]),
        (
            "vision_language_adapter.w_out.weight".into(),
            vec![out, out],
        ),
    ];
    for l in 0..layers {
        let of = |name: &str| format!("vision_encoder.transformer.layers.{l}.{name}.weight");
        for name in ["wq", "wk", "wv", "wo"] {
            tensors.push((of(&format!("attention.{name}")), vec![d, d]));
        }
        tensors.push((of("feed_forward.w1"), vec![inner, d]));
        tensors.push((of("feed_forward.w3"), vec![inner, d]));
        tensors.push((of("feed_forward.w2"), vec![d, inner]));
        tensors.push((of("attention_norm"), vec![d]));
        tensors.push((of("ffn_norm"), vec![d]));
    }
    let mut header = serde_json::Map::new();
    let mut data: Vec<u8> = Vec::new();
    for (i, (name, shape)) in tensors.into_iter().enumerate() {
        let len: usize = shape.iter().product();
        let start = data.len();
        let values = if shape.len() == 1 {
            // Gains around 1, some far away as in the real encoder.
            let mut g = random_vec(900 + i as u64, len, 0.5);
            g.iter_mut().for_each(|v| *v += 1.0);
            g[7] = 11.0;
            g
        } else {
            random_vec(900 + i as u64, len, (3.0 / (len / shape[0]) as f32).sqrt())
        };
        for v in values {
            // Rounded to bfloat16, as in the checkpoint.
            let half = ((v.to_bits() + 0x7fff + (v.to_bits() >> 16 & 1)) >> 16) as u16;
            data.extend(half.to_le_bytes());
        }
        let offsets = serde_json::json!([start, data.len()]);
        let entry = serde_json::json!({"dtype": "BF16", "shape": shape, "data_offsets": offsets});
        header.insert(name, entry);
    }
    let mut head = serde_json::Value::Object(header).to_string().into_bytes();
    head.resize(head.len().next_multiple_of(8), b' ');
    let mut file = (head.len() as u64).to_le_bytes().to_vec();
    file.extend(head);
    file.extend(data);
    std::fs::write(dir.join("consolidated.safetensors"), file).unwrap();
    dir
}

/// The models of the tests: one with wide heads, the published tiny one, and that one rescaled
/// so that attention is far from uniform.
fn models() -> Vec<(String, MistralCheckpoint)> {
    let (Some(tiny), Some(x32)) = (Checkpoint::Tiny.dir(), Checkpoint::TinyX32.dir()) else {
        return Vec::new();
    };
    let dirs = [
        ("wide", wide_model(&tiny)),
        ("tiny", tiny),
        ("tiny-x32", x32),
    ];
    let open =
        |(name, dir): (&str, PathBuf)| (name.to_owned(), MistralCheckpoint::open(dir).unwrap());
    dirs.into_iter().map(open).collect()
}

/// Lanes to make the matrix kernels for: 32 where the device has them, else what it has (a
/// software device). An error if it lacks the instruction or the shape.
fn lanes(gpu: &Gpu) -> Result<u32, moe_vk::Error> {
    let own = gpu.caps().subgroup_size;
    let wide = matches!(gpu.subgroup_size_range(), Some((lo, hi)) if lo <= 32 && 32 <= hi);
    let lanes = if wide { 32 } else { own };
    gpu.check_matrix_instruction(lanes)?;
    Ok(lanes)
}

/// Encodes a picture and compares every stage with the scalar reference. Prints the deviation
/// of each; the answer lists the stages beyond `limit`. `MOE_VISION_TRACE_DIR`: writes all values
/// of every stage there.
fn check(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    encoder: &mut VisionEncoder,
    checkpoint: &MistralCheckpoint,
    picture: &Rgb8,
    (name, limit): (&str, Limit),
) -> (Vec<f32>, Vec<String>) {
    let geometry = Geometry {
        patch: 14,
        merge: 2,
        max_side: 1540,
    };
    let (width, height) = (picture.width(), picture.height());
    let p = preprocess(picture, geometry).unwrap();
    let (w, h) = (p.width as usize, p.height as usize);
    let mut stages = std::collections::BTreeMap::new();
    let tower = VisionTower::new(checkpoint).unwrap();
    tower
        .encode_traced(&p.data, w, h, &mut |stage, values| {
            stages.insert(stage.to_owned(), values.to_vec());
        })
        .unwrap();
    let mut wrong = Vec::new();
    let mut out = Vec::new();
    let mut e = encoder.begin(gpu, &p.data, w, h).unwrap();
    while !e.done(encoder) {
        e.step(gpu, kernels, encoder).unwrap();
        let Some((stage, got)) = encoder.stage(gpu, &e).unwrap() else {
            continue;
        };
        let want = &stages[&stage];
        let off = deviation(&got, want);
        let part = |square: fn(f64, f64) -> f64| -> f64 {
            let pairs = got.iter().zip(want);
            pairs
                .map(|(a, b)| square(f64::from(*a), f64::from(*b)))
                .sum()
        };
        let mean = (part(|a, b| (a - b).powi(2)) / part(|_, b| b * b)).sqrt();
        println!("  {name} {width}x{height} {stage}: {off:.1e} (rms {mean:.1e})");
        if !(off <= limit.most && mean <= limit.rms) {
            wrong.push(format!(
                "{name} {width}x{height} {stage}: {off:.1e} (rms {mean:.1e})"
            ));
        }
        if let Some(dir) = std::env::var_os("MOE_VISION_TRACE_DIR").map(PathBuf::from) {
            let file = format!("{name}.{width}x{height}.{stage}").replace([' ', '/'], "_");
            for (what, values) in [("got", &got), ("want", want)] {
                let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                std::fs::write(dir.join(format!("{file}.{what}.f32")), bytes).unwrap();
            }
        }
        out = got;
    }
    (out, wrong)
}

fn limit(model: &str, attention: Operands) -> Limit {
    match attention {
        Operands::F32 | Operands::FULL if model == "wide" => NEAR_WIDE,
        Operands::F32 | Operands::FULL => NEAR,
        _ => ROUGH,
    }
}

#[test]
fn every_stage_matches_the_reference() {
    let Some((mut gpu, mut kernels)) = gpu("every_stage_matches_the_reference") else {
        return;
    };
    let mut wrong = Vec::new();
    for (model, checkpoint) in &models() {
        for (form, attention) in [
            ("f32", Operands::F32),
            ("full", Operands::FULL),
            ("scores", Operands::SCORES),
            ("rounded", Operands::ROUNDED),
        ] {
            let options = VisionOptions {
                matrix: false,
                extra: Extra::All,
                attention: vec![attention],
                rows_per_step: 128,
                ..VisionOptions::default()
            };
            let mut encoder =
                VisionEncoder::load(&mut gpu, &mut kernels, checkpoint, options).unwrap();
            let name = format!("{model} {form}");
            // A small picture after a larger one: the buffers stay, their old content must not
            // show.
            let mut sizes = vec![(30, 200), (84, 56), (30, 200)];
            if model == "wide" && form == "full" {
                // 352 patches: three steps of the feed-forward, which takes 128 rows at a time here.
                sizes.push((300, 200));
            }
            let mut seen = Vec::new();
            for size in sizes {
                let with = (&*name, limit(model, attention));
                let (out, bad) = check(
                    &mut gpu,
                    &mut kernels,
                    &mut encoder,
                    checkpoint,
                    &picture(size.0, size.1),
                    with,
                );
                wrong.extend(bad);
                seen.push(out);
            }
            assert_eq!(seen[0], seen[2], "{name}: the same picture, other bits");
            encoder.free(&mut gpu);
        }
    }
    assert!(
        wrong.is_empty(),
        "first wrong stage: {}\n{wrong:#?}",
        wrong[0]
    );
}

/// The same against the published implementation of the model (golden values), which the scalar
/// reference has no part in.
#[test]
fn the_encoder_matches_the_golden_values() {
    let Some((mut gpu, mut kernels)) = gpu("the_encoder_matches_the_golden_values") else {
        return;
    };
    let geometry = Geometry {
        patch: 14,
        merge: 2,
        max_side: 1540,
    };
    let p = preprocess(&picture(84, 56), geometry).unwrap();
    let mut wrong = Vec::new();
    for (model, checkpoint) in models().iter().filter(|(model, _)| model != "wide") {
        for attention in [Operands::F32, Operands::FULL] {
            let options = VisionOptions {
                matrix: false,
                attention: vec![attention],
                ..VisionOptions::default()
            };
            let mut encoder =
                VisionEncoder::load(&mut gpu, &mut kernels, checkpoint, options).unwrap();
            let mut e = encoder.begin(&mut gpu, &p.data, 84, 56).unwrap();
            while !e.done(&encoder) {
                e.step(&mut gpu, &mut kernels, &encoder).unwrap();
                let Some((stage, got)) = encoder.stage(&gpu, &e).unwrap() else {
                    continue;
                };
                // The state between attention and feed-forward has no golden file.
                if stage.starts_with("after_attention") {
                    continue;
                }
                let off = deviation(&got, &golden(&format!("{model}.84x56.{stage}")));
                let line = format!("{model} {attention:?} {stage}: {off:.1e}");
                println!("  golden {line}");
                if off.is_nan() || off > 2e-5 {
                    wrong.push(line);
                }
            }
            encoder.free(&mut gpu);
        }
    }
    assert!(
        wrong.is_empty(),
        "first wrong stage: {}\n{wrong:#?}",
        wrong[0]
    );
}

/// The smallest product with known numbers: whole numbers, so that every sum is exact, in rows
/// that lie apart, loaded both ways round. Tells a driver whose instruction is wrong from kernels
/// that use it wrongly. Made for any number of lanes.
#[test]
fn the_matrix_instruction_multiplies_known_numbers() {
    let test = "the_matrix_instruction_multiplies_known_numbers";
    let Some((mut gpu, mut kernels)) = gpu_with(test, matrix_device()) else {
        return;
    };
    let lanes = match lanes(&gpu) {
        Ok(lanes) => lanes,
        Err(e) => return eprintln!("SKIP {test}: {e}"),
    };
    let glsl = r#"#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_KHR_shader_subgroup_basic : require
layout(local_size_x = 64) in;
layout(push_constant) uniform Params { uint p[16]; } pc;
layout(std430, set = 0, binding = 1) readonly buffer B1 { f16vec4 h[]; } A;
layout(std430, set = 0, binding = 2) readonly buffer B2 { f16vec4 h[]; } B;
layout(std430, set = 0, binding = 4) buffer B4 { float f[]; } OUT;
#define CM(t, u) coopmat<t, gl_ScopeSubgroup, 16, 16, u>
shared float sums[2 * 272];
void main() {
    if (gl_SubgroupID == 0u) {
        CM(float16_t, gl_MatrixUseA) a;
        CM(float16_t, gl_MatrixUseB) b;
        coopMatLoad(a, A.h, 1u, 6u, gl_CooperativeMatrixLayoutRowMajor);
        coopMatLoad(b, B.h, 2u, 5u, gl_CooperativeMatrixLayoutRowMajor);
        CM(float, gl_MatrixUseAccumulator) c = coopMatMulAdd(a, b, CM(float, gl_MatrixUseAccumulator)(0.5));
        coopMatStore(c, sums, 0u, 17u, gl_CooperativeMatrixLayoutRowMajor);
        coopMatLoad(b, B.h, 2u, 5u, gl_CooperativeMatrixLayoutColumnMajor);
        c = coopMatMulAdd(a, b, CM(float, gl_MatrixUseAccumulator)(0.0));
        coopMatStore(c, sums, 272u, 17u, gl_CooperativeMatrixLayoutRowMajor);
    }
    barrier();
    for (uint i = gl_LocalInvocationID.x; i < 544u; i += 64u) OUT.f[i] = sums[i];
}
"#;
    // Row `r` of a buffer begins at value `first + r * stride`.
    let number =
        |seed: usize, r: usize, c: usize| ((r * (seed + 2) + c * 5 + seed) % 23) as f32 - 11.0;
    let buffer = |seed: usize, first: usize, stride: usize| {
        // What lies between the rows would show.
        let mut v = vec![1000.0f32; first + 16 * stride];
        for r in 0..16 {
            for c in 0..16 {
                v[first + r * stride + c] = number(seed, r, c);
            }
        }
        packed(&v)
    };
    let (a, b) = (buffer(1, 4, 24), buffer(6, 8, 20));
    let mut want = vec![0f32; 544];
    for r in 0..16 {
        for c in 0..16 {
            let dot = |turned: bool| -> f32 {
                let b = |k| {
                    if turned {
                        number(6, c, k)
                    } else {
                        number(6, k, c)
                    }
                };
                (0..16).map(|k| number(1, r, k) * b(k)).sum()
            };
            want[r * 17 + c] = 0.5 + dot(false);
            want[272 + r * 17 + c] = dot(true);
        }
    }
    let id = format!("known-numbers-w{lanes}");
    let pipeline = f16::pipeline(&mut gpu, &mut kernels, &id, glsl, lanes).unwrap();
    let inputs: [&[u32]; 5] = [&a, &b, &[0], &vec![0; 544], &[0]];
    let [got, _] = run_pipeline(&mut gpu, &id, pipeline, inputs, &[], 1, 1);
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        // Column 17 of the sums is not written.
        if i % 17 < 16 {
            assert_eq!(f32::from_bits(*g), *w, "{lanes} lanes, value {i}");
        }
    }
    println!("the matrix instruction is right with {lanes} lanes");
}

fn matrix_device() -> DeviceConfig {
    DeviceConfig {
        cooperative: true,
        half_buffers: true,
        ..DeviceConfig::for_test(SMALL_SHAPES_MIN_BUFFER_BYTES)
    }
}

#[test]
fn the_matrix_kernels_match_the_reference_and_repeat() {
    let test = "the_matrix_kernels_match_the_reference_and_repeat";
    let Some((mut gpu, mut kernels)) = gpu_with(test, matrix_device()) else {
        return;
    };
    let lanes = match lanes(&gpu) {
        Ok(lanes) => lanes,
        Err(e) => return eprintln!("SKIP {test}: {e}"),
    };
    println!("{lanes} lanes");
    let exact = VisionOptions {
        lanes,
        rows_per_step: 128,
        ..VisionOptions::default()
    };
    let some = VisionOptions {
        attention: vec![Operands::Halves {
            scores: 32,
            values: 64,
        }],
        ..exact.clone()
    };
    let mut wrong = Vec::new();
    for (model, checkpoint) in &models() {
        for (form, options, limit) in [
            ("exact", exact.clone(), limit(model, Operands::FULL)),
            ("partly split", some.clone(), ROUGH),
        ] {
            // Parts of a head are a matter of heads of 128.
            if form != "exact" && model != "wide" {
                continue;
            }
            let mut encoder =
                VisionEncoder::load(&mut gpu, &mut kernels, checkpoint, options).unwrap();
            let name = format!("{model} matrix {form}");
            for size in [(84, 56), (300, 200)] {
                let mut first = Vec::new();
                for run in 0..2 {
                    let with = (&*name, limit);
                    let (out, bad) = check(
                        &mut gpu,
                        &mut kernels,
                        &mut encoder,
                        checkpoint,
                        &picture(size.0, size.1),
                        with,
                    );
                    if run == 0 {
                        wrong.extend(bad);
                        first = out;
                    } else {
                        assert_eq!(first, out, "{name}: run {run} has other bits");
                    }
                }
            }
            encoder.free(&mut gpu);
        }
    }
    assert!(
        wrong.is_empty(),
        "first wrong stage: {}\n{wrong:#?}",
        wrong[0]
    );
}

/// Kernels made for another number of lanes compute nonsense without a word: the encoder has to
/// refuse them.
#[test]
fn kernels_for_other_lanes_are_refused() {
    let Some((gpu, _)) = gpu_with("kernels_for_other_lanes_are_refused", matrix_device()) else {
        return;
    };
    let own = gpu.caps().subgroup_size;
    let (lo, hi) = gpu.subgroup_size_range().unwrap_or((own, own));
    for lanes in [4, 8, 16, 32, 64, 128] {
        let checked = gpu.check_matrix_instruction(lanes);
        println!("{lanes} lanes: {checked:?}");
        assert!((lo..=hi).contains(&lanes) || checked.is_err());
    }
}

/// The real encoder in both forms of `moe serve --vision`: `MOE_VISION_REAL_DIR` holds the
/// checkpoint, `MOE_VISION_PICTURES` files or sizes of the test picture, with commas between
/// (default `224x224`). The reference takes a minute for each on a few cores.
#[test]
#[ignore = "needs the weights of the real encoder"]
fn the_real_encoder_stays_close() {
    let test = "the_real_encoder_stays_close";
    let dir = std::env::var_os("MOE_VISION_REAL_DIR").expect("MOE_VISION_REAL_DIR");
    let cfg = DeviceConfig {
        cooperative: true,
        half_buffers: true,
        ..DeviceConfig::for_test(moe_vk::device::MIN_BUFFER_BYTES)
    };
    let Some((mut gpu, mut kernels)) = gpu_with(test, cfg) else {
        return;
    };
    let checkpoint = MistralCheckpoint::open(PathBuf::from(dir)).unwrap();
    let pictures = std::env::var("MOE_VISION_PICTURES").unwrap_or_else(|_| "224x224".into());
    let mut wrong = Vec::new();
    // Single values of the real residual are a hundred times the RMS: the RMS decides. The
    // limits are what the forms promise, 0.03 % and 0.3 %, with room for a harder picture.
    let limit = |rms| Limit { most: 1.0, rms };
    for (form, limit) in [(Form::Exact, limit(1e-3)), (Form::Fast, limit(5e-3))] {
        let mut encoder =
            VisionEncoder::load(&mut gpu, &mut kernels, &checkpoint, planned(form)).unwrap();
        for name in pictures.split(',') {
            let size = name
                .split_once('x')
                .and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)));
            let image = match size {
                Some((w, h)) => picture(w, h),
                None => decode(&std::fs::read(name).unwrap(), &Limits::default()).unwrap(),
            };
            let stem = Path::new(name).file_stem().unwrap().to_string_lossy();
            let name = format!("real {form:?} {stem}");
            let with = (&*name, limit);
            let (_, bad) = check(
                &mut gpu,
                &mut kernels,
                &mut encoder,
                &checkpoint,
                &image,
                with,
            );
            wrong.extend(bad);
        }
        encoder.free(&mut gpu);
    }
    assert!(
        wrong.is_empty(),
        "first wrong stage: {}\n{wrong:#?}",
        wrong[0]
    );
}
