//! The image encoder on a device: every kernel against its twin, bit for bit, and the whole
//! encoder against the golden values and the scalar reference.

mod common;

use std::path::{Path, PathBuf};

use common::{SMALL_SHAPES_MIN_BUFFER_BYTES, gpu, gpu_with};
use moe_format::MistralCheckpoint;
use moe_image::testing::picture;
use moe_image::{Geometry, preprocess};
use moe_twin::mathfn::same_bits;
use moe_twin::pvariant::fp16;
use moe_twin::vision as twin;
use moe_vk::device::{PC_WORDS, RunMode};
use moe_vk::seq::{Program, Stage, Work};
use moe_vk::vision::kern::{Operands, VisionKey, queries};
use moe_vk::vision::{Extra, VisionEncoder, VisionOptions};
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
    let buffers: [BufferId; 5] = inputs.map(|words| {
        let b = gpu.create_buffer(words.len().max(1) as u64 * 4).unwrap();
        gpu.write_u32(b, 0, words).unwrap();
        b
    });
    let spirv = kernels.compiler.spirv(&key.glsl().unwrap()).unwrap();
    let pipeline = gpu.pipeline(&key.id(), &spirv).unwrap();
    let mut words = [0u32; PC_WORDS];
    for (i, v) in pc {
        words[*i] = *v;
    }
    let stage = Stage::Work(Work {
        label: key.id(),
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
            let key = VisionKey::Add {
                d: dw,
                scaled: true,
            };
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

        let key = VisionKey::Pack {
            d: dw,
            extra,
            merge: false,
            gelu: true,
        };
        let small: Vec<f32> = x.iter().map(|v| v / 8.0).collect();
        let pc = [(2, dw), (4, dw), (6, wide as u32 / 2)];
        let [got, _] = run(
            &mut gpu,
            &mut kernels,
            key,
            [&params, &bits(&small), &[0], &half_out, &[0]],
            &pc,
            3,
            3,
        );
        let want: Vec<f32> = small
            .chunks_exact(d)
            .flat_map(|r| twin::widen(&r.iter().map(|v| twin::gelu(*v)).collect::<Vec<_>>(), &list))
            .collect();
        same("gelu", &halves(&got), &want);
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
    let [got, _] = run(
        &mut gpu,
        &mut kernels,
        key,
        [&[0], &bits(&x), &[0], &out, &[0]],
        &pc,
        6,
        6,
    );
    let mut want = Vec::new();
    for y in (0..rows).step_by(2) {
        for c in (0..cols).step_by(2) {
            for (i, j) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                want.extend_from_slice(&x[((y + i) * cols + c + j) * d..][..d]);
            }
        }
    }
    same("merge", &halves(&got), &want);
}

/// Queries, keys and values of `n` patches from the products to the attention's output.
#[test]
fn attention_equals_its_twin() {
    let Some((mut gpu, mut kernels)) = gpu("attention_equals_its_twin") else {
        return;
    };
    let (heads, dh) = (2usize, 32usize);
    let d = heads * dh;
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
        let params = bits(&[of_rows.as_flattened(), of_cols.as_flattened()].concat());
        // Region 0 queries, 1 keys, 2 values; one head, patch by patch.
        let head_of = |region: usize, h: usize| -> Vec<f32> {
            let one = |p: usize| {
                let mut row = t[p * 3 * d + region * d + h * dh..][..dh].to_vec();
                if region < 2 {
                    let y = &of_rows[p / cols * quarter..][..quarter];
                    let x = &of_cols[p % cols * quarter..][..quarter];
                    twin::turn(&mut row, &[y, x].concat());
                }
                row
            };
            (0..n).flat_map(one).collect()
        };
        for operands in [
            Operands::F32,
            Operands::Rounded,
            Operands::Scores,
            Operands::Full,
        ] {
            let (kw, vw) = operands.words(dh as u32);
            let (kw, vw) = (kw as usize, vw as usize);
            let pc = [
                (2, 3 * d as u32),
                (3, d as u32),
                (4, 2 * d as u32),
                (8, 0),
                (9, (rows * quarter * 2) as u32),
                (10, cols as u32),
                (11, n as u32),
            ];
            let key = VisionKey::Heads {
                heads: heads as u32,
                head: dh as u32,
                operands,
            };
            let space = vec![0u32; (heads * n + 64) * (2 * kw + vw)];
            let inputs: [&[u32]; 5] = [&params, &bits(&t), &[0], &space, &[0]];
            let [att, _] = run(&mut gpu, &mut kernels, key, inputs, &pc, n as u32, n as u32);

            // Every row as the parts named in `order`: 0 high, 1 low.
            let split = |rows: Vec<f32>, order: &[usize]| -> Vec<f32> {
                let one = |r: &[f32]| {
                    let (high, low): (Vec<f32>, Vec<f32>) =
                        r.iter().map(|v| twin::split(*v)).unzip();
                    let both = [high, low];
                    order
                        .iter()
                        .flat_map(|o| both[*o].clone())
                        .collect::<Vec<f32>>()
                };
                rows.chunks_exact(dh).flat_map(one).collect()
            };
            let mut want = vec![0f32; n * d];
            let mut stored = [Vec::new(), Vec::new(), Vec::new()];
            for h in 0..heads {
                let (q, k, v) = (head_of(0, h), head_of(1, h), head_of(2, h));
                let (q, k, high, low, v) = match operands {
                    Operands::F32 => (q, k, v.clone(), Vec::new(), v),
                    _ => {
                        let scores = operands.parts() == 3;
                        let (of_q, of_k): (&[usize], &[usize]) = if scores {
                            (&[0, 1, 0], &[0, 0, 1])
                        } else {
                            (&[0], &[0])
                        };
                        let high = split(v.clone(), &[0]);
                        let (low, v) = if operands == Operands::Full {
                            (split(v.clone(), &[1]), split(v, &[0, 1]))
                        } else {
                            (Vec::new(), high.clone())
                        };
                        (split(q, of_q), split(k, of_k), high, low, v)
                    }
                };
                let w = q.len() / n;
                for p in 0..n {
                    let o = twin::attend(
                        &q[p * w..][..w],
                        &k,
                        &high,
                        &low,
                        dh,
                        operands != Operands::F32,
                    );
                    want[p * d + h * dh..][..dh].copy_from_slice(&o);
                }
                for (all, one) in stored.iter_mut().zip([q, k, v]) {
                    all.extend(one);
                }
            }
            let stored = stored.concat();
            let plain = operands == Operands::F32;
            let got = if plain { att.clone() } else { halves(&att) };
            same("heads", &got[..stored.len()], &stored);

            let per_head = n.div_ceil(queries(false) as usize);
            let key = VisionKey::Attend {
                head: dh as u32,
                operands,
                matrix: false,
            };
            let pc = [
                (3, (heads * n * kw) as u32),
                (4, (2 * heads * n * kw) as u32),
                (6, d as u32),
                (11, n as u32),
                (12, per_head as u32),
            ];
            let out = vec![0u32; n * d];
            let units = (heads * per_head) as u32;
            let inputs: [&[u32]; 5] = [&[0], &att, &[0], &out, &[0]];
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

fn encode(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    encoder: &mut VisionEncoder,
    size: (u32, u32),
) -> Vec<f32> {
    let geometry = Geometry {
        patch: 14,
        merge: 2,
        max_side: 1540,
    };
    let p = preprocess(&picture(size.0, size.1), geometry).unwrap();
    let mut e = encoder
        .begin(gpu, &p.data, p.width as usize, p.height as usize)
        .unwrap();
    while !e.step(gpu, kernels, encoder).unwrap() {}
    encoder.vectors(gpu, &e).unwrap()
}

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

fn tiny() -> Option<PathBuf> {
    let dir = std::env::var_os("MOE_TINY_MODEL_DIR").map(PathBuf::from);
    if dir.is_none() {
        eprintln!("skipped: MOE_TINY_MODEL_DIR is not set");
    }
    dir
}

#[test]
fn the_encoder_matches_the_golden_values() {
    let Some(dir) = tiny() else { return };
    let Some((mut gpu, mut kernels)) = gpu("the_encoder_matches_the_golden_values") else {
        return;
    };
    let checkpoint = MistralCheckpoint::open(dir).unwrap();
    for attention in [
        Operands::F32,
        Operands::Rounded,
        Operands::Scores,
        Operands::Full,
    ] {
        let options = VisionOptions {
            matrix: false,
            extra: Extra::All,
            attention,
            ..VisionOptions::default()
        };
        let mut encoder =
            VisionEncoder::load(&mut gpu, &mut kernels, &checkpoint, options).unwrap();
        // A small picture after a larger one: the buffers stay, their old content must not show.
        let large = encode(&mut gpu, &mut kernels, &mut encoder, (30, 200));
        let got = encode(&mut gpu, &mut kernels, &mut encoder, (84, 56));
        let off = deviation(&got, &golden("tiny.84x56.out"));
        println!("{attention:?}: {off:.1e}");
        let near = matches!(attention, Operands::F32 | Operands::Full);
        assert!(off < if near { 2e-5 } else { 5e-3 }, "{attention:?}: {off}");
        assert_eq!(
            large,
            encode(&mut gpu, &mut kernels, &mut encoder, (30, 200))
        );
        encoder.free(&mut gpu);
    }
}

#[test]
fn the_matrix_instruction_stays_close_and_repeats() {
    let Some(dir) = tiny() else { return };
    let cfg = DeviceConfig {
        cooperative: true,
        ..DeviceConfig::for_test(SMALL_SHAPES_MIN_BUFFER_BYTES)
    };
    let Some((mut gpu, mut kernels)) =
        gpu_with("the_matrix_instruction_stays_close_and_repeats", cfg)
    else {
        return;
    };
    let checkpoint = MistralCheckpoint::open(dir).unwrap();
    let mut encoder = VisionEncoder::load(
        &mut gpu,
        &mut kernels,
        &checkpoint,
        VisionOptions::default(),
    )
    .unwrap();
    let got = encode(&mut gpu, &mut kernels, &mut encoder, (84, 56));
    let off = deviation(&got, &golden("tiny.84x56.out"));
    println!("matrix instruction: {off:.1e}");
    assert!(off < 2e-5, "{off}");
    for _ in 0..8 {
        assert_eq!(got, encode(&mut gpu, &mut kernels, &mut encoder, (84, 56)));
    }
    encoder.free(&mut gpu);
}
