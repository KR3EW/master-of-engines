//! The kernels that keep FP16 between them (`prefill.half_gdp`, `half_streams`, `half_experts`) against
//! those that keep FP32: from the same halves the same words, rounded once where they are stored.

mod common;

use common::random_vec;
use moe_vk::device::{BufferId, Cmd, Gpu, GridSrc};
use moe_vk::kernelgen::{ExpertShape, KernelKey};
use moe_vk::kernels::Kernels;
use moe_vk::prefill::f16::direct_x;
use moe_vk::prefill::gdpconv::ConvStages;
use moe_vk::prefill::gdpseq::{self, GdpSeqKey, PLAN_L4_G8_AHEAD, eight::stream, fold};
use moe_vk::prefill::half::{self, Update};
use moe_vk::trunk_ref::GdpShape;
use moe_vk::trunkgen::TrunkKey;

const D: usize = 3072;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|v| v.to_bits()).collect()
}

/// Two halves per word, rounded on the processor.
fn pack(v: &[f32]) -> Vec<u32> {
    let half = |v: f32| u32::from(direct_x::half(v));
    v.as_chunks::<2>()
        .0
        .iter()
        .map(|[a, b]| half(*a) | half(*b) << 16)
        .collect()
}

fn unpack(words: &[u32]) -> Vec<f32> {
    let one = |h: u32| {
        let (sign, a) = ((h & 0x8000) << 16, h & 0x7fff);
        let v = if a < 0x400 {
            a as f32 / 16_777_216.0
        } else {
            f32::from_bits((a << 13) + 0x3800_0000)
        };
        f32::from_bits(v.to_bits() | sign)
    };
    words
        .iter()
        .flat_map(|w| [one(w & 0xffff), one(w >> 16)])
        .collect()
}

/// Values of every size a half has, some subnormal, zero with both signs.
fn values(n: usize, scale: f32, seed: u64) -> Vec<f32> {
    let mut v = random_vec(n, scale, seed);
    for (i, v) in v.iter_mut().enumerate() {
        match i % 97 {
            0 => *v *= 2f32.powi(-14),
            1 => *v *= 2f32.powi(-22),
            2 => *v = 0.0,
            3 => *v = -0.0,
            _ => (),
        }
    }
    v
}

fn differ(a: &[u32], b: &[u32]) -> usize {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).filter(|(a, b)| a != b).count()
}

fn run(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    (id, glsl): (String, String),
    buffers: [BufferId; 6],
    pc: [u32; 16],
    grid: [u32; 3],
) {
    let words = kernels.compiler.spirv(&glsl).unwrap();
    let pipeline = gpu.pipeline(&id, &words).unwrap();
    gpu.run_once(&[vec![Cmd::Dispatch {
        pipeline,
        buffers,
        pc,
        grid: GridSrc::Fixed(grid),
    }]])
    .unwrap();
}

#[test]
fn a_gdp_layer_over_halves_gives_the_words_of_the_whole_kernels() {
    let name = "a_gdp_layer_over_halves_gives_the_words_of_the_whole_kernels";
    let Some((mut gpu, mut kernels)) = common::gpu_with_halves(name) else {
        return;
    };
    const ROWS: u32 = 130;
    let s = GdpShape::NANO;
    let plan = fold::FoldPlan::DEFAULT;
    let edge = plan.edge(&s);
    let (halves, whole, short) = (
        half::gdp_halves(&s) as usize,
        s.proj_rows() as usize,
        half::gdp_words(&s) as usize,
    );
    let (ch, slot) = (s.channels(), s.layer_words().next_multiple_of(4));
    let window = ch * (s.taps - 1);
    let edges = ROWS * whole as u32;
    let gated = edges + edge.plan.edge_words(&s, ROWS) as u32;
    let (layer, taps) = (64, 64 + 2 * s.heads);

    // The raw rows as the product of the halves stores them.
    let mut raw = values(ROWS as usize * whole, 2.0, 51);
    for row in raw.chunks_exact_mut(whole) {
        let stored = unpack(&pack(&row[..halves]));
        row[..halves].copy_from_slice(&stored);
    }
    let state = random_vec((4 * slot) as usize, 1.0, 52);
    let buffer = |gpu: &mut Gpu, words: u32| gpu.create_buffer(u64::from(words) * 4).unwrap();
    let work = buffer(&mut gpu, gated + ROWS * s.gate_len());
    let pool = buffer(&mut gpu, 4 * slot);
    let params = buffer(&mut gpu, taps + 4 * ch);
    let ctl = buffer(&mut gpu, 16);
    let mut gates: Vec<f32> = (0..s.heads).map(|h| -0.01 - 0.05 * h as f32).collect();
    gates.extend(random_vec(s.heads as usize, 1.0, 53));
    gpu.write_f32(params, u64::from(layer), &gates).unwrap();
    let conv = random_vec((4 * ch) as usize, 0.6, 54);
    gpu.write_f32(params, u64::from(taps), &conv).unwrap();
    let seq = GdpSeqKey {
        shape: s,
        plan: PLAN_L4_G8_AHEAD,
    };
    let with_state = gdpseq::usable(seq.plan, &s) == seq.plan;

    for (rows, snaps) in [
        (1, vec![0]),
        (3, vec![1]),
        (65, vec![63, 64]),
        (ROWS, vec![0, 127]),
    ] {
        let mut table = vec![snaps.len() as u32];
        for (i, row) in snaps.iter().enumerate() {
            table.extend([*row, slot * (2 + i as u32)]);
        }
        gpu.write_u32(params, 0, &table).unwrap();
        gpu.write_u32(ctl, 0, &[1, 1, 1, 0, 1, rows, 0, 0]).unwrap();
        let n = rows as usize;
        let mut layer_of = |half: bool| {
            let stride = if half { short } else { whole };
            let rows_of = |v: &[f32]| -> Vec<u32> {
                v.chunks_exact(whole)
                    .take(n)
                    .flat_map(|row| {
                        let mut w = if half {
                            pack(&row[..halves])
                        } else {
                            bits(&row[..halves])
                        };
                        w.extend(bits(&row[halves..]));
                        w
                    })
                    .collect()
            };
            gpu.write_u32(work, 0, &rows_of(&raw)).unwrap();
            gpu.write_f32(pool, 0, &state).unwrap();
            let at = ConvStages {
                pool,
                work,
                params,
                proj: (0, stride as u32),
                taps,
                src_slot: 0,
                dst_slot: slot,
                snap_base: 0,
                window: 0,
                edge: (edges, u64::from(gated - edges)),
                rows,
            };
            let mut pc = fold::constants(&at, layer);
            let blocks = rows.div_ceil(plan.block);
            let buffers = [ctl, pool, work, work, params, work];
            let mut copy = (edge.id(), edge.glsl().unwrap());
            let mut main = fold::source(&s, plan).unwrap();
            let mut last = (seq.id(), seq.glsl().unwrap());
            if half {
                copy = half::edge(copy).unwrap();
                main = half::fold(main, &s, plan.batch).unwrap();
                last = half::state(last, &s).unwrap();
            }
            run(
                &mut gpu,
                &mut kernels,
                copy,
                buffers,
                pc,
                [ch.div_ceil(64), blocks, 1],
            );
            run(
                &mut gpu,
                &mut kernels,
                main,
                buffers,
                pc,
                [s.heads, blocks, 1],
            );
            // What the state reads: from the whole kernels rounded here.
            let words = gpu.read_u32(work, 0, n * stride).unwrap();
            let prepared: Vec<f32> = words
                .chunks_exact(stride)
                .flat_map(|row| {
                    let tail = row[stride - (whole - halves)..].iter();
                    let mut v = if half {
                        unpack(&row[..halves / 2])
                    } else {
                        let v: Vec<f32> =
                            row[..halves].iter().map(|w| f32::from_bits(*w)).collect();
                        unpack(&pack(&v))
                    };
                    v.extend(tail.map(|w| f32::from_bits(*w)));
                    v
                })
                .collect();
            if with_state {
                gpu.write_u32(work, 0, &rows_of(&prepared)).unwrap();
                (pc[3], pc[5], pc[6], pc[7]) = (layer, window, gated, s.gate_len());
                (pc[8], pc[9], pc[10]) = (slot, 0, 0);
                run(
                    &mut gpu,
                    &mut kernels,
                    last,
                    buffers,
                    pc,
                    [1, seq.units(), 1],
                );
            }
            let out = gpu.read_u32(work, u64::from(gated), n * s.gate_len() as usize);
            let states = gpu.read_u32(pool, 0, (4 * slot) as usize);
            (bits(&prepared), out.unwrap(), states.unwrap())
        };
        let (want, got) = (layer_of(false), layer_of(true));
        assert_ne!(
            want.0,
            bits(&raw[..n * whole]),
            "{rows} rows: nothing was prepared"
        );
        assert_eq!(
            (
                differ(&got.0, &want.0),
                differ(&got.1, &want.1),
                differ(&got.2, &want.2)
            ),
            (0, 0, 0),
            "{rows} rows: prepared, read-out, states"
        );
    }
}

#[test]
fn streams_of_halves_give_the_words_of_whole_ones() {
    let name = "streams_of_halves_give_the_words_of_whole_ones";
    let Some((mut gpu, mut kernels)) = common::gpu_with_halves(name) else {
        return;
    };
    const N: usize = 5;
    // Outputs, a whole copy, streams, update, its second part.
    let [first, second, copy, streams, update, shared, end] =
        [0, 1, 2, 3, 6, 7, 8].map(|i| i * N * D);
    let at = |v: usize| v as u32;
    let work = gpu.create_buffer(end as u64 * 4).unwrap();
    let ctl = gpu.create_buffer(64).unwrap();
    gpu.write_u32(ctl, 0, &[1, 1, 1, 0, 1, N as u32, 0, 0])
        .unwrap();
    // Gains of the write, then two reads: factors and gain of the norm.
    let mut par = random_vec(6 + 2 * (3 + D), 1.0, 61);
    par[..6].copy_from_slice(&[0.9, 0.7, 0.4, 0.3, 1.1, 0.8]);
    let params = gpu.create_buffer(par.len() as u64 * 4).unwrap();
    let x = values(3 * N * D, 4.0, 62);
    let (u, v) = (values(N * D, 9.0, 63), values(N * D, 1.0, 64));
    let round = |v: &[f32]| unpack(&pack(v));

    // `whole`: the update is that of a dense layer, FP32 in both paths.
    let mut go = |code, (halves, whole): (bool, bool), x: &[f32], par: &[f32], pc: [u32; 16]| {
        gpu.write_f32(params, 0, par).unwrap();
        gpu.write_u32(work, 0, &vec![0x7fc0_1234; end]).unwrap();
        for (base, v) in [(streams, x), (update, &u[..]), (shared, &v[..])] {
            let words = match (halves, whole && base == update) {
                (_, true) => bits(v),
                (true, _) => pack(v),
                (false, _) => bits(&round(v)),
            };
            gpu.write_u32(work, base as u64, &words).unwrap();
        }
        let buffers = [ctl, params, work, work, params, params];
        run(&mut gpu, &mut kernels, code, buffers, pc, [1, at(N), 1]);
        gpu.read_u32(work, 0, end).unwrap()
    };
    let mut pc = [0u32; 16];
    (pc[1], pc[3], pc[4], pc[5]) = (at(streams), at(first), at(second), 6);
    (pc[6], pc[9], pc[11], pc[12]) = (at(update), at(shared), at(6 + 3 + D), at(copy));
    (pc[13], pc[14]) = (1e-5f32.to_bits(), 1);
    // The last read: whole outputs, rows of streams and updates with their strides.
    let last = |halves: bool, whole: bool, two: bool| {
        let mut p = [0u32; 16];
        let k = if halves { 2 } else { 1 };
        (p[1], p[2], p[3], p[4]) = (at(streams), at(3 * D / k), at(copy), at(D));
        (p[5], p[6], p[7]) = (6, at(update), at(if whole { D } else { D / k }));
        if two {
            (p[9], p[10]) = (at(shared), at(D / k));
        }
        p
    };
    for (mode, form) in [
        (0, Update::One),
        (1, Update::One),
        (1, Update::Whole),
        (2, Update::Two),
        (3, Update::One),
        (4, Update::One),
        (4, Update::Two),
        (4, Update::Whole),
    ] {
        let whole = form == Update::Whole;
        let name = format!("{mode} {form:?}");
        let got = go(half::read(mode, form).unwrap(), (true, whole), &x, &par, pc);
        // Written by the whole kernel and rounded, then read by the whole kernel.
        let mut stored = round(&x);
        if matches!(mode, 1 | 2 | 4) {
            let plain = if form == Update::Two { mode } else { 1 };
            let all = go(direct_x::source(plain), (false, whole), &x, &par, pc);
            let all: Vec<f32> = all.iter().map(|w| f32::from_bits(*w)).collect();
            stored = round(&all[streams..update]);
            let now = unpack(&got[streams..streams + 3 * N * D / 2]);
            assert_eq!(differ(&bits(&now), &bits(&stored)), 0, "{name}: streams");
        }
        let reads = direct_x::source(if mode >= 3 { 3 } else { 0 });
        let want = go(reads, (false, false), &stored, &par, pc);
        assert_eq!(
            differ(&got[..streams], &want[..streams]),
            0,
            "{name}: reads"
        );
        if matches!(mode, 1 | 2) {
            // The last read after the same write. The whole kernel gets nothing to add.
            let two = form == Update::Two;
            let code = half::last(1e-5, form).unwrap();
            let got = go(code, (true, whole), &x, &par, last(true, whole, two));
            let mut still = par.clone();
            still[..6].copy_from_slice(&[1.0, 1.0, 1.0, 0.0, 0.0, 0.0]);
            let code = stream::combined(1e-5, false, true);
            let pc = last(false, false, false);
            let want = go(code, (false, false), &stored, &still, pc);
            assert_eq!(
                differ(&got[copy..streams], &want[copy..streams]),
                0,
                "last {name}"
            );
        }
    }

    // The embedding.
    let table = values(4 * D, 0.1, 65);
    let rows: Vec<u32> = table
        .as_chunks::<2>()
        .0
        .iter()
        .map(|[a, b]| a.to_bits() >> 16 | (b.to_bits() & 0xffff_0000))
        .collect();
    let weights = gpu.create_buffer(rows.len() as u64 * 4).unwrap();
    gpu.write_u32(weights, 0, &rows).unwrap();
    gpu.write_u32(params, 0, &[3, 0, 1, 2, 1]).unwrap();
    let key = TrunkKey::Embed {
        d: D as u32,
        streams: 3,
        pictures: false,
    };
    let buffers = [ctl, weights, work, work, params, params];
    let mut out = Vec::new();
    for halves in [false, true] {
        let mut code = (key.id(), key.glsl().unwrap());
        let mut pc = [0u32; 16];
        (pc[2], pc[5]) = (at(3 * D), at(D / 2));
        if halves {
            code = half::embed(code).unwrap();
            pc[2] /= 2;
        }
        run(&mut gpu, &mut kernels, code, buffers, pc, [1, at(N), 1]);
        out.push(gpu.read_u32(work, 0, N * pc[2] as usize).unwrap());
    }
    let whole: Vec<f32> = out[0].iter().map(|w| f32::from_bits(*w)).collect();
    assert_eq!(differ(&bits(&unpack(&out[1])), &bits(&round(&whole))), 0);
}

#[test]
fn expert_outputs_of_halves_add_up_to_the_same_sums() {
    let name = "expert_outputs_of_halves_add_up_to_the_same_sums";
    let Some((mut gpu, mut kernels)) = common::gpu_with_halves(name) else {
        return;
    };
    const LATENT: usize = 768;
    let (pairs, rows) = (70usize, 7usize);
    let shape = ExpertShape {
        latent: LATENT as u32,
        hidden: 4096,
        top_k: 10,
    };
    let key = KernelKey::ExpertMix {
        shape,
        local_size: 64,
        strict: true,
    };
    let outputs = values(pairs * LATENT, 6.0, 71);
    let shares = random_vec(rows * 10, 1.0, 72);
    // Per row: how many experts, a free word, then the output and the share of each.
    let mut table = Vec::new();
    for r in 0..rows {
        table.extend([if r == 0 { 4 } else { 10 }, 0]);
        for k in 0..10 {
            table.extend([
                ((r * 31 + k * 17) % pairs) as u32,
                shares[r * 10 + k].to_bits(),
            ]);
        }
    }
    let buffer = |gpu: &mut Gpu, words: usize| gpu.create_buffer(words as u64 * 4).unwrap();
    let (ctl, mix) = (buffer(&mut gpu, 16), buffer(&mut gpu, table.len()));
    let z = buffer(&mut gpu, pairs * LATENT);
    let y = buffer(&mut gpu, rows * LATENT);
    gpu.write_u32(ctl, 0, &[1, 1, 1, 0, 1, rows as u32, 0, 0])
        .unwrap();
    gpu.write_u32(mix, 0, &table).unwrap();
    let mut out = Vec::new();
    for halves in [false, true] {
        let mut code = (key.id(), key.glsl().unwrap());
        let mut words = bits(&unpack(&pack(&outputs)));
        if halves {
            code = half::expert_mix(code).unwrap();
            words = pack(&outputs);
        }
        gpu.write_u32(z, 0, &words).unwrap();
        gpu.write_u32(y, 0, &vec![0x7fc0_1234; rows * LATENT])
            .unwrap();
        let grid = [LATENT.div_ceil(64) as u32, rows as u32, 1];
        let buffers = [ctl, mix, z, y, y, y];
        run(&mut gpu, &mut kernels, code, buffers, [0; 16], grid);
        out.push(gpu.read_u32(y, 0, rows * LATENT).unwrap());
    }
    assert!(out[0].iter().all(|w| *w != 0x7fc0_1234));
    assert_eq!(differ(&out[0], &out[1]), 0);
}
