//! Expert tiles of few rows on the prompt path: both products against the scalar twin of the
//! write path, bit for bit, for every number of rows; tiles of more rows, and everything that
//! belongs to other tiles, stay as they are.
//!
//! Needs a device and `glslc` (or a filled `MOE_VK_CACHE_DIR`); skips otherwise.

mod common;

use moe_twin::expert::{ExpertShape, ExpertWeights};
use moe_twin::variant2::{self as v2, DownLayout, Layout, Order2, UpLayout, UpOrder};
use moe_vk::device::PC_WORDS;
use moe_vk::prefill::f16::attn::f2h;
use moe_vk::prefill::f16::small;
use moe_vk::prefill::ops::{Cut, Live, Piece, work};
use moe_vk::prefill::plan::{Group, Recorded, no_hook, plan};
use moe_vk::synth;

const SHAPE: ExpertShape = ExpertShape {
    latent: 768,
    hidden: 4096,
    top_k: 10,
};
/// Rows of the tiles: every small number, none, and two the pair computes.
const TILES: [u32; 11] = [3, 1, 0, 8, 9, 2, 5, 20, 7, 4, 6];
/// What stands in the output before.
const BEFORE: u32 = 0x7fc0_dead;

fn h2f(h: u32) -> f32 {
    let (e, m) = ((h >> 10) & 31, h & 1023);
    let v = if e == 0 {
        m as f32 / 16_777_216.0
    } else {
        f32::from_bits(((e + 112) << 23) | (m << 13))
    };
    if h & 0x8000 != 0 { -v } else { v }
}

fn halves(v: &[f32]) -> Vec<u32> {
    v.chunks(2)
        .map(|p| u32::from(f2h(p[0])) | u32::from(f2h(p[1])) << 16)
        .collect()
}

fn expert(seed: u32) -> ExpertWeights {
    let n = (SHAPE.hidden * SHAPE.latent) as usize;
    let mut s = seed;
    let mut next = move || {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (s >> 16) as u8
    };
    ExpertWeights {
        shape: SHAPE,
        w1_codes: (0..n).map(|_| next() & 15).collect(),
        w1_scales: (0..n / 32).map(|_| 118 + next() % 4).collect(),
        w2_codes: (0..n).map(|_| next() & 15).collect(),
        w2_scales: (0..n / 32).map(|_| 112 + next() % 9).collect(),
    }
}

#[test]
fn small_tiles_have_the_bits_of_the_write_path() {
    let Some((mut gpu, mut kernels)) = common::gpu_with_float16("small_experts") else {
        return;
    };
    let (l, h) = (SHAPE.latent as usize, SHAPE.hidden as usize);
    let layout = Layout {
        up: UpLayout::T64,
        down: DownLayout::Grouped(2),
    };
    let experts = [expert(3), expert(4)];
    let records: Vec<u32> = experts.iter().flat_map(|e| v2::repack(e, layout)).collect();
    let pairs: u32 = TILES.iter().sum::<u32>() + 3;
    let mut x = synth::random_vec(pairs as usize * l, 1.0, 5);
    for (i, v) in x.iter_mut().enumerate() {
        // Values below the normal halves and exact zeros.
        match i % 53 {
            0 => *v *= 1e-5,
            1 => *v = 0.0,
            _ => {}
        }
    }
    let packed = halves(&x);
    // Tile table: expert, first pair, rows. The first pair of all is nobody's.
    let mut table = vec![0u32; 8];
    let mut at = 1;
    let mut tiles = Vec::new();
    for (i, rows) in TILES.into_iter().enumerate() {
        table.extend([i as u32 % 2, at, rows, 0]);
        tiles.push((i % 2, at as usize, rows as usize));
        at += rows;
    }
    let w = gpu
        .create_buffer(records.len() as u64 * 4)
        .expect("records");
    let ez = gpu
        .create_buffer(u64::from(pairs) * l as u64 * 4)
        .expect("z");
    let eh = gpu
        .create_buffer(u64::from(pairs) * h as u64 * 4)
        .expect("h");
    let t = gpu.create_buffer(table.len() as u64 * 4).expect("tiles");
    let p = gpu.create_buffer(64).expect("parameters");
    gpu.write_u32(w, 0, &records).expect("write");
    gpu.write_u32(t, 0, &table).expect("write");
    gpu.write_u32(ez, 0, &vec![BEFORE; pairs as usize * l])
        .expect("write");
    gpu.write_u32(ez, 0, &packed).expect("write");
    gpu.write_u32(eh, 0, &vec![BEFORE; pairs as usize * h])
        .expect("write");
    let mut run = |up: bool| {
        let (id, g) = small::source(SHAPE, up).expect("source");
        let words = kernels.compiler.spirv(&g).expect("translate");
        let pipe = gpu.pipeline(&id, &words).expect("pipeline");
        let mut pc = [0u32; PC_WORDS];
        pc[3] = SHAPE.record_words();
        pc[4] = if up { 0 } else { pairs * SHAPE.hidden };
        pc[7] = pairs;
        pc[8] = 2;
        pc[9] = 8;
        let bufs = if up {
            [w, ez, eh, p, t]
        } else {
            [w, eh, ez, p, t]
        };
        let n = TILES.len() as u32;
        let groups = if up { 32 } else { 3 };
        let piece = Piece {
            cut: Cut::Units,
            ..Piece::plain(
                work("small".into(), pipe, bufs, pc, groups, n, 1e-9, true),
                Live::Fixed(n),
            )
        };
        let group = Group {
            label: "small".into(),
            pieces: vec![piece],
        };
        let planned = plan(&[group], n, 1.0, 1e-9).expect("plan");
        let rec = Recorded::record(&mut gpu, planned, 1e-9).expect("record");
        rec.run(&mut gpu, n, &mut no_hook).expect("run");
        rec.free(&mut gpu);
    };
    run(true);
    run(false);
    let hidden = gpu
        .read_u32(eh, 0, pairs as usize * h)
        .expect("values between the products");
    let out = gpu.read_u32(ez, 0, pairs as usize * l).expect("outputs");
    let mut want_h = vec![BEFORE; pairs as usize * h];
    let mut want_z = vec![BEFORE; pairs as usize * l];
    want_z[..packed.len()].copy_from_slice(&packed);
    let first = pairs as usize * h / 2;
    for (e, p0, rows) in tiles {
        if rows > small::ROWS as usize {
            continue;
        }
        for n in p0..p0 + rows {
            let words = &packed[n * l / 2..(n + 1) * l / 2];
            let xn: Vec<f32> = words
                .iter()
                .flat_map(|w| [h2f(w & 0xffff), h2f(w >> 16)])
                .collect();
            let inner = halves(&v2::hidden2(&experts[e], &xn, UpOrder::Lanes(1)));
            want_h[first + n * h / 2..][..h / 2].copy_from_slice(&inner);
            let back: Vec<f32> = inner
                .iter()
                .flat_map(|w| [h2f(w & 0xffff), h2f(w >> 16)])
                .collect();
            assert!(back.contains(&0.0) && back.iter().any(|v| *v > 0.0));
            let z = v2::down2(&experts[e], &back, Order2::standard(SHAPE.hidden));
            for (o, z) in want_z[n * l..(n + 1) * l].iter_mut().zip(z) {
                *o = z.to_bits();
            }
        }
    }
    // The second product overwrites its own input where both share the buffer; compare the
    // values between the products first.
    let wrong = |a: &[u32], b: &[u32]| a.iter().zip(b).position(|(x, y)| x != y);
    assert_eq!(wrong(&hidden, &want_h), None, "values between the products");
    assert_eq!(wrong(&out, &want_z), None, "outputs");
    assert_eq!(gpu.guard_faults(), 0);
}
