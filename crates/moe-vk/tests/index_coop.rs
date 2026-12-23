//! The exact selection behind coarse indexer scores: packed keys and their norms, then the
//! lists from coarse scores the host writes, against the lists of the exact scores. Covers
//! close scores, exact ties, a row with too many close ones and a row without any score.
//! The matrix instructions are not needed here; their scores are checked by `vk_index`.
//!
//! Needs a device and `glslc` (or a filled `MOE_VK_CACHE_DIR`); skips otherwise.

mod common;

use moe_twin::attn::{AttnShape, score_ref, select_reference};
use moe_vk::device::PC_WORDS;
use moe_vk::prefill::attn::{LS_SCORE_TILED, PfAttnKernel, PfAttnKey};
use moe_vk::prefill::f16::attn::f2h;
use moe_vk::prefill::index_coop::{self as coarse, twin};
use moe_vk::prefill::index_pick::{self as pick, GROUP, Kind};
use moe_vk::prefill::ops::{Cut, Live, Piece, work};
use moe_vk::prefill::plan::{Group, Recorded, no_hook, plan};
use moe_vk::{Gpu, synth};

const ROWS: u32 = 8;
const CONTEXT: u32 = 4096;
const TOPK: usize = 2048;

fn submit(gpu: &mut Gpu, piece: Piece) {
    let group = Group {
        label: "index".into(),
        pieces: vec![piece],
    };
    let planned = plan(&[group], ROWS, 1.0, 1e-9).expect("plan");
    let rec = Recorded::record(gpu, planned, 1e-9).expect("record");
    rec.run(gpu, ROWS, &mut no_hook).expect("run");
    rec.free(gpu);
}

#[test]
fn coarse_scores_give_the_exact_lists() {
    let Some((mut gpu, mut kernels)) = common::gpu("index_coop") else {
        return;
    };
    let shape = AttnShape::NANO;
    let key = PfAttnKey {
        kernel: PfAttnKernel::Select,
        context: CONTEXT,
        shape,
        strict: true,
    };
    let mut keys = synth::random_vec(CONTEXT as usize * 128, 1.0, 21);
    for i in (0..CONTEXT as usize - 1).step_by(3) {
        keys.copy_within(i * 128..(i + 1) * 128, (i + 1) * 128);
    }
    // Small values are lost in FP16.
    for v in keys.iter_mut().step_by(97) {
        *v *= 1e-6;
    }
    let mut qi = synth::random_vec(ROWS as usize * 512, 1.0, 22);
    let mut om: Vec<f32> = synth::random_vec(ROWS as usize * 8, 1.0, 23)
        .iter()
        .map(|v| v.abs() + 0.1)
        .collect();
    // Row 5: all scores zero, 2,048 ties decided by position. Row 6: one direction only, so
    // about half the scores are zero and the threshold lies there.
    om[5 * 8..5 * 8 + 4].fill(0.0);
    for h in 1..4 {
        let first = qi[6 * 512..6 * 512 + 128].to_vec();
        qi[6 * 512 + h * 128..][..128].copy_from_slice(&first);
    }
    let (at_om, at_sel) = (ROWS * 512, ROWS * 520);
    let awb = gpu
        .create_buffer(u64::from(at_sel + ROWS * TOPK as u32) * 4)
        .expect("work");
    let mirror = gpu.create_buffer(keys.len() as u64 * 4).expect("mirror");
    let packed = gpu.create_buffer(coarse::bytes(CONTEXT)).expect("packed");
    let scores = gpu
        .create_buffer(u64::from(ROWS + 1) * u64::from(CONTEXT) * 4)
        .expect("scores");
    gpu.write_f32(awb, 0, &qi).expect("queries");
    gpu.write_f32(awb, u64::from(at_om), &om).expect("weights");
    gpu.write_f32(mirror, 0, &keys).expect("keys");
    let mut pc = [0u32; PC_WORDS];
    pc[5] = CONTEXT - ROWS;
    pc[7] = at_om;
    pc[10] = at_sel;
    let bufs = [packed, awb, mirror, mirror, scores];
    let mut stage = |gpu: &mut Gpu, (id, g): (String, String), units: u32| {
        let words = kernels.compiler.spirv(&g).expect("translate");
        let pipe = gpu.pipeline(&id, &words).expect("pipeline");
        let w = work("index".into(), pipe, bufs, pc, 1, units, 1e-9, true);
        submit(
            gpu,
            Piece {
                cut: Cut::Units,
                ..Piece::plain(w, Live::Fixed(units))
            },
        );
    };
    let source = coarse::pack_source(&key).expect("pack");
    stage(&mut gpu, source, CONTEXT / coarse::BLOCK);
    let source = coarse::largest_source(&key).expect("largest");
    stage(&mut gpu, source, 1);
    let got = gpu
        .read_u32(packed, 0, keys.len() / 2)
        .expect("packed keys");
    let want: Vec<u32> = keys
        .chunks(2)
        .map(|v| u32::from(f2h(v[0])) | u32::from(f2h(v[1])) << 16)
        .collect();
    assert_eq!(got, want, "packed keys");

    let mut exact = Vec::new();
    for r in 0..ROWS as usize {
        let seen = CONTEXT as usize - ROWS as usize + r + 1;
        let (q, w) = (&qi[r * 512..][..512], &om[r * 8..][..4]);
        let seen_keys = &keys[..seen * 128];
        let s: Vec<f32> = seen_keys.chunks(128).map(|k| score_ref(q, w, k)).collect();
        let eps = twin::bound(q, w, seen_keys);
        // As far off as the bound allows, in both directions.
        let c: Vec<f32> = s
            .iter()
            .enumerate()
            .map(|(i, v)| match i % 3 {
                0 => v + 0.95 * eps,
                1 => v - 0.95 * eps,
                _ => *v,
            })
            .collect();
        gpu.write_f32(scores, u64::from(r as u32 * CONTEXT), &c)
            .expect("coarse scores");
        exact.push(s);
    }
    let source = coarse::select_source(&key, Some(ROWS), CONTEXT).expect("select");
    stage(&mut gpu, source, ROWS);
    let again = gpu
        .read_u32(scores, u64::from(ROWS * CONTEXT), ROWS as usize)
        .expect("counts");
    println!("scored again: {again:?}");
    for (r, s) in exact.iter().enumerate() {
        let list = gpu
            .read_u32(awb, u64::from(at_sel) + (r * TOPK) as u64, TOPK)
            .expect("list");
        assert_eq!(list, select_reference(s, TOPK), "row {r}");
    }
    // Both paths ran.
    assert!(again.contains(&u32::MAX), "no row took the exact path");
    assert!(
        again.iter().any(|n| *n > 0 && *n < 1024),
        "no row was sieved"
    );
    assert_eq!(gpu.guard_faults(), 0);
}

/// Rows beyond the kept scores: floors from the lists of earlier rows, bits, the exact
/// selection among them. Once with lists that fit, once with lists of nothing visible, where
/// every position stays and the floors are raised. The host stands in for the coarse scores,
/// as far off as the bound allows.
#[test]
fn bits_of_long_rows_give_the_exact_lists() {
    const LONG: u32 = 32_768;
    let Some((mut gpu, mut kernels)) = common::gpu("index_long") else {
        return;
    };
    let shape = AttnShape::NANO;
    let key = PfAttnKey {
        kernel: PfAttnKernel::Select,
        context: LONG,
        shape,
        strict: true,
    };
    let mut keys = synth::random_vec(LONG as usize * 128, 1.0, 31);
    for i in (0..LONG as usize - 1).step_by(3) {
        keys.copy_within(i * 128..(i + 1) * 128, (i + 1) * 128);
    }
    let qi = synth::random_vec(ROWS as usize * 512, 1.0, 32);
    let mut om: Vec<f32> = synth::random_vec(ROWS as usize * 8, 1.0, 33)
        .iter()
        .map(|v| v.abs() + 0.1)
        .collect();
    // All scores zero: every position ties.
    om[7 * 8..7 * 8 + 4].fill(0.0);
    let base = LONG - ROWS;
    let exact: Vec<Vec<f32>> = (0..ROWS as usize)
        .map(|r| {
            let seen = &keys[..(base as usize + r + 1) * 128];
            let (q, w) = (&qi[r * 512..][..512], &om[r * 8..][..4]);
            seen.chunks(128).map(|k| score_ref(q, w, k)).collect()
        })
        .collect();
    let (at_om, at_sel) = (ROWS * 512, ROWS * 520);
    let awb = gpu
        .create_buffer(u64::from(at_sel + GROUP * TOPK as u32) * 4)
        .expect("work");
    let mirror = gpu.create_buffer(keys.len() as u64 * 4).expect("mirror");
    let packed = gpu.create_buffer(coarse::bytes(LONG)).expect("packed");
    let bits = gpu
        .create_buffer(coarse::scores_bytes(GROUP, LONG, 4096))
        .expect("bits");
    let long: Vec<_> = coarse::long_bytes(LONG, 1, shape.topk)
        .iter()
        .map(|b| gpu.create_buffer(*b).expect("long"))
        .collect();
    let [scratch, union, map, floors, _] = long[..] else {
        panic!("buffers");
    };
    gpu.write_f32(awb, 0, &qi).expect("queries");
    gpu.write_f32(awb, u64::from(at_om), &om).expect("weights");
    gpu.write_f32(mirror, 0, &keys).expect("keys");
    let mut pc = [0u32; PC_WORDS];
    pc[5] = base;
    pc[7] = at_om;
    pc[10] = at_sel;
    let mut stage_with = |gpu: &mut Gpu, (id, g): (String, String), bufs, units, pc, x| {
        let words = kernels.compiler.spirv(&g).expect("translate");
        let pipe = gpu.pipeline(&id, &words).expect("pipeline");
        let w = work("index".into(), pipe, bufs, pc, x, units, 1e-9, true);
        submit(
            gpu,
            Piece {
                cut: Cut::Units,
                ..Piece::plain(w, Live::Fixed(units))
            },
        );
    };
    let of = |kind| pick::source(kind, shape, LONG).expect("source");
    macro_rules! stage {
        ($gpu:expr, $source:expr, $bufs:expr, $units:expr $(,)?) => {
            stage_with($gpu, $source, $bufs, $units, pc, 1)
        };
    }
    let own = [packed, awb, mirror, mirror, floors];
    let source = coarse::pack_source(&key).expect("pack");
    stage!(&mut gpu, source, own, LONG / coarse::BLOCK);
    let source = coarse::largest_source(&key).expect("largest");
    stage!(&mut gpu, source, own, 1);

    let words = (LONG / 32) as usize;
    for fits in [true, false] {
        for l in 0..coarse::LISTS {
            let list = if fits {
                select_reference(&exact[l as usize % 4][..base as usize], TOPK)
            } else {
                (0..TOPK as u32).map(|i| base + i).collect()
            };
            let at = at_sel + l * coarse::STRIDE * TOPK as u32;
            gpu.write_u32(awb, u64::from(at), &list).expect("lists");
        }
        let lists = Kind::Union {
            lists: coarse::LISTS,
            stride: coarse::STRIDE,
        };
        stage!(&mut gpu, of(lists), [map, awb, mirror, mirror, union], 1);
        let most = coarse::LISTS * shape.topk;
        let source = of(Kind::Floor { most });
        stage!(
            &mut gpu,
            source,
            [union, awb, mirror, scratch, floors],
            ROWS,
        );
        let mut raised = 0;
        for again in [false, true, true] {
            if again {
                let source = of(Kind::Thin { most: coarse::MOST });
                stage!(&mut gpu, source, [scratch, awb, mirror, floors, bits], ROWS);
            }
            let marks = gpu
                .read_f32(floors, u64::from(GROUP), ROWS as usize)
                .expect("marks");
            let source = coarse::lower_source(&key, again).expect("lower");
            stage!(&mut gpu, source, own, ROWS);
            let floor = gpu.read_f32(floors, 0, ROWS as usize).expect("floors");
            for (r, s) in exact.iter().enumerate() {
                if again && marks[r] == 0.0 {
                    continue;
                }
                // The last row keeps every position whatever its floor: all its scores are zero.
                raised += u32::from(again && r + 1 < exact.len());
                let (q, w) = (&qi[r * 512..][..512], &om[r * 8..][..4]);
                let eps = twin::bound(q, w, &keys[..s.len() * 128]);
                let mut m = vec![0u32; words];
                for (i, v) in s.iter().enumerate() {
                    let c = v + [0.95, -0.95, 0.0][i % 3] * eps;
                    m[i / 32] |= u32::from(c >= floor[r]) << (i % 32);
                }
                gpu.write_u32(bits, (r * words) as u64, &m).expect("bits");
            }
        }
        let source = of(Kind::Pick { most: coarse::MOST });
        stage!(&mut gpu, source, [scratch, awb, mirror, floors, bits], ROWS);
        let marks = gpu
            .read_f32(floors, u64::from(GROUP), ROWS as usize)
            .expect("marks");
        // The row without scores keeps every position: it goes to the kernels without a sieve.
        assert!(marks[7] == 1.0, "{marks:?}");
        let size = coarse::rest_rows(GROUP, LONG, 4096);
        assert_eq!(size, 32);
        let x = LONG.div_ceil(LS_SCORE_TILED);
        let mut with = pc;
        [with[11], with[12], with[13], with[14]] = [ROWS, x, 8, size];
        stage_with(
            &mut gpu,
            of(Kind::Rest),
            [scratch, awb, mirror, floors, bits],
            1,
            with,
            1,
        );
        let counts = gpu
            .read_u32(floors, pick::rest_offset(0, false) / 4, 16)
            .expect("counts");
        assert_eq!(counts[..3], [x, 1, 1]);
        assert_eq!(counts[4..7], [1, ROWS, 1]);
        assert_eq!((counts[8], counts[12]), (0, 0), "a group without rows");
        for (kernel, x, units) in [
            (PfAttnKernel::ScoreTiled(8), x, 1),
            (PfAttnKernel::SelectScan, 1, ROWS),
        ] {
            let key = PfAttnKey { kernel, ..key };
            let source = (key.id(), key.glsl().expect("source"));
            let bufs = [mirror, awb, mirror, mirror, bits];
            stage_with(&mut gpu, source, bufs, units, pc, x);
        }
        let kept: Vec<u32> = (0..ROWS)
            .map(|r| {
                let at = u64::from(r) * u64::from(pick::pick_words());
                gpu.read_u32(scratch, at, 1).expect("count")[0]
            })
            .collect();
        println!("fits {fits}: floors raised {raised}, candidates {kept:?}");
        for (r, s) in exact.iter().enumerate() {
            let list = gpu
                .read_u32(awb, u64::from(at_sel) + (r * TOPK) as u64, TOPK)
                .expect("list");
            assert_eq!(list, select_reference(s, TOPK), "fits {fits} row {r}");
        }
        assert_eq!(raised > 0, !fits, "which rows got a better floor");
    }
    assert_eq!(gpu.guard_faults(), 0);
}
