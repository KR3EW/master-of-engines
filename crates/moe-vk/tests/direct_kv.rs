//! The kernel behind `prefill.direct_kv` on a device: records packed from scattered stretches and
//! from the mirror, against the rounding of the twin, with runs that begin and end inside a unit
//! and with the runs cut by the planner. Needs no matrix instructions.
//!
//! Needs a device and `glslc` (or a filled `MOE_VK_CACHE_DIR`); skips otherwise.

mod common;

use moe_vk::prefill::f16::attn::direct_kv::{PAGES, Run, pieces, source};
use moe_vk::prefill::f16::attn::f2h;
use moe_vk::prefill::ops::PfCost;
use moe_vk::prefill::plan::{Group, Recorded, no_hook, plan};
use moe_vk::synth;

const KVW: u32 = 512;
const UNTOUCHED: u32 = 0xdead_beef;

#[test]
fn records_are_packed_from_their_pages() {
    let Some((mut gpu, mut kernels)) = common::gpu("direct_kv") else {
        return;
    };
    let (base, new, behind) = (777u32, 40u32, 32u32);
    let mut store = synth::random_vec((1200 * KVW) as usize, 1.0, 31);
    // Numbers that are subnormal or too large in FP16, and both zeros.
    for (i, v) in store.iter_mut().enumerate().step_by(37) {
        *v *= [1e-5, 1e-7, 0.0, -0.0, 7e4, -65_519.0][i / 37 % 6];
    }
    let rows = synth::random_vec((new * KVW) as usize, 1.0, 32);
    let pages = gpu.create_buffer(store.len() as u64 * 4).expect("pages");
    let mirror = gpu
        .create_buffer(u64::from((base + new) * KVW) * 4)
        .expect("mirror");
    let words = (base + new + behind) * KVW / 2;
    let packed = gpu.create_buffer(u64::from(words) * 4).expect("packed");
    gpu.write_f32(pages, 0, &store).expect("records");
    // The earlier rows of the mirror stay zero: whoever reads them there is found out.
    gpu.write_f32(mirror, u64::from(base * KVW), &rows)
        .expect("rows");

    // Where they lie in `store`, by first record: not in the order of the positions.
    let runs: Vec<Run> = [(0u32, 256u32, 900u32), (256, 9, 3), (265, 512, 100)]
        .map(|(first, rows, at)| Run {
            buffer: pages,
            word: at * KVW,
            first,
            rows,
        })
        .to_vec();
    let mut want = Vec::new();
    for r in &runs {
        want.extend_from_slice(&store[r.word as usize..][..(r.rows * KVW) as usize]);
    }
    want.extend_from_slice(&rows);
    let half = |v: &[f32]| u32::from(f2h(v[0])) | u32::from(f2h(v[1])) << 16;
    let mut want: Vec<u32> = want.chunks(2).map(half).collect();
    want.resize(words as usize, UNTOUCHED);

    let (id, glsl) = source(KVW).expect("source");
    let spirv = kernels.compiler.spirv(&glsl).expect("translate");
    let pipe = gpu.pipeline(&id, &spirv).expect("pipeline");
    let last = Run {
        buffer: mirror,
        word: base * KVW,
        first: base,
        rows: new,
    };
    for budget in [1.0, 5e-5] {
        gpu.write_u32(packed, 0, &vec![UNTOUCHED; words as usize])
            .expect("mark");
        let cost = PfCost::default();
        let pieces = pieces(pipe, KVW, &runs, last, packed, mirror, &cost, "layers.0");
        let label = "direct_kv".to_string();
        let planned = plan(&[Group { label, pieces }], new, budget, 1e-6).expect("plan");
        let starts: usize = planned.iter().map(|p| p.stages.len()).sum();
        let rec = Recorded::record(&mut gpu, planned, 1e-6).expect("record");
        let ran = rec.run(&mut gpu, new, &mut no_hook).expect("run");
        rec.free(&mut gpu);
        assert_eq!(ran.dispatches as usize, starts);
        let got = gpu.read_u32(packed, 0, words as usize).expect("read");
        let wrong = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        println!("direct_kv: {starts} dispatches of `{PAGES}` and new rows, {wrong} words differ");
        assert_eq!(wrong, 0, "budget {budget}");
    }
}
