//! The kernels for the formats of `--accuracy close`: wave tiles of FP8 weights against the scalar
//! twin, and the joined input of the mixer with five, six and eight bits against the standard
//! products. Every bit must be the same.
//!
//! Needs a device and `glslc`; skips otherwise.

mod common;

use moe_vk::kernel_choice::StageKernels;
use moe_vk::kernelgen::{RowPlan, WeightFormat};
use moe_vk::mathfn::same_bits;
use moe_vk::synth::{random_matrix, random_vec};
use moe_vk::trunk_ref::forward_ref;
use moe_vk::trunk_run::{Trunk, TrunkOptions};
use moe_vk::trunk_selftest::{SynthTrunk, synthetic_model, synthetic_streams};
use moe_vk::trunkgen::{Epilogue, ProdKey, RT_WORDS, TrunkKey};
use moe_vk::variant::dense::DenseVariant;
use moe_vk::variant::rig::{Dispatch, KernelSrc, Pipelines, Step, submit};
use moe_vk::variant3::joined_input::{self, Bits, STRIPS};
use moe_vk::variant3::mixer_input::{self, Tile};
use moe_vk::{BufferId, CostModel, Gpu, Kernels, RunMode, gdp::PassRow};

#[test]
fn waves_of_fp8_match_the_twin() {
    let Some((mut gpu, mut kernels)) = common::gpu("waves_of_fp8_match_the_twin") else {
        return;
    };
    // The software driver has 8 lanes and gets the standard kernels from the choice.
    let needs = DenseVariant::waves()[0].1.requires();
    if let Some(lacks) = needs.unmet(&gpu.caps().limits()) {
        eprintln!("SKIP waves_of_fp8_match_the_twin: {lacks}");
        return;
    }
    let model = synthetic_model(&SynthTrunk {
        pattern: "-".into(),
        ..SynthTrunk::small()
    })
    .unwrap();
    for (name, wave) in DenseVariant::waves() {
        let forms = [("fp8-e8m0/*".to_owned(), wave)];
        for stage in [2u32, 3, 4, 8] {
            let mut trunk = Trunk::build_tuned(
                &mut gpu,
                &mut kernels,
                &model,
                &TrunkOptions::new(stage),
                &CostModel::default(),
                StageKernels::STANDARD,
                &forms,
            )
            .unwrap();
            trunk.open(&mut gpu, 7).unwrap();
            let mut xs = Vec::new();
            let mut rows = Vec::new();
            for n in 0..stage {
                let x = synthetic_streams(&model, 300 + u64::from(n));
                trunk.write_streams(&mut gpu, n, &x).unwrap();
                xs.push(x);
                rows.push(PassRow {
                    conversation: 7,
                    parent: n.checked_sub(1),
                });
            }
            trunk.forward(&mut gpu, &rows, RunMode::Measured).unwrap();
            for (n, mut x) in xs.into_iter().enumerate() {
                let hidden = forward_ref(&model, &mut x, &mut model.zero_state())[0]
                    .hidden
                    .clone();
                let got = trunk.read_hidden(&gpu, n as u32, hidden.len()).unwrap();
                same(&format!("{name} r{stage} row {n}: inner"), &got, &hidden);
                let got = trunk.read_streams(&gpu, n as u32).unwrap();
                same(&format!("{name} r{stage} row {n}: streams"), &got, &x);
            }
            trunk.free(&mut gpu);
        }
    }
}

fn same(what: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{what}");
    let bad = (0..got.len()).find(|&i| !same_bits(got[i], want[i]));
    if let Some(i) = bad {
        panic!("{what}: first at {i}: {:e} against {:e}", got[i], want[i]);
    }
}

const D: u32 = 3072;
const OUT: u32 = 18_528;
const SIDE: u32 = 1280;
const CHANNELS: u32 = 16_896;
const TAPS: u32 = 4;

struct Launch<'a> {
    gpu: &'a mut Gpu,
    kernels: &'a mut Kernels,
    pipes: Pipelines,
    rows: u32,
    live: u32,
    ctl: BufferId,
    mixer: BufferId,
    side: BufferId,
    work: BufferId,
    params: BufferId,
    windows: BufferId,
    window: Vec<f32>,
}

impl Launch<'_> {
    /// Runs one kernel on fresh outputs: mixer outputs, side outputs and windows.
    fn run(&mut self, k: &KernelSrc, d: Dispatch, units: u32) -> [Vec<f32>; 3] {
        let (inputs, outs) = (u64::from(2 * self.rows * D), self.rows * (OUT + SIDE));
        let mark = vec![0x7FC0_0000; outs as usize];
        self.gpu.write_u32(self.work, inputs, &mark).unwrap();
        self.gpu.write_f32(self.windows, 0, &self.window).unwrap();
        self.gpu
            .write_u32(self.ctl, 0, &[0, 0, 0, 0, units, self.live, 0, 0])
            .unwrap();
        let p = self.pipes.get(self.gpu, self.kernels, k).unwrap();
        submit(self.gpu, &[p], 1, &mut |_| vec![Step::Dispatch(d.clone())]).unwrap();
        let side = inputs + u64::from(self.rows * OUT);
        let read = |b, at, n: u32| self.gpu.read_f32(b, at, n as usize).unwrap();
        [
            read(self.work, inputs, self.live * OUT),
            read(self.work, side, self.live * SIDE),
            read(self.windows, 0, self.window.len() as u32),
        ]
    }
}

#[test]
fn the_joined_input_has_the_bits_of_three_products() {
    let name = "the_joined_input_has_the_bits_of_three_products";
    let Some((mut gpu, mut kernels)) = common::gpu(name) else {
        return;
    };
    if let Some(lacks) = joined_input::NEEDS.unmet(&gpu.caps().limits()) {
        eprintln!("SKIP {name}: {lacks}");
        return;
    }
    let gate = random_matrix(WeightFormat::int_e4m4(8), 512, D, 3);
    for (input, down) in [(4, 5), (5, 8), (6, 8)] {
        let formats = [input, 8, down].map(WeightFormat::int_e4m4);
        let mixer = random_matrix(formats[0], OUT, D, 5);
        let latent = random_matrix(formats[2], 768, D, 7);
        for (rows, live) in [(2, 2), (3, 2), (4, 4), (8, 7)] {
            let buffer = |gpu: &mut Gpu, words: usize| gpu.create_buffer(words as u64 * 4).unwrap();
            let ctl = buffer(&mut gpu, 8);
            let weights = buffer(&mut gpu, mixer.words.len());
            gpu.write_u32(weights, 0, &mixer.words).unwrap();
            let side = buffer(&mut gpu, gate.words.len() + latent.words.len());
            gpu.write_u32(side, 0, &gate.words).unwrap();
            gpu.write_u32(side, gate.words.len() as u64, &latent.words)
                .unwrap();
            let work = buffer(&mut gpu, (rows * (2 * D + OUT + SIDE)) as usize);
            gpu.write_f32(work, 0, &random_vec((2 * rows * D) as usize, 2.0, 11))
                .unwrap();
            // Taps, then the table: every row reads the window its parent wrote.
            let taps = CHANNELS * TAPS;
            let slot = CHANNELS * (TAPS - 1);
            let params = buffer(&mut gpu, (taps + rows * RT_WORDS) as usize);
            gpu.write_f32(params, 0, &random_vec(taps as usize, 0.5, 13))
                .unwrap();
            let table: Vec<u32> = (0..rows)
                .flat_map(|n| [0, n * slot, (n + 1) * slot, 0])
                .collect();
            gpu.write_u32(params, u64::from(taps), &table).unwrap();
            let windows = buffer(&mut gpu, ((rows + 1) * slot) as usize);
            let mut l = Launch {
                window: random_vec(((rows + 1) * slot) as usize, 1.0, 17),
                pipes: Pipelines::default(),
                gpu: &mut gpu,
                kernels: &mut kernels,
                rows,
                live,
                ctl,
                mixer: weights,
                side,
                work,
                params,
                windows,
            };
            // The three standard products, one after the other.
            let (x2, y, z) = (rows * D, 2 * rows * D, rows * (2 * D + OUT));
            let std = |format, epilogue| {
                let key = TrunkKey::Prod(ProdKey {
                    format,
                    cols: D,
                    rows,
                    plan: RowPlan::WIDE,
                    strict: true,
                    epilogue,
                    variant: DenseVariant::Std,
                });
                let glsl = key.glsl().unwrap();
                let TrunkKey::Prod(p) = key else {
                    unreachable!()
                };
                let id = key.id();
                (KernelSrc { id, glsl }, p.rows_per_unit(), key.x_groups())
            };
            let conv = Epilogue::GdpConv {
                channels: CHANNELS,
                taps: TAPS,
            };
            let at_down = gate.words.len() as u32;
            let mut want: Option<[Vec<f32>; 3]> = None;
            for (format, epilogue, weights, base, n, x, out, stride) in [
                (formats[0], conv, l.mixer, 0, OUT, 0, y, OUT),
                (formats[1], Epilogue::Store, l.side, 0, 512, x2, z, SIDE),
                (
                    formats[2],
                    Epilogue::Store,
                    l.side,
                    at_down,
                    768,
                    x2,
                    z + 512,
                    SIDE,
                ),
            ] {
                let (k, per, x_groups) = std(format, epilogue);
                let mut pc = [0u32; 16];
                (pc[1], pc[2], pc[4], pc[5], pc[6], pc[7]) = (n, base, x, D, out, stride);
                (pc[9], pc[10]) = (0, taps);
                let d = Dispatch {
                    kernel: 0,
                    buffers: [l.ctl, weights, l.work, l.work, l.params, l.windows],
                    pc,
                    grid: [x_groups, n.div_ceil(per), 1],
                };
                let got = l.run(&k, d, n.div_ceil(per));
                match &mut want {
                    None => want = Some(got),
                    // Every run starts with fresh outputs: take the part of this product.
                    Some(w) => {
                        let from = (out - z) as usize;
                        for row in 0..live as usize {
                            let at = row * SIDE as usize + from;
                            w[1][at..at + n as usize].copy_from_slice(&got[1][at..at + n as usize]);
                        }
                    }
                }
            }
            let want = want.unwrap();
            let bits = Bits { input, down };
            let tile = |shortcut| Tile {
                tile: 8,
                part: rows.min(4),
                shortcut,
                quad: false,
            };
            let (alone, joint) = (tile(false), tile(true));
            for (k, width, shortcut) in [
                (
                    joined_input::kernel(rows, true, bits),
                    joined_input::WIDTH,
                    true,
                ),
                (
                    mixer_input::kernel(rows, true, joint, bits),
                    joint.width(),
                    true,
                ),
                (
                    mixer_input::kernel(rows, true, alone, bits),
                    alone.width(),
                    false,
                ),
            ] {
                let k = k.unwrap();
                let mut pc = [0u32; 16];
                (pc[1], pc[5], pc[6], pc[7], pc[10]) = (OUT, D, y, OUT, taps);
                (pc[12], pc[13], pc[14], pc[15]) = (at_down, x2, z, SIDE);
                let d = Dispatch {
                    kernel: 0,
                    buffers: [l.ctl, l.mixer, l.side, l.work, l.params, l.windows],
                    pc,
                    grid: [width, STRIPS, 1],
                };
                let got = l.run(&k, d, STRIPS);
                same(&format!("{} outputs", k.id), &got[0], &want[0]);
                same(&format!("{} windows", k.id), &got[2], &want[2]);
                if shortcut {
                    same(&format!("{} side", k.id), &got[1], &want[1]);
                }
            }
            for b in [ctl, weights, side, work, params, windows] {
                gpu.destroy_buffer(b);
            }
        }
    }
}
