//! The GDP input product in waves of 32 lanes against the 64 the driver chooses
//! (`write.fast.gdp_waves`), and against the form with shared blocks at eight rows
//! (`write.fast.eight_rows`). The kernels and pipelines are those of the engine, the weights
//! are random. Every arm is compared word for word with the twin on the host first.
//!
//! ```text
//! vk_gdp_waves --run [--rounds 40]     needs MOE_VK_CACHE_DIR or glslc
//! vk_gdp_waves --walk [--sources DIR]  the kernels on a driver that computes nothing
//! ```
//!
//! Lines: `BITS rows arm words wrong`, `TIME rows arm round us`, `DONE`.

use std::error::Error;
use std::path::PathBuf;

use moe_twin::trunk::{GdpShape, conv_ref};
use moe_vk::device::{Cmd, PipelineId, WALK_DEVICES, WalkDevice};
use moe_vk::kernelgen::{RowPlan, WeightFormat};
use moe_vk::synth::{random_matrix, random_vec};
use moe_vk::variant::rig::{Dispatch, KernelSrc, Ledger, Span, Step, check_spans, commands};
use moe_vk::variant3::joined_input::{Bits, STRIPS};
use moe_vk::variant3::mixer_input::{self, Tile};
use moe_vk::variant3::search::dense_twin3;
use moe_vk::{DeviceConfig, Gpu, Kernels};

type Fault = Box<dyn Error>;

const WIDTH: u32 = 3072;
const PRODUCT: u32 = 18528;
const CHANNELS: u32 = 16896;
const WINDOW: u32 = CHANNELS * 3;
const GATE: u32 = 512;
const DOWN: u32 = 768;
const LATENT: u32 = GATE + DOWN;
/// Rows of the largest pass.
const MOST: u32 = 8;
const SHORTCUT_IN: u32 = MOST * WIDTH;
const OUT: u32 = 2 * SHORTCUT_IN;
const LATENT_OUT: u32 = OUT + MOST * PRODUCT;
const END: u32 = LATENT_OUT + MOST * LATENT;
const TAPS: u32 = 4 * CHANNELS;
/// Copies of the weights, so that no run finds those of the run before in a cache.
const COPIES: u32 = 4;
const BLANK: u32 = 0x7fc0_0000;

struct Arm {
    name: &'static str,
    tile: Tile,
    src: KernelSrc,
}

fn arms(rows: u32) -> Result<Vec<Arm>, Fault> {
    let usual = Tile {
        tile: 8,
        part: rows.min(4),
        shortcut: true,
        quad: false,
        w32: false,
    };
    let mut tiles = vec![("std", usual), ("w32", Tile { w32: true, ..usual })];
    if rows == MOST {
        let shared = Tile {
            tile: 4,
            part: rows,
            quad: true,
            ..usual
        };
        tiles.push(("quad8", shared));
    }
    tiles
        .into_iter()
        .map(|(name, tile)| {
            let src = mixer_input::kernel(rows, true, tile, Bits::FAST)?;
            Ok(Arm { name, tile, src })
        })
        .collect()
}

const ROWS: [u32; 4] = [2, 3, 4, 8];

fn walk(sources: Option<PathBuf>) -> Result<(), Fault> {
    let to = &WALK_DEVICES[0];
    moe_vk::null_driver::enable(*to);
    let mut gpu = Gpu::new(DeviceConfig {
        cache_walk: Some(WalkDevice::from_name(to.name)?),
        ..Default::default()
    })?;
    gpu.begin_cache_walk()?;
    let mut kernels = Kernels::new(std::env::var_os("MOE_VK_CACHE_DIR").map(Into::into));
    kernels.compiler.record_sources();
    let mut pipelines = 0;
    for rows in ROWS {
        for a in arms(rows)? {
            mixer_input::pipeline(&mut gpu, &mut kernels, &a.src, a.tile)?;
            pipelines += 1;
            println!("KERNEL {rows} {} {}", a.name, a.src.id);
        }
    }
    let list = kernels.compiler.recorded_sources();
    if let Some(dir) = sources {
        std::fs::create_dir_all(&dir)?;
        for k in &list {
            std::fs::write(dir.join(format!("{}.glsl", k.module)), &k.glsl)?;
        }
    }
    println!("WALK {pipelines} pipelines, {} modules", list.len());
    Ok(())
}

fn run(rounds: usize) -> Result<(), Fault> {
    let four = WeightFormat::int_e4m4;
    let words = |bits: u8, rows: u32| four(bits).row_words(WIDTH) * rows;
    let (pw, gw, dw) = (words(4, PRODUCT), words(8, GATE), words(5, DOWN));
    let peak = 4 * u64::from((pw + gw + dw) * COPIES + END + 9 * WINDOW + TAPS + 128);
    assert!(peak < 256 << 20);
    let mut kernels = Kernels::new(std::env::var_os("MOE_VK_CACHE_DIR").map(Into::into));
    let mut gpu = Gpu::new(DeviceConfig {
        budget_s: 0.09,
        abort_s: 0.3,
        max_abort_s: Some(0.3),
        fence_timeout_s: 0.3,
        submission_guard: true,
        min_buffer_bytes: 128 << 20,
        ..Default::default()
    })?;
    // Without the choice both arms would be the same pipeline.
    if !gpu
        .subgroup_size_range()
        .is_some_and(|(lo, hi)| lo <= 32 && 64 <= hi)
    {
        return Err("the device does not offer waves of 32 and of 64 lanes".into());
    }
    gpu.enable_timestamps(2)?;
    let mut ledger = Ledger {
        limit: peak,
        ..Ledger::search()
    };
    let mut alloc = |n: u32| ledger.create(&mut gpu, u64::from(n) * 4, false);
    let control = alloc(8)?;
    let product = alloc(COPIES * pw)?;
    let shortcut = alloc(COPIES * (gw + dw))?;
    let floats = alloc(END)?;
    let taps_at = alloc(TAPS + 32)?;
    let windows = alloc(WINDOW * 9)?;
    let x = random_vec(SHORTCUT_IN as usize, 0.75, 100);
    let z = random_vec(SHORTCUT_IN as usize, 0.6, 200);
    let taps = random_vec(TAPS as usize, 0.5, 300);
    let mut window = random_vec(WINDOW as usize, 0.25, 400);
    let p = random_matrix(four(4), PRODUCT, WIDTH, 101);
    let g = random_matrix(four(8), GATE, WIDTH, 102);
    let d = random_matrix(four(5), DOWN, WIDTH, 103);
    for c in 0..COPIES {
        gpu.write_u32(product, u64::from(c * pw), &p.words)?;
        gpu.write_u32(shortcut, u64::from(c * (gw + dw)), &g.words)?;
        gpu.write_u32(shortcut, u64::from(c * (gw + dw) + gw), &d.words)?;
    }
    gpu.write_f32(floats, 0, &x)?;
    gpu.write_f32(floats, SHORTCUT_IN.into(), &z)?;
    gpu.write_f32(taps_at, 0, &taps)?;
    let interleave = |w: &[f32]| -> Vec<f32> {
        (0..WINDOW as usize)
            .map(|i| w[i / 3 + i % 3 * CHANNELS as usize])
            .collect()
    };
    gpu.write_f32(windows, 0, &interleave(&window))?;
    // What the twin on the host computes, row by row; the convolution takes them in order.
    let mut expected = vec![BLANK; END as usize];
    let mut history: Vec<u32> = Vec::new();
    for (m, input, base, stride) in [
        (&p, &x, OUT, PRODUCT),
        (&g, &z, LATENT_OUT, LATENT),
        (&d, &z, LATENT_OUT + GATE, LATENT),
    ] {
        let raw = dense_twin3(m, RowPlan::WIDE, input, MOST as usize);
        for (n, row) in raw.chunks_exact(m.rows as usize).enumerate() {
            let mut values = row.to_vec();
            if base == OUT {
                values = conv_ref(&GdpShape::NANO, &taps, row, &mut window);
                history.extend(interleave(&window).into_iter().map(f32::to_bits));
                let a = n as u32;
                let link = [a.wrapping_sub(1), a * WINDOW, (a + 1) * WINDOW, 0];
                gpu.write_u32(taps_at, u64::from(TAPS + 4 * a), &link)?;
            }
            for (j, v) in values.iter().enumerate() {
                expected[base as usize + n * stride as usize + j] = v.to_bits();
            }
        }
    }
    for rows in ROWS {
        gpu.write_u32(control, 0, &[1, 1, 1, 0, 1, rows, 0, 0])?;
        let arms = arms(rows)?;
        let pipes = arms
            .iter()
            .map(|a| mixer_input::pipeline(&mut gpu, &mut kernels, &a.src, a.tile))
            .collect::<Result<Vec<PipelineId>, _>>()?;
        let go = |gpu: &mut Gpu, k: usize, strips: u32, copy: u32| -> Result<(f64, f64), Fault> {
            let at = copy * (gw + dw);
            let mut pc = [0; 16];
            pc[1..8].copy_from_slice(&[PRODUCT, copy * pw, at, 0, WIDTH, OUT, PRODUCT]);
            pc[10] = TAPS;
            pc[12..16].copy_from_slice(&[at + gw, SHORTCUT_IN, LATENT_OUT, LATENT]);
            let dispatch = Dispatch {
                kernel: k,
                buffers: [control, product, shortcut, floats, taps_at, windows],
                pc,
                grid: [arms[k].tile.width(), strips, 1],
            };
            let spans = [
                Span::read(0, 0, 8),
                Span::read(1, 0, u64::from((copy + 1) * pw)),
                Span::read(2, 0, u64::from(at + gw + dw)),
                Span::write(3, 0, END.into()),
                Span::read(3, 0, OUT.into()),
                Span::read(4, 0, u64::from(TAPS + 4 * rows)),
                Span::write(5, 0, u64::from((rows + 1) * WINDOW)),
            ];
            check_spans(gpu, &dispatch, &spans, "mixer input")?;
            let mut list = vec![
                Cmd::ResetTimestamps { first: 0, count: 2 },
                Cmd::Timestamp { query: 0 },
            ];
            let steps = vec![Step::Dispatch(dispatch), Step::Barrier];
            list.extend(commands(&[steps], &pipes)?);
            list.push(Cmd::Timestamp { query: 1 });
            let longest = gpu.run_once(&[list])?.longest_s;
            let ticks = gpu.read_timestamps(0, 2)?;
            let s = (ticks[1] - ticks[0]) as f64 * gpu.timestamp_period_ns() * 1e-9;
            Ok((longest, s))
        };
        for (k, arm) in arms.iter().enumerate() {
            // From one strip on, so that nothing long is sent before its time is known.
            let mut strips = 1;
            while strips < STRIPS {
                if 2.0 * go(&mut gpu, k, strips, 0)?.0 >= 0.09 {
                    return Err("a launch grows too long".into());
                }
                strips = (2 * strips).min(STRIPS);
            }
            let (mut words, mut wrong) = (0u64, 0u64);
            for copy in 0..COPIES {
                gpu.write_u32(floats, OUT.into(), &vec![BLANK; (END - OUT) as usize])?;
                gpu.write_u32(windows, WINDOW.into(), &vec![BLANK; history.len()])?;
                go(&mut gpu, k, STRIPS, copy)?;
                let got = gpu.read_u32(floats, 0, END as usize)?;
                let past = gpu.read_u32(windows, WINDOW.into(), history.len())?;
                for (from, width, a, b) in [
                    (LATENT_OUT, LATENT, &got, &expected),
                    (OUT, PRODUCT, &got, &expected),
                    (0, WINDOW, &past, &history),
                ] {
                    for i in 0..(MOST * width) as usize {
                        // Rows the pass does not have stay as they were.
                        let live = i < (rows * width) as usize;
                        let want = if live { b[from as usize + i] } else { BLANK };
                        words += 1;
                        wrong += u64::from(a[from as usize + i] != want);
                    }
                }
            }
            println!("BITS {rows} {} {words} {wrong}", arm.name);
            if wrong != 0 {
                return Err(format!("{}: wrong words", arm.src.id).into());
            }
        }
        let n = arms.len();
        for round in 0..rounds {
            for j in 0..n {
                // Every arm goes first equally often, there and back.
                let j = if round % 2 == 1 { n - 1 - j } else { j };
                let k = (j + round / 2) % n;
                let copy = (2 * round) as u32 % COPIES;
                // Two of each, the second counts: the first settles the clock.
                go(&mut gpu, k, STRIPS, copy)?;
                let (_, s) = go(&mut gpu, k, STRIPS, copy + 1)?;
                println!("TIME {rows} {} {round} {:.3}", arms[k].name, s * 1e6);
            }
        }
    }
    println!("DONE");
    Ok(())
}

fn main() -> Result<(), Fault> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let value = |name: &str| {
        let at = args.iter().position(|a| a == name)?;
        args.get(at + 1).cloned()
    };
    match args.first().map(String::as_str) {
        Some("--walk") => walk(value("--sources").map(Into::into)),
        Some("--run") => run(value("--rounds").map_or(Ok(40), |n| n.parse())?),
        _ => Err("use --run or --walk".into()),
    }
}
