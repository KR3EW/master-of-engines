//! The screened output head against the full one.
//!
//! `vk_exakt_ende prepare <checkpoint> <rotation> <states.f32> <dir>` (host only) packs the
//! output matrix, builds the screen and checks its bounds; `run <dir> <states.f32>` compares the
//! drawn tokens on a device and times both methods in turn.
use moe_vk::{
    arena::{Arena, ArenaPlan, UploadMode},
    attn::MatRef,
    audit,
    compile::Compiler,
    device::{DeviceConfig, Gpu, RunMode},
    head::{
        Head, HeadMethod, HeadSpec, SampleSpec,
        screen::{ScreenBasis, ScreenData},
    },
    kernelgen::WeightFormat,
    kernels::{CostModel, Kernels},
    pack::PackedMatrix,
    variant5::head::head_logit,
};
use std::path::{Path, PathBuf};
type Res<T> = Result<T, Box<dyn std::error::Error>>;
const D: usize = 3072;

fn floats(p: &Path) -> Res<Vec<f32>> {
    Ok(std::fs::read(p)?
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect())
}

fn words(p: &Path) -> Res<Vec<u32>> {
    Ok(std::fs::read(p)?
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect())
}

fn prepare(a: &[String]) -> Res<()> {
    let [model, basis, states, dir] = a else {
        return Err("prepare <checkpoint> <rotation> <states> <dir>".into());
    };
    let t = std::time::Instant::now();
    let ck = moe_format::MistralCheckpoint::open(model)?;
    let w = ck.weight(&moe_format::TensorKey::OutputHead)?;
    let m = moe_vk::model::pack_recipe(
        &w,
        moe_pack::PackFormat::Int6,
        moe_pack::Recipe::fast_v0().scale_search,
    )?;
    println!(
        "packed {} x {} after {:.0} s",
        m.rows,
        m.cols,
        t.elapsed().as_secs_f64()
    );
    // Either a rotation, or states to compute one from.
    let bytes = std::fs::read(basis)?;
    let basis = if bytes.starts_with(b"MOESCRN1") {
        ScreenBasis::parse(&bytes)?
    } else {
        ScreenBasis::fit(&m, &floats(Path::new(basis))?)?
    };
    println!("rotation after {:.0} s", t.elapsed().as_secs_f64());
    let s = ScreenData::build(&m, &basis)?;
    println!(
        "screen built after {:.0} s, first step {} bytes",
        t.elapsed().as_secs_f64(),
        s.first_bytes()
    );
    let xs = floats(Path::new(states))?;
    let mut bad = 0usize;
    for x in xs.as_chunks::<D>().0.iter().step_by(17) {
        let b = s.bounds(&basis, x);
        let y: Vec<f64> = (0..m.rows as usize)
            .map(|i| f64::from(head_logit(&m, i, x)))
            .collect();
        let top = y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let wrong = b
            .iter()
            .zip(&y)
            .filter(|(b, y)| b[0] < **y || b[1] < **y)
            .count();
        let left = |k: usize| b.iter().filter(|b| b[k] >= top).count();
        let gap = |k: usize| {
            let mut g: Vec<f64> = b.iter().zip(&y).map(|(b, y)| b[k] - y).collect();
            g.sort_by(f64::total_cmp);
            g[g.len() / 2]
        };
        println!(
            "bounds wrong {wrong} left {} / {} slack {:.2} / {:.2}",
            left(0),
            left(1),
            gap(0),
            gap(1)
        );
        bad += wrong;
    }
    let dir = Path::new(dir);
    std::fs::create_dir_all(dir)?;
    std::fs::write(
        dir.join("head6.bin"),
        m.words
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect::<Vec<u8>>(),
    )?;
    std::fs::write(dir.join("screen.bin"), s.to_bytes())?;
    println!(
        "written after {:.0} s, wrong bounds {bad}",
        t.elapsed().as_secs_f64()
    );
    if bad > 0 {
        Err("a bound does not hold".into())
    } else {
        Ok(())
    }
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn run(a: &[String]) -> Res<()> {
    let [dir, states] = a else {
        return Err("run <dir> <states>".into());
    };
    let dir = Path::new(dir);
    let out = PathBuf::from(std::env::var_os("MOE_WERKSTATT_AUS").ok_or("no output directory")?);
    audit::start(&out.join("audit.jsonl"))?;
    let xs = floats(Path::new(states))?;
    let n = xs.len() / D;
    let format = WeightFormat::int_e4m4(6);
    let m = PackedMatrix {
        format,
        rows: 262_144,
        cols: D as u32,
        words: words(&dir.join("head6.bin"))?,
    };
    let screen = ScreenData::from_bytes(&std::fs::read(dir.join("screen.bin"))?)?;
    let mut gpu = Gpu::new(DeviceConfig {
        min_buffer_bytes: 128 << 20,
        budget_s: 0.012,
        abort_s: 0.3,
        max_abort_s: Some(0.3),
        fence_timeout_s: 0.3,
        submission_guard: true,
        ..Default::default()
    })?;
    let mut kernels = Kernels::new(std::env::var_os("MOE_VK_CACHE_DIR").map(PathBuf::from));
    let mut plan = ArenaPlan::for_device(gpu.caps())?;
    let e = MatRef::place(&mut plan, "head", &m)?;
    let mut arena = Arena::create(&mut gpu, plan)?;
    arena.upload(
        &mut gpu,
        &mut kernels,
        e.placement,
        &m.bytes(),
        UploadMode::Direct,
    )?;
    let sb = screen.upload(&mut gpu)?;
    let x = gpu.create_buffer(8 * D as u64 * 4)?;
    let cost = CostModel::default();
    let mut bad = 0usize;
    for stage in [1u32, 2, 3, 4, 8] {
        let mut head = Head::new(
            &mut gpu,
            &mut kernels,
            &arena,
            HeadSpec {
                exact: e,
                lowres: None,
                eps: Vec::new(),
                stage,
                cap: 4096,
                strict: true,
                x,
                x_base: 0,
                screen: Some(sb),
                rank: false,
            },
            &cost,
        )?;
        for (name, temperature, min_p) in [
            ("greedy", 0.0, 0.0),
            ("t1", 1.0, 0.0),
            ("t0.7 min_p", 0.7, 0.005),
        ] {
            let (mut same, mut total, mut back) = (0, 0, 0);
            let mut left = Vec::new();
            for round in 0..(2 * n as u32).div_ceil(stage) {
                let ids: Vec<usize> = (0..stage)
                    .map(|r| (round * stage + r) as usize % n)
                    .collect();
                let rows: Vec<f32> = ids
                    .iter()
                    .flat_map(|i| xs[i * D..][..D].iter().copied())
                    .collect();
                gpu.write_f32(x, 0, &rows)?;
                let specs: Vec<SampleSpec> = (0..stage)
                    .map(|r| SampleSpec {
                        temperature,
                        min_p,
                        seed: 77,
                        position: u64::from(round * 8 + r),
                        ..SampleSpec::greedy()
                    })
                    .collect();
                let (full, _) =
                    head.sample(&mut gpu, HeadMethod::Full, &specs, &[], RunMode::Measured)?;
                let (quick, pass) = head.sample(
                    &mut gpu,
                    HeadMethod::Screened,
                    &specs,
                    &[],
                    RunMode::Measured,
                )?;
                back += pass.fallbacks;
                for (f, q) in full.iter().zip(&quick) {
                    total += 1;
                    same += usize::from(
                        f.token.is_some()
                            && f.token == q.token
                            && f.score.to_bits() == q.score.to_bits(),
                    );
                    if q.method == HeadMethod::Screened {
                        left.push(f64::from(q.candidates));
                    }
                }
            }
            bad += total - same;
            println!(
                "TOKENS r{stage} {name}: {same} of {total} equal, {back} to the full head, exact rows median {:.0} max {:.0}",
                median(&mut left),
                left.last().copied().unwrap_or(0.0)
            );
        }
        // Dense: every state in turn, both methods, warm, wall time from submission to fence.
        let mut t = [Vec::new(), Vec::new()];
        for round in 0..48u32 {
            let rows: Vec<f32> = (0..stage)
                .flat_map(|r| {
                    xs[((round * 5 + r) as usize % n) * D..][..D]
                        .iter()
                        .copied()
                })
                .collect();
            gpu.write_f32(x, 0, &rows)?;
            let specs = vec![SampleSpec::greedy(); stage as usize];
            for i in 0..2 {
                let k = (i + round as usize) % 2;
                let method = [HeadMethod::Full, HeadMethod::Screened][k];
                for rep in 0..6 {
                    let (c, p) = head.sample(&mut gpu, method, &specs, &[], RunMode::Measured)?;
                    if rep >= 3 {
                        t[k].push(p.stats.total_s * 1e3);
                    }
                    if c.iter().any(|c| c.token.is_none()) {
                        bad += 1;
                    }
                }
            }
        }
        let [a, b] = &mut t;
        println!(
            "RESULT r{stage} full {:.3} ms, screened {:.3} ms, samples {} / {}",
            median(a),
            median(b),
            a.len(),
            b.len()
        );
        let p90 = b[b.len() * 9 / 10];
        println!(
            "RESULT r{stage} screened p90 {p90:.3} ms, dispatches {} against {}",
            head.dispatches(HeadMethod::Screened),
            head.dispatches(HeadMethod::Full)
        );
        head.free(&mut gpu);
    }
    sb.free(&mut gpu);
    drop(gpu);
    if bad > 0 {
        println!("token mismatch {bad}");
        std::process::exit(2);
    }
    println!("verified");
    Ok(())
}

fn main() -> Res<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    match a.first().map(String::as_str) {
        Some("prepare") => prepare(&a[1..]),
        Some("run") => run(&a[1..]),
        Some("plan") => {
            let mut cc = Compiler::new(std::env::var_os("MOE_VK_CACHE_DIR").map(PathBuf::from));
            for stage in [1, 2, 3, 4, 8] {
                for (id, glsl) in moe_vk::head::screen::kernel_sources(262_144, stage, 4096) {
                    cc.spirv(&glsl).map_err(|e| format!("{id}: {e}"))?;
                }
            }
            println!("kernels {:?}", cc.stats);
            Ok(())
        }
        _ => Err("expected prepare, plan or run".into()),
    }
}
