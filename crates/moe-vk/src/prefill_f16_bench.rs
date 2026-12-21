//! Measurements of the kernels of the class `DeviceF16` as the prefill path
//! runs them (its bindings, launch geometry and tails), with the check of
//! sampled outputs against the bound of the class.

use serde_json::{Value, json};

use super::check::{Tail, Totals, check_output};
use super::{
    DENSE, DENSE_WH, DENSE_WHX, DenseIo, cvt_glsl, cvtx_glsl, dense_glsl, dense_glsl_opts,
    dense_stage, expert_glsl, pipeline,
};
use crate::device::{BufferId, Gpu, PC_WORDS};
use crate::error::Result;
use crate::kernelgen::WeightFormat;
use crate::kernels::Kernels;
use crate::prefill::kern::PfEpilogue;
use crate::prefill::ops::{Cut, Live, PfCost, Piece, work};
use crate::prefill::plan::{Group, Recorded, no_hook, plan};
use crate::pvariant::rig as prig;
use crate::seq::Stage;
use moe_twin::expert::ExpertShape;
use moe_twin::pvariant::fp16;

/// Runs one stage `rounds + 1` times (the first warms) in submissions of at
/// most `budget_s`; median seconds of the rounds and the longest
/// submission.
fn timed(
    gpu: &mut Gpu,
    stage: Stage,
    units: u32,
    rows: u32,
    rounds: usize,
    budget_s: f64,
) -> Result<(f64, f64)> {
    let piece = Piece {
        cut: Cut::Units,
        ..Piece::plain(stage, Live::Fixed(units))
    };
    let planned = plan(
        &[Group {
            label: "f16 bench".into(),
            pieces: vec![piece],
        }],
        rows,
        budget_s,
        1e-5,
    )?;
    let rec = Recorded::record(gpu, planned, 1e-5)?;
    let mut times = Vec::new();
    let mut longest = 0f64;
    let r = (|| -> Result<()> {
        for i in 0..=rounds {
            let s = rec.run(gpu, rows, &mut no_hook)?;
            longest = longest.max(s.longest_s);
            if i > 0 {
                times.push(s.seconds.iter().sum::<f64>());
            }
        }
        Ok(())
    })();
    rec.free(gpu);
    r?;
    times.sort_by(f64::total_cmp);
    Ok((times.get(times.len() / 2).copied().unwrap_or(0.0), longest))
}

fn free(gpu: &mut Gpu, bufs: &[BufferId]) {
    for b in bufs {
        gpu.destroy_buffer(*b);
    }
}

/// A dense form of the measurements.
#[derive(Debug, Clone, Copy)]
pub struct DenseForm {
    /// Name.
    pub name: &'static str,
    /// Weight format.
    pub format: WeightFormat,
    /// Matrix rows.
    pub rows: u32,
    /// Matrix columns.
    pub cols: u32,
}

/// The dense forms of Mistral 5 Nano's trunk the search measured.
pub const DENSE_FORMS: [DenseForm; 3] = [
    DenseForm {
        name: "trunk-9216x3072-fp8",
        format: WeightFormat::FP8,
        rows: 9216,
        cols: 3072,
    },
    DenseForm {
        name: "gdp-proj-18528x3072-bf16",
        format: WeightFormat::BF16,
        rows: 18528,
        cols: 3072,
    },
    DenseForm {
        name: "gdp-out-3072x1536-bf16",
        format: WeightFormat::BF16,
        rows: 3072,
        cols: 1536,
    },
];

/// Measures the dense kernel on a form for every chunk size and checks
/// sampled outputs (plain and with the activation tail) against the bound.
pub fn dense(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    form: &DenseForm,
    chunks: &[u32],
    rounds: usize,
    budget_s: f64,
) -> Result<Value> {
    let tmax = chunks.iter().copied().max().unwrap_or(512);
    let m = crate::synth::random_matrix(form.format, form.rows, form.cols, 0x0d0e_0001);
    let x = crate::synth::random_vec((tmax * form.cols) as usize, 1.0, 0x0d0e_0002);
    let wb = gpu.create_buffer(m.words.len() as u64 * 4)?;
    let xb = match gpu.create_buffer(x.len() as u64 * 4) {
        Ok(b) => b,
        Err(e) => {
            free(gpu, &[wb]);
            return Err(e);
        }
    };
    let yb = match gpu.create_buffer(u64::from(tmax) * u64::from(form.rows) * 4) {
        Ok(b) => b,
        Err(e) => {
            free(gpu, &[wb, xb]);
            return Err(e);
        }
    };
    let params = match gpu.create_buffer(256) {
        Ok(b) => b,
        Err(e) => {
            free(gpu, &[wb, xb, yb]);
            return Err(e);
        }
    };
    let hb16 = match gpu.create_buffer(u64::from(form.rows) * u64::from(form.cols) * 2) {
        Ok(b) => b,
        Err(e) => {
            free(gpu, &[wb, xb, yb, params]);
            return Err(e);
        }
    };
    let xh16 = match gpu.create_buffer(x.len() as u64 * 2) {
        Ok(b) => b,
        Err(e) => {
            free(gpu, &[wb, xb, yb, params, hb16]);
            return Err(e);
        }
    };
    let r = (|| -> Result<Value> {
        gpu.write_u32(wb, 0, &m.words)?;
        gpu.write_f32(xb, 0, &x)?;
        let w16_row = |r: usize| -> Vec<f32> {
            (0..form.cols as usize)
                .map(|c| fp16(m.element(r, c) * m.scale(r, c / 32)))
                .collect()
        };
        let mut out = Vec::new();
        let clamp = moe_twin::expert::EXPERT_CLAMP;
        for (epi, tail) in [
            (PfEpilogue::Store, Tail::Plain),
            (
                PfEpilogue::Act {
                    clamp_bits: clamp.to_bits(),
                },
                Tail::Act(clamp),
            ),
        ] {
            let (id, glsl) = dense_glsl(&DENSE, form.format, form.cols, &epi)?;
            let pipe = pipeline(gpu, kernels, &id, &glsl, DENSE.subgroup)?;
            for &chunk in chunks {
                // Only the plain tail is timed at every size.
                if tail != Tail::Plain && chunk != tmax {
                    continue;
                }
                let io = DenseIo {
                    x: xb,
                    x_base: 0,
                    x_stride: form.cols,
                    y: yb,
                    y_base: 0,
                    y_stride: form.rows,
                    epi_pc: [0; 5],
                    params,
                    max_rows: chunk,
                };
                let flops = 2.0 * f64::from(form.rows) * f64::from(form.cols) * f64::from(chunk);
                let cost = PfCost {
                    flops_per_s: 2e12,
                    ..PfCost::default()
                };
                let stage = dense_stage(
                    form.name.into(),
                    pipe,
                    &DENSE,
                    wb,
                    0,
                    form.rows,
                    0,
                    form.cols,
                    &cost,
                    &io,
                    true,
                );
                let units = form.rows.div_ceil(DENSE.tm());
                let (s, longest) = timed(gpu, stage, units, chunk, rounds, budget_s)?;
                // Check: 48 rows of the chunk x 64 matrix rows.
                let y = gpu.read_f32(yb, 0, (chunk * form.rows) as usize)?;
                let mut v = Vec::new();
                for j in 0..64u32 {
                    let r = (u64::from(j) * u64::from(form.rows) / 64) as usize;
                    let w = w16_row(r);
                    for n in (0..chunk as usize).step_by((chunk as usize / 48).max(1)) {
                        let xr = &x[n * form.cols as usize..][..form.cols as usize];
                        v.push(check_output(
                            &w,
                            xr,
                            tail,
                            0.0,
                            y[n * form.rows as usize + r],
                        ));
                    }
                }
                let mut t = Totals::default();
                t.add(form.name, &v);
                // The same product from weights converted to FP16 first,
                // with the tail through workgroup memory (the first form)
                // and straight to memory, and with FP16 activations: time,
                // and the same bits as the decode in the kernel.
                let wh = if tail == Tail::Plain {
                    let (cid, cg) = cvt_glsl(form.format, form.cols)?;
                    let cpipe = pipeline(gpu, kernels, &cid, &cg, 0)?;
                    let mut pc = [0u32; PC_WORDS];
                    pc[1] = form.rows;
                    let lanes = form.rows * (form.cols / 32);
                    let cstage = work(
                        "convert".into(),
                        cpipe,
                        [wb, hb16, hb16, params, params],
                        pc,
                        lanes.div_ceil(256),
                        1,
                        1e-3,
                        true,
                    );
                    let (cs, _) = timed(gpu, cstage, 1, chunk, 1, budget_s)?;
                    // Activations to FP16 once.
                    let (xid, xg) = cvtx_glsl()?;
                    let xpipe = pipeline(gpu, kernels, &xid, &xg, 0)?;
                    let n8 = chunk * form.cols / 8;
                    let mut pc = [0u32; PC_WORDS];
                    pc[1] = n8;
                    let xstage = work(
                        "convert x".into(),
                        xpipe,
                        [xb, xb, xh16, params, params],
                        pc,
                        n8.div_ceil(256),
                        1,
                        1e-3,
                        true,
                    );
                    let (xs, _) = timed(gpu, xstage, 1, chunk, 1, budget_s)?;
                    let mut res = serde_json::Map::new();
                    res.insert("convert_s".into(), json!(cs));
                    res.insert("convert_x_s".into(), json!(xs));
                    for (name, v, direct, xbuf) in [
                        ("wh_staged", DENSE_WH, false, xb),
                        ("wh", DENSE_WH, true, xb),
                        ("whx", DENSE_WHX, true, xh16),
                    ] {
                        let (id, glsl) = dense_glsl_opts(&v, form.format, form.cols, &epi, direct)?;
                        let pipe = pipeline(gpu, kernels, &id, &glsl, v.subgroup)?;
                        let io2 = DenseIo { x: xbuf, ..io };
                        let stage = dense_stage(
                            format!("{} {name}", form.name),
                            pipe,
                            &v,
                            hb16,
                            0,
                            form.rows,
                            0,
                            form.cols,
                            &cost,
                            &io2,
                            true,
                        );
                        gpu.write_u32(yb, 0, &vec![0x7fc0_0000; (chunk * form.rows) as usize])?;
                        let (s2, l2) = timed(gpu, stage, units, chunk, rounds, budget_s)?;
                        let y2 = gpu.read_f32(yb, 0, (chunk * form.rows) as usize)?;
                        let differ = y2
                            .iter()
                            .zip(&y)
                            .filter(|(a, b)| a.to_bits() != b.to_bits())
                            .count();
                        res.insert(
                            name.into(),
                            json!({"seconds": s2, "tflops": flops / s2.max(1e-12) / 1e12,
                                "longest_submission_s": l2, "values_differing_from_decode_in_kernel": differ}),
                        );
                    }
                    Value::Object(res)
                } else {
                    Value::Null
                };
                out.push(json!({
                    "form": form.name, "tail": format!("{tail:?}"), "chunk": chunk,
                    "seconds": s, "tflops": flops / s.max(1e-12) / 1e12,
                    "longest_submission_s": longest,
                    "check": t.report(),
                    "weights_fp16_first": wh,
                }));
            }
        }
        Ok(json!(out))
    })();
    free(gpu, &[wb, xb, yb, params, hb16, xh16]);
    r
}

/// Measures the grouped expert kernels (up, then down on the up's outputs)
/// of the class on random routes of `chunk` rows over `experts` experts,
/// and checks sampled outputs against the bound.
#[allow(clippy::too_many_arguments)]
pub fn experts(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    v: &crate::pvariant::f16::F16Variant,
    shape: ExpertShape,
    experts: u32,
    chunk: u32,
    rounds: usize,
    budget_s: f64,
) -> Result<Value> {
    let tile_rows = v.tn();
    let routes = prig::routes(chunk, experts, shape.top_k, tile_rows, 0.3, 0x0e0e_0003);
    let pairs = routes.pairs.len() as u32;
    let tiles = (routes.tiles.len() / 4) as u32;
    let rec = u64::from(shape.record_words()) * 4;
    let x = crate::synth::random_vec((chunk * shape.latent) as usize, 1.0, 77);
    let mut made = Vec::new();
    let r = (|| -> Result<Value> {
        let mut mk = |gpu: &mut Gpu, bytes: u64| -> Result<BufferId> {
            let b = gpu.create_buffer(bytes.max(16))?;
            made.push(b);
            Ok(b)
        };
        let wb = mk(gpu, u64::from(experts) * rec)?;
        let xb = mk(gpu, x.len() as u64 * 4)?;
        let hb = mk(gpu, u64::from(pairs) * u64::from(shape.hidden) * 4)?;
        let zb = mk(gpu, u64::from(pairs) * u64::from(shape.latent) * 4)?;
        let tb = mk(gpu, (routes.tiles.len() + routes.pairs.len()) as u64 * 4)?;
        let params = mk(gpu, 256)?;
        for g in 0..experts.div_ceil(32) {
            let ex = prig::expert_group(shape, g);
            let n = 32.min(experts - g * 32) as usize;
            gpu.write_bytes(
                wb,
                u64::from(g * 32) * rec,
                &crate::synth::expert_bytes(&ex[..n]),
            )?;
        }
        gpu.write_f32(xb, 0, &x)?;
        let mut words = routes.tiles.clone();
        words.extend_from_slice(&routes.pairs);
        gpu.write_u32(tb, 0, &words)?;
        let mut out = serde_json::Map::new();
        out.insert("variant".into(), json!(v.name));
        out.insert("chunk".into(), json!(chunk));
        out.insert("pairs".into(), json!(pairs));
        out.insert("tiles".into(), json!(tiles));
        out.insert("experts_used".into(), json!(routes.experts_used));
        let flops = 2.0 * f64::from(pairs) * f64::from(shape.hidden) * f64::from(shape.latent);
        let computed = f64::from(tiles) * f64::from(tile_rows) / f64::from(pairs.max(1));
        out.insert("computed_rows_per_needed".into(), json!(computed));
        for up in [true, false] {
            let (id, glsl) = expert_glsl(v, &shape, up)?;
            let pipe = pipeline(gpu, kernels, &id, &glsl, v.subgroup)?;
            let mut pc = [0u32; PC_WORDS];
            pc[2] = 0;
            pc[3] = shape.record_words();
            pc[4] = 0;
            pc[5] = if up { shape.latent } else { shape.hidden };
            pc[6] = 0;
            pc[9] = 0;
            pc[10] = routes.tiles.len() as u32;
            let (bx, by) = if up { (xb, hb) } else { (hb, zb) };
            let mrows = if up { shape.hidden } else { shape.latent };
            let per_tile =
                2.0 * f64::from(tile_rows) * f64::from(shape.hidden) * f64::from(shape.latent)
                    / 2e12;
            let stage = work(
                format!("experts {}", if up { "up" } else { "down" }),
                pipe,
                [wb, bx, by, params, tb],
                pc,
                mrows.div_ceil(v.tm()),
                tiles,
                per_tile,
                true,
            );
            let (s, longest) = timed(gpu, stage, tiles, chunk, rounds, budget_s)?;
            // Check 24 pairs x 64 outputs.
            let k = if up { shape.latent } else { shape.hidden } as usize;
            let hv = if up {
                Vec::new()
            } else {
                gpu.read_f32(hb, 0, (pairs * shape.hidden) as usize)?
            };
            let mut v = Vec::new();
            for &p in &prig::sample_pairs(&routes, 24) {
                let e = prig::expert_of(&routes, p);
                let ex = prig::expert_group(shape, e / 32);
                let rows16 = crate::pvariant::f16::expert_rows16(&ex[(e % 32) as usize], up);
                let got = gpu.read_f32(by, u64::from(p) * u64::from(mrows), mrows as usize)?;
                let xin: Vec<f32> = if up {
                    let src = routes.pairs[p as usize] as usize;
                    x[src * k..(src + 1) * k].to_vec()
                } else {
                    hv[p as usize * k..(p as usize + 1) * k].to_vec()
                };
                for j in 0..64u32 {
                    let o = (j * mrows / 64) as usize;
                    let tail = if up {
                        Tail::Act(moe_twin::expert::EXPERT_CLAMP)
                    } else {
                        Tail::Plain
                    };
                    v.push(check_output(
                        &rows16[o * k..(o + 1) * k],
                        &xin,
                        tail,
                        0.0,
                        got[o],
                    ));
                }
            }
            let mut t = Totals::default();
            t.add(if up { "up" } else { "down" }, &v);
            out.insert(
                if up { "up" } else { "down" }.into(),
                json!({"seconds": s, "tflops_needed": flops / s.max(1e-12) / 1e12,
                    "longest_submission_s": longest, "check": t.report()}),
            );
        }
        Ok(Value::Object(out))
    })();
    free(gpu, &made);
    r
}
