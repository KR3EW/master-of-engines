use super::super::{kern::PfKey, ops::pipeline};
use super::*;
/// Optional residual write and feed-forward read.
#[path = "prefill_stream.rs"]
pub mod stream;
use crate::device::{Cmd, Gpu, GridSrc, PC_WORDS};
use crate::kernels::Kernels;
use crate::variant::rig::{Dispatch, Ledger, Span, check_spans};

pub(crate) fn source(id: &str, eps: u32) -> String {
    let extensions = concat!(
        "#version 450\n",
        "#extension GL_KHR_shader_subgroup_basic : require\n",
        "#extension GL_KHR_shader_subgroup_quad : require\n",
        "#extension GL_EXT_control_flow_attributes : require"
    );
    let mut s = header(256, true, id).replacen("#version 450", extensions, 1);
    offsets(&mut s, &GdpShape::NANO);
    hexdef(&mut s, "M_KEY_EPS", moe_twin::trunk::GDP_KEY_EPS);
    hexdef(&mut s, "M_INV_SQRT_DK", 1.0 / 128f32.sqrt());
    hexdef(&mut s, "M_EPS", f32::from_bits(eps));
    s.push_str(&mathfn::glsl());
    s.push_str(include_str!("prefill_eight.comp"));
    s
}

/// Validate the device before loading weights.
pub fn check_device(gpu: &Gpu) -> Result<()> {
    let c = gpu.caps();
    if c.max_shared_memory_size < 32768
        || c.max_work_group_invocations < 256
        || c.max_work_group_size[0] < 256
        || c.subgroup_size < 4
        || !quad_support()
    {
        return Err(Error::Plan(
            "GDP eight needs 32 KiB shared memory, 256 threads and subgroup quads".into(),
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn piece(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    label: &str,
    shape: GdpShape,
    eps: f32,
    at: &super::super::gdpconv::ConvStages,
    params: u32,
    z: u32,
    gate: (u32, u32),
    cost: &super::super::ops::PfCost,
) -> Result<super::super::ops::Piece> {
    use super::super::ops::{Cut, Live, Piece, work};
    check_device(gpu)?;
    if shape != GdpShape::NANO {
        return Err(Error::Plan("GDP eight: Nano only".into()));
    }
    let pipe = pipeline(gpu, kernels, &PfKey::GdpEight(eps.to_bits()))?;
    let pc = [
        0,
        at.proj.0,
        at.proj.1,
        params,
        at.src_slot,
        z,
        gate.0,
        gate.1,
        at.dst_slot,
        at.snap_base,
        0,
        at.rows,
        at.taps,
        at.window,
        0,
        0,
    ];
    Ok(Piece {
        stage: work(
            format!("{label} GDP eight"),
            pipe,
            [at.pool, at.work, at.work, at.params, at.work],
            pc,
            1,
            shape.heads,
            0.0,
            true,
        ),
        cut: Cut::Rows,
        live: Live::Fixed(shape.heads),
        row_seconds: cost.gdp_row_s.max(40e-6),
        weight_bytes: 0,
        macs_per_row: 0,
    })
}

use moe_twin::trunk::{GdpLayerData, conv_ref, gdp_state_ref};
use serde_json::json;

fn verify(label: &str, got: &[f32], want: &[f32]) -> Result<()> {
    if got.len() != want.len() {
        return Err(Error::Check(format!("{label} length")));
    }
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        if a.to_bits() != b.to_bits() {
            return Err(Error::Check(format!("{label}[{i}] {a} not {b}")));
        }
    }
    Ok(())
}

/// Checked, deterministic A/B. The caller owns the guarded device.
pub fn probe(gpu: &mut Gpu, kernels: &mut Kernels, short: bool) -> Result<()> {
    check_device(gpu)?;
    let mut ledger = Ledger {
        limit: 7 << 30,
        ..Ledger::search()
    };
    let shape = GdpShape::NANO;
    let width = shape.channels();
    let mut ladder = vec![
        (1, 1, vec![0]),
        (2, 2, vec![0]),
        (4, 4, vec![0]),
        (3, 3, vec![2]),
        (5, 5, vec![4]),
        (6, 6, vec![5]),
        (7, 7, vec![6]),
        (13, 7, vec![7]),
        (26, 7, vec![13]),
    ];
    for n in [8, 16, 32, 64, 128, 256, 512, 1024, 2048] {
        if !short || n <= 16 {
            ladder.push((n, n, Vec::new()));
        }
    }
    for (rows, segment, snaps) in ladder {
        let case = LayerCase::random(shape, rows, 137, &snaps);
        let taps = crate::synth::random_vec((4 * width) as usize, 0.5, 17);
        let init = GdpLayerData {
            window: crate::synth::random_vec((3 * width) as usize, 1.0, 18),
            z: case.z0.clone(),
        };
        let mut state = init.clone();
        let params = case.params();
        let mut output = Vec::new();
        let mut saved = Vec::new();
        for (n, row) in case
            .proj
            .chunks_exact(LayerCase::proj_stride(&shape) as usize)
            .enumerate()
        {
            let y = conv_ref(&shape, &taps, row, &mut state.window);
            output.extend(gdp_state_ref(&shape, 1e-5, &params, &y, &mut state.z));
            if snaps.contains(&(n as u32)) {
                saved.push(state.clone());
            }
        }
        saved.insert(0, state);
        let mut rig = LayerRig::new(gpu, &case, &mut ledger)?;
        let tap = rig.pb + shape.gate_len() + 2 * shape.heads;
        let large = ledger.create(gpu, u64::from(tap + 4 * width) * 4, false)?;
        ledger.destroy(gpu, rig.params);
        rig.params = large;
        let (keys, cmds) = rig.commands(
            gpu,
            kernels,
            &case,
            GdpKernel::Seq(PLAN_L4_G8_AHEAD),
            segment,
        )?;
        rig.check(gpu, &case, &keys, &cmds)?;
        let buffers = [
            rig.ctl,
            rig.pool.buffer,
            rig.work,
            rig.work,
            rig.params,
            rig.work,
        ];
        let mut programs = [Vec::new(), Vec::new()];
        for (variant, program) in programs.iter_mut().enumerate() {
            let key = if variant == 0 {
                PfKey::Conv {
                    channels: width,
                    taps: 4,
                }
            } else {
                PfKey::GdpEight(1e-5f32.to_bits())
            };
            let pipe = pipeline(gpu, kernels, &key)?;
            let window = rig.pool.window_offset(0);
            let dst = rig.pool.slot_base(1);
            for first in (0..rows).step_by(segment as usize) {
                let n = segment.min(rows - first);
                let pc: [u32; PC_WORDS] = if variant == 0 {
                    [
                        0, 0, rig.stride, tap, 0, dst, 0, window, 0, 0, first, n, 0, 0, 0, 0,
                    ]
                } else {
                    [
                        0,
                        0,
                        rig.stride,
                        rig.pb,
                        0,
                        rig.pool.z_offset(0),
                        rig.gate.0,
                        rig.gate.1,
                        dst,
                        0,
                        first,
                        n,
                        tap,
                        window,
                        0,
                        0,
                    ]
                };
                let grid = [
                    1,
                    if variant == 0 {
                        width.div_ceil(64)
                    } else {
                        shape.heads
                    },
                    1,
                ];
                let end = u64::from((first + n - 1) * rig.stride);
                let mut spans = if variant == 0 {
                    vec![
                        Span::read(0, 0, 8),
                        Span::read(4, 0, 1 + 2 * snaps.len() as u64),
                        Span::write(3, 0, end + u64::from(width)),
                    ]
                } else {
                    rig.spans(
                        &case,
                        &PfKey::GdpState {
                            heads: 24,
                            key_dim: 128,
                            value_dim: 64,
                            steps: 3,
                            eps_bits: 1e-5f32.to_bits(),
                            zreg: true,
                            split: false,
                        },
                        &pc,
                        shape.heads,
                    )?
                };
                spans.push(Span::read(4, u64::from(tap), u64::from(tap + 4 * width)));
                for slot in 0..rig.pool.slots() {
                    let b = u64::from(rig.pool.slot_base(slot) + window);
                    let e = b + u64::from(width * 3);
                    spans.push(if slot == 0 {
                        Span::read(1, b, e)
                    } else {
                        Span::write(1, b, e)
                    });
                }
                let d = Dispatch {
                    kernel: 0,
                    buffers,
                    pc,
                    grid,
                };
                check_spans(gpu, &d, &spans, &key.id())?;
                for (binding, buf) in buffers.iter().enumerate() {
                    if let Some(e) = spans
                        .iter()
                        .filter(|s| s.binding == binding)
                        .map(|s| s.end)
                        .max()
                        && crate::variant::rig::check_spans_with(
                            &|b| if b == *buf { Ok(e - 1) } else { Ok(u64::MAX) },
                            &d,
                            &spans,
                            "short",
                        )
                        .is_ok()
                    {
                        return Err(Error::Check("missed short buffer".into()));
                    }
                }
                program.push(Cmd::Dispatch {
                    pipeline: pipe,
                    buffers,
                    pc,
                    grid: GridSrc::Fixed(grid),
                });
            }
        }
        programs[0].extend(
            cmds.into_iter()
                .flatten()
                .filter(|c| !matches!(c, Cmd::Barrier)),
        );
        let mut longest = 0f64;
        let poison = vec![f32::NAN; output.len()];
        let bad = GdpLayerData {
            z: vec![f32::NAN; init.z.len()],
            window: vec![f32::NAN; init.window.len()],
        };
        for round in 0..if rows == 2048 || rows == 26 { 10 } else { 2 } {
            for v in [round % 2, 1 - round % 2] {
                rig.upload(gpu, &case)?;
                rig.pool.import(gpu, 0, std::slice::from_ref(&init))?;
                for slot in 1..rig.pool.slots() {
                    rig.pool.import(gpu, slot, std::slice::from_ref(&bad))?;
                }
                gpu.write_f32(rig.params, u64::from(tap), &taps)?;
                gpu.write_f32(rig.work, u64::from(rig.gate.0), &poison)?;
                let mut times = Vec::new();
                for cmd in &programs[v] {
                    let st = gpu.run_once(&[vec![cmd.clone()]])?;
                    if st.seconds.len() != 1 || gpu.guard_faults() != 0 {
                        return Err(Error::Check("guard or fence count".into()));
                    }
                    let elapsed = st.seconds[0];
                    longest = longest.max(elapsed);
                    times.push(elapsed);
                }
                let got = gpu.read_f32(rig.work, u64::from(rig.gate.0), output.len())?;
                verify("gate", &got, &output)?;
                for (i, want) in saved.iter().enumerate() {
                    let got = rig.pool.export(gpu, 1 + i as u32)?.remove(0);
                    verify("window", &got.window, &want.window)?;
                    verify("z", &got.z, &want.z)?;
                }
                println!(
                    "{}",
                    json!({"rows":rows,"segment":segment,"snapshots":snaps,"round":round,"fused":v==1,"seconds":times,"exact":true})
                );
            }
        }
        rig.free(gpu, &mut ledger);
        if 2.0 * longest >= 0.099 {
            return Err(Error::Check(format!("no growth after {rows}: {longest}")));
        }
    }
    println!(
        "{}",
        json!({"peak":ledger.peak,"guard_faults":gpu.guard_faults()})
    );
    Ok(())
}
