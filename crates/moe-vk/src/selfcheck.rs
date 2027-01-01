//! Checks of a device that `moe tune` runs before it measures: kernels no Vulkan driver of the CI
//! can run ("Not covered by the CI" in docs/device-profile.md). The tests of the same names in
//! `tests/vision.rs` and `tests/close_kernels.rs` go through the functions here.
//!
//! Each returns `None` if everything was right, or the first value that was not. The modules are
//! in the kernel cache of the device profile, so no compiler is needed.

use crate::device::{BufferId, PC_WORDS, RunMode};
use crate::error::{Error, Result};
use crate::gdp::PassRow;
use crate::kernel_choice::StageKernels;
use crate::mathfn::same_bits;
use crate::prefill::f16;
use crate::seq::{Program, Stage, Work};
use crate::trunk_ref::forward_ref;
use crate::trunk_run::{Trunk, TrunkModel, TrunkOptions};
use crate::trunk_selftest::{SynthTrunk, synthetic_model, synthetic_streams};
use crate::variant::dense::DenseVariant;
use crate::{CostModel, DeviceConfig, Gpu, Kernels};

/// How a device is opened for these checks: with the limits of a server.
pub fn device() -> DeviceConfig {
    DeviceConfig {
        cooperative: true,
        half_buffers: true,
        submission_guard: true,
        budget_s: 0.05,
        abort_s: LIMIT_S,
        max_abort_s: Some(LIMIT_S),
        fence_timeout_s: LIMIT_S,
        ..DeviceConfig::default()
    }
}

/// No submission may take longer, in seconds: the limit of a server.
const LIMIT_S: f64 = 0.3;

const NUMBERS: &str = r#"#version 450
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_KHR_shader_subgroup_basic : require
layout(local_size_x = 64) in;
layout(push_constant) uniform Params { uint p[16]; } pc;
layout(std430, set = 0, binding = 1) readonly buffer B1 { f16vec4 h[]; } A;
layout(std430, set = 0, binding = 2) readonly buffer B2 { f16vec4 h[]; } B;
layout(std430, set = 0, binding = 4) buffer B4 { float f[]; } OUT;
#define CM(t, u) coopmat<t, gl_ScopeSubgroup, 16, 16, u>
shared float sums[2 * 320];
void main() {
    if (gl_SubgroupID == 0u) {
        CM(float16_t, gl_MatrixUseA) a;
        CM(float16_t, gl_MatrixUseB) b;
        coopMatLoad(a, A.h, 2u, 6u, gl_CooperativeMatrixLayoutRowMajor);
        coopMatLoad(b, B.h, 4u, 10u, gl_CooperativeMatrixLayoutRowMajor);
        CM(float, gl_MatrixUseAccumulator) c = coopMatMulAdd(a, b, CM(float, gl_MatrixUseAccumulator)(0.5));
        coopMatStore(c, sums, 0u, 20u, gl_CooperativeMatrixLayoutRowMajor);
        coopMatLoad(b, B.h, 4u, 10u, gl_CooperativeMatrixLayoutColumnMajor);
        c = coopMatMulAdd(a, b, CM(float, gl_MatrixUseAccumulator)(0.0));
        coopMatStore(c, sums, 320u, 20u, gl_CooperativeMatrixLayoutRowMajor);
    }
    barrier();
    for (uint i = gl_LocalInvocationID.x; i < 640u; i += 64u) OUT.f[i] = sums[i];
}
"#;

/// FP16 values, two to a word. Small whole numbers only: they are exact.
fn halves(v: &[f32]) -> Vec<u32> {
    let half = |v: f32| match v {
        0.0 => 0,
        _ => ((v.abs().to_bits() >> 13) - 0x1_c000) | ((v.to_bits() >> 16) & 0x8000),
    };
    let pairs = v.as_chunks::<2>().0.iter();
    pairs.map(|[a, b]| half(*a) | (half(*b) << 16)).collect()
}

/// The smallest product with known numbers: whole numbers, so that every sum is exact, in rows
/// that lie apart (by multiples of 16 bytes, as Vulkan asks), loaded both ways round. Tells a
/// driver whose instruction is wrong from kernels that use it wrongly. Made for any number of
/// lanes.
pub fn matrix_instruction(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    lanes: u32,
) -> Result<Option<String>> {
    // Row `r` of a buffer begins at value `first + r * stride`.
    let number =
        |seed: usize, r: usize, c: usize| ((r * (seed + 2) + c * 5 + seed) % 23) as f32 - 11.0;
    let buffer = |seed: usize, first: usize, stride: usize| {
        // What lies between the rows would show.
        let mut v = vec![1000.0f32; first + 16 * stride];
        for r in 0..16 {
            for c in 0..16 {
                v[first + r * stride + c] = number(seed, r, c);
            }
        }
        halves(&v)
    };
    let (a, b) = (buffer(1, 8, 24), buffer(6, 16, 40));
    let mut want = vec![0f32; 640];
    for r in 0..16 {
        for c in 0..16 {
            let dot = |turned: bool| -> f32 {
                let b = |k| match turned {
                    true => number(6, c, k),
                    false => number(6, k, c),
                };
                (0..16).map(|k| number(1, r, k) * b(k)).sum()
            };
            want[r * 20 + c] = 0.5 + dot(false);
            want[320 + r * 20 + c] = dot(true);
        }
    }
    let id = format!("known-numbers-w{lanes}");
    let pipeline = f16::pipeline(gpu, kernels, &id, NUMBERS, lanes)?;
    let mut buffers: Vec<BufferId> = Vec::new();
    let got = (|| {
        for words in [&a, &b, &vec![0], &vec![0; 640], &vec![0]] {
            let buffer = gpu.create_buffer(words.len() as u64 * 4)?;
            buffers.push(buffer);
            gpu.write_u32(buffer, 0, words)?;
        }
        let stage = Stage::Work(Work {
            label: id,
            pipeline,
            buffers: std::array::from_fn(|i| buffers[i]),
            pc: [0; PC_WORDS],
            x_groups: 1,
            max_units: 1,
            seconds_per_unit: 1e-4,
            weight_bytes_per_unit: 0,
            barrier_before: true,
            count_source: 0,
        });
        let program = Program::build(gpu, &[stage], 0.0)?;
        let ran = program.run(gpu, &[1], 1, RunMode::Measured);
        program.free(gpu);
        ran?;
        gpu.read_f32(buffers[3], 0, 640)
    })();
    for b in buffers {
        gpu.destroy_buffer(b);
    }
    // The last four columns of the sums are not written.
    let mut pairs = got?.into_iter().zip(want).enumerate();
    Ok(pairs
        .find(|(i, (g, w))| i % 20 < 16 && g != w)
        .map(|(i, (g, w))| format!("{lanes} lanes, value {i}: {g} instead of {w}")))
}

/// Products of FP8 weights by whole waves in the shape `--accuracy close` has them, against the
/// scalar twin: every bit of both products of a dense layer, for passes of two, four and eight
/// rows.
pub fn waves_of_fp8(gpu: &mut Gpu, kernels: &mut Kernels) -> Result<Option<String>> {
    let shape = SynthTrunk {
        hidden: 4096,
        ..SynthTrunk::nano("-")
    };
    let model = synthetic_model(&shape)?;
    let wave = DenseVariant::waves().remove(0);
    for stage in [2, 4, 8] {
        if let Some(wrong) = wave_matches(gpu, kernels, &model, &wave, stage)? {
            return Ok(Some(wrong));
        }
    }
    Ok(None)
}

/// One pass of `stage` rows through `model` with one kernel for all products of FP8 and of 5 bits.
pub fn wave_matches(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    model: &TrunkModel,
    (name, wave): &(&'static str, DenseVariant),
    stage: u32,
) -> Result<Option<String>> {
    if let Some(lacks) = wave.requires().unmet(&gpu.caps().limits()) {
        return Err(Error::Missing(lacks.to_string()));
    }
    let forms = ["fp8-e8m0/*", "i5-e4m4/*"].map(|f| (f.to_owned(), *wave));
    let mut trunk = Trunk::build_tuned(
        gpu,
        kernels,
        model,
        &TrunkOptions::new(stage),
        &CostModel::default(),
        StageKernels::STANDARD,
        &forms,
    )?;
    let found = (|| {
        trunk.open(gpu, 7)?;
        let mut xs = Vec::new();
        let mut rows = Vec::new();
        for n in 0..stage {
            let x = synthetic_streams(model, 300 + u64::from(n));
            trunk.write_streams(gpu, n, &x)?;
            xs.push(x);
            rows.push(PassRow {
                conversation: 7,
                parent: n.checked_sub(1),
            });
        }
        trunk.forward(gpu, &rows, RunMode::Measured)?;
        for (n, mut x) in xs.into_iter().enumerate() {
            let hidden = forward_ref(model, &mut x, &mut model.zero_state())[0]
                .hidden
                .clone();
            let inner = trunk.read_hidden(gpu, n as u32, hidden.len())?;
            let streams = trunk.read_streams(gpu, n as u32)?;
            for (what, got, want) in [("inner", inner, &hidden), ("streams", streams, &x)] {
                let bad = (0..want.len()).find(|&i| !same_bits(got[i], want[i]));
                if let Some(i) = bad {
                    return Ok(Some(format!(
                        "{name}, {stage} rows, row {n}, {what} {i}: {:e} instead of {:e}",
                        got[i], want[i]
                    )));
                }
            }
        }
        Ok(None)
    })();
    trunk.free(gpu);
    found
}

/// The kernels of these checks, for `moe kernels`: goes through them on a driver that computes
/// nothing, so what they say does not matter.
pub fn sources(
    target: crate::device::WalkDevice,
    access: std::sync::Arc<crate::compile::AccessTable>,
) -> Result<Vec<(crate::compile::KernelSource, Vec<String>)>> {
    let mut gpu = Gpu::new(DeviceConfig {
        cache_walk: Some(target),
        ..device()
    })?;
    gpu.begin_cache_walk()?;
    let mut kernels = Kernels::new(None);
    kernels.compiler.set_walk(true);
    kernels.compiler.record_sources();
    kernels.compiler.set_access(access);
    let _ = matrix_instruction(&mut gpu, &mut kernels, 32)?;
    let _ = waves_of_fp8(&mut gpu, &mut kernels)?;
    Ok(kernels.recorded(&gpu))
}
