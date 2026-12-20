//! Stream read with RMSNorm: `RMSNorm(sum_s factor_s * X[s]; gain, eps)` for
//! every row of a pass, in one dispatch.
//!
//! The read is its own dispatch because the norm needs the sum of squares
//! over the whole vector: the product before it finishes its rows in
//! independent workgroups, and the product after it needs the normed vector
//! complete. The same kernel serves every read of the model (mixer read,
//! shortcut read, feed-forward read, final read before the output head).

use crate::device::{BINDINGS, BufferId, Gpu, PC_WORDS};
use crate::error::{Error, Result};
use crate::kernels::Kernels;
use crate::seq::{Stage, Work};
use crate::trunk::{CountSources, ParamsBuilder, TrunkCtx, pipeline};
use crate::trunkgen::TrunkKey;

/// A stream read.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReadSpec {
    /// Model width `d`.
    pub d: u32,
    /// Streams `S`.
    pub streams: u32,
    /// RMSNorm epsilon.
    pub eps: f32,
    /// Word offset of the streams in the work buffer.
    pub streams_base: u32,
    /// Stream stride per row.
    pub streams_stride: u32,
    /// Word offset of the result in the work buffer (multiple of 4).
    pub out_base: u32,
    /// Result stride per row.
    pub out_stride: u32,
    /// Word offset of the parameters ([`push_read_params`]).
    pub params_base: u32,
}

/// Appends the parameters of a read: `S` factors (`sigmoid(read_logit)`),
/// then `d` gains. Returns their word offset.
pub fn push_read_params(params: &mut ParamsBuilder, factors: &[f32], gain: &[f32]) -> u32 {
    let base = params.push(factors);
    params.push(gain);
    base
}

/// Bytes of parameters one read loads.
pub fn read_param_bytes(d: u32, streams: u32) -> u64 {
    u64::from(d + streams) * 4
}

/// Builds the stage of a read: one dispatch, one workgroup per live row.
pub fn read_stage(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    ctx: &TrunkCtx<'_>,
    spec: &ReadSpec,
    counts: &mut CountSources,
    label: &str,
) -> Result<Stage> {
    if spec.streams_stride < spec.streams * spec.d || spec.out_stride < spec.d {
        return Err(Error::Range(format!(
            "{label}: strides {} and {} are too small for {} streams of width {}",
            spec.streams_stride, spec.out_stride, spec.streams, spec.d
        )));
    }
    let key = TrunkKey::Read {
        d: spec.d,
        streams: spec.streams,
        eps_bits: spec.eps.to_bits(),
    };
    let pipeline = pipeline(gpu, kernels, &key)?;
    let mut pc = [0u32; PC_WORDS];
    pc[1] = spec.streams_base;
    pc[2] = spec.streams_stride;
    pc[3] = spec.out_base;
    pc[4] = spec.out_stride;
    pc[5] = spec.params_base;
    let buffers: [BufferId; BINDINGS - 1] =
        [ctx.params, ctx.work, ctx.work, ctx.params, ctx.params];
    let row_bytes = u64::from(spec.streams * spec.d) * 4;
    Ok(Stage::Work(Work {
        label: label.to_string(),
        pipeline,
        buffers,
        pc,
        x_groups: 1,
        max_units: ctx.stage,
        seconds_per_unit: ctx.cost.seconds(row_bytes),
        weight_bytes_per_unit: 0,
        barrier_before: true,
        count_source: counts.live_rows(),
    }))
}
