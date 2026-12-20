//! Dense feed-forward sublayer on the device: three dispatches.
//!
//! ```text
//! 1. read    RMSNorm of the stream mix                      (1 workgroup per row)
//! 2. w1 . f  epilogue: (max(0, c * tanh(x / c)))^2          (matrix read once)
//! 3. w2 . h  epilogue: write into the residual streams      (matrix read once)
//! ```
//!
//! The read is separate for the reason given in [`crate::norm`]; `w2` needs
//! every inner value, which `w1` finishes in unrelated workgroups.

use crate::device::Gpu;
use crate::error::{Error, Result};
use crate::kernels::Kernels;
use crate::norm::{ReadSpec, push_read_params, read_param_bytes, read_stage};
use crate::seq::Stage;
use crate::trunk::{
    CountSources, MatrixRef, ParamsBuilder, ProdSpec, SublayerBytes, TrunkCtx, WorkLayout,
    prod_stages,
};
use crate::trunkgen::Epilogue;

/// The small tensors of a dense feed-forward as the kernels read them.
#[derive(Debug, Clone, PartialEq)]
pub struct FfnParams {
    /// `sigmoid(read_logit)` per stream.
    pub read_factors: Vec<f32>,
    /// Gain of the input norm, `d`.
    pub norm_gain: Vec<f32>,
    /// `1 - max_forget * sigmoid(-retention_logit)` per stream.
    pub keep: Vec<f32>,
    /// `2 * sigmoid(write_logit)` per stream.
    pub write: Vec<f32>,
}

/// One dense feed-forward sublayer, ready to be turned into stages.
#[derive(Debug, Clone, PartialEq)]
pub struct DenseFfn {
    /// Name for reports.
    pub name: String,
    /// Model width.
    pub d: u32,
    /// Streams.
    pub streams: u32,
    /// RMSNorm epsilon.
    pub eps: f32,
    /// Activation clamp `c`.
    pub clamp: f32,
    /// `w1`, `F x d`.
    pub w1: MatrixRef,
    /// `w2`, `d x F`.
    pub w2: MatrixRef,
    /// Keep a copy of the sublayer output in the work buffer.
    pub store_update: bool,
    read_base: u32,
    write_base: u32,
}

impl DenseFfn {
    /// Checks the sizes and appends the small tensors to the parameter buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        params: &mut ParamsBuilder,
        name: &str,
        d: u32,
        streams: u32,
        eps: f32,
        clamp: f32,
        w1: MatrixRef,
        w2: MatrixRef,
        p: &FfnParams,
        store_update: bool,
    ) -> Result<DenseFfn> {
        let s = streams as usize;
        let ok = p.read_factors.len() == s
            && p.keep.len() == s
            && p.write.len() == s
            && p.norm_gain.len() == d as usize
            && w1.cols == d
            && w2.rows == d
            && w2.cols == w1.rows;
        if !ok {
            return Err(Error::Range(format!(
                "{name}: tensor sizes do not match a feed-forward of width {d}"
            )));
        }
        let read_base = push_read_params(params, &p.read_factors, &p.norm_gain);
        let write_base = params.push(&p.keep);
        params.push(&p.write);
        Ok(DenseFfn {
            name: name.to_string(),
            d,
            streams,
            eps,
            clamp,
            w1,
            w2,
            store_update,
            read_base,
            write_base,
        })
    }

    /// Inner width `F`.
    pub fn hidden(&self) -> u32 {
        self.w1.rows
    }

    /// Bytes one pass reads for this sublayer.
    pub fn bytes(&self) -> SublayerBytes {
        SublayerBytes {
            matrices: self.w1.bytes() + self.w2.bytes(),
            params: read_param_bytes(self.d, self.streams) + u64::from(2 * self.streams) * 4,
        }
    }

    /// Builds the stages of the sublayer.
    pub fn stages(
        &self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        ctx: &TrunkCtx<'_>,
        layout: &WorkLayout,
        counts: &mut CountSources,
    ) -> Result<Vec<Stage>> {
        if layout.d != self.d
            || layout.streams != self.streams
            || layout.stage < ctx.stage
            || layout.hidden_stride < self.hidden()
        {
            return Err(Error::Range(format!(
                "{}: work layout does not match the feed-forward",
                self.name
            )));
        }
        let mut stages = vec![read_stage(
            gpu,
            kernels,
            ctx,
            &ReadSpec {
                d: self.d,
                streams: self.streams,
                eps: self.eps,
                streams_base: layout.streams_base,
                streams_stride: layout.streams_stride,
                out_base: layout.read_base,
                out_stride: layout.read_stride,
                params_base: self.read_base,
            },
            counts,
            &format!("{} read", self.name),
        )?];
        stages.extend(prod_stages(
            gpu,
            kernels,
            ctx,
            &ProdSpec {
                label: format!("{} w1", self.name),
                matrix: self.w1,
                x_base: layout.read_base,
                x_stride: layout.read_stride,
                y_base: layout.hidden_base,
                y_stride: layout.hidden_stride,
                epilogue: Epilogue::Act {
                    clamp_bits: self.clamp.to_bits(),
                },
                epi_pc: [0; 3],
            },
            counts,
        )?);
        stages.extend(prod_stages(
            gpu,
            kernels,
            ctx,
            &ProdSpec {
                label: format!("{} w2", self.name),
                matrix: self.w2,
                x_base: layout.hidden_base,
                x_stride: layout.hidden_stride,
                y_base: layout.update_base,
                y_stride: layout.update_stride,
                epilogue: Epilogue::Write {
                    streams: self.streams,
                    d: self.d,
                    store_update: self.store_update,
                },
                epi_pc: [self.write_base, layout.streams_base, layout.streams_stride],
            },
            counts,
        )?);
        Ok(stages)
    }
}
