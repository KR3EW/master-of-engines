//! Mixture-of-experts sublayer on the device, with the router on the device.
//!
//! ```text
//! before the mixer (the routed path reads the streams before the mixer writes):
//!   read      z = RMSNorm(shortcut mix)                          1 workgroup per row
//!   product   [gate; down] . z  -> router logits | latent input  (one matrix when the formats agree)
//!   router    keys, best experts, weights, item table, dispatch counts   (one workgroup)
//! after the mixer:
//!   read      f = RMSNorm(feed-forward mix)
//!   product   shared w1 . f, activation
//!   experts   up-projection, activation, mask     (indirect: counts from the router)
//!   experts   down-projection, zero columns skipped (indirect)
//!   mix       weighted sum of the expert outputs per row
//!   read      RMSNorm of the latent sum (one stream, factor 1)
//!   product   shared w2 . h
//!   product   up . latent, epilogue: + shared, write into the streams
//! ```
//!
//! The choice of experts never leaves the device: the router writes the item
//! table and the workgroup counts of the expert kernels, which take them by
//! indirect dispatch. The host reads nothing between the stages.

use crate::arena::Arena;
use crate::device::{BINDINGS, BufferId, Gpu, PC_WORDS};
use crate::error::{Error, Result};
use crate::expert::ExpertPlan;
use crate::kernelgen::{ExpertShape, ITEM_WORDS};
use crate::kernels::Kernels;
use crate::norm::{ReadSpec, push_read_params, read_param_bytes, read_stage};
use crate::seq::{Stage, Work};
use crate::trunk::{
    CountSources, MAX_STAGE, MatrixRef, ParamsBuilder, ProdSpec, SublayerBytes, TrunkCtx, pipeline,
    prod_stages,
};
use crate::trunkgen::{DualKey, Epilogue, ROUTER_LS, RouterKey, RouterTables, TrunkKey};

/// Sizes of a mixture-of-experts sublayer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoeShape {
    /// Model width `d`.
    pub d: u32,
    /// Residual streams.
    pub streams: u32,
    /// Routed experts `E`.
    pub experts: u32,
    /// Experts per row.
    pub top_k: u32,
    /// Latent width `L`.
    pub latent: u32,
    /// Inner width of a routed expert.
    pub hidden: u32,
    /// Inner width of the shared expert.
    pub shared_hidden: u32,
    /// Routed scale `rho`.
    pub routed_scale: f32,
    /// RMSNorm epsilon.
    pub eps: f32,
    /// Activation clamp.
    pub clamp: f32,
}

impl MoeShape {
    /// The shape of the expert block.
    pub fn experts_shape(&self) -> ExpertShape {
        ExpertShape {
            latent: self.latent,
            hidden: self.hidden,
            top_k: self.top_k,
        }
    }

    /// Layout of the router's table region.
    pub fn tables(&self) -> RouterTables {
        RouterTables {
            experts: self.experts,
            top_k: self.top_k,
        }
    }

    /// Words per row of the region holding router logits and the latent
    /// input (`E + L`, padded).
    pub fn rl_stride(&self) -> u32 {
        (self.experts + self.latent).next_multiple_of(4)
    }
}

/// The small tensors of a mixture-of-experts sublayer as the kernels read them.
#[derive(Debug, Clone, PartialEq)]
pub struct MoeParams {
    /// `sigmoid(shortcut read_logit)` per stream.
    pub shortcut_factors: Vec<f32>,
    /// Gain of the shortcut norm, `d`.
    pub shortcut_gain: Vec<f32>,
    /// `sigmoid(read_logit)` per stream of the feed-forward connection.
    pub read_factors: Vec<f32>,
    /// Gain of the feed-forward norm, `d`.
    pub norm_gain: Vec<f32>,
    /// Keep factors per stream.
    pub keep: Vec<f32>,
    /// Write gains per stream.
    pub write: Vec<f32>,
    /// Router biases, `E`.
    pub router_bias: Vec<f32>,
    /// Gain of the latent norm, `L`.
    pub latent_gain: Vec<f32>,
}

/// Where the matrices of the sublayer are.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoeMatrices {
    /// `[gate; down]` as one matrix (`E + L` rows), or `gate` alone.
    pub gate: MatrixRef,
    /// `down`, if it is not stacked under `gate`.
    pub down: Option<MatrixRef>,
    /// Latent up-projection, `d` rows of `L`.
    pub up: MatrixRef,
    /// Shared expert `w1`.
    pub shared_w1: MatrixRef,
    /// Shared expert `w2`.
    pub shared_w2: MatrixRef,
    /// Expert records (unit = one record), in one arena buffer.
    pub experts: usize,
}

/// Work regions the sublayer uses (word offsets in the work buffer, each
/// with room for the largest row stage).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeRegions {
    /// Residual streams and their stride per row.
    pub streams: (u32, u32),
    /// Normed read `f` (`d`) and stride.
    pub read: (u32, u32),
    /// Normed shortcut read `z` (`d`) and stride.
    pub z: (u32, u32),
    /// Router logits followed by the latent input (`E + L`) and stride.
    pub rl: (u32, u32),
    /// Shared expert inner values and stride.
    pub hidden: (u32, u32),
    /// Weighted sum of the expert outputs (`L`, stride exactly `L`).
    pub latent: u32,
    /// Normed latent sum and stride.
    pub latent_normed: (u32, u32),
    /// Shared expert output (`d`) and stride.
    pub shared: (u32, u32),
    /// Copy of the sublayer output (`d`) and stride.
    pub update: (u32, u32),
}

/// Buffers of the expert kernels, shared by every MoE sublayer of a model
/// (the sublayers run one after the other) and by every row stage.
#[derive(Debug)]
pub struct ExpertBuffers {
    /// Router regions, one per sublayer ([`RouterTables`]).
    pub tables: BufferId,
    /// Inner values of the routed experts, one slot per (item, row).
    pub hidden: BufferId,
    /// Outputs of the routed experts, one slot per (item, row).
    pub z: BufferId,
    /// Masks of non-zero inner values and column counts, one region per sublayer.
    pub mask: BufferId,
    region_words: u32,
    mask_region_words: u32,
    layers: u32,
}

impl ExpertBuffers {
    /// Creates the buffers for `layers` sublayers of one shape.
    pub fn new(gpu: &mut Gpu, shape: &MoeShape, layers: u32) -> Result<ExpertBuffers> {
        Self::with_slices(gpu, shape, layers, 1)
    }

    /// Creates the buffers with room for `slices` partial sums per expert
    /// output (a kernel generation with slices of the down-projection).
    pub fn with_slices(
        gpu: &mut Gpu,
        shape: &MoeShape,
        layers: u32,
        slices: u32,
    ) -> Result<ExpertBuffers> {
        let t = shape.tables();
        let e = shape.experts_shape();
        let items = u64::from(t.max_items());
        let region_words = t.words();
        let mask_region_words = (t.max_items() * (e.mask_words() + 2)).next_multiple_of(4);
        let n = u64::from(layers.max(1));
        let mut made = Vec::new();
        let result = (|| -> Result<[BufferId; 4]> {
            for words in [
                n * u64::from(region_words),
                items * u64::from(e.hidden),
                items * u64::from(e.latent) * u64::from(slices.max(1)),
                n * u64::from(mask_region_words),
            ] {
                made.push(gpu.create_buffer(words * 4)?);
            }
            Ok([made[0], made[1], made[2], made[3]])
        })();
        match result {
            Ok([tables, hidden, z, mask]) => Ok(ExpertBuffers {
                tables,
                hidden,
                z,
                mask,
                region_words,
                mask_region_words,
                layers,
            }),
            Err(err) => {
                for b in made {
                    gpu.destroy_buffer(b);
                }
                Err(err)
            }
        }
    }

    /// Word offset of the router region of sublayer `layer`.
    pub fn table_base(&self, layer: u32) -> u32 {
        layer * self.region_words
    }

    /// Word offset of the mask region of sublayer `layer`.
    pub fn mask_base(&self, layer: u32) -> u32 {
        layer * self.mask_region_words
    }

    /// Number of sublayers.
    pub fn layers(&self) -> u32 {
        self.layers
    }

    /// Releases the buffers.
    pub fn free(self, gpu: &mut Gpu) {
        for b in [self.tables, self.hidden, self.z, self.mask] {
            gpu.destroy_buffer(b);
        }
    }
}

/// What the router of a sublayer chose in the last pass, read back from the
/// device (traces, counters).
#[derive(Debug, Clone, PartialEq)]
pub struct RouterReadback {
    /// Items (distinct experts) of the pass.
    pub items: u32,
    /// Keys, `E` per row.
    pub keys: Vec<f32>,
    /// Chosen experts, `top_k` per row, best first.
    pub chosen: Vec<u32>,
    /// Columns of `w2` the down-projection read.
    pub columns_read: u64,
    /// Scale blocks of `w2` the down-projection read.
    pub blocks_read: u64,
}

/// One mixture-of-experts sublayer, ready to be turned into stages.
#[derive(Debug, Clone, PartialEq)]
pub struct MoeSublayer {
    /// Name for reports.
    pub name: String,
    /// Sizes.
    pub shape: MoeShape,
    /// Matrices.
    pub mats: MoeMatrices,
    /// Index among the MoE sublayers (its regions in [`ExpertBuffers`]).
    pub layer: u32,
    /// Skip the columns of `w2` whose inner value is zero in every row of an item.
    pub skip_zero: bool,
    /// Plan of the expert kernels.
    pub plan: ExpertPlan,
    /// Keep a copy of the sublayer output in the work buffer.
    pub store_update: bool,
    shortcut_base: u32,
    read_base: u32,
    write_base: u32,
    bias_base: u32,
    latent_base: u32,
}

impl MoeSublayer {
    /// Checks the sizes and appends the small tensors to the parameter buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        params: &mut ParamsBuilder,
        name: &str,
        shape: MoeShape,
        mats: MoeMatrices,
        layer: u32,
        p: &MoeParams,
        skip_zero: bool,
        store_update: bool,
    ) -> Result<MoeSublayer> {
        let s = &shape;
        let (d, e, l) = (s.d as usize, s.experts as usize, s.latent as usize);
        let st = s.streams as usize;
        let down_rows = if mats.down.is_some() { 0 } else { s.latent };
        let ok = p.shortcut_factors.len() == st
            && p.read_factors.len() == st
            && p.keep.len() == st
            && p.write.len() == st
            && p.shortcut_gain.len() == d
            && p.norm_gain.len() == d
            && p.router_bias.len() == e
            && p.latent_gain.len() == l
            && mats.gate.rows == s.experts + down_rows
            && mats.gate.cols == s.d
            && mats
                .down
                .is_none_or(|m| m.rows == s.latent && m.cols == s.d)
            && mats.up.rows == s.d
            && mats.up.cols == s.latent
            && mats.shared_w1.rows == s.shared_hidden
            && mats.shared_w1.cols == s.d
            && mats.shared_w2.rows == s.d
            && mats.shared_w2.cols == s.shared_hidden
            && s.experts.is_multiple_of(4)
            && s.latent.is_multiple_of(32)
            && s.hidden.is_multiple_of(32);
        if !ok {
            return Err(Error::Range(format!(
                "{name}: tensor sizes do not match the mixture-of-experts shape {shape:?}"
            )));
        }
        if s.clamp != moe_twin::expert::EXPERT_CLAMP {
            return Err(Error::Plan(format!(
                "{name}: the expert kernels are built for the clamp {}, the model has {}",
                moe_twin::expert::EXPERT_CLAMP,
                s.clamp
            )));
        }
        let shortcut_base = push_read_params(params, &p.shortcut_factors, &p.shortcut_gain);
        let read_base = push_read_params(params, &p.read_factors, &p.norm_gain);
        let write_base = params.push(&p.keep);
        params.push(&p.write);
        let bias_base = params.push(&p.router_bias);
        let latent_base = push_read_params(params, &[1.0], &p.latent_gain);
        Ok(MoeSublayer {
            name: name.to_string(),
            shape,
            mats,
            layer,
            skip_zero,
            plan: ExpertPlan::DEFAULT,
            store_update,
            shortcut_base,
            read_base,
            write_base,
            bias_base,
            latent_base,
        })
    }

    /// Bytes one pass reads for the dense part of the sublayer (every
    /// matrix once, the small tensors). The experts are counted per pass
    /// from what the router chose.
    pub fn bytes(&self) -> SublayerBytes {
        let m = &self.mats;
        let s = &self.shape;
        SublayerBytes {
            matrices: m.gate.bytes()
                + m.down.map_or(0, |d| d.bytes())
                + m.up.bytes()
                + m.shared_w1.bytes()
                + m.shared_w2.bytes(),
            params: 2 * read_param_bytes(s.d, s.streams)
                + read_param_bytes(s.latent, 1)
                + u64::from(2 * s.streams + s.experts) * 4,
        }
    }

    fn check(&self, ctx: &TrunkCtx<'_>, r: &MoeRegions) -> Result<()> {
        let s = &self.shape;
        let fits = r.rl.1 >= s.rl_stride()
            && r.rl.0.is_multiple_of(4)
            && r.rl.1.is_multiple_of(4)
            && r.hidden.1 >= s.shared_hidden
            && r.latent_normed.1 >= s.latent
            && ctx.stage <= MAX_STAGE;
        if fits {
            Ok(())
        } else {
            Err(Error::Range(format!(
                "{}: work regions do not fit the sublayer",
                self.name
            )))
        }
    }

    /// Word offset of the parameters of the shortcut read (factors, then gains).
    pub fn shortcut_params(&self) -> u32 {
        self.shortcut_base
    }

    /// The stages that run before the mixer of the block: shortcut read
    /// (unless `with_read` is false: then a paired read of the block wrote
    /// `z` already), router logits and latent input, router.
    #[allow(clippy::too_many_arguments)]
    pub fn pre_stages(
        &self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        ctx: &TrunkCtx<'_>,
        r: &MoeRegions,
        eb: &ExpertBuffers,
        counts: &mut CountSources,
        with_read: bool,
    ) -> Result<Vec<Stage>> {
        self.check(ctx, r)?;
        let s = &self.shape;
        let mut stages = vec![read_stage(
            gpu,
            kernels,
            ctx,
            &ReadSpec {
                d: s.d,
                streams: s.streams,
                eps: s.eps,
                streams_base: r.streams.0,
                streams_stride: r.streams.1,
                out_base: r.z.0,
                out_stride: r.z.1,
                params_base: self.shortcut_base,
            },
            counts,
            &format!("{} shortcut read", self.name),
        )?];
        if !with_read {
            stages.clear();
        }
        let prod = |m: MatrixRef, y_base: u32, label: &str| ProdSpec {
            label: format!("{} {label}", self.name),
            matrix: m,
            x_base: r.z.0,
            x_stride: r.z.1,
            y_base,
            y_stride: r.rl.1,
            epilogue: Epilogue::Store,
            epi_pc: [0; 3],
            epi_pc2: [0; 2],
        };
        stages.extend(prod_stages(
            gpu,
            kernels,
            ctx,
            &prod(self.mats.gate, r.rl.0, "gate"),
            counts,
        )?);
        if let Some(down) = self.mats.down {
            let mut spec = prod(down, r.rl.0 + s.experts, "down");
            // Rows of `down` start behind the gate logits.
            spec.y_base = r.rl.0 + s.experts;
            stages.extend(prod_stages(gpu, kernels, ctx, &spec, counts)?);
        }
        // Router: one workgroup for all rows.
        let p = ctx.arena.plan().placement(self.mats.experts)?;
        let [seg] = p.segments.as_slice() else {
            return Err(Error::Plan(format!(
                "{}: the experts of a sublayer must lie in one arena buffer",
                self.name
            )));
        };
        let es = s.experts_shape();
        let groups = crate::choice_expert::router_groups(
            ctx.kernels.expert,
            es,
            ctx.stage,
            self.plan,
            ctx.strict,
        );
        let pipe = pipeline(
            gpu,
            kernels,
            &TrunkKey::Router(RouterKey {
                experts: s.experts,
                top_k: s.top_k,
                down_z: groups.down_z,
            }),
        )?;
        let mut pc = [0u32; PC_WORDS];
        pc[1] = r.rl.0;
        pc[2] = r.rl.1;
        pc[3] = self.bias_base;
        pc[4] = eb.table_base(self.layer);
        pc[5] = (seg.offset / 4) as u32;
        pc[6] = es.record_words();
        pc[7] = s.routed_scale.to_bits();
        pc[8] = groups.up;
        pc[9] = groups.down;
        let buffers: [BufferId; BINDINGS - 1] =
            [ctx.work, eb.tables, ctx.params, ctx.params, ctx.params];
        let _ = ROUTER_LS;
        stages.push(Stage::Work(Work {
            label: format!("{} router", self.name),
            pipeline: pipe,
            buffers,
            pc,
            x_groups: 1,
            max_units: 1,
            seconds_per_unit: ctx.cost.seconds(u64::from(s.experts) * 4 * 8),
            weight_bytes_per_unit: 0,
            barrier_before: true,
            count_source: counts.fixed(1),
        }));
        Ok(stages)
    }

    /// The stages that run after the mixer of the block. With `up_first` the product of the
    /// routed sum only stores, and that of the shared expert adds it and writes the streams:
    /// the same sum, and the first of the two may run as soon as the routed sum is there.
    #[allow(clippy::too_many_arguments)]
    pub fn post_stages(
        &self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        ctx: &TrunkCtx<'_>,
        r: &MoeRegions,
        eb: &ExpertBuffers,
        counts: &mut CountSources,
        up_first: bool,
    ) -> Result<Vec<Stage>> {
        self.check(ctx, r)?;
        let s = &self.shape;
        let es = s.experts_shape();
        let t = s.tables();
        let tb = eb.table_base(self.layer);
        let mb = eb.mask_base(self.layer);
        let mut stages = vec![read_stage(
            gpu,
            kernels,
            ctx,
            &ReadSpec {
                d: s.d,
                streams: s.streams,
                eps: s.eps,
                streams_base: r.streams.0,
                streams_stride: r.streams.1,
                out_base: r.read.0,
                out_stride: r.read.1,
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
                label: format!("{} shared w1", self.name),
                matrix: self.mats.shared_w1,
                x_base: r.read.0,
                x_stride: r.read.1,
                y_base: r.hidden.0,
                y_stride: r.hidden.1,
                epilogue: Epilogue::Act {
                    clamp_bits: s.clamp.to_bits(),
                },
                epi_pc: [0; 3],
                epi_pc2: [0; 2],
            },
            counts,
        )?);
        // Routed experts.
        let p = ctx.arena.plan().placement(self.mats.experts)?;
        let [seg] = p.segments.as_slice() else {
            return Err(Error::Plan(format!(
                "{}: the experts of a sublayer must lie in one arena buffer",
                self.name
            )));
        };
        let chunk = ctx.arena.buffer(seg.chunk);
        let items = ctx.stage * s.top_k;
        let source = counts.fixed(items);
        let variant = ctx.kernels.expert;
        stages.extend(crate::choice_expert::expert_stages(
            gpu,
            kernels,
            &crate::choice_expert::ExpertOperands {
                label: &self.name,
                variant,
                shape: es,
                stage: ctx.stage,
                skip: self.skip_zero,
                strict: ctx.strict,
                plan: self.plan,
                records: chunk,
                x: (ctx.work, r.rl.0 + s.experts, r.rl.1),
                eb,
                tables: (tb, t),
                mask_base: mb,
                items_source: source,
                cost: Some(ctx.cost),
            },
        )?);
        let slices = variant.slices(es);
        // Weighted sum of the expert outputs and its norm, one dispatch.
        let mix = if variant.wide_mix && s.latent == 768 && s.top_k == 10 && slices == 32 {
            crate::choice_expert::live::check_mix(gpu)?;
            crate::choice_expert::pipeline_of(
                gpu,
                kernels,
                &crate::choice_expert::live::wide_mix(s.eps.to_bits())?,
            )?
        } else if slices > 1 {
            crate::choice_expert::pipeline_of(
                gpu,
                kernels,
                &crate::choice_expert::mix_norm_slices_glsl(
                    s.latent,
                    s.top_k,
                    s.eps.to_bits(),
                    slices,
                )?,
            )?
        } else {
            pipeline(
                gpu,
                kernels,
                &TrunkKey::MixNorm {
                    latent: s.latent,
                    top_k: s.top_k,
                    eps_bits: s.eps.to_bits(),
                },
            )?
        };
        let mut pc = [0u32; PC_WORDS];
        pc[1] = tb + t.mix();
        pc[2] = 0;
        pc[3] = r.latent;
        pc[4] = r.latent_normed.0;
        pc[5] = r.latent_normed.1;
        pc[6] = self.latent_base;
        stages.push(Stage::Work(Work {
            label: format!("{} experts mix and norm", self.name),
            pipeline: mix,
            buffers: [eb.tables, eb.z, ctx.work, ctx.params, ctx.params],
            pc,
            x_groups: 1,
            max_units: ctx.stage,
            seconds_per_unit: 0.0,
            weight_bytes_per_unit: 0,
            barrier_before: true,
            count_source: counts.live_rows(),
        }));
        if up_first {
            stages.extend(self.up_first_stages(gpu, kernels, ctx, r, counts)?);
            return Ok(stages);
        }
        stages.extend(self.output_stages(gpu, kernels, ctx, r, counts)?);
        if crate::choice_expert::pair::enabled(variant, es, ctx.stage, self.skip_zero) {
            crate::choice_expert::pair::schedule(&mut stages, r, ctx.stage);
        }
        Ok(stages)
    }

    /// As [`MoeSublayer::output_stages`] with the products the other way round. The sum of the
    /// two products is the same number whichever of them is the addend.
    fn up_first_stages(
        &self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        ctx: &TrunkCtx<'_>,
        r: &MoeRegions,
        counts: &mut CountSources,
    ) -> Result<Vec<Stage>> {
        let s = &self.shape;
        let mut stages = prod_stages(
            gpu,
            kernels,
            ctx,
            &ProdSpec {
                label: format!("{} up product", self.name),
                matrix: self.mats.up,
                x_base: r.latent_normed.0,
                x_stride: r.latent_normed.1,
                y_base: r.update.0,
                y_stride: r.update.1,
                epilogue: Epilogue::Store,
                epi_pc: [0; 3],
                epi_pc2: [0; 2],
            },
            counts,
        )?;
        stages.extend(prod_stages(
            gpu,
            kernels,
            ctx,
            &ProdSpec {
                label: format!("{} shared w2 and write", self.name),
                matrix: self.mats.shared_w2,
                x_base: r.hidden.0,
                x_stride: r.hidden.1,
                y_base: r.shared.0,
                y_stride: r.shared.1,
                epilogue: Epilogue::WriteAdd {
                    streams: s.streams,
                    d: s.d,
                    store_update: false,
                },
                epi_pc: [self.write_base, r.streams.0, r.streams.1],
                epi_pc2: [r.update.0, r.update.1],
            },
            counts,
        )?);
        Ok(stages)
    }

    /// The output of the sublayer: `up . latent + shared w2 . h` written into
    /// the streams. One dual product when both matrices lie in one arena
    /// buffer each and share the plan; else two products.
    fn output_stages(
        &self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        ctx: &TrunkCtx<'_>,
        r: &MoeRegions,
        counts: &mut CountSources,
    ) -> Result<Vec<Stage>> {
        let s = &self.shape;
        let (up, w2) = (self.mats.up, self.mats.shared_w2);
        let pu = ctx.arena.plan().placement(up.placement)?;
        let pw = ctx.arena.plan().placement(w2.placement)?;
        // A tile variant of the products replaces the dual kernel by two
        // tile products (`u = up . latent + shared`, the same sum).
        if let ([su], [sw]) = (pu.segments.as_slice(), pw.segments.as_slice())
            && up.plan == w2.plan
            && [up, w2].iter().all(|m| {
                crate::kernel_choice::variant_for_form(
                    ctx.forms,
                    m.format,
                    m.cols,
                    m.rows,
                    m.plan,
                    ctx.kernels.dense,
                ) == crate::variant::dense::DenseVariant::Std
            })
        {
            let key = TrunkKey::Dual(DualKey {
                a: (up.format, up.cols),
                b: (w2.format, w2.cols),
                rows: ctx.stage,
                plan: up.plan,
                strict: ctx.strict,
                streams: s.streams,
                d: s.d,
                store_update: self.store_update && !kernels.skip_update,
            });
            let pipe = pipeline(gpu, kernels, &key)?;
            let mut pc = [0u32; PC_WORDS];
            pc[1] = s.d;
            pc[2] = (su.offset / 4) as u32;
            pc[3] = (sw.offset / 4) as u32;
            pc[4] = r.latent_normed.0;
            pc[5] = r.latent_normed.1;
            pc[6] = r.update.0;
            pc[7] = r.update.1;
            pc[8] = 0;
            pc[9] = self.write_base;
            pc[10] = r.streams.0;
            pc[11] = r.streams.1;
            pc[12] = r.hidden.0;
            pc[13] = r.hidden.1;
            let units = s.d.div_ceil(up.plan.rows_per_unit());
            let bytes = up.bytes() + w2.bytes();
            return Ok(vec![Stage::Work(Work {
                label: format!("{} up + shared w2", self.name),
                pipeline: pipe,
                buffers: [
                    ctx.arena.buffer(su.chunk),
                    ctx.work,
                    ctx.work,
                    ctx.params,
                    ctx.arena.buffer(sw.chunk),
                ],
                pc,
                x_groups: up.plan.grid_width,
                max_units: units,
                seconds_per_unit: ctx.cost.seconds(bytes / u64::from(units.max(1))),
                weight_bytes_per_unit: 0,
                barrier_before: true,
                count_source: counts.fixed(units),
            })]);
        }
        let mut stages = prod_stages(
            gpu,
            kernels,
            ctx,
            &ProdSpec {
                label: format!("{} shared w2", self.name),
                matrix: w2,
                x_base: r.hidden.0,
                x_stride: r.hidden.1,
                y_base: r.shared.0,
                y_stride: r.shared.1,
                epilogue: Epilogue::Store,
                epi_pc: [0; 3],
                epi_pc2: [0; 2],
            },
            counts,
        )?;
        stages.extend(prod_stages(
            gpu,
            kernels,
            ctx,
            &ProdSpec {
                label: format!("{} up", self.name),
                matrix: up,
                x_base: r.latent_normed.0,
                x_stride: r.latent_normed.1,
                y_base: r.update.0,
                y_stride: r.update.1,
                epilogue: Epilogue::WriteAdd {
                    streams: s.streams,
                    d: s.d,
                    store_update: self.store_update && !kernels.skip_update,
                },
                epi_pc: [self.write_base, r.streams.0, r.streams.1],
                epi_pc2: [r.shared.0, r.shared.1],
            },
            counts,
        )?);
        Ok(stages)
    }

    /// Reads what the router of this sublayer chose in the last pass of
    /// `live` rows, and the column counts of the down-projection.
    pub fn readback(
        &self,
        gpu: &Gpu,
        eb: &ExpertBuffers,
        live: u32,
        choices: bool,
    ) -> Result<RouterReadback> {
        let s = &self.shape;
        let t = s.tables();
        let es = s.experts_shape();
        let tb = u64::from(eb.table_base(self.layer));
        let items = gpu.read_u32(eb.tables, tb + u64::from(t.up_args()) + 1, 1)?[0];
        let (keys, chosen) = if choices {
            (
                gpu.read_f32(
                    eb.tables,
                    tb + u64::from(t.keys()),
                    (live * s.experts) as usize,
                )?,
                gpu.read_u32(
                    eb.tables,
                    tb + u64::from(t.chosen()),
                    (live * s.top_k) as usize,
                )?,
            )
        } else {
            (Vec::new(), Vec::new())
        };
        let stats_base = u64::from(eb.mask_base(self.layer) + t.max_items() * es.mask_words());
        let (mut columns_read, mut blocks_read) = (0u64, 0u64);
        for pair in gpu
            .read_u32(eb.mask, stats_base, items.min(t.max_items()) as usize * 2)?
            .chunks(2)
        {
            columns_read += u64::from(pair[0]);
            blocks_read += u64::from(pair[1]);
        }
        Ok(RouterReadback {
            items,
            keys,
            chosen,
            columns_read,
            blocks_read,
        })
    }

    /// Bytes the routed experts read in a pass with `items` items and the
    /// given column counts: `w1` of every item, `w2` columns plus scale
    /// blocks.
    pub fn expert_bytes(&self, items: u32, columns_read: u64, blocks_read: u64) -> u64 {
        let es = self.shape.experts_shape();
        u64::from(items) * u64::from(es.w2_code_offset()) * 4
            + columns_read * u64::from(es.w2_col_words()) * 4
            + blocks_read * u64::from(es.w2_scale_block_words()) * 4
    }
}

/// Words of one item record (re-exported for the tests).
pub const ITEM_RECORD_WORDS: u32 = ITEM_WORDS;

/// The expert record offset of expert `e` in its arena buffer, in words.
pub fn record_offset(arena: &Arena, placement: usize, e: u32, shape: &ExpertShape) -> Result<u32> {
    let p = arena.plan().placement(placement)?;
    let [seg] = p.segments.as_slice() else {
        return Err(Error::Plan("experts span several arena buffers".into()));
    };
    Ok((seg.offset / 4) as u32 + e * shape.record_words())
}
