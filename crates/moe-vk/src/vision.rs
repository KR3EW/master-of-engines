//! The image encoder on the device: from the normalised pixels of a picture to the input
//! vectors of the text model.
//!
//! The weights are the encoder's own from the checkpoint, held as FP16 rows. Every product
//! takes FP16 operands through the kernel the prompt path uses for its dense products; what
//! the rounding of its input loses is put back by extra columns ([`Extra`]). The residual,
//! norms, activations and all sums stay in `f32`: single values of the residual grow far
//! beyond the range of FP16.
//!
//! A picture is computed in steps ([`Encoding::step`]), each a few submissions below the
//! budget of the device, so that the passes of other conversations run in between.

use std::collections::BTreeMap;

use crate::arena::{Arena, ArenaPlan, UploadMode};
use crate::device::{BufferId, Gpu, PC_WORDS, PipelineId, RunMode};
use crate::error::{Error, Result};
use crate::kernels::Kernels;
use crate::prefill::f16;
use crate::seq::{Program, Stage, Work};
use moe_format::mistral::{VisionLayerPart as Part, VisionPart};
use moe_format::{MistralCheckpoint, TensorKey};
use moe_twin::pvariant::fp16;

#[path = "vision_kern.rs"]
pub mod kern;
use kern::{Operands, VisionKey, queries};

/// Most rows of a feed-forward step: its inner values are the widest of the encoder.
const FFN_ROWS: u32 = 4096;

/// Rows of a feed-forward step for `n` patches: equal steps of whole tiles, no short rest.
fn step_rows(n: u32) -> u32 {
    n.div_ceil(n.div_ceil(FFN_ROWS))
        .next_multiple_of(128)
        .min(n)
}
/// Columns of a slab of the matrix kernel; every matrix is filled up to a multiple.
const SLAB: u32 = 64;

/// Which columns of a product carry the rounding error of the input along.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Extra {
    /// None: plain FP16 operands.
    None,
    /// All: the input in two parts, at twice the work.
    #[default]
    All,
    /// The listed ones, per layer for its four inputs: attention, attention output,
    /// feed-forward, inner values ([`INPUTS`]).
    Listed(Vec<[Vec<u32>; 4]>),
}

/// Columns of every input that carry most of the rounding error, for the encoder of Mistral 5
/// Nano: 64 per input, four inputs per layer, as found on a few photos, pages and charts. A
/// choice for speed; which columns are listed never makes a result wrong, only less close.
const COLUMNS: &[u8] = include_bytes!("../data/vision-columns.u16");

/// Splits every input of the first `layers` layers but the inner values, whose rounding matters
/// little, and lists 64 columns everywhere else: errors made early grow on the way.
pub fn early_layers(layers: usize) -> Extra {
    let lists = COLUMNS.as_chunks::<{ 4 * 64 * 2 }>().0.iter().enumerate();
    let of_layer = |(index, bytes): (usize, &[u8; 512])| {
        let words = bytes.as_chunks::<2>().0.iter();
        let listed: Vec<u32> = words.map(|b| u32::from(u16::from_le_bytes(*b))).collect();
        std::array::from_fn(|input| {
            if index < layers && input != 3 {
                (0..2048).collect()
            } else {
                listed[input * 64..][..64].to_vec()
            }
        })
    };
    Extra::Listed(lists.map(of_layer).collect())
}

/// The matrices of a layer.
pub const MATRICES: [Part; 7] = [
    Part::Wq,
    Part::Wk,
    Part::Wv,
    Part::Wo,
    Part::FeedForwardW1,
    Part::FeedForwardW3,
    Part::FeedForwardW2,
];

/// Which of the four inputs of a layer each of [`MATRICES`] takes.
pub const INPUTS: [usize; 7] = [0, 0, 0, 1, 2, 2, 3];

/// How the encoder computes.
#[derive(Clone, Debug, PartialEq)]
pub struct VisionOptions {
    /// The matrix instruction (`false`: plain sums, for devices without it).
    pub matrix: bool,
    /// Extra columns of the weight products.
    pub extra: Extra,
    /// Operands of attention.
    pub attention: Operands,
    /// Multiplications and additions per second the planner counts on, products and attention.
    pub flops_per_s: [f64; 2],
}

impl Default for VisionOptions {
    /// The careful form, with rates low enough for an unmeasured device.
    fn default() -> Self {
        VisionOptions {
            matrix: true,
            extra: Extra::All,
            attention: Operands::Full,
            flops_per_s: [1e12, 0.5e12],
        }
    }
}

/// Sizes of the encoder.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Shape {
    d: u32,
    inner: u32,
    layers: usize,
    heads: u32,
    head: u32,
    out: u32,
    patch: u32,
    merge: u32,
    side: u32,
    theta: f64,
    eps: f32,
}

impl Shape {
    fn of(p: &moe_format::ModelParams) -> Result<Shape> {
        let v = p
            .vision_encoder
            .as_ref()
            .ok_or_else(|| Error::Missing("the model has no image encoder".into()))?;
        let known = v.mm_projector_id == "patch_merge"
            && v.add_pre_mm_projector_layer_norm
            && !v.adapter_bias
            && v.projector_gelu_tanh_approximate
            && v.num_channels == 3
            && v.spatial_merge_size == 2
            && v.num_attention_heads > 0
            && v.hidden_size.is_multiple_of(16 * v.num_attention_heads);
        if !known {
            return Err(Error::Plan(
                "image encoder: a kind this backend does not compute".into(),
            ));
        }
        Ok(Shape {
            d: v.hidden_size as u32,
            inner: v.intermediate_size as u32,
            layers: v.num_hidden_layers,
            heads: v.num_attention_heads as u32,
            head: (v.hidden_size / v.num_attention_heads) as u32,
            out: p.dim as u32,
            patch: v.patch_size as u32,
            merge: v.spatial_merge_size as u32,
            side: v.max_image_size as u32,
            theta: v.rope_theta,
            eps: p.norm_eps as f32,
        })
    }
}

/// A matrix on the device: FP16 rows of `cols` columns.
#[derive(Clone, Copy, Debug)]
struct Wide {
    placement: usize,
    rows: u32,
    /// Columns of the input.
    base: u32,
    /// Columns with a low part.
    extra: u32,
    /// All columns, filled up.
    cols: u32,
    /// Columns the matrix holds: with all low parts, the input simply runs over it twice.
    stored: u32,
    /// Word of the column list in the parameters.
    list: u32,
}

struct Layer {
    attention_norm: u32,
    ffn_norm: u32,
    m: [Wide; 7],
}

/// The buffers of the largest picture so far.
#[derive(Clone, Copy)]
struct Buffers {
    patches: u32,
    /// Residual, `[patches, d]`.
    h: BufferId,
    /// Outputs of the products.
    t: BufferId,
    /// FP16 inputs of the products.
    x: BufferId,
    /// Queries, keys and values by head.
    att: BufferId,
    /// Scales of the feed-forward rows.
    scales: BufferId,
}

/// The encoder, loaded.
pub struct VisionEncoder {
    shape: Shape,
    options: VisionOptions,
    arena: Arena,
    params: BufferId,
    /// Word of the table of turns.
    turns: u32,
    conv: Wide,
    ln_pre: u32,
    layers: Vec<Layer>,
    last_norm: u32,
    merge: Wide,
    adapter_in: Wide,
    adapter_out: Wide,
    buffers: Option<Buffers>,
}

/// A picture being computed.
pub struct Encoding {
    cols: u32,
    rows: u32,
    next: usize,
    /// Submissions so far and the longest one in seconds.
    pub submissions: u32,
    /// Longest submission so far in seconds.
    pub longest_s: f64,
    /// Device seconds so far.
    pub seconds: f64,
    /// Runs every stage by itself and adds its time to `stages` (measurements only: slower).
    pub by_stage: bool,
    /// Device seconds per stage.
    pub stages: BTreeMap<String, f64>,
}

fn half_bits(v: f32) -> u16 {
    let r = fp16(v);
    let a = r.abs();
    let sign = ((r.to_bits() >> 16) & 0x8000) as u16;
    let magnitude = if a.is_infinite() {
        0x7c00
    } else if a >= 2f32.powi(-14) {
        ((a.to_bits() >> 13) - 0x1_c000) as u16
    } else {
        (a * 16_777_216.0) as u16
    };
    sign | magnitude
}

/// The FP16 rows of a matrix with its extra columns, filled up with zeros.
fn widen(values: &[f32], base: usize, list: &[u32], cols: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() / base * cols * 2);
    for row in values.chunks_exact(base) {
        let extra = list.iter().map(|&c| row[c as usize]);
        let wide = row.iter().copied().chain(extra);
        let filled = wide.chain(std::iter::repeat_n(0.0, cols - base - list.len()));
        out.extend(filled.flat_map(|v| half_bits(v).to_le_bytes()));
    }
    out
}

/// All columns of an input with `extra` low parts, and the columns its matrix holds.
fn wide_cols(base: u32, extra: u32) -> (u32, u32) {
    let cols = (base + extra).next_multiple_of(SLAB);
    let twice = extra == base && base.is_multiple_of(SLAB);
    (cols, if twice { base } else { cols })
}

/// Bytes of the buffers for `n` patches: residual, products, inputs, heads, scales. `cols` are
/// the widest inputs of the patches, attention, the feed-forward and the projector.
fn buffer_sizes(s: &Shape, attention: Operands, cols: [u32; 4], n: u32) -> [u64; 5] {
    let n64 = u64::from(n);
    let ffn = u64::from(n.min(FFN_ROWS + 128));
    let t = (n64 * u64::from(3 * s.d))
        .max(ffn * u64::from(2 * s.inner))
        .max(n64 / 4 * u64::from(s.out));
    let rows = [n64, n64, ffn, n64 / 4];
    let x = rows.iter().zip(cols).map(|(r, c)| r * u64::from(c)).max();
    // The matrix kernel reads up to a slab of rows past the last one.
    let (keys, values) = attention.words(s.head);
    let att = (n64 * u64::from(s.heads) + 64) * u64::from(2 * keys + values);
    [
        n64 * u64::from(s.d) * 4,
        t * 4,
        x.unwrap_or(0) * 2,
        att * 4,
        ffn * 4,
    ]
}

/// Device bytes the encoder of a model will take, before anything is loaded: at most what
/// [`VisionEncoder::bytes`] says afterwards, but for the rounding of the arena.
///
/// # Errors
/// If the model has no encoder of this kind.
pub fn planned_bytes(params: &moe_format::ModelParams, options: &VisionOptions) -> Result<u64> {
    let s = Shape::of(params)?;
    let mut weights = 0u64;
    let mut matrix = |rows: u32, base: u32, listed: Option<usize>| {
        let extra = match (&options.extra, listed) {
            (_, Some(n)) => n as u32,
            (Extra::None, None) => 0,
            _ => base,
        };
        let (cols, stored) = wide_cols(base, extra);
        weights += u64::from(rows) * u64::from(stored) * 2;
        cols
    };
    let conv = matrix(s.d, 3 * s.patch * s.patch, None);
    let (mut attention, mut ffn) = (0, 0);
    for index in 0..s.layers {
        for (i, input) in INPUTS.into_iter().enumerate() {
            let (rows, base) = match i {
                0..=3 => (s.d, s.d),
                4 | 5 => (s.inner, s.d),
                _ => (s.d, s.inner),
            };
            let listed = match &options.extra {
                Extra::Listed(l) => Some(l.get(index).map_or(0, |l| l[input].len())),
                _ => None,
            };
            let cols = matrix(rows, base, listed);
            let widest = if i < 4 { &mut attention } else { &mut ffn };
            *widest = cols.max(*widest);
        }
    }
    let projector = [
        matrix(s.d, s.d * s.merge * s.merge, None),
        matrix(s.out, s.d, None),
        matrix(s.out, s.out, None),
    ];
    let widest = projector.into_iter().max().unwrap_or(0);
    let n = (s.side / s.patch).pow(2);
    let cols = [conv, attention, ffn, widest];
    let buffers = buffer_sizes(&s, options.attention, cols, n);
    Ok(weights + buffers.iter().sum::<u64>())
}

impl VisionEncoder {
    /// Loads the image encoder of a checkpoint.
    ///
    /// # Errors
    /// If the checkpoint has no encoder of this kind, a list names a column that does not
    /// exist, or the device lacks memory or the matrix instruction.
    pub fn load(
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        checkpoint: &MistralCheckpoint,
        options: VisionOptions,
    ) -> Result<VisionEncoder> {
        let p = checkpoint.params();
        let shape = Shape::of(p)?;
        if options.matrix {
            f16::det::ensure_deterministic(gpu, kernels)?;
        }

        // Layout first: every matrix with its list, then the arena in one go.
        let mut words: Vec<u32> = Vec::new();
        let mut plan = ArenaPlan::for_device(gpu.caps())?;
        let mut jobs: Vec<(Wide, VisionPart, Vec<u32>)> = Vec::new();
        let mut matrix = |part: VisionPart, listed: Option<&Vec<u32>>, words: &mut Vec<u32>| {
            let view = checkpoint
                .weight(&TensorKey::Vision(part))
                .map_err(broken)?;
            let rows = view.shape()[0] as u32;
            let base = view.shape()[1..].iter().product::<usize>() as u32;
            let list: Vec<u32> = match (&options.extra, listed) {
                (_, Some(list)) => list.clone(),
                (Extra::None, None) => Vec::new(),
                _ => (0..base).collect(),
            };
            if !list.len().is_multiple_of(2) || list.iter().any(|&c| c >= base) {
                return Err(Error::Plan(
                    "image encoder: a list of columns that does not fit".into(),
                ));
            }
            let extra = list.len() as u32;
            let (cols, stored) = wide_cols(base, extra);
            let name = TensorKey::Vision(part).name();
            let wide = Wide {
                placement: plan.place(&name, u64::from(rows), u64::from(stored) * 2)?,
                rows,
                base,
                extra,
                cols,
                stored,
                list: words.len() as u32,
            };
            words.extend(&list);
            jobs.push((wide, part, list));
            Ok(wide)
        };
        let values = |part: VisionPart| -> Result<Vec<f32>> {
            let view = checkpoint
                .weight(&TensorKey::Vision(part))
                .map_err(broken)?;
            view.decode_f32().map_err(broken)
        };
        let gain = |part: VisionPart, words: &mut Vec<u32>| -> Result<u32> {
            let at = words.len() as u32;
            words.extend(values(part)?.iter().map(|v| v.to_bits()));
            Ok(at)
        };
        let conv = matrix(VisionPart::PatchConv, None, &mut words)?;
        let ln_pre = gain(VisionPart::LnPre, &mut words)?;
        let mut layers = Vec::with_capacity(shape.layers);
        for index in 0..shape.layers {
            let lists = match &options.extra {
                Extra::Listed(lists) => Some(lists.get(index).ok_or_else(|| {
                    Error::Plan("image encoder: lists of columns for fewer layers".into())
                })?),
                _ => None,
            };
            let mut m = Vec::with_capacity(7);
            for (i, part) in MATRICES.into_iter().enumerate() {
                let list = lists.map(|l| &l[INPUTS[i]]);
                m.push(matrix(VisionPart::Layer { index, part }, list, &mut words)?);
            }
            layers.push(Layer {
                attention_norm: gain(
                    VisionPart::Layer {
                        index,
                        part: Part::AttentionNorm,
                    },
                    &mut words,
                )?,
                ffn_norm: gain(
                    VisionPart::Layer {
                        index,
                        part: Part::FfnNorm,
                    },
                    &mut words,
                )?,
                m: m.try_into()
                    .map_err(|_| Error::Plan("image encoder: matrices".into()))?,
            });
        }
        let last_norm = gain(VisionPart::PreProjectorNorm, &mut words)?;
        let merge = matrix(VisionPart::PatchMerger, None, &mut words)?;
        let adapter_in = matrix(VisionPart::AdapterIn, None, &mut words)?;
        let adapter_out = matrix(VisionPart::AdapterOut, None, &mut words)?;
        let turns = words.len() as u32;
        let positions = 2 * (shape.side / shape.patch);
        words.resize(words.len() + (positions * shape.head / 2) as usize, 0);

        let mut arena = Arena::create(gpu, plan)?;
        for (wide, part, list) in jobs {
            let mut rows = values(part)?;
            if part == VisionPart::PatchMerger {
                rows = by_patch(
                    &rows,
                    wide.base as usize,
                    (shape.merge * shape.merge) as usize,
                );
            }
            let kept = if wide.stored == wide.base {
                &[][..]
            } else {
                &list[..]
            };
            let data = widen(&rows, wide.base as usize, kept, wide.stored as usize);
            arena.upload(gpu, kernels, wide.placement, &data, UploadMode::GpuCopy)?;
        }
        let params = gpu.create_buffer(words.len() as u64 * 4)?;
        gpu.write_u32(params, 0, &words)?;
        Ok(VisionEncoder {
            shape,
            options,
            arena,
            params,
            turns,
            conv,
            ln_pre,
            layers,
            last_norm,
            merge,
            adapter_in,
            adapter_out,
            buffers: None,
        })
    }

    /// Bytes of the weights and of the buffers for the largest picture.
    pub fn bytes(&self) -> (u64, u64) {
        (
            self.arena.plan().total_bytes(),
            self.sizes(self.largest()).iter().sum(),
        )
    }

    /// Patches of the largest picture.
    fn largest(&self) -> u32 {
        (self.shape.side / self.shape.patch).pow(2)
    }

    /// Makes the buffers for the largest picture, so that none has to be made later.
    ///
    /// # Errors
    /// If the device lacks memory.
    pub fn reserve(&mut self, gpu: &mut Gpu) -> Result<()> {
        self.make_buffers(gpu, self.largest())
    }

    /// Computes the smallest picture, so that every kernel is built before the first request: a
    /// server that may only use checked kernels ends at the start if one is missing, and not at
    /// the first picture.
    ///
    /// # Errors
    /// If a kernel cannot be built or the device fails.
    pub fn warm(&mut self, gpu: &mut Gpu, kernels: &mut Kernels) -> Result<()> {
        let side = (self.shape.patch * self.shape.merge) as usize;
        let mut picture = self.begin(gpu, &vec![0.0; 3 * side * side], side, side)?;
        while !picture.step(gpu, kernels, self)? {}
        Ok(())
    }

    /// How the encoder cuts pictures.
    pub fn picture_shape(&self) -> moe_core::PictureShape {
        moe_core::PictureShape {
            patch: self.shape.patch,
            merge: self.shape.merge,
            max_side: self.shape.side,
        }
    }

    /// Bytes of the buffers for `n` patches.
    fn sizes(&self, n: u32) -> [u64; 5] {
        let widest = |list: &[Wide]| list.iter().map(|m| m.cols).max().unwrap_or(0);
        let layers = |part: std::ops::Range<usize>| {
            let of = self.layers.iter().map(|l| widest(&l.m[part.clone()]));
            of.max().unwrap_or(0)
        };
        let cols = [
            self.conv.cols,
            layers(0..4),
            layers(4..7),
            widest(&[self.merge, self.adapter_in, self.adapter_out]),
        ];
        buffer_sizes(&self.shape, self.options.attention, cols, n)
    }

    fn free_buffers(&mut self, gpu: &mut Gpu) {
        if let Some(b) = self.buffers.take() {
            for b in [b.h, b.t, b.x, b.att, b.scales] {
                gpu.destroy_buffer(b);
            }
        }
    }

    /// Releases everything on the device.
    pub fn free(mut self, gpu: &mut Gpu) {
        self.free_buffers(gpu);
        gpu.destroy_buffer(self.params);
        self.arena.free(gpu);
    }

    /// Begins a picture: normalised values `[channel, row, column]`.
    ///
    /// # Errors
    /// If the sides are not whole tokens or too long, or the device lacks memory.
    pub fn begin(
        &mut self,
        gpu: &mut Gpu,
        pixels: &[f32],
        width: usize,
        height: usize,
    ) -> Result<Encoding> {
        let s = self.shape;
        let cell = (s.patch * s.merge) as usize;
        let fits = width > 0
            && height > 0
            && width.is_multiple_of(cell)
            && height.is_multiple_of(cell)
            && width.max(height) <= s.side as usize
            && pixels.len() == 3 * width * height;
        if !fits {
            return Err(Error::Range(format!(
                "a picture of {width} x {height} pixels"
            )));
        }
        let patch = s.patch as usize;
        let (cols, rows) = (width / patch, height / patch);
        let n = (cols * rows) as u32;
        self.make_buffers(gpu, n)?;
        let b = self.buffers()?;
        // The pixels come from the host, so their two parts are made here.
        let (base, extra) = (self.conv.base as usize, self.conv.extra as usize);
        let mut row = vec![0f32; base];
        let mut bytes: Vec<u8> = Vec::with_capacity(cols * self.conv.cols as usize * 2);
        for y in 0..rows {
            bytes.clear();
            for x in 0..cols {
                let lines = pixels.chunks_exact(width * height).flat_map(|plane| {
                    (0..patch).map(move |i| &plane[(y * patch + i) * width + x * patch..][..patch])
                });
                for (to, line) in row.chunks_exact_mut(patch).zip(lines) {
                    to.copy_from_slice(line);
                }
                let low = row[..extra].iter().map(|v| fp16(v - fp16(*v)));
                let fill = std::iter::repeat_n(0.0, self.conv.cols as usize - base - extra);
                let all = row.iter().copied().chain(low).chain(fill);
                bytes.extend(all.flat_map(|v| half_bits(v).to_le_bytes()));
            }
            gpu.write_bytes(b.x, (y * bytes.len()) as u64, &bytes)?;
        }
        let pairs = s.head as usize / 2;
        let angle = |position: usize, t: usize| {
            let a = position as f64 * s.theta.powf(-(t as f64) / pairs as f64);
            [(a.cos() as f32).to_bits(), (a.sin() as f32).to_bits()]
        };
        let turns: Vec<u32> = (0..rows)
            .flat_map(|y| (0..pairs).step_by(2).flat_map(move |t| angle(y, t)))
            .chain((0..cols).flat_map(|x| (1..pairs).step_by(2).flat_map(move |t| angle(x, t))))
            .collect();
        gpu.write_u32(self.params, u64::from(self.turns), &turns)?;
        Ok(Encoding {
            cols: cols as u32,
            rows: rows as u32,
            next: 0,
            submissions: 0,
            longest_s: 0.0,
            seconds: 0.0,
            by_stage: false,
            stages: BTreeMap::new(),
        })
    }

    /// Makes the buffers for `n` patches unless there are ones as large.
    fn make_buffers(&mut self, gpu: &mut Gpu, n: u32) -> Result<()> {
        if self.buffers.is_none_or(|b| b.patches < n) {
            self.free_buffers(gpu);
            let sizes = self.sizes(n);
            let mut made = Vec::new();
            for bytes in sizes {
                match gpu.create_buffer(bytes) {
                    Ok(b) => made.push(b),
                    Err(e) => {
                        made.into_iter().for_each(|b| gpu.destroy_buffer(b));
                        return Err(e);
                    }
                }
            }
            self.buffers = Some(Buffers {
                patches: n,
                h: made[0],
                t: made[1],
                x: made[2],
                att: made[3],
                scales: made[4],
            });
        }
        Ok(())
    }

    fn buffers(&self) -> Result<Buffers> {
        self.buffers
            .ok_or_else(|| Error::Plan("image encoder: no picture was begun".into()))
    }

    /// The vectors of a finished picture, one of the text model's width per token.
    ///
    /// # Errors
    /// If steps are left.
    pub fn vectors(&self, gpu: &Gpu, e: &Encoding) -> Result<Vec<f32>> {
        if !e.done(self) {
            return Err(Error::Plan(
                "image encoder: the picture is not finished".into(),
            ));
        }
        let tokens = (e.cols * e.rows / 4) as usize;
        gpu.read_f32(self.buffers()?.t, 0, tokens * self.shape.out as usize)
    }

    /// The residual of the picture (tests).
    #[doc(hidden)]
    pub fn residual(&self, gpu: &Gpu, e: &Encoding) -> Result<Vec<f32>> {
        gpu.read_f32(
            self.buffers()?.h,
            0,
            (e.cols * e.rows * self.shape.d) as usize,
        )
    }
}

fn broken(e: moe_format::Error) -> Error {
    Error::Plan(format!("image encoder: {e}"))
}

/// The columns of the merging matrix by patch. The model counts value 0 of all four patches,
/// then value 1; by patch, the input is simply four rows side by side.
fn by_patch(rows: &[f32], cols: usize, patches: usize) -> Vec<f32> {
    let d = cols / patches;
    rows.chunks_exact(cols)
        .flat_map(|row| (0..cols).map(move |c| row[(c % d) * patches + c / d]))
        .collect()
}

/// Stages of one program with the units of each.
struct Steps<'a> {
    gpu: &'a mut Gpu,
    kernels: &'a mut Kernels,
    stages: Vec<Stage>,
    units: Vec<u32>,
}

impl Steps<'_> {
    fn pipeline(&mut self, key: &VisionKey) -> Result<PipelineId> {
        let id = key.id();
        if let Some(p) = self.gpu.known_pipeline(&id) {
            return Ok(p);
        }
        let glsl = key.glsl()?;
        if key.cooperative() {
            return f16::pipeline(self.gpu, self.kernels, &id, &glsl, 32);
        }
        let spirv = self.kernels.compiler.spirv(&glsl)?;
        self.gpu.pipeline(&id, &spirv)
    }

    #[allow(clippy::too_many_arguments)]
    fn push(
        &mut self,
        label: &str,
        pipeline: PipelineId,
        buffers: [BufferId; 5],
        pc: &[(usize, u32)],
        x_groups: u32,
        units: u32,
        unit_s: f64,
        wait: bool,
    ) {
        let mut words = [0u32; PC_WORDS];
        for (i, v) in pc {
            words[*i] = *v;
        }
        self.stages.push(Stage::Work(Work {
            label: format!("vision {label}"),
            pipeline,
            buffers,
            pc: words,
            x_groups,
            max_units: units,
            seconds_per_unit: unit_s,
            weight_bytes_per_unit: 0,
            barrier_before: wait,
            count_source: self.units.len(),
        }));
        self.units.push(units);
    }

    /// A kernel with one workgroup per row.
    fn rows(
        &mut self,
        label: &str,
        key: VisionKey,
        buffers: [BufferId; 5],
        pc: &[(usize, u32)],
        rows: u32,
    ) -> Result<()> {
        let p = self.pipeline(&key)?;
        // Some ten thousand values per row, read and written.
        self.push(label, p, buffers, pc, 1, rows, 4e-6, true);
        Ok(())
    }
}

impl Encoding {
    fn chunks(&self) -> usize {
        {
            let n = self.cols * self.rows;
            n.div_ceil(step_rows(n)) as usize
        }
    }

    /// Steps of a picture: patches, then per layer the attention and the pieces of the
    /// feed-forward, then the last norm and the projector.
    fn steps(&self, v: &VisionEncoder) -> usize {
        1 + v.layers.len() * (1 + self.chunks()) + 2
    }

    /// Whether every step has run.
    pub fn done(&self, v: &VisionEncoder) -> bool {
        self.next >= self.steps(v)
    }

    fn run(&mut self, gpu: &mut Gpu, stages: &[Stage], units: &[u32], rows: u32) -> Result<()> {
        let program = Program::build(gpu, stages, 20e-6)?;
        let ran = program.run(gpu, units, rows, RunMode::Measured);
        program.free(gpu);
        let stats = ran?;
        self.submissions += stats.submissions;
        self.seconds += stats.total_s;
        self.longest_s = self.longest_s.max(stats.longest_s);
        Ok(())
    }

    /// Runs the next step. Returns whether the picture is finished.
    ///
    /// # Errors
    /// If a kernel cannot be built or the device fails.
    pub fn step(
        &mut self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        v: &VisionEncoder,
    ) -> Result<bool> {
        if self.done(v) {
            return Ok(true);
        }
        let mut s = Steps {
            gpu,
            kernels,
            stages: Vec::new(),
            units: Vec::new(),
        };
        let n = self.cols * self.rows;
        let per_layer = 1 + self.chunks();
        let rows = match self.next {
            0 => {
                v.patches(&mut s, n)?;
                n
            }
            i if i <= v.layers.len() * per_layer => {
                let layer = &v.layers[(i - 1) / per_layer];
                match (i - 1) % per_layer {
                    0 => {
                        v.attention(&mut s, layer, n, self.cols, self.rows)?;
                        n
                    }
                    c => {
                        let first = (c as u32 - 1) * step_rows(n);
                        let rows = step_rows(n).min(n - first);
                        v.feed_forward(&mut s, layer, first, rows)?;
                        rows
                    }
                }
            }
            i if i + 2 == self.steps(v) => {
                v.last_norm(&mut s, n)?;
                n
            }
            _ => {
                v.project(&mut s, n / 4, self.cols)?;
                n / 4
            }
        };
        let Steps {
            gpu, stages, units, ..
        } = s;
        if self.by_stage {
            for (stage, units) in stages.into_iter().zip(units) {
                let Stage::Work(mut work) = stage else {
                    continue;
                };
                work.count_source = 0;
                let label = work.label.clone();
                let before = self.seconds;
                self.run(gpu, &[Stage::Work(work)], &[units], rows)?;
                *self.stages.entry(label).or_default() += self.seconds - before;
            }
        } else {
            self.run(gpu, &stages, &units, rows)?;
        }
        self.next += 1;
        Ok(self.done(v))
    }
}

impl VisionEncoder {
    fn pack(&self, d: u32, m: &Wide, merge: bool, gelu: bool) -> VisionKey {
        VisionKey::Pack {
            d,
            extra: m.extra,
            merge,
            gelu,
        }
    }

    /// Product of the FP16 rows in `x` with a matrix, to `t` from word `out` on.
    #[allow(clippy::too_many_arguments)]
    fn product(
        &self,
        s: &mut Steps<'_>,
        label: &str,
        m: &Wide,
        rows: u32,
        out: u32,
        stride: u32,
        wait: bool,
    ) -> Result<()> {
        let b = self.buffers()?;
        let place = self.arena.plan().placement(m.placement)?.clone();
        for (i, seg) in place.segments.iter().enumerate() {
            let w = self.arena.buffer(seg.chunk);
            let (count, first) = (seg.units as u32, seg.first_unit as u32);
            let wait = wait && i == 0;
            if self.options.matrix {
                let variant = if m.rows >= f16::dense128_from() {
                    f16::DENSE_WHX128
                } else {
                    f16::DENSE_WHX
                };
                let (id, glsl) = kern::dense(&variant, m.cols, m.stored)?;
                let p = f16::pipeline(s.gpu, s.kernels, &id, &glsl, variant.subgroup)?;
                let flops = 2.0 * f64::from(variant.tm()) * f64::from(m.cols) * f64::from(rows);
                s.push(
                    label,
                    p,
                    [w, b.x, b.t, self.params, self.params],
                    &[
                        (1, count),
                        (2, (seg.offset / 2) as u32),
                        (5, m.cols),
                        (6, out),
                        (7, stride),
                        (8, first),
                    ],
                    rows.div_ceil(variant.tn()),
                    count.div_ceil(variant.tm()),
                    flops / self.options.flops_per_s[0],
                    wait,
                );
            } else {
                let p = s.pipeline(&VisionKey::Product {
                    cols: m.cols,
                    stored: m.stored,
                })?;
                let flops = 2.0 * f64::from(count) * f64::from(m.cols);
                s.push(
                    label,
                    p,
                    [w, b.x, self.params, b.t, self.params],
                    &[
                        (1, count),
                        (2, (seg.offset / 4) as u32),
                        (7, m.cols / 2),
                        (5, out + first),
                        (6, stride),
                    ],
                    1,
                    rows,
                    flops / 0.05e12,
                    wait,
                );
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn norm(
        &self,
        s: &mut Steps<'_>,
        from: BufferId,
        base: u32,
        gain: u32,
        to: BufferId,
        m: Option<&Wide>,
        rows: u32,
    ) -> Result<()> {
        let d = self.shape.d;
        let key = VisionKey::Norm {
            d,
            extra: m.map_or(0, |m| m.extra),
            eps_bits: self.shape.eps.to_bits(),
            half: m.is_some(),
        };
        let stride = m.map_or(d, |m| m.cols / 2);
        let list = m.map_or(0, |m| m.list);
        s.rows(
            "norm",
            key,
            [self.params, from, from, to, to],
            &[(1, base), (2, d), (3, gain), (4, list), (6, stride)],
            rows,
        )
    }

    fn patches(&self, s: &mut Steps<'_>, n: u32) -> Result<()> {
        let b = self.buffers()?;
        self.product(s, "patches", &self.conv, n, 0, self.shape.d, true)?;
        self.norm(s, b.t, 0, self.ln_pre, b.h, None, n)
    }

    fn attention(&self, s: &mut Steps<'_>, l: &Layer, n: u32, cols: u32, rows: u32) -> Result<()> {
        let b = self.buffers()?;
        let Shape { d, heads, head, .. } = self.shape;
        let [wq, wk, wv, wo, ..] = &l.m;
        self.norm(s, b.h, 0, l.attention_norm, b.x, Some(wq), n)?;
        for (i, (name, m)) in [("queries", wq), ("keys", wk), ("values", wv)]
            .into_iter()
            .enumerate()
        {
            self.product(s, name, m, n, i as u32 * d, 3 * d, i == 0)?;
        }
        let operands = self.options.attention;
        let of_rows = self.turns;
        let of_cols = of_rows + rows * head / 2;
        let key = VisionKey::Heads {
            heads,
            head,
            operands,
        };
        let pc = [
            (1, 0),
            (2, 3 * d),
            (3, d),
            (4, 2 * d),
            (8, of_rows),
            (9, of_cols),
            (10, cols),
            (11, n),
        ];
        s.rows(
            "heads",
            key,
            [self.params, b.t, b.scales, b.att, b.att],
            &pc,
            n,
        )?;

        // A half of a head is a whole number of fragments.
        let matrix = self.options.matrix && operands != Operands::F32 && head.is_multiple_of(32);
        let kw = operands.words(head).0;
        let per_head = n.div_ceil(queries(matrix));
        let p = s.pipeline(&VisionKey::Attend {
            head,
            operands,
            matrix,
        })?;
        let pairs = f64::from(queries(matrix)) * f64::from(n);
        let flops = 2.0 * pairs * f64::from(head * operands.passes());
        let rate = if matrix {
            self.options.flops_per_s[1]
        } else {
            0.05e12
        };
        let pc = [
            (1, 0),
            (3, heads * n * kw),
            (4, 2 * heads * n * kw),
            (5, 0),
            (6, 3 * d),
            (7, 0),
            (11, n),
            (12, per_head),
        ];
        s.push(
            "attention",
            p,
            [self.params, b.att, b.scales, b.t, b.t],
            &pc,
            1,
            heads * per_head,
            flops / rate,
            true,
        );

        let pc = [(1, 0), (2, 3 * d), (4, wo.list), (6, wo.cols / 2)];
        s.rows(
            "pack",
            self.pack(d, wo, false, false),
            [self.params, b.t, b.t, b.x, b.x],
            &pc,
            n,
        )?;
        self.product(s, "output", wo, n, 0, d, true)?;
        s.rows(
            "add",
            VisionKey::Add { d, scaled: false },
            [b.t, b.t, b.scales, b.h, b.h],
            &[(2, d), (6, d)],
            n,
        )
    }

    fn feed_forward(&self, s: &mut Steps<'_>, l: &Layer, first: u32, rows: u32) -> Result<()> {
        let b = self.buffers()?;
        let Shape { d, inner, .. } = self.shape;
        let [.., w1, w3, w2] = &l.m;
        self.norm(s, b.h, first * d, l.ffn_norm, b.x, Some(w1), rows)?;
        self.product(s, "w1", w1, rows, 0, 2 * inner, true)?;
        self.product(s, "w3", w3, rows, inner, 2 * inner, false)?;
        let pc = [
            (1, 0),
            (2, 2 * inner),
            (3, inner),
            (4, w2.list),
            (6, w2.cols / 2),
            (7, 0),
        ];
        s.rows(
            "gate",
            VisionKey::Gate {
                d: inner,
                extra: w2.extra,
            },
            [self.params, b.t, b.t, b.x, b.scales],
            &pc,
            rows,
        )?;
        self.product(s, "w2", w2, rows, 0, d, true)?;
        let pc = [(2, d), (5, first * d), (6, d), (7, 0)];
        s.rows(
            "add",
            VisionKey::Add { d, scaled: true },
            [b.t, b.t, b.scales, b.h, b.h],
            &pc,
            rows,
        )
    }

    fn last_norm(&self, s: &mut Steps<'_>, n: u32) -> Result<()> {
        let b = self.buffers()?;
        self.norm(s, b.h, 0, self.last_norm, b.t, None, n)
    }

    fn project(&self, s: &mut Steps<'_>, tokens: u32, cols: u32) -> Result<()> {
        let b = self.buffers()?;
        let Shape { d, out, .. } = self.shape;
        let to_x = [self.params, b.t, b.t, b.x, b.x];
        let m = &self.merge;
        let pc = [(2, d), (3, cols), (4, m.list), (6, m.cols / 2)];
        s.rows("merge", self.pack(d, m, true, false), to_x, &pc, tokens)?;
        self.product(s, "merge", m, tokens, 0, d, true)?;
        let m = &self.adapter_in;
        s.rows(
            "pack",
            self.pack(d, m, false, false),
            to_x,
            &[(2, d), (4, m.list), (6, m.cols / 2)],
            tokens,
        )?;
        self.product(s, "adapter in", m, tokens, 0, out, true)?;
        let m = &self.adapter_out;
        s.rows(
            "gelu",
            self.pack(out, m, false, true),
            to_x,
            &[(2, out), (4, m.list), (6, m.cols / 2)],
            tokens,
        )?;
        self.product(s, "adapter out", m, tokens, 0, out, true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_built_in_lists_name_columns_once() {
        let Extra::Listed(lists) = early_layers(3) else {
            panic!("lists");
        };
        assert_eq!(lists.len(), 30);
        for (index, layer) in lists.iter().enumerate() {
            for (input, list) in layer.iter().enumerate() {
                let all = index < 3 && input != 3;
                assert_eq!(list.len(), if all { 2048 } else { 64 });
                assert!(list.is_sorted_by(|a, b| a < b));
                assert!(list[list.len() - 1] < if input == 3 { 6144 } else { 2048 });
            }
        }
    }

    #[test]
    fn halves_hold_the_rounded_value() {
        for (v, bits) in [
            (0.0, 0),
            (1.0, 0x3c00),
            (-2.5, 0xc100),
            (6e-8, 1),
            (65504.0, 0x7bff),
            (1e6, 0x7c00),
            (2f32.powi(-14), 0x0400),
        ] {
            assert_eq!(half_bits(v), bits, "{v}");
        }
        let wide = widen(&[1.0, -2.5, 0.0, 1.0], 2, &[1, 0], 6);
        assert_eq!(wide.len(), 24);
        assert_eq!(wide[..12], [0, 0x3c, 0, 0xc1, 0, 0xc1, 0, 0x3c, 0, 0, 0, 0]);
    }

    #[test]
    fn the_merging_matrix_takes_patches_side_by_side() {
        // Two values per patch, four patches: a value v of patch p stands at 4 v + p.
        let row: Vec<f32> = (0..8).map(|v| v as f32).collect();
        assert_eq!(
            by_patch(&row, 8, 4),
            [0.0, 4.0, 1.0, 5.0, 2.0, 6.0, 3.0, 7.0]
        );
    }
}
