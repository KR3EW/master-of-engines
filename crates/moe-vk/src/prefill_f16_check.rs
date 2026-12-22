//! The check that replaces bit equality for the class `DeviceF16`: every
//! checked output of a product lies within a bound of the exact value
//! computed from the device's own inputs.
//!
//! # The bound
//!
//! One step of the matrix instruction adds 16 products to an `f32`
//! accumulator `C`. Measured on the target device (1.2 million values of
//! bit patterns and random data, no exception), and assumed here:
//!
//! ```text
//! |D - (C + sum a_i b_i)| <= sum 2^(E(a_i) + E(b_i) - 21) + 2^-21 (|C| + sum |a_i b_i|)
//! ```
//!
//! with `E(v)` the FP16 exponent of `v` (`-14` for subnormals). An output
//! of `K` columns is `K / 16` such steps in column order, the first with
//! `C = 0`, each with the accumulator of the step before. The accumulator
//! after step `k` is at most `|P_k| + B_k` in magnitude, with `P_k` the
//! exact partial sum of steps `1..=k` and `B_k` the bound so far, so
//!
//! ```text
//! B_K = sum_k [ sum_(i in k) 2^(E(a_i)+E(b_i)-21) + 2^-21 (|P_(k-1)| + B_(k-1) + sum_(i in k) |a_i b_i|) ]
//! ```
//!
//! The exact value is computed in `f64` (products of two FP16 numbers are
//! exact; the sum adds at most `K 2^-53 S_K`, added to the bound).
//!
//! The inputs `a` (weights decoded to `f32`, rounded to FP16) and `b`
//! (activations rounded to FP16) are the device's own: the check reads the
//! activations the device used, so an error in an earlier product does not
//! propagate into the bound of a later one. Propagating through a chain
//! instead would cost a full FP16 unit (`2^-11` relative) wherever a
//! deviation moves an activation across a rounding boundary: no useful
//! bound.
//!
//! Tails: `Store` and the down-projection compare `|y - exact| <= B`. The
//! activation `(max(0, c tanh(x/c)))^2` is monotone: the device value must
//! lie between the deterministic function at `exact - B` and at `exact + B`
//! (two units of the last place of slack for the function's own rounding).
//! The stream write is checked on its stored update `u = y` (or `y +
//! addend`, one more half unit).

use std::sync::Mutex;

use serde_json::{Value, json};

use crate::arena::Arena;
use crate::device::{BufferId, Gpu};
use crate::error::Result;
use crate::kernelgen::WeightFormat;
use crate::prefill::kern::PfEpilogue;
use crate::prefill::ops::{Live, PfCost, Piece, ProdSpec};
use crate::seq::Stage;
use moe_twin::format::PackedMatrix;
use moe_twin::pvariant::fp16;

/// FP16 exponent of a non-zero FP16 value (`-14` for subnormals).
pub fn e16(v: f32) -> i32 {
    let e = ((v.to_bits() >> 23) & 0xff) as i32 - 127;
    e.max(-14)
}

/// Exact dot product (`f64`) and its bound for the device, `w` and `x`
/// already FP16 values; accumulation in steps of 16 columns.
pub fn dot_and_bound(w: &[f32], x: &[f32]) -> (f64, f64) {
    let mut exact = 0f64;
    let mut b = 0f64;
    let mut s_all = 0f64;
    for (wk, xk) in w.chunks(16).zip(x.chunks(16)) {
        let mut ex = 0f64;
        let mut mag = 0f64;
        let p_prev = exact.abs();
        for (&a, &c) in wk.iter().zip(xk) {
            let p = f64::from(a) * f64::from(c);
            exact += p;
            mag += p.abs();
            if a != 0.0 && c != 0.0 {
                ex += f64::from(e16(a) + e16(c) - 21).exp2();
            }
        }
        b += ex + (p_prev + b + mag) * (-21f64).exp2();
        s_all += mag;
    }
    b += w.len() as f64 * (-53f64).exp2() * s_all;
    (exact, b)
}

/// The software twin of the device instruction for tests: exact products,
/// `f32` accumulator per step of 16, and with `flip` a one-bit error at
/// `2^(E(a)+E(b)-23)` that grows the magnitude for every product whose
/// second factor is negative and whose position `i` satisfies `flip(i)`.
pub fn device_like_dot(w: &[f32], x: &[f32], flip: &dyn Fn(usize) -> bool) -> f32 {
    let mut acc = 0f32;
    let mut i = 0usize;
    for (wk, xk) in w.chunks(16).zip(x.chunks(16)) {
        let mut s = f64::from(acc);
        for (&a, &c) in wk.iter().zip(xk) {
            let mut p = f64::from(a) * f64::from(c);
            if c < 0.0 && a != 0.0 && flip(i) {
                let bit = f64::from(e16(a) + e16(c) - 23).exp2();
                p += if p < 0.0 { -bit } else { bit };
            }
            s += p;
            i += 1;
        }
        acc = s as f32;
    }
    acc
}

/// How a product output is checked.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Tail {
    /// The product itself.
    Plain,
    /// The activation with clamp `c`.
    Act(f32),
    /// The product plus an addend (stored update).
    Add,
}

/// Result of checking one output.
#[derive(Debug, Clone, Copy)]
pub struct Verdict {
    /// Used share of the bound (1 = at the bound; above 1: outside).
    pub used: f64,
    /// Inside the bound.
    pub ok: bool,
}

fn ulp(v: f32) -> f64 {
    let a = v.abs();
    if a == 0.0 || !a.is_finite() {
        return f64::from(f32::from_bits(1));
    }
    f64::from(f32::from_bits(a.to_bits() + 1) - a)
}

/// Checks one device output `got` of row `w` (FP16 weights) times
/// activation row `x` (the device's `f32` activations, rounded here), with
/// the tail and its addend.
pub fn check_output(w16: &[f32], x: &[f32], tail: Tail, addend: f32, got: f32) -> Verdict {
    let x16: Vec<f32> = x.iter().map(|&v| fp16(v)).collect();
    check_rounded(w16, &x16, tail, addend, got)
}

fn check_rounded(w16: &[f32], x16: &[f32], tail: Tail, addend: f32, got: f32) -> Verdict {
    let (exact, b) = dot_and_bound(w16, x16);
    if !got.is_finite() {
        return Verdict {
            used: f64::INFINITY,
            ok: false,
        };
    }
    match tail {
        Tail::Plain => {
            let d = (f64::from(got) - exact).abs();
            let used = if b > 0.0 {
                d / b
            } else if d == 0.0 {
                0.0
            } else {
                f64::INFINITY
            };
            Verdict {
                used,
                ok: used <= 1.0,
            }
        }
        Tail::Add => {
            let want = exact + f64::from(addend);
            let bb = b + 0.5 * ulp(got);
            let d = (f64::from(got) - want).abs();
            let used = if bb > 0.0 { d / bb } else { 0.0 };
            Verdict {
                used,
                ok: used <= 1.0,
            }
        }
        Tail::Act(c) => act_verdict(exact, b, c, got),
    }
}

/// Order-preserving key of an `f32` (the integers are ordered as the
/// numbers; `-0.0` just below `+0.0`).
fn key(v: f32) -> i64 {
    let b = v.to_bits();
    if b & 0x8000_0000 != 0 {
        -i64::from(b & 0x7fff_ffff) - 1
    } else {
        i64::from(b)
    }
}

fn from_key(k: i64) -> f32 {
    if k >= 0 {
        f32::from_bits(k as u32)
    } else {
        f32::from_bits(0x8000_0000 | (-k - 1) as u32)
    }
}

/// The activation tail, without any slack: the device computes the product
/// `y` (an `f32` within `[exact - b, exact + b]`) and then the deterministic
/// function `act` of the model, the same function as
/// [`moe_twin::mathfn::act`] bit for bit. `act` is monotone non-decreasing
/// on every `f32` (checked exhaustively by a test for the clamp 16), so the
/// device value must be `act(y)` for an `f32` `y` in the interval, and the
/// `y` that give it form one run of consecutive `f32` values. The share of
/// the bound used is the distance from `exact` to the nearest such `y`, over
/// `b`; no such `y` means outside.
pub fn act_verdict(exact: f64, b: f64, c: f32, got: f32) -> Verdict {
    let f = |y: f32| moe_twin::mathfn::act(y, c, 1.0 / c);
    // The f32 range inside the interval.
    let lo32 = {
        let v = (exact - b) as f32;
        if f64::from(v) < exact - b {
            from_key(key(v) + 1)
        } else {
            v
        }
    };
    let hi32 = {
        let v = (exact + b) as f32;
        if f64::from(v) > exact + b {
            from_key(key(v) - 1)
        } else {
            v
        }
    };
    if !got.is_finite() || key(lo32) > key(hi32) {
        return Verdict {
            used: f64::INFINITY,
            ok: false,
        };
    }
    let (klo, khi) = (key(lo32), key(hi32));
    // First key with act >= got and first key with act > got (monotone).
    let first = |pred: &dyn Fn(f32) -> bool| {
        let (mut a, mut z) = (klo, khi + 1);
        while a < z {
            let m = a + (z - a) / 2;
            if pred(from_key(m)) {
                z = m;
            } else {
                a = m + 1;
            }
        }
        a
    };
    let s = first(&|y| f(y) >= got);
    let t = first(&|y| f(y) > got);
    if s >= t {
        return Verdict {
            used: f64::INFINITY,
            ok: false,
        };
    }
    // The run of y with act(y) == got is [s, t); nearest to `exact`.
    let (ys, yt) = (f64::from(from_key(s)), f64::from(from_key(t - 1)));
    let d = if exact < ys {
        ys - exact
    } else if exact > yt {
        exact - yt
    } else {
        0.0
    };
    let used = if b > 0.0 {
        d / b
    } else if d == 0.0 {
        0.0
    } else {
        f64::INFINITY
    };
    Verdict {
        used,
        ok: used <= 1.0,
    }
}

/// What to copy for the check (first chunk of a prompt).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AuditPlan {
    /// Rows of the chunk per product (from row 0).
    pub rows: u32,
    /// Matrix rows checked per product (spread evenly; all when larger).
    pub outputs: u32,
    /// Bytes of copies at most (later products are not copied).
    pub max_bytes: u64,
}

impl Default for AuditPlan {
    fn default() -> Self {
        AuditPlan {
            rows: 32,
            outputs: 256,
            max_bytes: 1 << 30,
        }
    }
}

/// Running totals of a check.
#[derive(Debug, Clone, Default)]
pub struct Totals {
    /// Outputs checked.
    pub outputs: u64,
    /// Outputs outside the bound.
    pub outside: u64,
    /// Largest used share of the bound.
    pub max_used: f64,
    /// Per product: label, outputs, outside, largest share.
    pub products: Vec<Value>,
}

impl Totals {
    /// Adds the verdicts of one product.
    pub fn add(&mut self, label: &str, verdicts: &[Verdict]) {
        let outside = verdicts.iter().filter(|v| !v.ok).count() as u64;
        let m = verdicts.iter().map(|v| v.used).fold(0.0, f64::max);
        self.outputs += verdicts.len() as u64;
        self.outside += outside;
        self.max_used = self.max_used.max(m);
        self.products.push(json!({
            "product": label,
            "outputs": verdicts.len(),
            "outside_bound": outside,
            "max_bound_used_percent": m * 100.0,
        }));
    }

    /// The report (`ok`: no output outside the bound).
    pub fn report(&self) -> Value {
        json!({
            "ok": self.outside == 0,
            "outputs_checked": self.outputs,
            "outside_bound": self.outside,
            "max_bound_used_percent": self.max_used * 100.0,
            "bound": "per 16-column step: sum 2^(E(a)+E(b)-21) + 2^-21 (|C| + sum |ab|), chained over the steps, on the device's own FP16 inputs",
            "products": self.products,
        })
    }
}

/// One copied product.
#[derive(Debug, Clone)]
struct Record {
    packed_x: bool,
    label: String,
    format: WeightFormat,
    cols: u32,
    mrows: u32,
    /// Arena pieces: buffer, byte offset, rows, first row.
    segs: Vec<(BufferId, u64, u64, u64)>,
    tail: Tail,
    rows: u32,
    x_at: u64,
    x_stride: u32,
    y_at: u64,
    y_stride: u32,
    add_at: u64,
    add_stride: u32,
}

/// One copied pair of grouped expert products (up and down).
#[derive(Debug, Clone)]
struct ExpertRecord {
    label: String,
    shape: moe_twin::expert::ExpertShape,
    clamp: f32,
    /// Buffer and byte offset of expert 0's record.
    w: (BufferId, u64),
    experts: u32,
    x_at: u64,
    x_stride: u32,
    x_rows: u32,
    route_at: u64,
    pairs: u32,
    h_at: u64,
    z_at: u64,
    /// Rows per route tile when the down-projection ran over the listed
    /// columns.
    listed: Option<u32>,
}

/// Where the grouped expert products of a sublayer read and write.
#[derive(Debug, Clone, Copy)]
pub struct ExpertIo {
    /// Expert shape.
    pub shape: moe_twin::expert::ExpertShape,
    /// Activation clamp of the up-projection.
    pub clamp: f32,
    /// Buffer and byte offset of expert 0's record.
    pub w: (BufferId, u64),
    /// Experts.
    pub experts: u32,
    /// Inputs: buffer, word offset, stride, rows.
    pub x: (BufferId, u32, u32, u32),
    /// Route buffer, word offset of the per-expert counts (offsets follow
    /// after `experts` rounded up to 4), word offset of the pair list.
    pub route: (BufferId, u32, u32),
    /// Inner values (`hidden` per pair).
    pub h: BufferId,
    /// Outputs (`latent` per pair).
    pub z: BufferId,
    /// Rows per route tile when the down-projection ran over the columns
    /// that are not zero in a tile ([`super::sparse`]); the bound is then
    /// taken over those columns in ascending order.
    pub listed_tile_rows: Option<u32>,
}

/// One copied list of attention selections (rows x `topk` positions).
#[derive(Debug, Clone)]
struct SelRecord {
    label: String,
    at: u64,
    rows: u32,
    topk: u32,
    end_ctx: u64,
}

/// A copied list of attention selections of the prefill path: the rows
/// `end_ctx - rows .. end_ctx` of a conversation, `topk` ascending
/// positions each (meaningful for rows with more than `topk` earlier
/// positions).
#[derive(Debug, Clone)]
pub struct SelectionCopy {
    /// Stage label (`layers.<position> select`).
    pub label: String,
    /// Context after the last row of the copy.
    pub end_ctx: u64,
    /// Rows.
    pub rows: u32,
    /// Selected positions per row.
    pub topk: u32,
    /// `rows * topk` positions.
    pub positions: Vec<u32>,
}

/// Bytes of the copy buffer kept for attention selections.
const SELECTION_RESERVE: u64 = 96 << 20;

/// Pairs per sublayer whose inner values and outputs are copied.
const AUDIT_PAIRS: u32 = 256;

/// Copies of product inputs and outputs of a prefill path, and their
/// check.
#[derive(Debug)]
pub struct Audit {
    buf: BufferId,
    plan: AuditPlan,
    log: Mutex<(u64, Vec<Record>, u64, u64)>,
    experts: Mutex<Vec<ExpertRecord>>,
    selections: Mutex<Vec<SelRecord>>,
}

#[test]
fn replay_keeps_buffer_but_clears_samples() {
    let mut a = Audit {
        buf: BufferId(7),
        plan: AuditPlan::default(),
        log: Mutex::new((123, vec![], 8, 9)),
        experts: Mutex::new(vec![]),
        selections: Mutex::new(vec![]),
    };
    a.reset_samples();
    let l = a.log.get_mut().unwrap();
    assert_eq!((l.0, l.2, l.3), (0, 0, 0));
    assert_eq!(a.buf, BufferId(7));
}

impl Audit {
    #[cfg(test)]
    pub(crate) fn reset_samples(&mut self) {
        *self.log.get_mut().unwrap_or_else(|e| e.into_inner()) = Default::default();
        self.experts
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.selections
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    /// The copy buffer (`plan.max_bytes`).
    pub fn new(gpu: &mut Gpu, plan: AuditPlan) -> Result<Audit> {
        let buf = gpu.create_buffer(plan.max_bytes.max(4096))?;
        Ok(Audit {
            buf,
            plan,
            log: Mutex::new((0, Vec::new(), 0, 0)),
            experts: Mutex::new(Vec::new()),
            selections: Mutex::new(Vec::new()),
        })
    }

    fn product_limit(&self) -> u64 {
        self.plan.max_bytes - SELECTION_RESERVE.min(self.plan.max_bytes / 4)
    }

    /// Frees the copy buffer.
    pub fn free(&self, gpu: &mut Gpu) {
        gpu.destroy_buffer(self.buf);
    }

    /// Copy pieces after a dense product (empty when the budget is used up
    /// or the tail stores nothing to check).
    pub fn dense(
        &self,
        arena: &Arena,
        cost: &PfCost,
        spec: &ProdSpec,
        packed_x: Option<u32>,
    ) -> Result<Vec<Piece>> {
        let m = spec.matrix;
        let (tail, add) = match spec.epilogue {
            PfEpilogue::Store => (Tail::Plain, None),
            PfEpilogue::Act { clamp_bits } => (Tail::Act(f32::from_bits(clamp_bits)), None),
            PfEpilogue::Write {
                store_update: true, ..
            } => (Tail::Plain, None),
            PfEpilogue::WriteAdd {
                store_update: true, ..
            } => (Tail::Add, Some((spec.epi_pc[3], spec.epi_pc[4]))),
            _ => return Ok(Vec::new()),
        };
        let rows = self.plan.rows.min(spec.max_rows);
        let x_stride = packed_x.unwrap_or(spec.x_stride);
        let packed_x = packed_x.is_some();
        let xb = u64::from(rows) * u64::from(x_stride) * if packed_x { 2 } else { 4 };
        let yb = u64::from(rows) * u64::from(spec.y_stride) * 4;
        let ab = add.map_or(0, |(_, s)| u64::from(rows) * u64::from(s) * 4);
        let mut g = self.log.lock().unwrap_or_else(|e| e.into_inner());
        if g.0 + xb + yb + ab > self.product_limit() {
            g.2 += 1;
            return Ok(Vec::new());
        }
        let x_at = g.0;
        let y_at = x_at + xb;
        let add_at = y_at + yb;
        g.0 = add_at + ab;
        let p = arena.plan().placement(m.placement)?;
        let segs = p
            .segments
            .iter()
            .map(|s| (arena.buffer(s.chunk), s.offset, s.units, s.first_unit))
            .collect();
        g.1.push(Record {
            label: spec.label.clone(),
            format: m.format,
            cols: m.cols,
            mrows: m.rows,
            segs,
            tail,
            rows,
            x_at,
            packed_x,
            x_stride,
            y_at,
            y_stride: spec.y_stride,
            add_at,
            add_stride: add.map_or(0, |(_, s)| s),
        });
        let copy = |src: BufferId, src_offset: u64, dst_offset: u64, bytes: u64| Piece {
            row_seconds: cost.bytes(2.0 * bytes as f64),
            ..Piece::plain(
                Stage::Copy {
                    src,
                    src_offset,
                    dst: self.buf,
                    dst_offset,
                    bytes,
                },
                Live::Fixed(0),
            )
        };
        let mut out = vec![
            copy(spec.x, u64::from(spec.x_base) * 4, x_at, xb),
            copy(spec.y, u64::from(spec.y_base) * 4, y_at, yb),
        ];
        if let Some((base, _)) = add {
            out.push(copy(spec.y, u64::from(base) * 4, add_at, ab));
        }
        Ok(out)
    }

    /// Copy pieces after the grouped expert products of a sublayer: the
    /// inputs, the per-expert counts and offsets, the pair list, and the
    /// inner values and outputs of the first pairs.
    pub fn experts(&self, label: &str, cost: &PfCost, io: &ExpertIo) -> Vec<Piece> {
        let s = io.shape;
        let e4 = io.experts.next_multiple_of(4);
        let pairs = AUDIT_PAIRS;
        let xb = u64::from(io.x.3) * u64::from(io.x.2) * 4;
        let rb = (u64::from(2 * e4) + u64::from(io.x.3) * u64::from(s.top_k)) * 4;
        let hb = u64::from(pairs) * u64::from(s.hidden) * 4;
        let zb = u64::from(pairs) * u64::from(s.latent) * 4;
        let mut g = self.log.lock().unwrap_or_else(|e| e.into_inner());
        if g.0 + xb + rb + hb + zb > self.product_limit() {
            g.2 += 1;
            return Vec::new();
        }
        let x_at = g.0;
        let route_at = x_at + xb;
        let h_at = route_at + rb;
        let z_at = h_at + hb;
        g.0 = z_at + zb;
        drop(g);
        self.experts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(ExpertRecord {
                label: label.to_string(),
                shape: s,
                clamp: io.clamp,
                w: io.w,
                experts: io.experts,
                x_at,
                x_stride: io.x.2,
                x_rows: io.x.3,
                route_at,
                pairs,
                h_at,
                z_at,
                listed: io.listed_tile_rows,
            });
        let copy = |src: BufferId, src_offset: u64, dst_offset: u64, bytes: u64| Piece {
            row_seconds: cost.bytes(2.0 * bytes as f64),
            ..Piece::plain(
                Stage::Copy {
                    src,
                    src_offset,
                    dst: self.buf,
                    dst_offset,
                    bytes,
                },
                Live::Fixed(0),
            )
        };
        let (rbuf, counts, pairs_at) = io.route;
        vec![
            copy(io.x.0, u64::from(io.x.1) * 4, x_at, xb),
            copy(rbuf, u64::from(counts) * 4, route_at, u64::from(2 * e4) * 4),
            copy(
                rbuf,
                u64::from(pairs_at) * 4,
                route_at + u64::from(2 * e4) * 4,
                rb - u64::from(2 * e4) * 4,
            ),
            copy(io.h, 0, h_at, hb),
            copy(io.z, 0, z_at, zb),
        ]
    }

    /// A copy of the attention selections of `rows` rows (`topk` positions
    /// each, from word `sel` of `buf`) for the overlap statistics.
    #[allow(clippy::too_many_arguments)]
    pub fn selection(
        &self,
        label: &str,
        cost: &PfCost,
        buf: BufferId,
        sel: u32,
        rows: u32,
        topk: u32,
        end_ctx: u64,
    ) -> Vec<Piece> {
        let bytes = u64::from(rows) * u64::from(topk) * 4;
        // The selections have a reserve of their own at the end of the copy
        // buffer (the products of the first chunk would use it up before any
        // chunk selects).
        let reserve = SELECTION_RESERVE.min(self.plan.max_bytes / 4);
        let mut g = self.log.lock().unwrap_or_else(|e| e.into_inner());
        if g.3 + bytes > reserve {
            return Vec::new();
        }
        let at = self.plan.max_bytes - reserve + g.3;
        g.3 += bytes;
        drop(g);
        self.selections
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(SelRecord {
                label: label.to_string(),
                at,
                rows,
                topk,
                end_ctx,
            });
        vec![Piece {
            row_seconds: cost.bytes(2.0 * bytes as f64),
            ..Piece::plain(
                Stage::Copy {
                    src: buf,
                    src_offset: u64::from(sel) * 4,
                    dst: self.buf,
                    dst_offset: at,
                    bytes,
                },
                Live::Fixed(0),
            )
        }]
    }

    /// The copied attention selections with their positions (for the
    /// comparison with a reference).
    pub fn selection_copies(&self, gpu: &Gpu) -> Result<Vec<SelectionCopy>> {
        let recs = self
            .selections
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let mut out = Vec::with_capacity(recs.len());
        for r in &recs {
            out.push(SelectionCopy {
                label: r.label.clone(),
                end_ctx: r.end_ctx,
                rows: r.rows,
                topk: r.topk,
                positions: gpu.read_u32(self.buf, r.at / 4, (r.rows * r.topk) as usize)?,
            });
        }
        Ok(out)
    }

    /// How far the selections of consecutive rows overlap: per tile of
    /// `t` consecutive rows the size of the union of their selections in
    /// units of `topk` (1 = all rows chose the same positions, `t` = none
    /// shared).
    pub fn selection_overlap(&self, gpu: &Gpu) -> Result<Value> {
        let recs = self
            .selections
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let mut out = Vec::new();
        for r in &recs {
            let v = gpu.read_u32(self.buf, r.at / 4, (r.rows * r.topk) as usize)?;
            let mut tiles = serde_json::Map::new();
            for t in [2u32, 8, 16, 32, 64] {
                if t > r.rows {
                    continue;
                }
                let mut sum = 0f64;
                let mut n = 0u32;
                for t0 in (0..r.rows).step_by(t as usize) {
                    if t0 + t > r.rows {
                        break;
                    }
                    let mut set = std::collections::HashSet::new();
                    for row in t0..t0 + t {
                        let s = (row * r.topk) as usize;
                        set.extend(v[s..s + r.topk as usize].iter().copied());
                    }
                    sum += set.len() as f64 / f64::from(r.topk);
                    n += 1;
                }
                if n > 0 {
                    tiles.insert(t.to_string(), json!(sum / f64::from(n)));
                }
            }
            out.push(
                json!({"stage": r.label, "context": r.end_ctx, "rows": r.rows,
                "union_per_topk_by_tile_rows": tiles}),
            );
        }
        Ok(json!(out))
    }

    fn check_experts(&self, gpu: &Gpu, t: &mut Totals) -> Result<()> {
        let recs = self
            .experts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        for r in &recs {
            let s = r.shape;
            let e4 = r.experts.next_multiple_of(4) as usize;
            let route = gpu.read_u32(
                self.buf,
                r.route_at / 4,
                2 * e4 + (r.x_rows * s.top_k) as usize,
            )?;
            let (counts, rest) = route.split_at(e4);
            let (offsets, pair_rows) = rest.split_at(e4);
            let x = gpu.read_f32(self.buf, r.x_at / 4, (r.x_rows * r.x_stride) as usize)?;
            let h = gpu.read_f32(self.buf, r.h_at / 4, (r.pairs * s.hidden) as usize)?;
            let z = gpu.read_f32(self.buf, r.z_at / 4, (r.pairs * s.latent) as usize)?;
            let total: u32 = counts[..r.experts as usize].iter().sum();
            let n = r.pairs.min(total);
            let mut up_v = Vec::new();
            let mut down_v = Vec::new();
            let (mut listed_tiles, mut listed_cols) = (0u64, 0u64);
            let mut cached: Option<(usize, Vec<f32>, Vec<f32>)> = None;
            for p in (0..n).step_by((n as usize / 16).max(1)) {
                let Some(e) = (0..r.experts as usize)
                    .find(|&e| offsets[e] <= p && p < offsets[e] + counts[e])
                else {
                    continue;
                };
                if cached.as_ref().is_none_or(|c| c.0 != e) {
                    let rw = s.record_words() as usize;
                    let words = gpu.read_u32(r.w.0, r.w.1 / 4 + (e * rw) as u64, rw)?;
                    let [up, down] = sampled_weights(s, &words);
                    cached = Some((e, up, down));
                }
                let Some((_, w1, w2)) = cached.as_ref() else {
                    continue;
                };
                let row = pair_rows[p as usize] as usize;
                if row >= r.x_rows as usize {
                    continue;
                }
                let (l, hd) = (s.latent as usize, s.hidden as usize);
                let xr = &x[row * r.x_stride as usize..][..l];
                let hp = &h[p as usize * hd..][..hd];
                let zp = &z[p as usize * l..][..l];
                // The columns the down-projection added: all, or the listed
                // ones of the pair's route tile (tiles of `tn` pairs from
                // the expert's first pair; only tiles copied in full).
                let cols: Option<Vec<u32>> = match r.listed {
                    None => Some((0..s.hidden).collect()),
                    Some(tn) => {
                        let start = offsets[e] + (p - offsets[e]) / tn * tn;
                        let end = (start + tn).min(offsets[e] + counts[e]);
                        (end <= r.pairs).then(|| {
                            let c = super::sparse::active_columns(
                                &h[start as usize * hd..end as usize * hd],
                                hd,
                            );
                            listed_tiles += 1;
                            listed_cols += c.len() as u64;
                            c
                        })
                    }
                };
                let xc: Option<Vec<f32>> = cols
                    .as_ref()
                    .map(|c| c.iter().map(|i| hp[*i as usize]).collect());
                for j in 0..64usize {
                    let o = j * hd / 64;
                    up_v.push(check_output(
                        &w1[j * l..(j + 1) * l],
                        xr,
                        Tail::Act(r.clamp),
                        0.0,
                        hp[o],
                    ));
                    let o = j * l / 64;
                    if let (Some(c), Some(xc)) = (&cols, &xc) {
                        let wc: Vec<f32> = c.iter().map(|i| w2[j * hd + *i as usize]).collect();
                        down_v.push(check_output(&wc, xc, Tail::Plain, 0.0, zp[o]));
                    }
                }
            }
            t.add(&format!("{} experts up", r.label), &up_v);
            match r.listed {
                None => t.add(&format!("{} experts down", r.label), &down_v),
                Some(_) => t.add(
                    &format!(
                        "{} experts down, listed columns (mean {:.0} of {} per tile)",
                        r.label,
                        listed_cols as f64 / listed_tiles.max(1) as f64,
                        s.hidden
                    ),
                    &down_v,
                ),
            }
        }
        Ok(())
    }

    /// Checks every copied product against the bound.
    pub fn check(&self, gpu: &Gpu) -> Result<Value> {
        let g = self.log.lock().unwrap_or_else(|e| e.into_inner());
        let mut t = Totals::default();
        let mut packed_checked = 0u64;
        let mut packed_mismatch = 0u64;
        let mut shadow: Option<(String, usize, Vec<f32>)> = None;
        for r in &g.1 {
            let rw = r.format.row_words(r.cols) as usize;
            let n_out = self.plan.outputs.min(r.mrows).max(1);
            let n = (r.rows * r.x_stride) as usize;
            let x = if r.packed_x {
                gpu.read_u32(self.buf, r.x_at / 4, n / 2)?
                    .into_iter()
                    .flat_map(|w| {
                        [
                            super::attn::h2f(w as u16),
                            super::attn::h2f((w >> 16) as u16),
                        ]
                    })
                    .collect()
            } else {
                gpu.read_f32(self.buf, r.x_at / 4, n)?
            };
            let y = gpu.read_f32(self.buf, r.y_at / 4, (r.rows * r.y_stride) as usize)?;
            let a = if r.add_stride > 0 {
                gpu.read_f32(self.buf, r.add_at / 4, (r.rows * r.add_stride) as usize)?
            } else {
                Vec::new()
            };
            if r.packed_x
                && r.label.ends_with(" w2")
                && let Some((label, stride, values)) = shadow.take()
                && label == r.label
            {
                let (n, bad) =
                    packed_rows(&x, r.x_stride as usize, r.cols as usize, &values, stride);
                packed_checked += n;
                packed_mismatch += bad;
            }
            let mut weights = Vec::new();
            for j in 0..n_out {
                let row = u64::from(j) * u64::from(r.mrows) / u64::from(n_out);
                let Some(&(buf, off, _, first)) =
                    r.segs.iter().find(|s| row >= s.3 && row < s.3 + s.2)
                else {
                    continue;
                };
                let words = gpu.read_u32(buf, off / 4 + (row - first) * rw as u64, rw)?;
                let pm = PackedMatrix {
                    format: r.format,
                    rows: 1,
                    cols: r.cols,
                    words,
                };
                let w16: Vec<f32> = (0..r.cols as usize)
                    .map(|c| fp16(pm.element(0, c) * pm.scale(0, c / 32)))
                    .collect();
                weights.push((row as usize, w16));
            }
            let verdicts = AuditBatch {
                x: &x,
                x_stride: r.x_stride as usize,
                y: &y,
                y_stride: r.y_stride as usize,
                add: &a,
                add_stride: r.add_stride as usize,
                tail: r.tail,
            }
            .evaluate(&weights);
            t.add(&r.label, &verdicts);
            if let Some(prefix) = r.label.strip_suffix(" w1") {
                shadow = Some((format!("{prefix} w2"), r.y_stride as usize, y));
            }
        }
        drop(g);
        self.check_experts(gpu, &mut t)?;
        let g = self.log.lock().unwrap_or_else(|e| e.into_inner());
        let mut rep = t.report();
        if packed_checked > 0 {
            rep["packed_checked"] = json!(packed_checked);
            rep["packed_mismatch"] = json!(packed_mismatch);
            if packed_mismatch != 0 {
                rep["ok"] = json!(false);
            }
        }
        rep["selection_overlap"] = self.selection_overlap(gpu)?;
        rep["products_not_copied_budget"] = json!(g.2);
        rep["rows_per_product"] = json!(self.plan.rows);
        rep["matrix_rows_per_product"] = json!(self.plan.outputs);
        Ok(rep)
    }
}

struct AuditBatch<'a> {
    x: &'a [f32],
    x_stride: usize,
    y: &'a [f32],
    y_stride: usize,
    add: &'a [f32],
    add_stride: usize,
    tail: Tail,
}
impl AuditBatch<'_> {
    fn evaluate(&self, rows: &[(usize, Vec<f32>)]) -> Vec<Verdict> {
        // Round once per input, never parallelize within a dot. GPU reads
        // stay on the calling thread, and result order is deterministic.
        let x: Vec<_> = self.x.iter().copied().map(fp16).collect();
        let n = x.len() / self.x_stride;
        let check = |part: &[(usize, Vec<f32>)]| {
            let mut out = Vec::with_capacity(part.len() * n);
            for (row, w) in part {
                for i in 0..n {
                    let xr = &x[i * self.x_stride..][..w.len()];
                    let hit = self.y[i * self.y_stride + row];
                    let add = if self.add_stride > 0 {
                        self.add[i * self.add_stride + row]
                    } else {
                        0.0
                    };
                    out.push(check_rounded(w, xr, self.tail, add, hit));
                }
            }
            out
        };
        if self.x.len() * rows.len() < 1_000_000 {
            return check(rows);
        }
        let workers = std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(8);
        std::thread::scope(|scope| {
            let handles: Vec<_> = rows
                .chunks(rows.len().div_ceil(workers))
                .map(|part| scope.spawn(move || check(part)))
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().expect("audit worker"))
                .collect()
        })
    }
}

// Decode exactly the same 64 evenly spaced rows as the audit, rather
// than expanding every row of both expert matrices for each sample.
fn sampled_weights(s: moe_twin::expert::ExpertShape, words: &[u32]) -> [Vec<f32>; 2] {
    use moe_twin::numeric::{e2m1, e8m0};
    let (l, h) = (s.latent as usize, s.hidden as usize);
    let mut up = Vec::with_capacity(64 * l);
    let mut down = Vec::with_capacity(64 * h);
    for j in 0..64 {
        let row = &words[j * h / 64 * s.w1_row_words() as usize..];
        for c in 0..l {
            let code = (row[c / 8] >> (4 * (c % 8))) as u8 & 15;
            let scale = (row[l / 8 + c / 128] >> (8 * (c / 32 % 4))) as u8;
            up.push(fp16(e2m1(code) * e8m0(scale)));
        }
        let o = j * l / 64;
        let codes = &words[s.w2_code_offset() as usize + o / 8..];
        let scales = &words[s.w2_scale_offset() as usize + o / 4..];
        for c in 0..h {
            let code = (codes[c * s.w2_col_words() as usize] >> (4 * (o % 8))) as u8 & 15;
            let scale = (scales[c / 32 * s.w2_scale_block_words() as usize] >> (8 * (o % 4))) as u8;
            down.push(fp16(e2m1(code) * e8m0(scale)));
        }
    }
    [up, down]
}

/// Packed hidden rows (`stride` halves apart, `cols` of them in use) against
/// the unpacked shadow of the same activation: values compared, mismatches.
fn packed_rows(
    x: &[f32],
    stride: usize,
    cols: usize,
    shadow: &[f32],
    shadow_stride: usize,
) -> (u64, u64) {
    let mut bad = 0;
    let mut n = 0;
    for (row, want) in x.chunks(stride).zip(shadow.chunks(shadow_stride)) {
        for (hit, v) in row[..cols].iter().zip(&want[..cols]) {
            n += 1;
            bad += u64::from(fp16(*v).to_bits() != hit.to_bits());
        }
    }
    (n, bad)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn padded_packed_rows_are_read_where_they_were_written() {
        let (rows, cols, wide) = (5usize, 4096usize, 12288usize);
        let stride = super::super::wide::hidden_stride(cols as u32) as usize;
        let value = |r: usize, c: usize| ((r * 131 + c * 7) % 1009) as f32 * 0.37;
        let mut shadow = vec![-1.0; rows * wide];
        let mut x = vec![f32::NAN; rows * stride];
        for r in 0..rows {
            for c in 0..cols {
                shadow[r * wide + c] = value(r, c);
                x[r * stride + c] = fp16(value(r, c));
            }
        }
        let n = (rows * cols) as u64;
        assert_eq!(packed_rows(&x, stride, cols, &shadow, wide), (n, 0));
        // One flipped value is found, and so is the stride without the gap.
        x[3 * stride + 17] += 1.0;
        assert_eq!(packed_rows(&x, stride, cols, &shadow, wide), (n, 1));
        assert!(packed_rows(&x, cols, cols, &shadow, wide).1 > n / 2);
    }

    #[test]
    fn sampled_weights_match_full_rows() {
        use moe_twin::expert::{ExpertShape, ExpertWeights};
        for (latent, hidden) in [(32, 96), (224, 352), (768, 4096)] {
            let shape = ExpertShape {
                latent,
                hidden,
                top_k: 10,
            };
            let words: Vec<u32> = (0..shape.record_words())
                .map(|i| i.wrapping_mul(0x9e3779b1))
                .collect();
            let ew = ExpertWeights::from_record(shape, &words).unwrap();
            let start = std::time::Instant::now();
            let full = [true, false].map(|up| crate::pvariant::f16::expert_rows16(&ew, up));
            let old = start.elapsed();
            let start = std::time::Instant::now();
            let rows = sampled_weights(shape, &words);
            println!(
                "{latent} x {hidden}: full {old:?}, sampled {:?}",
                start.elapsed()
            );
            for (i, (nr, k)) in [(hidden, latent), (latent, hidden)].into_iter().enumerate() {
                let k = k as usize;
                assert_eq!(rows[i].len(), 64 * k);
                for j in 0..64 {
                    let off = j * nr as usize / 64 * k;
                    for c in 0..k {
                        assert_eq!(rows[i][j * k + c].to_bits(), full[i][off + c].to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn parallel_verdicts_keep_exact_order_and_bits() {
        let cols = 3072;
        let stride = cols + 4;
        let mut seed = 123;
        let x: Vec<_> = (0..stride * 32).map(|_| rng(&mut seed)).collect();
        let rows: Vec<_> = (0..256).map(|j| (j, data(cols, j as u64 + 1).0)).collect();
        let y: Vec<_> = (0..264 * 32).map(|_| rng(&mut seed)).collect();
        for tail in [Tail::Plain, Tail::Add, Tail::Act(16.0)] {
            let start = std::time::Instant::now();
            let mut reference = Vec::new();
            for (j, w) in &rows {
                for n in 0..32 {
                    let hit = y[n * 264 + j];
                    reference.push(check_output(w, &x[n * stride..][..cols], tail, hit, hit));
                }
            }
            let old = start.elapsed();
            let start = std::time::Instant::now();
            let got = AuditBatch {
                x: &x,
                x_stride: stride,
                y: &y,
                y_stride: 264,
                add: &y,
                add_stride: 264,
                tail,
            }
            .evaluate(&rows);
            println!("{tail:?}: reference {old:?}, batched {:?}", start.elapsed());
            assert_eq!(got.len(), reference.len());
            for (g, w) in got.iter().zip(reference) {
                assert_eq!((g.ok, g.used.to_bits()), (w.ok, w.used.to_bits()));
            }
        }
    }

    fn rng(seed: &mut u64) -> f32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    fn data(k: usize, seed: u64) -> (Vec<f32>, Vec<f32>) {
        let mut s = seed | 1;
        let w: Vec<f32> = (0..k).map(|_| fp16(rng(&mut s) * 0.05)).collect();
        let x: Vec<f32> = (0..k)
            .map(|i| {
                let v = rng(&mut s) * 3.0;
                match i % 61 {
                    0 => v * 1e-5,
                    1 => v * 40.0,
                    _ => v,
                }
            })
            .collect();
        (w, x)
    }

    #[test]
    fn the_device_twin_with_one_bit_errors_stays_inside_and_a_2_pow_16_error_falls_out() {
        let mut worst = 0f64;
        for seed in 1..200u64 {
            for k in [64usize, 768, 3072] {
                let (w, x) = data(k, seed * 7919 + k as u64);
                let x16: Vec<f32> = x.iter().map(|&v| fp16(v)).collect();
                // Every negative-factor product off by its bit: the worst
                // case of the measured behaviour.
                let got = device_like_dot(&w, &x16, &|_| true);
                let v = check_output(&w, &x, Tail::Plain, 0.0, got);
                assert!(v.ok, "seed {seed} k {k}: {}", v.used);
                worst = worst.max(v.used);
                let some = device_like_dot(&w, &x16, &|i| i % 3 == 0);
                assert!(check_output(&w, &x, Tail::Plain, 0.0, some).ok);
                // A deliberate error of 2^-16 of the dot product's scale
                // (the sum of the magnitudes of its products).
                let scale: f64 = w
                    .iter()
                    .zip(&x16)
                    .map(|(a, b)| f64::from(*a * *b).abs())
                    .sum();
                let bad = (f64::from(got) + scale * (-16f64).exp2()) as f32;
                assert!(
                    !check_output(&w, &x, Tail::Plain, 0.0, bad).ok,
                    "seed {seed} k {k}: a 2^-16 error passed"
                );
            }
        }
        assert!(worst < 0.5, "worst share {worst}");
    }

    #[test]
    fn tails_follow_the_bound() {
        let (w, x) = data(1024, 99);
        let x16: Vec<f32> = x.iter().map(|&v| fp16(v)).collect();
        let y = device_like_dot(&w, &x16, &|i| i % 2 == 0);
        let c = 16.0f32;
        let a = moe_twin::mathfn::act(y, c, 1.0 / c);
        assert!(check_output(&w, &x, Tail::Act(c), 0.0, a).ok);
        let scale: f32 = w.iter().zip(&x16).map(|(a, b)| (a * b).abs()).sum();
        if y > 0.0 {
            let bad = moe_twin::mathfn::act(y + scale * (-14f32).exp2(), c, 1.0 / c);
            assert!(!check_output(&w, &x, Tail::Act(c), 0.0, bad).ok);
        }
        let add = 0.37f32;
        assert!(check_output(&w, &x, Tail::Add, add, y + add).ok);
        assert!(!check_output(&w, &x, Tail::Add, add, y + add + scale * (-16f32).exp2()).ok);
        assert!(!check_output(&w, &x, Tail::Plain, 0.0, f32::NAN).ok);
    }

    #[test]
    fn the_activation_is_monotone_on_a_dense_sample_of_f32() {
        // Every 257th f32 key over all finite values, and every f32 within
        // 2^-10 .. 64 of zero on both sides.
        let c = 16.0f32;
        let f = |y: f32| moe_twin::mathfn::act(y, c, 1.0 / c);
        let mut prev = f32::NEG_INFINITY;
        let lo = key(f32::MIN);
        let hi = key(f32::MAX);
        let mut k = lo;
        while k <= hi {
            let v = f(from_key(k));
            assert!(v >= prev, "act not monotone at {}", from_key(k));
            prev = v;
            k += 257;
        }
        let mut prev = f32::NEG_INFINITY;
        for k in key(-64.0)..=key(64.0) {
            if k % 7 != 0 && (from_key(k).abs() > 1.0) {
                continue;
            }
            let v = f(from_key(k));
            assert!(v >= prev, "act not monotone at {}", from_key(k));
            prev = v;
        }
    }

    /// Every finite f32 (about 4.3e9 values; minutes): `act` with the clamp
    /// 16 is monotone non-decreasing. Run with `--ignored`.
    #[test]
    #[ignore]
    fn the_activation_is_monotone_on_every_f32() {
        let c = 16.0f32;
        let lo = key(f32::MIN);
        let hi = key(f32::MAX);
        let threads = 8i64;
        let span = (hi - lo) / threads + 1;
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                std::thread::spawn(move || {
                    let a = lo + t * span;
                    let z = (a + span).min(hi + 1);
                    let mut prev = moe_twin::mathfn::act(from_key(a), c, 1.0 / c);
                    for k in a + 1..z {
                        let v = moe_twin::mathfn::act(from_key(k), c, 1.0 / c);
                        if v < prev {
                            return Some(from_key(k));
                        }
                        prev = v;
                    }
                    None
                })
            })
            .collect();
        for h in handles {
            assert_eq!(h.join().expect("thread"), None, "act not monotone");
        }
        // The seams between the threads.
        for t in 1..threads {
            let k = lo + t * span;
            let a = moe_twin::mathfn::act(from_key(k - 1), c, 1.0 / c);
            let b = moe_twin::mathfn::act(from_key(k), c, 1.0 / c);
            assert!(b >= a, "act not monotone at {}", from_key(k));
        }
    }

    #[test]
    fn keys_order_the_f32_values() {
        let vals = [f32::MIN, -3.5, -1e-40, -0.0, 0.0, 1e-40, 2.0, f32::MAX];
        for w in vals.windows(2) {
            assert!(key(w[0]) < key(w[1]), "{} {}", w[0], w[1]);
            assert_eq!(from_key(key(w[0])).to_bits(), w[0].to_bits());
        }
    }

    #[test]
    fn the_activation_tail_measures_the_input_distance() {
        let c = 16.0f32;
        let f = |y: f32| moe_twin::mathfn::act(y, c, 1.0 / c);
        // The value of the exact product uses nothing.
        let v = act_verdict(3.0, 1e-4, c, f(3.0));
        assert!(v.ok && v.used == 0.0, "{}", v.used);
        // A value at the edge of the bound uses all of it.
        let v = act_verdict(3.0, 1e-4, c, f(3.0 + 1e-4));
        assert!(v.ok && v.used > 0.9, "{}", v.used);
        // Zero for an exact product just above zero within the bound: the
        // input distance to zero, not the whole reach.
        let v = act_verdict(1e-6, 1e-4, c, 0.0);
        assert!(v.ok && v.used <= 0.011, "{}", v.used);
        // A value no input in the bound gives fails.
        assert!(!act_verdict(3.0, 1e-4, c, f(3.001)).ok);
    }

    #[test]
    fn fp16_exponents() {
        assert_eq!(e16(1.0), 0);
        assert_eq!(e16(-3.0), 1);
        assert_eq!(e16(fp16(2f32.powi(-24))), -14);
        assert_eq!(e16(2f32.powi(-14)), -14);
    }
}
