//! The check that replaces bit equality for the class `DeviceF16`: every
//! checked output of a product lies within a bound of the exact value
//! computed from the device's own inputs.
//!
//! # The bound
//!
//! One step of the matrix instruction adds 16 products to an `f32`
//! accumulator `C`. Checked on the target device against bit patterns and
//! random data without exception, and assumed here:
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
    let (exact, b) = dot_and_bound(w16, &x16);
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
        Tail::Act(c) => {
            let f = |v: f64| moe_twin::mathfn::act(v as f32, c, 1.0 / c);
            let lo = f(exact - b);
            let hi = f(exact + b);
            let slack = 2.0 * ulp(hi.abs().max(lo.abs()));
            let (lo, hi) = (f64::from(lo.min(hi)) - slack, f64::from(lo.max(hi)) + slack);
            let g = f64::from(got);
            // Share of the reach on the side of the value, measured from the
            // activation of the exact product (a value at zero where the
            // interval touches zero uses nothing).
            let center = f64::from(f(exact)).clamp(lo, hi);
            let reach = if g >= center {
                hi - center
            } else {
                center - lo
            };
            let d = (g - center).abs();
            let used = if reach > 0.0 {
                d / reach
            } else if d == 0.0 {
                0.0
            } else {
                f64::INFINITY
            };
            Verdict {
                used,
                ok: g >= lo && g <= hi,
            }
        }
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

    /// The report (`ok`: no output outside the bound and at least one
    /// checked).
    pub fn report(&self) -> Value {
        json!({
            "ok": self.outside == 0 && self.outputs > 0,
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
}

/// Pairs per sublayer whose inner values and outputs are copied.
const AUDIT_PAIRS: u32 = 256;

/// Copies of product inputs and outputs of a prefill path, and their
/// check.
#[derive(Debug)]
pub struct Audit {
    buf: BufferId,
    plan: AuditPlan,
    log: Mutex<(u64, Vec<Record>, u64)>,
    experts: Mutex<Vec<ExpertRecord>>,
}

impl Audit {
    /// The copy buffer (`plan.max_bytes`).
    pub fn new(gpu: &mut Gpu, plan: AuditPlan) -> Result<Audit> {
        let buf = gpu.create_buffer(plan.max_bytes.max(4096))?;
        Ok(Audit {
            buf,
            plan,
            log: Mutex::new((0, Vec::new(), 0)),
            experts: Mutex::new(Vec::new()),
        })
    }

    /// Frees the copy buffer.
    pub fn free(&self, gpu: &mut Gpu) {
        gpu.destroy_buffer(self.buf);
    }

    /// Copy pieces after a dense product (empty when the budget is used up
    /// or the tail stores nothing to check).
    pub fn dense(&self, arena: &Arena, cost: &PfCost, spec: &ProdSpec) -> Result<Vec<Piece>> {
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
        let xb = u64::from(rows) * u64::from(spec.x_stride) * 4;
        let yb = u64::from(rows) * u64::from(spec.y_stride) * 4;
        let ab = add.map_or(0, |(_, s)| u64::from(rows) * u64::from(s) * 4);
        let mut g = self.log.lock().unwrap_or_else(|e| e.into_inner());
        if g.0 + xb + yb + ab > self.plan.max_bytes {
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
            x_stride: spec.x_stride,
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
        if g.0 + xb + rb + hb + zb > self.plan.max_bytes {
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
                    let ew =
                        moe_twin::expert::ExpertWeights::from_record(s, &words).map_err(|err| {
                            crate::error::Error::Plan(format!("expert record: {err}"))
                        })?;
                    cached = Some((
                        e,
                        crate::pvariant::f16::expert_rows16(&ew, true),
                        crate::pvariant::f16::expert_rows16(&ew, false),
                    ));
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
                for j in 0..64usize {
                    let o = j * hd / 64;
                    up_v.push(check_output(
                        &w1[o * l..(o + 1) * l],
                        xr,
                        Tail::Act(r.clamp),
                        0.0,
                        hp[o],
                    ));
                    let o = j * l / 64;
                    down_v.push(check_output(
                        &w2[o * hd..(o + 1) * hd],
                        hp,
                        Tail::Plain,
                        0.0,
                        zp[o],
                    ));
                }
            }
            t.add(&format!("{} experts up", r.label), &up_v);
            t.add(&format!("{} experts down", r.label), &down_v);
        }
        Ok(())
    }

    /// Checks every copied product against the bound.
    pub fn check(&self, gpu: &Gpu) -> Result<Value> {
        let g = self.log.lock().unwrap_or_else(|e| e.into_inner());
        let mut t = Totals::default();
        for r in &g.1 {
            let rw = r.format.row_words(r.cols) as usize;
            let n_out = self.plan.outputs.min(r.mrows).max(1);
            let x = gpu.read_f32(self.buf, r.x_at / 4, (r.rows * r.x_stride) as usize)?;
            let y = gpu.read_f32(self.buf, r.y_at / 4, (r.rows * r.y_stride) as usize)?;
            let a = if r.add_stride > 0 {
                gpu.read_f32(self.buf, r.add_at / 4, (r.rows * r.add_stride) as usize)?
            } else {
                Vec::new()
            };
            let mut verdicts = Vec::new();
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
                for n in 0..r.rows as usize {
                    let xr = &x[n * r.x_stride as usize..][..r.cols as usize];
                    let got = y[n * r.y_stride as usize + row as usize];
                    let addend = if r.add_stride > 0 {
                        a[n * r.add_stride as usize + row as usize]
                    } else {
                        0.0
                    };
                    verdicts.push(check_output(&w16, xr, r.tail, addend, got));
                }
            }
            t.add(&r.label, &verdicts);
        }
        drop(g);
        self.check_experts(gpu, &mut t)?;
        let g = self.log.lock().unwrap_or_else(|e| e.into_inner());
        let mut rep = t.report();
        rep["products_not_copied_budget"] = json!(g.2);
        rep["rows_per_product"] = json!(self.plan.rows);
        rep["matrix_rows_per_product"] = json!(self.plan.outputs);
        Ok(rep)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn fp16_exponents() {
        assert_eq!(e16(1.0), 0);
        assert_eq!(e16(-3.0), 1);
        assert_eq!(e16(fp16(2f32.powi(-24))), -14);
        assert_eq!(e16(2f32.powi(-14)), -14);
    }
}
