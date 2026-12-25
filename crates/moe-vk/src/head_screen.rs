//! Two-step screening of the output matrix with a proven bound.
//!
//! The matrix is stored a second time in rotated coordinates: half of the directions with four
//! bits, half with two. Integer dot products give an upper bound of every logit; tokens that can
//! still win get two more bits per direction, and what is left is computed by the exact
//! kernel and drawn by the ordinary resolver. The token is that of the full method. If the list
//! overflows or a check fails, the row reports [`Fallback::CandidateOverflow`].
//!
//! Bound. With `w' = w - mu`, `Y = A w'`, stored codes `q` and the rotated state `x' = B x`:
//! `w x = mu x + q x' + (Y - q) x' + (w' - B^T Y) x`. The third term is bounded per band of
//! directions by Cauchy-Schwarz with a fixed weight per direction, the last by the spectral norm
//! of `I - A^T B`. Rounding of every kernel is added to the last slot. All norms are formed in
//! binary64 and rounded up. The rotation only decides how tight the bound is, never whether it
//! holds.
//!
//! What the bound asks of a driver: binary32 sums and products rounded to a neighbour, the farther
//! one included as Vulkan allows, and nothing about subnormal numbers. `B` holds no subnormal FP16 number (what would be one is zero
//! and part of `I - A^T B`), and the length of the state is taken `1e-12` too large, which is more
//! than all binary32 results together lose if they are flushed to zero.
use super::*;

/// Model width the kernels are written for.
const DIM: usize = 3072;
/// Directions with four bits; the others have two (four after the second step).
const FINE: usize = 1536;
/// Steps of the two code grids relative to the root mean square of a row.
const S4: f64 = 0.335;
const S2: f64 = 0.28;
/// Share of the radius of the first step that rounding may leave in the second (16 roundings).
const BACK: f64 = 2.5e-6;
/// Slots of a bound: nine bands, input rounding, everything relative to `|x|`, unused.
const SLOTS: usize = 12;
/// Words per token of the first step, and of the second.
const CODE: usize = 288;
const REF: usize = 200;
/// Refinement words of a token: two bits per direction, three words per lane.
const MORE: usize = 192;
/// Scratch words of one token before its refinement codes: three words of four-bit codes per
/// lane, one word and one half word of two-bit codes per lane.
const HEADER: usize = 320;
const fn slot4(l: usize, j: usize) -> usize {
    l * 3 + j
}
const fn slot2(l: usize) -> usize {
    192 + l
}
const fn slot_half(l: usize) -> usize {
    256 + l
}
/// Word and shift of the refinement of direction `z` of a lane (24 fine ones, then 24 coarse
/// ones): three words per lane, twelve groups of four in the order of the quantized state.
const fn more(l: usize, z: usize) -> (usize, usize) {
    let u = z / 4;
    (l * 3 + u / 4, 8 * (z % 4) + 2 * (u % 4))
}
/// Words per row of the quantized state, then per row 32 auxiliary words, then a grid.
const REC: u32 = 1024;
const AUX: u32 = 8 * REC;
const ARGS: u32 = AUX + 8 * 32;
pub(super) const STATE_WORDS: u64 = ARGS as u64 + 4;
/// Tokens per block that names its best tokens for the floor.
const BLOCK: u32 = 1024;
/// Tokens per workgroup of the first step.
const WAVE: u32 = 128;
/// Tokens per unit of the first step.
pub(super) const FIRST_UNIT: u32 = 16 * WAVE;

/// The rotation: `A` for matrix rows, `B` (FP16) for states, the mean row, and one weight per
/// direction.
#[derive(Debug, Clone, PartialEq)]
pub struct ScreenBasis {
    a: Vec<f32>,
    b: Vec<u16>,
    mu: Vec<f32>,
    weight: Vec<f32>,
}

fn half(h: u16) -> f64 {
    let e = i32::from((h >> 10) & 31);
    let m = f64::from(h & 1023) / 1024.0;
    let v = if e == 0 {
        m * 2f64.powi(-14)
    } else {
        (1.0 + m) * 2f64.powi(e - 15)
    };
    if h >> 15 == 1 { -v } else { v }
}

/// Zero or a normal number: read alike by every driver.
fn safe_half(h: u16) -> bool {
    h & 0x7fff == 0 || (1..31).contains(&((h >> 10) & 31))
}

fn dot64(a: &[f32], b: &[f32]) -> f64 {
    let mut s = [0f64; 8];
    for (x, y) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0) {
        for i in 0..8 {
            s[i] += f64::from(x[i]) * f64::from(y[i]);
        }
    }
    s.iter().sum()
}

fn norm64(v: impl Iterator<Item = f64>) -> f64 {
    v.map(|x| x * x).sum::<f64>().sqrt()
}

/// Runs `f(first unit, part)` over the units of `out` on all cores.
fn parallel<T: Send, F: Fn(usize, &mut [T]) + Sync>(out: &mut [T], unit: usize, f: F) {
    let n = crate::spare::cores();
    // Small parts, so that the work can stand still in between.
    let units = (out.len() / unit).div_ceil(n * 16).max(1);
    let parts = std::sync::Mutex::new(out.chunks_mut(units * unit).enumerate());
    std::thread::scope(|s| {
        for _ in 0..n {
            s.spawn(|| {
                loop {
                    crate::spare::turn();
                    let next = parts
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .next();
                    let Some((i, part)) = next else { break };
                    f(i * units, part);
                }
            });
        }
    });
}

impl ScreenBasis {
    /// Reads the file form: magic, width, padding, then `A` (f32), `B` (FP16), mean and
    /// weights (f32), all little-endian.
    pub fn parse(bytes: &[u8]) -> Result<ScreenBasis> {
        let need = 16 + DIM * DIM * 6 + DIM * 8;
        if bytes.len() != need
            || &bytes[..8] != b"MOESCRN1"
            || bytes[8..12] != (DIM as u32).to_le_bytes()
        {
            return Err(Error::Plan(
                "screen: not a rotation file for this width".into(),
            ));
        }
        let f32s = |b: &[u8]| -> Vec<f32> {
            b.as_chunks::<4>()
                .0
                .iter()
                .map(|v| f32::from_le_bytes(*v))
                .collect()
        };
        let (a, rest) = bytes[16..].split_at(DIM * DIM * 4);
        let (b, rest) = rest.split_at(DIM * DIM * 2);
        let (mu, weight) = rest.split_at(DIM * 4);
        let out = ScreenBasis {
            a: f32s(a),
            b: b.as_chunks::<2>()
                .0
                .iter()
                .map(|v| u16::from_le_bytes(*v))
                .collect(),
            mu: f32s(mu),
            weight: f32s(weight),
        };
        out.check()?;
        Ok(out)
    }

    /// No rotation (for tests: valid, but the bound is loose).
    pub fn identity() -> ScreenBasis {
        let mut a = vec![0f32; DIM * DIM];
        let mut b = vec![0u16; DIM * DIM];
        for i in 0..DIM {
            a[i * DIM + i] = 1.0;
            b[i * DIM + i] = 0x3c00;
        }
        ScreenBasis {
            a,
            b,
            mu: vec![0.0; DIM],
            weight: vec![1.0; DIM],
        }
    }

    fn check(&self) -> Result<()> {
        let mut floats = self.a.iter().chain(&self.mu).chain(&self.weight);
        if floats.all(|v| v.is_finite())
            && self.b.iter().all(|h| safe_half(*h))
            && self.weight.iter().all(|v| *v > 1e-9)
        {
            Ok(())
        } else {
            Err(Error::Plan("screen: rotation holds unusable values".into()))
        }
    }

    /// Upper bound of the spectral norm of `B`: `|B|^2 <= |B B^T|_F`.
    fn stretch(b: &[f32]) -> f64 {
        let mut rows = vec![0f64; DIM];
        parallel(&mut rows, 1, |first, part| {
            for (r, o) in part.iter_mut().enumerate() {
                let own = &b[(first + r) * DIM..][..DIM];
                let others = b.as_chunks::<DIM>().0.iter();
                *o = others.map(|other| dot64(own, other).powi(2)).sum();
            }
        });
        rows.iter().sum::<f64>().sqrt().sqrt() * 1.0001
    }

    /// Upper bound of the spectral norm of `I - A^T B`: `|E|^2 <= |E^T E|_F`.
    fn defect(&self, b: &[f32]) -> f64 {
        let turn = |x: &[f32]| -> Vec<f32> {
            let mut t = vec![0f32; DIM * DIM];
            parallel(&mut t, DIM, |first, part| {
                for (r, row) in part.chunks_mut(DIM).enumerate() {
                    for (c, o) in row.iter_mut().enumerate() {
                        *o = x[c * DIM + first + r];
                    }
                }
            });
            t
        };
        let (at, bt) = (turn(&self.a), turn(b));
        let mut e = vec![0f32; DIM * DIM];
        parallel(&mut e, DIM, |first, part| {
            for (r, row) in part.chunks_mut(DIM).enumerate() {
                for (c, o) in row.iter_mut().enumerate() {
                    let i = first + r;
                    let d = dot64(&at[i * DIM..][..DIM], &bt[c * DIM..][..DIM]);
                    *o = (f64::from(u8::from(i == c)) - d) as f32;
                }
            }
        });
        let mut rows = vec![0f64; DIM];
        parallel(&mut rows, 1, |first, part| {
            for (r, o) in part.iter_mut().enumerate() {
                let own = &e[(first + r) * DIM..][..DIM];
                *o = (0..DIM)
                    .map(|c| dot64(own, &e[c * DIM..][..DIM]).powi(2))
                    .sum();
            }
        });
        rows.iter().sum::<f64>().sqrt().sqrt() * 1.0001 + 1e-9
    }
}

/// FNV-1a over words.
fn check_value(start: u32, words: &[u32]) -> u32 {
    let mut h = u64::from(start) ^ 0xcbf2_9ce4_8422_2325;
    for w in words {
        h = (h ^ u64::from(*w)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    (h ^ (h >> 32)) as u32
}

fn band(i: usize) -> usize {
    match i {
        0..96 => 0,
        96..192 => 1,
        192..384 => 2,
        384..768 => 3,
        768..1152 => 4,
        1152..1536 => 5,
        1536..1920 => 6,
        1920..2304 => 7,
        _ => 8,
    }
}

/// Beginning of the file.
const MAGIC: &[u8; 8] = b"MOESCRD5";
/// The same of version 0.2.0: [`ScreenData::from_earlier`].
const EARLIER: &[u8; 8] = b"MOESCRD4";

/// What the rounding of the device depends on: both norms of `B` and that of the mean row.
struct Rounding {
    bf: f64,
    b2: f64,
    muf: f64,
}

impl Rounding {
    /// Bound of it relative to `|x|` and to the scale `s` of a token, for the lengths `q` of the
    /// stored row and `y` of the row itself in that scale. Every step may round to the farther
    /// neighbour. 200 of them follow each other in the rotation, where the terms add up to
    /// `|B|_F |x|`; 160 in sums that reach `|Y| |x'|`, with `|x'|` at most the spectral norm of
    /// `B` times `|x|`; then the mean.
    fn on_device(&self, q: f64, y: f64, s: f64) -> f64 {
        const STEP: f64 = 1.0 / 8_388_608.0;
        STEP * (q.max(y) * (210.0 * self.bf + 170.0 * self.b2) + 200.0 * self.muf / s)
    }
}

/// The stored forms of a matrix, ready for the device.
#[derive(Debug, Clone, PartialEq)]
pub struct ScreenData {
    /// Tokens.
    pub vocab: u32,
    /// What the forms were built from, as the caller names it (kept in the file).
    pub key: [u8; 32],
    /// Check value of the matrix the forms were built from.
    source: u32,
    codes: Vec<u32>,
    norms: Vec<u32>,
    refine: Vec<u32>,
    rotate: Vec<u32>,
    fixed: Vec<f32>,
}

impl ScreenData {
    /// Builds the stored forms of `m`. Costs one product of the matrix with the rotation in
    /// binary64; meant to be kept in a cache file.
    pub fn build(m: &PackedMatrix, basis: &ScreenBasis) -> Result<ScreenData> {
        basis.check()?;
        if m.cols as usize != DIM || m.rows == 0 || !m.rows.is_multiple_of(4096) {
            return Err(Error::Plan(
                "screen: width 3072 and a multiple of 4096 tokens required".into(),
            ));
        }
        const U: f64 = 1.0 / 16_777_216.0;
        let v = m.rows as usize;
        let b: Vec<f32> = basis.b.iter().map(|h| half(*h) as f32).collect();
        let turn_err = basis.defect(&b);
        let bf = norm64(b.iter().map(|x| f64::from(*x))) * 1.0001;
        let af = norm64(basis.a.iter().map(|x| f64::from(*x))) * 1.0001;
        let muf = norm64(basis.mu.iter().map(|x| f64::from(*x))) * 1.0001;
        let rounding = Rounding {
            bf,
            b2: ScreenBasis::stretch(&b),
            muf,
        };
        let root: Vec<f64> = basis.weight.iter().map(|g| f64::from(*g).sqrt()).collect();
        // Per token: codes, refinement codes, scale, norms of both steps (binary64).
        let unit = HEADER + MORE + 1 + 4 * SLOTS;
        let mut raw = vec![0u32; v * unit];
        parallel(&mut raw, unit, |first, part| {
            let mut w = vec![0f32; DIM];
            let mut y = vec![0f64; DIM];
            for (r, o) in part.chunks_mut(unit).enumerate() {
                let t = first + r;
                let (mut n6, mut nc) = (0f64, 0f64);
                for (j, x) in w.iter_mut().enumerate() {
                    let full = m.element(t, j) * m.scale(t, j / 32);
                    n6 += f64::from(full).powi(2);
                    *x = full - basis.mu[j];
                    nc += f64::from(*x).powi(2);
                }
                let (n6, nc) = (n6.sqrt(), nc.sqrt());
                for (k, x) in y.iter_mut().enumerate() {
                    *x = dot64(&basis.a[k * DIM..][..DIM], &w);
                }
                let rms = norm64(y.iter().copied()) / (DIM as f64).sqrt();
                let scale = (rms as f32).max(1e-20);
                let s = f64::from(scale);
                let mut n = [[0f64; SLOTS]; 2];
                let mut q2 = [0f64; 2];
                for (k, x) in y.iter().enumerate() {
                    let (coarse, fine) = if k < FINE {
                        let q = (4.0 * x / (S4 * s)).floor().clamp(-32.0, 31.0) as i32 + 32;
                        let (l, z) = (k / 24, k % 24);
                        let hi = (q >> 2) as u32;
                        o[slot4(l, z / 8)] |= hi << (8 * (z % 4) + 4 * ((z / 4) % 2));
                        let (word, shift) = more(l, z);
                        o[HEADER + word] |= ((q & 3) as u32) << shift;
                        (
                            (f64::from(hi) - 7.5) * S4 * s,
                            (f64::from(q) - 31.5) / 4.0 * S4 * s,
                        )
                    } else {
                        let q = (x / (S2 * s)).floor().clamp(-8.0, 7.0) as i32 + 8;
                        let i = k - FINE;
                        let (l, z) = (i / 24, i % 24);
                        let hi = (q >> 2) as u32;
                        if z < 16 {
                            o[slot2(l)] |= hi << (8 * (z % 4) + 2 * (z / 4));
                        } else {
                            o[slot_half(l)] |= hi << (8 * (z % 4) + 2 * (z / 4 - 4));
                        }
                        let (word, shift) = more(l, 24 + z);
                        o[HEADER + word] |= ((q & 3) as u32) << shift;
                        (
                            4.0 * (f64::from(hi) - 1.5) * S2 * s,
                            (f64::from(q) - 7.5) * S2 * s,
                        )
                    };
                    for (h, z) in [coarse, fine].into_iter().enumerate() {
                        n[h][band(k)] += ((x - z) * root[k]).powi(2);
                        q2[h] += z * z;
                    }
                }
                o[HEADER + MORE] = scale.to_bits();
                for h in 0..2 {
                    for z in &mut n[h][..9] {
                        *z = z.sqrt();
                    }
                    n[h][9] = q2[h].sqrt();
                    n[h][10] = turn_err * nc
                        // `Y` in binary64, the mean subtracted in f32
                        + nc * af * bf * 1e-12
                        + U * (n6 + muf)
                        // the exact kernel (27 rounded operations deep)
                        + 8e-6 * n6
                        + s * rounding.on_device(q2[h].sqrt() / s, (DIM as f64).sqrt(), s);
                    for (b, z) in n[h].iter().enumerate() {
                        let bits = (z / s * (1.0 + 1e-6)).to_bits();
                        o[HEADER + MORE + 1 + (h * SLOTS + b) * 2] = bits as u32;
                        o[HEADER + MORE + 2 + (h * SLOTS + b) * 2] = (bits >> 32) as u32;
                    }
                }
            }
        });
        let norm = |t: usize, h: usize, b: usize| {
            let at = t * unit + HEADER + MORE + 1 + (h * SLOTS + b) * 2;
            f64::from_bits(u64::from(raw[at]) | (u64::from(raw[at + 1]) << 32))
        };
        // One step per slot for the byte form of the norms.
        let mut step = [[0f64; SLOTS]; 2];
        for t in 0..v {
            for (h, s) in step.iter_mut().enumerate() {
                for (b, s) in s.iter_mut().enumerate() {
                    *s = s.max(norm(t, h, b) / 254.0);
                }
            }
        }
        for s in step.iter_mut().flatten() {
            *s = s.max(1e-30) * (1.0 + 1e-6);
        }
        // The second step takes the radius of the first back out of a rounded sum.
        let (first, second) = step.split_at_mut(1);
        for (one, two) in first[0].iter().zip(&mut second[0]) {
            *two += BACK * one * 1.01;
        }
        let mut out = ScreenData {
            vocab: m.rows,
            key: [0; 32],
            source: m
                .words
                .chunks(4096 * m.format.row_words(m.cols) as usize)
                .fold(0, check_value),
            codes: vec![0; v * CODE],
            norms: vec![0; v * 4],
            refine: vec![0; v * REF],
            rotate: vec![0; DIM * DIM / 2],
            fixed: vec![0.0; 2 * DIM + 16],
        };
        for t in 0..v {
            let o = &raw[t * unit..][..unit];
            // Two tokens share nine words per lane.
            let odd = t & 1;
            for l in 0..64 {
                let at = (t / 2) * 2 * CODE + l * 9;
                for j in 0..3 {
                    out.codes[at + odd * 3 + j] = o[slot4(l, j)];
                }
                out.codes[at + 6 + odd] = o[slot2(l)];
                out.codes[at + 8] |= o[slot_half(l)] << (4 * odd);
            }
            let bytes = |h: usize| {
                let mut w = [0u32; 3];
                for b in 0..SLOTS {
                    let back = if h == 1 {
                        BACK * 255.0 * step[0][b]
                    } else {
                        0.0
                    };
                    let q = ((norm(t, h, b) + back) / step[h][b]).ceil();
                    // Not a number is refused too.
                    if !(0.0..=255.0).contains(&q) {
                        return Err(Error::Plan("screen: a norm does not fit".into()));
                    }
                    w[b / 4] |= (q as u32) << (8 * (b % 4));
                }
                Ok(w)
            };
            let (one, two, scale) = (bytes(0)?, bytes(1)?, o[HEADER + MORE]);
            out.norms[t * 4] = scale;
            out.norms[t * 4 + 1..t * 4 + 4].copy_from_slice(&one);
            let r = &mut out.refine[t * REF..][..REF];
            r[..MORE].copy_from_slice(&o[HEADER..HEADER + MORE]);
            r[MORE] = scale;
            r[MORE + 1..MORE + 4].copy_from_slice(&one);
            r[MORE + 4..MORE + 7].copy_from_slice(&two);
        }
        // Eight columns of `B` per uvec4, the outputs next to each other.
        for (i, row) in basis.b.as_chunks::<DIM>().0.iter().enumerate() {
            for (c, h) in row.iter().enumerate() {
                out.rotate[((c / 8) * DIM + i) * 4 + (c % 8) / 2] |=
                    u32::from(*h) << (16 * (c % 2));
            }
        }
        const UP: f64 = 1.0002;
        for k in 0..DIM {
            out.fixed[k] = (step[0][band(k)] / root[k] * UP) as f32;
            out.fixed[DIM + k] = basis.mu[k];
        }
        out.fixed[2 * DIM] = (step[0][9] * UP) as f32;
        out.fixed[2 * DIM + 1] = (step[0][10] * UP) as f32;
        for b in 0..SLOTS {
            out.fixed[2 * DIM + 4 + b] = (step[1][b] / step[0][b] * UP) as f32;
        }
        Ok(out)
    }

    /// Bytes the first step reads per pass.
    pub fn first_bytes(&self) -> u64 {
        4 * (self.codes.len() + self.norms.len() + self.rotate.len()) as u64
    }

    /// Device bytes of the stored forms and of the buffers of the heads of all row stages.
    pub fn device_bytes(&self) -> u64 {
        // Rows of the stages 1, 2, 3, 4 and 8; per row the bounds, the list and the partial sums.
        let rows = 1 + 2 + 3 + 4 + 8;
        let own = rows * (u64::from(self.vocab) * 12 + 4 * DIM as u64 * 4) + 5 * 4 * STATE_WORDS;
        self.first_bytes() + 4 * (self.refine.len() + self.fixed.len()) as u64 + own
    }

    /// Zeros in the sizes of a matrix of `vocab` rows, for a memory plan before the first start.
    pub fn blank(vocab: u32) -> ScreenData {
        let v = vocab as usize;
        ScreenData {
            vocab,
            key: [0; 32],
            source: 0,
            codes: vec![0; v * CODE],
            norms: vec![0; v * 4],
            refine: vec![0; v * REF],
            rotate: vec![0; DIM * DIM / 2],
            fixed: vec![0.0; 2 * DIM + 16],
        }
    }

    /// The cache file form: magic, tokens, check value, key, all parts as little-endian words, then the SHA-256 of
    /// everything before it.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        out.extend(self.vocab.to_le_bytes());
        out.extend(self.source.to_le_bytes());
        out.extend(self.key);
        for part in [&self.codes, &self.norms, &self.refine, &self.rotate] {
            out.extend(part.iter().flat_map(|w| w.to_le_bytes()));
        }
        out.extend(self.fixed.iter().flat_map(|w| w.to_le_bytes()));
        let digest = moe_pack::Digest::of(&out);
        out.extend(digest.0);
        out
    }

    /// Reads [`ScreenData::to_bytes`]. Sizes and digest are checked here, the matrix it belongs to by
    /// [`ScreenData::check_source`].
    pub fn from_bytes(bytes: &[u8]) -> Result<ScreenData> {
        let out = Self::read(bytes, MAGIC)?;
        let safe = |w: &u32| safe_half(*w as u16) && safe_half((w >> 16) as u16);
        if out.rotate.iter().all(safe) {
            Ok(out)
        } else {
            Err(Error::Plan(
                "screen: the file holds subnormal numbers".into(),
            ))
        }
    }

    /// Reads a file of version 4 and makes it one of this version, without the matrix and without
    /// states. Its rotation holds subnormal numbers, so its bounds asked the driver to keep them,
    /// and they counted on rounding to the nearest.
    ///
    /// `B` times a power of two is exact, also for what was subnormal, and normal then. The scale
    /// of every token takes the power back out, so all products and the bands of the bound stay
    /// as they are. What the bound needs beyond the old one goes on top of the old constants,
    /// for the token that needs most of it.
    pub fn from_earlier(bytes: &[u8]) -> Result<ScreenData> {
        let bad = |what: &str| Error::Plan(format!("screen: the earlier file {what}"));
        let mut out = Self::read(bytes, EARLIER)?;
        let halves = |w: &u32| [half(*w as u16), half((w >> 16) as u16)];
        let most = out.rotate.iter().flat_map(halves);
        let most = most.fold(0f64, |m, v| m.max(v.abs()));
        // Also refuses the codes of infinity, which `half` reads as large numbers.
        if !(most > 0.0 && most < 65_536.0) {
            return Err(bad("holds no rotation"));
        }
        let up = 2f64.powi(12 - most.log2().floor() as i32);
        let mut b = vec![0f32; DIM * DIM];
        for (at, w) in out.rotate.iter_mut().enumerate() {
            let mut both = 0;
            for (i, v) in halves(w).into_iter().enumerate() {
                let code = fit::to_half(v * up);
                if half(code) != v * up {
                    return Err(bad("cannot be scaled exactly"));
                }
                both |= u32::from(code) << (16 * i);
                // Eight columns per four words, the outputs next to each other.
                let (row, column) = ((at / 4) % DIM, at / 4 / DIM * 8 + at % 4 * 2 + i);
                b[row * DIM + column] = (v * up) as f32;
            }
            *w = both;
        }
        let norm = |v: &[f32]| norm64(v.iter().map(|x| f64::from(*x))) * 1.0001;
        let rounding = Rounding {
            bf: norm(&b),
            b2: ScreenBasis::stretch(&b),
            muf: norm(&out.fixed[DIM..2 * DIM]),
        };
        let v = out.vocab as usize;
        for t in 0..v {
            let s = f64::from(f32::from_bits(out.norms[t * 4])) / up;
            let s = s as f32;
            if !s.is_normal() || out.refine[t * REF + MORE] != out.norms[t * 4] {
                return Err(bad("has an unusable scale"));
            }
            out.norms[t * 4] = s.to_bits();
            out.refine[t * REF + MORE] = s.to_bits();
        }
        // Per token what is missing in the slot of `|x|`, and in every slot of the second step.
        let fixed = &out.fixed;
        let old = f64::from(fixed[2 * DIM + 1]) * up;
        let second = |b: usize| f64::from(fixed[2 * DIM + 4 + b]);
        let mut missing = vec![[0f64; SLOTS]; v];
        parallel(&mut missing, 1, |first, part| {
            for (i, o) in part.iter_mut().enumerate() {
                let t = first + i;
                let s = f64::from(f32::from_bits(out.norms[t * 4]));
                let code = |h: usize, b: usize| {
                    let w = out.refine[t * REF + MORE + 1 + 3 * h + b / 4];
                    f64::from((w >> (8 * (b % 4))) & 255)
                };
                let q = out.lengths(t);
                let need = q.map(|q| rounding.on_device(q, (DIM as f64).sqrt(), s));
                let first = need[0] / (code(0, 10) * old);
                o[SLOTS - 1] = first.max(need[1] / (code(1, 10) * second(10) * old));
                for (b, o) in o[..SLOTS - 1].iter_mut().enumerate() {
                    if code(0, b) > 0.0 {
                        *o = BACK * code(0, b) / (code(1, b) * second(b));
                    }
                }
            }
        });
        let most = |b: usize| missing.iter().fold(0f64, |m, v| m.max(v[b]));
        let more = |v: f64, share: f64| ((v * (1.0 + share) * (1.0 + 1e-6)) as f32).next_up();
        let shares: Vec<f64> = (0..SLOTS).map(most).collect();
        // A code of zero gives infinity or no number.
        if !shares.iter().all(|s| (0.0..100.0).contains(s)) {
            return Err(bad("leaves no room for the bound"));
        }
        out.fixed[2 * DIM + 1] = more(old, shares[SLOTS - 1]);
        for (b, share) in shares[..SLOTS - 1].iter().enumerate() {
            let at = 2 * DIM + 4 + b;
            out.fixed[at] = more(f64::from(out.fixed[at]), *share);
        }
        Ok(out)
    }

    /// Lengths of the stored rows of both steps, in units of the scale of the token.
    fn lengths(&self, t: usize) -> [f64; 2] {
        let mut sum = [0f64; 2];
        let (at, odd) = ((t / 2) * 2 * CODE, t & 1);
        for l in 0..64 {
            let codes = &self.codes[at + l * 9..][..9];
            for z in 0..24 {
                let fine = codes[odd * 3 + z / 8] >> (8 * (z % 4) + 4 * ((z / 4) % 2));
                let coarse = if z < 16 {
                    codes[6 + odd] >> (2 * (z / 4))
                } else {
                    codes[8] >> (4 * odd + 2 * (z / 4 - 4))
                };
                let refined = |z: usize| {
                    let (word, shift) = more(l, z);
                    f64::from((self.refine[t * REF + word] >> shift) & 3) - 1.5
                };
                let one = [
                    (f64::from(fine & 15) - 7.5) * S4,
                    4.0 * (f64::from((coarse >> (8 * (z % 4))) & 3) - 1.5) * S2,
                ];
                let two = [
                    one[0] + refined(z) / 4.0 * S4,
                    one[1] + refined(24 + z) * S2,
                ];
                sum[0] += one[0] * one[0] + one[1] * one[1];
                sum[1] += two[0] * two[0] + two[1] * two[1];
            }
        }
        sum.map(f64::sqrt)
    }

    fn read(bytes: &[u8], magic: &[u8; 8]) -> Result<ScreenData> {
        let bad = || Error::Plan("screen: damaged file or one of another version".into());
        let end = bytes.len().checked_sub(32).ok_or_else(bad)?;
        let (content, digest) = bytes.split_at(end);
        let (head, body) = content.split_at_checked(48).ok_or_else(bad)?;
        let vocab = u32::from_le_bytes([head[8], head[9], head[10], head[11]]);
        let v = vocab as usize;
        let sizes = [v * CODE, v * 4, v * REF, DIM * DIM / 2, 2 * DIM + 16];
        let mut key = [0; 32];
        key.copy_from_slice(&head[16..]);
        if &head[..8] != magic
            || v == 0
            || v > 1 << 22
            || !v.is_multiple_of(4096)
            || body.len() != sizes.iter().sum::<usize>() * 4
            || moe_pack::Digest::of(content).0 != *digest
        {
            return Err(bad());
        }
        let mut words = body
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b));
        let mut take = |n: usize| words.by_ref().take(n).collect::<Vec<u32>>();
        let [codes, norms, refine, rotate, fixed] = sizes.map(&mut take);
        Ok(ScreenData {
            vocab,
            key,
            source: u32::from_le_bytes([head[12], head[13], head[14], head[15]]),
            codes,
            norms,
            refine,
            rotate,
            fixed: fixed.into_iter().map(f32::from_bits).collect(),
        })
    }

    /// Compares the check value with the output matrix on the device: the bounds hold only for
    /// the matrix they were built from. `false`: it is another one, so the screen is of no use.
    pub fn check_source(&self, gpu: &Gpu, arena: &Arena, m: MatRef) -> Result<bool> {
        // A walk over a kernel cache holds no weights and computes nothing.
        if gpu.cache_walk().is_some() {
            return Ok(true);
        }
        let row = u64::from(m.format.row_words(m.cols));
        let mut value = 0;
        for s in &arena.plan().placement(m.placement)?.segments {
            let (mut at, end) = (s.offset / 4, s.offset / 4 + s.units * row);
            while at < end {
                // A whole number of rows, so that the pieces do not depend on the segments.
                let n = (end - at).min(4096 * row);
                value = check_value(value, &gpu.read_u32(arena.buffer(s.chunk), at, n as usize)?);
                at += n;
            }
        }
        Ok(value == self.source && m.rows == self.vocab)
    }

    /// Creates the device buffers (shared by the heads of all row stages).
    pub fn upload(&self, gpu: &mut Gpu) -> Result<ScreenBuffers> {
        let mut made = Vec::new();
        for words in [&self.codes, &self.norms, &self.refine, &self.rotate] {
            let b = gpu.create_buffer(words.len() as u64 * 4)?;
            // Nothing reads it in a walk over a kernel cache. Many of those run at once, and the
            // zeros of a blank screen take memory only when they are read or written.
            if gpu.cache_walk().is_none() {
                gpu.write_u32(b, 0, words)?;
            }
            made.push(b);
        }
        let fixed = gpu.create_buffer(self.fixed.len() as u64 * 4)?;
        gpu.write_f32(fixed, 0, &self.fixed)?;
        Ok(ScreenBuffers {
            vocab: self.vocab,
            first_bytes: self.first_bytes(),
            codes: made[0],
            norms: made[1],
            refine: made[2],
            rotate: made[3],
            fixed,
        })
    }

    /// How many logits of `count` of the states lie above one of their bounds: 0, or the file
    /// must not be used.
    pub fn count_wrong_bounds(
        &self,
        m: &PackedMatrix,
        basis: &ScreenBasis,
        states: &[f32],
        count: usize,
    ) -> usize {
        let states = states.as_chunks::<DIM>().0;
        let mut wrong = vec![0usize; count];
        parallel(&mut wrong, 1, |first, part| {
            for (i, o) in part.iter_mut().enumerate() {
                let x = &states[(first + i) * states.len() / count];
                let bounds = self.bounds(basis, x);
                *o = bounds
                    .iter()
                    .enumerate()
                    .filter(|(t, b)| {
                        let y = f64::from(crate::variant5::head::head_logit(m, *t, x));
                        // Not a number counts as wrong.
                        !(b[0] >= y && b[1] >= y)
                    })
                    .count();
            }
        });
        wrong.iter().sum()
    }

    /// Host twin of both steps: the upper bounds of every logit (for tests).
    pub fn bounds(&self, basis: &ScreenBasis, x: &[f32]) -> Vec<[f64; 2]> {
        let turned: Vec<f64> = basis
            .b
            .as_chunks::<DIM>()
            .0
            .iter()
            .map(|r| r.iter().zip(x).map(|(h, v)| half(*h) * f64::from(*v)).sum())
            .collect();
        let mean: f64 = basis
            .mu
            .iter()
            .zip(x)
            .map(|(a, b)| f64::from(*a) * f64::from(*b))
            .sum();
        let mut xi = [0f64; SLOTS];
        for (k, v) in turned.iter().enumerate() {
            xi[band(k)] += (v * f64::from(self.fixed[k])).powi(2);
        }
        for z in &mut xi {
            *z = z.sqrt();
        }
        xi[10] =
            (norm64(x.iter().map(|v| f64::from(*v))) + 1e-12) * f64::from(self.fixed[2 * DIM + 1]);
        (0..self.vocab as usize)
            .map(|t| {
                let s = f64::from(f32::from_bits(self.norms[t * 4]));
                let (mut one, mut two) = (0f64, 0f64);
                for i in 0..FINE {
                    let (l, z) = (i / 24, i % 24);
                    let at = (t / 2) * 2 * CODE + l * 9;
                    let odd = t & 1;
                    let w = self.codes[at + odd * 3 + z / 8];
                    let c = (w >> (8 * (z % 4) + 4 * ((z / 4) % 2))) & 15;
                    one += (f64::from(c) - 7.5) * S4 * turned[i];
                    let w = if z < 16 {
                        self.codes[at + 6 + odd] >> (2 * (z / 4))
                    } else {
                        self.codes[at + 8] >> (4 * odd + 2 * (z / 4 - 4))
                    };
                    let c = (w >> (8 * (z % 4))) & 3;
                    one += 4.0 * (f64::from(c) - 1.5) * S2 * turned[FINE + i];
                    let (word, shift) = more(l, 24 + z);
                    let f = self.refine[t * REF + word] >> shift;
                    two += (f64::from(f & 3) - 1.5) * S2 * turned[FINE + i];
                    let (word, shift) = more(l, z);
                    let f = self.refine[t * REF + word] >> shift;
                    two += (f64::from(f & 3) - 1.5) / 4.0 * S4 * turned[i];
                }
                let radius = |o: usize, second: bool| -> f64 {
                    (0..SLOTS)
                        .map(|b| {
                            let q = (self.refine[t * REF + o + b / 4] >> (8 * (b % 4))) & 255;
                            let k = if second {
                                f64::from(self.fixed[2 * DIM + 4 + b])
                            } else {
                                1.0
                            };
                            f64::from(q) * xi[b] * k
                        })
                        .sum()
                };
                [
                    mean + s * (one + radius(MORE + 1, false)),
                    mean + s * (one + two + radius(MORE + 4, true)),
                ]
            })
            .collect()
    }
}

/// Device buffers of a [`ScreenData`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScreenBuffers {
    pub(super) vocab: u32,
    pub(super) first_bytes: u64,
    codes: BufferId,
    norms: BufferId,
    refine: BufferId,
    rotate: BufferId,
    fixed: BufferId,
}

impl ScreenBuffers {
    /// Releases the buffers.
    pub fn free(self, gpu: &mut Gpu) {
        for b in [self.codes, self.norms, self.refine, self.rotate, self.fixed] {
            gpu.destroy_buffer(b);
        }
    }
}

#[path = "head_screen_fit.rs"]
mod fit;
#[path = "head_screen_glsl.rs"]
mod glsl;
pub use fit::MIN_STATES;
pub(super) use glsl::{Own, Sources, stages};

/// Kernel sources (`(cache key, GLSL)`) of the screened method for a row stage; every kernel
/// needs subgroups of 64 lanes.
pub fn kernel_sources(vocab: u32, stage: u32, cap: u32) -> Vec<(String, String)> {
    let l = HeadLayout {
        vocab,
        dim: DIM as u32,
        cap,
        stage,
    };
    glsl::sources(&l, true)
}

/// As [`kernel_sources`]: the kernels that `top_k` and `top_p` need besides
/// ([`HeadSpec::rank`]).
pub fn rank_kernel_sources(vocab: u32, stage: u32, cap: u32) -> Vec<(String, String)> {
    let l = HeadLayout {
        vocab,
        dim: DIM as u32,
        cap,
        stage,
    };
    glsl::rank_sources(&l, true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::{random_matrix, random_vec};
    use crate::variant5::head::head_logit;

    /// A dense rotation with a matching inverse: a product of two Householder reflections with
    /// a diagonal on both sides, `B` rounded to FP16.
    fn basis() -> ScreenBasis {
        let mut b = ScreenBasis::identity();
        let u = random_vec(DIM, 1.0, 5);
        let n = 2.0 / norm64(u.iter().map(|v| f64::from(*v))).powi(2);
        let f16 = |v: f64| -> u16 {
            let bits = (v as f32).to_bits();
            let e = ((bits >> 23) & 255) as i32 - 112;
            let sign = ((bits >> 16) & 0x8000) as u16;
            if e <= 0 {
                sign
            } else {
                sign | ((e as u16) << 10) | ((bits >> 13) & 1023) as u16
            }
        };
        for i in 0..DIM {
            let d = 0.25 + (i % 7) as f64 * 0.25;
            for j in 0..DIM {
                let h = f64::from(u8::from(i == j)) - n * f64::from(u[i]) * f64::from(u[j]);
                b.a[i * DIM + j] = (h / d) as f32;
                b.b[i * DIM + j] = f16(h * d);
            }
            b.mu[i] = (i % 5) as f32 * 1e-3;
            b.weight[i] = 1.0 / (1.0 + i as f32 / 300.0);
        }
        b
    }

    #[test]
    fn bounds_hold_and_find_the_best_token() {
        let m = random_matrix(WeightFormat::int_e4m4(6), 4096, DIM as u32, 7);
        for b in [ScreenBasis::identity(), basis()] {
            let mut s = ScreenData::build(&m, &b).unwrap();
            s.key = [7; 32];
            let blank = ScreenData::blank(s.vocab);
            assert_eq!(blank.device_bytes(), s.device_bytes());
            let mut bytes = s.to_bytes();
            assert_eq!(ScreenData::from_bytes(&bytes).unwrap(), s);
            // One flipped bit anywhere is seen.
            for at in [3, 20, 60, bytes.len() / 2, bytes.len() - 1] {
                bytes[at] ^= 16;
                assert!(ScreenData::from_bytes(&bytes).is_err());
                bytes[at] ^= 16;
            }
            // Random states, a planted winner, zero, and one direction only.
            let mut xs: Vec<Vec<f32>> = (0..3).map(|i| random_vec(DIM, 2.0, 90 + i)).collect();
            xs.push(
                (0..DIM)
                    .map(|j| m.element(1234, j) * m.scale(1234, j / 32))
                    .collect(),
            );
            xs.push(vec![0.0; DIM]);
            xs.push((0..DIM).map(|j| if j == 77 { 50.0 } else { 0.0 }).collect());
            for x in &xs {
                let u = s.bounds(&b, x);
                for (t, u) in u.iter().enumerate() {
                    let y = f64::from(head_logit(&m, t, x));
                    assert!(u[0] >= y && u[1] >= y, "token {t}: {u:?} below {y}");
                }
            }
            let y: Vec<f32> = (0..4096).map(|t| head_logit(&m, t, &xs[3])).collect();
            let top = f64::from(y.iter().copied().fold(f32::NEG_INFINITY, f32::max));
            let u = s.bounds(&b, &xs[3]);
            let left = [0, 1].map(|k| u.iter().filter(|u| u[k] >= top).count());
            assert!(left[1] <= left[0] && left[1] < 4096, "{left:?}");
        }
    }

    #[test]
    fn a_file_with_subnormal_numbers_is_refused() {
        // Sealed like a good one: by an earlier version, or with one value a driver may flush.
        let seal = |mut bytes: Vec<u8>| {
            bytes.truncate(bytes.len() - 32);
            let digest = moe_pack::Digest::of(&bytes);
            bytes.extend(digest.0);
            bytes
        };
        let mut s = ScreenData::blank(4096);
        let bytes = s.to_bytes();
        assert!(ScreenData::from_bytes(&seal(bytes.clone())).is_ok());
        let mut old = bytes;
        old[7] = b'4';
        assert!(ScreenData::from_bytes(&seal(old)).is_err());
        for (word, good) in [
            (0x0000_8000, true),
            (0x0400_fbff, true),
            (0x0000_0001, false),
            (0x83ff_0000, false),
            (0x0000_7c00, false),
        ] {
            s.rotate[77] = word;
            assert_eq!(
                ScreenData::from_bytes(&s.to_bytes()).is_ok(),
                good,
                "{word:x}"
            );
        }
        let mut b = ScreenBasis::identity();
        assert!(b.check().is_ok());
        b.b[5] = 0x03ff;
        assert!(b.check().is_err());
    }

    #[test]
    fn a_file_of_the_version_before_is_made_one_of_this() {
        let m = random_matrix(WeightFormat::int_e4m4(6), 4096, DIM as u32, 7);
        // Few bits per value, so that also what is subnormal later is exact.
        let mut b = basis();
        for h in &mut b.b {
            *h = fit::to_half((half(*h) * 32.0).round() / 32.0);
        }
        let s = ScreenData::build(&m, &b).unwrap();
        // As version 4 wrote it: a small rotation, larger scales, less for the rounding.
        let mut old = s.clone();
        for w in &mut old.rotate {
            let small =
                |h: u16| u32::from((half(h).abs() * 2f64.powi(24 - 19)) as u16 | (h & 0x8000));
            *w = small(*w as u16) | (small((*w >> 16) as u16) << 16);
        }
        let times = |w: &mut u32| *w = (f32::from_bits(*w) * 2f32.powi(19)).to_bits();
        for t in 0..4096 {
            times(&mut old.norms[t * 4]);
            times(&mut old.refine[t * REF + MORE]);
        }
        old.fixed[2 * DIM + 1] *= 0.4 * 2f32.powi(-19);
        old.key = [3; 32];
        let seal = |magic: &[u8; 8], data: &ScreenData| {
            let mut bytes = data.to_bytes();
            bytes.truncate(bytes.len() - 32);
            bytes[..8].copy_from_slice(magic);
            let digest = moe_pack::Digest::of(&bytes);
            bytes.extend(digest.0);
            bytes
        };
        let bytes = seal(EARLIER, &old);
        assert!(ScreenData::from_bytes(&bytes).is_err());
        let new = ScreenData::from_earlier(&bytes).unwrap();
        assert_eq!((new.key, new.vocab, new.source), ([3; 32], 4096, s.source));
        assert_eq!(ScreenData::from_bytes(&new.to_bytes()).unwrap(), new);
        // The codes stay, and the rotation is the one from before times a power of two.
        assert!(new.codes == s.codes && new.rotate != old.rotate);
        let mut turned = b.clone();
        for (at, w) in new.rotate.iter().enumerate() {
            let (row, column) = ((at / 4) % DIM, at / 4 / DIM * 8 + at % 4 * 2);
            turned.b[row * DIM + column] = *w as u16;
            turned.b[row * DIM + column + 1] = (w >> 16) as u16;
        }
        let ratio = half(turned.b[0]) / half(b.b[0]);
        assert!(ratio.log2().fract() == 0.0);
        let same = |(n, o): (&u16, &u16)| half(*n) == half(*o) * ratio;
        assert!(turned.b.iter().zip(&b.b).all(same));
        // The slot for the rounding is at least what a new file asks for.
        let slot = |d: &ScreenData, t: usize, by: f64| {
            let scale = f64::from(f32::from_bits(d.norms[t * 4]));
            let code = f64::from((d.norms[t * 4 + 3] >> 16) & 255);
            code * scale * f64::from(d.fixed[2 * DIM + 1]) * by
        };
        let rounding = Rounding {
            bf: norm64(b.b.iter().map(|h| half(*h))),
            b2: 0.0,
            muf: 0.0,
        };
        for t in 0..4096 {
            let scale = f64::from(f32::from_bits(s.norms[t * 4]));
            let need = scale * rounding.on_device(s.lengths(t)[0], (DIM as f64).sqrt(), scale);
            assert!(slot(&new, t, 1.0) >= need, "{t}");
        }
        let mut xs: Vec<Vec<f32>> = (0..3).map(|i| random_vec(DIM, 2.0, 50 + i)).collect();
        xs.push(vec![0.0; DIM]);
        for x in &xs {
            for (t, u) in new.bounds(&turned, x).iter().enumerate() {
                let y = f64::from(head_logit(&m, t, x));
                assert!(u[0] >= y && u[1] >= y, "token {t}: {u:?} below {y}");
            }
        }
        // Not a file of this version, not a damaged one, not one without room for the bound.
        assert!(ScreenData::from_earlier(&new.to_bytes()).is_err());
        let mut damaged = bytes;
        damaged[5000] ^= 1;
        assert!(ScreenData::from_earlier(&damaged).is_err());
        for t in 0..4096 {
            old.refine[t * REF + MORE + 6] &= 0xff00_ffff;
        }
        assert!(ScreenData::from_earlier(&seal(EARLIER, &old)).is_err());
    }

    #[test]
    fn bounds_hold_with_what_became_zero() {
        // A rotation with values over many powers of two: after the move into the range of FP16
        // a part of them is still below it, and zero from then on.
        let m = random_matrix(WeightFormat::int_e4m4(6), 4096, DIM as u32, 7);
        let mut b = basis();
        let mut wide: Vec<f64> = b.b.iter().map(|h| half(*h)).collect();
        let mut a: Vec<f64> = b.a.iter().map(|v| f64::from(*v)).collect();
        for i in 0..DIM {
            // Rows of `B` from 1 down to 2^-20, those of `A` the other way.
            let f = 2f64.powi(-((i / 154) as i32));
            wide[i * DIM..][..DIM].iter_mut().for_each(|v| *v *= f);
            a[i * DIM..][..DIM].iter_mut().for_each(|v| *v /= f);
        }
        fit::balance(&mut a, &mut wide);
        b.a = a.iter().map(|v| *v as f32).collect();
        b.b = wide.iter().map(|v| fit::to_half(*v)).collect();
        let zero = wide
            .iter()
            .filter(|v| **v != 0.0 && fit::to_half(**v) & 0x7fff == 0);
        assert!(zero.count() > 100_000);
        let s = ScreenData::build(&m, &b).unwrap();
        let mut xs: Vec<Vec<f32>> = (0..3).map(|i| random_vec(DIM, 2.0, 70 + i)).collect();
        // The rows of `B` that lost most.
        xs.push((0..DIM).map(|j| wide[(DIM - 1) * DIM + j] as f32).collect());
        xs.push(random_vec(DIM, 1e-30, 74));
        for x in &xs {
            for (t, u) in s.bounds(&b, x).iter().enumerate() {
                let y = f64::from(head_logit(&m, t, x));
                assert!(u[0] >= y && u[1] >= y, "token {t}: {u:?} below {y}");
            }
        }
    }

    #[test]
    fn values_lost_behind_the_back_of_the_file_break_the_bound() {
        // What a driver would do that reads small values as zero, had the file not made them zero
        // itself: here the smaller part of a rotation.
        let m = random_matrix(WeightFormat::int_e4m4(6), 4096, DIM as u32, 7);
        let b = basis();
        let s = ScreenData::build(&m, &b).unwrap();
        let mut lost = b.clone();
        let small = |h: &u16| half(*h).abs() < 1.0;
        lost.b.iter_mut().filter(|h| small(h)).for_each(|h| *h = 0);
        // A state in the direction of what is gone, for one token.
        let row: Vec<f32> = (0..DIM)
            .map(|j| m.element(9, j) * m.scale(9, j / 32) - b.mu[j])
            .collect();
        let mut x = vec![0f32; DIM];
        for i in 0..DIM {
            let y = dot64(&b.a[i * DIM..][..DIM], &row);
            for (j, x) in x.iter_mut().enumerate() {
                let gone = half(b.b[i * DIM + j]) - half(lost.b[i * DIM + j]);
                *x += (y * gone) as f32;
            }
        }
        let y = f64::from(head_logit(&m, 9, &x));
        let kept = s.bounds(&b, &x)[9];
        assert!(kept[0] >= y && kept[1] >= y);
        assert!(s.bounds(&lost, &x)[9][1] < y);
    }

    #[test]
    fn two_rounds_draw_the_token_of_the_full_row() {
        use moe_sample::{SamplerParams, sample, steps::sample_two_step};
        let m = random_matrix(WeightFormat::int_e4m4(6), 4096, DIM as u32, 7);
        let b = basis();
        let s = ScreenData::build(&m, &b).unwrap();
        let row = |t: usize| (0..DIM).map(move |j| (t, j));
        let (mut proven, mut full) = (0, 0);
        for i in 0..12usize {
            // A few tokens lead, by less and less.
            let mut x = random_vec(DIM, 0.2, 90 + i as u64);
            for k in 0..3 * (i % 4) {
                let w: Vec<f32> = row((i * 997 + k * 301) % 4096)
                    .map(|(t, j)| m.element(t, j) * m.scale(t, j / 32))
                    .collect();
                let f = (12.0 - k as f32 * 0.7) / w.iter().map(|v| v * v).sum::<f32>();
                for (x, w) in x.iter_mut().zip(&w) {
                    *x += f * w;
                }
            }
            let u = s.bounds(&b, &x);
            let l: Vec<f32> = (0..4096).map(|t| head_logit(&m, t, &x)).collect();
            // To the next number above, as the bound is one from above.
            let up = |k: usize| u.iter().map(|u| (u[k] as f32).next_up()).collect();
            let (first, second): (Vec<f32>, Vec<f32>) = (up(0), up(1));
            for (top_k, top_p) in [
                (0, 1.0),
                (1, 1.0),
                (20, 1.0),
                (0, 0.95),
                (0, 0.5),
                (40, 0.9),
            ] {
                for seed in 0..6 {
                    let p = SamplerParams {
                        temperature: 1.0,
                        top_k,
                        top_p,
                        min_p: [0.0, 0.005][seed as usize % 2],
                        logit_bias: Vec::new(),
                    };
                    let got = sample_two_step(
                        &first,
                        BLOCK as usize,
                        |t, o| o.extend(t.iter().map(|t| second[*t as usize])),
                        |t, o| o.extend(t.iter().map(|t| l[*t as usize])),
                        &p,
                        seed,
                        i as u64,
                    )
                    .unwrap();
                    assert_eq!(got.choice, sample(&l, &p, seed, i as u64).unwrap(), "{p:?}");
                    if top_k != 0 || top_p < 1.0 {
                        proven += u32::from(!got.full);
                        full += u32::from(got.full);
                    }
                }
            }
        }
        assert!(proven > 60 && full > 10, "{proven} {full}");
    }

    #[test]
    fn the_second_round_leaves_the_first_as_it_is() {
        for stage in [1, 2, 3, 4, 8] {
            let screen = kernel_sources(262_144, stage, 4096);
            let more = rank_kernel_sources(262_144, stage, 4096);
            assert_eq!((screen.len(), more.len()), (7, 3));
            for (id, glsl) in &more {
                assert!(screen.iter().all(|(other, _)| other != id));
                if let Some(mut kernels) = crate::kernels::for_test("second round of the head") {
                    kernels.compiler.spirv(glsl).unwrap();
                }
            }
        }
    }

    #[test]
    fn a_broken_bound_is_seen() {
        // Without the norms the bound is an estimate and must fail somewhere.
        let m = random_matrix(WeightFormat::int_e4m4(6), 4096, DIM as u32, 7);
        let b = ScreenBasis::identity();
        let mut s = ScreenData::build(&m, &b).unwrap();
        for r in s.refine.chunks_mut(REF) {
            r[MORE + 1..MORE + 7].fill(0);
        }
        let x = random_vec(DIM, 2.0, 90);
        let u = s.bounds(&b, &x);
        let low = (0..4096)
            .filter(|t| u[*t][0] < f64::from(head_logit(&m, *t, &x)))
            .count();
        assert!(low > 1000, "{low}");
    }

    #[test]
    fn damaged_files_are_refused() {
        assert!(ScreenBasis::parse(b"MOESCRN1").is_err());
        assert!(ScreenData::from_bytes(MAGIC).is_err());
        let mut v = MAGIC.to_vec();
        v.extend([0u8; 64]);
        assert!(ScreenData::from_bytes(&v).is_err());
        let mut b = ScreenBasis::identity();
        b.weight[3] = f32::NAN;
        assert!(b.check().is_err());
    }
}
