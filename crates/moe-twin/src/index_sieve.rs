//! Twin of the sieve of the write path: which positions of a long context can be among the
//! `topk` best of the indexer, seen from coarse copies of the keys.
//!
//! A key `k` has a copy `k'` of 8-bit codes with one scale, and a number `eps` with
//! `|k - k'| + SUMS |k| <= eps`. For a row with queries `q_h` and head weights `w_h`,
//! `Q >= sum |w_h| |q_h|` and `s = sum w_h max(q_h.k, 0)`:
//!
//! 1. `|s - s'| <= sum |w_h| |q_h.(k - k')| <= Q |k - k'|`: `max(., 0)` brings numbers never
//!    further apart, and Cauchy-Schwarz.
//! 2. Rounding. Vulkan lets a sum or product in binary32 give either neighbour, a relative error
//!    of at most `u = 2^-23`. The exact kernel is `precise`: at most 41 roundings for a term. The
//!    sums of the coarse one are not, so a compiler may make one chain of them: at most 135. With
//!    the rounding of `k - k'` and of the ends both scores together are off by at most
//!    `180 u Q |k|`. [`SUMS`] is `193 u`, 7 % more.
//! 3. What a device flushes to zero adds up to less than `2.4e-29` for weights below
//!    [`WEIGHT_MOST`] and keys below [`KEY_MOST`]; [`FLUSHED`] is more. Rows with other weights,
//!    and all rows as long as a longer key was seen, keep every position.
//! 4. So `low = s' - e` and `high = s' + e` with `e = Q eps + FLUSHED` enclose the score that
//!    the exact kernel computes.
//! 5. The bins have a power of two as width, so the bin of `low` is exact, except where `low` over
//!    the width is flushed: then the edge is above `low` by less than `1.3e-21`, and [`TINY`] in
//!    `eps` is more than that. If at least `topk` positions have their `low` in bin `b` or above,
//!    their scores are at least `T`, the lower edge of `b`. Without such a bin `T` is minus
//!    infinity: nothing is below it, also not an end that overflowed.
//! 6. A position with `high < T` has a score below all of those: it is not among the best
//!    `topk`, whatever the rule for equal scores. Every other position is scored exactly.
//!
//! Nothing here is a probability or a measurement.

/// Codes of a copy.
pub const DIM: usize = 128;
/// Rounding of both scores, relative to `Q |k|`.
pub const SUMS: f32 = 2.3e-5;
/// More than sums of 128 squares and a root lose, relative.
pub const UP: f32 = 1.0001;
/// More than a square below the range of binary32 can take from a norm.
pub const TINY: f32 = 1e-17;
/// More than flushed products can take from a score.
pub const FLUSHED: f32 = 1e-28;
/// Head weights from here on switch the sieve off for a row.
pub const WEIGHT_MOST: f32 = 1e6;
/// Norm of a key from here on switches the sieve off: far above every key of a model.
pub const KEY_MOST: f32 = 1e9;
/// Bins of the lower ends.
pub const BINS: u32 = 2048;

/// The copy of a key.
#[derive(Debug, Clone, PartialEq)]
pub struct Coarse {
    /// 8-bit codes.
    pub codes: Vec<i8>,
    /// Value of a code of one.
    pub scale: f32,
    /// Bound of the error.
    pub eps: f32,
    /// The norm the bound was made with.
    pub norm: f32,
}

/// Makes the copy of a key.
pub fn pack(key: &[f32]) -> Coarse {
    let most = key.iter().fold(0f32, |m, v| m.max(v.abs()));
    let scale = most / 127.0;
    let scale = if scale > 1e-30 { scale } else { 1.0 };
    let inv = 1.0 / scale;
    let code = |v: &f32| (v * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
    let codes: Vec<i8> = key.iter().map(code).collect();
    let (mut lost, mut all) = (0f32, 0f32);
    for (v, c) in key.iter().zip(&codes) {
        let d = v - f32::from(*c) * scale;
        lost += d * d;
        all += v * v;
    }
    let norm = all.sqrt() * UP + TINY;
    Coarse {
        codes,
        scale,
        eps: (lost.sqrt() * UP + TINY + SUMS * norm) * UP,
        norm,
    }
}

/// What a row needs for the bounds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Range {
    /// `Q`.
    pub q: f32,
    /// Width of a bin, a power of two.
    pub step: f32,
    /// The bin that begins at zero.
    pub zero: i32,
    /// Whether the numbers allow a bound at all.
    pub valid: bool,
}

/// The range of a row; `largest` is the largest norm of a key and need not be right: scores
/// outside of the range end in the first or in the last bin.
pub fn range(q: &[f32], w: &[f32], largest: f32) -> Range {
    let (mut sum, mut pos, mut neg) = (0f32, 0f32, 0f32);
    let mut fine = true;
    for (q, w) in q.chunks(DIM).zip(w) {
        let n = q.iter().fold(0f32, |s, v| s + v * v).sqrt() * UP + TINY;
        sum += w.abs() * n;
        pos += w.max(0.0) * n;
        neg += (-w).max(0.0) * n;
        fine &= w.abs() < WEIGHT_MOST;
    }
    let all = (pos + neg) * largest;
    let valid = fine && largest < KEY_MOST && all > 1e-20 && all < 1e20;
    let bits = (all * (1.0 / 2046.0)).to_bits();
    let step = f32::from_bits(((bits >> 23) + 1) << 23);
    let (step, zero) = if valid {
        (step, ((neg * largest / step).ceil() as i32).min(2047))
    } else {
        (1.0, 0)
    };
    Range {
        q: sum * UP,
        step,
        zero,
        valid,
    }
}

/// Lower and upper end of the score of a key.
pub fn ends(q: &[f32], w: &[f32], r: &Range, k: &Coarse) -> (f32, f32) {
    let mut s = 0f32;
    for (q, w) in q.chunks(DIM).zip(w) {
        let mut t = [0f32; 4];
        for (i, (a, c)) in q.iter().zip(&k.codes).enumerate() {
            t[i % 4] += a * f32::from(*c);
        }
        s += w * (((t[0] + t[1]) + (t[2] + t[3])) * k.scale).max(0.0);
    }
    let e = r.q * k.eps + FLUSHED;
    (s - e, s + e)
}

/// The threshold from the lower ends of all copied positions: positions whose upper end lies
/// below it are out. Minus infinity if nothing can be left out.
pub fn threshold(lows: impl IntoIterator<Item = f32>, r: &Range, topk: usize) -> f32 {
    let mut bins = vec![0usize; BINS as usize];
    for low in lows {
        let at = (low / r.step).clamp(-4096.0, 4096.0).floor() as i32 + r.zero;
        bins[at.clamp(0, BINS as i32 - 1) as usize] += 1;
    }
    let mut above = 0;
    for b in (1..bins.len()).rev() {
        above += bins[b];
        if above >= topk && r.valid {
            return (b as i32 - r.zero) as f32 * r.step - FLUSHED;
        }
    }
    f32::NEG_INFINITY
}

/// Whether each key has to be scored exactly.
pub fn stays(q: &[f32], w: &[f32], keys: &[Coarse], topk: usize) -> Vec<bool> {
    // By their bits, as the kernels do: a norm that is no number is the largest.
    let largest = keys.iter().map(|k| k.norm.to_bits()).max().unwrap_or(0);
    let largest = f32::from_bits(largest);
    let r = range(q, w, largest);
    let ends: Vec<(f32, f32)> = keys.iter().map(|k| ends(q, w, &r, k)).collect();
    let t = threshold(ends.iter().map(|e| e.0), &r, topk);
    // A position without numbers stays too.
    ends.iter()
        .map(|e| !matches!(e.1.partial_cmp(&t), Some(std::cmp::Ordering::Less)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attn::{score_ref, select_reference};

    struct Rng(u64);
    impl Rng {
        fn unit(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((self.0 >> 40) as f32) / (1u32 << 24) as f32
        }
        fn wide(&mut self) -> f32 {
            (0..4).map(|_| self.unit() - 0.5).sum()
        }
    }

    /// Keys around some centres, like those of a text, and a query near one of them.
    fn case(seed: u64, n: usize) -> (Vec<f32>, Vec<f32>, Vec<Vec<f32>>) {
        let mut r = Rng(seed);
        let centres: Vec<Vec<f32>> = (0..9)
            .map(|_| (0..DIM).map(|_| r.wide()).collect())
            .collect();
        let keys = (0..n)
            .map(|i| {
                let c = &centres[(i * 7) % 9];
                c.iter().map(|v| v + 0.6 * r.wide()).collect()
            })
            .collect();
        let q = (0..4 * DIM)
            .map(|i| centres[i / DIM][i % DIM] * 2.0 + r.wide())
            .collect();
        let w = (0..4)
            .map(|h| {
                if h == 3 && seed.is_multiple_of(2) {
                    -0.4
                } else {
                    0.2 + r.unit()
                }
            })
            .collect();
        (q, w, keys)
    }

    #[test]
    fn the_choice_is_that_of_all_scores() {
        for seed in 0..12u64 {
            let (q, w, mut keys) = case(seed, 1500);
            if seed % 3 == 0 {
                // Many equal keys: ties at the threshold.
                for i in 0..700 {
                    keys[i * 2 + 1] = keys[11].clone();
                }
            }
            if seed % 4 == 1 {
                keys[5] = vec![0.0; DIM];
                keys[6] = vec![1e-30; DIM];
                keys[7].iter_mut().for_each(|v| *v *= 40.0);
            }
            let copies: Vec<Coarse> = keys.iter().map(|k| pack(k)).collect();
            let scores: Vec<f32> = keys.iter().map(|k| score_ref(&q, &w, k)).collect();
            for topk in [1usize, 64, 700] {
                let stays = stays(&q, &w, &copies, topk);
                let sieved: Vec<f32> = scores
                    .iter()
                    .zip(&stays)
                    .map(|(s, on)| if *on { *s } else { f32::MIN })
                    .collect();
                assert_eq!(
                    select_reference(&sieved, topk),
                    select_reference(&scores, topk)
                );
                assert!(stays.iter().filter(|s| **s).count() >= topk);
                if topk == 64 && seed % 3 != 0 {
                    assert!(
                        stays.iter().filter(|s| **s).count() < 700,
                        "{seed} sieves nothing"
                    );
                }
            }
        }
    }

    /// The next number up or down: the worst Vulkan allows for a step.
    fn worst(exact: f64, up: bool) -> f32 {
        let near = exact as f32;
        match (f64::from(near).total_cmp(&exact), up) {
            (std::cmp::Ordering::Less, true) => near.next_up(),
            (std::cmp::Ordering::Greater, false) => near.next_down(),
            _ => near,
        }
    }

    fn score_worst(q: &[f32], w: &[f32], key: &[f64], scale: f64, up: bool, chain: bool) -> f64 {
        let mut s = 0f32;
        for (q, w) in q.chunks(DIM).zip(w) {
            let lanes = if chain { 1 } else { 4 };
            let mut t = vec![0f32; lanes];
            for (i, (a, k)) in q.iter().zip(key).enumerate() {
                let p = worst(f64::from(*a) * k, up);
                t[i % lanes] = worst(f64::from(t[i % lanes]) + f64::from(p), up);
            }
            let d = t
                .iter()
                .skip(1)
                .fold(t[0], |a, b| worst(f64::from(a) + f64::from(*b), up));
            let d = worst(f64::from(d) * scale, up).max(0.0);
            let p = worst(f64::from(*w) * f64::from(d), up);
            s = worst(f64::from(s) + f64::from(p), up);
        }
        f64::from(s)
    }

    #[test]
    fn the_ends_enclose_scores_with_the_worst_rounding() {
        let mut most = 0f64;
        for seed in 0..40u64 {
            let (mut q, w, mut keys) = case(seed, 12);
            if seed % 2 == 0 {
                // One sign: errors that add up.
                q.iter_mut().for_each(|v| *v = v.abs());
                keys.iter_mut().flatten().for_each(|v| *v = v.abs());
            }
            if seed % 4 == 2 {
                // Keys that are codes already: nothing but rounding is left of the bound.
                for k in &mut keys {
                    k.iter_mut()
                        .for_each(|v| *v = (*v * 40.0).round().min(127.0) / 64.0);
                    k[0] = 127.0 / 64.0;
                }
            }
            for key in &keys {
                let c = pack(key);
                let r = range(&q, &w, c.norm);
                let codes: Vec<f64> = c.codes.iter().map(|c| f64::from(*c)).collect();
                let exact: Vec<f64> = key.iter().map(|v| f64::from(*v)).collect();
                for (up, chain) in [(true, true), (false, true), (true, false), (false, false)] {
                    let coarse = score_worst(&q, &w, &codes, f64::from(c.scale), up, chain);
                    let score = score_worst(&q, &w, &exact, 1.0, !up, false);
                    let e = r.q * c.eps + FLUSHED;
                    let end = if up {
                        worst(coarse - f64::from(e), true)
                    } else {
                        worst(coarse + f64::from(e), false)
                    };
                    let inside = if up {
                        f64::from(end) <= score
                    } else {
                        f64::from(end) >= score
                    };
                    assert!(inside, "{seed}: {end} against {score}");
                    most = most.max((coarse - score).abs() / f64::from(e));
                }
            }
        }
        println!("largest share of the bound {most:.3}");
        assert!(most > 0.1);
    }

    /// The query points where the copy is wrong: Cauchy-Schwarz becomes an equation, and nearly
    /// all of the bound is needed.
    #[test]
    fn the_bound_is_nearly_reached_and_holds() {
        let mut r = Rng(77);
        let (mut most, mut cases) = (0f64, 0);
        while cases < 24 {
            let mut key: Vec<f32> = (0..DIM).map(|_| 2.0 * r.unit() - 1.0).collect();
            key[3] = 1.0;
            let c = pack(&key);
            let back = |(v, code): (&f32, &i8)| v - f32::from(*code) * c.scale;
            let rest: Vec<f32> = key.iter().zip(&c.codes).map(back).collect();
            let peak = rest.iter().fold(0f32, |m, v| m.max(v.abs()));
            let one: Vec<f32> = rest.iter().map(|v| v / peak).collect();
            let towards: f32 = one
                .iter()
                .zip(&c.codes)
                .map(|(q, c)| q * f32::from(*c))
                .sum();
            if towards <= 0.0 {
                // The other product would be cut off at zero.
                continue;
            }
            cases += 1;
            let (q, w) = (one.repeat(4), [1f32; 4]);
            let range = range(&q, &w, c.norm);
            let e = range.q * c.eps + FLUSHED;
            let codes: Vec<f64> = c.codes.iter().map(|c| f64::from(*c)).collect();
            let exact: Vec<f64> = key.iter().map(|v| f64::from(*v)).collect();
            for (up, chain) in [(true, true), (false, true), (true, false), (false, false)] {
                let coarse = score_worst(&q, &w, &codes, f64::from(c.scale), up, chain);
                let score = score_worst(&q, &w, &exact, 1.0, !up, false);
                let (low, high) = (
                    worst(coarse - f64::from(e), true),
                    worst(coarse + f64::from(e), false),
                );
                assert!(f64::from(low) <= score && f64::from(high) >= score);
                most = most.max((coarse - score).abs() / f64::from(e));
            }
        }
        println!("largest share of the bound {most:.4}");
        assert!(most > 0.99, "{most}");
    }

    fn compare(name: &str, q: &[f32], w: &[f32], keys: &[Vec<f32>], topk: usize) -> usize {
        let copies: Vec<Coarse> = keys.iter().map(|k| pack(k)).collect();
        let scores: Vec<f32> = keys.iter().map(|k| score_ref(q, w, k)).collect();
        let stays = stays(q, w, &copies, topk);
        let sieved = scores.iter().zip(&stays);
        let sieved: Vec<f32> = sieved
            .map(|(s, on)| if *on { *s } else { -3.4e38 })
            .collect();
        let count = stays.iter().filter(|s| **s).count();
        assert!(count >= topk, "{name}: only {count} left");
        assert_eq!(
            select_reference(&sieved, topk),
            select_reference(&scores, topk),
            "{name}"
        );
        count
    }

    /// Inputs made to break it: ties and neighbours at the last place, cancelling heads, keys of
    /// very different length, overflow, and what is no number.
    #[test]
    fn inputs_made_to_break_it() {
        const N: usize = 3000;
        const K: usize = 1024;
        let mut r = Rng(5);
        let mut wide = |n: usize| -> Vec<f32> { (0..n).map(|_| 2.0 * r.wide()).collect() };
        let keys: Vec<Vec<f32>> = (0..N).map(|_| wide(DIM)).collect();
        let q = wide(4 * DIM);
        let w = [0.09f32, 0.02, 0.11, 0.05];
        let with = |f: &dyn Fn(usize, &mut Vec<f32>)| -> Vec<Vec<f32>> {
            let mut out = keys.clone();
            out.iter_mut().enumerate().for_each(|(i, k)| f(i, k));
            out
        };
        let close = with(&|i, k| {
            *k = keys[0].clone();
            k[7] = f32::from_bits(k[7].to_bits() + (i * 5 % 7) as u32);
        });
        compare("a few last places apart", &q, &w, &close, K);
        let ties = with(&|i, k| {
            if (500..2000).contains(&i) {
                *k = keys[500].clone();
            }
        });
        compare("1500 equal keys", &q, &w, &ties, K);
        let towards: Vec<f32> = keys[500].iter().map(|v| v / 3.0).collect();
        compare("they are the best", &towards.repeat(4), &w, &ties, K);
        let up = with(&|_, k| k.iter_mut().for_each(|v| *v = v.abs()));
        let down: Vec<f32> = q.iter().map(|v| -v.abs()).collect();
        compare("all scores zero", &down, &w, &up, K);
        compare("negative weights", &q, &w.map(|w| -w), &keys, K);
        compare("one head", &q, &[0.09, 0.0, 0.0, 0.0], &keys, K);
        let same = q[..DIM].repeat(4);
        compare("heads cancel", &same, &[0.09, -0.09, 1e-7, 5e-8], &keys, K);
        let long = with(&|i, k| {
            if i < 200 {
                k.iter_mut().for_each(|v| *v *= 300.0);
            }
        });
        compare("200 long keys", &q, &w, &long, K);
        let ninth = with(&|i, k| {
            if i % 9 != 0 {
                k.iter_mut().for_each(|v| *v *= 0.3);
            }
        });
        for row in 0..5 {
            let q = wide(4 * DIM);
            compare(
                &format!("every ninth is long, row {row}"),
                &q,
                &w,
                &ninth,
                K,
            );
        }
        // Scores that overflow while the error of the copy does not.
        let huge = with(&|_, k| k.iter_mut().for_each(|v| *v = v.abs() * 1.2e15));
        let big: Vec<f32> = q.iter().map(|v| v.abs() * 1.2e15).collect();
        let heavy = [-1e6f32; 4];
        assert_eq!(compare("overflow", &big, &heavy, &huge, K), N);
        let some = with(&|i, k| {
            let by = if i < 1200 { 3.6e14 } else { 1.2e15 };
            k.iter_mut().for_each(|v| *v = v.abs() * by);
        });
        assert_eq!(compare("overflow of some", &big, &heavy, &some, K), N);
        let mut odd = q.clone();
        odd[300] = f32::NAN;
        assert_eq!(compare("a query without a number", &odd, &w, &keys, K), N);
        for v in [f32::NAN, f32::INFINITY] {
            let odd = with(&|i, k| {
                if i == 17 {
                    k[3] = v;
                }
            });
            assert_eq!(compare("a key without a number", &q, &w, &odd, K), N);
        }
        let far = with(&|_, k| k.iter_mut().for_each(|v| *v *= 1e10));
        assert_eq!(compare("keys beyond the limit", &q, &w, &far, K), N);
    }

    #[test]
    fn odd_numbers_switch_the_sieve_off() {
        let (q, mut w, keys) = case(1, 300);
        let copies: Vec<Coarse> = keys.iter().map(|k| pack(k)).collect();
        assert!(stays(&q, &w, &copies, 64).iter().any(|s| !s));
        assert!(stays(&q, &w, &copies, 301).iter().all(|s| *s));
        w[0] = 2e6;
        assert!(stays(&q, &w, &copies, 64).iter().all(|s| *s));
        assert!(
            stays(&vec![0.0; 512], &[1.0; 4], &copies, 64)
                .iter()
                .all(|s| *s)
        );
    }

    #[test]
    fn a_bound_too_small_is_noticed() {
        let mut wrong = 0;
        for seed in 0..12u64 {
            let (q, w, keys) = case(seed, 1500);
            let mut copies: Vec<Coarse> = keys.iter().map(|k| pack(k)).collect();
            // Codes far coarser than the bound says.
            for c in copies.iter_mut().flat_map(|c| &mut c.codes) {
                *c = *c / 48 * 48;
            }
            let scores: Vec<f32> = keys.iter().map(|k| score_ref(&q, &w, k)).collect();
            let stays = stays(&q, &w, &copies, 64);
            let best = select_reference(&scores, 64);
            wrong += usize::from(best.iter().any(|p| !stays[*p as usize]));
        }
        assert!(wrong > 0);
    }
}
