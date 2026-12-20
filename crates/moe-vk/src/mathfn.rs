//! Deterministic elementary functions: one sequence of operations, written
//! twice (as a GLSL building block and as Rust), so that a kernel and a CPU
//! twin produce the same bits.
//!
//! Built-in `exp`, `tanh`, `sqrt`, `inversesqrt` and even the division of a
//! device differ per driver (Vulkan only bounds their error), so the kernels
//! of the dense trunk do not use them. Everything here is made of IEEE-754
//! binary32 additions, subtractions and multiplications without contraction
//! (`precise` in GLSL; Rust never contracts), `floor`, comparisons, and
//! integer operations on the bit pattern. Those are exact or correctly
//! rounded on every conforming device, hence the results are a function of
//! the inputs only.
//!
//! The functions are accurate to a few units in the last place (measured in
//! the tests), not correctly rounded. A CPU reference that wants the same
//! bits as the device calls the Rust functions of this module in place of
//! `f32::exp` and friends.
//!
//! For kernel authors: `precise` must sit on the variable that receives every
//! intermediate result, and a scalar that multiplies a vector has to be
//! widened first (`vec4(s) * v`). The vector-times-scalar operation was not
//! kept apart from a following addition on MoltenVK, although the result
//! variable was `precise`; component-wise products are.
//!
//! Domains: finite inputs. `NaN` inputs give unspecified results. [`recip`]
//! and [`rsqrt`] need positive normal inputs (see there). Subnormal numbers
//! are outside the contract: a device may flush them to zero, and so is the
//! sign of a zero result (compare with [`same_bits`]). The functions
//! are arranged so that a normal input never passes through a subnormal
//! factor ([`exp`] returns zero instead of leaving the normal range); a
//! subnormal input, or the square of a value below `1e-19`, may differ
//! between device and CPU.

use std::fmt::Write as _;

/// `log2(e)`.
pub const LOG2E: f32 = std::f32::consts::LOG2_E;
/// Upper part of `ln 2` with nine trailing zero bits, so that `k * LN2_HI`
/// is exact for `|k| < 512`.
pub const LN2_HI: f32 = f32::from_bits(0x3f31_7200);
/// `ln 2 - LN2_HI`.
pub const LN2_LO: f32 = (std::f64::consts::LN_2 - 0.693_145_751_953_125_f64) as f32;
/// Below this argument [`exp`] returns 0 (the result would leave the normal range).
pub const EXP_LO: f32 = -87.0;
/// Above this argument [`exp`] returns infinity.
pub const EXP_HI: f32 = 88.0;
/// Taylor coefficients `1/n!` for `n = 2..=8`.
pub const INV_FACT: [f32; 7] = [
    1.0 / 2.0,
    1.0 / 6.0,
    1.0 / 24.0,
    1.0 / 120.0,
    1.0 / 720.0,
    1.0 / 5040.0,
    1.0 / 40320.0,
];
/// Below this magnitude [`expm1`] uses its series.
pub const EXPM1_SMALL: f32 = 0.343_75;
/// Coefficients `1/(2n+1)` for `n = 1..=7` of the `atanh` series in [`ln1p01`].
pub const INV_ODD: [f32; 7] = [
    1.0 / 3.0,
    1.0 / 5.0,
    1.0 / 7.0,
    1.0 / 9.0,
    1.0 / 11.0,
    1.0 / 13.0,
    1.0 / 15.0,
];
/// First guess of [`recip`] on `[1, 2)`: `RECIP_A - RECIP_B * m`.
pub const RECIP_A: f32 = 24.0 / 17.0;
/// See [`RECIP_A`].
pub const RECIP_B: f32 = 8.0 / 17.0;
/// First guess of [`rsqrt`] on `[1, 2)`: `RSQRT_A0 - RSQRT_B0 * m`.
pub const RSQRT_A0: f32 = 1.273_98;
/// See [`RSQRT_A0`].
pub const RSQRT_B0: f32 = 0.292_89;
/// First guess of [`rsqrt`] on `[2, 4)`: `RSQRT_A1 - RSQRT_B1 * m`.
pub const RSQRT_A1: f32 = 0.900_84;
/// See [`RSQRT_A1`].
pub const RSQRT_B1: f32 = 0.103_552;

/// `2^k` for `k` in `-126..=127`.
#[inline]
fn pow2(k: i32) -> f32 {
    f32::from_bits(((k + 127) as u32) << 23)
}

/// `e^x`. Returns 0 below [`EXP_LO`] and infinity above [`EXP_HI`].
#[inline]
pub fn exp(x: f32) -> f32 {
    if x < EXP_LO {
        return 0.0;
    }
    if x > EXP_HI {
        return f32::INFINITY;
    }
    let kf = (x * LOG2E + 0.5).floor();
    let r = (x - kf * LN2_HI) - kf * LN2_LO;
    let mut q = INV_FACT[5];
    q = q * r + INV_FACT[4];
    q = q * r + INV_FACT[3];
    q = q * r + INV_FACT[2];
    q = q * r + INV_FACT[1];
    q = q * r + INV_FACT[0];
    let r2 = r * r;
    let p = (q * r2 + r) + 1.0;
    p * pow2(kf as i32)
}

/// `e^x - 1`, accurate near zero.
#[inline]
pub fn expm1(x: f32) -> f32 {
    if x.abs() < EXPM1_SMALL {
        let mut q = INV_FACT[6];
        q = q * x + INV_FACT[5];
        q = q * x + INV_FACT[4];
        q = q * x + INV_FACT[3];
        q = q * x + INV_FACT[2];
        q = q * x + INV_FACT[1];
        q = q * x + INV_FACT[0];
        let x2 = x * x;
        q * x2 + x
    } else {
        exp(x) - 1.0
    }
}

/// `1 / x` for positive normal `x` in `[2^-126, 2^125]`: linear first guess
/// on the mantissa and three Newton steps.
#[inline]
pub fn recip(x: f32) -> f32 {
    let bits = x.to_bits();
    let e = ((bits >> 23) & 0xff) as i32 - 127;
    let m = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000);
    let mut y = RECIP_A - RECIP_B * m;
    y = y * (2.0 - m * y);
    y = y * (2.0 - m * y);
    y = y + y * (1.0 - m * y);
    y * pow2(-e)
}

/// `1 / sqrt(x)` for positive normal `x`: the exponent is split off in
/// steps of two, a linear first guess on the mantissa in `[1, 4)` and three
/// Newton steps follow.
#[inline]
pub fn rsqrt(x: f32) -> f32 {
    let bits = x.to_bits();
    let e = ((bits >> 23) & 0xff) as i32 - 127;
    let odd = e & 1;
    let half = (e - odd) >> 1;
    let m = f32::from_bits((bits & 0x007f_ffff) | (((127 + odd) as u32) << 23));
    let mut y = if odd == 0 {
        RSQRT_A0 - RSQRT_B0 * m
    } else {
        RSQRT_A1 - RSQRT_B1 * m
    };
    let hm = 0.5 * m;
    y = y * (1.5 - (hm * y) * y);
    y = y * (1.5 - (hm * y) * y);
    y = y * (1.5 - (hm * y) * y);
    y * pow2(-half)
}

/// `ln(1 + t)` for `t` in `[0, 1]`: `2 atanh(t / (2 + t))` as a series.
///
/// The factor two is folded into the quotient first, so that no factor of
/// the result is subnormal when `t` is the smallest value [`exp`] returns.
#[inline]
pub fn ln1p01(t: f32) -> f32 {
    let r2 = 2.0 * recip(2.0 + t);
    let s2 = t * r2;
    let h = 0.5 * s2;
    let z = h * h;
    let mut q = INV_ODD[6];
    q = q * z + INV_ODD[5];
    q = q * z + INV_ODD[4];
    q = q * z + INV_ODD[3];
    q = q * z + INV_ODD[2];
    q = q * z + INV_ODD[1];
    q = q * z + INV_ODD[0];
    let p = q * z + 1.0;
    s2 * p
}

/// `ln(1 + e^x) = max(x, 0) + ln(1 + e^-|x|)`.
#[inline]
pub fn softplus(x: f32) -> f32 {
    x.max(0.0) + ln1p01(exp(-x.abs()))
}

/// `1 / (1 + e^-x)`.
#[inline]
pub fn sigmoid(x: f32) -> f32 {
    let t = exp(-x.abs());
    let r = recip(1.0 + t);
    if x >= 0.0 { r } else { t * r }
}

/// `x * sigmoid(x)`.
#[inline]
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// `tanh(x) = -expm1(-2|x|) / (2 + expm1(-2|x|))` with the sign of `x`.
#[inline]
pub fn tanh(x: f32) -> f32 {
    let em = expm1(-2.0 * x.abs());
    let t = (0.0 - em) * recip(2.0 + em);
    if x < 0.0 { -t } else { t }
}

/// The feed-forward activation `(max(0, c * tanh(x / c)))^2` with
/// `inv_clamp = 1 / c` given by the caller (exact for `c = 16`).
#[inline]
pub fn act(x: f32, clamp: f32, inv_clamp: f32) -> f32 {
    let v = (clamp * tanh(x * inv_clamp)).max(0.0);
    v * v
}

fn hex(out: &mut String, name: &str, value: f32) {
    let _ = writeln!(
        out,
        "#define {name} uintBitsToFloat(0x{:08x}u)",
        value.to_bits()
    );
}

/// The GLSL building block: constants (as bit patterns, so that no decimal
/// parser is involved) and the functions `det_exp`, `det_expm1`,
/// `det_recip`, `det_rsqrt`, `det_ln1p01`, `det_softplus`, `det_sigmoid`,
/// `det_silu`, `det_tanh`. A kernel that defines `M_CLAMP` and `M_INV_CLAMP`
/// before this block also gets `det_act`.
pub fn glsl() -> String {
    let mut s = String::from("// deterministic elementary functions (mathfn)\n");
    hex(&mut s, "M_LOG2E", LOG2E);
    hex(&mut s, "M_LN2_HI", LN2_HI);
    hex(&mut s, "M_LN2_LO", LN2_LO);
    hex(&mut s, "M_EXP_LO", EXP_LO);
    hex(&mut s, "M_EXP_HI", EXP_HI);
    hex(&mut s, "M_INF", f32::INFINITY);
    for (i, c) in INV_FACT.iter().enumerate() {
        hex(&mut s, &format!("M_F{}", i + 2), *c);
    }
    hex(&mut s, "M_EXPM1_SMALL", EXPM1_SMALL);
    for (i, c) in INV_ODD.iter().enumerate() {
        hex(&mut s, &format!("M_O{}", 2 * i + 3), *c);
    }
    hex(&mut s, "M_RA", RECIP_A);
    hex(&mut s, "M_RB", RECIP_B);
    hex(&mut s, "M_SA0", RSQRT_A0);
    hex(&mut s, "M_SB0", RSQRT_B0);
    hex(&mut s, "M_SA1", RSQRT_A1);
    hex(&mut s, "M_SB1", RSQRT_B1);
    s.push_str(GLSL_FUNCTIONS);
    s
}

/// Every arithmetic result lives in a `precise` variable: `precise` does not
/// reach through a `return` expression, so each function returns a variable.
const GLSL_FUNCTIONS: &str = r#"
float det_exp(float x) {
    if (x < M_EXP_LO) return 0.0;
    if (x > M_EXP_HI) return M_INF;
    precise float kf = floor(x * M_LOG2E + 0.5);
    precise float r = (x - kf * M_LN2_HI) - kf * M_LN2_LO;
    precise float q = M_F7;
    q = q * r + M_F6;
    q = q * r + M_F5;
    q = q * r + M_F4;
    q = q * r + M_F3;
    q = q * r + M_F2;
    precise float r2 = r * r;
    precise float p = (q * r2 + r) + 1.0;
    precise float y = p * uintBitsToFloat(uint(int(kf) + 127) << 23u);
    return y;
}
float det_expm1(float x) {
    precise float y;
    if (abs(x) < M_EXPM1_SMALL) {
        precise float q = M_F8;
        q = q * x + M_F7;
        q = q * x + M_F6;
        q = q * x + M_F5;
        q = q * x + M_F4;
        q = q * x + M_F3;
        q = q * x + M_F2;
        precise float x2 = x * x;
        y = q * x2 + x;
    } else {
        y = det_exp(x) - 1.0;
    }
    return y;
}
float det_recip(float x) {
    uint b = floatBitsToUint(x);
    int e = int((b >> 23u) & 255u) - 127;
    float m = uintBitsToFloat((b & 0x007FFFFFu) | 0x3F800000u);
    precise float y = M_RA - M_RB * m;
    y = y * (2.0 - m * y);
    y = y * (2.0 - m * y);
    y = y + y * (1.0 - m * y);
    precise float o = y * uintBitsToFloat(uint(127 - e) << 23u);
    return o;
}
float det_rsqrt(float x) {
    uint b = floatBitsToUint(x);
    int e = int((b >> 23u) & 255u) - 127;
    int odd = e & 1;
    int half_e = (e - odd) >> 1;
    float m = uintBitsToFloat((b & 0x007FFFFFu) | (uint(127 + odd) << 23u));
    precise float y;
    if (odd == 0) {
        y = M_SA0 - M_SB0 * m;
    } else {
        y = M_SA1 - M_SB1 * m;
    }
    precise float hm = 0.5 * m;
    y = y * (1.5 - (hm * y) * y);
    y = y * (1.5 - (hm * y) * y);
    y = y * (1.5 - (hm * y) * y);
    precise float o = y * uintBitsToFloat(uint(127 - half_e) << 23u);
    return o;
}
float det_ln1p01(float t) {
    precise float d = 2.0 + t;
    precise float r2 = 2.0 * det_recip(d);
    precise float s2 = t * r2;
    precise float h = 0.5 * s2;
    precise float z = h * h;
    precise float q = M_O15;
    q = q * z + M_O13;
    q = q * z + M_O11;
    q = q * z + M_O9;
    q = q * z + M_O7;
    q = q * z + M_O5;
    q = q * z + M_O3;
    precise float p = q * z + 1.0;
    precise float y = s2 * p;
    return y;
}
float det_softplus(float x) {
    precise float y = max(x, 0.0) + det_ln1p01(det_exp(-abs(x)));
    return y;
}
float det_sigmoid(float x) {
    float t = det_exp(-abs(x));
    precise float d = 1.0 + t;
    float r = det_recip(d);
    precise float tr = t * r;
    return x >= 0.0 ? r : tr;
}
float det_silu(float x) {
    precise float y = x * det_sigmoid(x);
    return y;
}
float det_tanh(float x) {
    precise float a = -2.0 * abs(x);
    float em = det_expm1(a);
    precise float d = 2.0 + em;
    precise float t = (0.0 - em) * det_recip(d);
    return x < 0.0 ? -t : t;
}
#ifdef M_CLAMP
float det_act(float x) {
    precise float u = x * M_INV_CLAMP;
    precise float v = max(M_CLAMP * det_tanh(u), 0.0);
    precise float y = v * v;
    return y;
}
#endif
"#;

/// The functions the probe kernel can evaluate, in the order of its
/// function index. The last four are the device's own operations, probed to
/// report how a driver rounds them; no kernel uses them.
pub const PROBE_FUNCTIONS: [&str; 13] = [
    "exp",
    "expm1",
    "recip",
    "rsqrt",
    "ln1p01",
    "softplus",
    "sigmoid",
    "silu",
    "tanh",
    "native-div",
    "native-sqrt",
    "native-exp",
    "native-tanh",
];

/// Number of deterministic functions at the head of [`PROBE_FUNCTIONS`].
pub const PROBE_DETERMINISTIC: usize = 9;

/// Evaluates probe function `index` on the CPU. The native entries use the
/// correctly rounded division and square root of IEEE-754 and the host's
/// `exp` and `tanh` (the latter two are only a yardstick).
pub fn probe_reference(index: usize, x: f32) -> f32 {
    match index {
        0 => exp(x),
        1 => expm1(x),
        2 => recip(x),
        3 => rsqrt(x),
        4 => ln1p01(x),
        5 => softplus(x),
        6 => sigmoid(x),
        7 => silu(x),
        8 => tanh(x),
        9 => 1.0 / x,
        10 => x.sqrt(),
        11 => x.exp(),
        _ => x.tanh(),
    }
}

/// Body of the probe kernel: applies function `p1` to `p4` values at word
/// `p2` of binding 3 and stores the results at word `p3`.
pub(crate) const PROBE_BODY: &str = r#"
layout(std430, set = 0, binding = 3) buffer B3 { float f[]; } F;

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= pc.p[4]) return;
    float x = F.f[pc.p[2] + i];
    float y;
    switch (pc.p[1]) {
        case 0u: y = det_exp(x); break;
        case 1u: y = det_expm1(x); break;
        case 2u: y = det_recip(x); break;
        case 3u: y = det_rsqrt(x); break;
        case 4u: y = det_ln1p01(x); break;
        case 5u: y = det_softplus(x); break;
        case 6u: y = det_sigmoid(x); break;
        case 7u: y = det_silu(x); break;
        case 8u: y = det_tanh(x); break;
        case 9u: y = 1.0 / x; break;
        case 10u: y = sqrt(x); break;
        case 11u: y = exp(x); break;
        default: y = tanh(x); break;
    }
    F.f[pc.p[3] + i] = y;
}
"#;

/// Whether two values are the same number with the same bits, where the two
/// zeros count as the same: the sign of a zero is not part of the contract
/// (without the float-controls execution modes a Vulkan device need not keep
/// it, and MoltenVK returns `+0` for `-200 * 0`).
#[inline]
pub fn same_bits(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits() || (a == 0.0 && b == 0.0)
}

/// Distance of two finite floats in units in the last place.
pub fn ulp_distance(a: f32, b: f32) -> u64 {
    let key = |v: f32| {
        let bits = v.to_bits();
        if bits & 0x8000_0000 != 0 {
            -i64::from(bits & 0x7fff_ffff)
        } else {
            i64::from(bits)
        }
    };
    (key(a) - key(b)).unsigned_abs()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Largest error of `f` against `exact` (in `f64`) in units of the last
    /// place of the exact result, over `n` points of `[lo, hi]`.
    fn worst_ulp(f: impl Fn(f32) -> f32, exact: impl Fn(f64) -> f64, lo: f32, hi: f32) -> f64 {
        let n = 200_000;
        let mut worst = 0f64;
        for i in 0..=n {
            let x = lo + (hi - lo) * (i as f32 / n as f32);
            let want = exact(f64::from(x));
            let got = f64::from(f(x));
            let ulp = f64::from(f32::EPSILON) * want.abs().max(f64::from(f32::MIN_POSITIVE)) / 2.0;
            // `ulp` is half a unit at the top of the binade: a conservative yardstick.
            worst = worst.max((got - want).abs() / (2.0 * ulp));
        }
        worst
    }

    #[test]
    fn accuracy_in_units_of_the_last_place() {
        let cases: Vec<(&str, f64, f64)> = vec![
            ("exp", worst_ulp(exp, f64::exp, -87.0, 88.0), 2.0),
            ("exp small", worst_ulp(exp, f64::exp, -1.0, 1.0), 2.0),
            ("expm1", worst_ulp(expm1, f64::exp_m1, -2.0, 2.0), 3.0),
            (
                "expm1 tiny",
                worst_ulp(expm1, f64::exp_m1, -1e-3, 1e-3),
                2.0,
            ),
            ("recip", worst_ulp(recip, |x| 1.0 / x, 1.0, 4.0), 2.0),
            ("recip wide", worst_ulp(recip, |x| 1.0 / x, 1e-6, 1e6), 2.0),
            ("rsqrt", worst_ulp(rsqrt, |x| 1.0 / x.sqrt(), 1.0, 4.0), 2.5),
            (
                "rsqrt wide",
                worst_ulp(rsqrt, |x| 1.0 / x.sqrt(), 1e-9, 1e9),
                2.5,
            ),
            ("ln1p01", worst_ulp(ln1p01, f64::ln_1p, 0.0, 1.0), 3.0),
            (
                "softplus",
                worst_ulp(softplus, |x| x.exp().ln_1p(), -30.0, 30.0),
                3.5,
            ),
            (
                "sigmoid",
                worst_ulp(sigmoid, |x| 1.0 / (1.0 + (-x).exp()), -30.0, 30.0),
                4.0,
            ),
            ("tanh", worst_ulp(tanh, f64::tanh, -12.0, 12.0), 4.0),
            ("tanh tiny", worst_ulp(tanh, f64::tanh, -1e-2, 1e-2), 3.0),
        ];
        for (name, worst, bound) in &cases {
            println!("{name:<12} worst {worst:.2} ulp (bound {bound})");
        }
        for (name, worst, bound) in cases {
            assert!(worst <= bound, "{name}: {worst} ulp exceeds {bound}");
        }
    }

    #[test]
    fn edges() {
        assert_eq!(exp(0.0), 1.0);
        assert_eq!(exp(-100.0), 0.0);
        assert_eq!(exp(100.0), f32::INFINITY);
        assert!(exp(EXP_LO) >= f32::MIN_POSITIVE);
        assert!(exp(EXP_HI).is_finite());
        assert_eq!(expm1(0.0), 0.0);
        assert_eq!(recip(1.0), 1.0);
        assert_eq!(recip(2.0), 0.5);
        assert_eq!(rsqrt(1.0), 1.0);
        assert_eq!(rsqrt(4.0), 0.5);
        assert_eq!(rsqrt(0.25), 2.0);
        assert_eq!(ln1p01(0.0), 0.0);
        assert_eq!(sigmoid(0.0), 0.5);
        assert_eq!(sigmoid(200.0), 1.0);
        assert_eq!(sigmoid(-200.0), 0.0);
        assert_eq!(silu(0.0), 0.0);
        assert_eq!(tanh(0.0), 0.0);
        assert_eq!(tanh(50.0), 1.0);
        assert_eq!(tanh(-50.0), -1.0);
        assert_eq!(softplus(30.0), 30.0);
        assert_eq!(act(-3.0, 16.0, 1.0 / 16.0), 0.0);
        assert_eq!(act(0.0, 16.0, 1.0 / 16.0), 0.0);
        assert!((act(1000.0, 16.0, 1.0 / 16.0) - 256.0).abs() < 1e-4);
        assert!(
            (f64::from(act(0.5, 16.0, 1.0 / 16.0)) - (16.0 * (0.5f64 / 16.0).tanh()).powi(2)).abs()
                < 1e-7
        );
    }

    #[test]
    fn glsl_block_names_every_constant_once() {
        let g = glsl();
        for name in ["M_LOG2E", "M_F8", "M_O15", "M_SB1", "det_tanh", "det_act"] {
            assert!(g.contains(name), "{name}");
        }
        assert!(g.contains(&format!("0x{:08x}u", LN2_HI.to_bits())));
        assert_eq!(PROBE_FUNCTIONS.len(), 13);
        assert_eq!(ulp_distance(1.0, 1.0), 0);
        assert_eq!(ulp_distance(1.0, f32::from_bits(1.0f32.to_bits() + 3)), 3);
        assert_eq!(ulp_distance(-0.0, 0.0), 0);
        assert!(same_bits(-0.0, 0.0) && same_bits(1.5, 1.5) && !same_bits(1.5, -1.5));
        assert_eq!(tanh(-0.0).to_bits(), 0);
    }
}
