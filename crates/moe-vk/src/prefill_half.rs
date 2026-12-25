//! Halves between the kernels of the prompt path (`prefill.half_gdp`, `prefill.half_streams`).
//!
//! What one kernel stores for the next one to read is FP32 unless a matrix instruction reads it.
//! The two largest of these regions limit their kernels by the bytes they move. Here they hold
//! FP16: a value is rounded once, when it is stored ([`ROUND`]: nearest, ties to even, subnormal
//! halves kept), and everything between a load and the next store is computed in FP32 as before.
//!
//! * `half_gdp`: the input projections of a GDP layer and what its preparation writes over
//!   them. Decay and beta stay FP32: a decay next to one would become one, and the state would
//!   forget nothing.
//! * `half_streams`: the residual streams, and the outputs of the sublayers added to
//!   them.
//! * `half_experts`: the outputs of the routed experts, one row per expert a token chose, until
//!   they are weighted and added.
//!
//! The kernels are those of the FP32 path with other loads and stores, rewritten in their source,
//! so that the sources without the switches stay as they are.
use crate::device::{Gpu, PipelineId};
use crate::error::{Error, Result};
use crate::kernels::Kernels;
use moe_twin::trunk::GdpShape;

/// `x16`: the FP16 number stored for an FP32 value, as bits. Works on the bits, so no driver rounds
/// in its own way.
pub(crate) use super::f16::direct_x::ROUND;

/// Marks the kernels of this module.
pub const MARK: &str = "/half";

const STORAGE: &str = "#version 450\n#extension GL_EXT_shader_16bit_storage : require";

fn swap(s: &str, from: &str, to: &str, count: usize) -> Result<String> {
    if s.matches(from).count() != count {
        return Err(Error::Plan(format!("half storage: `{from}` not found")));
    }
    Ok(s.replace(from, to))
}

/// Every place of `from` in the list, once each.
fn swaps(mut s: String, list: &[(&str, &str)]) -> Result<String> {
    for (from, to) in list {
        s = swap(&s, from, to, 1)?;
    }
    Ok(s)
}

/// Rows of the projections of a GDP layer that are stored as halves: queries, keys, values, gate.
pub fn gdp_halves(s: &GdpShape) -> u32 {
    s.channels() + s.gate_len()
}

/// Words per row of the projections: the halves, then decay and beta as FP32.
pub fn gdp_words(s: &GdpShape) -> u32 {
    gdp_halves(s) / 2 + s.heads * (1 + s.steps)
}

/// The tail of a product that stores its first `rows` outputs as halves, two to a word, and the
/// others as FP32 behind them. Works on the source of a plain product.
pub fn product((id, src): (String, String), rows: u32) -> Result<(String, String)> {
    if !rows.is_multiple_of(16) {
        return Err(Error::Plan("half storage: whole fragments only".into()));
    }
    let new = id.replacen("/store", &format!("/store-half{rows}"), 1);
    if new == id {
        return Err(Error::Plan(format!(
            "half storage: {id} is no plain product"
        )));
    }
    let binding = "layout(std430, set = 0, binding = 3) buffer B3 { float f[]; } Y;";
    let s = swaps(
        src.replacen(&id, &new, 1),
        &[
            (
                binding,
                &format!(
                    "{binding}\nlayout(std430, set = 0, binding = 3) buffer B3h {{ uint u[]; }} YH;\n#define HALF_ROWS {rows}u\n{ROUND}"
                ),
            ),
            (
                "            if (tok + 16u <= nrows && row + 16u <= mrows) {\n                // Whole fragment",
                "            if (row >= HALF_ROWS && tok + 16u <= nrows && row + 16u <= mrows) {\n                // Whole fragment",
            ),
            (
                "pc.p[6] + (n0 + tok) * pc.p[7] + pc.p[8] + row, pc.p[7]",
                "pc.p[6] + (n0 + tok) * pc.p[7] + row - HALF_ROWS / 2u, pc.p[7]",
            ),
            (
                "                        Y.f[pc.p[6] + xrow_ * pc.p[7] + gr] = v;\n#elif",
                "                        uint at_ = pc.p[6] + xrow_ * pc.p[7];\n                        if (gr >= HALF_ROWS) Y.f[at_ + gr - HALF_ROWS / 2u] = v;\n                        else if ((gr & 1u) == 0u) YH.u[at_ + gr / 2u] = xpack(vec2(v, scr_s[slot + e_ + 1u]));\n#elif",
            ),
        ],
    )?;
    Ok((new, s))
}

/// Decay and beta lie behind the halves.
fn behind(s: String, shape: &GdpShape) -> Result<String> {
    let h = gdp_halves(shape);
    let name = |n: &str, at: u32| format!("#define {n} {at}\n");
    swaps(
        s,
        &[
            (&name("OFF_DECAY", h), &name("OFF_DECAY", h / 2)),
            (
                &name("OFF_BETA", h + shape.heads),
                &name("OFF_BETA", h / 2 + shape.heads),
            ),
        ],
    )
}

fn marked((id, s): (String, String), version: &str) -> Result<(String, String)> {
    let new = format!("{id}{MARK}");
    let s = swaps(s, &[("#version 450", version)])?;
    Ok((new.clone(), s.replacen(&id, &new, 1)))
}

/// The copy of the raw rows before every block: reads halves, the edges stay FP32.
pub fn edge(code: (String, String)) -> Result<(String, String)> {
    let (id, s) = marked(code, STORAGE)?;
    let binding = "layout(std430, set = 0, binding = 3) buffer B3 { float f[]; } F;";
    let s = swaps(
        s,
        &[
            (
                binding,
                &format!(
                    "{binding}\nlayout(std430, set = 0, binding = 3) readonly buffer B3h {{ float16_t h[]; }} H;"
                ),
            ),
            (
                "F.f[pc.p[1] + (r0 + j) * pc.p[2] + ch]",
                "float(H.h[2u * (pc.p[1] + (r0 + j) * pc.p[2]) + ch])",
            ),
        ],
    )?;
    Ok((id, s))
}

/// Convolution and preparation in place over halves.
pub fn fold(code: (String, String), shape: &GdpShape, batch: u32) -> Result<(String, String)> {
    let (id, s) = marked(code, STORAGE)?;
    let binding = "layout(std430, set = 0, binding = 3) buffer B3 { float f[]; } F;";
    let mut s = swap(
        &behind(s, shape)?,
        binding,
        &format!(
            "{binding}\nlayout(std430, set = 0, binding = 3) buffer B3h {{ float16_t h[]; }} H;\nlayout(std430, set = 0, binding = 3) buffer B3w {{ uint16_t w[]; }} HW;\n{ROUND}"
        ),
        1,
    )?;
    for q in 0..batch {
        for c in 0..11 {
            s = swap(
                &s,
                &format!("=F.f[y{q}+c{c}];"),
                &format!("=float(H.h[2u*y{q}+c{c}]);"),
                1,
            )?;
        }
        s = swap(
            &s,
            &format!("=F.f[y{q}+OFF_GATE+h*DV+lane];"),
            &format!("=float(H.h[2u*y{q}+OFF_GATE+h*DV+lane]);"),
            1,
        )?;
        // Two columns each of three keys and the query.
        for (from, n) in [("OFF_K+", 6), ("h*DK+", 2)] {
            s = swap(
                &s,
                &format!(" F.f[y{q}+{from}"),
                &format!(" HW.w[2u*y{q}+{from}"),
                n,
            )?;
        }
        for c in 8..11 {
            s = swap(
                &s,
                &format!("F.f[y{q}+c{c}]=v{c}_{q};"),
                &format!("HW.w[2u*y{q}+c{c}]=uint16_t(x16(v{c}_{q}));"),
                1,
            )?;
        }
        s = swap(
            &s,
            &format!("F.f[y{q}+OFF_GATE+h*DV+lane]=det_silu(g{q});"),
            &format!(
                "{{ precise float sg=det_silu(g{q}); HW.w[2u*y{q}+OFF_GATE+h*DV+lane]=uint16_t(x16(sg)); }}"
            ),
            1,
        )?;
    }
    s = swap(&s, "]=z; }", "]=uint16_t(x16(z)); }", 8 * batch as usize)?;
    Ok((id, s))
}

/// The state kernel with prepared inputs, the next row ahead: reads halves.
pub fn state(code: (String, String), shape: &GdpShape) -> Result<(String, String)> {
    let (id, s) = marked(code, STORAGE)?;
    let binding = "layout(std430, set = 0, binding = 5) readonly buffer B5 { float f[]; } R;";
    let mut s = swaps(
        behind(s, shape)?,
        &[
            (
                "readonly buffer B2 { vec4 x[]; } XV;",
                "readonly buffer B2 { f16vec4 x[]; } XV;",
            ),
            ("#define LDK(i) XV.x[i]", "#define LDK(i) vec4(XV.x[i])"),
            (
                binding,
                &format!(
                    "{binding}\nlayout(std430, set = 0, binding = 5) readonly buffer B5h {{ float16_t h[]; }} RH;"
                ),
            ),
            // The addresses of the row without a row ahead: nothing reads them.
            (
                "        uint qb = yb + h * DK;\n",
                "        uint qb = 2u * yb + h * DK;\n",
            ),
            (
                "        uint kb = yb + OFF_K + h * NJ * DK;\n",
                "        uint kb = 2u * yb + OFF_K + h * NJ * DK;\n",
            ),
        ],
    )?;
    // Row 0, the row ahead, and the names they get at the end of a pass.
    for p in ["a", "b"] {
        s = swap(
            &s,
            &format!("(({p}yb + "),
            &format!("((2u * {p}yb + "),
            1 + shape.steps as usize,
        )?;
        s = swap(
            &s,
            &format!("sg = R.f[{p}yb + OFF_GATE + h * DV + rr];"),
            &format!("sg = float(RH.h[2u * {p}yb + OFF_GATE + h * DV + rr]);"),
            1,
        )?;
        for j in 0..shape.steps {
            s = swap(
                &s,
                &format!("R.f[{p}yb + OFF_V + (h * NJ + {j}u) * DV + rr];"),
                &format!("float(RH.h[2u * {p}yb + OFF_V + (h * NJ + {j}u) * DV + rr]);"),
                1,
            )?;
        }
    }
    Ok((id, s))
}

/// Four values to two words and back. Reading a half is exact.
const FOUR: &str = r#"uvec2 pack4(vec4 y){return uvec2(xpack(y.xy),xpack(y.zw));}
vec4 wide4(uvec2 h){return vec4(unpackHalf2x16(h.x),unpackHalf2x16(h.y));}
"#;

/// How the update lies that a read adds to the streams first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Update {
    /// Halves in one part: a mixer.
    One,
    /// Halves in two parts, the routed and the shared experts.
    Two,
    /// FP32 in one part: a dense layer. Its outputs reach far beyond those of all others (17,695 in
    /// texts of 23,000 tokens, the others 979), too near to the largest FP16 number.
    Whole,
}

/// The packed read ([`super::f16::direct_x::source`] of the modes 0 to 4) with streams and updates
/// as halves. What it reads of the streams it wrote is what it stored. With an update in one part
/// mode 4 is a plain write before two reads.
pub fn read(mode: u32, update: Update) -> Result<(String, String)> {
    if mode > 4 || (mode == 1 && update == Update::Two) || (mode == 2 && update != Update::Two) {
        return Err(Error::Plan("half storage: no such read".into()));
    }
    let (mut id, mut s) = super::f16::direct_x::source(mode);
    if mode == 4 && update != Update::Two {
        let new = format!("{id}-alone");
        s = swaps(s.replacen(&id, &new, 1), &[("#if MODE!=1\n", "#if 0\n")])?;
        id = new;
    }
    let new = format!("{id}{MARK}");
    let work = "layout(std430,binding=3) buffer Work {vec4 f[];} F;";
    let s = swaps(
        s.replacen(&id, &new, 1),
        &[
            (
                work,
                &format!(
                    "{work}\nlayout(std430,binding=3) buffer Halves {{uvec2 h[];}} H;\n{FOUR}"
                ),
            ),
            (
                "uint a=(pc.p[1]+t*D*S)/4u+i;",
                "uint a=(2u*pc.p[1]+t*D*S)/4u+i;",
            ),
            (
                "precise vec4 y0=F.f[a],y1=F.f[a+D/4u],y2=F.f[a+D/2u];",
                "precise vec4 y0=wide4(H.h[a]),y1=wide4(H.h[a+D/4u]),y2=wide4(H.h[a+D/2u]);",
            ),
            (
                "u+=F.f[(pc.p[9]+t*D)/4u+i];",
                "u+=wide4(H.h[(2u*pc.p[9]+t*D)/4u+i]);",
            ),
            (
                "if(a+D/2u<F.f.length()){F.f[a]=y0;F.f[a+D/4u]=y1;F.f[a+D/2u]=y2;}",
                "uvec2 h0=pack4(y0),h1=pack4(y1),h2=pack4(y2);\n  if(a+D/2u<H.h.length()){H.h[a]=h0;H.h[a+D/4u]=h1;H.h[a+D/2u]=h2;}\n  y0=wide4(h0);y1=wide4(h1);y2=wide4(h2);",
            ),
        ],
    )?;
    if update == Update::Whole {
        let whole = new.replacen(MARK, "-whole/half", 1);
        return Ok((whole.clone(), s.replacen(&new, &whole, 1)));
    }
    let from = "u=F.f[(pc.p[6]+t*D)/4u+i];";
    let s = swap(&s, from, "u=wide4(H.h[(2u*pc.p[6]+t*D)/4u+i]);", 1)?;
    Ok((new, s))
}

/// The last write and read of a chunk ([`super::gdpseq::eight::stream::combined`]): the final
/// states are FP32, and nothing reads the streams after it, so it does not store them.
pub fn last(eps: f32, update: Update) -> Result<(String, String)> {
    let two = update == Update::Two;
    let (id, s) = super::gdpseq::eight::stream::combined(eps, two, true);
    let (id, s) = marked((id, s), STORAGE)?;
    let work = "layout(std430,binding=3) buffer Work { vec4 f[]; } F;";
    let s = swaps(
        s,
        &[
            (
                work,
                &format!(
                    "{work}\nlayout(std430,binding=3) readonly buffer Halves {{ uvec2 h[]; }} H;\n{ROUND}{FOUR}"
                ),
            ),
            (
                "u+=F.f[((pc.p[9]+row*pc.p[10])>>2u)+i];",
                "u+=wide4(H.h[((pc.p[9]+row*pc.p[10])>>1u)+i]);",
            ),
            ("uint a=(xb>>2u)+i;", "uint a=(xb>>1u)+i;"),
            (
                "vec4 x0=F.f[a],x1=F.f[a+768u],x2=F.f[a+1536u];",
                "vec4 x0=wide4(H.h[a]),x1=wide4(H.h[a+768u]),x2=wide4(H.h[a+1536u]);",
            ),
            (
                "F.f[a]=y0;F.f[a+768u]=y1;F.f[a+1536u]=y2;",
                "y0=wide4(pack4(y0));y1=wide4(pack4(y1));y2=wide4(pack4(y2));",
            ),
        ],
    )?;
    if update == Update::Whole {
        let whole = id.replacen(MARK, "-whole/half", 1);
        return Ok((whole.clone(), s.replacen(&id, &whole, 1)));
    }
    let s = swap(&s, "u=F.f[(ub>>2u)+i];", "u=wide4(H.h[(ub>>1u)+i]);", 1)?;
    Ok((id, s))
}

/// The embedding rows into streams of halves.
pub fn embed(code: (String, String)) -> Result<(String, String)> {
    let (id, s) = marked(code, STORAGE)?;
    let s = swaps(
        s,
        &[
            (
                "layout(std430, set = 0, binding = 3) buffer B3 { float f[]; } F;",
                &format!(
                    "layout(std430, set = 0, binding = 3) buffer B3 {{ uint16_t w[]; }} HW;\n{ROUND}"
                ),
            ),
            (
                "F.f[xb + s * DMODEL + i] = v;",
                "HW.w[2u * xb + s * DMODEL + i] = uint16_t(x16(v));",
            ),
        ],
    )?;
    Ok((id, s))
}

/// The second product of the expert pair ([`super::f16::record::pair_pipelines`]): its outputs as
/// halves, two to a word. Whole fragments go through workgroup memory too, where `x16` rounds them.
pub fn expert_down((id, s): (String, String)) -> Result<(String, String)> {
    let new = format!("{id}{MARK}");
    let s = swaps(
        s.replacen(&id, &new, 1),
        &[
            ("\nvoid main() {", &format!("\n{ROUND}\nvoid main() {{")),
            (
                "                if (tok + 16u <= nrows && row + 16u <= MROWS) {\n                    coopMatStore(c, Y.f, ob, MROWS, gl_CooperativeMatrixLayoutRowMajor);\n                } else if (row < MROWS) {",
                "                if (row < MROWS) {",
            ),
            (
                "if (tok + t_ < nrows && row + r_ < MROWS) Y.f[ob + t_ * MROWS + r_] = scr_s[slot + e_];",
                "if ((r_ & 1u) == 0u && tok + t_ < nrows && row + r_ < MROWS) YU.u[(ob + t_ * MROWS + r_) >> 1u] = xpack(vec2(scr_s[slot + e_], scr_s[slot + e_ + 1u]));",
            ),
        ],
    )?;
    Ok((new, s))
}

/// The same for tiles of few rows ([`super::f16::small::source`]).
pub fn small_down((id, s): (String, String)) -> Result<(String, String)> {
    let new = format!("{id}{MARK}");
    let first = "#define HALVES(u) vec2(unpackFloat2x16(u))\n";
    let s = swaps(
        s.replacen(&id, &new, 1),
        &[(first, &format!("{first}{ROUND}"))],
    )?;
    // Once in the version for each number of rows.
    let store = "            for (uint k = 0u; k < 4u; k++) {\n                Y.f[zb + k] = lo[n][k];\n                Y.f[zb + 4u + k] = hi[n][k];\n            }\n";
    let halves = "            uint zh = zb >> 1u;\n            YU.u[zh] = xpack(lo[n].xy);\n            YU.u[zh + 1u] = xpack(lo[n].zw);\n            YU.u[zh + 2u] = xpack(hi[n].xy);\n            YU.u[zh + 3u] = xpack(hi[n].zw);\n";
    let s = swap(&s, store, halves, 4)?;
    Ok((new, s))
}

/// The sum of the expert outputs over halves. The sum is FP32.
pub fn expert_mix(code: (String, String)) -> Result<(String, String)> {
    let (id, s) = marked(code, STORAGE)?;
    let s = swaps(
        s,
        &[
            (
                "readonly buffer B2 { float z[]; } Z;",
                "readonly buffer B2 { float16_t z[]; } Z;",
            ),
            (
                "* Z.z[pc.p[2] + T.t[mb + 2u + 2u * k] * LATENT + i];",
                "* float(Z.z[2u * pc.p[2] + T.t[mb + 2u + 2u * k] * LATENT + i]);",
            ),
        ],
    )?;
    Ok((id, s))
}

/// The pipeline of a rewritten kernel.
pub fn pipeline(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    parts: std::fmt::Arguments<'_>,
    source: impl FnOnce() -> Result<(String, String)>,
) -> Result<PipelineId> {
    super::f16::made(gpu, kernels, format_args!("half {parts}"), 0, source)
}

#[cfg(test)]
mod tests {
    use super::super::f16::wide::{self, Form};
    use super::super::gdpseq::{GdpSeqKey, PLAN_L4_G8_AHEAD, fold as folded};
    use super::super::kern::PfEpilogue;
    use super::*;
    use crate::kernelgen::WeightFormat;
    use crate::trunkgen::TrunkKey;

    /// Every kernel with halves, by a short name.
    fn all() -> Vec<(String, (String, String))> {
        let g = GdpShape::NANO;
        let f = WeightFormat::int_e4m4;
        let mut out = Vec::new();
        let mut add = |name: &str, code: Result<(String, String)>| {
            out.push((name.to_owned(), code.unwrap()));
        };
        let raw = PfEpilogue::StoreHalf {
            rows: gdp_halves(&g),
        };
        let update = PfEpilogue::StoreHalf { rows: 3072 };
        for (name, form, bits, cols, epi) in [
            ("raw", Form::Rows256, 4, 3072, raw),
            ("raw-blocks", Form::Blocks128, 4, 3072, raw),
            ("up", Form::Flat, 5, 768, update),
            ("shared-w2", Form::Rows192, 5, 4096, update),
            ("output-gdp", Form::Rows256, 6, 1536, update),
            ("output-attn", Form::Flat, 6, 4096, update),
            ("output-gdp-blocks", Form::Blocks192, 6, 1536, update),
        ] {
            add(name, wide::source(form, f(bits), cols, &epi));
            if form != Form::Flat {
                let name = format!("{name}-live-from");
                add(&name, wide::from_source(form, f(bits), cols, &epi, true));
            }
        }
        let plan = folded::FoldPlan::DEFAULT;
        let e = plan.edge(&g);
        add("edge", edge((e.id(), e.glsl().unwrap())));
        add(
            "fold",
            fold(folded::source(&g, plan).unwrap(), &g, plan.batch),
        );
        let k = GdpSeqKey {
            shape: g,
            plan: PLAN_L4_G8_AHEAD,
        };
        add("state", state((k.id(), k.glsl().unwrap()), &g));
        for (mode, update) in [
            (0, Update::One),
            (1, Update::One),
            (1, Update::Whole),
            (2, Update::Two),
            (3, Update::One),
            (4, Update::One),
            (4, Update::Two),
            (4, Update::Whole),
        ] {
            add(&format!("read-{mode}-{update:?}"), read(mode, update));
        }
        for update in [Update::One, Update::Two, Update::Whole] {
            add(&format!("last-{update:?}"), last(1e-5, update));
        }
        let e = crate::kernelgen::ExpertShape {
            latent: 768,
            hidden: 4096,
            top_k: 10,
        };
        let record = || super::super::f16::record::vector_source(e, false).unwrap();
        let shape = super::super::f16::pair::shape::lean(false);
        let lean = |c| super::super::f16::pair::shape::shaped(c, false, shape).unwrap();
        let spaced = |c| super::super::f16::record::spaced(c, false).unwrap();
        let over = |c| super::super::f16::small::without_small(c).unwrap();
        for (name, code) in [
            ("experts", record()),
            ("experts-spaced", spaced(record())),
            ("experts-lean", lean(record())),
            ("experts-lean-spaced", lean(spaced(record()))),
            ("experts-over", over(record())),
            ("experts-lean-over", over(lean(record()))),
        ] {
            add(name, expert_down(code));
        }
        add(
            "experts-small",
            small_down(super::super::f16::small::source(e, false).unwrap()),
        );
        let k = crate::kernelgen::KernelKey::ExpertMix {
            shape: e,
            local_size: 64,
            strict: true,
        };
        add("mix", expert_mix((k.id(), k.glsl().unwrap())));
        for pictures in [false, true] {
            let k = TrunkKey::Embed {
                d: 3072,
                streams: 3,
                pictures,
            };
            add(
                &format!("embed-{pictures}"),
                embed((k.id(), k.glsl().unwrap())),
            );
        }
        out
    }

    #[test]
    fn every_kernel_with_halves_compiles_under_a_name_of_its_own() {
        let kernels = crate::kernels::for_test("every_kernel_with_halves_compiles");
        let mut names = std::collections::BTreeSet::new();
        for (name, (id, glsl)) in all() {
            assert!(id.contains("half"), "{id}");
            assert!(names.insert(id.clone()), "{id} twice");
            assert!(glsl.contains("half"), "{name}");
            // The check for missing barriers knows the steps of a GDP layer by these ends.
            assert_eq!(id.ends_with("/from"), name.ends_with("-from"));
            if let Some(kernels) = &kernels {
                super::super::f16::spirv(kernels, &glsl).unwrap_or_else(|e| panic!("{name}: {e}"));
            }
        }
    }

    #[test]
    fn a_row_of_projections_keeps_decay_and_beta_whole() {
        let g = GdpShape::NANO;
        assert_eq!((gdp_halves(&g), gdp_words(&g)), (18_432, 9_312));
        assert_eq!(gdp_halves(&g) + 96, g.proj_rows());
        // No tile of a product holds both kinds, and the draft block fits into the region.
        for rows in [128, 192] {
            assert!(gdp_halves(&g).is_multiple_of(rows));
        }
        assert!(gdp_words(&g) >= 2 * 3072 && gdp_words(&g).is_multiple_of(4));
    }

    #[test]
    fn a_source_that_changed_is_refused() {
        assert!(product(("pf16/x/act".into(), String::new()), 16).is_err());
        assert!(product(("pf16/x/store".into(), String::new()), 17).is_err());
        assert!(edge(("pf-conv-edge/x".into(), "#version 450\n".into())).is_err());
        assert!(read(5, Update::One).is_err() && read(2, Update::One).is_err());
    }
}
