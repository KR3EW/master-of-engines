//! The grouped expert down-projection of the rounding class `DeviceF16`
//! over the columns that are not zero.
//!
//! The expert activation is exactly zero for every hidden unit whose
//! pre-activation is not positive, and most hidden units of an expert are
//! zero for all rows routed to it. A product with an exact zero adds
//! nothing, so the down-projection of a route tile only needs the hidden
//! columns that are non-zero in at least one of its rows:
//!
//! 1. **Active columns** (exact): per route tile the ascending list of the
//!    hidden columns with a non-zero activation in any of its rows
//!    ([`active_glsl`]; twin [`active_columns`]).
//! 2. **Product**: the grouped down kernel of the class over that list
//!    ([`down_compact_glsl`]): K slabs of listed columns, the weights of a
//!    listed column decoded as before, the activations gathered.
//!
//! The exact value of every output is the one of the full product; the
//! device's value is checked against the bound of the class over the
//! listed columns in list order (the order the matrix instruction adds
//! them in).

use serde_json::{Value, json};

use super::check::{Tail, Totals, check_output};
use super::{expert_glsl, pipeline, replace_once};
use crate::device::{BufferId, Gpu, PC_WORDS};
use crate::error::{Error, Result};
use crate::kernelgen::{def, header};
use crate::kernels::Kernels;
use crate::prefill::ops::{Cut, Live, Piece, work};
use crate::prefill::plan::{Group, Recorded, no_hook, plan};
use crate::pvariant::f16::F16Variant;
use crate::pvariant::rig as prig;
use moe_twin::expert::ExpertShape;

/// Marks the padding of a list in workgroup memory.
pub const SENTINEL: u32 = 0xffff;

/// Lanes of the kernel of the active columns.
pub const LS_ACTIVE: u32 = 64;

/// Words of one route tile's list: the count, then the columns.
pub fn list_words(shape: &ExpertShape) -> u32 {
    shape.hidden + 1
}

/// Identifier and GLSL of the kernel of the active columns (unit: a route
/// tile). Bindings: 2 the activations, 4 the lists, 5 the route table.
/// Push constants: p4/p5 base and stride of the activation rows, p9 route
/// table, p11 base of the lists, p15 unit offset.
pub fn active_glsl(shape: &ExpertShape) -> Result<(String, String)> {
    if !shape.hidden.is_multiple_of(32) || shape.hidden == 0 || shape.hidden >= SENTINEL {
        return Err(Error::Plan(format!(
            "active columns: hidden width {} not supported",
            shape.hidden
        )));
    }
    let id = format!("pf16/expert-active/h{}", shape.hidden);
    let mut o = header(LS_ACTIVE, true, &id);
    def(&mut o, "HID", shape.hidden);
    o.push_str(ACTIVE);
    Ok((id, o))
}

const ACTIVE: &str = r#"
layout(std430, set = 0, binding = 2) readonly buffer B2 { vec4 x[]; } XV;
layout(std430, set = 0, binding = 4) buffer B4 { uint a[]; } ACTB;
layout(std430, set = 0, binding = 5) readonly buffer B5 { uint t[]; } T;
shared uint bm[HID / 32u];
shared uint pre[HID / 32u + 1u];
void main() {
    // One workgroup per route tile (a launch shared with the product has
    // more along x).
    if (gl_WorkGroupID.x != 0u) return;
    uint lane = gl_LocalInvocationID.x;
    uint tix = FIRST + gl_WorkGroupID.y + pc.p[15];
    uint tb = pc.p[9] + tix * 4u;
    uint p0 = T.t[tb + 1u];
    // No route tile is higher than 128 rows; the bound keeps the loop
    // short whatever the table holds.
    uint nrows = min(T.t[tb + 2u], 128u);
    for (uint w = lane; w < HID / 32u; w += LS) {
        uint m = 0u;
        for (uint n = 0u; n < nrows; n++) {
            uint xb = (pc.p[4] + (p0 + n) * pc.p[5] + w * 32u) >> 2u;
            for (uint q = 0u; q < 8u; q++) {
                uvec4 nz = uvec4(notEqual(XV.x[xb + q], vec4(0.0)));
                m |= (nz.x | (nz.y << 1u) | (nz.z << 2u) | (nz.w << 3u)) << (4u * q);
            }
        }
        bm[w] = m;
    }
    barrier();
    if (lane == 0u) {
        uint run = 0u;
        for (uint i = 0u; i < HID / 32u; i++) {
            pre[i] = run;
            run += uint(bitCount(bm[i]));
        }
        pre[HID / 32u] = run;
    }
    barrier();
    uint ab = pc.p[11] + tix * (HID + 1u);
    for (uint w = lane; w < HID / 32u; w += LS) {
        uint m = bm[w];
        uint r = pre[w];
        while (m != 0u) {
            ACTB.a[ab + 1u + r] = w * 32u + uint(findLSB(m));
            r++;
            m &= m - 1u;
        }
    }
    if (lane == 0u) ACTB.a[ab] = pre[HID / 32u];
}
"#;

/// Identifier and GLSL of the grouped down kernel over the listed columns:
/// the class' down kernel `v` with the list of its route tile (binding 4
/// from word p11, [`list_words`] per tile) in workgroup memory.
pub fn down_compact_glsl(v: &F16Variant, shape: &ExpertShape) -> Result<(String, String)> {
    if shape.hidden >= SENTINEL || !shape.hidden.is_multiple_of(v.k_depth) {
        return Err(Error::Plan(format!(
            "listed down kernel: hidden width {} not supported",
            shape.hidden
        )));
    }
    let (id0, g) = expert_glsl(v, shape, false)?;
    let hidden = shape.hidden;
    let mut s = replace_once(
        &g,
        "layout(std430, set = 0, binding = 2) readonly buffer B2v { uvec4 x[]; } XH;",
        "layout(std430, set = 0, binding = 2) readonly buffer B2v { uvec4 x[]; } XH;\nlayout(std430, set = 0, binding = 2) readonly buffer B2s { float x[]; } XS;",
        "input binding",
    )?;
    s = replace_once(
        &s,
        "void main() {\n",
        &format!("shared uint acts[{hidden}];\nvoid main() {{\n"),
        "main",
    )?;
    s = replace_once(
        &s,
        "    uint wbase = pc.p[2] + e * pc.p[3];\n",
        &format!(
            r#"    uint wbase = pc.p[2] + e * pc.p[3];
    // The listed columns of this route tile, padded to whole K slabs.
    uint ab_ = pc.p[11] + (FIRST + tix + pc.p[15]) * {}u;
    uint nact_ = min(P.p[ab_], {hidden}u);
    uint nslab_ = (nact_ + KD - 1u) / KD;
    for (uint i_ = tid; i_ < max(nslab_, 1u) * KD; i_ += LS) acts[i_] = i_ < nact_ ? P.p[ab_ + 1u + i_] : 0xFFFFu;
    barrier();
"#,
            list_words(shape)
        ),
        "expert prologue",
    )?;
    s = replace_once(
        &s,
        &format!("#define NSLAB {}u\n", hidden / v.k_depth),
        "#define NSLAB nslab_\n",
        "slabs",
    )?;
    s = replace_once(
        &s,
        "        uint col = (s) * KD + kc; \\\n",
        &format!(
            "        uint col = acts[min((s) * KD + kc, {}u)]; \\\n",
            hidden - 1
        ),
        "weight column",
    )?;
    s = replace_once(
        &s,
        "        bool ok = task < KD * (TM / 8u) && r0 + 8u * wj < mrows; \\\n",
        "        bool ok = task < KD * (TM / 8u) && r0 + 8u * wj < mrows && col != 0xFFFFu; \\\n",
        "weight guard",
    )?;
    s = replace_once(
        &s,
        "        uint xe = pc.p[4] + src * pc.p[5] + (s) * KD + q * 8u; \\\n",
        "        uint xe = pc.p[4] + src * pc.p[5]; uint ai_ = (s) * KD + q * 8u; \\\n",
        "input address",
    )?;
    s = replace_once(
        &s,
        "#define LOAD_X1 rx0[i_] = ok ? XF.x[xe >> 2u] : vec4(0.0); rx1[i_] = ok ? XF.x[(xe >> 2u) + 1u] : vec4(0.0);",
        "#define AX(k_) gather_(xe, acts[ai_ + k_])\n#define LOAD_X1 rx0[i_] = ok ? vec4(AX(0u), AX(1u), AX(2u), AX(3u)) : vec4(0.0); rx1[i_] = ok ? vec4(AX(4u), AX(5u), AX(6u), AX(7u)) : vec4(0.0);",
        "input load",
    )?;
    s = replace_once(
        &s,
        "shared uint acts[",
        "float gather_(uint row, uint col) { return col == 0xFFFFu ? 0.0 : XS.x[row + col]; }\nshared uint acts[",
        "gather",
    )?;
    let id = format!("pf16/expert-down-listed/{id0}");
    let s = replace_once(
        &s,
        "// generated kernel: ",
        &format!("// generated kernel: {id} from "),
        "kernel name",
    )?;
    Ok((id, s))
}

/// The twin of the kernel of the active columns: the ascending columns of
/// `rows` (each `hidden` wide) with a non-zero value in any row.
pub fn active_columns(rows: &[f32], hidden: usize) -> Vec<u32> {
    let mut on = vec![false; hidden];
    for r in rows.chunks(hidden) {
        for (c, v) in r.iter().enumerate() {
            on[c] |= *v != 0.0;
        }
    }
    (0..hidden as u32).filter(|c| on[*c as usize]).collect()
}

/// Runs the kernel of the active columns for the route tiles `tiles`
/// (four words each: expert, first pair, rows, spare) over the activation
/// rows `h` and returns the lists ([`list_words`] words per tile).
pub fn active_on_device(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    shape: &ExpertShape,
    tiles: &[u32],
    h: &[f32],
) -> Result<Vec<u32>> {
    let n = (tiles.len() / 4) as u32;
    let lw = list_words(shape);
    let mut made: Vec<BufferId> = Vec::new();
    let r = (|| -> Result<Vec<u32>> {
        let mut mk = |gpu: &mut Gpu, bytes: u64| -> Result<BufferId> {
            let b = gpu.create_buffer(bytes.max(16))?;
            made.push(b);
            Ok(b)
        };
        let hb = mk(gpu, h.len() as u64 * 4)?;
        let lb = mk(gpu, u64::from(n) * u64::from(lw) * 4)?;
        let tb = mk(gpu, tiles.len() as u64 * 4)?;
        gpu.write_f32(hb, 0, h)?;
        gpu.write_u32(tb, 0, tiles)?;
        let (id, g) = active_glsl(shape)?;
        let spirv = kernels.compiler.spirv(&g)?;
        let pipe = gpu.pipeline(&id, &spirv)?;
        let mut pc = [0u32; PC_WORDS];
        pc[5] = shape.hidden;
        let piece = Piece {
            cut: Cut::Units,
            ..Piece::plain(
                work(
                    "experts active columns".into(),
                    pipe,
                    [tb, hb, lb, lb, tb],
                    pc,
                    1,
                    n,
                    1e-4,
                    true,
                ),
                Live::Fixed(n),
            )
        };
        run_pieces(gpu, vec![piece], 1, 0, 0.05)?;
        gpu.read_u32(lb, 0, (n * lw) as usize)
    })();
    for b in made {
        gpu.destroy_buffer(b);
    }
    r
}

fn run_pieces(
    gpu: &mut Gpu,
    pieces: Vec<Piece>,
    rows: u32,
    rounds: usize,
    budget_s: f64,
) -> Result<(f64, f64)> {
    let planned = plan(
        &[Group {
            label: "listed down".into(),
            pieces,
        }],
        rows,
        budget_s,
        1e-5,
    )?;
    let rec = Recorded::record(gpu, planned, 1e-5)?;
    let mut times = Vec::new();
    let mut longest = 0f64;
    let r = (|| -> Result<()> {
        for i in 0..=rounds {
            let s = rec.run(gpu, rows, &mut no_hook)?;
            longest = longest.max(s.longest_s);
            if i > 0 || rounds == 0 {
                times.push(s.seconds.iter().sum::<f64>());
            }
        }
        Ok(())
    })();
    rec.free(gpu);
    r?;
    times.sort_by(f64::total_cmp);
    Ok((times[times.len() / 2], longest))
}

/// Synthetic expert activations for the pairs of `routes`: per expert a
/// share `live` of the hidden units can be non-zero, each of them in a
/// share `fire` of the expert's rows (positive values); everything else is
/// exactly zero.
pub fn synthetic_activations(
    routes: &crate::prefill::bench::HostRoutes,
    hidden: u32,
    live: f64,
    fire: f64,
    seed: u64,
) -> Vec<f32> {
    let pairs = routes.pairs.len();
    let mut h = vec![0f32; pairs * hidden as usize];
    let mix = |a: u64| -> u64 {
        let mut x = a.wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    };
    let unit = |x: u64| (x >> 11) as f64 / (1u64 << 53) as f64;
    for t in routes.tiles.chunks(4) {
        let (e, p0, n) = (u64::from(t[0]), t[1] as usize, t[2] as usize);
        for p in p0..p0 + n {
            for c in 0..hidden as usize {
                if unit(mix(seed ^ (e << 20) ^ c as u64)) >= live {
                    continue;
                }
                let r = mix(seed ^ ((p as u64) << 24) ^ c as u64 ^ 0x5555);
                if unit(r) < fire {
                    h[p * hidden as usize + c] = 0.01 + 4.0 * unit(mix(r)) as f32;
                }
            }
        }
    }
    h
}

/// Measures the grouped down-projection of the class on synthetic sparse
/// activations: the class' kernel over all columns, and the kernel of the
/// active columns followed by the kernel over the listed columns. Checks
/// the lists against the twin and sampled outputs of both against the
/// bound of the class.
#[allow(clippy::too_many_arguments)]
pub fn rig(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    v: &F16Variant,
    shape: ExpertShape,
    experts: u32,
    chunk: u32,
    live: f64,
    fire: f64,
    rounds: usize,
    budget_s: f64,
) -> Result<Value> {
    let tile_rows = v.tn();
    let routes = prig::routes(chunk, experts, shape.top_k, tile_rows, 0.3, 0x0e0e_0003);
    let pairs = routes.pairs.len() as u32;
    let tiles = (routes.tiles.len() / 4) as u32;
    let rec = u64::from(shape.record_words()) * 4;
    let hidden = shape.hidden as usize;
    let h = synthetic_activations(&routes, shape.hidden, live, fire, 0x51ab);
    let lw = list_words(&shape);
    let sizes = [
        u64::from(experts) * rec,
        u64::from(pairs) * u64::from(shape.hidden) * 4,
        u64::from(pairs) * u64::from(shape.latent) * 4,
        u64::from(tiles) * u64::from(lw) * 4,
        (routes.tiles.len() + routes.pairs.len()) as u64 * 4,
    ];
    if sizes.iter().any(|b| *b >= 1 << 32) {
        return Err(Error::Plan(
            "listed down rig: a buffer would reach 4 GiB".into(),
        ));
    }
    let mut made: Vec<BufferId> = Vec::new();
    let r = (|| -> Result<Value> {
        let mut mk = |gpu: &mut Gpu, bytes: u64| -> Result<BufferId> {
            let b = gpu.create_buffer(bytes.max(16))?;
            made.push(b);
            Ok(b)
        };
        let wb = mk(gpu, sizes[0])?;
        let hb = mk(gpu, sizes[1])?;
        let zb = mk(gpu, sizes[2])?;
        let lb = mk(gpu, sizes[3])?;
        let tb = mk(gpu, sizes[4])?;
        for g in 0..experts.div_ceil(32) {
            let ex = prig::expert_group(shape, g);
            let n = 32.min(experts - g * 32) as usize;
            gpu.write_bytes(
                wb,
                u64::from(g * 32) * rec,
                &crate::synth::expert_bytes(&ex[..n]),
            )?;
        }
        gpu.write_f32(hb, 0, &h)?;
        let mut words = routes.tiles.clone();
        words.extend_from_slice(&routes.pairs);
        gpu.write_u32(tb, 0, &words)?;
        let mut pc = [0u32; PC_WORDS];
        pc[3] = shape.record_words();
        pc[5] = shape.hidden;
        pc[10] = routes.tiles.len() as u32;
        let bufs = [wb, hb, zb, lb, tb];
        let x_groups = shape.latent.div_ceil(v.tm());
        let per_tile =
            2.0 * f64::from(tile_rows) * f64::from(shape.hidden) * f64::from(shape.latent) / 2e12;
        let cut = |stage, units| Piece {
            cut: Cut::Units,
            ..Piece::plain(stage, Live::Fixed(units))
        };
        let samples = prig::sample_pairs(&routes, 24);
        // Sampled outputs of the device against the bound over the given
        // columns of the pair's activations.
        // The FP16 rows of the sampled pairs' experts, decoded once.
        let mut rows_of: std::collections::HashMap<u32, Vec<f32>> = Default::default();
        for &p in &samples {
            let e = prig::expert_of(&routes, p);
            rows_of.entry(e).or_insert_with(|| {
                let ex = prig::expert_group(shape, e / 32);
                crate::pvariant::f16::expert_rows16(&ex[(e % 32) as usize], false)
            });
        }
        let check = |gpu: &Gpu, label: &str, listed: Option<&[u32]>| -> Result<Value> {
            let mut vs = Vec::new();
            let lat = shape.latent as usize;
            for &p in &samples {
                let e = prig::expert_of(&routes, p);
                let rows16 = &rows_of[&e];
                let got = gpu.read_f32(zb, u64::from(p) * u64::from(shape.latent), lat)?;
                let xin = &h[p as usize * hidden..][..hidden];
                let cols: Vec<u32> = match listed {
                    Some(all) => {
                        let t = routes
                            .tiles
                            .chunks(4)
                            .position(|t| p >= t[1] && p < t[1] + t[2])
                            .unwrap_or(0);
                        let l = &all[t * lw as usize..][..lw as usize];
                        l[1..1 + l[0] as usize].to_vec()
                    }
                    None => (0..shape.hidden).collect(),
                };
                let xc: Vec<f32> = cols.iter().map(|c| xin[*c as usize]).collect();
                for j in 0..64usize {
                    let o = j * lat / 64;
                    let wc: Vec<f32> = cols
                        .iter()
                        .map(|c| rows16[o * hidden + *c as usize])
                        .collect();
                    vs.push(check_output(&wc, &xc, Tail::Plain, 0.0, got[o]));
                }
            }
            let mut t = Totals::default();
            t.add(label, &vs);
            Ok(t.report())
        };
        // 1. The class' kernel over all columns.
        let (id, glsl) = expert_glsl(v, &shape, false)?;
        let pipe = pipeline(gpu, kernels, &id, &glsl, v.subgroup)?;
        let dense = cut(
            work(
                "experts down".into(),
                pipe,
                bufs,
                pc,
                x_groups,
                tiles,
                per_tile,
                true,
            ),
            tiles,
        );
        let (dense_s, l0) = run_pieces(gpu, vec![dense], chunk, rounds, budget_s)?;
        let dense_check = check(gpu, "down", None)?;
        let dense_out = gpu.read_f32(zb, 0, (pairs * shape.latent) as usize)?;
        gpu.write_u32(zb, 0, &vec![0x7fc0_0000; (pairs * shape.latent) as usize])?;
        // 2. Lists, then the kernel over the listed columns.
        let (aid, ag) = active_glsl(&shape)?;
        let aspirv = kernels.compiler.spirv(&ag)?;
        let apipe = gpu.pipeline(&aid, &aspirv)?;
        let (cid, cg) = down_compact_glsl(v, &shape)?;
        let cpipe = pipeline(gpu, kernels, &cid, &cg, v.subgroup)?;
        let active = cut(
            work(
                "experts active columns".into(),
                apipe,
                bufs,
                pc,
                1,
                tiles,
                f64::from(tile_rows) * f64::from(shape.hidden) * 4.0 / 2e9,
                true,
            ),
            tiles,
        );
        let listed = cut(
            work(
                "experts down listed".into(),
                cpipe,
                bufs,
                pc,
                x_groups,
                tiles,
                per_tile,
                true,
            ),
            tiles,
        );
        let (active_s, l1) = run_pieces(gpu, vec![active.clone()], chunk, rounds, budget_s)?;
        let lists = gpu.read_u32(lb, 0, (tiles * lw) as usize)?;
        let mut wrong_lists = 0u64;
        let mut listed_cols = 0u64;
        for (t, tile) in routes.tiles.chunks(4).enumerate() {
            let rows = &h[tile[1] as usize * hidden..][..tile[2] as usize * hidden];
            let want = active_columns(rows, hidden);
            let l = &lists[t * lw as usize..][..lw as usize];
            listed_cols += u64::from(l[0]);
            if l[0] as usize != want.len() || l[1..1 + want.len()] != want[..] {
                wrong_lists += 1;
            }
        }
        let (listed_s, l2) = run_pieces(gpu, vec![listed.clone()], chunk, rounds, budget_s)?;
        let listed_check = check(gpu, "down listed", Some(&lists))?;
        let listed_out = gpu.read_f32(zb, 0, (pairs * shape.latent) as usize)?;
        // Both kernels compute the same exact values: their difference
        // relative to the root mean square of the outputs.
        let rms = (dense_out.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>()
            / dense_out.len().max(1) as f64)
            .sqrt();
        let dmax = dense_out
            .iter()
            .zip(&listed_out)
            .map(|(a, b)| (f64::from(*a) - f64::from(*b)).abs())
            .fold(0.0, f64::max);
        let (both_s, l3) = run_pieces(gpu, vec![active, listed], chunk, rounds, budget_s)?;
        let flops = 2.0 * f64::from(pairs) * f64::from(shape.hidden) * f64::from(shape.latent);
        Ok(json!({
            "variant": v.name, "chunk": chunk, "pairs": pairs, "tiles": tiles,
            "live_share": live, "fire_share": fire,
            "listed_columns_per_tile": listed_cols as f64 / f64::from(tiles.max(1)),
            "tiles_with_wrong_list": wrong_lists,
            "all_columns": {"seconds": dense_s, "tflops_needed": flops / dense_s.max(1e-12) / 1e12, "check": dense_check},
            "active_columns_seconds": active_s,
            "listed_columns": {"seconds": listed_s, "tflops_needed": flops / listed_s.max(1e-12) / 1e12, "check": listed_check},
            "active_and_listed_seconds": both_s,
            "speedup": dense_s / both_s.max(1e-12),
            "max_difference_per_rms": dmax / rms.max(1e-30),
            "longest_submission_s": l0.max(l1).max(l2).max(l3),
        }))
    })();
    for b in made {
        gpu.destroy_buffer(b);
    }
    r
}

/// A grouped expert kernel with route tiles of 96 rows (six subgroups: 64
/// matrix rows, three times two token fragments).
pub const EXPERT96: F16Variant = F16Variant {
    name: "pf16-expert-t64x96-sg6-fd",
    sg_m: 2,
    sg_n: 3,
    frag_m: 2,
    frag_n: 2,
    ..super::EXPERT
};

/// A grouped expert kernel with weight tiles of 128 rows and route tiles
/// of 64 rows.
pub const EXPERT_W128: F16Variant = F16Variant {
    name: "pf16-expert-t128x64-sg8-fd",
    sg_m: 2,
    sg_n: 4,
    frag_m: 4,
    frag_n: 1,
    ..super::EXPERT
};

/// A grouped expert kernel of the class (from [`expert_glsl`] or
/// [`down_compact_glsl`]) that leaves out the fragment loads and matrix
/// instructions of token fragments without a live route row: a route tile
/// of `n` rows then computes `ceil(n / 16) * 16` rows instead of the whole
/// tile. The same values (the left-out fragments were never stored).
pub fn skip_empty_units(src: &(String, String)) -> Result<(String, String)> {
    let mut s = replace_once(
        &src.1,
        "        coopMatLoad(fa[i], sa, (buf) * SA_SIZE + (sgn * FN + i) * 16u * KP4 + (kk) * 4u, KP4, gl_CooperativeMatrixLayoutRowMajor); \\\n",
        "        if (UNIT_LIVE(i)) coopMatLoad(fa[i], sa, (buf) * SA_SIZE + (sgn * FN + i) * 16u * KP4 + (kk) * 4u, KP4, gl_CooperativeMatrixLayoutRowMajor); \\\n",
        "token fragments",
    )?;
    s = replace_once(
        &s,
        "    [[unroll]] for (uint j = 0u; j < FM; j++) { LOAD_B(fb, j, buf, kk) } \\\n",
        "    if (UNIT_LIVE(0u)) { [[unroll]] for (uint j = 0u; j < FM; j++) { LOAD_B(fb, j, buf, kk) } } \\\n",
        "weight fragments",
    )?;
    s = replace_once(
        &s,
        "            acc[i * FM + j] = coopMatMulAdd(fa[i], fb[j], acc[i * FM + j]); \\\n",
        "            if (UNIT_LIVE(i)) acc[i * FM + j] = coopMatMulAdd(fa[i], fb[j], acc[i * FM + j]); \\\n",
        "matrix instructions",
    )?;
    s = replace_once(
        &s,
        "void main() {\n",
        "#define UNIT_LIVE(i_) ((sgn * FN + (i_)) * 16u < nrows)\nvoid main() {\n",
        "main",
    )?;
    let id = format!("{}/units16", src.0);
    let s = s.replacen(&src.0, &id, 1);
    Ok((id, s))
}

/// Measures the grouped expert products (up, then down) of the class for
/// every `(variant, skip)` of `runs` on random routes of `chunk` rows over
/// `experts` experts, with and without [`skip_empty_units`]: seconds, the
/// rate of the needed work, the computed rows per needed row, and sampled
/// outputs against the bound of the class.
#[allow(clippy::too_many_arguments)]
pub fn tile_rig(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    shape: ExpertShape,
    experts: u32,
    chunk: u32,
    runs: &[(F16Variant, bool)],
    rounds: usize,
    budget_s: f64,
) -> Result<Value> {
    let rec = u64::from(shape.record_words()) * 4;
    let x = crate::synth::random_vec((chunk * shape.latent) as usize, 1.0, 77);
    let pairs = chunk * shape.top_k;
    let mut made: Vec<BufferId> = Vec::new();
    let r = (|| -> Result<Value> {
        let mut mk = |gpu: &mut Gpu, bytes: u64| -> Result<BufferId> {
            let b = gpu.create_buffer(bytes.max(16))?;
            made.push(b);
            Ok(b)
        };
        let wb = mk(gpu, u64::from(experts) * rec)?;
        let xb = mk(gpu, x.len() as u64 * 4)?;
        let hb = mk(gpu, u64::from(pairs) * u64::from(shape.hidden) * 4)?;
        let zb = mk(gpu, u64::from(pairs) * u64::from(shape.latent) * 4)?;
        let tb = mk(gpu, u64::from(pairs + 4 * (pairs / 16 + experts)) * 4 + 64)?;
        for g in 0..experts.div_ceil(32) {
            let ex = prig::expert_group(shape, g);
            let n = 32.min(experts - g * 32) as usize;
            gpu.write_bytes(
                wb,
                u64::from(g * 32) * rec,
                &crate::synth::expert_bytes(&ex[..n]),
            )?;
        }
        gpu.write_f32(xb, 0, &x)?;
        let flops = 2.0 * f64::from(pairs) * f64::from(shape.hidden) * f64::from(shape.latent);
        let mut out = Vec::new();
        // The FP16 rows of the checked experts (those of the first group),
        // decoded once: (expert, up) -> rows.
        let group0 = prig::expert_group(shape, 0);
        let mut rows_of: std::collections::HashMap<(u32, bool), Vec<f32>> = Default::default();
        for (v, skip) in runs {
            let res = (|| -> Result<Value> {
                let tile_rows = v.tn();
                let routes = prig::routes(chunk, experts, shape.top_k, tile_rows, 0.3, 0x0e0e_0003);
                let tiles = (routes.tiles.len() / 4) as u32;
                let mut words = routes.tiles.clone();
                words.extend_from_slice(&routes.pairs);
                gpu.write_u32(tb, 0, &words)?;
                let computed: u64 = routes
                    .tiles
                    .chunks(4)
                    .map(|t| {
                        if *skip {
                            u64::from(t[2].div_ceil(16) * 16)
                        } else {
                            u64::from(tile_rows)
                        }
                    })
                    .sum();
                let mut o = serde_json::Map::new();
                o.insert("variant".into(), json!(v.name));
                o.insert("skip_empty_units".into(), json!(skip));
                o.insert("chunk".into(), json!(chunk));
                o.insert("tiles".into(), json!(tiles));
                o.insert(
                    "computed_rows_per_needed".into(),
                    json!(computed as f64 / f64::from(pairs)),
                );
                // First and last pair of up to twelve route tiles of the
                // first experts (the last pair of a partial tile sits at
                // the edge of the skipped fragments).
                let near: Vec<&[u32]> = routes
                    .tiles
                    .chunks(4)
                    .filter(|t| t[0] < group0.len() as u32 && t[2] > 0)
                    .collect();
                let samples: Vec<(u32, u32)> = near
                    .iter()
                    .step_by((near.len() / 12).max(1))
                    .enumerate()
                    .map(|(i, t)| (t[0], if i % 2 == 0 { t[1] } else { t[1] + t[2] - 1 }))
                    .collect();
                let mut longest = 0f64;
                for up in [true, false] {
                    let mut src = expert_glsl(v, &shape, up)?;
                    if *skip {
                        src = skip_empty_units(&src)?;
                    }
                    let pipe = pipeline(gpu, kernels, &src.0, &src.1, v.subgroup)?;
                    let mut pc = [0u32; PC_WORDS];
                    pc[3] = shape.record_words();
                    pc[5] = if up { shape.latent } else { shape.hidden };
                    pc[10] = routes.tiles.len() as u32;
                    let (bx, by) = if up { (xb, hb) } else { (hb, zb) };
                    let mrows = if up { shape.hidden } else { shape.latent };
                    let piece = Piece {
                        cut: Cut::Units,
                        ..Piece::plain(
                            work(
                                format!("experts {}", if up { "up" } else { "down" }),
                                pipe,
                                [wb, bx, by, tb, tb],
                                pc,
                                mrows.div_ceil(v.tm()),
                                tiles,
                                2.0 * f64::from(tile_rows)
                                    * f64::from(shape.hidden)
                                    * f64::from(shape.latent)
                                    / 2e12,
                                true,
                            ),
                            Live::Fixed(tiles),
                        )
                    };
                    let (sec, l) = run_pieces(gpu, vec![piece], chunk, rounds, budget_s)?;
                    longest = longest.max(l);
                    let k = if up { shape.latent } else { shape.hidden } as usize;
                    let mut vs = Vec::new();
                    for &(e, p) in &samples {
                        let rows16 = rows_of.entry((e, up)).or_insert_with(|| {
                            crate::pvariant::f16::expert_rows16(&group0[e as usize], up)
                        });
                        let got =
                            gpu.read_f32(by, u64::from(p) * u64::from(mrows), mrows as usize)?;
                        let xin: Vec<f32> = if up {
                            let src = routes.pairs[p as usize] as usize;
                            x[src * k..(src + 1) * k].to_vec()
                        } else {
                            gpu.read_f32(hb, u64::from(p) * u64::from(shape.hidden), k)?
                        };
                        for j in 0..32u32 {
                            let o = (j * mrows / 32) as usize;
                            let tail = if up {
                                Tail::Act(moe_twin::expert::EXPERT_CLAMP)
                            } else {
                                Tail::Plain
                            };
                            vs.push(check_output(
                                &rows16[o * k..(o + 1) * k],
                                &xin,
                                tail,
                                0.0,
                                got[o],
                            ));
                        }
                    }
                    let mut t = Totals::default();
                    t.add(if up { "up" } else { "down" }, &vs);
                    o.insert(
                        if up { "up" } else { "down" }.into(),
                        json!({"seconds": sec, "tflops_needed": flops / sec.max(1e-12) / 1e12,
                            "tflops_computed": flops * computed as f64 / f64::from(pairs) / sec.max(1e-12) / 1e12,
                            "check": t.report()}),
                    );
                }
                o.insert("longest_submission_s".into(), json!(longest));
                Ok(Value::Object(o))
            })();
            out.push(res.unwrap_or_else(|e| {
                json!({"variant": v.name, "skip_empty_units": skip, "chunk": chunk, "error": e.to_string()})
            }));
        }
        Ok(json!(out))
    })();
    for b in made {
        gpu.destroy_buffer(b);
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prefill::f16::{EXPERT, EXPERT64, EXPERT128};

    #[test]
    fn unit_skipping_kernels_translate() {
        let have = crate::compile::Compiler::new(None).glslc_available();
        for v in [EXPERT, EXPERT64, EXPERT96, EXPERT128, EXPERT_W128] {
            for up in [true, false] {
                let src = expert_glsl(&v, &NANO, up).unwrap();
                let (id, g) = skip_empty_units(&src).unwrap();
                assert!(g.contains(&id) && g.contains("UNIT_LIVE(i)"));
                for text in [&src.1, &g] {
                    if have && let Err(e) = crate::prefill::coop::translate(text) {
                        panic!("{id}: {e}");
                    }
                }
            }
            let (id, g) = skip_empty_units(&down_compact_glsl(&v, &NANO).unwrap()).unwrap();
            if have && let Err(e) = crate::prefill::coop::translate(&g) {
                panic!("{id}: {e}");
            }
        }
    }

    const NANO: ExpertShape = ExpertShape {
        latent: 768,
        hidden: 4096,
        top_k: 10,
    };

    #[test]
    fn kernels_generate_and_translate() {
        let mut c = crate::compile::Compiler::new(None);
        let have = c.glslc_available();
        let (id, g) = active_glsl(&NANO).unwrap();
        assert!(g.contains(&id));
        if have && let Err(e) = c.spirv(&g) {
            panic!("{id}: {e}");
        }
        for v in [EXPERT, EXPERT64, EXPERT128] {
            let (id, g) = down_compact_glsl(&v, &NANO).unwrap();
            assert!(g.contains(&id));
            assert!(g.contains("#define NSLAB nslab_"));
            if have && let Err(e) = crate::prefill::coop::translate(&g) {
                panic!("{id}: {e}");
            }
        }
    }

    #[test]
    fn active_columns_are_the_union_of_the_rows() {
        let rows = [0.0f32, 1.0, 0.0, -0.0, 0.0, 0.0, 2.0, 0.0];
        assert_eq!(active_columns(&rows, 4), vec![1, 2]);
    }
}
