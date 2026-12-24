//! Taller tiles for the resident dense products.
//!
//! The staged kernel copies both operands of a tile into workgroup memory
//! between two barriers per slab of 64 columns. The kernels here keep the
//! order of products and sums, the accumulators and the tails, so every
//! output keeps its bits. They differ in what is staged:
//!
//! * [`Form::Rows256`] and [`Form::Rows192`]: only the weights are staged,
//!   for tiles of 128 x 256 and 192 x 128. Every subgroup loads its own
//!   activation fragments from the caches, three steps ahead.
//! * [`Form::Flat`]: both staged, tiles of 128 x 64, global loads without a
//!   branch per lane.
//!
//! The packed hidden rows between two paired products get [`PAD`] unused
//! halves: a row length that is a power of two maps equal columns of
//! neighbouring rows to the same cache sets.
use super::*;

/// Unused halves after every packed hidden row between paired products.
pub const PAD: u32 = 128;

/// Shape of a kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Form {
    /// 128 matrix rows x 256 tokens, activations straight from the caches.
    Rows256,
    /// 192 matrix rows x 128 tokens, activations straight from the caches.
    Rows192,
    /// 128 matrix rows x 64 tokens, both operands staged.
    Flat,
    /// 128 matrix rows x 192 tokens, nothing staged: the weights lie in blocks of 16 x 16 in the
    /// order of the matrix registers ([`pdense::weight_blocks`]).
    Blocks192,
    /// The same for 128 tokens, for a product cut into stretches.
    Blocks128,
}

impl Form {
    /// The tile the launch geometry is computed from.
    pub fn variant(self) -> F16Variant {
        let (name, sg_m, sg_n) = match self {
            Form::Rows256 => ("pf16-wide-t128x256", 2, 8),
            Form::Rows192 => ("pf16-wide-t192x128", 3, 4),
            Form::Flat => ("pf16-flat-t128x64", 2, 2),
            Form::Blocks192 => ("pf16-blocks-t128x192", 2, 4),
            Form::Blocks128 => ("pf16-blocks-t128x128", 2, 4),
        };
        F16Variant {
            name,
            sg_m,
            sg_n,
            frag_n: if self == Form::Blocks192 { 3 } else { 2 },
            ..DENSE_WHX128
        }
    }

    /// Token tiles per band of the launch order.
    fn band(self) -> u32 {
        match self {
            Form::Rows256 => 2,
            Form::Rows192 => 4,
            Form::Flat | Form::Blocks192 | Form::Blocks128 => DENSE_BAND,
        }
    }
}

/// The form of a product, by the name [`pdense::key`] gives it.
pub fn select(name: &str, m: u32, k: u32) -> Option<Form> {
    match (name, m, k) {
        ("projections", 18528, 3072)
        | ("qkv", 4608, 3072)
        | ("output-gdp", 3072, 1536)
        | ("shared w1", 4096, 3072)
        | ("w1", 12288, 3072) => Some(Form::Rows256),
        ("shared w2", 3072, 4096) | ("w2", 3072, 12288) => Some(Form::Rows192),
        ("output-attn", 3072, 4096)
        | ("up", 3072, 768)
        | ("router gate", 512, 3072)
        | ("router down", 768, 3072) => Some(Form::Flat),
        _ => None,
    }
}

/// Whether the resident weights of a product lie in blocks with `prefill.dense_blocks`. Not those
/// of the first product of a pair: the check of its packed output reads them as strips.
pub fn in_blocks(name: &str, m: u32, k: u32) -> bool {
    !matches!(name, "w1" | "shared w1")
        && matches!(select(name, m, k), Some(Form::Rows256 | Form::Rows192))
}

/// [`select`] with the weights of [`in_blocks`] in blocks. `cut`: the input product of a GDP layer
/// runs in stretches of whole bands.
pub fn choose(name: &str, m: u32, k: u32, blocks: bool, cut: bool) -> Option<Form> {
    match select(name, m, k) {
        Some(_) if blocks && in_blocks(name, m, k) => Some(if cut && name == "projections" {
            Form::Blocks128
        } else {
            Form::Blocks192
        }),
        form => form,
    }
}

/// Stride in halves of the packed rows the second product of a pair reads.
pub fn hidden_stride(width: u32) -> u32 {
    width + PAD
}

const DIRECT: &str = r#"#define AH 4u
#define KSTEPS (KD / 16u)
    CM_A fa[AH * FN];
#define FETCH(slot, k) { \
    [[unroll]] for (uint i = 0u; i < FN; i++) \
        coopMatLoad(fa[(slot) * FN + i], XH.x, (pc.p[4] + min(n0 + (sgn * FN + i) * 16u, (live - 1u) & ~15u) * pc.p[5]) / 8u + (k) * 2u, pc.p[5] / 8u, gl_CooperativeMatrixLayoutRowMajor); \
}
    LOAD_W(0u);
    STORE_W(0u);
    [[unroll]] for (uint t = 0u; t + 1u < AH; t++) FETCH(t, t)
    barrier();
    for (uint s = 0u; s < NSLAB; s++) {
        if (s + 1u < NSLAB) LOAD_W(s + 1u);
        [[unroll]] for (uint kk = 0u; kk < KSTEPS; kk++) {
            uint t = s * KSTEPS + kk;
            if (t + AH - 1u < COLS / 16u) FETCH((kk + AH - 1u) % AH, t + AH - 1u)
            CM_B fb[FM];
            [[unroll]] for (uint j = 0u; j < FM; j++) { LOAD_B(fb, j, 0u, kk) }
            [[unroll]] for (uint i = 0u; i < FN; i++)
                [[unroll]] for (uint j = 0u; j < FM; j++)
                    acc[i * FM + j] = coopMatMulAdd(fa[(kk % AH) * FN + i], fb[j], acc[i * FM + j]);
        }
        if (s + 1u < NSLAB) {
            barrier();
            STORE_W(0u);
            barrier();
        }
    }

"#;

/// Waves without a row leave: nothing below waits for the workgroup.
const LEAVE: &str = "    if (sgn * FN * 16u >= nrows) return;\n";

const BLOCKS: &str = r#"    CM_C acc[FN * FM];
    [[unroll]] for (uint i = 0u; i < FN * FM; i++) acc[i] = CM_C(0.0);
    CM_A fa[FN];
    CM_B fb[FM];
    for (uint s = 0u; s < COLS / 16u; s += 4u) {
        [[unroll]] for (uint kk = 0u; kk < 4u; kk++) {
            uint k = s + kk; // a constant beside the counter: the compiler folds it into the address
            [[unroll]] for (uint i = 0u; i < FN; i++)
                coopMatLoad(fa[i], XH.x, (pc.p[4] + min(n0 + (sgn * FN + i) * 16u, (live - 1u) & ~15u) * pc.p[5]) / 8u + k * 2u, pc.p[5] / 8u, gl_CooperativeMatrixLayoutRowMajor);
            [[unroll]] for (uint j = 0u; j < FM; j++)
                coopMatLoad(fb[j], WV.w, wbase / 8u + (min(r0 / 16u + sgm * FM + j, mrows / 16u - 1u) * (COLS / 16u) + k) * 32u, 2u, gl_CooperativeMatrixLayoutColumnMajor);
            [[unroll]] for (uint i = 0u; i < FN; i++)
                [[unroll]] for (uint j = 0u; j < FM; j++)
                    acc[i * FM + j] = coopMatMulAdd(fa[i], fb[j], acc[i * FM + j]);
        }
    }

"#;

/// Identifier and GLSL of a form over the resident blocks.
fn blocks_source(
    form: Form,
    format: WeightFormat,
    cols: u32,
    epilogue: &PfEpilogue,
) -> Result<(String, String)> {
    let (id, s) = pdense::source(&form.variant(), format, cols, epilogue)?;
    let cut = |s: &str, from: &str, to: &str, new: &str| -> Result<String> {
        let err = || Error::Plan(format!("dense blocks: `{from}` not found"));
        let a = s.find(from).ok_or_else(err)?;
        let b = s[a..].find(to).ok_or_else(err)? + a;
        Ok(format!("{}{new}{}", &s[..a], &s[b..]))
    };
    let s = cut(&s, "#define SA_SIZE (TN * KP4)", "#define CM_A ", "")?;
    // Nothing is staged, so there are no row distances (and nothing for `even_rows`).
    let unused = |l: &&str| !l.starts_with("#define KP4 ") && !l.starts_with("#define MP4 ");
    let s: String = s.split_inclusive('\n').filter(unused).collect();
    let s = cut(
        &s,
        "    // Global memory -> registers, slab `s`.",
        "    // Epilogue.",
        BLOCKS,
    )?;
    Ok((format!("{id}/blocks16"), s))
}

/// Identifier and GLSL of a form over the resident strips.
pub fn source(
    form: Form,
    format: WeightFormat,
    cols: u32,
    epilogue: &PfEpilogue,
) -> Result<(String, String)> {
    if matches!(form, Form::Blocks192 | Form::Blocks128) {
        return blocks_source(form, format, cols, epilogue);
    }
    let (id, s) = resident::strip_source(pdense::source(&form.variant(), format, cols, epilogue)?)?;
    let mut s = replace_once(
        &s,
        &format!("#define BAND {DENSE_BAND}u"),
        &format!("#define BAND {}u", form.band()),
        "band",
    )?;
    if form == Form::Flat {
        // Rows past the end repeat the last one; no output of theirs is
        // stored.
        for (from, to) in [
            (
                "bool ok = task < TN * (KD / 8u) && n < nrows; \\\n        uint src = ok ? SRC(n) : 0u; \\",
                "uint src = SRC(min(n, nrows - 1u)); \\",
            ),
            (
                "rxh[i_] = ok ? XH.x[xe >> 3u] : uvec4(0u);",
                "rxh[i_] = XH.x[xe >> 3u];",
            ),
            (
                "bool ok = task < TM * (KD / 8u) && r0 + r < mrows; \\",
                "uint row_ = min(r0 + r, mrows - 1u); \\",
            ),
            ("+ (r0 + r) * KD +", "+ row_ * KD +"),
            (
                "rwh[i_] = ok ? WV.w[we >> 3u] : uvec4(0u);",
                "rwh[i_] = WV.w[we >> 3u];",
            ),
        ] {
            s = replace_once(&s, from, to, "flat load")?;
        }
        return Ok((format!("{id}/flat"), s));
    }
    s = replace_once(
        &s,
        "shared f16vec4 sa[BUFS * SA_SIZE];",
        "",
        "activation buffer",
    )?;
    let err = || Error::Plan("wide dense kernel: product loop not found".into());
    let a = s.find("    CM_A fa0[FN];").ok_or_else(err)?;
    let b = s[a..].find("    // Epilogue.").ok_or_else(err)? + a;
    Ok((
        format!("{id}/direct-x"),
        format!("{}{DIRECT}{}", &s[..a], &s[b..]),
    ))
}

/// Whether a chunk of `rows` rows leaves enough of its last token tile empty for
/// [`live_source`]: a thirty-second of its rows or more.
pub fn mostly_live(form: Form, rows: u32) -> bool {
    let tile = form.variant().tn();
    form == Form::Flat || rows.next_multiple_of(tile) - rows < rows.div_ceil(32).max(32)
}

/// [`source`] of a form whose subgroups load their own activations: those past the last row
/// leave out loads and products and only take part in the barriers. The others are unchanged.
pub fn live_source(
    form: Form,
    format: WeightFormat,
    cols: u32,
    epilogue: &PfEpilogue,
) -> Result<(String, String)> {
    if form == Form::Flat {
        return Err(Error::Plan("live rows: activations are staged".into()));
    }
    let (id, mut s) = source(form, format, cols, epilogue)?;
    if matches!(form, Form::Blocks192 | Form::Blocks128) {
        let start = "    CM_C acc[FN * FM];\n";
        let s = replace_once(&s, start, &format!("{LEAVE}{start}"), "live rows")?;
        return Ok((format!("{id}/live"), s));
    }
    for (from, to) in [
        (
            "    CM_A fa[AH * FN];\n",
            "    CM_A fa[AH * FN];\n    bool rows_ = sgn * FN * 16u < nrows;\n",
        ),
        (
            "    [[unroll]] for (uint t = 0u; t + 1u < AH; t++) FETCH(t, t)\n",
            "    if (rows_) { [[unroll]] for (uint t = 0u; t + 1u < AH; t++) FETCH(t, t) }\n",
        ),
        (
            "        [[unroll]] for (uint kk = 0u; kk < KSTEPS; kk++) {\n            uint t =",
            "        if (rows_) [[unroll]] for (uint kk = 0u; kk < KSTEPS; kk++) {\n            uint t =",
        ),
    ] {
        s = replace_once(&s, from, to, "live rows")?;
    }
    Ok((format!("{id}/live"), s))
}

/// [`source`] (or [`live_source`]) for the rows from push constant 14 up to push constant 3:
/// the same tiles as in the product of the whole chunk, if the first row starts one.
pub fn from_source(
    form: Form,
    format: WeightFormat,
    cols: u32,
    epilogue: &PfEpilogue,
    live: bool,
) -> Result<(String, String)> {
    let (id, mut s) = if live {
        live_source(form, format, cols, epilogue)?
    } else {
        source(form, format, cols, epilogue)?
    };
    for (from, to) in [
        (
            "uint n0 = (band_ * BAND + inb_ % gsz_) * TN;",
            "uint n0 = (band_ * BAND + inb_ % gsz_) * TN + pc.p[14];",
        ),
        ("uint live = LIVE;", "uint live = min(LIVE, pc.p[3]);"),
    ] {
        s = replace_once(&s, from, to, "rows from")?;
    }
    Ok((format!("{id}/from"), s))
}

/// The part of a finished product of [`apply`] for the rows `[first, end)` of its chunk.
#[allow(clippy::too_many_arguments)]
pub(crate) fn stretch(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    spec: (Form, WeightFormat, u32),
    epilogue: &PfEpilogue,
    live: bool,
    whole: &Piece,
    (first, end): (u32, u32),
) -> Result<Piece> {
    let (form, format, cols) = spec;
    let v = form.variant();
    let mut piece = whole.clone();
    let Stage::Work(w) = &mut piece.stage else {
        return Err(Error::Plan("stretch of a product: no work".into()));
    };
    if !first.is_multiple_of(v.tn()) || first >= end || w.pc[3] != 0 || w.pc[14] != 0 {
        return Err(Error::Plan(format!("{}: rows {first} to {end}", w.label)));
    }
    let live = live && !mostly_live(form, end - first);
    let parts = format_args!("wide from {form:?} {format:?} {cols} {epilogue:?} {live}");
    w.pipeline = made(gpu, kernels, parts, v.subgroup, || {
        from_source(form, format, cols, epilogue, live)
    })?;
    let tiles = (end - first).div_ceil(v.tn());
    w.seconds_per_unit *= f64::from(tiles) / f64::from(w.x_groups.max(1));
    w.x_groups = tiles;
    (w.pc[3], w.pc[14]) = (end, first);
    Ok(piece)
}

/// Replaces the kernel of a finished resident product whose activations are
/// already bound as FP16. Buffers, offsets and tail parameters stay; only
/// the packed hidden rows change their stride, on both sides of the pair. `rows`: those of the
/// chunk, to leave out the empty ones ([`live_source`]).
pub(crate) fn apply(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    cost: &PfCost,
    spec: &ProdSpec,
    rows: Option<u32>,
    (blocks, cut): (bool, bool),
    pieces: &mut [Piece],
) -> Result<()> {
    let m = spec.matrix;
    let name = pdense::key(&spec.label, m.rows, m.cols);
    let Some(form) = choose(&name, m.rows, m.cols, blocks, cut) else {
        return Ok(());
    };
    let err = || Error::Plan(format!("{}: unsupported wide product", spec.label));
    let v = form.variant();
    if !compile_only() {
        let c = gpu.caps();
        // Tiles of two staged operands bound every form here.
        let shared = v.shared_bytes(&F16Kind::Dense {
            format: m.format,
            cols: m.cols,
        }) + v.subgroups() * 1024;
        if c.max_shared_memory_size < shared.min(65536)
            || c.max_work_group_invocations < v.threads()
            || c.max_work_group_size[0] < v.threads()
            || !gpu
                .subgroup_size_range()
                .is_some_and(|(lo, hi)| (lo..=hi).contains(&v.subgroup))
        {
            return Err(Error::Missing(
                "wide dense products need larger workgroups or shared storage".into(),
            ));
        }
    }
    let Some(piece) = pieces.last_mut() else {
        return Err(err());
    };
    let Stage::Work(w) = &piece.stage else {
        return Err(err());
    };
    let w = w.clone();
    let (first, second) = (
        matches!(name.as_str(), "w1" | "shared w1"),
        matches!(name.as_str(), "w2" | "shared w2"),
    );
    let x_stride = if second {
        hidden_stride(m.cols)
    } else {
        w.pc[5]
    };
    let y_stride = if first {
        hidden_stride(m.rows) / 2
    } else {
        w.pc[7]
    };
    if w.pc[1] != m.rows
        || w.pc[2] != 0
        || w.pc[8] != 0
        || !w.pc[4].is_multiple_of(8)
        || !x_stride.is_multiple_of(8)
        || first && (w.pc[7] != m.rows / 2 || spec.y_stride < y_stride)
        || second && (w.pc[5] != m.cols || spec.x_stride < x_stride / 2)
    {
        return Err(err());
    }
    let io = DenseIo {
        x: w.buffers[1],
        x_base: w.pc[4],
        x_stride,
        y: w.buffers[2],
        y_base: w.pc[6],
        y_stride,
        epi_pc: w.pc[9..14].try_into().expect("five words"),
        params: w.buffers[3],
        max_rows: spec.max_rows,
    };
    let (format, cols, epilogue) = (m.format, m.cols, &spec.epilogue);
    let live = rows.is_some_and(|rows| !mostly_live(form, rows));
    let parts = format_args!("wide {form:?} {format:?} {cols} {epilogue:?} {live}");
    let pipe = made(gpu, kernels, parts, v.subgroup, || {
        if live {
            live_source(form, format, cols, epilogue)
        } else {
            source(form, format, cols, epilogue)
        }
    })?;
    piece.stage = dense_stage(
        w.label,
        pipe,
        &v,
        w.buffers[0],
        0,
        m.rows,
        0,
        m.cols,
        cost,
        &io,
        w.barrier_before,
    );
    piece.live = Live::Fixed(m.rows.div_ceil(v.tm()));
    if let Some(e) = DENSE_WORK
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_mut(&name)
    {
        e.2 = v.name;
    }
    Ok(())
}

/// Every product of the trunk with a form: name, weight format, rows,
/// columns and tails (for filling a kernel cache).
pub fn forms(act: PfEpilogue, write: PfEpilogue) -> Vec<(Form, WeightFormat, u32, PfEpilogue)> {
    let f = WeightFormat::int_e4m4;
    let s = PfEpilogue::Store;
    vec![
        (Form::Rows256, f(4), 3072, s),
        (Form::Rows256, f(6), 3072, s),
        (Form::Rows256, f(6), 1536, s),
        (Form::Rows256, f(6), 1536, write),
        (Form::Rows256, f(5), 3072, act),
        (Form::Rows192, f(5), 4096, s),
        (Form::Rows192, f(5), 12288, write),
        (Form::Flat, f(6), 4096, s),
        (Form::Flat, f(6), 4096, write),
        (Form::Flat, f(5), 768, s),
        (Form::Flat, f(8), 3072, s),
        (Form::Flat, f(5), 3072, s),
        (Form::Blocks192, f(4), 3072, s),
        (Form::Blocks128, f(4), 3072, s),
        (Form::Blocks192, f(6), 3072, s),
        (Form::Blocks192, f(6), 1536, s),
        (Form::Blocks192, f(6), 1536, write),
        (Form::Blocks192, f(5), 4096, s),
        (Form::Blocks192, f(5), 12288, write),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_are_written_where_they_are_read() {
        let (_, cv) = pdense::weight_blocks(WeightFormat::BF16, 1536).unwrap();
        assert!(cv.contains("(j / 4u) * 32u"));
        let (m, k) = (192usize, 1536usize);
        let mut seen = vec![false; m * k];
        for r in 0..m {
            for kb in 0..k / 32 {
                let ob = ((r / 16) * (k / 16) + kb * 2) * 32 + (r % 16) * 2;
                for j in (0..8).step_by(2) {
                    let at = (ob + (j / 2) % 2 + (j / 4) * 32) * 8;
                    for h in 0..8 {
                        let c = kb * 32 + j * 4 + h;
                        // Read: block of the row and the step, 16 values per row in it.
                        let want = ((r / 16) * (k / 16) + c / 16) * 256 + (r % 16) * 16 + c % 16;
                        assert_eq!(at + h, want);
                        assert!(!std::mem::replace(&mut seen[want], true));
                    }
                }
            }
        }
        assert!(seen.iter().all(|&s| s));
        assert_eq!(
            choose("projections", 18528, 3072, true, true),
            Some(Form::Blocks128)
        );
        assert_eq!(
            choose("shared w2", 3072, 4096, true, true),
            Some(Form::Blocks192)
        );
        assert_eq!(
            choose("output-attn", 3072, 4096, true, false),
            Some(Form::Flat)
        );
        assert_eq!(
            choose("shared w1", 4096, 3072, true, false),
            Some(Form::Rows256)
        );
        assert_eq!(choose("qkv", 4608, 3072, false, false), Some(Form::Rows256));
    }

    #[test]
    fn padded_hidden_rows_stay_in_their_region() {
        for width in [4096u32, 12288] {
            let stride = hidden_stride(width);
            assert!(stride.is_multiple_of(8) && !stride.is_power_of_two());
            // Rows of words are reserved for one F32 per column.
            assert!(stride / 2 <= width);
        }
    }

    #[test]
    fn sources_keep_the_tail_of_the_staged_kernel() {
        let act = PfEpilogue::Act {
            clamp_bits: 16f32.to_bits(),
        };
        let write = PfEpilogue::Write {
            streams: 3,
            d: 3072,
            store_update: true,
        };
        let mark = "    // Epilogue.";
        let tail = |s: &str| s[s.find(mark).unwrap()..].to_owned();
        let kernels = crate::kernels::for_test("sources_keep_the_tail_of_the_staged_kernel");
        for (form, fmt, k, epi) in forms(act, write) {
            let (_, g) = source(form, fmt, k, &epi).unwrap();
            let (_, r) = pdense::source(&DENSE_WHX128, fmt, k, &epi).unwrap();
            assert_eq!(tail(&g), tail(&r));
            assert_eq!(
                g.contains("sa[at]"),
                form == Form::Flat || g.contains("STORE_X")
            );
            if let Some(kernels) = &kernels {
                spirv(kernels, &g).unwrap();
            }
            if form == Form::Flat {
                assert!(live_source(form, fmt, k, &epi).is_err());
                continue;
            }
            if matches!(form, Form::Blocks192 | Form::Blocks128) {
                assert!(!g.contains("shared f16vec4") && !g.contains("KP4") && !g.contains("MP4"));
                // With many empty rows their waves leave before the only loop, and behind the
                // last wait for the whole workgroup.
                let (id, l) = live_source(form, fmt, k, &epi).unwrap();
                assert!(id.ends_with("/live"));
                assert_eq!(l.replacen(LEAVE, "", 1), g);
                let leave = l.find(LEAVE).unwrap();
                assert!(leave < l.find("coopMatLoad(fa[i]").unwrap());
                assert!(!l[leave..].contains(" barrier();"));
                for (live, whole) in [(false, &g), (true, &l)] {
                    let (id, f) = from_source(form, fmt, k, &epi, live).unwrap();
                    assert!(id.ends_with("/from"));
                    let back = f
                        .replace("* TN + pc.p[14];", "* TN;")
                        .replace("min(LIVE, pc.p[3])", "LIVE");
                    assert_eq!(&back, whole);
                    if let Some(kernels) = &kernels {
                        spirv(kernels, &f).unwrap();
                    }
                }
                continue;
            }
            // The products keep their text; only who computes them changes.
            let (id, l) = live_source(form, fmt, k, &epi).unwrap();
            assert!(id.ends_with("/live"));
            assert_eq!(l.matches("if (rows_)").count(), 2);
            let back = l
                .replace("    bool rows_ = sgn * FN * 16u < nrows;\n", "")
                .replace("if (rows_) { [[unroll]]", "[[unroll]]")
                .replace("FETCH(t, t) }", "FETCH(t, t)")
                .replace("if (rows_) [[unroll]]", "[[unroll]]");
            assert_eq!(back, g);
            for live in [false, true] {
                let (id, f) = from_source(form, fmt, k, &epi, live).unwrap();
                assert!(id.ends_with("/from"));
                let back = f
                    .replace("* TN + pc.p[14];", "* TN;")
                    .replace("min(LIVE, pc.p[3])", "LIVE");
                assert_eq!(back, if live { l.clone() } else { g.clone() });
                // Free words: nothing else of this kernel reads them (the grouped experts,
                // left out of the text by its mode, do).
                let own = f.replace("pc.p[2] + e * pc.p[3];", "");
                assert_eq!(own.matches("pc.p[14]").count(), 1);
                assert_eq!(own.matches("pc.p[3]").count(), 1);
                if let Some(kernels) = &kernels {
                    spirv(kernels, &f).unwrap();
                }
            }
            if let Some(kernels) = &kernels {
                spirv(kernels, &l).unwrap();
            }
        }
    }

    #[test]
    fn only_chunks_with_many_empty_rows_take_the_live_kernel() {
        for (rows, live) in [
            (2, true),
            (100, true),
            (240, false),
            (533, true),
            (1058, true),
        ] {
            assert_eq!(!mostly_live(Form::Rows256, rows), live, "{rows}");
        }
        for rows in [256, 2048, 8386, 10240] {
            assert!(mostly_live(Form::Rows256, rows), "{rows}");
        }
        assert!(mostly_live(Form::Flat, 2));
    }
}
