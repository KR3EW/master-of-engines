//! Address-only adapter between device-f16 loads and T64/DG2 write records.
use super::*;
// Single-source integer offsets for the CPU check and GLSL. Word offsets
// exclude the start of the corresponding projection. No padding in this shape.
macro_rules! address {
    ($name:ident,$glsl:ident,($($arg:ident),+),$expr:expr) => {
        #[cfg(test)]
        fn $name($($arg:u32),+) -> u32 { $expr }
        const $glsl: &str=concat!("uint ", stringify!($name),"(",$("uint ",stringify!($arg),",",)+"uint unused_) { return ",stringify!($expr),"; }\n");
    }
}
address!(
    up_code,
    UC,
    (row, k, w),
    row / 64 * 6528 + k / 4 * 1088 + (k % 4 * 64 + row % 64) * 4 + w
);
address!(
    up_scale,
    US,
    (row, k),
    row / 64 * 6528 + k / 4 * 1088 + 1024 + row % 64
);
address!(
    down_code,
    DC,
    (c, j),
    c / 32 * 3264 + 192 + c % 32 / 2 * 192 + j * 2 + c % 2
);
address!(down_scale, DS, (c, j), c / 32 * 3264 + 2 * j);

/// The sole additional record layout admitted for prefill.
pub fn accepts(shape: &ExpertShape, layout: moe_twin::variant2::Layout) -> bool {
    use moe_twin::variant2::{DownLayout, UpLayout};
    layout.up == UpLayout::T64
        && layout.down == DownLayout::Grouped(2)
        && (shape.latent, shape.hidden, shape.top_k) == (768, 4096, 10)
}
/// Use the same bits and reductions; change only the four address expressions.
pub fn source(v: &F16Variant, shape: &ExpertShape, up: bool) -> Result<(String, String)> {
    if (shape.latent, shape.hidden, shape.top_k) != (768, 4096, 10) {
        return Err(Error::Plan("unsupported T64/DG2 shape".into()));
    }
    let (id, mut src) = expert_glsl(v, shape, up)?;
    let tagged = format!("{id}/t64-dg2");
    src = src.replacen(&id, &tagged, 1);
    let at = src
        .find("void main()")
        .ok_or_else(|| Error::Plan("missing grouped entry".into()))?;
    if up {
        src.insert_str(at, &[UC, US].concat());
    } else {
        src.insert_str(at, &[DC, DS].concat());
    }
    let loads = if up {
        [
            (
                "W.w[cb + kb * BITS + b_]",
                "W.w[wbase + up_code(r0+r,kb,b_,0u)]",
            ),
            (
                "BLOCK_SCALE(cb + CODE_WORDS, kb)",
                "e8m0((W.w[wbase+up_scale(r0+r,kb,0u)] >> ((kb&3u)*8u)) & 255u)",
            ),
        ]
    } else {
        [
            (
                "wbase + W2_CODES + col * COL_WORDS + j",
                "wbase + W2_CODES + down_code(col,j,0u)",
            ),
            (
                "wbase + W2_SCALES + (col / 32u) * SBLK_WORDS + 2u * j",
                "wbase + W2_CODES + down_scale(col,j,0u)",
            ),
        ]
    };
    for (from, to) in loads {
        if src.matches(from).count() != 1 {
            return Err(Error::Plan(format!("expected one grouped load: {from}")));
        }
        src = src.replace(from, to);
    }
    Ok((tagged, src))
}

/// Read the writer's T64/DG2 records with paired prompt products. The
/// cooperative multiply, scale byte selection and reduction order are unchanged.
pub fn pair_source(
    shape: ExpertShape,
    up: bool,
    packed: bool,
    fast: bool,
) -> Result<(String, String)> {
    grouped(pair::source_variant(shape, up, packed, fast)?)
}

pub fn vector_source(shape: ExpertShape, up: bool) -> Result<(String, String)> {
    grouped(pair::vector::source(shape, up)?)
}

/// FP16 values from one packed inner row of a pair to the next with [`spaced`]. Rows of 4096 are
/// 8 KiB apart, so that all rows of a tile fall into the same few places of the cache.
pub const SPACED_ROW: u32 = 4096 + 384;

/// Fewest pairs a buffer has with [`spaced`].
pub const SPACED_PAIRS: u32 = 570;

/// First value of the packed inner rows with [`spaced`] for a buffer of `pairs` rows. The buffer
/// has two values per element and the rows end with it; before them is still the place of the
/// unpacked rows a check asks for (at most 256).
pub fn spaced_base(pairs: u32) -> u32 {
    pairs * (2 * 4096 - SPACED_ROW)
}

/// The kernels of [`vector_source`] with [`SPACED_ROW`] between the packed inner rows: written by
/// the up-projection, read by the down-projection. The same values, elsewhere.
pub fn spaced((id, src): (String, String), up: bool) -> Result<(String, String)> {
    let (from, to) = if up {
        (
            "YU.u[(pc.p[7]*MROWS + dst) >> 1u]",
            format!(
                "YU.u[(pc.p[7]*{}u + (p0 + tok + t)*{SPACED_ROW}u + row + z%16u) >> 1u]",
                spaced_base(1)
            ),
        )
    } else {
        (
            "(p0 + (n)) * COLS + (k0)",
            format!("(p0 + (n)) * {SPACED_ROW}u + (k0)"),
        )
    };
    if src.matches(from).count() != 1 {
        return Err(Error::Plan(format!("expected one inner row: {from}")));
    }
    Ok((format!("{id}/spaced"), src.replacen(from, &to, 1)))
}

/// The up-projection of [`spaced`] with its first row where push constant 6 says, instead of
/// behind the place of the unpacked rows. The down-projection has a push constant for it anyway.
pub fn spaced_low((id, src): (String, String)) -> Result<(String, String)> {
    let from = format!("YU.u[(pc.p[7]*{}u + ", spaced_base(1));
    if src.matches(&from).count() != 1 {
        return Err(Error::Plan(format!("expected one inner row: {from}")));
    }
    let src = src.replacen(&from, "YU.u[(pc.p[6] + ", 1);
    // The audit copy would overlap the packed rows. Keep it out of the compact kernel
    // even if the caller were to pass a nonzero audit count.
    let audit = "if (p0 + tok + t < pc.p[11]) { Y.f[dst]=v.x; Y.f[dst+1u]=v.y; }";
    if src.matches(audit).count() != 1 {
        return Err(Error::Plan("expected one inner row audit copy".into()));
    }
    Ok((format!("{id}/low"), src.replacen(audit, "", 1)))
}

fn grouped((id, mut src): (String, String)) -> Result<(String, String)> {
    let at = src
        .find("void main()")
        .ok_or_else(|| Error::Plan("missing paired entry".into()))?;
    src.insert_str(at, &[UC, US, DC, DS].concat());
    // KDW is 32 columns. Each block consumes four code words per row.
    for (from, to, count) in [
        (
            "(wr)+CODE_WORDS+((blk)>>2u)",
            "wbase+up_scale(row_,(blk),0u)",
            2,
        ),
        (
            "wr_ + (((b) * KDW) >> 3u) + CODE_AT(t)",
            "wbase + up_code(row_,(b),CODE_AT(t),0u)",
            1,
        ),
        ("col_ * COL_WORDS + m8_", "down_code(col_,m8_,0u)", 1),
        (
            "W2_SCALES + (((b) * KDW) / 32u + q) * SBLK_WORDS + 2u * m8_",
            "W2_CODES + down_scale((b)*KDW+q*32u,m8_,0u)",
            1,
        ),
    ] {
        if src.matches(from).count() != count {
            return Err(Error::Plan(format!("unexpected paired load: {from}")));
        }
        src = src.replace(from, to);
    }
    Ok((format!("{id}/t64-dg2"), src))
}

/// What shapes the kernels of the pair `h128v` besides its record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Form {
    /// [`spaced`].
    pub space: bool,
    /// [`pair::shape::lean`].
    pub lean: bool,
    /// The outputs as halves ([`crate::prefill::half::expert_down`]).
    pub half: bool,
    /// The first activations in blocks ([`pair::blocks`]).
    pub blocks: bool,
    /// The packed inner rows alone in their buffer ([`InnerRows`]).
    pub compact: bool,
}

/// Where the packed inner rows lie in the buffer between the two products of the pair `h128v`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InnerRows {
    /// Words of the buffer without the error flag behind them.
    pub words: u64,
    /// Push constant 6 of the first product.
    pub up: u32,
    /// Push constant 4 of the second product: the first value it reads.
    pub down: u32,
}

impl InnerRows {
    /// For a buffer of `pairs` rows. Usually it has two words for every two values, and the packed
    /// rows end with it. With `compact` it has one, and they begin with it.
    pub fn of(pairs: u32, space: bool, compact: bool) -> InnerRows {
        let base = if space {
            spaced_base(pairs)
        } else {
            pairs * 4096
        };
        if !compact {
            return InnerRows {
                words: u64::from(pairs) * 4096,
                up: 0,
                down: base,
            };
        }
        InnerRows {
            words: Self::compact_words(u64::from(pairs), space),
            // Without spare values the first product adds `base` to this: the sum of unsigned
            // numbers wraps around to the first word, so the kernel is the usual one.
            up: if space { 0 } else { base.wrapping_neg() },
            down: 0,
        }
    }

    /// Words of the buffer with `compact`.
    pub fn compact_words(pairs: u64, space: bool) -> u64 {
        pairs * u64::from(if space { SPACED_ROW } else { 4096 }) / 2
    }

    /// Tells the first product where it writes.
    pub fn write_at(&self, pc: &mut [u32; crate::device::PC_WORDS]) {
        pc[6] = self.up;
    }

    /// Tells the second product where it reads.
    pub fn read_at(&self, pc: &mut [u32; crate::device::PC_WORDS]) {
        pc[4] = self.down;
    }
}

/// A kernel of the pair `h128v` for the records of the writer.
pub fn formed(shape: ExpertShape, up: bool, form: Form) -> Result<(String, String)> {
    let mut code = vector_source(shape, up)?;
    if form.space {
        code = spaced(code, up)?;
        if form.compact && up {
            code = spaced_low(code)?;
        }
    }
    if form.lean {
        code = pair::shape::shaped(code, up, pair::shape::lean(up))?;
    }
    if form.half && !up {
        code = crate::prefill::half::expert_down(code)?;
    }
    if form.blocks && up {
        code = pair::blocks::up(code)?;
    }
    Ok(code)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn pair_pipelines(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    shape: ExpertShape,
    packed: bool,
    fast: bool,
    vector: bool,
    form: Form,
) -> Result<(PipelineId, PipelineId)> {
    if form != Form::default() && !vector {
        return Err(Error::Plan(
            "spaced or compact inner rows, the lean schedule, halves and blocks need the pair h128v"
                .into(),
        ));
    }
    if vector {
        pair::vector::check_device(gpu)?;
    } else {
        pair::check_device(gpu, packed)?;
    }
    let mut make = |up| {
        let parts = format_args!("record pair {up} {shape:?} {packed} {fast} {vector} {form:?}");
        made(gpu, kernels, parts, 32, || {
            if vector {
                formed(shape, up, form)
            } else {
                pair_source(shape, up, packed, fast)
            }
        })
    };
    Ok((make(true)?, make(false)?))
}

pub(crate) fn pipelines(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    shape: &ExpertShape,
    v: &F16Variant,
) -> Result<(PipelineId, PipelineId)> {
    ensure_deterministic(gpu, kernels)?;
    let mut build = |up| {
        let parts = format_args!("record {up} {v:?} {shape:?}");
        made(gpu, kernels, parts, v.subgroup, || source(v, shape, up))
    };
    Ok((build(true)?, build(false)?))
}
#[cfg(test)]
mod tests {
    use super::*;
    use moe_twin::variant2::*;

    const NANO: ExpertShape = ExpertShape {
        latent: 768,
        hidden: 4096,
        top_k: 10,
    };

    /// The value of an integer expression of a shader, modulo 2^32 as there.
    fn value(text: &str, names: &[(&str, u32)]) -> u32 {
        /// Operators by how strongly they bind.
        const LEVELS: [&[&str]; 3] = [&[">>"], &["+"], &["*", "%"]];
        fn level(words: &mut &[String], names: &[(&str, u32)], at: usize) -> u32 {
            if at == LEVELS.len() {
                let (word, rest) = words.split_first().expect("a value");
                *words = rest;
                if word == "(" {
                    let v = level(words, names, 0);
                    assert_eq!(words[0], ")");
                    *words = &words[1..];
                    return v;
                }
                let name = names.iter().find(|n| n.0 == word).map(|n| n.1);
                let number = || word.trim_end_matches('u').parse().ok();
                return name.or_else(number).unwrap_or_else(|| panic!("{word}"));
            }
            let mut v = level(words, names, at + 1);
            while let Some(op) = words.first().filter(|w| LEVELS[at].contains(&w.as_str())) {
                let op = op.clone();
                *words = &words[1..];
                let b = level(words, names, at + 1);
                v = match op.as_str() {
                    ">>" => v >> b,
                    "+" => v.wrapping_add(b),
                    "*" => v.wrapping_mul(b),
                    _ => v % b,
                };
            }
            v
        }
        let mut spread = text.replace(">>", " >> ");
        for c in ["(", ")", "+", "*", "%"] {
            spread = spread.replace(c, &format!(" {c} "));
        }
        let words: Vec<String> = spread.split_whitespace().map(str::to_owned).collect();
        let mut left = &words[..];
        let v = level(&mut left, names, 0);
        assert!(left.is_empty(), "{text}: {left:?}");
        v
    }

    /// The text between two marks that occur once.
    fn between<'a>(s: &'a str, from: &str, to: &str) -> &'a str {
        assert_eq!(s.matches(from).count(), 1, "{from}");
        let rest = &s[s.find(from).unwrap() + from.len()..];
        &rest[..rest.find(to).unwrap()]
    }

    /// Word the first product writes values `col` and `col + 1` of pair `p0 + n` to.
    fn written(s: &str, pairs: u32, rows: InnerRows, (p0, n): (u32, u32), col: u32) -> u32 {
        let mut pc = [0; crate::device::PC_WORDS];
        rows.write_at(&mut pc);
        let mut names = vec![
            ("pc.p[6]", pc[6]),
            ("pc.p[7]", pairs),
            ("MROWS", 4096),
            ("p0", p0),
            ("tok", n / 16 * 16),
            ("t", n % 16),
            ("row", col / 16 * 16),
            ("z", n % 16 * 16 + col % 16),
        ];
        names.push(("ob", value(between(s, "uint ob = ", ";"), &names)));
        names.push(("dst", value(between(s, "uint dst = ", ";"), &names)));
        let at = between(s, "YU.u[(", "] = packFloat2x16(f16vec2(v));");
        value(&format!("({at}"), &names)
    }

    /// Word the second product reads the same two values from.
    fn read(s: &str, rows: InnerRows, (p0, n): (u32, u32), col: u32) -> u32 {
        let mut pc = [0; crate::device::PC_WORDS];
        rows.read_at(&mut pc);
        let names = [
            ("pc.p[4]", pc[4]),
            ("COLS", 4096),
            ("p0", p0),
            ("n", n),
            ("k0", col / 64 * 64),
            ("q", col % 64 / 8),
        ];
        assert!(s.contains("uvec4 a_ = (n) < nrows ? XH.x[h_ >> 3u] : uvec4(0u);"));
        let h = value(
            &format!("pc.p[4] {}", between(s, "uint h_ = pc.p[4]", ";")),
            &names,
        );
        assert_eq!(h % 8, 0);
        h / 8 * 4 + col % 8 / 2
    }

    fn forms() -> impl Iterator<Item = Form> {
        (0..16u32).map(|bits| Form {
            space: bits & 1 != 0,
            lean: bits & 2 != 0,
            half: bits & 4 != 0,
            blocks: bits & 8 != 0,
            compact: false,
        })
    }

    /// The addresses of the shaders themselves: both products mean the same word, no two rows
    /// share one, and the last row ends in front of the error flag. The compact buffer has every
    /// row the same distance from its old place.
    #[test]
    fn compact_inner_rows_are_read_where_they_are_written() {
        for form in forms() {
            let compact = Form {
                compact: true,
                ..form
            };
            let old = [true, false].map(|up| formed(NANO, up, form).unwrap().1);
            let new = [true, false].map(|up| formed(NANO, up, compact).unwrap().1);
            let row = if form.space { SPACED_ROW } else { 4096 };
            // The smallest capacity, the one of a chunk with its rest, and the largest.
            for pairs in [640, 107_520, pair::MAX_ROWS * 10] {
                let was = InnerRows::of(pairs, form.space, false);
                let is = InnerRows::of(pairs, form.space, true);
                assert_eq!(was.words, u64::from(pairs) * 4096);
                assert_eq!(is.words, u64::from(pairs) * u64::from(row) / 2, "{form:?}");
                let moved = was.down / 2;
                for (p0, rows) in [
                    (0, 1),
                    (0, 128),
                    (300, 17),
                    (pairs - 128, 128),
                    (pairs - 1, 1),
                ] {
                    for n in [0, rows / 2, rows - 1] {
                        for col in [0, 2, 14, 16, 62, 64, 2046, 4080, 4094] {
                            let at = (p0, n);
                            let w = written(&new[0], pairs, is, at, col);
                            assert_eq!(w, (p0 + n) * row / 2 + col / 2, "{compact:?}");
                            assert_eq!(w, read(&new[1], is, at, col), "{compact:?}");
                            assert!(u64::from(w) < is.words);
                            let before = written(&old[0], pairs, was, at, col);
                            assert_eq!(before, read(&old[1], was, at, col));
                            assert_eq!(before, w + moved);
                            // The place of one buffer with the other one is noticed.
                            assert_ne!(w, read(&new[1], was, at, col));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn packed_pair_sources() {
        let shape = ExpertShape {
            latent: 768,
            hidden: 4096,
            top_k: 10,
        };
        for up in [false, true] {
            let (id, s) = vector_source(shape, up).unwrap();
            assert!(id.starts_with("pf16/pair/h128v/") && id.ends_with("/t64-dg2"));
            assert!(s.contains("up_code(row_") && s.contains("down_code(col_"));
            // Written and read at the same distance, up to the end of the buffer and not beyond.
            let (id, s) = spaced((id, s), up).unwrap();
            assert!(id.ends_with("/spaced") && s.contains("*4480u") | s.contains("* 4480u"));
            for pairs in [SPACED_PAIRS, 10 * 12_800] {
                assert_eq!(spaced_base(pairs) + pairs * SPACED_ROW, pairs * 2 * 4096);
                assert!(256 * 2 * 4096 <= spaced_base(pairs));
                assert!(spaced_base(pairs).is_multiple_of(8) && SPACED_ROW.is_multiple_of(8));
            }
        }
        for (packed, fast) in [(false, false), (true, false), (true, true)] {
            for up in [false, true] {
                let (id, source) = pair_source(shape, up, packed, fast).unwrap();
                assert!(id.ends_with("/t64-dg2"));
                assert!(!source.contains("(wr)+CODE_WORDS"));
                assert!(!source.contains("col_ * COL_WORDS"));
                assert!(source.contains("up_code(row_"));
                assert!(source.contains("down_code(col_"));
            }
        }
    }

    /// The compact buffer takes a kernel of its own only beside the spare values, only for the
    /// first product. It moves the packed rows and omits the overlapping audit copy.
    #[test]
    fn compact_inner_rows_change_one_address_of_one_kernel() {
        let kernels = crate::kernels::for_test("compact inner rows");
        for form in forms() {
            let compact = Form {
                compact: true,
                ..form
            };
            assert_eq!(
                formed(NANO, false, form).unwrap(),
                formed(NANO, false, compact).unwrap()
            );
            let (old, new) = (
                formed(NANO, true, form).unwrap(),
                formed(NANO, true, compact).unwrap(),
            );
            if !form.space {
                assert_eq!(old, new);
                continue;
            }
            assert_eq!(new.0, old.0.replacen("/spaced", "/spaced/low", 1));
            let [low, high] = ["YU.u[(pc.p[6] + (", "YU.u[(pc.p[7]*3712u + ("];
            let audit = "if (p0 + tok + t < pc.p[11]) { Y.f[dst]=v.x; Y.f[dst+1u]=v.y; }";
            assert!(old.1.contains(audit));
            assert!(!new.1.contains("Y.f[dst]"));
            assert_eq!(new.1.replace(low, high), old.1.replace(audit, ""));
            if let Some(kernels) = &kernels {
                spirv(kernels, &new.1).unwrap();
            }
        }
        // Nothing to move without the spare values.
        assert!(spaced_low(vector_source(NANO, true).unwrap()).is_err());
    }

    #[test]
    fn full_record_matches_twin() {
        let s = ExpertShape {
            latent: 768,
            hidden: 4096,
            top_k: 10,
        };
        for row in 0..s.hidden {
            for k in 0..s.latent / 32 {
                for w in 0..4 {
                    assert_eq!(up_code(row, k, w), t64_code(s, row, k, w));
                }
                assert_eq!(up_scale(row, k), t64_scale(s, row, k / 4));
            }
        }
        for c in 0..s.hidden {
            for j in 0..s.latent / 8 {
                assert_eq!(
                    down_code(c, j) + s.w2_code_offset(),
                    grouped_code(s, 2, c, j)
                );
                assert_eq!(
                    down_scale(c, j) + s.w2_code_offset(),
                    grouped_scale(s, c / 32, 2 * j)
                );
            }
        }
        for up in [false, true] {
            let (id, g) = source(&EXPERT, &s, up).unwrap();
            assert!(g.contains(&id));
        }
    }
}
