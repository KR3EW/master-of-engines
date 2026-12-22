//! The same union lists, arithmetic and weight reduction as gather64.
//! Keep both K and V in position order. Change B's LDS layout for WV so
//! each lane fetches eight adjacent channels, not eight unrelated records.
use super::*;

pub(super) const WIDE: F16Variant = F16Variant {
    name: "pf16-dense-t128x64-sg8-whx",
    frag_m: 4,
    ..DENSE_WHX
};

pub(super) fn soft(key: &UnionKey, products: Products) -> Result<(String, String)> {
    let (id, g) = key.soft_glsl()?;
    if products != Products::Packed(WIDE) {
        return Ok((id, g));
    }
    let name = format!("{id}/heads4");
    let g = replace_once(
        &g,
        "for (uint h = 0u; h < AH; h++) {",
        "for (uint h = gl_WorkGroupID.x; h < AH; h += gl_NumWorkGroups.x) {",
        "split heads",
    )?;
    Ok((name.clone(), g.replacen(&id, &name, 1)))
}

pub(super) fn bytes(key: &UnionKey, products: &Products) -> u64 {
    if products.packs() {
        let extra = if *products == Products::Packed(WIDE) {
            key.shape.idx_dim
        } else {
            0
        };
        4 * (u64::from(key.shape.head_dim) + u64::from(extra)) * u64::from(key.context)
    } else {
        16
    }
}

pub(super) fn pack(key: &UnionKey) -> Result<(String, String)> {
    key.check()?;
    if bytes(key, &Products::Packed(DENSE_WHX)) >= 1u64 << 32 {
        return Err(Error::Plan("packed records would reach 4 GiB".into()));
    }
    let id = format!("pf16/attn-pack/{}", key.id_tail());
    let mut g = header(256, true, &id);
    key.defs(&mut g);
    def(&mut g, "CAPACITY", key.context);
    g.push_str(F2H);
    g.push_str(
        r#"
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint pos = UNIT * 16u + lane / 16u;
    uint col = gl_WorkGroupID.x * 128u + (lane % 16u) * 8u;
    if (pos >= min(CAPACITY,pc.p[5] + LIVE) || col >= KVW) return;
    uint at = pos * KVW + col;
    for(uint i = 0u; i < 8u; i += 2u) {
        uint src = pc.p[6] + at + i;
        WH.w[(at + i) / 2u] = f2h(MR.m[src]) | (f2h(MR.m[src + 1u]) << 16u);
    }
}
"#,
    );
    Ok((id, g))
}

pub(super) fn product(shape: &AttnShape, v: &F16Variant, values: bool) -> Result<(String, String)> {
    if *v != DENSE_WHX && *v != WIDE {
        return Err(Error::Plan("unsupported packed layout".into()));
    }
    let base = if values {
        *v
    } else {
        F16Variant {
            frag_m: v.frag_m,
            ..super::super::DENSE_WH
        }
    };
    let (old, mut g) = product_glsl(shape, &base, values)?;
    let id = format!("{old}/p{}/{}x{}", v.tm(), shape.heads, shape.head_dim);
    g = replace_once(
        &g,
        "// generated kernel: ",
        &format!("// generated kernel: {id} from "),
        "identity",
    )?;
    let mut rewrite = |from: &str, to: &str| -> Result<()> {
        g = replace_once(&g, from, to, "packed layout")?;
        Ok(())
    };
    let d = shape.head_dim;
    let offset = if values {
        // Decompose a task into a position and a channel pack, not a
        // channel and a position pack. The task count does not change.
        rewrite(
            "uint r = task / (KD / 8u); \\\n        uint q = task % (KD / 8u); \\\n        bool ok = task < TM",
            "uint r = task / (TM / 8u); \\\n        uint q = task % (TM / 8u); \\\n        bool ok = task < TM",
        )?;
        rewrite(
            "(buf) * SB_SIZE + (task / (KD / 8u)) * KP4 + (task % (KD / 8u)) * 2u;",
            "(buf) * SB_SIZE + (task / (TM / 8u)) * MP4 + (task % (TM / 8u)) * 2u;",
        )?;
        rewrite(
            "bool ok = task < TM * (KD / 8u) && r0 + r < mrows;",
            "bool ok = task < TM * (KD / 8u) && (s) * KD + r < ucount_ && r0 + q * 8u < mrows;",
        )?;
        rewrite("#if MODE == 2\n#define SB_SIZE", "#if 1\n#define SB_SIZE")?;
        rewrite("#if MODE == 2\n#define LOAD_B", "#if 1\n#define LOAD_B")?;
        format!(
            "T.t[wbase + (s) * KD + r] * {}u + {d}u + r0 + q * 8u",
            2 * d
        )
    } else {
        rewrite(
            "#define SRC(n) (n0 + (n))",
            &format!(
                "#define SRC(n) (((n0 + (n)) / {h}u) * {stride}u + ((n0 + (n)) % {h}u))",
                h = shape.heads,
                stride = shape.heads + 2
            ),
        )?;
        format!("T.t[wbase + r0 + r] * {}u + (s) * KD + q * 8u", 2 * d)
    };
    rewrite(
        "uint we = wbase + (r0 + r) * COLS + (s) * KD + q * 8u;",
        &format!("uint we = ok ? ({offset}) : 0u;"),
    )?;
    Ok((id, g))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_layout() {
        let key = UnionKey {
            pad: 0,
            shape: AttnShape::NANO,
            tile: 4,
            batch: 256,
            context: 18432,
        };
        let p = UnionOptions::parse("4,256,p64")
            .expect("packed switch")
            .products;
        assert_eq!(
            key.bytes_for(&p),
            key.bytes_for(&Products::GATHER64) - 16 + 18432 * 256 * 4
        );
        assert_eq!(
            UnionOptions::parse("4,256,g64").unwrap().products,
            Products::GATHER64
        );
    }
    #[test]
    fn wide_packed_layout() {
        let p = UnionOptions::parse("4,256,p128")
            .expect("packed wide")
            .products;
        assert_eq!((p.tm(), p.tn()), (128, 64));
        let Products::Packed(v) = p else {
            panic!("expected packed")
        };
        let sources = [false, true].map(|values| product(&AttnShape::NANO, &v, values).unwrap().1);
        let Some(k) = crate::kernels::for_test("wide_packed_layout") else {
            return;
        };
        for s in sources {
            super::super::super::spirv(&k, &s).unwrap();
        }
    }
    #[test]
    fn wide_includes_index_keys() {
        let key = UnionKey {
            pad: 0,
            shape: AttnShape::NANO,
            context: 18432,
            batch: 256,
            tile: 4,
        };
        assert_eq!(
            bytes(&key, &Products::Packed(WIDE)),
            18432 * (256 + 128) * 4
        );
        assert_eq!(bytes(&key, &Products::Packed(DENSE_WHX)), 18432 * 256 * 4);
    }
    #[test]
    fn compile_packed() {
        let key = UnionKey {
            pad: 0,
            shape: AttnShape::NANO,
            tile: 4,
            batch: 256,
            context: 18432,
        };
        let sources = [
            pack(&key).unwrap(),
            product(&key.shape, &DENSE_WHX, false).unwrap(),
            product(&key.shape, &DENSE_WHX, true).unwrap(),
        ];
        let Some(mut k) = crate::kernels::for_test("compile_packed") else {
            return;
        };
        for (_, src) in sources {
            k.compiler.spirv(&src).unwrap();
        }
    }
}
