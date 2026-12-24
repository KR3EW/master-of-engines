//! The input product of the recurrent mixer for wide passes.
//!
//! [`super::joined_input`] loads the activations again for every two matrix
//! rows. With more rows of the pass those loads, not the weights, set the
//! time: three thousand values per matrix row and row of the pass against
//! 1.5 KB of codes. Here a wave keeps the activations of one block of columns
//! (for `part` rows of the pass) in registers and takes `tile` matrix rows
//! past them. Lanes, blocks, the order of every sum and the tree are those of
//! the joined kernel; the epilogue runs on `tile` lanes side by side.
use super::joined_input::{self, Bits};
use crate::trunkgen::quad_tile;
use crate::{
    Error, Gpu, Kernels, Result,
    seq::Stage,
    trunk::{CountSources, TrunkCtx},
    variant::rig::KernelSrc,
};

/// Shape of the tile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tile {
    /// Matrix rows a wave of 32 lanes takes.
    pub tile: u32,
    /// Rows of the pass whose activations are in registers at once.
    pub part: u32,
    /// The gate and latent rows of the MoE shortcut in the same launch.
    pub shortcut: bool,
    /// Lanes share a block in fours ([`crate::trunkgen::quad_tile`]).
    pub quad: bool,
    /// Waves of 32 lanes instead of the driver's choice: the same module, the same sums.
    pub w32: bool,
}

/// Lanes of a wave with [`Tile::w32`].
const NARROW: u32 = 32;

/// Rows of the matrix.
const MATRIX: u32 = 18528;

impl Tile {
    /// Workgroups of a strip that belong to the mixer.
    pub fn mixer(self) -> u32 {
        (MATRIX / (2 * self.tile)).div_ceil(joined_input::STRIPS)
    }
    /// Workgroups of a strip.
    pub fn width(self) -> u32 {
        self.mixer() + if self.shortcut { 40 } else { 0 }
    }
}

/// The measured tile of a row stage, if the choice asks for it: four and more
/// rows of the pass, or two and three as well. Waves of 32 lanes keep the usual tile at eight
/// rows: the one with shared blocks needs 64.
pub(crate) fn pick(
    fast: crate::variant8::FastChoice,
    rows: u32,
    shortcut: bool,
    quad: bool,
) -> Option<Tile> {
    let w32 = fast.gdp_waves32;
    let quad = quad && !w32;
    let (tile, part) = match rows {
        // One wave takes a tile, not each half of a wave one.
        quad_tile::ROWS if quad => (fast.eight_quad / 2, rows),
        // One row reads too little per code to gain; it keeps its kernel.
        2 | 3 if fast.gdp_tile_any => (8, rows),
        4 | 8 => (8, 4),
        _ => return None,
    };
    fast.gdp_tile.then_some(Tile {
        tile,
        part,
        shortcut,
        quad,
        w32,
    })
}

/// The pipeline of [`kernel`], with the waves it needs.
pub fn pipeline(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    src: &KernelSrc,
    t: Tile,
) -> Result<crate::device::PipelineId> {
    let words = kernels.compiler.spirv(&src.glsl)?;
    if t.quad {
        return gpu.pipeline_with_subgroup_size(&src.id, &words, quad_tile::WAVE);
    }
    // A device without the choice runs its own waves: the kernel takes 32 to 64 lanes and has a
    // form without waves for the rest.
    if t.w32
        && gpu
            .subgroup_size_range()
            .is_some_and(|(lo, hi)| (lo..=hi).contains(&NARROW))
    {
        return gpu.pipeline_with_subgroup_size(&format!("{}@w32", src.id), &words, NARROW);
    }
    gpu.pipeline(&src.id, &words)
}

/// The bits of the projections of a mixer without a shortcut partner, if they have the form
/// [`kernel`] reads.
pub(crate) fn fits(g: &crate::gdp::GdpMixer) -> Option<Bits> {
    Bits::of_input(g).map(|input| Bits {
        input,
        ..Bits::FAST
    })
}

/// The stages of a mixer without a shortcut partner with the tile in place of
/// its projections, and their count sources in `counts`. `None` for a matrix in
/// several parts.
pub(crate) fn replace(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    ctx: &TrunkCtx<'_>,
    counts: &mut CountSources,
    mut stages: Vec<Stage>,
    t: Tile,
    bits: Bits,
) -> Result<Option<Vec<Stage>>> {
    let [
        Stage::Work(read),
        Stage::Work(p),
        Stage::Work(state),
        Stage::Work(out),
    ] = stages.as_mut_slice()
    else {
        return Ok(None);
    };
    if p.pc[1] != MATRIX || p.pc[8] != 0 || !p.label.ends_with(" projections rows 0..") {
        return Ok(None);
    }
    let src = kernel(ctx.stage, ctx.strict, t, bits)?;
    p.pipeline = pipeline(gpu, kernels, &src, t)?;
    p.seconds_per_unit *= f64::from(p.max_units) / f64::from(joined_input::STRIPS);
    p.max_units = joined_input::STRIPS;
    p.x_groups = t.width();
    read.count_source = counts.live_rows();
    for w in [p, state, out] {
        w.count_source = counts.fixed(w.max_units);
    }
    Ok(Some(stages))
}

/// Same bindings and push constants as [`joined_input::kernel`].
pub fn kernel(rows: u32, strict: bool, t: Tile, bits: Bits) -> Result<KernelSrc> {
    if !MATRIX.is_multiple_of(2 * t.tile)
        || t.tile > 32
        || t.part == 0
        || !rows.is_multiple_of(t.part)
    {
        return Err(Error::Plan(format!(
            "mixer input tile {t:?} at {rows} rows"
        )));
    }
    let base = joined_input::kernel(rows, strict, bits)?;
    let id = format!(
        "mixer-input/r{rows}/g{}-p{}{}/strict{strict}{}{}",
        t.tile,
        t.part,
        if t.shortcut { "-joined" } else { "" },
        bits.suffix(),
        if t.quad { "/quad@w64" } else { "" }
    );
    let changed = || Error::Plan("joined input source changed".into());
    let (head, _) = base
        .glsl
        .split_once("\nvoid main() {")
        .ok_or_else(changed)?;
    let mut s = head.replace(&base.id, &id);
    s.push_str(&format!(
        "\n#define G {}\n#define PART {}\n#define PER {}u\n#define TILES {}u\n",
        t.tile,
        t.part,
        t.mixer(),
        MATRIX / (2 * t.tile)
    ));
    s.push_str("void main() {\n    uint strip=FIRST+gl_WorkGroupID.y;\n    uint x=gl_WorkGroupID.x;\n    if(strip>=32u) return;\n");
    if t.shortcut {
        s.push_str("    if(x<16u){shortcutG(strip*16u+x);return;}\n    if(x<40u){shortcutD(strip*24u+x-16u);return;}\n    x-=40u;\n");
    }
    if t.quad {
        let g = 2 * t.tile;
        s.push_str(&format!(
            "    uint unit=strip*PER+x;\n    if(x>=PER || unit>=TILES) return;\n    uint nrows={MATRIX}u;\n    uint r0=unit*{g}u;\n#undef G\n#undef NBLK\n#undef BITS\n#define G {g}\n#define NBLK 96u\n#define BITS {}u\n",
            bits.input
        ));
        s = s.replacen(
            "#version 450\n",
            &format!("#version 450\n{}", quad_tile::EXTENSIONS),
            1,
        );
        s.push_str(quad_tile::BODY);
    } else if bits.input == 4 {
        s.push_str(BODY);
    } else {
        // The text names the four words of a block of four-bit codes.
        let words = "for(uint j=0u;j<4u;j++) blk[j]=W.w[base+4u*k+j];";
        if BODY.matches(words).count() != 1 {
            return Err(changed());
        }
        let any = "for(uint j=0u;j<BITS;j++) blk[j]=W.w[base+BITS*k+j];";
        s.push_str(&BODY.replacen(words, any, 1));
    }
    s.push_str(crate::trunkgen::PROD_EPILOGUE);
    s.push_str("}\n");
    Ok(KernelSrc { id, glsl: s })
}

const BODY: &str = r#"    uint unit=strip*PER+x;
    if(x>=PER || unit>=TILES) return;
    bool waves=gl_SubgroupSize>=32u && gl_SubgroupSize<=64u;
    uint q=gl_SubgroupSize<=64u ? gl_SubgroupID*gl_SubgroupSize+gl_SubgroupInvocationID : gl_LocalInvocationID.x;
    uint lane=q&31u;
    uint r0=(unit*2u+(q>>5u))*G;
    uint m=min(max(LIVE,1u),uint(R));
    uint row=r0+lane;
    PREC float acc[R];
    // A part of the rows at a time, through the whole row product: the partial
    // sums of all rows at once would not fit the registers.
    for(uint h=0u;h<R;h+=PART) {
        PREC float sums[G*PART];
        for(uint i=0u;i<G*PART;i++) sums[i]=0.0;
        for(uint step=0u;step<3u;step++) {
            uint k=lane+(step==1u?64u:step==2u?32u:0u);
            vec4 xr[PART*8];
            for(uint n=0u;n<PART;n++) {
                uint xb=((pc.p[4]+min(h+n,m-1u)*pc.p[5])>>2u)+8u*k;
                for(uint j=0u;j<8u;j++) xr[n*8u+j]=XV.x[xb+j];
            }
            for(uint g=0u;g<G;g++) {
                uint base=pc.p[2]+(r0+g)*ROW_WORDS;
                for(uint j=0u;j<4u;j++) blk[j]=W.w[base+4u*k+j];
                PREC vec4 t[PART];
                for(uint n=0u;n<PART;n++) t[n]=vec4(0.0);
                for(uint j=0u;j<8u;j++) {
                    vec4 v=DEC4(0u,j);
                    for(uint n=0u;n<PART;n++) {
                        PREC vec4 prod=v*xr[n*8u+j];
                        t[n]+=prod;
                    }
                }
                float sc=BLOCK_SCALE(base+CODE_WORDS,k);
                for(uint n=0u;n<PART;n++) {
                    PREC float b=sc*((t[n].x+t[n].y)+(t[n].z+t[n].w));
                    PREC float term=0.0+b;
                    sums[g*PART+n]+=term;
                }
            }
        }
        // The exchange leaves the same sum in every lane of a half: additions
        // of the same pairs.
        if(waves) {
            for(uint st=16u;st>0u;st>>=1u)
                for(uint i=0u;i<G*PART;i++) sums[i]+=subgroupShuffleXor(sums[i],st);
        } else {
            for(uint g=0u;g<G;g++) {
                for(uint n=0u;n<PART;n++) sh[n*64u+q]=sums[g*PART+n];
                barrier();
                for(uint st=16u;st>0u;st>>=1u) {
                    if(lane<st) for(uint n=0u;n<PART;n++) sh[n*64u+q]+=sh[n*64u+q+st];
                    barrier();
                }
                for(uint n=0u;n<PART;n++) sums[g*PART+n]=sh[n*64u+q-lane];
                barrier();
            }
        }
        for(uint g=0u;g<G;g++) if(lane==g) for(uint n=0u;n<PART;n++) acc[h+n]=sums[g*PART+n];
    }
    if(lane>=G) return;
"#;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tiles_cover_the_matrix_once() -> Result<()> {
        let mut kernels = crate::kernels::for_test("tiles_cover_the_matrix_once");
        for (tile, part, shortcut, quad) in [
            (4, 4, true, false),
            (8, 4, true, false),
            (8, 4, false, false),
            (8, 2, true, false),
            (4, 8, true, true),
            (2, 8, true, true),
            (4, 8, false, true),
        ] {
            let t = Tile {
                tile,
                part,
                shortcut,
                quad,
                w32: false,
            };
            let tiles = MATRIX / (2 * tile);
            assert!(t.mixer() * joined_input::STRIPS >= tiles);
            assert!((t.mixer() - 1) * joined_input::STRIPS < tiles);
            for rows in [1, 2, 3, 4, 8] {
                if quad && rows != 8 {
                    continue;
                }
                let t = Tile {
                    part: t.part.min(rows),
                    ..t
                };
                if rows % t.part != 0 {
                    continue;
                }
                let needs = if quad {
                    quad_tile::NEEDS.and(joined_input::NEEDS)
                } else {
                    joined_input::NEEDS
                };
                for (input, down) in [(4, 5), (5, 8), (6, 8), (6, 5)] {
                    let k = kernel(rows, true, t, Bits { input, down })?;
                    // The width of the waves is no part of the module.
                    let narrow = kernel(rows, true, Tile { w32: true, ..t }, Bits { input, down })?;
                    assert_eq!((&k.id, &k.glsl), (&narrow.id, &narrow.glsl));
                    assert!(crate::requires::scan_glsl(&k.glsl).within(needs));
                    if let Some(kernels) = &mut kernels {
                        kernels.compiler.spirv(&k.glsl)?;
                    }
                }
            }
        }
        let odd = Tile {
            tile: 8,
            part: 3,
            shortcut: true,
            quad: false,
            w32: false,
        };
        assert!(kernel(8, true, odd, Bits::FAST).is_err());
        Ok(())
    }

    #[test]
    fn narrow_waves_keep_the_usual_tile_beside_shared_blocks() {
        let mut fast = crate::variant8::FastChoice {
            gdp_tile: true,
            gdp_tile_any: true,
            eight_quad: 8,
            ..Default::default()
        };
        let shared = pick(fast, 8, true, true).unwrap();
        assert!(shared.quad && !shared.w32);
        fast.gdp_waves32 = true;
        for rows in [2, 3, 4, 8] {
            let t = pick(fast, rows, true, rows == 8).unwrap();
            assert!(t.w32 && !t.quad);
            assert_eq!((t.tile, t.part), (8, rows.min(4)));
        }
        // One row has no tile.
        assert_eq!(pick(fast, 1, true, false), None);
    }
}
