//! Exact two- and three-row expert kernels for G-slice-128.
use super::{Error, ExpertShape, KernelSrc, Mode, Result};
use crate::variant2::expert::{down_grouped_glsl, up_t64_glsl};
fn cut<'a>(s: &'a str, tag: &str) -> Result<(&'a str, &'a str)> {
    s.split_once(tag)
        .ok_or_else(|| Error::Plan(format!("G128 code changed: {tag}")))
}
fn live(id: String, glsl: String, rows: u32) -> Result<KernelSrc> {
    match super::live::specialize(super::ExpertSource::Variant(KernelSrc { id, glsl }), rows)? {
        super::ExpertSource::Variant(k) => Ok(k),
        _ => unreachable!(),
    }
}
/// One workgroup per (item, 128 columns). The existing indirect down grid
/// cycles through experts first. The up result never leaves shared memory.
pub(super) fn joined(shape: ExpertShape, rows: u32) -> Result<KernelSrc> {
    let d = down_grouped_glsl(shape, rows, 2, 128, true, Mode::Full);
    let id = format!("expert-pair/128/prefetch/dg2/r{rows}");
    let up = up_t64_glsl(shape, rows, false, false, Mode::Full);
    let (prefix, body) = cut(&up.glsl, "void main()")?;
    let mut glsl = prefix
        .replace(&up.id, &id)
        .replace("#define LS 64\n", "#define LS 128\n")
        .replace("float h[]; } H;", "float z[]; } P;");
    glsl.push_str(&format!(
        "\n#define S 32\n#define SLICE 128\n#define DG 2\n#define NG 16\n#define SKIP 1\nshared float hs[{}];",
        rows * 128
    ));
    glsl.push_str(
        r#"
shared uint sm[4];
void main(){
 uint lid=gl_LocalInvocationID.x;
 uint lane=lid&63u;
 uint item=gl_WorkGroupID.y;
 uint sl=gl_WorkGroupID.z;
 uint tile=sl*2u+(lid>>6u);
 uint tb=pc.p[1]+item*ITEM_WORDS;
 uint wbase=T.t[tb],m=T.t[tb+1u],slot=T.t[tb+2u];
 uint c0=sl*SLICE;
 uint j=min(lid,COL_WORDS-1u);
 bool lane_on=lid<COL_WORDS;
 // Scale addresses are independent of the activation mask. Issue while
 // computing the two T64 tiles. Never touch the inactive half of a tail.
 uvec2 scales[4];
 for(uint b=0u;b<4u;b++){
   uint off=wbase+W2_CODES+(sl*4u+b)*BLOCK_WORDS;
   scales[b]=(lane_on && (2u*sl+b/2u)<T.t[pc.p[10]])?LOAD2((off>>1u)+j):uvec2(0);
 }
 if(lid<4u) sm[lid]=0u;
 barrier();
 bool enabled=tile<T.t[pc.p[10]];
 if(enabled){
"#,
    );
    let (_, rest) = cut(body, "    uint row = tile * TILE + lane;")?;
    glsl.push_str(cut(rest, "    bool nz = false;")?.0);
    glsl.push_str(
        r#"
 bool nz=false;
 for(uint n=0u;n<R;n++){
  float h=det_act(acc[n]); hs[n*SLICE+lid]=h; nz=nz||(h!=0.0);
 }
 if(nz) atomicOr(sm[lid>>5u],1u<<(lid&31u));
 }
 barrier();
 if(lid<4u){uint mw=pc.p[7]+item*MASK_WORDS+sl*4u+lid;if(mw<pc.p[9])M.m[mw]=sm[lid];}
 if(!lane_on)return;
"#,
    );
    let (_, tail) = cut(&d.glsl, "    PREC vec4 lo[R];")?;
    glsl.push_str("    PREC vec4 lo[R];");
    glsl.push_str(
        &tail
            .replace("M.m[pc.p[4] + item * MASK_WORDS + cblk]", "sm[cblk-sl*4u]")
            .replace("base + W2_CODES", "wbase + W2_CODES")
            .replace("LOAD2((bb >> 1u) + j)", "scales[cblk-sl*4u]")
            .replace("pc.p[3] + ((slot", "pc.p[6] + ((slot")
            .replace("<= pc.p[5]", "<= pc.p[8]"),
    );
    live(id, glsl, rows)
}
/// The pair for up to eight rows of an expert, four at a time. With rows of
/// different conversations most experts serve one or two rows; registers for
/// eight would cost every one of them. A fifth row reads the record again.
pub(super) fn joined_wide(shape: ExpertShape) -> Result<KernelSrc> {
    let k = joined(shape, 4)?;
    let id = format!("{}/x2", k.id);
    let mut glsl = k.glsl.replace(&k.id, &id);
    for (from, to, n) in [
        (
            "m=T.t[tb+1u],slot=T.t[tb+2u];",
            "m=min(4u,T.t[tb+1u]-OFF),slot=T.t[tb+2u]+OFF;",
            4,
        ),
        ("T.t[tb + 4u + n]", "T.t[tb + 4u + OFF + n]", 4),
        (
            "M.m[mw]=sm[lid];",
            "M.m[mw]=(OFF==0u?0u:M.m[mw])|sm[lid];",
            4,
        ),
        ("void run4(", "void run4(", 1),
        ("void main(){\n uint m=", "void main(){\n uint total=", 1),
        (
            "ITEM_WORDS+1u];\n if(m==1u)",
            "ITEM_WORDS+1u];\n for(OFF=0u;OFF<total;OFF+=4u){\n uint m=min(4u,total-OFF);\n if(m==1u)",
            1,
        ),
        (" run4();\n}\n", " run4();\n barrier();\n }\n}\n", 1),
        ("shared uint sm[4];", "shared uint sm[4];\nuint OFF;", 1),
    ] {
        if glsl.matches(from).count() != n {
            return Err(Error::Plan(format!("expert pair changed: {from}")));
        }
        glsl = glsl.replace(from, to);
    }
    Ok(KernelSrc { id, glsl })
}
/// Count exactly the mask words written by this item instead of rescanning H.
pub(super) fn stats(shape: ExpertShape) -> Result<KernelSrc> {
    let k = super::StatsKey { shape, skip: true }.src();
    let id = format!("{}/mask", k.id);
    let (head, tail) = cut(&k.glsl, "        uint bits = 0u;")?;
    let (_, tail) = cut(tail, "#else\n        uint bits = 0xFFFFFFFFu;")?;
    let glsl=format!("{head}        uint bits=M.m[pc.p[5]+item*(HIDDEN/32u)+b];\n#else\n        uint bits = 0xFFFFFFFFu;{tail}").replace(&k.id,&id);
    Ok(KernelSrc { id, glsl })
}

pub(crate) fn enabled(
    k: crate::kernel_choice::ExpertKernel,
    s: ExpertShape,
    stage: u32,
    skip: bool,
) -> bool {
    k.weave
        && skip
        && (stage == 2 || (stage == 3 && k.live_three) || (stage >= 4 && k.wide_rows))
        && (s.latent, s.hidden, s.top_k) == (768, 4096, 10)
}
/// Keep the down grid, its Z bound and its indirect argument. The fused
/// kernel instead takes its latent input, stride and mask bounds from up.
pub(super) fn combine(stages: &mut Vec<crate::seq::Stage>, up_args: u32) -> Result<()> {
    use crate::seq::Stage::Indirect;
    let [_, Indirect { work: up, .. }, Indirect { work: down, .. }] = stages.as_mut_slice() else {
        return Err(Error::Plan("unexpected expert stages".into()));
    };
    down.label.clone_from(&up.label);
    down.buffers[1] = up.buffers[1];
    let z_words = down.pc[5];
    down.pc = up.pc;
    down.pc[8] = z_words;
    down.pc[10] = up_args;
    down.seconds_per_unit += up.seconds_per_unit;
    stages.remove(1);
    Ok(())
}
/// The pair reads RL, w1 reads the normed input and writes hidden; those
/// regions do not alias. Stats uses only tables and masks; w2 uses hidden
/// and shared. Every consumer retains its full barrier. Leave dual or
/// segmented products in the original order.
pub(crate) fn schedule(
    stages: &mut [crate::seq::Stage],
    r: &crate::moe_block::MoeRegions,
    rows: u32,
) {
    use crate::seq::Stage::{Fill, Indirect, Work};
    let [
        Work(_),
        Work(w1),
        Fill { .. },
        Indirect { work: pair, .. },
        Work(stats),
        Work(mix),
        Work(w2),
        Work(post),
    ] = stages
    else {
        return;
    };
    let end = |(base, stride): (u32, u32)| u64::from(base) + u64::from(rows) * u64::from(stride);
    if !w1.label.contains(" shared w1 ")
        || !w2.label.contains(" shared w2 ")
        || !pair.barrier_before
        || !stats.barrier_before
        || !mix.barrier_before
        || !post.barrier_before
        || (end(r.hidden) > u64::from(r.rl.0) && end(r.rl) > u64::from(r.hidden.0))
    {
        return;
    }
    w1.barrier_before = false;
    w2.barrier_before = false;
    // read, clear, (pair | w1), (statistics | w2), mix, write.
    stages[1..4].rotate_left(1);
    stages.swap(5, 6);
}

#[cfg(test)]
mod weave_tests {
    use super::*;
    use crate::{expert::ExpertPlan, kernel_choice::expert_variant};
    #[test]
    fn weave_sources() -> Result<()> {
        let shape = ExpertShape {
            latent: 768,
            hidden: 4096,
            top_k: 10,
        };
        let stock = expert_variant("t64+dg2-live-mix")?;
        let opt = expert_variant("t64+dg2-live-mix-weave")?;
        assert_eq!(stock.layout(), opt.layout());
        assert_eq!(stock.variant, opt.variant);
        for n in [1, 2, 3, 4, 8] {
            let src = |k, skip| {
                super::super::expert_sources(k, shape, n, ExpertPlan::DEFAULT, skip, true)?.glsl()
            };
            assert_eq!(src(stock, false)?, src(opt, false)?);
            let a = src(stock, true)?;
            let b = src(opt, true)?;
            if n == 2 {
                assert_ne!(a, b);
                assert!(
                    b[1].contains("#define LS 128\n")
                        && b[1].contains("scales[cblk-sl*4u]")
                        && b[1].contains("pc.p[8]")
                );
                assert!(b.last().unwrap().contains("M.m[pc.p[5]"));
            } else {
                assert_eq!(a, b);
            }
        }
        // The three-row choice adds stage three and leaves every other stage alone.
        let old = expert_variant("t64+dg2-live-mix-r3")?;
        let three = expert_variant("t64+dg2-live-mix-weave-r3")?;
        assert_eq!(old.layout(), three.layout());
        for n in [1, 2, 3, 4, 8] {
            let src = |k| {
                super::super::expert_sources(k, shape, n, ExpertPlan::DEFAULT, true, true)?.glsl()
            };
            let c = src(three)?;
            match n {
                2 => assert_eq!(c, src(opt)?),
                3 => {
                    assert_ne!(c, src(old)?);
                    assert!(c[1].contains("shared float hs[384];") && c[1].contains("run3()"));
                    assert!(c[1].contains("expert-pair/128/prefetch/dg2/r3/live-3"));
                }
                _ => assert_eq!(c, src(old)?),
            }
        }
        Ok(())
    }

    /// Four and eight rows: other stages keep their sources, and every kernel
    /// translates.
    #[test]
    fn wide_sources() -> Result<()> {
        let mut kernels = crate::kernels::for_test("wide_sources");
        let shape = ExpertShape {
            latent: 768,
            hidden: 4096,
            top_k: 10,
        };
        let three = expert_variant("t64+dg2-live-mix-weave-r3")?;
        let wide = expert_variant("t64+dg2-live-mix-weave-wide")?;
        assert_eq!(three.layout(), wide.layout());
        for n in [1, 2, 3, 4, 8] {
            let src = |k| {
                super::super::expert_sources(k, shape, n, ExpertPlan::DEFAULT, true, true)?.glsl()
            };
            let (a, b) = (src(three)?, src(wide)?);
            assert_eq!(a == b, n < 4);
            if n >= 4 {
                assert!(b[1].contains("run4()") && !b[1].contains("run5()"));
                assert_eq!(n == 8, b[1].contains("OFF+=4u"));
                if let Some(kernels) = &mut kernels {
                    kernels.compiler.spirv(&b[1])?;
                }
            }
        }
        Ok(())
    }
}
