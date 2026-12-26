//! `prefill.expert_blocks`: the packed activations of the first expert product in blocks of
//! 16 rows by 16 columns, the order in which a matrix register takes them.
//!
//! In rows, a fragment is 16 pieces of 32 bytes that lie 1536 bytes apart: a wave touches 16 cache
//! lines and uses a quarter of each, and comes back for the next quarter after all other rows of
//! the tile. As a block it is 512 bytes in one piece, four whole lines. Only the place of a value
//! changes: the same operands, the same order of the sums, the same bits.
//!
//! The rows of a tile keep their place in the buffer as a whole. The last fragment of a tile may
//! have fewer rows; its blocks have as many rows as it has, so no tile needs more room. The rows a
//! matrix load takes beyond them are values of the same tile or the rows after it, as before, and
//! are never stored.
use super::*;

fn change(s: &mut String, old: &str, new: &str, count: usize) -> Result<()> {
    if s.matches(old).count() != count {
        return Err(Error::Plan(format!("expert blocks: {old}")));
    }
    *s = s.replace(old, new);
    Ok(())
}

/// The first product of the pair with a direct read, from blocks.
pub fn up((id, mut s): (String, String)) -> Result<(String, String)> {
    change(
        &mut s,
        "(pc.p[4]+(p0+(i)*16u)*COLS+(kabs))>>3u, COLS>>3u, gl_CooperativeMatrixLayoutRowMajor)",
        "(pc.p[4]+(p0+(i)*16u)*COLS+(kabs)*min(16u,nrows-(i)*16u))>>3u, 2u, \
         gl_CooperativeMatrixLayoutRowMajor)",
        1,
    )?;
    Ok((format!("{id}/blocks"), s))
}

/// The first product of [`super::small`], whose tiles are one fragment. The text has a version
/// of the product for each of four row counts.
pub fn small_up((id, mut s): (String, String)) -> Result<(String, String)> {
    change(
        &mut s,
        "xb[n] = (pc.p[4] + (p0 + min(n, m - 1u)) * LATENT) >> 2u;",
        "xb[n] = ((pc.p[4] + p0 * LATENT) >> 2u) + min(n, m - 1u) * 4u;",
        4,
    )?;
    change(
        &mut s,
        "uint at = q * 32u + k * 8u + j * 2u;",
        "uint at = (q * 8u + k * 2u + (j >> 1u)) * m * 4u + (j & 1u) * 2u;",
        4,
    )?;
    Ok((format!("{id}/blocks"), s))
}

/// The input gather for both: every group writes whole blocks in the order of the memory.
pub const PACK: (&str, &str) = (
    "pf16/pair/h128x/pack/blocks",
    r#"#version 450
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
layout(local_size_x=64) in;
layout(push_constant) uniform Params {uint p[16];} pc;
layout(std430,binding=0) readonly buffer Control {uint c[];};
layout(std430,binding=2) readonly buffer X {vec4 x[];};
layout(std430,binding=3) buffer Output {uint y[];};
layout(std430,binding=5) readonly buffer Routes {uint r[];};
void main(){
 uint b=pc.p[9]+4u*(c[pc.p[0]*8u+3u]+gl_WorkGroupID.y+pc.p[15]);
 uint base=r[b+1u],n=r[b+2u];
 if(n>128u || base>pc.p[7] || n>pc.p[7]-base){atomicOr(y[y.length()-1],1u);return;}
 // i counts four values in the order of the blocks.
 for(uint i=gl_WorkGroupID.x*64u+gl_LocalInvocationID.x;i<n*192u;i+=gl_NumWorkGroups.x*64u){
    uint first=i/3072u*16u;
    uint rows=min(16u,n-first);
    uint j=i%3072u;
    uint pair=base+first+j/4u%rows;
    uint row=r[pc.p[10]+pair];
    if(row>=pc.p[7]/10u){atomicOr(y[y.length()-1],2u);return;}
    vec4 v=x[(pc.p[4]+row*pc.p[5])/4u+j/(4u*rows)*4u+j%4u];
    uint dst=2u*(base*192u+i);
    // Match the matrix path's conversion, not the driver's RTZ half pack.
    y[dst]=packFloat2x16(f16vec2(v.xy));
    y[dst+1u]=packFloat2x16(f16vec2(v.zw));
 }
}
"#,
);

#[cfg(test)]
mod tests {
    use super::*;
    const NANO: ExpertShape = ExpertShape {
        latent: 768,
        hidden: 4096,
        top_k: 10,
    };

    /// Four values from the start of the tile where the gather writes number `i`: row and column.
    fn written(i: u32, n: u32) -> (u32, u32) {
        let first = i / 3072 * 16;
        let rows = 16.min(n - first);
        let j = i % 3072;
        (first + j / 4 % rows, (j / (4 * rows) * 4 + j % 4) * 4)
    }

    #[test]
    fn every_value_is_read_where_it_was_written() {
        for n in 1..=128u32 {
            let mut at = vec![u32::MAX; (n * 768) as usize];
            for i in 0..n * 192 {
                let (row, col) = written(i, n);
                for h in 0..4 {
                    let to = &mut at[((row * 768) + col + h) as usize];
                    assert_eq!(*to, u32::MAX, "written twice");
                    *to = i * 4 + h;
                }
            }
            // The matrix loads: fragment, first column, row, column in it.
            for frag in 0..n.div_ceil(16) {
                let rows = 16.min(n - frag * 16);
                for k in (0..768).step_by(16) {
                    for r in 0..rows {
                        for c in 0..16 {
                            let read = frag * 16 * 768 + k * rows + r * 16 + c;
                            assert_eq!(at[((frag * 16 + r) * 768 + k + c) as usize], read);
                        }
                    }
                    // What the load takes beyond its rows ends before it does in rows.
                    let end = frag * 16 * 768 + k * rows + 256;
                    assert!(end <= (n + 15) * 768);
                }
            }
            // The small product: pairs of four values.
            for (q, k, j) in (0..6 * 16).map(|v| (v / 16, v / 4 % 4, v % 4)) {
                for r in 0..n.min(small::ROWS).min(if n <= small::ROWS { n } else { 0 }) {
                    let read = (r * 4 + (q * 8 + k * 2 + (j >> 1)) * n * 4 + (j & 1) * 2) * 4;
                    let col = q * 128 + k * 32 + j * 8;
                    assert_eq!(at[(r * 768 + col) as usize], read);
                    assert_eq!(at[(r * 768 + col + 4) as usize], read + 4);
                }
            }
        }
    }

    #[test]
    fn only_the_place_of_the_activations_changes() {
        let lines = |a: &str, b: &str| a.lines().zip(b.lines()).filter(|(a, b)| a != b).count();
        let plain = record::vector_source(NANO, true).unwrap();
        for code in [
            plain.clone(),
            pair::shape::shaped(plain.clone(), true, pair::shape::lean(true)).unwrap(),
            record::spaced(plain.clone(), true).unwrap(),
            small::without_small(plain.clone()).unwrap(),
        ] {
            let (id, s) = up(code.clone()).unwrap();
            assert_eq!(id, format!("{}/blocks", code.0));
            assert_eq!(lines(&code.1, &s), 1);
            if let Some(kernels) = crate::kernels::for_test("expert blocks") {
                spirv(&kernels, &s).unwrap();
            }
        }
        let code = small::source(NANO, true).unwrap();
        assert_eq!(lines(&code.1, &small_up(code.clone()).unwrap().1), 8);
        // The second product does not read these values.
        assert!(small_up(small::source(NANO, false).unwrap()).is_err());
    }
}
