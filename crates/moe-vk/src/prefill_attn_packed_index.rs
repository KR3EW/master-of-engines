//! One bit-preserving transpose per chunk. Keep the existing tiled score
//! expression, including all four interleaved partial sums and the entire
//! radix threshold / position-order tie break downstream.
use super::*;

pub(crate) fn enabled(p: Products) -> bool {
    p == Products::Packed(packed::WIDE)
}

pub(super) fn transpose(key: &UnionKey) -> Result<(String, String)> {
    let s = key.shape;
    if !s.idx_dim.is_multiple_of(4)
        || packed::bytes(key, &Products::Packed(packed::WIDE)) >= 1u64 << 32
    {
        return Err(Error::Plan("index transpose layout".into()));
    }
    let id = format!(
        "pf16/index-transpose/{}-{}-{}",
        s.idx_dim, s.head_dim, key.context
    );
    let mut g = header(256, true, &id);
    def(&mut g, "N", key.context);
    def(&mut g, "D4", s.idx_dim / 4);
    def(&mut g, "OFFSET", key.context * (s.head_dim / 4));
    g.push_str(
        r#"
layout(std430,set=0,binding=1) writeonly buffer Out {uvec4 a[];} dst;
layout(std430,set=0,binding=3) readonly buffer InKeys {uvec4 a[];} src;
shared uvec4 slab[16][17];
void main() {
    uint count = min(N,pc.p[5]+LIVE);
    uint first = 16u * (FIRST + gl_WorkGroupID.y + pc.p[15]);
    uint col = gl_WorkGroupID.x * 16u;
    uint x = gl_LocalInvocationID.x % 16u;
    uint y = gl_LocalInvocationID.x / 16u;
    if (first+y<count && col+x<D4) slab[y][x]=src.a[(first+y)*D4+col+x];
    barrier();
    if (first+x<count && col+y<D4) dst.a[OFFSET+(col+y)*N+first+x]=slab[x][y];
}
"#,
    );
    Ok((id, g))
}

pub(super) fn score(k: &PfAttnKey) -> Result<(String, String)> {
    let id = format!("{}/column", k.id());
    let s = replace_once(
        &k.glsl()?,
        "MRV.v[(s * DI >> 2u) + j]",
        "MRV.v[(DA / 4u + j) * LCAP + s]",
        "column keys",
    )?;
    Ok((id.clone(), s.replacen(&k.id(), &id, 1)))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    key: &UnionKey,
    sk: &PfAttnKey,
    b: &UnionBufs,
    mut buffers: [BufferId; 5],
    pc: [u32; PC_WORDS],
    rows: u32,
    cost: &PfCost,
) -> Result<(Piece, PipelineId)> {
    let count = pc[5]
        .checked_add(rows)
        .ok_or_else(|| Error::Range("index rows".into()))?;
    let width = key.shape.idx_dim;
    if count > key.context
        || sk.context != key.context
        || sk.shape != key.shape
        || gpu.buffer_bytes(b.wh)? < packed::bytes(key, &Products::Packed(packed::WIDE))
        || gpu.buffer_bytes(buffers[2])? < u64::from(width) * u64::from(count) * 4
    {
        return Err(Error::Range("index transpose buffers".into()));
    }
    let mut make = |(id, g): (String, String)| gpu.pipeline(&id, &kernels.compiler.spirv(&g)?);
    let tp = make(transpose(key)?)?;
    let sp = make(score(sk)?)?;
    let n = count.div_ceil(16);
    buffers[0] = b.wh;
    let w = work(
        "index transpose".into(),
        tp,
        buffers,
        pc,
        width.div_ceil(64),
        n,
        cost.bytes(f64::from(width) * 128.),
        true,
    );
    Ok((
        Piece {
            cut: Cut::Units,
            ..Piece::plain(w, Live::Fixed(n))
        },
        sp,
    ))
}
