//! Packed direct pair. Same global formats, new memory layout only for
//! the wave-local W2 tile. Keep the original program sources byte-stable.
use super::*;

fn change(s: &mut String, old: &str, new: &str) -> Result<()> {
    if s.matches(old).count() != 1 {
        return Err(Error::Plan(format!("expert vector template: {old}")));
    }
    *s = s.replacen(old, new, 1);
    Ok(())
}

/// Produce a kernel for the same scan/pack grid as the direct 128-row pair.
pub fn source(shape: ExpertShape, up: bool) -> Result<(String, String)> {
    let (_, mut s) = super::source_variant(shape, up, true, true)?;
    if up {
        change(&mut s, "#define PREFETCH 1", "#define PREFETCH 0")?;
        return Ok(("pf16/pair/h128v/up".into(), s));
    }
    change(
        &mut s,
        "shared float16_t sw[SGM * WSLOT_H];",
        "shared f16vec4 sw[SGM * WSLOT_H / 4u];",
    )?;
    change(
        &mut s,
        "#define WSLOT_H (FM * 16u * WSTR)",
        "#define WP (FM * 16u + 8u)\n#define WSLOT_H (KDW * WP)",
    )?;
    change(
        &mut s,
        "units = units <= 2u ? units : units <= 4u ? 4u : units <= 6u ? 6u : 8u;",
        "",
    )?;
    change(
        &mut s,
        "wslot_h + (j) * 16u * WSTR + (t) * 16u, WSTR, gl_CooperativeMatrixLayoutColumnMajor",
        "(wslot_h + (j) * 16u + (t) * 16u * WP) >> 2u, WP >> 2u, gl_CooperativeMatrixLayoutRowMajor",
    )?;
    let start = s
        .find("#define DX(v, ss)")
        .ok_or_else(|| Error::Plan("expert decoder start".into()))?;
    let end = s[start..]
        .find("\n#endif")
        .ok_or_else(|| Error::Plan("expert decoder end".into()))?;
    s.replace_range(start..start + end, DECODE);
    Ok(("pf16/pair/h128v/down".into(), s))
}

// A code word spans eight output channels of the same K row. Keep them
// contiguous in shared memory, with eight extra halves per K row. The B
// operand now loads row-major; accumulation order and DX are unchanged.
const DECODE: &str = r#"#define DX(v, ss) ((v) + ((((v) & 0x00010001u) * 0xffffu) & (ss)))
#define TAB(c, sh) mxt[((c) >> (sh)) & 255u]
#define DECODE(b) { \
    [[unroll]] for (uint j = 0u; j < FM; j++) { \
        [[unroll]] for (uint t = 0u; t < NSTEP; t++) { \
            uint c_ = cw[j * NSTEP + t]; \
            uint a0_ = sc0[SCI(j, t)]; \
            uint a1_ = sc1[SCI(j, t)]; \
            uint h_ = wslot_h + (t * 16u + lo16) * WP + j * 16u + hf * 8u; \
            if (mx_fast(a0_) && mx_fast(a1_)) { \
                uvec4 decoded_; \
                [[unroll]] for (uint r = 0u; r < 4u; r++) { \
                    uint pr_ = ((r < 2u ? a0_ : a1_) >> ((r & 1u) * 16u)) & 0xffffu; \
                    uint ss_ = ((pr_ & 255u) << 10u) + ((pr_ >> 8u) << 26u) + SS_K; \
                    uint v_ = TAB(c_, 8u * r); \
                    decoded_[r] = DX(v_, ss_); \
                } \
                PUT4(sw,h_,decoded_.x,decoded_.y); \
                PUT4(sw,h_+4u,decoded_.z,decoded_.w); \
            } else { \
                PREC vec4 lo_ = mxfp4_x4(c_) * e8m0_x4(a0_); \
                PREC vec4 hi_ = mxfp4_x4(c_ >> 16u) * e8m0_x4(a1_); \
                PUTF4(sw,h_,lo_); \
                PUTF4(sw,h_+4u,hi_); \
            } \
        } \
    } \
}"#;
/// Vector storage adds four halves per output row to the W2 tile.
pub fn check_device(gpu: &Gpu) -> Result<()> {
    super::check_device(gpu, true)?;
    if !compile_only()
        && gpu.caps().max_shared_memory_size
            < 256 * 4 + 8 * 256 * 4 + 8 * 32 * 40 * 2 + 128 * 68 * 2
    {
        return Err(Error::Missing(
            "vector down needs 47104 shared bytes".into(),
        ));
    }
    Ok(())
}
/// Both products use the direct 128-row gather and unmodified route table.
pub fn products(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    shape: ExpertShape,
) -> Result<(PipelineId, PipelineId)> {
    check_device(gpu)?;
    let mut make = |up| {
        let parts = format_args!("pair vector {up} {shape:?}");
        made(gpu, kernels, parts, 32, || source(shape, up))
    };
    Ok((make(true)?, make(false)?))
}
