//! Dense products that leave out the empty rows of their last tile, and those that start at a
//! row of their own, against the product of whole tiles: every output word, with the empty
//! rows of the input set to NaN and the words behind the last row watched.
//!
//! The kernels need cooperative matrices of 32 lanes, which a software device does not have.
//! Here every lane holds the whole matrices and computes them with scalar operations, so the
//! control flow, the addresses and the tails are those of the kernels, and only the matrix
//! instructions are stand-ins. The same text without the change is the reference.
//!
//! Needs a device and `glslc` (or a filled `MOE_VK_CACHE_DIR`); skips otherwise.

mod common;

use moe_vk::device::PC_WORDS;
use moe_vk::kernelgen::WeightFormat;
use moe_vk::prefill::f16::attn::f2h;
use moe_vk::prefill::f16::wide::{self, Form};
use moe_vk::prefill::kern::PfEpilogue;
use moe_vk::prefill::ops::{Cut, Live, Piece, work};
use moe_vk::prefill::plan::{Group, Recorded, no_hook, plan};
use moe_vk::{Gpu, Kernels, synth};

const MATRIX: &str = r#"struct Mat { float v[256]; };
Mat nil() { Mat m; for (uint i = 0u; i < 256u; i++) m.v[i] = 0.0; return m; }
#define LOAD_A(m, o, s, l) { for (uint r_ = 0u; r_ < 16u; r_++) for (uint c_ = 0u; c_ < 16u; c_++) \
    m.v[r_ * 16u + c_] = unpackFloat2x16(XH.x[(o) + r_ * (s) + c_ / 8u][(c_ % 8u) / 2u])[c_ % 2u]; }
#define LOAD_B_(m, o, s, l) { for (uint r_ = 0u; r_ < 16u; r_++) for (uint c_ = 0u; c_ < 16u; c_++) \
    m.v[r_ * 16u + c_] = float(sb[(o) + c_ * (s) + r_ / 4u][r_ % 4u]); }
#define LOAD_Y(m, o, s, l) { for (uint r_ = 0u; r_ < 16u; r_++) for (uint c_ = 0u; c_ < 16u; c_++) \
    m.v[r_ * 16u + c_] = Y.f[(o) + r_ * (s) + c_]; }
#define STORE_Y(m, o, s, l) { if (lane == 0u) for (uint r_ = 0u; r_ < 16u; r_++) for (uint c_ = 0u; c_ < 16u; c_++) \
    Y.f[(o) + r_ * (s) + c_] = m.v[r_ * 16u + c_]; }
#define PRODUCT(a, b, c) { for (uint r_ = 0u; r_ < 16u; r_++) for (uint c_ = 0u; c_ < 16u; c_++) { \
    precise float t_ = c.v[r_ * 16u + c_]; \
    for (uint k_ = 0u; k_ < 16u; k_++) { precise float p_ = a.v[r_ * 16u + k_] * b.v[k_ * 16u + c_]; t_ += p_; } \
    c.v[r_ * 16u + c_] = t_; } }
#define CM_A Mat"#;

/// The kernel with its matrix instructions written out.
fn written_out(glsl: &str) -> String {
    let mut s = glsl.to_owned();
    for (from, to) in [
        ("#extension GL_KHR_cooperative_matrix : require\n", ""),
        (
            "#define CM_A coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>",
            MATRIX,
        ),
        (
            "#define CM_B coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>",
            "#define CM_B Mat",
        ),
        (
            "#define CM_C coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>",
            "#define CM_C Mat",
        ),
        ("acc[i] = CM_C(0.0);", "acc[i] = nil();"),
        (
            "coopMatLoad(fa[(slot) * FN + i], XH.x,",
            "LOAD_A(fa[(slot) * FN + i],",
        ),
        ("coopMatLoad(fb[j], sb,", "LOAD_B_(fb[j],"),
        (
            "acc[i * FM + j] = coopMatMulAdd(fa[(kk % AH) * FN + i], fb[j], acc[i * FM + j]);",
            "PRODUCT(fa[(kk % AH) * FN + i], fb[j], acc[i * FM + j])",
        ),
        (
            "coopMatStore(c, scr_s, slot, 16u, gl_CooperativeMatrixLayoutRowMajor);",
            "for (uint q_ = 0u; q_ < 256u; q_++) scr_s[slot + q_] = c.v[q_];",
        ),
        ("gl_SubgroupInvocationID", "(gl_LocalInvocationID.x & 31u)"),
        ("gl_SubgroupID", "(gl_LocalInvocationID.x >> 5u)"),
    ] {
        assert!(s.contains(from), "{from}");
        s = s.replace(from, to);
    }
    // Every lane stored the same matrix and reads what it stored itself.
    for (from, to) in [
        ("subgroupMemoryBarrierShared();", ""),
        ("subgroupBarrier();", ""),
        ("coopMatLoad(prev, Y.f,", "LOAD_Y(prev,"),
        ("coopMatLoad(addend, Y.f,", "LOAD_Y(addend,"),
        ("coopMatStore(prev, Y.f,", "STORE_Y(prev,"),
        ("coopMatStore(c, Y.f,", "STORE_Y(c,"),
        ("c.length()", "256"),
        ("prev[q]", "prev.v[q]"),
        ("addend[q]", "addend.v[q]"),
        (" c[q]", " c.v[q]"),
        ("(c[q]", "(c.v[q]"),
        ("{c[q]", "{c.v[q]"),
        (";c[q]", ";c.v[q]"),
        (")c[q]", ")c.v[q]"),
    ] {
        s = s.replace(from, to);
    }
    s.replace("c.v[q]=det_act(c[q])", "c.v[q]=det_act(c.v[q])")
}

struct Case {
    form: Form,
    bits: u8,
    cols: u32,
    epilogue: PfEpilogue,
    rows: u32,
}

/// Every form with its own subgroups for the activations, short and with a rest.
fn cases() -> Vec<Case> {
    let act = PfEpilogue::Act {
        clamp_bits: 16f32.to_bits(),
    };
    let write = PfEpilogue::Write {
        streams: 3,
        d: 3072,
        store_update: true,
    };
    let mut out = Vec::new();
    for (form, bits, cols, epilogue) in [
        (Form::Rows256, 4, 3072, PfEpilogue::Store),
        (Form::Rows256, 6, 1536, PfEpilogue::Store),
        (Form::Rows256, 6, 1536, write),
        (Form::Rows256, 5, 3072, act),
        (Form::Rows192, 5, 4096, PfEpilogue::Store),
    ] {
        for rows in [2, 100, 533] {
            out.push(Case {
                form,
                bits,
                cols,
                epilogue,
                rows,
            });
        }
    }
    out
}

#[test]
fn the_written_out_kernels_translate() {
    let kernels = Kernels::new(None);
    if !kernels.compiler.glslc_available() {
        eprintln!("SKIP the_written_out_kernels_translate: no `glslc`");
        return;
    }
    let mut kernels = kernels;
    for c in cases().iter().filter(|c| c.rows == 533) {
        let f = WeightFormat::int_e4m4(c.bits);
        for (id, g) in [
            wide::source(c.form, f, c.cols, &c.epilogue).unwrap(),
            wide::live_source(c.form, f, c.cols, &c.epilogue).unwrap(),
            wide::from_source(c.form, f, c.cols, &c.epilogue, true).unwrap(),
        ] {
            let g = written_out(&g);
            // Only the text of tails and loops that this form leaves out may still name them.
            kernels
                .compiler
                .spirv(&g)
                .unwrap_or_else(|e| panic!("{id}: {e}"));
        }
    }
}

const ADDED: u32 = 4;

fn run(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    c: &Case,
    source: (String, String),
    // Rows of the parts; one part from row 0 for a kernel without a first row.
    parts: &[(u32, u32)],
    from: bool,
) -> Vec<u32> {
    let v = c.form.variant();
    let (m, cols) = (v.tm(), c.cols);
    let all = (c.rows + ADDED).next_multiple_of(v.tn());
    let weights = synth::random_vec((m * cols) as usize, 0.03, 5);
    let mut input = synth::random_vec((all * cols) as usize, 1.0, 6);
    input[(c.rows * cols) as usize..].fill(f32::NAN);
    let halves = |v: &[f32]| -> Vec<u32> {
        v.chunks(2)
            .map(|p| {
                u32::from(f2h(p[0]))
                    | u32::from(if p[1].is_nan() { 0x7e00 } else { f2h(p[1]) }) << 16
            })
            .collect()
    };
    let (stride, streams, d) = match c.epilogue {
        PfEpilogue::Act { .. } => (m / 2, 0, 0),
        PfEpilogue::Write { d, .. } => (d, 3, d),
        _ => (m, 0, 0),
    };
    let update = all * stride;
    let words = update + all * streams * d;
    let w = gpu.create_buffer(u64::from(m * cols) * 2).expect("weights");
    let x = gpu.create_buffer(u64::from(all * cols) * 2).expect("input");
    let y = gpu.create_buffer(u64::from(words) * 4).expect("output");
    let p = gpu.create_buffer(64).expect("parameters");
    gpu.write_u32(w, 0, &halves(&weights)).expect("write");
    gpu.write_u32(x, 0, &halves(&input)).expect("write");
    let before = synth::random_vec(words as usize, 1.0, 7);
    gpu.write_f32(y, 0, &before).expect("write");
    gpu.write_f32(p, 0, &[0.9, 0.8, 0.7, 0.3, 0.2, 0.1])
        .expect("write");
    let words_of = kernels
        .compiler
        .spirv(&written_out(&source.1))
        .expect("translate");
    let pipe = gpu
        .pipeline(&format!("written-out/{}", source.0), &words_of)
        .expect("pipeline");
    let mut pieces = Vec::new();
    for (first, end) in parts {
        let mut pc = [0u32; PC_WORDS];
        pc[1] = m;
        pc[5] = cols;
        pc[7] = stride;
        pc[10] = update;
        pc[11] = streams * d;
        if from {
            (pc[3], pc[14]) = (*end, *first);
        }
        let bufs = [w, x, y, p, p];
        let tiles = (end - first).div_ceil(v.tn());
        pieces.push(Piece {
            cut: Cut::Never,
            ..Piece::plain(
                // Behind a barrier each, as in the prompt path, which never has two of them
                // beside each other.
                work("dense".into(), pipe, bufs, pc, tiles, 1, 1e-9, true),
                Live::Fixed(1),
            )
        });
    }
    let group = Group {
        label: "dense".into(),
        pieces,
    };
    let planned = plan(&[group], c.rows, 1.0, 1e-9).expect("plan");
    let rec = Recorded::record(gpu, planned, 1e-9).expect("record");
    rec.run(gpu, c.rows, &mut no_hook).expect("run");
    rec.free(gpu);
    let out = gpu.read_u32(y, 0, words as usize).expect("read");
    let outside = (c.rows * stride) as usize..update as usize;
    let kept: Vec<u32> = before[outside.clone()]
        .iter()
        .map(|v| v.to_bits())
        .collect();
    assert_eq!(out[outside], kept, "{}: rows behind the last one", source.0);
    for b in [w, x, y, p] {
        gpu.destroy_buffer(b);
    }
    out
}

#[test]
fn leaving_out_empty_rows_changes_no_word() {
    let Some((mut gpu, mut kernels)) = common::gpu_with_float16("live_rows") else {
        return;
    };
    for c in cases() {
        let f = WeightFormat::int_e4m4(c.bits);
        let what = format!("{:?} k{} {:?} rows {}", c.form, c.cols, c.epilogue, c.rows);
        let whole = [(0, c.rows)];
        let (gpu, kernels) = (&mut gpu, &mut kernels);
        let source = wide::source(c.form, f, c.cols, &c.epilogue).unwrap();
        let want = run(gpu, kernels, &c, source, &whole, false);
        assert!(want.iter().any(|v| *v != 0), "{what}: nothing computed");
        let source = wide::live_source(c.form, f, c.cols, &c.epilogue).unwrap();
        assert_eq!(
            run(gpu, kernels, &c, source, &whole, false),
            want,
            "{what}: live"
        );
        let tile = c.form.variant().tn();
        let parts: Vec<_> = (0..c.rows.div_ceil(tile))
            .map(|i| (i * tile, ((i + 1) * tile).min(c.rows)))
            .collect();
        for live in [false, true] {
            let source = wide::from_source(c.form, f, c.cols, &c.epilogue, live).unwrap();
            assert_eq!(
                run(gpu, kernels, &c, source, &parts, true),
                want,
                "{what}: from {live}"
            );
        }
        println!("{what}: {} words the same in four ways", want.len());
    }
    assert_eq!(gpu.guard_faults(), 0);
}
