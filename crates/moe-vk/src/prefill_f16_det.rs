//! Self test of the class `DeviceF16`: the matrix instruction must give the
//! same bits for the same products, whatever the run, the place in memory
//! and the tile size. A device that fails is refused the class.

use std::sync::Mutex;

use serde_json::{Value, json};

use super::{DENSE, DenseIo, dense_glsl, dense_stage, pipeline};
use crate::device::Gpu;
use crate::error::{Error, Result};
use crate::kernelgen::WeightFormat;
use crate::kernels::Kernels;
use crate::prefill::kern::PfEpilogue;
use crate::prefill::ops::{Cut, Live, PfCost, Piece};
use crate::prefill::plan::{Group, Recorded, no_hook, plan};
use crate::pvariant::f16::F16Variant;

/// The second tile size of the self test: 32 x 32, four subgroups.
pub const DETERMINISM_SMALL: F16Variant = F16Variant {
    name: "pf16-dense-t32x32-sg4",
    sg_m: 2,
    sg_n: 2,
    frag_m: 1,
    frag_n: 1,
    ..DENSE
};

const ROWS: u32 = 256;
const COLS: u32 = 1024;
const TOKENS: u32 = 128;
const REPEATS: usize = 8;
/// Second place in memory: words added to every base.
const SHIFT: u32 = 4096 + 64;

/// Identifier and GLSL of the self test kernel of a tile size.
pub fn determinism_glsl(v: &F16Variant) -> Result<(String, String)> {
    dense_glsl(v, WeightFormat::FP8, COLS, &PfEpilogue::Store)
}

/// What the self test found.
#[derive(Debug, Clone)]
pub struct Determinism {
    /// Same bits in every repetition, at both places, for both tile sizes.
    pub deterministic: bool,
    /// Details (runs, differing values per comparison).
    pub report: Value,
}

fn run_once(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    v: &F16Variant,
    shift: u32,
    w: &[u32],
    x: &[f32],
) -> Result<Vec<u32>> {
    let (id, glsl) = determinism_glsl(v)?;
    let pipe = pipeline(gpu, kernels, &id, &glsl, v.subgroup)?;
    let w_words = w.len() as u32;
    let wb = gpu.create_buffer(u64::from(w_words + SHIFT) * 4)?;
    let xb = gpu.create_buffer(u64::from(TOKENS * COLS + SHIFT) * 4)?;
    let yb = gpu.create_buffer(u64::from(TOKENS * ROWS + SHIFT) * 4)?;
    let params = gpu.create_buffer(256)?;
    let r = (|| -> Result<Vec<u32>> {
        gpu.write_u32(wb, u64::from(shift), w)?;
        gpu.write_f32(xb, u64::from(shift), x)?;
        gpu.write_u32(yb, 0, &vec![0x7fc0_0000; (TOKENS * ROWS + SHIFT) as usize])?;
        let io = DenseIo {
            x: xb,
            x_base: shift,
            x_stride: COLS,
            y: yb,
            y_base: shift,
            y_stride: ROWS,
            epi_pc: [0; 5],
            params,
            max_rows: TOKENS,
        };
        let stage = dense_stage(
            "f16 determinism".into(),
            pipe,
            v,
            wb,
            shift,
            ROWS,
            0,
            COLS,
            &PfCost::default(),
            &io,
            true,
        );
        let units = ROWS.div_ceil(v.tm());
        let piece = Piece {
            stage,
            cut: Cut::Units,
            live: Live::Fixed(units),
            row_seconds: 0.0,
            weight_bytes: u64::from(w_words) * 4,
            macs_per_row: u64::from(ROWS * COLS),
        };
        let planned = plan(
            &[Group {
                label: "f16 determinism".into(),
                pieces: vec![piece],
            }],
            TOKENS,
            gpu.config().budget_s * 0.5,
            1e-5,
        )?;
        let rec = Recorded::record(gpu, planned, 1e-5)?;
        let r = rec.run(gpu, TOKENS, &mut no_hook);
        rec.free(gpu);
        r?;
        gpu.read_u32(yb, u64::from(shift), (TOKENS * ROWS) as usize)
    })();
    for b in [wb, xb, yb, params] {
        gpu.destroy_buffer(b);
    }
    r
}

/// Runs the self test: an FP8 matrix of 256 x 1,024 times 128 activation
/// rows, 8 times at one place, once at a second place, for two tile sizes;
/// every result must have the bits of the first.
pub fn determinism(gpu: &mut Gpu, kernels: &mut Kernels) -> Result<Determinism> {
    let m = crate::synth::random_matrix(WeightFormat::FP8, ROWS, COLS, 0x05ee_df16);
    // Activations with negative values, wide exponents and FP16 subnormals.
    let mut x = crate::synth::random_vec((TOKENS * COLS) as usize, 4.0, 0x0f16_0001);
    for (i, v) in x.iter_mut().enumerate() {
        match i % 97 {
            0 => *v *= 1e-6,
            1 => *v *= 300.0,
            _ => {}
        }
    }
    let mut runs = Vec::new();
    let reference = run_once(gpu, kernels, &DENSE, 0, &m.words, &x)?;
    let mut deterministic = true;
    let mut cmp = |name: String, got: &[u32]| {
        let diff = got.iter().zip(&reference).filter(|(a, b)| a != b).count();
        if diff != 0 {
            deterministic = false;
        }
        runs.push(json!({"run": name, "values_differing": diff}));
    };
    for i in 1..REPEATS {
        let got = run_once(gpu, kernels, &DENSE, 0, &m.words, &x)?;
        cmp(format!("{} repeat {i}", DENSE.name), &got);
    }
    let got = run_once(gpu, kernels, &DENSE, SHIFT, &m.words, &x)?;
    cmp(format!("{} shifted by {SHIFT} words", DENSE.name), &got);
    for i in 0..REPEATS {
        let got = run_once(gpu, kernels, &DETERMINISM_SMALL, 0, &m.words, &x)?;
        cmp(format!("{} repeat {i}", DETERMINISM_SMALL.name), &got);
    }
    let got = run_once(gpu, kernels, &DETERMINISM_SMALL, SHIFT, &m.words, &x)?;
    cmp(format!("{} shifted", DETERMINISM_SMALL.name), &got);
    let nan = reference
        .iter()
        .filter(|b| f32::from_bits(**b).is_nan())
        .count();
    if nan != 0 {
        deterministic = false;
    }
    Ok(Determinism {
        deterministic,
        report: json!({
            "deterministic": deterministic,
            "values_per_run": reference.len(),
            "nan_values": nan,
            "comparisons": runs,
        }),
    })
}

static CHECKED: Mutex<Option<(String, bool)>> = Mutex::new(None);

/// Runs [`determinism`] once per process and device; an error when the
/// device is not deterministic (the class is refused, no fallback).
pub fn ensure_deterministic(gpu: &mut Gpu, kernels: &mut Kernels) -> Result<()> {
    if super::compile_only() {
        return Ok(());
    }
    let name = gpu.caps().device_name.clone();
    {
        let g = CHECKED.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((n, ok)) = &*g
            && *n == name
        {
            return if *ok { Ok(()) } else { Err(refused(&name)) };
        }
    }
    let mut d = determinism(gpu, kernels)?;
    // With the driver that computes nothing only the kernels were asked for.
    d.deterministic |= crate::null_driver::enabled();
    *CHECKED.lock().unwrap_or_else(|e| e.into_inner()) = Some((name.clone(), d.deterministic));
    if d.deterministic {
        Ok(())
    } else {
        Err(refused(&name))
    }
}

fn refused(name: &str) -> Error {
    Error::Missing(format!(
        "the rounding class device-f16 is refused on {name}: its matrix instruction gave different bits for the same products"
    ))
}
