//! Deterministic synthetic data for self tests, tuning and measurement:
//! weights in every format, activations and expert selections. Values differ
//! per binding and per element (no all-zero or all-one patterns), so swapped
//! bindings and offsets show up.

use crate::expert_ref::ExpertWeights;
use crate::kernelgen::{Code, ExpertShape, Scale, WeightFormat};
use crate::pack::{PackedMatrix, ScaleData};
use moe_format::numeric::bf16;

/// SplitMix64: a small deterministic generator.
#[derive(Debug, Clone)]
pub struct Rng(pub u64);

impl Rng {
    /// Next 64 random bits.
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [-1, 1).
    pub fn unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    /// Uniform integer below `n`.
    pub fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
}

/// A random matrix in `format`: all code values occur, scales vary per block.
pub fn random_matrix(format: WeightFormat, rows: u32, cols: u32, seed: u64) -> PackedMatrix {
    let mut rng = Rng(seed);
    let n = rows as usize * cols as usize;
    let codes: Vec<u16> = (0..n)
        .map(|_| match format.code {
            // The two NaN codes of E4M3 (0x7F, 0xFF) never occur in packed weights.
            Code::Fp8 => loop {
                let c = rng.below(256) as u16;
                if c & 0x7F != 0x7F {
                    break c;
                }
            },
            Code::Int(b) => rng.below(1 << b) as u16,
            Code::Mxfp4 => rng.below(16) as u16,
            Code::Bf16 => bf16::from_f32(rng.unit() * 0.05),
        })
        .collect();
    let nblk = rows as usize * (cols as usize / 32);
    let scales = match format.scale {
        Scale::None => ScaleData::None,
        Scale::E8m0 => ScaleData::E8m0((0..nblk).map(|_| 113 + rng.below(5) as u8).collect()),
        Scale::F32 => ScaleData::F32(
            (0..nblk)
                .map(|_| 0.001 + 0.004 * rng.unit().abs())
                .collect(),
        ),
        // Scales of magnitude 2^-14 .. 2^-8 as the packer gives them.
        Scale::E4m4 => ScaleData::E4m4 {
            codes: (0..nblk).map(|_| rng.below(96) as u8).collect(),
            base: 131 - 18,
        },
    };
    PackedMatrix::pack(format, rows, cols, &codes, &scales)
        .expect("synthetic matrix has a valid shape")
}

/// Random values in [-amp, amp).
pub fn random_vec(len: usize, amp: f32, seed: u64) -> Vec<f32> {
    let mut rng = Rng(seed);
    (0..len).map(|_| rng.unit() * amp).collect()
}

/// Random experts. With `zero_share`, that share of the hidden units gets
/// only negative `w1` codes and the rest only positive ones, so with positive
/// inputs exactly those intermediate values are zero after the activation.
pub fn random_experts(
    shape: ExpertShape,
    count: u32,
    seed: u64,
    zero_share: Option<f64>,
) -> Vec<ExpertWeights> {
    let (l, h) = (shape.latent as usize, shape.hidden as usize);
    let mut rng = Rng(seed);
    (0..count)
        .map(|_| {
            let mut w1_codes = Vec::with_capacity(h * l);
            for _ in 0..h {
                match zero_share {
                    None => w1_codes.extend((0..l).map(|_| rng.below(16) as u8)),
                    Some(share) => {
                        let negative = (rng.below(1 << 20) as f64) < share * f64::from(1 << 20);
                        let sign = if negative { 8 } else { 0 };
                        w1_codes.extend((0..l).map(|_| sign | (1 + rng.below(7) as u8)));
                    }
                }
            }
            let s1 = if zero_share.is_some() { 117 } else { 122 };
            ExpertWeights {
                shape,
                w1_codes,
                w1_scales: (0..h * l / 32).map(|_| s1 + rng.below(4) as u8).collect(),
                w2_codes: (0..l * h).map(|_| rng.below(16) as u8).collect(),
                w2_scales: (0..l * h / 32).map(|_| 118 + rng.below(4) as u8).collect(),
            }
        })
        .collect()
}

/// `top_k` distinct experts per row out of `count`, with positive weights.
pub fn random_selection(
    shape: ExpertShape,
    count: u32,
    live: u32,
    seed: u64,
) -> (Vec<u32>, Vec<f32>) {
    let mut rng = Rng(seed);
    let mut sel = Vec::new();
    let mut weights = Vec::new();
    for _ in 0..live {
        let mut all: Vec<u32> = (0..count).collect();
        for i in 0..(shape.top_k as usize).min(all.len()) {
            let j = i + rng.below((all.len() - i) as u64) as usize;
            all.swap(i, j);
            sel.push(all[i]);
            weights.push(0.02 + 0.2 * rng.unit().abs());
        }
    }
    (sel, weights)
}

/// The expert records of a block as upload bytes.
pub fn expert_bytes(experts: &[ExpertWeights]) -> Vec<u8> {
    let mut bytes = Vec::new();
    for e in experts {
        bytes.extend(e.record().iter().flat_map(|w| w.to_le_bytes()));
    }
    bytes
}
