//! Helpers shared by the example programs: token input, and the comparison of two rows of
//! logits. Included with `#[path]`; not part of the library.

#![allow(dead_code)]

/// Reads token IDs: a comma-separated list, or a file of little-endian `i32` values (the
/// format of the golden `*.tokens.i32` files), or a text file with one ID per line or
/// separated by commas or blanks (extension `.txt`).
pub fn parse_tokens(text: &str) -> Result<Vec<u32>, String> {
    let parse_list = |list: &str| -> Result<Vec<u32>, String> {
        list.split(|c: char| c == ',' || c.is_whitespace())
            .filter(|part| !part.is_empty())
            .map(|part| {
                part.parse::<u32>()
                    .map_err(|e| format!("token {part:?}: {e}"))
            })
            .collect()
    };
    if text.contains(',') || text.chars().all(|c| c.is_ascii_digit()) {
        return parse_list(text);
    }
    let bytes = std::fs::read(text).map_err(|e| format!("{text}: {e}"))?;
    if text.ends_with(".txt") {
        let content = String::from_utf8(bytes).map_err(|e| format!("{text}: {e}"))?;
        return parse_list(&content);
    }
    let (quads, rest) = bytes.as_chunks::<4>();
    if !rest.is_empty() {
        return Err(format!("{text}: length is not a multiple of 4 bytes"));
    }
    quads
        .iter()
        .map(|b| {
            u32::try_from(i32::from_le_bytes(*b)).map_err(|_| format!("{text}: negative token ID"))
        })
        .collect()
}

/// Index of the largest value; the lowest index wins a tie.
pub fn argmax(values: &[f32]) -> u32 {
    let mut best = 0;
    for (index, value) in values.iter().enumerate() {
        if *value > values[best] {
            best = index;
        }
    }
    best as u32
}

/// `ln Σ exp(logits)` in `f64`.
pub fn log_sum_exp(logits: &[f32]) -> f64 {
    let peak = logits
        .iter()
        .fold(f64::NEG_INFINITY, |m, &v| m.max(v as f64));
    peak + logits
        .iter()
        .map(|&v| (v as f64 - peak).exp())
        .sum::<f64>()
        .ln()
}

/// The `count` largest logits as `(token, logit)`, largest first, lower token first on a tie.
pub fn top(logits: &[f32], count: usize) -> Vec<(u32, f32)> {
    let mut order: Vec<usize> = (0..logits.len()).collect();
    let by_logit = |x: &usize, y: &usize| logits[*y].total_cmp(&logits[*x]).then(x.cmp(y));
    let count = count.min(order.len());
    if count > 0 {
        order.select_nth_unstable_by(count - 1, by_logit);
        order.truncate(count);
        order.sort_by(by_logit);
    }
    order
        .into_iter()
        .map(|id| (id as u32, logits[id]))
        .collect()
}

/// How the logits of one position differ between a reference and another computation.
#[derive(Clone, Copy, Debug)]
pub struct PositionDiff {
    /// `KLD(reference ‖ other) = Σ_v p_v (ln p_v − ln q_v)`, in `f64`.
    pub kld: f64,
    /// Greedy token of the reference.
    pub top1_reference: u32,
    /// Greedy token of the other computation.
    pub top1_other: u32,
    /// Largest `|reference − other|` over the vocabulary.
    pub max_abs_diff: f32,
}

impl PositionDiff {
    /// Whether both pick the same greedy token.
    pub fn top1_equal(&self) -> bool {
        self.top1_reference == self.top1_other
    }
}

/// Compares two rows of logits of the same position.
pub fn compare_logits(reference: &[f32], other: &[f32]) -> PositionDiff {
    assert_eq!(reference.len(), other.len());
    let (lp, lq) = (log_sum_exp(reference), log_sum_exp(other));
    let mut kld = 0f64;
    let mut max_abs_diff = 0f32;
    for (&a, &b) in reference.iter().zip(other) {
        let log_p = a as f64 - lp;
        kld += log_p.exp() * (log_p - (b as f64 - lq));
        max_abs_diff = max_abs_diff.max((a - b).abs());
    }
    PositionDiff {
        kld,
        top1_reference: argmax(reference),
        top1_other: argmax(other),
        max_abs_diff,
    }
}
