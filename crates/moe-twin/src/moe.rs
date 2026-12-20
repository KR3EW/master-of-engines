//! Mixture-of-experts sublayer: twins of the router kernel and of the
//! latent combination.
//!
//! Order of operations of the router (one row):
//!
//! 1. `p_e = sigmoid(logit_e)` with [`crate::mathfn::sigmoid`];
//! 2. `key_e = p_e + bias_e`;
//! 3. the `k` largest keys in descending order; a NaN key counts as `+inf`,
//!    `-0` as `+0`, and among equal keys the lower expert index wins;
//! 4. `total = ((0 + p_{e_0}) + p_{e_1}) + ...` in selection order;
//! 5. `w_i = (scale * p_{e_i}) * recip(total)` with
//!    [`crate::mathfn::recip`].
//!
//! The combination of a row is `sum_i w_i * y_{e_i}` in selection order,
//! starting from zero, then the RMSNorm of the stream read with one stream
//! and factor 1 ([`crate::trunk::read_ref`]).

use crate::mathfn;

/// The order key of a router key: NaN counts as `+inf`, `-0` as `+0`.
fn rank(key: f32) -> f32 {
    if key.is_nan() {
        f32::INFINITY
    } else {
        key + 0.0
    }
}

/// What the router chose for one row.
#[derive(Debug, Clone, PartialEq)]
pub struct Route {
    /// `sigmoid(logit) + bias` for every expert.
    pub keys: Vec<f32>,
    /// The chosen experts, best first.
    pub chosen: Vec<u32>,
    /// Their weights, in the same order.
    pub weights: Vec<f32>,
}

/// The router for one row (see the module documentation).
pub fn route(logits: &[f32], bias: &[f32], top_k: usize, scale: f32) -> Route {
    let p: Vec<f32> = logits.iter().map(|l| mathfn::sigmoid(*l)).collect();
    let keys: Vec<f32> = p.iter().zip(bias).map(|(p, b)| p + b).collect();
    let mut order: Vec<usize> = (0..keys.len()).collect();
    order.sort_by(|a, b| rank(keys[*b]).total_cmp(&rank(keys[*a])).then(a.cmp(b)));
    order.truncate(top_k);
    let total = order.iter().fold(0f32, |s, e| s + p[*e]);
    let inv = mathfn::recip(total);
    let weights = order.iter().map(|e| (scale * p[*e]) * inv).collect();
    Route {
        keys,
        chosen: order.into_iter().map(|e| e as u32).collect(),
        weights,
    }
}

/// One item of the expert block: an expert and the rows of the pass that
/// chose it (ascending), plus the first of its consecutive output slots.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Item {
    /// The expert.
    pub expert: u32,
    /// Rows that chose it, ascending.
    pub rows: Vec<u32>,
    /// First output slot; row `rows[i]` writes slot `slot + i`.
    pub slot: u32,
}

/// The items of a pass in the order the router kernel lays them out:
/// distinct experts ascending, each with its rows ascending, slots
/// assigned consecutively. `chosen` holds `top_k` experts per row.
pub fn items(chosen: &[u32], top_k: usize) -> Vec<Item> {
    let mut pairs: Vec<(u32, u32)> = chosen
        .iter()
        .enumerate()
        .map(|(i, e)| (*e, (i / top_k) as u32))
        .collect();
    pairs.sort_unstable();
    let mut out: Vec<Item> = Vec::new();
    let mut slot = 0;
    for (e, row) in pairs {
        match out.last_mut() {
            Some(item) if item.expert == e => item.rows.push(row),
            _ => out.push(Item {
                expert: e,
                rows: vec![row],
                slot: 0,
            }),
        }
    }
    for item in &mut out {
        item.slot = slot;
        slot += item.rows.len() as u32;
    }
    out
}

/// The slot that row `row` of the pass reads for expert `expert`.
pub fn slot_of(items: &[Item], row: u32, expert: u32) -> Option<u32> {
    let item = items.iter().find(|i| i.expert == expert)?;
    let at = item.rows.iter().position(|r| *r == row)?;
    Some(item.slot + at as u32)
}

/// `sum_i weights[i] * outputs[i]` in order, starting from zero: the
/// weighted sum of the expert outputs of one row.
pub fn combine(weights: &[f32], outputs: &[&[f32]]) -> Vec<f32> {
    let n = outputs.first().map_or(0, |o| o.len());
    let mut acc = vec![0f32; n];
    for (w, y) in weights.iter().zip(outputs) {
        for (a, v) in acc.iter_mut().zip(y.iter()) {
            *a += w * v;
        }
    }
    acc
}

/// One row of the embedding table (bfloat16 codes) widened to `S` copies:
/// the initial residual streams of a token.
pub fn embed(codes: &[u16], streams: usize) -> Vec<f32> {
    let row: Vec<f32> = codes.iter().map(|c| crate::numeric::bf16(*c)).collect();
    row.repeat(streams)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn router_follows_the_tie_rule_and_normalises() {
        let r = route(&[0.0, 0.0, 5.0, -5.0], &[0.0, 0.0, -1.0, 2.0], 3, 2.0);
        assert_eq!(r.chosen, vec![3, 0, 1]);
        assert!((r.keys[0] - 0.5).abs() < 1e-6);
        let total: f32 = r.weights.iter().sum();
        assert!((total - 2.0).abs() < 1e-5);
        // NaN counts as the best key, -0 equals +0.
        let r = route(&[0.0, 0.0, 0.0], &[f32::NAN, -0.5, -0.5], 2, 1.0);
        assert_eq!(r.chosen, vec![0, 1]);
    }

    #[test]
    fn items_merge_rows_and_assign_slots() {
        // Two rows, two experts each.
        let it = items(&[5, 2, 2, 7], 2);
        assert_eq!(
            it,
            vec![
                Item {
                    expert: 2,
                    rows: vec![0, 1],
                    slot: 0
                },
                Item {
                    expert: 5,
                    rows: vec![0],
                    slot: 2
                },
                Item {
                    expert: 7,
                    rows: vec![1],
                    slot: 3
                },
            ]
        );
        assert_eq!(slot_of(&it, 1, 2), Some(1));
        assert_eq!(slot_of(&it, 1, 5), None);
        let y = combine(&[0.5, 2.0], &[&[1.0, 2.0], &[3.0, 4.0]]);
        assert_eq!(y, vec![6.5, 9.0]);
        assert_eq!(embed(&[0x3f80, 0xc000], 2), vec![1.0, -2.0, 1.0, -2.0]);
    }
}
