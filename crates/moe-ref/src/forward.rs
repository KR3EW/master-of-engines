//! The forward pass of one row, written after the model specification. The comments name the
//! building block each function computes.

use std::collections::BTreeMap;

use moe_core::desc::GdpDesc;
use moe_core::state::{AttnRows, GdpLayerState};
use moe_core::{ModelDesc, TokenId};

use crate::error::{Error, Result};
use rayon::prelude::*;

use crate::math::{
    Mat, Par, act, add_scaled, dot, layer_norm, rms_norm, rms_scale, sigmoid, silu, softplus,
};
use crate::model::{Attn, Conn, ExpertMat, Ffn, Gdp, Mixer, Moe, RefModel};

/// Epsilon of the key and query normalisation of the GDP mixer.
pub(crate) const GDP_KEY_EPS: f32 = 1e-6;

/// Intermediate values of the rows computed while tracing was on, keyed by the names of the
/// golden files (`read.3`, `router_topk.4`, `mtp.x0`, ...). Values of consecutive rows are
/// appended to the same entry.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Trace {
    /// Float quantities.
    pub floats: BTreeMap<String, Vec<f32>>,
    /// Integer quantities.
    pub ints: BTreeMap<String, Vec<i32>>,
}

/// Which activation a zero count belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ActivationSite {
    /// Routed experts of the MoE sublayer at this pattern position.
    Routed(usize),
    /// Shared expert of the MoE sublayer at this pattern position.
    Shared(usize),
    /// Dense feed-forward at this pattern position.
    Dense(usize),
    /// Routed experts of the MTP block.
    MtpRouted,
    /// Shared expert of the MTP block.
    MtpShared,
}

/// How many values after the squared ReLU were exactly zero.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ZeroCount {
    /// Values that are exactly `0.0`.
    pub zeros: u64,
    /// All values.
    pub total: u64,
}

impl ZeroCount {
    /// `zeros / total`, 0 if nothing was counted.
    pub fn fraction(&self) -> f64 {
        if self.total == 0 {
            0.0
        } else {
            self.zeros as f64 / self.total as f64
        }
    }
}

/// Zero counts of the inner feed-forward activations, per site, over every row computed since
/// the last reset (committed or not).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ActivationStats {
    /// The counts.
    pub sites: BTreeMap<ActivationSite, ZeroCount>,
}

impl ActivationStats {
    fn add(&mut self, site: ActivationSite, zeros: u64, total: u64) {
        let entry = self.sites.entry(site).or_default();
        entry.zeros += zeros;
        entry.total += total;
    }

    /// The sum over all routed-expert sites of the trunk.
    pub fn routed_total(&self) -> ZeroCount {
        let mut sum = ZeroCount::default();
        for (site, count) in &self.sites {
            if matches!(site, ActivationSite::Routed(_)) {
                sum.zeros += count.zeros;
                sum.total += count.total;
            }
        }
        sum
    }
}

/// The exact zeros of one inner feed-forward activation of one row: which columns of the
/// second matrix (`w2`) that row does not need.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActivationRecord {
    /// Where the activation sits.
    pub site: ActivationSite,
    /// The routed expert, for the routed sites; `None` for shared experts and dense layers.
    pub expert: Option<u32>,
    /// Number of activation values.
    pub width: u32,
    /// Bit `j` of word `j / 64` is set if value `j` is exactly zero.
    pub zero_mask: Vec<u64>,
}

impl ActivationRecord {
    /// Number of exact zeros.
    pub fn zeros(&self) -> u32 {
        self.zero_mask.iter().map(|word| word.count_ones()).sum()
    }
}

/// What one computed row did in its feed-forward sublayers, in the order of the forward pass.
/// The records of a routed site list its experts in selection order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RowStats {
    /// One record per activation vector.
    pub records: Vec<ActivationRecord>,
}

impl RowStats {
    /// The experts the row chose at a routed site, in selection order.
    pub fn experts(&self, site: ActivationSite) -> Vec<u32> {
        self.records
            .iter()
            .filter(|record| record.site == site)
            .filter_map(|record| record.expert)
            .collect()
    }
}

/// What a feed-forward reports about its inner activation.
struct Inner {
    zeros: u64,
    total: u64,
    mask: Option<Vec<u64>>,
}

/// Where a row reports to.
pub(crate) struct Sink<'a> {
    pub trace: Option<&'a mut Trace>,
    pub stats: &'a mut ActivationStats,
    pub row: Option<&'a mut RowStats>,
}

impl Sink<'_> {
    fn activation(&mut self, site: ActivationSite, expert: Option<usize>, inner: Inner) {
        self.stats.add(site, inner.zeros, inner.total);
        if let (Some(row), Some(zero_mask)) = (&mut self.row, inner.mask) {
            row.records.push(ActivationRecord {
                site,
                expert: expert.map(|e| e as u32),
                width: inner.total as u32,
                zero_mask,
            });
        }
    }

    fn floats(&mut self, name: &str, position: Option<usize>, values: &[f32]) {
        if let Some(trace) = &mut self.trace {
            trace
                .floats
                .entry(key(name, position))
                .or_default()
                .extend_from_slice(values);
        }
    }

    fn ints(&mut self, name: &str, position: Option<usize>, values: impl Iterator<Item = usize>) {
        if let Some(trace) = &mut self.trace {
            trace
                .ints
                .entry(key(name, position))
                .or_default()
                .extend(values.map(|v| v as i32));
        }
    }

    fn replace_floats(&mut self, name: &str, position: Option<usize>, values: &[f32]) {
        if let Some(trace) = &mut self.trace {
            trace.floats.insert(key(name, position), values.to_vec());
        }
    }
}

fn key(name: &str, position: Option<usize>) -> String {
    match position {
        Some(position) => format!("{name}.{position}"),
        None => name.to_string(),
    }
}

/// Key, value and indexer key of one token in one attention layer.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct AttnRow {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub ki: Vec<f32>,
}

/// The attention rows a row can see in one layer: the committed ones followed by those of its
/// ancestors in the same pass.
pub(crate) struct RowsView<'a> {
    pub committed: &'a AttnRows,
    pub pending: Vec<&'a AttnRow>,
}

impl RowsView<'_> {
    fn len(&self) -> usize {
        self.committed.len() + self.pending.len()
    }

    fn key(&self, s: usize) -> &[f32] {
        match s.checked_sub(self.committed.len()) {
            None => self.committed.key(s),
            Some(p) => &self.pending[p].k,
        }
    }

    fn value(&self, s: usize) -> &[f32] {
        match s.checked_sub(self.committed.len()) {
            None => self.committed.value(s),
            Some(p) => &self.pending[p].v,
        }
    }

    fn indexer_key(&self, s: usize) -> &[f32] {
        match s.checked_sub(self.committed.len()) {
            None => self.committed.indexer_key(s),
            Some(p) => &self.pending[p].ki,
        }
    }
}

/// Everything a computed row adds to its conversation.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct RowState {
    /// GDP states after this row, one per GDP layer.
    pub gdp: Vec<GdpLayerState>,
    /// This row's attention rows, one per attention layer.
    pub attn: Vec<AttnRow>,
    /// This row's MTP attention row, if the MTP context was computed.
    pub mtp: Option<AttnRow>,
    /// Final hidden state.
    pub hidden: Vec<f32>,
}

/// Wide residual streams, read: `RMSNorm(Σ_s σ(r_s) · X[s]; g, ε)`.
fn read(streams: &[f32], factors: &[f32], gain: &[f32], eps: f32) -> Vec<f32> {
    let d = gain.len();
    let mut sum = vec![0f32; d];
    for (stream, factor) in streams.chunks_exact(d).zip(factors) {
        add_scaled(&mut sum, *factor, stream);
    }
    rms_norm(&sum, gain, eps)
}

/// Wide residual streams, write: `X[s] ← keep_s · X[s] + write_s · u`.
fn write(streams: &mut [f32], conn: &Conn, update: &[f32]) {
    let d = update.len();
    for (stream, (keep, gain)) in streams
        .chunks_exact_mut(d)
        .zip(conn.keep.iter().zip(&conn.write))
    {
        for (x, u) in stream.iter_mut().zip(update) {
            *x = keep * *x + gain * u;
        }
    }
}

/// GDP mixer (Gated DeltaProduct). Updates `state` in place and returns the mixer output.
fn gdp(w: &Gdp, g: &GdpDesc, eps: f32, a: &[f32], state: &mut GdpLayerState, par: Par) -> Vec<f32> {
    let (heads, dk, dv, steps, kernel) = (g.heads, g.key_dim, g.value_dim, g.householder, g.kernel);
    let channels = g.channels();

    // 1. Projections.
    let mut x = w.wq.mul_par(a, par);
    x.extend(w.wk.mul_par(a, par));
    x.extend(w.wv.mul_par(a, par));
    let gate = w.wo_gate.mul_par(a, par);
    let delta = w.w_decay.mul_par(a, par);
    let b = w.w_beta.mul_par(a, par);

    // 2. Causal depthwise convolution: taps 0..K−2 on the window (oldest first), tap K−1 on
    // the current token; then SiLU. The window keeps the raw projections.
    let mut y = vec![0f32; channels];
    for (ch, out) in y.iter_mut().enumerate() {
        let taps = w.conv.row(ch);
        let mut sum = 0f32;
        for (j, tap) in taps[..kernel - 1].iter().enumerate() {
            sum += tap * state.window[j * channels + ch];
        }
        sum += taps[kernel - 1] * x[ch];
        *out = silu(sum);
    }
    if kernel > 1 {
        state.window.copy_within(channels.., 0);
        state.window[(kernel - 2) * channels..].copy_from_slice(&x);
    }

    // 3. Split, head-major, then Householder step, then feature.
    let (q, rest) = y.split_at(g.q_len());
    let (k, v) = rest.split_at(g.k_len());

    let mut out = vec![0f32; heads * dv];
    let mut k_hat = vec![0f32; dk];
    let mut q_hat = vec![0f32; dk];
    for h in 0..heads {
        let z = &mut state.z[h * dv * dk..(h + 1) * dv * dk];
        // 5. and 6. Decay once per token, before the steps.
        let gamma = (-w.a_log[h].exp() * softplus(delta[h] + w.dt_bias[h])).exp();
        for value in z.iter_mut() {
            *value *= gamma;
        }
        for j in 0..steps {
            let kj = &k[(h * steps + j) * dk..][..dk];
            let vj = &v[(h * steps + j) * dv..][..dv];
            // 4. Key normalisation.
            let norm = (dot(kj, kj) + GDP_KEY_EPS).sqrt();
            for (hat, value) in k_hat.iter_mut().zip(kj) {
                *hat = value / norm;
            }
            let beta = sigmoid(b[h * steps + j]);
            // Rank-1 update; row r of Z only depends on its own error e_r.
            for (row, target) in z.chunks_exact_mut(dk).zip(vj) {
                let step = beta * (target - dot(row, &k_hat));
                add_scaled(row, step, &k_hat);
            }
        }
        // 4. Query normalisation, 7. read.
        let qh = &q[h * dk..][..dk];
        let norm = (dot(qh, qh) + GDP_KEY_EPS).sqrt();
        let root = (dk as f32).sqrt();
        for (hat, value) in q_hat.iter_mut().zip(qh) {
            *hat = value / norm / root;
        }
        // 8. Gate before the norm, norm per head, flat gain.
        let yh = &mut out[h * dv..(h + 1) * dv];
        for (r, (value, row)) in yh.iter_mut().zip(z.chunks_exact(dk)).enumerate() {
            *value = dot(row, &q_hat) * silu(gate[h * dv + r]);
        }
        let scale = rms_scale(yh, eps);
        for (r, value) in yh.iter_mut().enumerate() {
            *value = *value * scale * w.o_norm[h * dv + r];
        }
    }
    w.wo.mul_par(&out, par)
}

/// Sparse multi-query attention with indexer. Returns the mixer output and this token's row. `position` names the trace
/// entries (`None` for the MTP block, which is not traced here).
fn attention(
    w: &Attn,
    a: &[f32],
    rows: &RowsView<'_>,
    position: Option<usize>,
    par: Par,
    sink: &mut Sink<'_>,
) -> (Vec<f32>, AttnRow) {
    let desc = &w.desc;
    let (heads, da, di) = (desc.heads, desc.head_dim, desc.indexer_dim);
    // 1. to 3. The current token is part of its own context.
    let q = w.wq.mul_par(a, par);
    let own = AttnRow {
        k: w.wk.mul_par(a, par),
        v: w.wv.mul_par(a, par),
        ki: layer_norm(
            &w.indexer_wk.mul_par(a, par),
            &w.k_norm_weight,
            &w.k_norm_bias,
            desc.indexer_eps,
        ),
    };
    let before = rows.len();
    let n = before + 1;

    // 4. Selection.
    let selection: Vec<usize> = if n <= desc.topk {
        (0..n).collect()
    } else {
        let qi = w.indexer_wq.mul_par(
            &layer_norm(a, &w.q_norm_weight, &w.q_norm_bias, desc.indexer_eps),
            par,
        );
        let scale = 1.0 / ((desc.indexer_heads * di) as f32).sqrt();
        let omega: Vec<f32> = w
            .weights_proj
            .mul_par(a, par)
            .iter()
            .map(|x| x * scale)
            .collect();
        let scores: Vec<f32> = (0..n)
            .map(|s| {
                let ki = if s < before {
                    rows.indexer_key(s)
                } else {
                    &own.ki
                };
                let mut score = 0f32;
                for (h, weight) in omega.iter().enumerate() {
                    score += weight * dot(&qi[h * di..(h + 1) * di], ki).max(0.0);
                }
                // Turn −0 into +0 so that all exact ties compare equal below.
                score + 0.0
            })
            .collect();
        // Largest score first, the lower position wins a tie.
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&x, &y| scores[y].total_cmp(&scores[x]).then(x.cmp(&y)));
        if position.is_some() {
            let mut excluded = order[desc.topk..].to_vec();
            excluded.sort_unstable();
            sink.ints(
                "indexer_excluded_counts",
                position,
                std::iter::once(excluded.len()),
            );
            sink.ints("indexer_excluded", position, excluded.into_iter());
            sink.replace_floats("indexer_scores_last", position, &scores);
        }
        order.truncate(desc.topk);
        order.sort_unstable();
        order
    };

    // 5. Attention over the selection, in ascending position order.
    let root = (da as f32).sqrt();
    let mut mixed = vec![0f32; heads * da];
    let mut logits = vec![0f32; selection.len()];
    for h in 0..heads {
        let qh = &q[h * da..(h + 1) * da];
        let mut peak = f32::NEG_INFINITY;
        for (logit, &s) in logits.iter_mut().zip(&selection) {
            let key = if s < before { rows.key(s) } else { &own.k };
            *logit = dot(qh, key) / root;
            peak = peak.max(*logit);
        }
        let mut sum = 0f32;
        for logit in logits.iter_mut() {
            *logit = (*logit - peak).exp();
            sum += *logit;
        }
        let out = &mut mixed[h * da..(h + 1) * da];
        for (weight, &s) in logits.iter().zip(&selection) {
            let value = if s < before { rows.value(s) } else { &own.v };
            add_scaled(out, weight / sum, value);
        }
    }
    (w.wo.mul_par(&mixed, par), own)
}

/// A matrix a feed-forward multiplies with.
trait Linear {
    fn apply(&self, x: &[f32], par: Par) -> Vec<f32>;
}

impl Linear for Mat {
    fn apply(&self, x: &[f32], par: Par) -> Vec<f32> {
        self.mul_par(x, par)
    }
}

impl Linear for ExpertMat<'_> {
    fn apply(&self, x: &[f32], par: Par) -> Vec<f32> {
        self.mul_par(x, par)
    }
}

/// Dense feed-forward: `w2 · act(w1 · f)`, counting exact zeros after the activation.
fn feed_forward(
    w1: &impl Linear,
    w2: &impl Linear,
    input: &[f32],
    clamp: f32,
    par: Par,
    want_mask: bool,
) -> (Vec<f32>, Inner) {
    let mut inner = w1.apply(input, par);
    for value in inner.iter_mut() {
        *value = act(*value, clamp);
    }
    let zeros = inner.iter().filter(|v| **v == 0.0).count() as u64;
    let mask = want_mask.then(|| {
        let mut mask = vec![0u64; inner.len().div_ceil(64)];
        for (index, value) in inner.iter().enumerate() {
            if *value == 0.0 {
                mask[index / 64] |= 1 << (index % 64);
            }
        }
        mask
    });
    let info = Inner {
        zeros,
        total: inner.len() as u64,
        mask,
    };
    (w2.apply(&inner, par), info)
}

/// Names and sites of a MoE instance (trunk sublayer or MTP block).
struct MoeTags {
    keys: &'static str,
    topk: &'static str,
    latent: Option<&'static str>,
    position: Option<usize>,
    routed: ActivationSite,
    shared: ActivationSite,
}

/// Latent shortcut mixture of experts.
fn moe(
    model: &RefModel,
    w: &Moe,
    z: &[f32],
    f: &[f32],
    tags: &MoeTags,
    sink: &mut Sink<'_>,
) -> Result<Vec<f32>> {
    let desc = model.desc();
    let m = &desc.moe;
    let par = model.par();
    let want_mask = sink.row.is_some();
    // 1. Router: the bias is added to the score, not to the logit.
    // The router keeps `f32` inputs under every product rounding.
    let p: Vec<f32> = w
        .gate
        .mul_par(z, par.exact())
        .into_iter()
        .map(sigmoid)
        .collect();
    let keys: Vec<f32> = p.iter().zip(&w.router_bias).map(|(p, b)| p + b).collect();
    // A NaN key counts as +∞; the lower expert index wins a tie.
    let rank = |e: usize| {
        if keys[e].is_nan() {
            f32::INFINITY
        } else {
            keys[e] + 0.0
        }
    };
    let mut chosen: Vec<usize> = (0..m.experts).collect();
    chosen.sort_by(|&x, &y| rank(y).total_cmp(&rank(x)).then(x.cmp(&y)));
    chosen.truncate(m.top_k);
    sink.floats(tags.keys, tags.position, &keys);
    sink.ints(tags.topk, tags.position, chosen.iter().copied());

    // 2. Weights, renormalised over the selection; the bias does not enter.
    let total = chosen.iter().fold(0f32, |sum, &e| sum + p[e]);
    // 3. and 4. Latent input and experts, summed in selection order.
    let r = w.down.mul_par(z, par);
    // The experts are independent of each other; they may run side by side. Their outputs
    // are added afterwards, in selection order.
    let run = |&e: &usize| -> Result<(Vec<f32>, Inner)> {
        let expert = model.expert(w, e)?;
        Ok(feed_forward(
            &expert.w1,
            &expert.w2,
            &r,
            desc.act_clamp,
            par,
            want_mask,
        ))
    };
    let work = chosen.len() * 2 * m.hidden * m.latent;
    let outputs: Vec<(Vec<f32>, Inner)> = if par.splits(work) {
        chosen.par_iter().map(run).collect::<Result<_>>()?
    } else {
        chosen.iter().map(run).collect::<Result<_>>()?
    };
    let mut latent = vec![0f32; m.latent];
    for (&e, (x, inner)) in chosen.iter().zip(outputs) {
        sink.activation(tags.routed, Some(e), inner);
        add_scaled(&mut latent, m.routed_scale * p[e] / total, &x);
    }
    // 5. Combine.
    let normed = rms_norm(&latent, &w.norm, desc.norm_eps);
    if let Some(name) = tags.latent {
        sink.floats(name, tags.position, &normed);
    }
    let mut u = w.up.mul_par(&normed, par);
    // 6. and 7. Shared expert.
    let (shared, inner) = feed_forward(
        &w.shared_w1,
        &w.shared_w2,
        f,
        desc.act_clamp,
        par,
        want_mask,
    );
    sink.activation(tags.shared, None, inner);
    for (value, g) in u.iter_mut().zip(&shared) {
        *value += g;
    }
    Ok(u)
}

/// One token through the trunk: embedding, all sublayers, final norm.
///
/// `gdp_before` are the GDP states before this token (one per GDP layer), `rows(slot)` the
/// attention rows before this token for the attention layer with that slot.
pub(crate) fn forward_row<'a>(
    model: &RefModel,
    token: TokenId,
    gdp_before: &[GdpLayerState],
    rows: impl Fn(usize) -> RowsView<'a>,
    sink: &mut Sink<'_>,
) -> Result<RowState> {
    let desc: &ModelDesc = model.desc();
    let eps = desc.norm_eps;
    let par = model.par();
    let emb = model.embedding_row(token)?;
    sink.floats("embedding", None, &emb);
    let mut streams: Vec<f32> = emb.repeat(desc.streams);
    let mut gdp_after = gdp_before.to_vec();
    let mut attn_rows = Vec::new();

    for block in &model.blocks {
        let p = block.mixer_position;
        let conn = &block.mixer_conn;
        let a = read(&streams, &conn.read, &conn.norm, eps);
        sink.floats("read", Some(p), &a);
        // The shortcut read is taken before the mixer writes.
        let shortcut = match &block.ffn {
            Some((q, _, Ffn::Moe(moe))) => {
                let factors = moe.shortcut_read.as_deref().unwrap_or(&[]);
                let z = read(&streams, factors, &moe.shortcut_norm, eps);
                sink.floats("shortcut_read", Some(*q), &z);
                Some(z)
            }
            _ => None,
        };
        let slot = desc.sublayers[p].slot;
        let m = match &block.mixer {
            Mixer::Gdp(w) => gdp(w, &desc.gdp, eps, &a, &mut gdp_after[slot], par),
            Mixer::Attention(w) => {
                let (m, row) = attention(w, &a, &rows(slot), Some(p), par, sink);
                attn_rows.push(row);
                m
            }
        };
        sink.floats("update", Some(p), &m);
        write(&mut streams, conn, &m);
        sink.floats("streams", Some(p), &streams);

        if let Some((q, conn, ffn)) = &block.ffn {
            let q = *q;
            let f = read(&streams, &conn.read, &conn.norm, eps);
            sink.floats("read", Some(q), &f);
            let u = match ffn {
                Ffn::Dense(w) => {
                    let want_mask = sink.row.is_some();
                    let (u, inner) = feed_forward(&w.w1, &w.w2, &f, desc.act_clamp, par, want_mask);
                    sink.activation(ActivationSite::Dense(q), None, inner);
                    u
                }
                Ffn::Moe(w) => {
                    let tags = MoeTags {
                        keys: "router_keys",
                        topk: "router_topk",
                        latent: Some("routed_latent_normed"),
                        position: Some(q),
                        routed: ActivationSite::Routed(q),
                        shared: ActivationSite::Shared(q),
                    };
                    let z = shortcut.as_deref().unwrap_or(&[]);
                    moe(model, w, z, &f, &tags, sink)?
                }
            };
            sink.floats("update", Some(q), &u);
            write(&mut streams, conn, &u);
            sink.floats("streams", Some(q), &streams);
        }
    }

    let hidden = read(&streams, &model.readout, &model.final_norm, eps);
    Ok(RowState {
        gdp: gdp_after,
        attn: attn_rows,
        mtp: None,
        hidden,
    })
}

/// One step of the MTP draft block for the pair (`token`, `h_in`). Returns `h_out` and the
/// row the step adds to the MTP attention. `swap_inputs` puts the hidden state before the
/// embedding in the input of `mtp_linear` (a probe of the pairing; the model uses the
/// embedding first).
pub(crate) fn mtp_step(
    model: &RefModel,
    token: TokenId,
    h_in: &[f32],
    rows: &RowsView<'_>,
    sink: &mut Sink<'_>,
    swap_inputs: bool,
) -> Result<(Vec<f32>, AttnRow)> {
    let Some(mtp) = &model.mtp else {
        return Err(Error::Mtp("the model has no MTP block".into()));
    };
    let eps = model.desc().norm_eps;
    let par = model.par();
    // Embedding first, then the hidden state.
    let e = rms_norm(&model.embedding_row(token)?, &mtp.norm_e, eps);
    let h = rms_norm(h_in, &mtp.norm_h, eps);
    let pair: Vec<f32> = if swap_inputs {
        h.into_iter().chain(e).collect()
    } else {
        e.into_iter().chain(h).collect()
    };
    let x0 = mtp.linear.mul_par(&pair, par);
    sink.floats("mtp.x0", None, &x0);
    let a = rms_norm(&x0, &mtp.attention_norm, eps);
    let (m, row) = attention(&mtp.attn, &a, rows, None, par, sink);
    let r: Vec<f32> = x0.iter().zip(&m).map(|(x, m)| x + m).collect();
    sink.floats("mtp.after_attention", None, &r);
    let f = rms_norm(&r, &mtp.ffn_norm, eps);
    // The routed path reads the block input, before the attention.
    let z = rms_norm(&x0, &mtp.moe.shortcut_norm, eps);
    let tags = MoeTags {
        keys: "mtp.router_keys",
        topk: "mtp.router_topk",
        latent: None,
        position: None,
        routed: ActivationSite::MtpRouted,
        shared: ActivationSite::MtpShared,
    };
    let u = moe(model, &mtp.moe, &z, &f, &tags, sink)?;
    sink.floats("mtp.ffn_out", None, &u);
    let sum: Vec<f32> = r.iter().zip(&u).map(|(r, u)| r + u).collect();
    Ok((rms_norm(&sum, &mtp.norm, eps), row))
}
