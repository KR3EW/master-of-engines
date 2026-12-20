//! Threads, row statistics and the limit on uncommitted rows.
//!
//! "The same" always means the same bits. Needs `MOE_TINY_MODEL_DIR`; skips itself without it.

mod common;

use common::{Checkpoint, Golden};
use moe_core::{Backend, ConversationState, PassOptions, PassOutput, Row, RowRequest};
use moe_ref::math::Par;
use moe_ref::{ActivationSite, Error, RefBackend, WeightMode};

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn chain(tokens: &[u32], logits: bool) -> Vec<RowRequest> {
    tokens
        .iter()
        .enumerate()
        .map(|(i, &token)| RowRequest {
            row: Row {
                conversation: 1,
                position: i as u64,
                parent: i.checked_sub(1).map(|p| p as u32),
            },
            token,
            logits,
        })
        .collect()
}

struct Run {
    output: PassOutput,
    state: ConversationState,
    draft_tokens: Vec<u32>,
    draft_hidden: Vec<f32>,
}

fn run(checkpoint: Checkpoint, par: Par, tokens: &[u32]) -> Option<Run> {
    let mut model = checkpoint.load(WeightMode::Fp8)?;
    model.set_par(par);
    assert_eq!(model.par(), par);
    let mut backend = RefBackend::new(model);
    backend.open(1).unwrap();
    let output = backend
        .forward(&chain(tokens, true), &PassOptions { mtp_context: true })
        .unwrap();
    let all: Vec<u32> = (0..tokens.len() as u32).collect();
    backend.commit(&all).unwrap();
    let draft = backend.mtp_draft(1, tokens[0], 3).unwrap();
    Some(Run {
        output,
        state: backend.export_state(1).unwrap(),
        draft_tokens: draft.tokens,
        draft_hidden: draft.hidden,
    })
}

/// One thread, threads for every product and the default give the same bits everywhere:
/// hidden states, logits, MTP context, the committed state and the MTP draft.
#[test]
fn threads_do_not_change_a_bit() {
    for checkpoint in [Checkpoint::Tiny, Checkpoint::TinyX32] {
        let Some(_) = checkpoint.dir() else { return };
        let all = Golden::open(checkpoint).tokens("s64");
        // Threads for every product, however small, are slow on a tiny model: a short prefix
        // exercises every threaded path. The default is compared on the whole sequence.
        for (par, tokens) in [(Par::ALWAYS, &all[..12]), (Par::AUTO, &all[..])] {
            let serial = run(checkpoint, Par::SERIAL, tokens).unwrap();
            let threaded = run(checkpoint, par, tokens).unwrap();
            for row in 0..tokens.len() {
                let (a, b) = (&serial.output, &threaded.output);
                assert_eq!(bits(a.hidden(row)), bits(b.hidden(row)), "hidden {row}");
                assert_eq!(
                    a.logits(row).map(bits),
                    b.logits(row).map(bits),
                    "logits {row}"
                );
                assert_eq!(a.mtp_hidden(row).map(bits), b.mtp_hidden(row).map(bits));
            }
            assert_eq!(serial.draft_tokens, threaded.draft_tokens);
            assert_eq!(bits(&serial.draft_hidden), bits(&threaded.draft_hidden));
            let (a, b) = (&serial.state, &threaded.state);
            assert_eq!(a.tokens, b.tokens);
            assert_eq!(bits(&a.last_hidden), bits(&b.last_hidden));
            for (x, y) in a.gdp.iter().zip(&b.gdp) {
                assert_eq!(bits(&x.z), bits(&y.z));
                assert_eq!(bits(&x.window), bits(&y.window));
            }
            assert_eq!(a, b, "{} {par:?}", checkpoint.name());
        }
    }
}

/// The per-row records agree with the trace (chosen experts) and with the summed counters.
#[test]
fn row_statistics_match_trace_and_counters() {
    for checkpoint in [Checkpoint::Tiny, Checkpoint::TinyX32] {
        let Some(model) = checkpoint.load(WeightMode::Fp8) else {
            return;
        };
        let tokens = Golden::open(checkpoint).tokens("s8");
        let top_k = model.desc().moe.top_k;
        let hidden = model.desc().moe.hidden as u32;
        let mut backend = RefBackend::new(model);
        backend.open(1).unwrap();
        backend.set_trace(true);
        backend.set_row_stats(true);
        backend
            .forward(&chain(&tokens, false), &PassOptions { mtp_context: true })
            .unwrap();
        let rows = backend.take_row_stats();
        let trace = backend.take_trace();
        assert_eq!(rows.len(), tokens.len());
        assert!(backend.take_row_stats().is_empty());

        // Chosen experts per routed site, row after row, as the trace has them.
        let mut routed_sites = 0;
        for (name, chosen) in &trace.ints {
            let Some(position) = name.strip_prefix("router_topk.") else {
                continue;
            };
            let site = ActivationSite::Routed(position.parse().unwrap());
            routed_sites += 1;
            let mine: Vec<i32> = rows
                .iter()
                .flat_map(|row| row.experts(site))
                .map(|e| e as i32)
                .collect();
            assert_eq!(&mine, chosen, "{name}");
            assert_eq!(mine.len(), tokens.len() * top_k);
        }
        assert!(routed_sites > 0);

        // Zeros per site: records against the counters of the backend.
        let stats = backend.activation_stats().clone();
        for (site, count) in &stats.sites {
            let records = rows
                .iter()
                .flat_map(|row| &row.records)
                .filter(|record| record.site == *site);
            let (mut zeros, mut total) = (0u64, 0u64);
            for record in records {
                assert_eq!(record.zero_mask.len(), record.width.div_ceil(64) as usize);
                if matches!(site, ActivationSite::Routed(_) | ActivationSite::MtpRouted) {
                    assert_eq!(record.width, hidden);
                    assert!(record.expert.is_some());
                } else {
                    assert!(record.expert.is_none());
                }
                zeros += record.zeros() as u64;
                total += record.width as u64;
            }
            assert_eq!((zeros, total), (count.zeros, count.total), "{site:?}");
            assert!(total > 0);
        }
        // The MTP block ran for every row but the first and was recorded with it.
        assert!(stats.sites.contains_key(&ActivationSite::MtpRouted));
        assert_eq!(rows[0].experts(ActivationSite::MtpRouted).len(), 0);
        assert_eq!(rows[1].experts(ActivationSite::MtpRouted).len(), top_k);

        // Recording off: nothing is kept.
        backend.set_row_stats(false);
        backend
            .forward(&chain(&tokens[..2], false), &PassOptions::default())
            .unwrap();
        assert!(backend.take_row_stats().is_empty());
    }
}

/// A pass whose uncommitted rows would exceed the limit is refused before it computes.
#[test]
fn a_pass_above_the_pending_limit_is_refused() {
    let Some(model) = Checkpoint::Tiny.load(WeightMode::Fp8) else {
        return;
    };
    let tokens = Golden::open(Checkpoint::Tiny).tokens("s8");
    let mut backend = RefBackend::new(model);
    backend.open(1).unwrap();
    let row = backend.pending_row_bytes(false);
    let with_logits = backend.pending_row_bytes(true);
    assert_eq!(with_logits - row, backend.desc().vocab as u64 * 4);
    assert!(row > 0);
    backend.set_max_pending_bytes(3 * row);
    assert_eq!(backend.max_pending_bytes(), 3 * row);

    let error = backend
        .forward(&chain(&tokens[..4], false), &PassOptions::default())
        .unwrap_err();
    assert!(matches!(error, Error::Limit(_)), "{error}");
    // Nothing was computed or left pending.
    assert!(backend.commit(&[0]).is_err());
    assert!(backend.activation_stats().sites.is_empty());
    // One row with logits is above the limit as well, three without are fine.
    assert!(
        backend
            .forward(&chain(&tokens[..1], true), &PassOptions::default())
            .is_err()
    );
    backend
        .forward(&chain(&tokens[..3], false), &PassOptions::default())
        .unwrap();
    backend.commit(&[0, 1, 2]).unwrap();
    assert_eq!(backend.committed_len(1), Some(3));
}
