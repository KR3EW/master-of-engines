//! MTP drafts in the order the engine produces them: a prompt read through
//! the prefill path, then passes of one mandatory row plus draft rows, of
//! which only a prefix is committed, each followed by a draft from the
//! committed end. After every commit the drafts (tokens and hidden states) of
//! this backend must equal those of the reference backend.
//!
//! Needs a device, `glslc` and `MOE_TINY_MODEL_DIR`; skips otherwise.

mod backend_support;

use backend_support::Checkpoint;
use moe_core::{
    Backend, DraftPick, DraftPicker, PassOptions, PickSpec, PrefillOutput, PrefillRequest, Row,
    RowRequest,
};
use moe_ref::{RefBackend, RefModel, WeightMode};
use moe_sample::SamplerParams;
use moe_vk::backend::VkOptions;

fn tokens(seed: u64, n: usize) -> Vec<u32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (1000 + s % 200_000) as u32
        })
        .collect()
}

fn chain(conversation: u64, start: u64, toks: &[u32]) -> Vec<RowRequest> {
    toks.iter()
        .enumerate()
        .map(|(i, t)| RowRequest {
            row: Row {
                conversation,
                position: start + i as u64,
                parent: (i > 0).then(|| i as u32 - 1),
            },
            token: *t,
            logits: false,
        })
        .collect()
}

/// Draws draft tokens like the engine's coupled picker: the sampler of the conversation with
/// its keyed noise (the device draws on its own with the same key).
struct Coupled(SamplerParams, u64);

impl DraftPicker for Coupled {
    fn pick(&mut self, _conversation: u64, position: u64, logits: &[f32]) -> Option<DraftPick> {
        let c = moe_sample::sample(logits, &self.0, self.1, position).ok()?;
        Some(DraftPick {
            token: c.token,
            probability: 0.5,
        })
    }

    fn sampling(&self, _conversation: u64) -> Option<(SamplerParams, u64)> {
        Some((self.0.clone(), self.1))
    }
}

fn max_scaled(a: &[f32], b: &[f32]) -> f64 {
    let rms = (b.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>() / b.len().max(1) as f64).sqrt();
    a.iter()
        .zip(b)
        .map(|(x, y)| f64::from((x - y).abs()))
        .fold(0.0, f64::max)
        / rms.max(1e-30)
}

#[test]
fn drafts_after_partial_commits_equal_the_reference() {
    let opts = VkOptions {
        max_context: 4096,
        ..VkOptions::default()
    };
    let Some(mut b) = backend_support::backend(Checkpoint::TinyX32, "drafts_in_engine_order", opts)
    else {
        return;
    };
    let dir = Checkpoint::TinyX32.dir().expect("model");
    let mut r = RefBackend::new(RefModel::load(&dir, WeightMode::Fp8).unwrap());
    let mtp = PassOptions { mtp_context: true };
    let prompt = tokens(3, 70);
    let extra = tokens(9, 1200);
    let conv = 1;
    b.open(conv).unwrap();
    r.open(conv).unwrap();
    // The prompt without its last token through the prefill path of the
    // device, as the engine reads it.
    let head = &prompt[..prompt.len() - 1];
    let mut task = b
        .prefill_begin(PrefillRequest {
            conversation: conv,
            tokens: head.to_vec(),
            checkpoints_at: Vec::new(),
            outputs: Vec::<PrefillOutput>::new(),
            options: mtp,
            chunk: 0,
        })
        .unwrap();
    while !b.prefill_step(&mut task).unwrap().done {}
    r.forward(&chain(conv, 0, head), &mtp).unwrap();
    r.commit(&(0..head.len() as u32).collect::<Vec<_>>())
        .unwrap();
    assert_eq!(b.committed_len(conv), Some(head.len() as u64));

    let greedy = SamplerParams::greedy();
    let mut first = prompt[prompt.len() - 1];
    let mut len = head.len() as u64;
    let mut next_extra = 0usize;
    let mut worst = 0f64;
    let mut coupled_steps = 0;
    for step in 0..220 {
        // Draft from the committed end on both backends: greedy, and every other time drawn
        // with the sampler's keyed noise (on the device by the head itself).
        let depth = 1 + step % 3;
        if len > head.len() as u64 {
            let d = b.mtp_draft(conv, first, depth).unwrap();
            let e = r.mtp_draft(conv, first, depth).unwrap();
            assert_eq!(
                d.tokens, e.tokens,
                "step {step}, length {len}: draft tokens"
            );
            let s = max_scaled(&d.hidden, &e.hidden);
            worst = worst.max(s);
            assert!(s < 2e-4, "step {step}: draft hidden {s}");
            if step % 2 == 0 {
                let params = SamplerParams::default();
                let d = b
                    .mtp_draft_with(conv, first, depth, &mut Coupled(params.clone(), 17))
                    .unwrap();
                let e = r
                    .mtp_draft_with(conv, first, depth, &mut Coupled(params, 17))
                    .unwrap();
                assert_eq!(
                    d.tokens, e.tokens,
                    "step {step}, length {len}: coupled draft"
                );
                coupled_steps += d.tokens.len();
            }
        }
        // The pass: the mandatory row and three draft rows (other tokens, so
        // that the commit decides what stays).
        let rows_tokens: Vec<u32> = std::iter::once(first)
            .chain(extra[next_extra..next_extra + 3].iter().copied())
            .collect();
        next_extra += 3;
        let rows = chain(conv, len, &rows_tokens);
        let specs: Vec<Option<PickSpec<'_>>> = rows
            .iter()
            .map(|row| {
                Some(PickSpec {
                    params: &greedy,
                    seed: 1,
                    position: row.row.position + 1,
                })
            })
            .collect();
        // Now and then the whole pass is dropped and computed again.
        if step % 7 == 3 {
            b.forward_picked(&rows, &specs, &mtp).unwrap();
            r.forward(&chain(conv, len, &rows_tokens), &mtp).unwrap();
            b.commit(&[]).unwrap();
            r.commit(&[]).unwrap();
        }
        let dv = b.forward_picked(&rows, &specs, &mtp).unwrap();
        let rv = r.forward(&chain(conv, len, &rows_tokens), &mtp).unwrap();
        for i in 0..rows.len() {
            let s = max_scaled(dv.output.hidden(i), rv.hidden(i));
            assert!(s < 2e-4, "step {step} row {i}: hidden {s}");
            if let (Some(x), Some(y)) = (dv.output.mtp_hidden(i), rv.mtp_hidden(i)) {
                let s = max_scaled(x, y);
                assert!(s < 2e-4, "step {step} row {i}: MTP hidden {s}");
            }
        }
        // Keep 1 to 4 rows; the next mandatory token is a fresh one.
        let keep = 1 + (step * 7 + 3) % 4;
        let all: Vec<u32> = (0..keep as u32).collect();
        b.commit(&all).unwrap();
        r.commit(&all).unwrap();
        len += keep as u64;
        first = extra[900 + step];
        assert_eq!(b.committed_len(conv), Some(len));
    }
    assert!(
        len > 500,
        "the conversation crosses page boundaries ({len} tokens)"
    );
    eprintln!(
        "drafts in engine order: 220 passes up to {len} tokens, {coupled_steps} coupled draft \
         tokens, largest draft deviation {worst:.2e} of the RMS"
    );
}
