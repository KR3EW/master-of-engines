//! Draft tokens from a short list ([`Backend::set_draft_shortlist`]): the MTP head draws from
//! the listed tokens only and reads only their rows of the output matrix. With a list that holds
//! the tokens the whole vocabulary would give, the draft is the same; with any list, every draft
//! token is on it. The bytes the head reads per draft step are counted. A draw from a list
//! runs inside the submission of its draft step; as a submission of its own it gives the same
//! tokens, confidences and hidden states (greedy and with the keyed noise of a sampler).
//!
//! Needs a device, `glslc` (or a filled `MOE_VK_CACHE_DIR`) and `MOE_TINY_MODEL_DIR`; skips
//! otherwise.

mod backend_support;

use backend_support::Checkpoint;
use moe_core::{Backend, DraftPick, DraftPicker, PassOptions, Row, RowRequest};
use moe_sample::SamplerParams;
use moe_vk::backend::VkOptions;

/// Draws draft tokens with the keyed noise of a sampler, as the engine's coupled picker does
/// (the device draws on its own with the same key).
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

fn tokens(seed: u64, n: usize) -> Vec<u32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % 131_072) as u32
        })
        .collect()
}

#[test]
fn drafts_from_the_short_list() {
    let test = "drafts_from_the_short_list";
    let opts = VkOptions {
        max_context: 2048,
        max_pass_rows: 64,
        draft_shortlist: true,
        ..VkOptions::default()
    };
    let Some(mut vk) = backend_support::backend(Checkpoint::Tiny, test, opts) else {
        return;
    };
    if vk.desc().mtp.is_none() {
        eprintln!("SKIP {test}: the model has no MTP block");
        return;
    }
    let prompt = tokens(3, 40);
    vk.open(1).unwrap();
    let rows: Vec<RowRequest> = prompt
        .iter()
        .enumerate()
        .map(|(i, t)| RowRequest {
            row: Row {
                conversation: 1,
                position: i as u64,
                parent: i.checked_sub(1).map(|p| p as u32),
            },
            token: *t,
            logits: false,
        })
        .collect();
    vk.forward(&rows, &PassOptions { mtp_context: true })
        .unwrap();
    vk.commit(&(0..40).collect::<Vec<_>>()).unwrap();
    let first = 777;
    // The whole vocabulary.
    let full = vk.mtp_draft(1, first, 3).unwrap();
    let full_bytes = vk.last.draft_head_bytes;
    assert_eq!(vk.last.draft_steps, 3);
    assert_eq!(vk.last.draft_shortlist_steps, 0);
    // A list with those tokens and others: the same draft.
    let mut list: Vec<u32> = (0..1000).map(|i| i * 97 + 5).collect();
    list.extend(&full.tokens);
    vk.set_draft_shortlist(1, &list);
    let short = vk.mtp_draft(1, first, 3).unwrap();
    let short_bytes = vk.last.draft_head_bytes;
    let short_submissions = vk.last.submissions;
    assert_eq!(vk.last.draft_shortlist_steps, 3);
    assert_eq!(short.tokens, full.tokens);
    // The head over the list as a submission of its own: the same draft, the same bytes,
    // one more submission per step.
    let sampler = SamplerParams {
        temperature: 1.0,
        min_p: 0.005,
        ..SamplerParams::default()
    };
    let coupled = vk
        .mtp_draft_with(1, first, 3, &mut Coupled(sampler.clone(), 11))
        .unwrap();
    assert_eq!(vk.last.draft_shortlist_steps, 3);
    assert!(coupled.tokens.iter().all(|t| list.contains(t)));
    vk.set_draft_shortlist_in_step(false);
    let apart = vk.mtp_draft(1, first, 3).unwrap();
    assert_eq!(vk.last.draft_shortlist_steps, 3);
    assert_eq!(apart.tokens, short.tokens);
    assert_eq!(apart.hidden, short.hidden);
    assert_eq!(vk.last.draft_head_bytes, short_bytes);
    assert_eq!(vk.last.submissions, short_submissions + 3);
    let coupled_apart = vk
        .mtp_draft_with(1, first, 3, &mut Coupled(sampler, 11))
        .unwrap();
    assert_eq!(coupled_apart.tokens, coupled.tokens);
    assert_eq!(coupled_apart.probabilities, coupled.probabilities);
    assert_eq!(coupled_apart.hidden, coupled.hidden);
    vk.set_draft_shortlist_in_step(true);
    // The hidden states do not depend on the list.
    assert_eq!(short.hidden, full.hidden);
    let vocab = vk.desc().vocab as f64;
    println!(
        "{test}: head bytes per draft step {} (whole vocabulary) / {} (list of {} tokens), ratio {:.4} (tokens {:.4})",
        full_bytes / 3,
        short_bytes / 3,
        list.len(),
        short_bytes as f64 / full_bytes as f64,
        list.len() as f64 / vocab
    );
    assert!(short_bytes * 50 < full_bytes);
    // A list without them: every draft token is on the list.
    let other: Vec<u32> = (0..500).map(|i| i * 131 + 11).collect();
    vk.set_draft_shortlist(1, &other);
    let drafted = vk.mtp_draft(1, first, 3).unwrap();
    assert!(
        drafted.tokens.iter().all(|t| other.contains(t)),
        "{:?}",
        drafted.tokens
    );
    vk.set_draft_shortlist_in_step(false);
    assert_eq!(vk.mtp_draft(1, first, 3).unwrap().tokens, drafted.tokens);
    vk.set_draft_shortlist_in_step(true);
    // An empty list switches it off again.
    vk.set_draft_shortlist(1, &[]);
    let again = vk.mtp_draft(1, first, 3).unwrap();
    assert_eq!(again.tokens, full.tokens);
    assert_eq!(vk.last.draft_shortlist_steps, 0);
    // The committed state is untouched by all of it.
    assert_eq!(vk.committed_len(1), Some(40));
}
