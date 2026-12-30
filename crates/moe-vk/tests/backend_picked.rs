//! The interface paths of the backend that work on the device: tokens
//! instead of logit rows (`forward_picked`), drafts drawn with the noise of
//! the sampler (`mtp_draft_with` with a picker that names its sampler),
//! and `fork` (GDP slot copied on the device, store pages shared).
//!
//! Every token must equal the token of the logit path on the same backend
//! and the token the reference backend picks, greedily and with the vendor's
//! sampler. Needs a device, `glslc` and `MOE_TINY_MODEL_DIR`; skips otherwise.

mod backend_support;

use backend_support::Checkpoint;
use moe_core::backend::{DraftPick, DraftPicker, PickSpec};
use moe_core::{Backend, PassOptions, Row, RowRequest};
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
            (s % 262_144) as u32
        })
        .collect()
}

fn chain(conversation: u64, start: usize, toks: &[u32], logits: bool) -> Vec<RowRequest> {
    toks.iter()
        .enumerate()
        .map(|(i, t)| RowRequest {
            row: Row {
                conversation,
                position: (start + i) as u64,
                parent: (i > 0).then(|| i as u32 - 1),
            },
            token: *t,
            logits,
        })
        .collect()
}

fn one(conversation: u64, position: usize, token: u32, logits: bool) -> [RowRequest; 1] {
    [RowRequest {
        row: Row {
            conversation,
            position: position as u64,
            parent: None,
        },
        token,
        logits,
    }]
}

/// Draws like the sampler; optionally names its sampler so the backend may
/// draw on the device.
struct Picker {
    params: SamplerParams,
    seed: u64,
    named: bool,
    calls: usize,
}

impl DraftPicker for Picker {
    fn pick(&mut self, _c: u64, position: u64, logits: &[f32]) -> Option<DraftPick> {
        self.calls += 1;
        let t = moe_sample::sample(logits, &self.params, self.seed, position)
            .ok()?
            .token;
        Some(DraftPick {
            token: t,
            probability: 0.5,
        })
    }

    fn sampling(&self, _c: u64) -> Option<(SamplerParams, u64)> {
        self.named.then(|| (self.params.clone(), self.seed))
    }
}

#[test]
fn picked_tokens_and_drafts_equal_the_logit_path_and_the_reference() {
    let test = "picked_tokens_and_drafts_equal_the_logit_path_and_the_reference";
    for checkpoint in [Checkpoint::Tiny, Checkpoint::TinyX32] {
        let opts = VkOptions {
            max_context: 4096,
            ..VkOptions::default()
        };
        let Some(mut vk) = backend_support::backend(checkpoint, test, opts) else {
            return;
        };
        let dir = checkpoint.dir().expect("model");
        let mut rf = RefBackend::new(RefModel::load(&dir, WeightMode::Fp8).unwrap());
        let mtp = PassOptions { mtp_context: true };
        for (label, params) in [
            ("greedy", SamplerParams::greedy()),
            ("vendor", SamplerParams::default()),
        ] {
            let all = tokens(11, 20);
            // The prompt without its last token; that one is the first row
            // whose successor is picked.
            let prompt = &all[..19];
            // Conversation 1: picked on the device; 2: logit path; the
            // reference picks through its own forward_picked.
            for c in [1u64, 2] {
                vk.open(c).unwrap();
                vk.forward(&chain(c, 0, prompt, false), &mtp).unwrap();
                vk.commit(&(0..prompt.len() as u32).collect::<Vec<_>>())
                    .unwrap();
            }
            rf.open(1).unwrap();
            rf.forward(&chain(1, 0, prompt, false), &mtp).unwrap();
            rf.commit(&(0..prompt.len() as u32).collect::<Vec<_>>())
                .unwrap();
            let mut token = all[19];
            let (mut same_logit, mut same_ref) = (0, 0);
            let steps = 10;
            for at in (all.len()..).take(steps) {
                // A client may supply top_p even for a greedy target. Alternate
                // both settings on the same history, leaving the drafter alone.
                let mut target = params.clone();
                if target.temperature == 0.0 && at % 2 == 0 {
                    target.top_p = 0.9;
                }
                let spec = PickSpec {
                    params: &target,
                    seed: 4,
                    position: at as u64,
                };
                let picked = vk
                    .forward_picked(&one(1, at - 1, token, false), &[Some(spec)], &mtp)
                    .unwrap();
                assert!(picked.output.logits(0).is_none(), "no logit row back");
                let mine = picked.picks[0].clone().unwrap().unwrap().token;
                let read = vk.last.host_read_bytes;
                vk.commit(&[0]).unwrap();
                let full = vk.forward(&one(2, at - 1, token, true), &mtp).unwrap();
                if target.temperature == 0.0 {
                    // The same pass reads eight result words instead of the vocabulary.
                    assert_eq!(
                        read + 4 * vk.desc().vocab as u64,
                        vk.last.host_read_bytes + 32
                    );
                }
                let host = moe_core::pick_from_logits(full.logits(0).unwrap(), &spec)
                    .unwrap()
                    .token;
                vk.commit(&[0]).unwrap();
                let theirs = rf
                    .forward_picked(&one(1, at - 1, token, false), &[Some(spec)], &mtp)
                    .unwrap()
                    .picks[0]
                    .clone()
                    .unwrap()
                    .unwrap()
                    .token;
                same_logit += usize::from(mine == host);
                same_ref += usize::from(mine == theirs);
                rf.commit(&[0]).unwrap();
                token = theirs;
            }
            println!(
                "{} {label}: forward_picked {same_logit}/{steps} equal to the logit path, {same_ref}/{steps} to the reference",
                checkpoint.name()
            );
            assert_eq!(same_logit, steps, "{label}");
            assert_eq!(same_ref, steps, "{label}");

            // Drafts: device-drawn (picker names its sampler), host-picked
            // (it does not) and the reference with the same picker.
            let mut device = Picker {
                params: params.clone(),
                seed: 6,
                named: true,
                calls: 0,
            };
            let mut hosted = Picker {
                params: params.clone(),
                seed: 6,
                named: false,
                calls: 0,
            };
            let mut reference = Picker {
                params: params.clone(),
                seed: 6,
                named: false,
                calls: 0,
            };
            let a = vk.mtp_draft_with(1, token, 3, &mut device).unwrap();
            let b = vk.mtp_draft_with(1, token, 3, &mut hosted).unwrap();
            let r = rf.mtp_draft_with(1, token, 3, &mut reference).unwrap();
            println!(
                "{} {label}: drafts device {:?}, host {:?}, reference {:?}",
                checkpoint.name(),
                a.tokens,
                b.tokens,
                r.tokens
            );
            assert_eq!(device.calls, 0, "drawn on the device");
            assert_eq!(a.tokens, b.tokens);
            assert_eq!(a.tokens, r.tokens);
            assert!(a.picked());
            for c in [1u64, 2] {
                vk.close(c).unwrap();
            }
            rf.close(1).unwrap();
        }
    }
}

#[test]
fn a_fork_continues_like_the_original() {
    let test = "a_fork_continues_like_the_original";
    let opts = VkOptions {
        max_context: 4096,
        ..VkOptions::default()
    };
    let Some(mut vk) = backend_support::backend(Checkpoint::TinyX32, test, opts) else {
        return;
    };
    let mtp = PassOptions { mtp_context: true };
    // 300 tokens: more than one page of the stores, so the fork shares a
    // full page and a partial one.
    let prompt = tokens(5, 300);
    vk.open(1).unwrap();
    for (i, part) in prompt.chunks(60).enumerate() {
        vk.forward(&chain(1, i * 60, part, false), &mtp).unwrap();
        vk.commit(&(0..part.len() as u32).collect::<Vec<_>>())
            .unwrap();
    }
    let cp_at = 300;
    let cp = vk.checkpoint(1).unwrap();
    let more = tokens(6, 20);
    vk.fork(1, 2, None).unwrap();
    // Original and fork take the same tokens: same logits, bit for bit.
    let a = vk.forward(&chain(1, cp_at, &more, true), &mtp).unwrap();
    vk.commit(&(0..20).collect::<Vec<_>>()).unwrap();
    let b = vk.forward(&chain(2, cp_at, &more, true), &mtp).unwrap();
    vk.commit(&(0..20).collect::<Vec<_>>()).unwrap();
    for r in 0..20 {
        assert_eq!(a.logits(r).unwrap(), b.logits(r).unwrap(), "row {r}");
    }
    // A fork at the checkpoint continues like the original at that point.
    vk.fork(1, 3, Some(&cp)).unwrap();
    assert_eq!(vk.committed_len(3), Some(300));
    let c = vk.forward(&chain(3, cp_at, &more, true), &mtp).unwrap();
    vk.commit(&(0..20).collect::<Vec<_>>()).unwrap();
    for r in 0..20 {
        assert_eq!(a.logits(r).unwrap(), c.logits(r).unwrap(), "row {r}");
    }
    // The original is untouched by the forks' writes.
    assert_eq!(vk.committed_len(1), Some(320));
    println!("fork: two copies continue bit for bit like the original");
}
