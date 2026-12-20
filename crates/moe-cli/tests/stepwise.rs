//! The engine reads prompts step by step ([`moe_core::Backend::prefill_step`]) in the chunk size
//! the backend prefers, on the scalar reference and on the Vulkan backend (prefill path, one
//! device submission per step):
//!
//! - the generated tokens are those of reading the prompt the old way (chunks of 64 rows through
//!   `forward` and `commit`), for every sampler setting, with and without drafts;
//! - a conversation that writes keeps getting tokens while another one reads 2,000 tokens, and
//!   both end as if alone;
//! - a request cancelled while its prompt is read, sent again, writes the same tokens.
//!
//! The old way runs on a backend that also ignores the draft short list; the Vulkan backend
//! draws MTP drafts from it otherwise, which must not change the tokens either.
//!
//! Needs `MOE_TINY_MODEL_DIR`; the Vulkan cases also a device and `glslc` (or a filled
//! `MOE_VK_CACHE_DIR`). Each case skips itself with a note otherwise.

use std::path::PathBuf;
use std::time::Instant;

use moe_core::{
    Backend, ConversationId, ConversationState, DraftPicker, ModelDesc, MtpDraft, PassOptions,
    PassOutput, PickSpec, PickedDraft, PickedPass, Position, RowRequest, TokenId,
};
use moe_engine::{Engine, EngineConfig, Event, Finish, Policy, Request, SamplerParams};
use moe_ref::{RefBackend, RefModel, WeightMode};
use moe_vk::backend::{VkBackend, VkOptions};

fn model_dir() -> Option<PathBuf> {
    let dir = std::env::var_os("MOE_TINY_MODEL_DIR").map(PathBuf::from);
    if dir.is_none() {
        eprintln!("skipped: MOE_TINY_MODEL_DIR is not set");
    }
    dir
}

fn reference() -> Option<RefBackend> {
    let dir = model_dir()?;
    Some(RefBackend::new(
        RefModel::load(&dir, WeightMode::Fp8).unwrap(),
    ))
}

fn vk_options() -> VkOptions {
    let cache = std::env::var_os("MOE_VK_CACHE_DIR")
        .filter(|d| !d.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("moe-vk-test-cache"));
    VkOptions {
        cache_dir: Some(cache),
        max_context: 4096,
        max_pass_rows: 64,
        max_conversations: 8,
        max_checkpoints: 8,
        // Off by default; on here, so that the drafts drawn from it are compared as well.
        draft_shortlist: true,
        ..VkOptions::default()
    }
}

fn vulkan(test: &str, options: VkOptions) -> Option<VkBackend> {
    let dir = model_dir()?;
    if std::env::var_os("MOE_VK_CACHE_DIR").is_none()
        && !moe_vk::Kernels::new(None).compiler.glslc_available()
    {
        eprintln!("skipped {test}: no glslc and no MOE_VK_CACHE_DIR");
        return None;
    }
    match VkBackend::open(&dir, options) {
        Ok(vk) => Some(vk),
        Err(e) => {
            eprintln!("skipped {test}: no usable Vulkan device ({e})");
            None
        }
    }
}

/// A backend with only the methods it had before prompts could be read step by step: the
/// engine reads through the default implementation (`forward` and `commit` per chunk).
struct Plain<B>(B);

impl<B: Backend> Backend for Plain<B> {
    type Error = B::Error;
    type Checkpoint = B::Checkpoint;

    fn desc(&self) -> &ModelDesc {
        self.0.desc()
    }
    fn open(&mut self, c: ConversationId) -> Result<(), B::Error> {
        self.0.open(c)
    }
    fn close(&mut self, c: ConversationId) -> Result<(), B::Error> {
        self.0.close(c)
    }
    fn committed_len(&self, c: ConversationId) -> Option<Position> {
        self.0.committed_len(c)
    }
    fn forward(&mut self, rows: &[RowRequest], o: &PassOptions) -> Result<PassOutput, B::Error> {
        self.0.forward(rows, o)
    }
    fn commit(&mut self, rows: &[u32]) -> Result<(), B::Error> {
        self.0.commit(rows)
    }
    fn checkpoint(&mut self, c: ConversationId) -> Result<B::Checkpoint, B::Error> {
        self.0.checkpoint(c)
    }
    fn rollback(&mut self, c: ConversationId, cp: &B::Checkpoint) -> Result<(), B::Error> {
        self.0.rollback(c, cp)
    }
    fn export_state(&self, c: ConversationId) -> Result<ConversationState, B::Error> {
        self.0.export_state(c)
    }
    fn import_state(&mut self, c: ConversationId, s: ConversationState) -> Result<(), B::Error> {
        self.0.import_state(c, s)
    }
    fn mtp_draft(
        &mut self,
        c: ConversationId,
        first: TokenId,
        steps: usize,
    ) -> Result<MtpDraft, B::Error> {
        self.0.mtp_draft(c, first, steps)
    }
    fn forward_picked(
        &mut self,
        rows: &[RowRequest],
        specs: &[Option<PickSpec<'_>>],
        o: &PassOptions,
    ) -> Result<PickedPass, B::Error> {
        self.0.forward_picked(rows, specs, o)
    }
    fn mtp_draft_with(
        &mut self,
        c: ConversationId,
        first: TokenId,
        steps: usize,
        picker: &mut dyn DraftPicker,
    ) -> Result<PickedDraft, B::Error> {
        self.0.mtp_draft_with(c, first, steps, picker)
    }
    fn fork(
        &mut self,
        from: ConversationId,
        to: ConversationId,
        cp: Option<&B::Checkpoint>,
    ) -> Result<(), B::Error> {
        self.0.fork(from, to, cp)
    }
}

fn prompt(seed: u64, n: usize) -> Vec<u32> {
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

fn request(prompt: &[u32], max_tokens: u32, sampler: &SamplerParams, seed: u64) -> Request {
    Request {
        sampler: sampler.clone(),
        seed: Some(seed),
        ..Request::new(prompt.to_vec(), max_tokens)
    }
}

fn run(engine: &Engine, request: Request) -> Vec<u32> {
    let (tokens, summary) = engine.generate(request).unwrap().collect().unwrap();
    assert!(
        !matches!(summary.finish, Finish::Error(_) | Finish::Cancelled),
        "{:?}",
        summary.finish
    );
    tokens
}

fn samplers() -> Vec<SamplerParams> {
    vec![
        SamplerParams::greedy(),
        SamplerParams {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.005,
            logit_bias: Vec::new(),
        },
        SamplerParams {
            temperature: 0.8,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
            logit_bias: Vec::new(),
        },
    ]
}

const POLICIES: [Policy; 3] = [Policy::Off, Policy::Gate, Policy::FixedDepth(2)];

fn config(draft: Policy, chunk: usize) -> EngineConfig {
    EngineConfig {
        draft,
        prefill_chunk: chunk,
        max_rows_per_pass: 8,
        ..EngineConfig::default()
    }
}

/// The tokens of every sampler and draft policy, the old way and the new one.
fn compare<B, F>(name: &str, mut make: F, chunks: &[usize])
where
    B: Backend + Send + 'static,
    F: FnMut() -> Option<B>,
{
    let p = prompt(7, 600);
    for sampler in samplers() {
        for policy in POLICIES {
            let Some(backend) = make() else { return };
            let old = Engine::start(Plain(backend), config(policy, 64)).unwrap();
            let want = run(&old, request(&p, 12, &sampler, 41));
            let old_mtp = old.stats().sources.first().map(|s| (s.accepted, s.rows));
            drop(old);
            for &chunk in chunks {
                let Some(backend) = make() else { return };
                let new = Engine::start(backend, config(policy, chunk)).unwrap();
                let got = run(&new, request(&p, 12, &sampler, 41));
                let stats = new.stats();
                // MTP drafts accepted / computed: without the draft short list (old) and
                // with it (the engine hands it to the backend).
                let new_mtp = stats.sources.first().map(|s| (s.accepted, s.rows));
                println!(
                    "{name}: sampler T={} top_k={} top_p={}, {policy:?}, chunk {}: {} steps, {} submissions; MTP accepted/rows {old_mtp:?} -> {new_mtp:?}, short lists sent {}",
                    sampler.temperature,
                    sampler.top_k,
                    sampler.top_p,
                    stats.prefill_chunk,
                    stats.prefill_steps,
                    stats.prefill_submissions,
                    stats.shortlists_sent
                );
                assert_eq!(got, want, "{name}: {sampler:?}, {policy:?}, chunk {chunk}");
            }
        }
    }
}

#[test]
fn reference_tokens_do_not_depend_on_how_the_prompt_is_read() {
    // 0: the backend's preference (64); 250: chunks that end inside the prompt.
    compare("reference", reference, &[0, 250]);
}

#[test]
fn vulkan_tokens_do_not_depend_on_how_the_prompt_is_read() {
    // 0: the backend's preference (2,048, one prefill-path chunk); 256: several chunks.
    compare(
        "vulkan",
        || {
            vulkan(
                "vulkan_tokens_do_not_depend_on_how_the_prompt_is_read",
                vk_options(),
            )
        },
        &[0, 256],
    );
}

/// Short submissions on the prefill path, so that a prompt takes many steps.
fn short_submissions() -> VkOptions {
    let mut o = vk_options();
    o.prefill.budget_s = Some(0.004);
    o.prefill.fill = 1.0;
    o
}

#[test]
fn vulkan_writes_for_one_conversation_while_another_reads_2000_tokens() {
    let test = "vulkan_writes_for_one_conversation_while_another_reads_2000_tokens";
    let sampler = SamplerParams::default();
    let writer_prompt = prompt(8, 30);
    let reader_prompt = prompt(9, 2000);
    let alone = |p: &[u32], n: u32, seed: u64| -> Option<Vec<u32>> {
        let engine = Engine::start(vulkan(test, vk_options())?, config(Policy::Gate, 0)).unwrap();
        Some(run(&engine, request(p, n, &sampler, seed)))
    };
    let Some(want_writer) = alone(&writer_prompt, 160, 1) else {
        return;
    };
    let Some(want_reader) = alone(&reader_prompt, 6, 2) else {
        return;
    };
    let Some(vk) = vulkan(test, short_submissions()) else {
        return;
    };
    let engine = Engine::start(vk, config(Policy::Gate, 0)).unwrap();
    let writer = engine
        .generate(request(&writer_prompt, 160, &sampler, 1))
        .unwrap();
    // The writer writes before the long prompt arrives.
    let mut writer_tokens = Vec::new();
    while writer_tokens.is_empty() {
        if let Some(Event::Token { id, .. }) = writer.recv() {
            writer_tokens.push(id);
        }
    }
    let reader = engine
        .generate(request(&reader_prompt, 6, &sampler, 2))
        .unwrap();
    let reader_thread = std::thread::spawn(move || {
        let mut tokens = Vec::new();
        let mut read_at = None;
        while let Some(event) = reader.recv() {
            match event {
                Event::Prompt {
                    processed: 1999, ..
                } => {
                    read_at = Some(Instant::now());
                }
                Event::Token { id, .. } => tokens.push(id),
                Event::End(summary) => {
                    assert_eq!(summary.finish, Finish::Length);
                    break;
                }
                Event::Prompt { .. } => {}
            }
        }
        (tokens, read_at.expect("progress to the end of the prompt"))
    });
    let mut stamps = Vec::new();
    while let Some(event) = writer.recv() {
        match event {
            Event::Token { id, .. } => {
                writer_tokens.push(id);
                stamps.push(Instant::now());
            }
            Event::End(summary) => {
                assert_eq!(summary.finish, Finish::Length);
                break;
            }
            Event::Prompt { .. } => {}
        }
    }
    let (reader_tokens, read_at) = reader_thread.join().unwrap();
    let stats = engine.stats();
    let before = stamps.iter().filter(|t| **t < read_at).count();
    println!(
        "{test}: {} prefill steps ({} submissions, chunk {}), {} writing passes in between, {before} writer tokens before the prompt was in, longest step {:.4} s, {:.0} prompt tokens/s",
        stats.prefill_steps,
        stats.prefill_submissions,
        stats.prefill_chunk,
        stats.prefill_interleaved_passes,
        stats.prefill_longest_step_s,
        stats.prefill_rows as f64 / stats.prefill_seconds.max(1e-9)
    );
    assert!(stats.prefill_interleaved_passes >= 5);
    assert!(
        before >= 5,
        "{before} writer tokens while the prompt was read"
    );
    assert_eq!(writer_tokens, want_writer);
    assert_eq!(reader_tokens, want_reader);
}

#[test]
fn vulkan_cancelled_prompt_continues_with_the_same_tokens() {
    let test = "vulkan_cancelled_prompt_continues_with_the_same_tokens";
    let sampler = SamplerParams::default();
    let p = prompt(10, 1800);
    let Some(vk) = vulkan(test, vk_options()) else {
        return;
    };
    let want = run(
        &Engine::start(vk, config(Policy::Gate, 0)).unwrap(),
        request(&p, 8, &sampler, 3),
    );
    let Some(vk) = vulkan(test, short_submissions()) else {
        return;
    };
    // Chunks of 512: resuming points at 512, 1024, 1536 and the end.
    let engine = Engine::start(vk, config(Policy::Gate, 512)).unwrap();
    let generation = engine.generate(request(&p, 8, &sampler, 3)).unwrap();
    loop {
        match generation.recv().unwrap() {
            Event::Prompt { processed, .. } if processed >= 1024 => break,
            Event::Prompt { .. } => {}
            other => panic!("unexpected {other:?}"),
        }
    }
    generation.cancel();
    while !matches!(generation.recv(), Some(Event::End(_)) | None) {}
    let stats = engine.stats();
    println!(
        "{test}: held {} tokens after the cancellation ({} aborted)",
        stats.held_tokens, stats.prefill_aborts
    );
    assert_eq!(stats.prefill_aborts, 1);
    assert!(stats.held_tokens >= 1024 && stats.held_tokens < 1799);
    assert_eq!(stats.held_tokens % 512, 0);
    let (tokens, summary) = engine
        .generate(request(&p, 8, &sampler, 3))
        .unwrap()
        .collect()
        .unwrap();
    assert_eq!(u64::from(summary.cached_tokens), stats.held_tokens);
    assert_eq!(tokens, want);
}
