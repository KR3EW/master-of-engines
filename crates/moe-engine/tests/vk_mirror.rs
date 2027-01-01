//! The engine on the Vulkan backend and the reference backend at once: a backend that runs
//! every call on both and compares what the engine sees (hidden states, MTP hidden states,
//! draft tokens and their hidden states). The engine drafts with the MTP block, verifies, and
//! commits only what is accepted, so the draft state of the backend goes through exactly the
//! sequence of calls a real generation makes.
//!
//! Needs a Vulkan device and `MOE_TINY_MODEL_DIR`; skips otherwise.

use std::sync::{Arc, Mutex};

use moe_core::{
    Backend, ConversationId, ConversationState, DraftPick, DraftPicker, ModelDesc, MtpDraft,
    PassOptions, PassOutput, PickSpec, PickedDraft, PickedPass, Position, RowRequest, TokenId,
};
use moe_engine::{CopyConfig, Engine, EngineConfig, Policy, Request, SamplerParams};
use moe_ref::{RefBackend, RefModel, WeightMode};
use moe_tokenizer::{ChatRequest, Message, PromptFormat, Tekken};
use moe_vk::backend::{VkBackend, VkOptions};

#[derive(Debug)]
struct MirrorError(String);

impl std::fmt::Display for MirrorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for MirrorError {}

fn err(e: impl std::fmt::Display) -> MirrorError {
    MirrorError(e.to_string())
}

#[derive(Debug, Default)]
struct Report {
    rows: u64,
    worst_hidden: f64,
    worst_mtp_hidden: f64,
    drafts: u64,
    draft_tokens: u64,
    draft_token_mismatches: u64,
    worst_draft_hidden: f64,
    first_mismatch: Option<String>,
}

struct Mirror {
    vk: VkBackend,
    r: RefBackend,
    report: Arc<Mutex<Report>>,
}

fn scaled(a: &[f32], b: &[f32]) -> f64 {
    let rms = (b.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>() / b.len().max(1) as f64).sqrt();
    a.iter()
        .zip(b)
        .map(|(x, y)| f64::from((x - y).abs()))
        .fold(0.0, f64::max)
        / rms.max(1e-30)
}

impl Mirror {
    fn compare(&self, a: &PassOutput, b: &PassOutput) {
        let mut rep = self.report.lock().unwrap();
        for i in 0..a.rows() {
            rep.rows += 1;
            rep.worst_hidden = rep.worst_hidden.max(scaled(a.hidden(i), b.hidden(i)));
            if let (Some(x), Some(y)) = (a.mtp_hidden(i), b.mtp_hidden(i)) {
                rep.worst_mtp_hidden = rep.worst_mtp_hidden.max(scaled(x, y));
            }
        }
    }

    fn compare_draft(&self, what: &str, a: &[u32], ah: &[f32], b: &[u32], bh: &[f32]) {
        let mut rep = self.report.lock().unwrap();
        rep.drafts += 1;
        rep.draft_tokens += a.len() as u64;
        let same = a.iter().zip(b).take_while(|(x, y)| x == y).count();
        if same < a.len().min(b.len()) || a.len() != b.len() {
            rep.draft_token_mismatches += 1;
            if rep.first_mismatch.is_none() {
                rep.first_mismatch = Some(format!("{what}: device {a:?}, reference {b:?}"));
            }
        }
        let d = self.vk.desc().dim;
        let n = same.min(ah.len() / d).min(bh.len() / d);
        if n > 0 {
            rep.worst_draft_hidden = rep
                .worst_draft_hidden
                .max(scaled(&ah[..n * d], &bh[..n * d]));
        }
    }
}

/// Picks the tokens the device picked, so that the reference drafts the same chain.
struct Replay<'a> {
    inner: &'a mut dyn DraftPicker,
    log: Vec<u32>,
}

impl DraftPicker for Replay<'_> {
    fn pick(&mut self, conversation: u64, position: u64, logits: &[f32]) -> Option<DraftPick> {
        let p = self.inner.pick(conversation, position, logits);
        if let Some(p) = &p {
            self.log.push(p.token);
        }
        p
    }

    fn sampling(&self, conversation: u64) -> Option<(SamplerParams, u64)> {
        self.inner.sampling(conversation)
    }
}

impl Backend for Mirror {
    type Error = MirrorError;
    type Checkpoint = (
        <VkBackend as Backend>::Checkpoint,
        <RefBackend as Backend>::Checkpoint,
    );

    fn desc(&self) -> &ModelDesc {
        self.vk.desc()
    }

    fn open(&mut self, c: ConversationId) -> Result<(), MirrorError> {
        self.vk.open(c).map_err(err)?;
        self.r.open(c).map_err(err)
    }

    fn close(&mut self, c: ConversationId) -> Result<(), MirrorError> {
        self.vk.close(c).map_err(err)?;
        self.r.close(c).map_err(err)
    }

    fn committed_len(&self, c: ConversationId) -> Option<Position> {
        let a = self.vk.committed_len(c);
        assert_eq!(a, self.r.committed_len(c), "committed lengths differ");
        a
    }

    fn forward(
        &mut self,
        rows: &[RowRequest],
        options: &PassOptions,
    ) -> Result<PassOutput, MirrorError> {
        let a = self.vk.forward(rows, options).map_err(err)?;
        let b = self.r.forward(rows, options).map_err(err)?;
        self.compare(&a, &b);
        Ok(a)
    }

    fn forward_picked(
        &mut self,
        rows: &[RowRequest],
        specs: &[Option<PickSpec<'_>>],
        options: &PassOptions,
    ) -> Result<PickedPass, MirrorError> {
        let a = self.vk.forward_picked(rows, specs, options).map_err(err)?;
        let b = self.r.forward_picked(rows, specs, options).map_err(err)?;
        self.compare(&a.output, &b.output);
        Ok(a)
    }

    fn commit(&mut self, rows: &[u32]) -> Result<(), MirrorError> {
        self.vk.commit(rows).map_err(err)?;
        self.r.commit(rows).map_err(err)
    }

    fn checkpoint(&mut self, c: ConversationId) -> Result<Self::Checkpoint, MirrorError> {
        Ok((
            self.vk.checkpoint(c).map_err(err)?,
            self.r.checkpoint(c).map_err(err)?,
        ))
    }

    fn rollback(&mut self, c: ConversationId, cp: &Self::Checkpoint) -> Result<(), MirrorError> {
        self.vk.rollback(c, &cp.0).map_err(err)?;
        self.r.rollback(c, &cp.1).map_err(err)
    }

    fn export_state(&self, c: ConversationId) -> Result<ConversationState, MirrorError> {
        self.r.export_state(c).map_err(err)
    }

    fn import_state(&mut self, c: ConversationId, s: ConversationState) -> Result<(), MirrorError> {
        self.vk.import_state(c, s.clone()).map_err(err)?;
        self.r.import_state(c, s).map_err(err)
    }

    fn mtp_draft(
        &mut self,
        c: ConversationId,
        first: TokenId,
        steps: usize,
    ) -> Result<MtpDraft, MirrorError> {
        let a = self.vk.mtp_draft(c, first, steps).map_err(err)?;
        let b = self.r.mtp_draft(c, first, steps).map_err(err)?;
        self.compare_draft("greedy", &a.tokens, &a.hidden, &b.tokens, &b.hidden);
        Ok(a)
    }

    fn mtp_draft_with(
        &mut self,
        c: ConversationId,
        first: TokenId,
        steps: usize,
        picker: &mut dyn DraftPicker,
    ) -> Result<PickedDraft, MirrorError> {
        let a = self
            .vk
            .mtp_draft_with(c, first, steps, picker)
            .map_err(err)?;
        let mut replay = Replay {
            inner: picker,
            log: Vec::new(),
        };
        let b = self
            .r
            .mtp_draft_with(c, first, steps, &mut replay)
            .map_err(err)?;
        self.compare_draft("picked", &a.tokens, &a.hidden, &b.tokens, &b.hidden);
        Ok(a)
    }
}

fn tiny_dir() -> Option<std::path::PathBuf> {
    match std::env::var_os("MOE_TINY_MODEL_DIR") {
        Some(d) => Some(d.into()),
        None => {
            eprintln!("SKIP: MOE_TINY_MODEL_DIR is not set");
            None
        }
    }
}

#[test]
fn engine_drafts_on_the_device_equal_those_of_the_reference() {
    let Some(dir) = tiny_dir() else { return };
    let tokenizer = Tekken::from_file(dir.join("tekken.json")).unwrap();
    let prompt = PromptFormat::new(&tokenizer)
        .unwrap()
        .encode_chat(&ChatRequest {
            messages: vec![Message::user(
                "Tell me about lighthouses along the coast, and why they matter.",
            )],
            ..ChatRequest::default()
        })
        .unwrap()
        .tokens;
    for (policy, sampler, max_tokens) in [
        (Policy::FixedDepth(3), SamplerParams::greedy(), 200u32),
        (Policy::FixedDepth(3), SamplerParams::default(), 120),
        (Policy::Gate, SamplerParams::default(), 64),
    ] {
        let vk = match VkBackend::open(
            &dir,
            VkOptions {
                max_context: 4096,
                // First uses compile and upload; a busy test machine must not trip the
                // safety stop meant for the device under load.
                device: moe_vk::DeviceConfig {
                    abort_s: 30.0,
                    fence_timeout_s: 60.0,
                    ..moe_vk::DeviceConfig::default()
                },
                ..VkOptions::default()
            },
        ) {
            Ok(vk) => vk,
            Err(e) => {
                eprintln!("SKIP: no usable Vulkan backend ({e})");
                return;
            }
        };
        let r = RefBackend::new(RefModel::load(&dir, WeightMode::Fp8).unwrap());
        let report = Arc::new(Mutex::new(Report::default()));
        let engine = Engine::start(
            Mirror {
                vk,
                r,
                report: Arc::clone(&report),
            },
            EngineConfig {
                draft: policy,
                lookup: false,
                max_rows_per_pass: 8,
                eos: Vec::new(),
                ..EngineConfig::default()
            },
        )
        .unwrap();
        let (tokens, summary) = engine
            .generate(Request {
                prompt: prompt.clone(),
                sampler: sampler.clone(),
                seed: Some(11),
                max_tokens,
                stop_sequences: Vec::new(),
                logprobs: None,
                prediction: Vec::new(),
                copy_texts: Vec::new(),
                opening: None,
                cache_key: None,
                common: false,
                draft: None,
                pass_rule: None,
                background: false,
                urgent: false,
                pictures: Vec::new(),
                mask: None,
            })
            .unwrap()
            .collect()
            .unwrap();
        assert_eq!(tokens.len(), max_tokens as usize, "{:?}", summary.finish);
        let stats = engine.stats();
        let rep = report.lock().unwrap();
        eprintln!(
            "{policy:?}, temperature {}: {} rows, hidden {:.1e}, MTP hidden {:.1e}; {} drafts, \
             {} tokens, {} differ, draft hidden {:.1e}; MTP steps {}, accepted rows {}",
            sampler.temperature,
            rep.rows,
            rep.worst_hidden,
            rep.worst_mtp_hidden,
            rep.drafts,
            rep.draft_tokens,
            rep.draft_token_mismatches,
            rep.worst_draft_hidden,
            stats.mtp_steps,
            stats.accepted_draft_rows,
        );
        assert!(rep.drafts > 5, "the engine drafted");
        assert_eq!(rep.draft_token_mismatches, 0, "{:?}", rep.first_mismatch);
        assert!(rep.worst_hidden < 2e-4 && rep.worst_mtp_hidden < 2e-4);
        assert!(rep.worst_draft_hidden < 2e-4);
    }
}

/// Copied chains on the device: a pass of up to eight rows gives every row the bits it has
/// alone, so the output is that of plain writing.
#[test]
fn copied_chains_on_the_device_equal_plain_writing() {
    let Some(dir) = tiny_dir() else { return };
    let tokenizer = Tekken::from_file(dir.join("tekken.json")).unwrap();
    let prompt = PromptFormat::new(&tokenizer)
        .unwrap()
        .encode_chat(&ChatRequest {
            messages: vec![Message::user("one two three four. ".repeat(12))],
            ..ChatRequest::default()
        })
        .unwrap()
        .tokens;
    let mut plain = None;
    for (draft, rows, sure_source, shortlist_keep) in [
        (Policy::Off, 0, 0.0, false),
        (Policy::FixedDepth(1), 4, 0.0, false),
        (Policy::OneOrTwo, 4, 0.0, false),
        (Policy::OneOrTwo, 4, 0.0, true),
        (Policy::FixedDepth(1), 8, 0.75, true),
        (Policy::FixedDepth(1), 0, 0.75, true),
        (Policy::FixedDepth(2), 0, 0.0, true),
    ] {
        let vk = match VkBackend::open(
            &dir,
            VkOptions {
                max_context: 1024,
                device: moe_vk::DeviceConfig {
                    abort_s: 30.0,
                    fence_timeout_s: 60.0,
                    // Enough for this checkpoint; software drivers offer no more.
                    min_buffer_bytes: 128 << 20,
                    ..moe_vk::DeviceConfig::default()
                },
                ..VkOptions::default()
            },
        ) {
            Ok(vk) => vk,
            Err(e) => {
                eprintln!("SKIP: no usable Vulkan backend ({e})");
                return;
            }
        };
        let engine = Engine::start(
            vk,
            EngineConfig {
                draft,
                copy: CopyConfig::up_to(rows),
                sure_source,
                shortlist_keep,
                max_rows_per_pass: 8,
                eos: Vec::new(),
                ..EngineConfig::default()
            },
        )
        .unwrap();
        let (tokens, _) = engine
            .generate(Request {
                prompt: prompt.clone(),
                sampler: SamplerParams::greedy(),
                seed: Some(11),
                max_tokens: 120,
                stop_sequences: Vec::new(),
                logprobs: None,
                prediction: Vec::new(),
                copy_texts: Vec::new(),
                opening: None,
                cache_key: None,
                common: false,
                draft: None,
                pass_rule: None,
                background: false,
                urgent: false,
                pictures: Vec::new(),
                mask: None,
            })
            .unwrap()
            .collect()
            .unwrap();
        let stats = engine.stats();
        let (copied, sure) = (stats.copied, stats.sure_passes);
        eprintln!("{draft:?}, {rows} rows: {copied:?}, {sure} draft steps left out");
        match &plain {
            None => plain = Some(tokens),
            Some(plain) => {
                assert_eq!(&tokens, plain, "{rows} rows");
                assert_eq!(copied.accepted > 0, rows > 0, "copied chains");
                if sure_source > 0.0 && rows == 0 {
                    assert!(sure > 0, "no draft step was left out");
                }
            }
        }
    }
}

/// Eight rows where copies hold ([`CopyConfig::up_to`]): the passes are taken, some chains
/// break, and every token stays that of plain writing, greedy and drawn.
#[test]
fn wide_copied_chains_on_the_device_equal_plain_writing() {
    let Some(dir) = tiny_dir() else { return };
    let tokenizer = Tekken::from_file(dir.join("tekken.json")).unwrap();
    let texts = [
        "one two three four. ".repeat(12),
        "let total = price * count; // Summe je Zeile\n".repeat(8),
        "Der Hafen lag still. Die Boote lagen still. Der Wind lag still. ".repeat(6),
    ];
    let samplers = [
        SamplerParams::greedy(),
        SamplerParams {
            temperature: 0.7,
            ..SamplerParams::greedy()
        },
    ];
    // Eight rows start cheap, so that the first long copy tries them; from then on the
    // measured time of the device decides.
    let cost = moe_engine::CostChoice::Given(moe_engine::DeviceCost {
        name: "test".into(),
        profile: moe_draft::CostProfile::new(vec![1.0, 1.1, 1.2, 1.3, 1.35, 1.4, 1.4, 1.4])
            .unwrap(),
        draft_step_s: 0.1,
        draft_step_list_s: None,
        max_rows: Some(4),
    });
    let (mut wide, mut broken) = (0, 0);
    for (case, text) in texts.iter().enumerate() {
        let prompt = PromptFormat::new(&tokenizer)
            .unwrap()
            .encode_chat(&ChatRequest {
                messages: vec![Message::user(text.as_str())],
                ..ChatRequest::default()
            })
            .unwrap()
            .tokens;
        for (s, sampler) in samplers.iter().enumerate() {
            let mut plain = None;
            for (draft, rows) in [
                (Policy::Off, 0),
                (Policy::OneOrTwo, 4),
                (Policy::OneOrTwo, 8),
            ] {
                let vk = match VkBackend::open(
                    &dir,
                    VkOptions {
                        max_context: 1024,
                        device: moe_vk::DeviceConfig {
                            abort_s: 30.0,
                            fence_timeout_s: 60.0,
                            min_buffer_bytes: 128 << 20,
                            ..moe_vk::DeviceConfig::default()
                        },
                        ..VkOptions::default()
                    },
                ) {
                    Ok(vk) => vk,
                    Err(e) => {
                        eprintln!("SKIP: no usable Vulkan backend ({e})");
                        return;
                    }
                };
                let engine = Engine::start(
                    vk,
                    EngineConfig {
                        draft,
                        copy: CopyConfig::up_to(rows),
                        cost: cost.clone(),
                        max_rows_per_pass: 8,
                        eos: Vec::new(),
                        ..EngineConfig::default()
                    },
                )
                .unwrap();
                let (tokens, _) = engine
                    .generate(Request {
                        prompt: prompt.clone(),
                        sampler: sampler.clone(),
                        seed: Some(11),
                        max_tokens: 200,
                        stop_sequences: Vec::new(),
                        logprobs: None,
                        prediction: Vec::new(),
                        copy_texts: Vec::new(),
                        opening: None,
                        cache_key: None,
                        common: false,
                        draft: None,
                        pass_rule: None,
                        background: false,
                        urgent: false,
                        pictures: Vec::new(),
                        mask: None,
                    })
                    .unwrap()
                    .collect()
                    .unwrap();
                let stats = engine.stats();
                let of = |n: u32| {
                    let b = stats.passes_by_rows.iter().find(|b| b.rows == n);
                    b.map_or(0, |b| b.passes)
                };
                eprintln!(
                    "text {case}, sampler {s}, up to {rows}: {:?}, passes of 4: {}, of 8: {}",
                    stats.copied,
                    of(4),
                    of(8)
                );
                match &plain {
                    None => plain = Some(tokens),
                    Some(plain) => {
                        assert_eq!(&tokens, plain, "text {case}, sampler {s}, {rows} rows");
                    }
                }
                assert!(rows == 8 || of(8) == 0);
                wide += of(8);
                broken += stats.copied.broken;
            }
        }
    }
    eprintln!("{wide} passes of eight rows, {broken} broken chains");
    assert!(wide > 0, "no pass of eight rows");
}
