//! What the engine asks of a backend while no request has a mask: the same calls, rows, draws and
//! drafts as before masks existed. The sums were taken from the version before them.

use std::sync::{Arc, Barrier, Mutex};
use std::time::Duration;

use moe_core::backend::{
    Backend, DraftAsk, DraftPicker, MtpDraft, PassOptions, PassOutput, PickSpec, PickedDraft,
    PickedPass, RowRequest,
};
use moe_core::{ConversationId, ConversationState, ModelDesc, Position, StateSize, TokenId};
use moe_engine::toy::{ToyBackend, ToyError};
use moe_engine::{CopyConfig, Engine, EngineConfig, OutputMask, Policy, Request, SamplerParams};
use moe_grammar::{MaskError, TokenMask};

const VOCAB: usize = 50;

/// FNV-1a over the text of every call.
#[derive(Default)]
struct Trace {
    sum: u64,
    calls: u64,
    /// Questions whether a block may come.
    blocks: u64,
}

impl Trace {
    fn note(&mut self, text: &str) {
        if self.calls == 0 {
            self.sum = 0xcbf2_9ce4_8422_2325;
        }
        self.calls += 1;
        for b in text.bytes().chain(*b"\n") {
            self.sum = (self.sum ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
        }
    }
}

struct Traced {
    inner: ToyBackend,
    trace: Arc<Mutex<Trace>>,
    /// The first conversation is opened once all requests are in the queue.
    gate: Option<Arc<Barrier>>,
}

impl Traced {
    fn note(&self, text: String) {
        self.trace.lock().unwrap().note(&text);
    }
}

type Result<T> = std::result::Result<T, ToyError>;

impl Backend for Traced {
    type Error = ToyError;
    type Checkpoint = usize;

    fn desc(&self) -> &ModelDesc {
        self.inner.desc()
    }
    fn open(&mut self, c: ConversationId) -> Result<()> {
        if let Some(gate) = self.gate.take() {
            gate.wait();
        }
        self.note(format!("open {c}"));
        self.inner.open(c)
    }
    fn close(&mut self, c: ConversationId) -> Result<()> {
        self.note(format!("close {c}"));
        self.inner.close(c)
    }
    fn committed_len(&self, c: ConversationId) -> Option<Position> {
        self.inner.committed_len(c)
    }
    fn state_size(&self, c: ConversationId) -> Option<StateSize> {
        self.inner.state_size(c)
    }
    fn checkpoint_bytes(&self, c: &usize) -> Option<u64> {
        self.inner.checkpoint_bytes(c)
    }
    fn forward(&mut self, rows: &[RowRequest], o: &PassOptions) -> Result<PassOutput> {
        self.note(format!("forward {rows:?} {o:?}"));
        self.inner.forward(rows, o)
    }
    fn forward_picked(
        &mut self,
        rows: &[RowRequest],
        specs: &[Option<PickSpec<'_>>],
        o: &PassOptions,
    ) -> Result<PickedPass> {
        self.note(format!("picked {rows:?} {specs:?} {o:?}"));
        self.inner.forward_picked(rows, specs, o)
    }
    fn commit(&mut self, rows: &[u32]) -> Result<()> {
        self.note(format!("commit {rows:?}"));
        self.inner.commit(rows)
    }
    fn checkpoint(&mut self, c: ConversationId) -> Result<usize> {
        self.note(format!("checkpoint {c}"));
        self.inner.checkpoint(c)
    }
    fn rollback(&mut self, c: ConversationId, to: &usize) -> Result<()> {
        self.note(format!("rollback {c} {to}"));
        self.inner.rollback(c, to)
    }
    fn export_state(&self, c: ConversationId) -> Result<ConversationState> {
        self.inner.export_state(c)
    }
    fn import_state(&mut self, c: ConversationId, state: ConversationState) -> Result<()> {
        self.inner.import_state(c, state)
    }
    fn mtp_draft(&mut self, c: ConversationId, first: TokenId, steps: usize) -> Result<MtpDraft> {
        self.note(format!("draft {c} {first} {steps}"));
        self.inner.mtp_draft(c, first, steps)
    }
    fn mtp_draft_with(
        &mut self,
        c: ConversationId,
        first: TokenId,
        steps: usize,
        picker: &mut dyn DraftPicker,
    ) -> Result<PickedDraft> {
        let sampling = picker.sampling(c);
        let draft = self.inner.mtp_draft_with(c, first, steps, picker)?;
        self.note(format!(
            "draft with {c} {first} {steps} {sampling:?} {:?} {:?}",
            draft.tokens, draft.probabilities
        ));
        Ok(draft)
    }
    fn drafts_together(&self) -> usize {
        self.inner.drafts_together()
    }
    fn mtp_draft_group(
        &mut self,
        asks: &[DraftAsk],
        picker: &mut dyn DraftPicker,
    ) -> Result<Vec<PickedDraft>> {
        self.note(format!("group {asks:?}"));
        asks.iter()
            .map(|a| self.mtp_draft_with(a.conversation, a.first_token, a.steps, picker))
            .collect()
    }
    fn set_draft_shortlist(&mut self, c: ConversationId, tokens: &[TokenId]) {
        self.note(format!("shortlist {c} {tokens:?}"));
        self.inner.set_draft_shortlist(c, tokens);
    }
    fn expect_pair(&mut self, next: bool) {
        self.note(format!("pair {next}"));
    }
    fn takes_chain(&mut self, rows: usize) -> Result<bool> {
        self.note(format!("chain {rows}"));
        self.trace.lock().unwrap().blocks += 1;
        Ok(true)
    }
    fn fork(&mut self, from: ConversationId, to: ConversationId, at: Option<&usize>) -> Result<()> {
        self.note(format!("fork {from} {to} {at:?}"));
        self.inner.fork(from, to, at)
    }
}

fn blocky() -> CopyConfig {
    CopyConfig {
        blocks: 64,
        edits: true,
        ..CopyConfig::up_to(8)
    }
}

fn requests(users: usize) -> Vec<Request> {
    let samplers = [
        SamplerParams::greedy(),
        SamplerParams::default(),
        SamplerParams {
            temperature: 0.8,
            top_k: 20,
            top_p: 0.9,
            min_p: 0.01,
            logit_bias: vec![(3, 1.5), (9, f32::NEG_INFINITY)],
        },
        SamplerParams::temperature(0.3),
    ];
    (0..users)
        .map(|i| {
            let word = |k: usize| ((k * 37 + i * 11) % 23 + (k / 9) % 7) as u32;
            let prompt: Vec<u32> = (0..60 + 7 * i).map(word).collect();
            Request {
                sampler: samplers[i % samplers.len()].clone(),
                seed: Some(40 + i as u64),
                logprobs: (i == 3).then_some(2),
                prediction: prompt[5..25].to_vec(),
                copy_texts: vec![prompt[10..40].to_vec()],
                ..Request::new(prompt, 260)
            }
        })
        .collect()
}

/// The calls, and the answers.
fn run(requests: Vec<Request>, config: EngineConfig, together: usize) -> (Trace, Vec<Vec<u32>>) {
    let clock = Arc::new(moe_engine::ManualClock::default());
    let us = Duration::from_micros;
    let inner = ToyBackend::new(VOCAB, 3)
        .with_given_cost(clock.clone(), us(10_000), us(900), us(700))
        .with_mtp_error(1.0)
        .with_drafts_together(together);
    let trace = Arc::<Mutex<Trace>>::default();
    let gate = Arc::new(Barrier::new(2));
    let backend = Traced {
        inner,
        trace: trace.clone(),
        gate: Some(gate.clone()),
    };
    let engine = Engine::start_with_clock(backend, config, clock).unwrap();
    let running: Vec<_> = requests
        .into_iter()
        .map(|r| engine.generate(r).unwrap())
        .collect();
    gate.wait();
    let answers = running
        .into_iter()
        .map(|g| g.collect().unwrap().0)
        .collect();
    engine.shutdown();
    let trace = std::mem::take(&mut *trace.lock().unwrap());
    (trace, answers)
}

#[test]
fn without_a_mask_the_backend_sees_the_same_calls_as_before() {
    let policies = [
        Policy::Off,
        Policy::Gate,
        Policy::OneOrTwo,
        Policy::FixedDepth(3),
        Policy::All,
    ];
    let mut sums = Vec::new();
    for users in [1, 4] {
        for backend_picks in [true, false] {
            for (i, draft) in policies.into_iter().enumerate() {
                let config = EngineConfig {
                    draft,
                    backend_picks,
                    copy: if i % 2 == 0 {
                        blocky()
                    } else {
                        CopyConfig::default()
                    },
                    eos: vec![49],
                    ..EngineConfig::default()
                };
                let (trace, answers) = run(requests(users), config, 1 + i % 2 * 3);
                assert_eq!(answers.len(), users);
                sums.push(trace.sum);
            }
        }
    }
    assert_eq!(sums, BEFORE, "{sums:#x?}");
}

/// Two of them, the eighth and the eighteenth, are newer: where the engine draws the tokens itself, it
/// no longer asks for a pass together with the draft (`expect_pair`), which would be thrown away.
/// Line by line nothing else differs there, and the answers are the same.
const BEFORE: [u64; 20] = [
    0x12bdf99cff6a31a4,
    0x771f8aae82e80120,
    0xbd2aa6c81c04c767,
    0x3e0a1dab43af9a63,
    0xfbdd9feced37fd87,
    0xfafd9fee613c5c69,
    0xdb7132bf53629f46,
    0x2d5382a7a948956e,
    0xbbabb66d42aeb113,
    0xf3725c9f2e239aaf,
    0x61a7b95c3c5a17c3,
    0x9622a34fddae98b7,
    0x3123c2d70c445abd,
    0xecf644de3cd336d3,
    0xea29021052ea686b,
    0xf9e0fb66dcff7691,
    0x832c490a773a0e6d,
    0x5ee7adfbe1b1992d,
    0x0002126aa1378b0c,
    0xcc738650948f0628,
];

/// Allows every token, as a mask that has to be asked for each.
#[derive(Clone)]
struct All;

impl TokenMask for All {
    fn fill(&mut self, allowed: &mut [u64]) {
        allowed.fill(u64::MAX);
    }
    fn accept(&mut self, _: u32) -> std::result::Result<(), MaskError> {
        Ok(())
    }
    fn rollback(&mut self, _: usize) -> std::result::Result<(), MaskError> {
        Ok(())
    }
    fn may_end(&self) -> bool {
        true
    }
    fn clone_box(&self) -> Box<dyn TokenMask> {
        Box::new(self.clone())
    }
}

/// A block brings up to 128 rows; of a masked answer each would bring its logits to the host.
/// In a free stretch it does not, and blocks stay.
#[test]
fn a_masked_answer_asks_for_no_block() {
    let config = || EngineConfig {
        draft: Policy::OneOrTwo,
        copy: blocky(),
        eos: vec![49],
        ..EngineConfig::default()
    };
    let ask = |mask: Option<OutputMask>| {
        let mut requests = requests(1);
        requests[0].mask = mask;
        run(requests, config(), 1)
    };
    let (plain, answer) = ask(None);
    assert!(plain.blocks > 0);
    let free = OutputMask::new(Box::new(All)).with_free(true, &[], &[]);
    assert_eq!(ask(Some(free)).0.blocks, plain.blocks);
    let (masked, same) = ask(Some(OutputMask::new(Box::new(All))));
    assert_eq!(masked.blocks, 0);
    assert_eq!(same, answer);
}
