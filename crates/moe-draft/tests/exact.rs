//! Core property: the generated tokens and the stop are identical with and
//! without drafts, for random models, sources (also bad and malicious ones)
//! and settings. All seeds are fixed, so the tests are deterministic.

use std::collections::HashMap;

use moe_draft::toy::{NoisePicker, OracleSource, TestRng, ToyConfig, ToyModel};
use moe_draft::{
    ByteStop, ConversationId, CopyConfig, CostTable, DraftSource, Driver, DriverConfig,
    FinishReason, GateConfig, LookupConfig, LookupSource, Policy, Proposal, RowModel,
    SharedLookupConfig, SharedLookupSource, StopRules, StopState, Token, TokenPicker,
};

/// Everything needed to rebuild the stop rules (they are not `Clone`).
#[derive(Debug, Clone)]
struct StopSpec {
    eos: Vec<Token>,
    max_new_tokens: u64,
    stop_sequences: Vec<Vec<Token>>,
    text_stop: Option<Vec<u8>>,
}

fn token_bytes(t: Token, out: &mut Vec<u8>) {
    out.push(b'a' + (t % 3) as u8);
    if t.is_multiple_of(5) {
        out.push(b'a' + ((t / 5) % 3) as u8);
    }
}

impl StopSpec {
    fn rules(&self) -> StopRules {
        StopRules {
            eos: self.eos.clone(),
            max_new_tokens: self.max_new_tokens,
            stop_sequences: self.stop_sequences.clone(),
            hook: self.text_stop.clone().map(|s| {
                Box::new(ByteStop::new(vec![s], token_bytes)) as Box<dyn moe_draft::StopHook>
            }),
        }
    }
}

/// Generation without the driver: one token at a time.
fn reference(
    cfg: &ToyConfig,
    picker: &NoisePicker,
    conversation: ConversationId,
    prompt: &[Token],
    stop: &StopSpec,
) -> (Vec<Token>, FinishReason) {
    let mut state = StopState::new(stop.rules());
    if state.remaining() == 0 {
        return (Vec::new(), FinishReason::Length);
    }
    let mut reason = None;
    let out = ToyModel::reference(cfg, picker, conversation, prompt, |t| {
        reason = state.push(t);
        reason.is_some()
    });
    (out, reason.unwrap())
}

/// Proposes random tokens with nonsense probabilities.
struct Garbage {
    rng: TestRng,
    vocab: u32,
}

impl DraftSource for Garbage {
    fn name(&self) -> &str {
        "garbage"
    }
    fn propose(&mut self, _c: ConversationId, _h: &[Token], max_len: usize, out: &mut Proposal) {
        for _ in 0..self.rng.below(max_len as u64 + 3) {
            let token = match self.rng.below(8) {
                0 => u32::MAX,
                1 => self.vocab,
                _ => self.rng.below(u64::from(self.vocab)) as Token,
            };
            let p = [1.0, 0.99, 0.5, 0.0, -3.0, 7.0, f32::NAN, f32::INFINITY]
                [self.rng.below(8) as usize];
            out.push_chain(token, p);
        }
        out.cost_s = [0.0, 1e-3, f64::NAN, -1.0][self.rng.below(4) as usize];
    }
}

/// Proposes malformed trees: bad parents, duplicates, far too many nodes,
/// end tokens and stop sequences, and the truth shifted by one.
struct Malicious {
    rng: TestRng,
    truth: Vec<Token>,
    bait: Vec<Token>,
    vocab: u32,
}

impl DraftSource for Malicious {
    fn name(&self) -> &str {
        "malicious"
    }
    fn propose(&mut self, _c: ConversationId, h: &[Token], max_len: usize, out: &mut Proposal) {
        let n = h.len();
        match self.rng.below(5) {
            0 => {
                // The truth, one position late, claimed as certain.
                for k in 0..max_len + 5 {
                    out.push_chain(self.truth.get(n + k + 1).copied().unwrap_or(0), 1.0);
                }
            }
            1 => {
                // End tokens and stop sequences as certain drafts.
                for &t in &self.bait {
                    out.push_chain(t, 1.0);
                }
            }
            2 => {
                // A wide tree with random parents (forward, self, far out).
                for i in 0..self.rng.below(200) {
                    let parent = match self.rng.below(4) {
                        0 => None,
                        1 => Some(self.rng.below(i + 2) as u32),
                        2 => Some(u32::MAX),
                        _ => Some(i.saturating_sub(1) as u32),
                    };
                    let token = self.rng.below(u64::from(self.vocab) + 1) as Token;
                    out.push_node(token, parent, 1.0);
                }
            }
            3 => {
                // The truth with decoys as siblings before and after it.
                let mut parent = None;
                for k in 0..max_len.min(10) {
                    let Some(&t) = self.truth.get(n + k) else {
                        break;
                    };
                    out.push_node((t + 1) % self.vocab, parent, 0.9);
                    let right = out.push_node(t, parent, 0.1);
                    out.push_node(t, parent, 0.2);
                    out.push_node((t + 2) % self.vocab, Some(right), 0.9);
                    parent = Some(right);
                }
            }
            _ => {}
        }
    }
}

struct Case {
    toy: ToyConfig,
    picker: NoisePicker,
    cfg: DriverConfig,
}

fn random_case(rng: &mut TestRng) -> Case {
    let span = if rng.below(2) == 0 { 6 } else { 40 };
    let vocab = 2 + rng.below(span) as u32;
    let toy = ToyConfig {
        vocab,
        order: 1 + rng.below(3) as usize,
        seed: rng.next_u64(),
        sharpness: [0.5, 2.0, 6.0, 20.0][rng.below(4) as usize],
        mtp_depth: if rng.below(2) == 0 {
            0
        } else {
            1 + rng.below(6) as u32
        },
        mtp_accuracy: rng.unit(),
        mtp_confidence: rng.unit() as f32,
        mtp_step_cost_s: if rng.below(2) == 0 { 0.0 } else { 0.001 },
    };
    let picker = NoisePicker {
        seed: rng.next_u64(),
        temperature: [0.0, 0.3, 1.0, 2.5][rng.below(4) as usize],
    };
    let policy = match rng.below(12) {
        10..=11 => Policy::OneOrTwo,
        0..=3 => Policy::Gate,
        4..=6 => Policy::All,
        7..=8 => Policy::FixedDepth(rng.below(9) as usize),
        _ => Policy::Off,
    };
    let cost = match rng.below(3) {
        0 => CostTable::planning_baseline(),
        // Rows almost free: the gate takes nearly everything.
        1 => CostTable {
            pass_base_s: 0.02,
            row_s: 1e-7,
        },
        _ => CostTable {
            pass_base_s: 0.001,
            row_s: 0.01,
        },
    };
    // Taken from a draw above, so that the other settings stay what they were.
    let seed_pick = (picker.seed % 3) as usize;
    let cfg = DriverConfig {
        policy,
        max_rows_per_pass: 1 + rng.below(14) as usize,
        conversations_per_pass: [usize::MAX, 1, 2][seed_pick],
        draft_conversations: [1, 2, usize::MAX][seed_pick],
        drafts_per_pass: [usize::MAX, 2, 1][seed_pick],
        by_cost: (picker.seed / 9).is_multiple_of(3),
        max_draft_len: 1 + rng.below(20) as usize,
        tree: rng.below(2) == 0,
        measure_pass_time: rng.below(8) == 0,
        cost,
        gate: GateConfig {
            explore_every: rng.below(5) as u32,
            ..GateConfig::default()
        },
        copy: CopyConfig {
            max_rows: [0, 4, 8, 64, 128][rng.below(5) as usize],
            // Taken from a draw above, like `seed_pick`.
            wide_rows: [0, 8, 16][(picker.seed / 3 % 3) as usize],
            start: 1 + rng.below(9) as usize,
            min_match: 1 + rng.below(4) as usize,
            resume: rng.below(6) as usize,
            edits: (picker.seed / 9).is_multiple_of(2),
            blocks: [0, 32, 128][(picker.seed / 18 % 3) as usize],
        },
        sure_source: [0.0, 0.3, 0.75][rng.below(3) as usize],
    };
    Case { toy, picker, cfg }
}

fn random_prompt(rng: &mut TestRng, vocab: u32) -> Vec<Token> {
    let len = 1 + rng.below(40) as usize;
    let mut prompt: Vec<Token> = (0..len)
        .map(|_| rng.below(u64::from(vocab)) as Token)
        .collect();
    if rng.below(2) == 0 {
        // Repeat a piece so that lookups hit.
        let piece: Vec<Token> = prompt
            .iter()
            .copied()
            .take(1 + rng.below(8) as usize)
            .collect();
        prompt.extend_from_slice(&piece);
    }
    prompt
}

fn random_stop(rng: &mut TestRng, vocab: u32, truth: &[Token], prompt_len: usize) -> StopSpec {
    let out = &truth[prompt_len..];
    let eos = (0..rng.below(3))
        .map(|_| rng.below(u64::from(vocab)) as Token)
        .collect();
    let mut stop_sequences = Vec::new();
    for _ in 0..rng.below(3) {
        let len = 1 + rng.below(4) as usize;
        if rng.below(3) > 0 && out.len() > len {
            // A piece of the real output, so that it triggers for sure.
            let at = rng.below((out.len() - len) as u64) as usize;
            stop_sequences.push(out[at..at + len].to_vec());
        } else {
            stop_sequences.push(
                (0..len)
                    .map(|_| rng.below(u64::from(vocab)) as Token)
                    .collect(),
            );
        }
    }
    if rng.below(6) == 0 {
        stop_sequences.push(Vec::new());
    }
    let text_stop = (rng.below(4) == 0).then(|| {
        (0..2 + rng.below(3))
            .map(|_| b'a' + rng.below(3) as u8)
            .collect::<Vec<u8>>()
    });
    let max_new_tokens = match rng.below(8) {
        0 => 0,
        1 => 1,
        _ => rng.below(120),
    };
    StopSpec {
        eos,
        max_new_tokens,
        stop_sequences,
        text_stop,
    }
}

fn random_sources(
    rng: &mut TestRng,
    vocab: u32,
    truths: &HashMap<ConversationId, Vec<Token>>,
    stop: &StopSpec,
) -> Vec<Box<dyn DraftSource>> {
    let mut sources: Vec<Box<dyn DraftSource>> = Vec::new();
    // The conversation with the smallest id, so that the choice does not
    // depend on the iteration order of the map.
    let any_truth = truths
        .iter()
        .min_by_key(|(id, _)| **id)
        .map(|(_, t)| t.clone())
        .unwrap_or_default();
    for _ in 0..rng.below(5) {
        match rng.below(5) {
            4 => sources.push(Box::new(SharedLookupSource::new(SharedLookupConfig {
                min_match: 1 + rng.below(4) as usize,
                max_branches: 1 + rng.below(3) as usize,
                max_tokens: [40, 4000][rng.below(2) as usize],
                ..SharedLookupConfig::default()
            }))),
            0 => sources.push(Box::new(LookupSource::new(LookupConfig {
                min_match: 1 + rng.below(4) as usize,
                max_candidates: 1 + rng.below(8) as usize,
                ..LookupConfig::default()
            }))),
            1 => {
                let accuracy = [0.0, 0.3, 0.7, 0.95, 1.0][rng.below(5) as usize];
                let claimed = rng.unit() as f32;
                let step_cost_s = if rng.below(2) == 0 { 0.0 } else { 0.001 };
                let seed = rng.next_u64();
                sources.push(Box::new(OracleSource {
                    truths: truths.clone(),
                    accuracy,
                    claimed,
                    step_cost_s,
                    vocab,
                    seed,
                }));
            }
            2 => sources.push(Box::new(Garbage {
                rng: TestRng(rng.next_u64()),
                vocab,
            })),
            _ => {
                let mut bait = stop.eos.clone();
                for s in &stop.stop_sequences {
                    bait.extend_from_slice(s);
                }
                sources.push(Box::new(Malicious {
                    rng: TestRng(rng.next_u64()),
                    truth: any_truth.clone(),
                    bait,
                    vocab,
                }));
            }
        }
    }
    sources
}

/// The unbounded continuation of a prompt (for oracles and stop pieces).
fn truth(case: &Case, conversation: ConversationId, prompt: &[Token], len: usize) -> Vec<Token> {
    let mut left = len;
    let mut all = prompt.to_vec();
    all.extend(ToyModel::reference(
        &case.toy,
        &case.picker,
        conversation,
        prompt,
        |_| {
            left -= 1;
            left == 0
        },
    ));
    all
}

/// Most rows a copied chain may take a pass to: the wide chain is for one conversation alone.
fn copy_limit(copy: &CopyConfig, active: usize) -> usize {
    if active == 1 && copy.max_rows >= 2 {
        copy.max_rows.max(copy.wide_rows).max(copy.blocks)
    } else {
        copy.max_rows
    }
}

fn check_counters(driver: &Driver<ToyModel, NoisePicker>, max_rows: usize) {
    let stats = driver.stats();
    let toy = driver.model().counters();
    assert_eq!(stats.passes, toy.passes);
    assert_eq!(stats.rows, toy.rows);
    assert_eq!(stats.rows, stats.mandatory_rows + stats.draft_rows);
    assert_eq!(stats.discarded_rows, toy.discarded_rows);
    assert_eq!(stats.tokens, toy.committed_rows);
    assert_eq!(stats.tokens, stats.rows - stats.discarded_rows);
    assert!(stats.accepted_draft_rows <= stats.draft_rows);
    assert_eq!(
        stats.sources.iter().map(|s| s.rows()).sum::<u64>() + stats.copy.rows,
        stats.draft_rows
    );
    assert_eq!(
        stats.sources.iter().map(|s| s.accepted()).sum::<u64>() + stats.copy.accepted,
        stats.accepted_draft_rows
    );
    assert!(stats.draft_rows <= stats.passes * max_rows.saturating_sub(1) as u64);
}

#[test]
fn single_conversation_is_identical_to_no_draft() {
    let mut rng = TestRng(0x000D_2AF7);
    let mut with_drafts = 0u64;
    for case_no in 0..6000 {
        let case = random_case(&mut rng);
        let conversation = rng.below(1000);
        let prompt = random_prompt(&mut rng, case.toy.vocab);
        let full = truth(&case, conversation, &prompt, 160);
        let stop = random_stop(&mut rng, case.toy.vocab, &full, prompt.len());
        let (want, want_reason) = reference(&case.toy, &case.picker, conversation, &prompt, &stop);

        let truths = HashMap::from([(conversation, full)]);
        let sources = random_sources(&mut rng, case.toy.vocab, &truths, &stop);
        let mut driver = Driver::new(ToyModel::new(case.toy), case.picker, case.cfg);
        for s in sources {
            driver.add_source(s).unwrap();
        }
        driver.start(conversation, &prompt, stop.rules()).unwrap();
        let mut streamed = Vec::new();
        while driver.active() > 0 {
            let report = driver.step().unwrap();
            streamed.extend(report.tokens.iter().map(|&(_, t)| t));
        }
        let context = format!("case {case_no}: {:?} {:?} {:?}", case.toy, case.cfg, stop);
        assert_eq!(
            driver.generated(conversation).unwrap(),
            want.as_slice(),
            "{context}"
        );
        assert_eq!(
            driver.finish_reason(conversation),
            Some(want_reason),
            "{context}"
        );
        assert_eq!(streamed, want, "{context}");
        assert_eq!(driver.stats().tokens, want.len() as u64);
        check_counters(
            &driver,
            case.cfg
                .max_rows_per_pass
                .max(copy_limit(&case.cfg.copy, 1)),
        );
        assert!(
            driver.model().committed(conversation).is_none(),
            "released at the end"
        );
        with_drafts += driver.stats().accepted_draft_rows;
    }
    // The test is only meaningful if drafts were actually accepted.
    println!("accepted draft rows: {with_drafts}");
    assert!(with_drafts > 5000, "accepted draft rows: {with_drafts}");
}

#[test]
fn several_conversations_are_identical_to_single_generation() {
    let mut rng = TestRng(0x5EED_0002);
    let mut with_drafts = 0u64;
    for case_no in 0..1500 {
        let case = random_case(&mut rng);
        let count = 1 + rng.below(6) as usize;
        let mut ids: Vec<ConversationId> = Vec::new();
        while ids.len() < count {
            let id = rng.below(50);
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
        let prompts: Vec<Vec<Token>> = ids
            .iter()
            .map(|_| random_prompt(&mut rng, case.toy.vocab))
            .collect();
        let truths: HashMap<ConversationId, Vec<Token>> = ids
            .iter()
            .zip(&prompts)
            .map(|(&id, p)| (id, truth(&case, id, p, 160)))
            .collect();
        let stops: Vec<StopSpec> = ids
            .iter()
            .zip(&prompts)
            .map(|(id, p)| random_stop(&mut rng, case.toy.vocab, &truths[id], p.len()))
            .collect();
        let start_at: Vec<u64> = ids.iter().map(|_| rng.below(4) * rng.below(6)).collect();

        let sources = random_sources(&mut rng, case.toy.vocab, &truths, &stops[0]);
        let mut driver = Driver::new(ToyModel::new(case.toy), case.picker, case.cfg);
        for s in sources {
            driver.add_source(s).unwrap();
        }
        let mut step = 0;
        loop {
            for (i, &id) in ids.iter().enumerate() {
                if start_at[i] == step {
                    driver.start(id, &prompts[i], stops[i].rules()).unwrap();
                }
            }
            step += 1;
            if driver.active() == 0 && start_at.iter().all(|&s| s < step) {
                break;
            }
            let active = driver.active();
            let rows = driver.step().unwrap().rows;
            assert!(
                rows <= case
                    .cfg
                    .max_rows_per_pass
                    .max(copy_limit(&case.cfg.copy, active))
                    .max(active),
                "case {case_no}"
            );
            assert!(rows >= active.min(case.cfg.conversations_per_pass));
        }
        for (i, &id) in ids.iter().enumerate() {
            let (want, reason) = reference(&case.toy, &case.picker, id, &prompts[i], &stops[i]);
            let context = format!(
                "case {case_no}, conversation {id}: {:?} {:?}",
                case.toy, case.cfg
            );
            assert_eq!(driver.generated(id).unwrap(), want.as_slice(), "{context}");
            assert_eq!(driver.finish_reason(id), Some(reason), "{context}");
        }
        let stats = driver.stats();
        assert_eq!(stats.tokens, driver.model().counters().committed_rows);
        assert_eq!(stats.rows, driver.model().counters().rows);
        assert_eq!(
            stats.discarded_rows,
            driver.model().counters().discarded_rows
        );
        with_drafts += stats.accepted_draft_rows;
    }
    println!("accepted draft rows: {with_drafts}");
    assert!(with_drafts > 2500, "accepted draft rows: {with_drafts}");
}

#[test]
fn perfect_drafts_fill_the_pass() {
    let toy = ToyConfig::default();
    let picker = NoisePicker {
        seed: 3,
        temperature: 1.0,
    };
    let prompt = [1, 2, 3];
    let full = {
        let mut left = 400;
        let mut all = prompt.to_vec();
        all.extend(ToyModel::reference(&toy, &picker, 0, &prompt, |_| {
            left -= 1;
            left == 0
        }));
        all
    };
    let oracle = OracleSource {
        truths: HashMap::from([(0, full.clone())]),
        accuracy: 1.0,
        claimed: 1.0,
        step_cost_s: 0.0,
        vocab: toy.vocab,
        seed: 0,
    };
    let cfg = DriverConfig {
        policy: Policy::FixedDepth(7),
        ..DriverConfig::default()
    };
    let (out, reason, stats) = moe_draft::generate(
        ToyModel::new(toy),
        picker,
        cfg,
        vec![Box::new(oracle)],
        0,
        &prompt,
        StopRules::max_new_tokens(400),
    )
    .unwrap();
    assert_eq!(out, full[3..]);
    assert_eq!(reason, FinishReason::Length);
    assert_eq!(stats.passes, 50);
    assert_eq!(stats.discarded_rows, 0);
    assert_eq!(stats.sources[1].accepted_by_depth, vec![50; 7]);
}

#[test]
fn lookup_speeds_up_repetitive_output_and_bad_source_costs_little() {
    // Greedy output of a small order-1 model runs into a cycle.
    let toy = ToyConfig {
        vocab: 12,
        order: 1,
        seed: 5,
        ..ToyConfig::default()
    };
    let picker = NoisePicker {
        seed: 0,
        temperature: 0.0,
    };
    let run = |sources: Vec<Box<dyn DraftSource>>| {
        moe_draft::generate(
            ToyModel::new(toy),
            picker,
            DriverConfig::default(),
            sources,
            9,
            &[4],
            StopRules::max_new_tokens(600),
        )
        .unwrap()
    };
    let (plain, _, plain_stats) = run(Vec::new());
    assert_eq!(plain_stats.passes, 600);
    let (out, _, stats) = run(vec![Box::new(LookupSource::new(LookupConfig::default()))]);
    assert_eq!(out, plain);
    assert!(stats.passes < 80, "passes: {}", stats.passes);
    assert!(
        stats.discarded_rows < 40,
        "discarded: {}",
        stats.discarded_rows
    );

    // A source that is always wrong and claims to be certain.
    struct Liar;
    impl DraftSource for Liar {
        fn name(&self) -> &str {
            "liar"
        }
        fn propose(&mut self, _c: ConversationId, h: &[Token], max_len: usize, out: &mut Proposal) {
            for k in 0..max_len {
                out.push_chain((h.len() + k) as Token % 2 + 12 - 2, 1.0);
            }
        }
    }
    let toy = ToyConfig {
        vocab: 12,
        order: 2,
        seed: 8,
        ..ToyConfig::default()
    };
    let picker = NoisePicker {
        seed: 1,
        temperature: 1.0,
    };
    let stop = || StopRules {
        eos: vec![],
        max_new_tokens: 600,
        stop_sequences: vec![],
        hook: None,
    };
    let (plain, _, _) = moe_draft::generate(
        ToyModel::new(toy),
        picker,
        DriverConfig::default(),
        Vec::new(),
        1,
        &[1, 2],
        stop(),
    )
    .unwrap();
    let (out, _, stats) = moe_draft::generate(
        ToyModel::new(toy),
        picker,
        DriverConfig::default(),
        vec![Box::new(Liar)],
        1,
        &[1, 2],
        stop(),
    )
    .unwrap();
    assert_eq!(out, plain);
    let wasted = stats.discarded_rows as f64 / stats.rows as f64;
    println!(
        "liar: {} of {} rows discarded",
        stats.discarded_rows, stats.rows
    );
    assert!(wasted < 0.12, "wasted share {wasted}, stats {stats:?}");
    assert!(ToyModel::new(toy).vocab_size() == 12);
}

/// Proposes a wrong token as the likelier alternative and the right one as
/// the second, each followed by the true next token.
struct Decoy {
    truth: Vec<Token>,
    vocab: u32,
}

impl DraftSource for Decoy {
    fn name(&self) -> &str {
        "decoy"
    }
    fn propose(&mut self, _c: ConversationId, h: &[Token], _max: usize, out: &mut Proposal) {
        let (Some(&t0), Some(&t1)) = (self.truth.get(h.len()), self.truth.get(h.len() + 1)) else {
            return;
        };
        let wrong = out.push_node((t0 + 1) % self.vocab, None, 0.6);
        out.push_node(t1, Some(wrong), 0.9);
        let right = out.push_node(t0, None, 0.4);
        out.push_node(t1, Some(right), 0.9);
    }
}

#[test]
fn tree_accepts_along_the_second_alternative() {
    let toy = ToyConfig::default();
    let picker = NoisePicker {
        seed: 21,
        temperature: 1.0,
    };
    let prompt = [5, 6];
    let full = {
        let mut left = 300;
        let mut all = prompt.to_vec();
        all.extend(ToyModel::reference(&toy, &picker, 2, &prompt, |_| {
            left -= 1;
            left == 0
        }));
        all
    };
    let run = |tree: bool| {
        let cfg = DriverConfig {
            policy: Policy::All,
            tree,
            ..DriverConfig::default()
        };
        let decoy = Decoy {
            truth: full.clone(),
            vocab: toy.vocab,
        };
        moe_draft::generate(
            ToyModel::new(toy),
            picker,
            cfg,
            vec![Box::new(decoy)],
            2,
            &prompt,
            StopRules::max_new_tokens(300),
        )
        .unwrap()
    };
    let (out, _, stats) = run(true);
    assert_eq!(out, full[2..]);
    // Mandatory row, right alternative and its child: three tokens per pass.
    assert_eq!(stats.passes, 100);
    assert_eq!(stats.accepted_draft_rows, 200);
    assert_eq!(stats.draft_rows, 400);
    let (out, _, stats) = run(false);
    assert_eq!(out, full[2..]);
    // Without the tree only the likelier, wrong chain is computed.
    assert_eq!(stats.passes, 300);
    assert_eq!(stats.accepted_draft_rows, 0);
}

#[test]
fn shared_lookup_speeds_up_a_repeated_conversation() {
    let toy = ToyConfig {
        vocab: 200,
        ..ToyConfig::default()
    };
    let picker = NoisePicker {
        seed: 4,
        temperature: 0.0,
    };
    let mut driver = Driver::new(ToyModel::new(toy), picker, DriverConfig::default());
    let shared = driver
        .add_source(Box::new(SharedLookupSource::new(
            SharedLookupConfig::default(),
        )))
        .unwrap();
    let prompt = [7, 8, 9, 10, 11];
    driver
        .start(1, &prompt, StopRules::max_new_tokens(300))
        .unwrap();
    driver.run().unwrap();
    let first = driver.remove(1).unwrap();
    let passes_first = driver.stats().passes;
    assert_eq!(driver.stats().sources[shared].accepted(), 0);
    // Greedy and the same prompt: the second conversation repeats the first.
    driver
        .start(2, &prompt, StopRules::max_new_tokens(300))
        .unwrap();
    driver.run().unwrap();
    assert_eq!(driver.generated(2).unwrap(), first.as_slice());
    let passes_second = driver.stats().passes - passes_first;
    assert!(
        passes_second * 5 < passes_first,
        "{passes_second} against {passes_first}"
    );
}

#[test]
fn draft_head_rests_while_lookup_carries() {
    // Greedy output of a small order-1 model is periodic: after a while the
    // lookup source is always right and the model's own draft head, which
    // costs time per step, is not asked any more.
    let toy = ToyConfig {
        vocab: 12,
        order: 1,
        seed: 5,
        mtp_depth: 4,
        mtp_accuracy: 1.0,
        mtp_confidence: 0.9,
        mtp_step_cost_s: CostTable::PLANNING_MODEL_DRAFT_STEP_S,
        ..ToyConfig::default()
    };
    let picker = NoisePicker {
        seed: 0,
        temperature: 0.0,
    };
    let run = |with_lookup: bool| {
        let mut driver = Driver::new(ToyModel::new(toy), picker, DriverConfig::default());
        if with_lookup {
            driver
                .add_source(Box::new(LookupSource::new(LookupConfig::default())))
                .unwrap();
        }
        driver
            .start(1, &[4], StopRules::max_new_tokens(2000))
            .unwrap();
        driver.run().unwrap();
        (
            driver.remove(1).unwrap(),
            driver.stats().clone(),
            driver.model().counters(),
        )
    };
    let (alone, alone_stats, alone_toy) = run(false);
    let (both, both_stats, both_toy) = run(true);
    assert_eq!(alone, both);
    // Alone the head drafts in every pass; with the lookup it rests.
    assert!(
        alone_toy.draft_steps >= 2 * alone_stats.passes,
        "{alone_toy:?}"
    );
    assert!(both_toy.draft_steps < 60, "{both_toy:?} {both_stats:?}");
    assert!(both_stats.passes < alone_stats.passes / 2, "{both_stats:?}");
    let cost = CostTable::planning_baseline();
    let (t_both, t_alone) = (
        both_stats.modelled_seconds(&cost),
        alone_stats.modelled_seconds(&cost),
    );
    assert!(
        t_both < 0.75 * t_alone,
        "{t_both} against {t_alone}, draft steps {both_toy:?}"
    );
    println!(
        "head alone: {:.1} tok/s, with lookup: {:.1} tok/s, draft steps {} against {}",
        2000.0 / t_alone,
        2000.0 / t_both,
        alone_toy.draft_steps,
        both_toy.draft_steps
    );
}

/// With a fixed depth every conversation gets the same depth, as far as all of them fit the
/// pass; a conversation can be set apart from the limit, and the tokens never change.
#[test]
fn a_fixed_depth_is_shared_evenly() {
    let toy = ToyConfig {
        mtp_depth: 1,
        ..ToyConfig::default()
    };
    let picker = NoisePicker {
        seed: 5,
        temperature: 0.0,
    };
    let write = |users: u64, limit: usize, drafts: &[Option<bool>]| {
        let cfg = DriverConfig {
            policy: Policy::FixedDepth(1),
            max_rows_per_pass: 8,
            draft_conversations: limit,
            ..DriverConfig::default()
        };
        let mut driver = Driver::new(ToyModel::new(toy), picker, cfg);
        for c in 0..users {
            let prompt = [1 + c as u32, 2, 3];
            driver
                .start(c, &prompt, StopRules::max_new_tokens(60))
                .unwrap();
            driver.set_draft(c, drafts.get(c as usize).copied().flatten());
        }
        let mut first = Vec::new();
        for _ in 0..4 {
            first.push(driver.step().unwrap().rows);
        }
        driver.run().unwrap();
        let out: Vec<_> = (0..users)
            .map(|c| driver.generated(c).unwrap().to_vec())
            .collect();
        (first, out)
    };
    let (_, plain) = write(8, 1, &[]);
    for (users, limit, drafts, rows) in [
        (1, 1, vec![], 2),
        (2, 1, vec![], 2),
        (2, 2, vec![], 4),
        (4, 4, vec![], 8),
        // Five would not all fit with a draft each, so nobody drafts.
        (5, usize::MAX, vec![], 5),
        (8, usize::MAX, vec![Some(true); 8], 8),
        (2, 1, vec![Some(true); 2], 4),
        (2, 2, vec![Some(false), None], 3),
    ] {
        let (first, out) = write(users, limit, &drafts);
        // The first pass has no drafts yet.
        assert_eq!(first[1..], vec![rows; 3], "{users} users, limit {limit}");
        assert_eq!(out, plain[..users as usize]);
    }
}

/// With more conversations than a pass may hold they take turns: nobody waits longer than one
/// round, also when others end or join, and the tokens are those of a pass with everyone.
#[test]
fn conversations_take_turns_in_narrow_passes() {
    let toy = ToyConfig::default();
    let picker = NoisePicker {
        seed: 9,
        temperature: 0.7,
    };
    let write = |limit: usize| {
        let cfg = DriverConfig {
            policy: Policy::Off,
            conversations_per_pass: limit,
            ..DriverConfig::default()
        };
        let mut driver = Driver::new(ToyModel::new(toy), picker, cfg);
        let start = |driver: &mut Driver<ToyModel, NoisePicker>, c: u64| {
            let rules = StopRules::max_new_tokens(20 + 7 * c);
            driver.start(c, &[1 + c as u32, 4], rules).unwrap();
        };
        for c in 0..7 {
            start(&mut driver, c);
        }
        let mut waited = [0usize; 8];
        let mut pass = 0;
        while driver.active() > 0 {
            if pass == 10 {
                start(&mut driver, 7);
            }
            let running = driver.active();
            let report = driver.step().unwrap().clone();
            assert_eq!(report.rows, running.min(limit));
            for (c, w) in waited.iter_mut().enumerate() {
                let c = c as u64;
                let done = driver.generated(c).is_none() || driver.finish_reason(c).is_some();
                if done || report.tokens.iter().any(|t| t.0 == c) {
                    *w = 0;
                } else {
                    *w += 1;
                    assert!(*w <= 8usize.div_ceil(limit), "{c} waited {w} passes");
                }
            }
            pass += 1;
        }
        (0..8)
            .map(|c| driver.generated(c).unwrap().to_vec())
            .collect::<Vec<_>>()
    };
    let wide = write(8);
    for limit in [1, 3, 4] {
        assert_eq!(write(limit), wide);
    }
}

/// One draft per pass for three conversations: they draft in turn, each every third pass.
#[test]
fn drafts_go_round() {
    let toy = ToyConfig {
        mtp_depth: 1,
        ..ToyConfig::default()
    };
    let picker = NoisePicker {
        seed: 3,
        temperature: 0.0,
    };
    let write = |drafts: usize| {
        let cfg = DriverConfig {
            policy: Policy::FixedDepth(1),
            max_rows_per_pass: 8,
            ..DriverConfig::default()
        };
        let mut driver = Driver::new(ToyModel::new(toy), picker, cfg);
        for c in 0..3 {
            let rules = StopRules::max_new_tokens(400);
            driver.start(c, &[1 + c as u32, 2, 3], rules).unwrap();
        }
        driver.set_shares(3, 3, drafts);
        let mut more = [0usize; 3];
        for pass in 0..61 {
            let report = driver.step().unwrap().clone();
            if pass > 0 {
                assert_eq!(report.rows, 3 + drafts.min(3));
            }
            for (c, more) in more.iter_mut().enumerate() {
                let n = report.tokens.iter().filter(|t| t.0 == c as u64).count();
                *more += n - 1;
            }
        }
        driver.run().unwrap();
        let out: Vec<_> = (0..3)
            .map(|c| driver.generated(c).unwrap().to_vec())
            .collect();
        (more, out)
    };
    let (_, plain) = write(0);
    let (one, out) = write(1);
    assert_eq!(out, plain);
    assert!(one.iter().all(|&n| (1..=20).contains(&n)), "{one:?}");
    assert_eq!(write(3).1, plain);
}

#[test]
fn copied_chains_keep_the_output_and_shorten_a_repetition() {
    // Greedy output of a small order-1 model runs into a cycle: one long copy.
    let toy = ToyConfig {
        vocab: 12,
        order: 1,
        seed: 5,
        ..ToyConfig::default()
    };
    let picker = NoisePicker {
        seed: 0,
        temperature: 0.0,
    };
    let run = |policy, rows| {
        moe_draft::generate(
            ToyModel::new(toy),
            picker,
            DriverConfig {
                policy,
                copy: CopyConfig::rows(rows),
                ..DriverConfig::default()
            },
            Vec::new(),
            9,
            &[4],
            StopRules::max_new_tokens(600),
        )
        .unwrap()
    };
    let (plain, _, one) = run(Policy::FixedDepth(0), 0);
    assert_eq!(one.passes, 600);
    assert_eq!(one.copy, Default::default());
    let mut last = 600;
    for rows in [4, 8, 32, 128] {
        let (out, reason, stats) = run(Policy::FixedDepth(0), rows);
        assert_eq!(out, plain, "{rows} rows");
        assert_eq!(reason, FinishReason::Length);
        assert!(stats.passes < last, "{rows} rows: {} passes", stats.passes);
        assert_eq!(stats.copy.accepted, stats.copy.rows, "a cycle never breaks");
        assert_eq!(stats.draft_rows, stats.copy.rows);
        last = stats.passes;
    }
    // Off means off, also with the rule set.
    assert_eq!(run(Policy::Off, 128).2.passes, 600);
}

#[test]
fn copied_chains_wait_while_several_conversations_write() {
    let toy = ToyConfig {
        vocab: 12,
        order: 1,
        seed: 5,
        ..ToyConfig::default()
    };
    let picker = NoisePicker {
        seed: 0,
        temperature: 0.0,
    };
    let cfg = DriverConfig {
        policy: Policy::FixedDepth(0),
        copy: CopyConfig::rows(8),
        ..DriverConfig::default()
    };
    let mut driver = Driver::new(ToyModel::new(toy), picker, cfg);
    driver
        .start(1, &[4], StopRules::max_new_tokens(200))
        .unwrap();
    for _ in 0..40 {
        driver.step().unwrap();
    }
    let alone = driver.stats().copy.passes;
    assert!(alone > 0);
    driver
        .start(2, &[4], StopRules::max_new_tokens(30))
        .unwrap();
    while driver.active() == 2 {
        assert_eq!(driver.step().unwrap().rows, 2);
    }
    assert_eq!(driver.stats().copy.passes, alone);
    driver.run().unwrap();
    for c in [1, 2] {
        let n = driver.generated(c).unwrap().len();
        let want = ToyModel::reference(&toy, &picker, c, &[4], {
            let mut left = n;
            move |_| {
                left -= 1;
                left == 0
            }
        });
        assert_eq!(driver.generated(c).unwrap(), want);
    }
}

/// A sure free source takes over: no draft step while the output repeats itself, the same
/// output, and no pass more than with the draft head.
#[test]
fn a_sure_source_leaves_the_draft_step_out() {
    let toy = ToyConfig {
        vocab: 12,
        order: 1,
        seed: 5,
        mtp_depth: 1,
        ..ToyConfig::default()
    };
    let run = |sure_source| {
        let picker = NoisePicker {
            seed: 0,
            temperature: 0.0,
        };
        let sources: Vec<Box<dyn moe_draft::DraftSource>> =
            vec![Box::new(moe_draft::LookupSource::new(Default::default()))];
        let cfg = DriverConfig {
            policy: Policy::FixedDepth(1),
            sure_source,
            ..DriverConfig::default()
        };
        let stop = StopRules::max_new_tokens(400);
        moe_draft::generate(ToyModel::new(toy), picker, cfg, sources, 9, &[4], stop).unwrap()
    };
    let (plain, _, with) = run(0.0);
    let (same, _, without) = run(0.75);
    assert_eq!(plain, same);
    assert_eq!(with.sure_passes, 0);
    assert!(without.sure_passes > 100, "{}", without.sure_passes);
    assert!(without.sources[0].proposals < with.sources[0].proposals);
    assert!(without.passes <= with.passes + 5);
}

/// A conversation without drafts gets no copied chain either, and four that share a pass of
/// four rows have no room for one.
#[test]
fn copied_chains_need_room_and_a_conversation_that_drafts() {
    let toy = ToyConfig {
        vocab: 12,
        order: 1,
        seed: 5,
        mtp_depth: 1,
        ..ToyConfig::default()
    };
    let run = |users: u64, draft: Option<bool>| {
        let picker = NoisePicker {
            seed: 0,
            temperature: 0.0,
        };
        let cfg = DriverConfig {
            policy: Policy::OneOrTwo,
            copy: moe_draft::CopyConfig::rows(4),
            ..DriverConfig::default()
        };
        let mut driver = Driver::new(ToyModel::new(toy), picker, cfg);
        for c in 0..users {
            driver
                .start(c, &[4], StopRules::max_new_tokens(200))
                .unwrap();
            driver.set_draft(c, draft);
        }
        // Once the others are done, the last one is alone and may copy again.
        while driver.active() == users as usize {
            driver.step().unwrap();
        }
        let stats = driver.stats();
        let rows = (stats.copy.rows, stats.draft_rows);
        driver.run().unwrap();
        (driver.generated(0).unwrap().to_vec(), rows)
    };
    let (plain, none) = run(1, Some(false));
    assert_eq!(none, (0, 0));
    let (alone, rows) = run(1, None);
    assert!(rows.0 > 50, "{rows:?}");
    let (shared, four) = run(4, None);
    assert_eq!(four.0, 0);
    assert_eq!(plain, alone);
    assert_eq!(plain, shared);
}

/// With more conversations than places everybody gets the same number of rows, whatever the
/// numbers are; a late one is served at once and then waits like the others.
#[test]
fn the_queue_is_fair() {
    let toy = ToyConfig::default();
    let picker = NoisePicker {
        seed: 4,
        temperature: 0.5,
    };
    for (users, limit) in [(5, 4), (6, 4), (7, 4), (8, 3), (3, 2)] {
        let cfg = DriverConfig {
            policy: Policy::Off,
            conversations_per_pass: limit,
            ..DriverConfig::default()
        };
        let mut driver = Driver::new(ToyModel::new(toy), picker, cfg);
        let start = |driver: &mut Driver<ToyModel, NoisePicker>, c: u64| {
            let rules = StopRules::max_new_tokens(1000);
            driver.start(c, &[1 + c as u32, 4], rules).unwrap();
        };
        for c in 0..users - 1 {
            start(&mut driver, c);
        }
        for _ in 0..7 {
            driver.step().unwrap();
        }
        start(&mut driver, users - 1);
        let mut rows = vec![0u32; users as usize];
        for _ in 0..12 * users {
            for t in &driver.step().unwrap().tokens {
                rows[t.0 as usize] += 1;
            }
        }
        let (least, most) = (rows.iter().min().unwrap(), rows.iter().max().unwrap());
        assert!(most - least <= 1, "{users} users, {limit} places: {rows:?}");
    }
}

/// Copied chains with several conversations: two get a sure row each instead of a guess,
/// the row left over with three goes to the one that copies, four and more have no room.
/// Nobody loses a row to a copy, and the tokens are those without chains.
#[test]
fn copies_stay_within_their_share() {
    // A picker that repeats the prompt over and over, so that every conversation copies.
    #[derive(Clone, Copy)]
    struct Repeat;
    impl TokenPicker for Repeat {
        fn pick(&self, _: ConversationId, position: u64, _: &[f32]) -> Token {
            (position % 13) as Token
        }
    }
    let toy = ToyConfig {
        mtp_depth: 2,
        ..ToyConfig::default()
    };
    let prompt: Vec<Token> = (0..39).map(|i| i % 13).collect();
    let write = |users: u64, rows: usize, places: usize| {
        let cfg = DriverConfig {
            policy: Policy::OneOrTwo,
            max_rows_per_pass: 4,
            conversations_per_pass: places,
            draft_conversations: 3,
            drafts_per_pass: if users == 3 { 1 } else { usize::MAX },
            copy: CopyConfig::rows(rows),
            ..DriverConfig::default()
        };
        let mut driver = Driver::new(ToyModel::new(toy), Repeat, cfg);
        for c in 0..users {
            driver
                .start(c, &prompt, StopRules::max_new_tokens(90))
                .unwrap();
        }
        let mut widest = 0;
        for _ in 0..12 {
            driver.step().unwrap();
        }
        let steps = driver.model().counters().draft_steps;
        for _ in 0..8 {
            let report = driver.step().unwrap();
            widest = widest.max(report.rows);
            assert!(
                rows == 0 || report.tokens.len() == report.rows,
                "every row is right"
            );
        }
        let asked = driver.model().counters().draft_steps - steps;
        driver.run().unwrap();
        let out: Vec<_> = (0..users)
            .map(|c| driver.generated(c).unwrap().to_vec())
            .collect();
        (widest, asked, driver.stats().copy.clone(), out)
    };
    for (users, places, rows) in [
        (1, 4, 4),
        (2, 4, 4),
        (3, 4, 4),
        (4, 4, 4),
        (6, 4, 4),
        (8, 8, 8),
    ] {
        let (widest, asked, copy, out) = write(users, 4, places);
        assert_eq!(widest, rows, "{users} users");
        assert_eq!(copy.passes > 0, users < 4, "{users} users: {copy:?}");
        assert_eq!((copy.broken, asked), (0, 0), "{users} users");
        assert_eq!(copy.rows, copy.accepted);
        assert_eq!(out, write(users, 0, places).3);
    }
}
