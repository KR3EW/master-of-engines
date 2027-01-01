//! Long copied chains against a plain writer of the same text: every token, the rows of every
//! pass, where blocks begin, and what their times teach the gate.

use std::sync::Arc;
use std::time::Duration;

use moe_draft::toy::{NoisePicker, TestRng};
use moe_draft::{
    Clock, ConversationId, CopyConfig, CostProfile, DraftRequest, DraftToken, Driver, DriverConfig,
    LookupConfig, LookupSource, ManualClock, ModelDraft, Policy, Row, RowModel, StopRules, Token,
    TokenPicker,
};

/// Tokens at and above this one stand in a prompt but are never fed as a draft: the places of
/// pictures.
const VOCAB: Token = 1 << 20;
/// What a row says behind a wrong token.
const LOST: Token = VOCAB - 1;
/// Most rows of a pass on the write path.
const WRITE: usize = 8;
/// Fewest rows of a block.
const BLOCK: usize = 32;

const PICKER: NoisePicker = NoisePicker {
    seed: 1,
    temperature: 0.0,
};

/// Writes given texts and holds the driver to the rules of the row interface.
struct Script {
    texts: Vec<Vec<Token>>,
    /// Tokens committed, by conversation.
    done: Vec<usize>,
    pass: Vec<(Row, bool)>,
    /// First position and rows of every pass, for conversation 0.
    seen: Vec<(usize, usize)>,
    clock: Arc<ManualClock>,
    /// Milliseconds of a pass by its rows.
    time: Box<dyn FnMut(usize) -> f64>,
    rng: TestRng,
    /// Of ten drafted tokens, how many are right.
    sure: u64,
}

impl Script {
    fn new(texts: Vec<Vec<Token>>, time: impl FnMut(usize) -> f64 + 'static) -> Self {
        Self {
            done: vec![0; texts.len()],
            texts,
            pass: Vec::new(),
            seen: Vec::new(),
            clock: Arc::new(ManualClock::new()),
            time: Box::new(time),
            rng: TestRng(5),
            sure: 7,
        }
    }
}

impl RowModel for Script {
    type Error = String;

    fn vocab_size(&self) -> u32 {
        VOCAB
    }

    fn prefill(&mut self, c: ConversationId, tokens: &[Token]) -> Result<(), String> {
        self.done[c as usize] = tokens.len();
        Ok(())
    }

    fn run_pass(
        &mut self,
        rows: &[Row],
        _: &dyn TokenPicker,
        picked: &mut Vec<Token>,
    ) -> Result<(), String> {
        self.pass.clear();
        for row in rows {
            assert!(row.token < VOCAB || row.parent.is_none());
            let c = row.conversation as usize;
            let at = row.position as usize;
            let before = match row.parent {
                None => {
                    assert_eq!(at, self.done[c], "a row in the wrong place");
                    true
                }
                Some(p) => {
                    let (parent, right) = self.pass[p as usize];
                    assert_eq!(parent.conversation, row.conversation);
                    assert_eq!(parent.position + 1, row.position);
                    right
                }
            };
            let right = before && self.texts[c].get(at) == Some(&row.token);
            let next = self.texts[c].get(at + 1).copied().filter(|_| right);
            picked.push(next.unwrap_or(LOST));
            self.pass.push((*row, right));
        }
        let own = rows.iter().filter(|r| r.conversation == 0);
        let first = own.clone().map(|r| r.position as usize).min();
        self.seen.extend(first.map(|at| (at, own.count())));
        let ms = (self.time)(rows.len());
        self.clock.advance(Duration::from_secs_f64(ms * 1e-3));
        Ok(())
    }

    fn commit(
        &mut self,
        accepted: &[u32],
        requests: &[DraftRequest],
        drafts: &mut Vec<ModelDraft>,
    ) -> Result<(), String> {
        for &i in accepted {
            let (row, right) = self.pass[i as usize];
            let done = &mut self.done[row.conversation as usize];
            assert!(right && *done == row.position as usize, "a wrong row");
            *done += 1;
        }
        for r in requests {
            let (row, _) = self.pass[r.row as usize];
            let text = &self.texts[row.conversation as usize];
            let tokens = (0..r.depth as usize)
                .map(|k| {
                    let right = self.rng.below(10) < self.sure;
                    let next = text.get(row.position as usize + 2 + k).copied();
                    DraftToken {
                        token: next.filter(|_| right).unwrap_or(3),
                        confidence: 0.7,
                    }
                })
                .collect();
            drafts.push(ModelDraft { row: r.row, tokens });
        }
        Ok(())
    }

    fn max_draft_depth(&self) -> u32 {
        2
    }

    fn draft_step_cost_s(&self) -> f64 {
        0.001
    }

    fn release(&mut self, _: ConversationId) {}
}

fn config(policy: Policy, edits: bool) -> DriverConfig {
    DriverConfig {
        policy,
        max_rows_per_pass: WRITE,
        measure_pass_time: true,
        copy: CopyConfig {
            blocks: 128,
            edits,
            ..CopyConfig::up_to(WRITE)
        },
        ..DriverConfig::default()
    }
}

fn driver(model: Script, cfg: DriverConfig) -> Driver<Script, NoisePicker> {
    let clock = Arc::clone(&model.clock);
    let mut driver = Driver::new(model, PICKER, cfg);
    driver.set_clock(clock);
    driver
}

/// Milliseconds of a pass by its rows; more rows go on by the last step.
const TABLE: [f64; WRITE] = [20.0, 22.0, 25.0, 28.8, 44.0, 46.0, 48.0, 53.8];

/// What a pass takes: on the write path as in the table, as a block far less than the table goes on.
fn device(rows: usize) -> f64 {
    match TABLE.get(rows - 1) {
        Some(ms) => *ms,
        None => (3.0 + 0.0165 * rows as f64) * TABLE[WRITE - 1],
    }
}

/// A copy comes to a picture of the prompt. The chain ends in front of it, and what is left is no
/// block: it has no more rows than the write path takes.
#[test]
fn a_block_that_comes_to_a_picture_is_no_wide_pass() {
    for before in 300..340 {
        let mut prompt: Vec<Token> = (1000..1000 + before).collect();
        prompt.extend(VOCAB..VOCAB + 400);
        prompt.extend(5000..8000);
        let mut answer: Vec<Token> = (1000..1000 + before).collect();
        answer.extend(20..60);
        let text = [&prompt[..], &answer].concat();
        let mut driver = driver(
            Script::new(vec![text], device),
            config(Policy::OneOrTwo, false),
        );
        let stop = StopRules::max_new_tokens(answer.len() as u64);
        driver.start(0, &prompt, stop).unwrap();
        driver.run().unwrap();
        assert_eq!(driver.generated(0).unwrap(), answer);
        let seen = &driver.model().seen;
        assert!(seen.iter().any(|p| p.1 >= BLOCK), "no block");
        let wide: Vec<_> = seen.iter().filter(|p| (9..BLOCK).contains(&p.1)).collect();
        assert!(wide.is_empty(), "{before}: {wide:?}");
    }
}

/// A block is computed on the path of prompts. Its time says nothing about a row of the write
/// path, whose prices decide how many drafts a pass has.
#[test]
fn blocks_do_not_change_the_price_of_a_drafted_row() {
    for profile in [true, false] {
        let mut prices = Vec::new();
        for blocks in [0, 128] {
            let source: Vec<Token> = (1000..5000).collect();
            // A changed token now and then, so that blocks have all lengths.
            let mut answer = source.clone();
            for at in (150..4000).step_by(170) {
                answer[at] = 7;
            }
            let text = [&source[..], &answer].concat();
            let mut cfg = config(Policy::OneOrTwo, false);
            cfg.copy.blocks = blocks;
            // By the line that the driver starts from, where there is no table.
            let line = cfg.cost;
            let time = move |rows: usize| match (profile, rows) {
                (false, ..=WRITE) => line.pass_seconds(rows) * 1e3,
                _ => device(rows),
            };
            let mut driver = driver(Script::new(vec![text], time), cfg);
            if profile {
                let table = CostProfile::new(TABLE.map(|ms| ms * 1e-3).to_vec());
                driver.gate_mut().set_cost_profile(table);
            }
            let stop = StopRules::max_new_tokens(answer.len() as u64);
            driver.start(0, &source, stop).unwrap();
            driver.run().unwrap();
            let long = driver.model().seen.iter().filter(|p| p.1 >= BLOCK).count();
            assert_eq!(long > 5, blocks > 0, "{long} blocks");
            let price = |n: usize| driver.gate().expected_pass_seconds(n);
            prices.push([1, 2, 3, 4, 8].map(price));
        }
        for (with, without) in prices[1].iter().zip(&prices[0]) {
            assert!(
                (with / without - 1.0).abs() < 0.01,
                "profile {profile}, with blocks {:?}, without {:?}",
                prices[1],
                prices[0]
            );
        }
    }
}

/// A text that copies parts of `source`, with changed, added and missing tokens, and goes on by
/// itself between them.
fn copying(rng: &mut TestRng, source: &[Token], len: usize) -> Vec<Token> {
    let every = [12, 40, 150, 100_000][rng.below(4) as usize];
    let mut out = Vec::new();
    while out.len() < len {
        let start = rng.below(source.len() as u64) as usize;
        let end = (start + 20 + rng.below(900) as usize).min(source.len());
        for &t in source[start..end].iter().take_while(|t| **t < VOCAB) {
            match rng.below(every) {
                0 => out.push(50 + rng.below(3) as Token),
                1 => out.extend([60, 61, t]),
                2 => {}
                _ => out.push(t),
            }
        }
        for _ in 0..rng.below(12) {
            out.push(100 + rng.below(500) as Token);
        }
    }
    out.truncate(len);
    out
}

/// A prompt with repeated passages, and a picture in some.
fn prompt(rng: &mut TestRng) -> Vec<Token> {
    let n = 300 + rng.below(2500) as Token;
    let first = 1000 * (1 + rng.below(5)) as Token;
    let mut out: Vec<Token> = (first..first + n).collect();
    if rng.below(2) == 0 {
        let at = rng.below(out.len() as u64) as usize;
        let behind = out.split_off(at);
        out.extend(VOCAB..VOCAB + 60);
        out.extend(behind);
    }
    if rng.below(2) == 0 {
        let again = out[..out.len() / 3].to_vec();
        out.extend(again);
    }
    for t in out.iter_mut() {
        if rng.below(25) == 0 && *t < VOCAB {
            *t = 40 + rng.below(4) as Token;
        }
    }
    out
}

const POLICIES: [Policy; 5] = [
    Policy::Gate,
    Policy::OneOrTwo,
    Policy::FixedDepth(1),
    Policy::FixedDepth(3),
    Policy::All,
];

/// Conversations that come, wait and go under every rule, with probes and blocks switched on and
/// off: each gets the tokens of its text and nothing else, no pass has more rows than allowed, and
/// every one that runs gets on.
#[test]
fn any_schedule_writes_the_texts() {
    let (mut blocks, mut drafted) = (0, 0);
    for seed in 0..400 {
        let mut rng = TestRng(seed);
        let users = 1 + rng.below(5) as usize;
        let (mut prompts, mut answers) = (Vec::new(), Vec::new());
        for _ in 0..users {
            let p = prompt(&mut rng);
            let len = 100 + rng.below(1500) as usize;
            answers.push(copying(&mut rng, &p, len));
            prompts.push(p);
        }
        let texts = prompts.iter().zip(&answers);
        let texts = texts.map(|(p, a)| [&p[..], a].concat()).collect();
        let policy = POLICIES[rng.below(5) as usize];
        let mut model = Script::new(texts, device);
        model.sure = rng.below(11);
        let mut driver = driver(model, config(policy, rng.below(2) == 0));
        let table = CostProfile::new(TABLE.map(|ms| ms * 1e-3).to_vec());
        driver.gate_mut().set_cost_profile(table);
        driver.gate_mut().set_width_probes(true);
        if rng.below(2) == 0 {
            let lookup = LookupSource::new(LookupConfig::default());
            driver.add_source(Box::new(lookup)).unwrap();
        }
        let mut next = 0;
        let writes = |d: &Driver<_, _>, c: usize| d.finish_reason(c as u64).is_none();
        while next < users || (0..next).any(|c| writes(&driver, c)) {
            if next < users && (driver.active() == 0 || rng.below(60) == 0) {
                // Texts beside the prompt: parts of others, some with nothing to do with it.
                let texts: Vec<Vec<Token>> = (0..rng.below(3))
                    .map(|_| answers[rng.below(users as u64) as usize].clone())
                    .collect();
                let stop = StopRules::max_new_tokens(answers[next].len() as u64);
                driver
                    .start_with_texts(next as u64, &prompts[next], &texts, stop)
                    .unwrap();
                next += 1;
            }
            let who = rng.below(next.max(1) as u64);
            match rng.below(40) {
                0 => driver.set_paused(who, true),
                1..4 => driver.set_paused(who, false),
                4 => driver.set_draft(who, [None, Some(true), Some(false)][rng.below(3) as usize]),
                5 => driver.set_first((rng.below(2) == 0).then_some(who)),
                6 => driver.set_blocks([0, 48, 128][rng.below(3) as usize]),
                7 => driver.set_by_cost(rng.below(2) == 0, WRITE),
                8 => driver.probe_next(),
                9 => {
                    let [a, b, c] = [8, 5, 3].map(|n| 1 + rng.below(n) as usize);
                    driver.set_shares(a, b, c);
                }
                _ => {}
            }
            if driver.active() == 0 {
                (0..next).for_each(|c| driver.set_paused(c as u64, false));
                if driver.active() == 0 {
                    continue;
                }
            }
            let running = driver.active();
            let report = driver.step().unwrap();
            assert!(!report.tokens.is_empty(), "{seed}: a pass without a token");
            let rows = report.rows;
            blocks += usize::from(rows >= BLOCK);
            drafted += usize::from(rows > running);
            let block = running == 1 && (BLOCK..=128).contains(&rows);
            assert!(rows <= WRITE || block, "{seed}: {rows} rows for {running}");
        }
        for (c, answer) in answers.iter().enumerate() {
            assert_eq!(driver.generated(c as u64).unwrap(), answer, "{seed}: {c}");
        }
        let s = driver.stats();
        assert_eq!(s.tokens, answers.iter().map(|a| a.len() as u64).sum());
        assert_eq!(s.rows, s.mandatory_rows + s.draft_rows);
        assert_eq!(s.tokens, s.mandatory_rows + s.accepted_draft_rows);
        assert_eq!(s.discarded_rows, s.draft_rows - s.accepted_draft_rows);
        let kept = |rows: u64, accepted: u64| assert!(accepted <= rows, "{seed}: {s:?}");
        kept(s.copy.rows, s.copy.accepted);
        kept(s.copy.text_rows, s.copy.text_accepted);
        let by_source: u64 = s.sources.iter().map(|s| s.accepted()).sum();
        assert_eq!(s.accepted_draft_rows, by_source + s.copy.accepted);
    }
    assert!(blocks > 500 && drafted > 5000, "{blocks} {drafted}");
}

/// One that writes alone: where blocks begin and how long they are follows from the text, whatever
/// the passes took, how sure the drafts were and which sources there are.
#[test]
fn blocks_of_one_writer_do_not_depend_on_times() {
    let (mut all, mut moved) = (0, Vec::new());
    for seed in 0..600 {
        let mut rng = TestRng(1000 + seed);
        let source = prompt(&mut rng);
        let len = 600 + rng.below(1500) as usize;
        let answer = copying(&mut rng, &source, len);
        let text = [&source[..], &answer].concat();
        let edits = rng.below(2) == 0;
        let texts: Vec<Vec<Token>> = match rng.below(3) {
            0 => vec![copying(&mut rng, &source, 400), answer[..len / 2].to_vec()],
            _ => Vec::new(),
        };
        let run = |way: u64| {
            let mut times = TestRng(way);
            let time = move |rows| device(rows) * (0.4 + 1.2 * times.unit());
            let mut model = Script::new(vec![text.clone()], time);
            model.sure = [10, 0, 7, 5][way as usize % 4];
            model.rng = TestRng(way);
            let policy = POLICIES[(seed + way) as usize % 5];
            let mut driver = driver(model, config(policy, edits));
            if way % 2 == 1 {
                let table = CostProfile::new(TABLE.map(|ms| ms * 1e-3).to_vec());
                driver.gate_mut().set_cost_profile(table);
                let lookup = LookupSource::new(LookupConfig::default());
                driver.add_source(Box::new(lookup)).unwrap();
            }
            let stop = StopRules::max_new_tokens(len as u64);
            driver.start_with_texts(0, &source, &texts, stop).unwrap();
            driver.run().unwrap();
            assert_eq!(driver.generated(0).unwrap(), answer);
            assert!(driver.model().clock.seconds() > 0.0);
            let mut seen = driver.model().seen.clone();
            seen.retain(|p| p.1 >= BLOCK);
            seen
        };
        let first = run(0);
        all += first.len();
        for way in 1..4 {
            let other = run(way);
            if other != first {
                let at = first.iter().zip(&other).position(|(a, b)| a != b);
                moved.push((seed, way, at, source.len()));
            }
        }
    }
    assert!(all > 1000, "{all} blocks");
    assert!(moved.is_empty(), "{} moved: {moved:?}", moved.len());
}
