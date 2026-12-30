//! Drafts beside other conversations by their cost ([`moe_draft::DriverConfig::by_cost`]): a
//! model that takes a known time for every pass and every draft step, on a clock of its own.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use moe_draft::toy::{NoisePicker, TestRng};
use moe_draft::{
    Clock, ConversationId, CostProfile, DraftRequest, DraftToken, Driver, DriverConfig, ModelDraft,
    Policy, Row, RowModel, StopRules, Token, TokenPicker,
};

const VOCAB: u32 = 1 << 18;

/// Nanoseconds of a clock only the model moves.
#[derive(Debug, Default)]
struct Hand(AtomicU64);
impl Clock for Hand {
    fn seconds(&self) -> f64 {
        self.0.load(Ordering::Relaxed) as f64 * 1e-9
    }
}
impl Hand {
    fn pass(&self, ms: f64) {
        self.0.fetch_add((ms * 1e6) as u64, Ordering::Relaxed);
    }
}

/// What a conversation writes, and at each place what the draft head says comes next and how
/// sure it is.
#[derive(Clone)]
struct Script(Vec<(Token, Token, f32)>);

struct Timed {
    scripts: Vec<Script>,
    /// Milliseconds of a pass by rows, and of the draft steps of so many conversations.
    pass: Vec<f64>,
    steps: fn(usize) -> f64,
    clock: Arc<Hand>,
    rows: Vec<Row>,
    /// Rows, drafted rows and draft steps so far.
    seen: (usize, usize, usize),
    /// Rows and drafted rows of each pass.
    passes: Vec<(usize, usize)>,
}

impl RowModel for Timed {
    type Error = String;
    fn vocab_size(&self) -> u32 {
        VOCAB
    }
    fn prefill(&mut self, _: ConversationId, _: &[Token]) -> Result<(), String> {
        Ok(())
    }
    fn run_pass(
        &mut self,
        rows: &[Row],
        _: &dyn TokenPicker,
        picked: &mut Vec<Token>,
    ) -> Result<(), String> {
        self.clock.pass(self.pass[rows.len() - 1]);
        self.seen.0 += rows.len();
        let drafted = rows.iter().filter(|r| r.parent.is_some()).count();
        self.seen.1 += drafted;
        self.passes.push((rows.len(), drafted));
        self.rows = rows.to_vec();
        picked.extend(rows.iter().map(|r| {
            let script = &self.scripts[r.conversation as usize].0;
            script[(r.position + 1) as usize % script.len()].0
        }));
        Ok(())
    }
    fn commit(
        &mut self,
        _: &[u32],
        requests: &[DraftRequest],
        drafts: &mut Vec<ModelDraft>,
    ) -> Result<(), String> {
        self.seen.2 += requests.len();
        self.clock.pass((self.steps)(requests.len()));
        for r in requests {
            let row = self.rows[r.row as usize];
            let script = &self.scripts[row.conversation as usize].0;
            // The row gives the token behind it; the drafts are those after that.
            let step = |k: u32| {
                let at = (row.position + 1) as usize + k as usize;
                let (_, token, confidence) = script[at % script.len()];
                DraftToken { token, confidence }
            };
            drafts.push(ModelDraft {
                row: r.row,
                tokens: (0..r.depth).map(step).collect(),
            });
        }
        Ok(())
    }
    fn max_draft_depth(&self) -> u32 {
        2
    }
    fn release(&mut self, _: ConversationId) {}
}

/// Text whose drafts are right with probability `sure` where the head says so (seven of ten
/// places) and seldom elsewhere.
fn script(seed: u64, sure: f64) -> Script {
    let mut rng = TestRng(seed);
    let text: Vec<Token> = (0..4001).map(|_| 1 + rng.below(9999) as u32).collect();
    let mut place = |i: usize| {
        let p = if rng.below(10) < 7 { sure } else { 0.25 };
        let hit = rng.unit() < p;
        (text[i], if hit { text[i + 1] } else { 0 }, p as f32)
    };
    Script((0..4000).map(&mut place).collect())
}

struct Outcome {
    rate: f64,
    seen: (usize, usize, usize),
    texts: Vec<Vec<Token>>,
}

fn write(
    scripts: &[Script],
    pass: &[f64],
    steps: fn(usize) -> f64,
    by_cost: bool,
    each: u64,
) -> Outcome {
    let clock = Arc::new(Hand::default());
    let users = scripts.len();
    let model = Timed {
        scripts: scripts.to_vec(),
        pass: pass.to_vec(),
        steps,
        clock: Arc::clone(&clock),
        rows: Vec::new(),
        seen: (0, 0, 0),
        passes: Vec::new(),
    };
    let cfg = DriverConfig {
        policy: if by_cost {
            Policy::OneOrTwo
        } else {
            Policy::Off
        },
        max_rows_per_pass: 8,
        measure_pass_time: true,
        by_cost,
        ..DriverConfig::default()
    };
    let picker = NoisePicker {
        seed: 1,
        temperature: 0.0,
    };
    let mut driver = Driver::new(model, picker, cfg);
    driver.set_clock(clock.clone());
    // A profile that is a quarter off: the measured times count.
    let start = pass.iter().map(|ms| ms * 1.25e-3).collect();
    driver.gate_mut().set_cost_profile(CostProfile::new(start));
    driver
        .gate_mut()
        .set_step_cost(0, steps(users) * 1e-3 / users as f64);
    for (c, s) in scripts.iter().enumerate() {
        let stop = StopRules::max_new_tokens(each);
        driver.start(c as u64, &[s.0[0].0], stop).unwrap();
    }
    // Until the first one ends: then the others would write among themselves.
    let mut tokens = 0;
    while driver.active() == users {
        let width = if by_cost {
            driver.gate().best_width(users, 8)
        } else {
            users
        };
        driver.set_shares(width, usize::MAX, usize::MAX);
        tokens += driver.step().unwrap().tokens.len();
    }
    let rate = tokens as f64 / clock.seconds();
    let seen = driver.model().seen;
    driver.run().unwrap();
    let text = |c| driver.generated(c as u64).unwrap().to_vec();
    Outcome {
        rate,
        seen,
        texts: (0..users).map(text).collect(),
    }
}

/// Passes of a device that computes four rows at a time, and of one with kernels for eight.
const FOURS: [f64; 8] = [18.5, 20.1, 23.3, 27.9, 40.6, 44.4, 48.4, 50.8];
const EIGHTS: [f64; 8] = [18.5, 20.1, 23.3, 27.9, 30.4, 32.9, 35.5, 38.0];
fn one_by_one(users: usize) -> f64 {
    2.5 * users as f64
}
fn at_once(users: usize) -> f64 {
    if users == 0 {
        0.0
    } else {
        1.2 + 0.5 * users as f64
    }
}

#[test]
fn a_draft_beside_others_is_taken_where_it_pays() {
    // Passes, draft steps, users, how sure the head is; least gain over no drafts at all, and
    // whether drafts pay.
    for (pass, steps, users, sure, gain, pays) in [
        (&FOURS, one_by_one as fn(usize) -> f64, 4, 0.9, 0.97, false),
        (&FOURS, one_by_one, 3, 0.9, 0.97, false),
        (&FOURS, one_by_one, 2, 0.95, 1.03, true),
        (&EIGHTS, at_once, 4, 0.95, 1.08, true),
        (&EIGHTS, at_once, 4, 0.3, 0.97, false),
        (&FOURS, at_once, 8, 0.95, 1.0, false),
    ] {
        let scripts: Vec<_> = (0..users).map(|c| script(c + 1, sure)).collect();
        let plain = write(&scripts, pass, steps, false, 900);
        let by_cost = write(&scripts, pass, steps, true, 900);
        let more = by_cost.rate / plain.rate;
        let shape = format!(
            "{users} users, {sure}, {pass:?}: {more:.3}, {:?}",
            by_cost.seen
        );
        assert!(more >= gain, "{shape}");
        assert_eq!(by_cost.seen.1 * 8 > by_cost.seen.0, pays, "{shape}");
        assert_eq!(by_cost.texts, plain.texts, "{shape}");
        for (text, s) in by_cost.texts.iter().zip(&scripts) {
            assert!(text.iter().zip(&s.0[1..]).all(|(a, b)| *a == b.0));
        }
    }
}

/// Six users take turns in passes of four rows where that is faster, and write together where
/// it is not.
#[test]
fn the_width_of_a_pass_follows_its_time() {
    let scripts: Vec<_> = (0..6).map(|c| script(c + 1, 0.3)).collect();
    for (pass, width) in [(FOURS, 4), (EIGHTS, 6)] {
        let out = write(&scripts, &pass, one_by_one, true, 300);
        let best = width as f64 / pass[width - 1] * 1e3;
        assert!(
            (0.95..1.02).contains(&(out.rate / best)),
            "{} {best}",
            out.rate
        );
        let lens = out.texts.iter().map(Vec::len);
        assert_eq!(lens.collect::<Vec<_>>(), [300; 6]);
    }
}

/// A pass that tries a width ([`Driver::probe_next`]) has the row of every conversation and no
/// other, even with a sure draft for each at hand and room for it. That the drafts got no row says
/// nothing about them: the next ones are asked for as before.
#[test]
fn a_pass_that_tries_a_width_has_no_drafts_and_does_not_blame_them() {
    let scripts: Vec<_> = (0..4).map(|c| script(c + 1, 0.95)).collect();
    let clock = Arc::new(Hand::default());
    let model = Timed {
        scripts: scripts.clone(),
        pass: EIGHTS.to_vec(),
        steps: at_once,
        clock: Arc::clone(&clock),
        rows: Vec::new(),
        seen: (0, 0, 0),
        passes: Vec::new(),
    };
    let cfg = DriverConfig {
        policy: Policy::OneOrTwo,
        max_rows_per_pass: 8,
        measure_pass_time: true,
        by_cost: true,
        ..DriverConfig::default()
    };
    let picker = NoisePicker {
        seed: 1,
        temperature: 0.0,
    };
    let mut driver = Driver::new(model, picker, cfg);
    driver.set_clock(clock);
    let gate = driver.gate_mut();
    gate.set_cost_profile(CostProfile::new(EIGHTS.map(|ms| ms * 1e-3).to_vec()));
    gate.set_width_probes(true);
    gate.set_step_cost(0, 0.8e-3);
    for (c, s) in scripts.iter().enumerate() {
        let stop = StopRules::max_new_tokens(400);
        driver.start(c as u64, &[s.0[0].0], stop).unwrap();
    }
    for _ in 0..40 {
        driver.probe_next();
        driver.step().unwrap();
    }
    assert_eq!(driver.model().passes, [(4, 0); 40]);
    assert_eq!(driver.model().seen.2, 4 * 40, "drafts asked for");
    let tried = driver.stats().width_probes.clone();
    let all = moe_draft::WidthProbe {
        rows: 4,
        passes: 40,
        measured: 40,
    };
    assert_eq!(tried, [all]);
    // Only the pass it was asked for.
    driver.run().unwrap();
    assert!(driver.model().passes[40].1 > 0, "drafts have rows again");
    assert_eq!(driver.stats().width_probes, tried);
    for (c, s) in scripts.iter().enumerate() {
        let text = driver.generated(c as u64).unwrap();
        assert!(text.len() == 400 && text.iter().zip(&s.0[1..]).all(|(a, b)| *a == b.0));
    }
}
