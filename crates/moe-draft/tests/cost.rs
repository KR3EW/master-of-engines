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
    spell: Spell,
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
        let slow = rows.len() > 4 && self.spell.0.contains(&self.passes.len());
        let times = if slow { self.spell.1 } else { 1.0 };
        self.clock.pass(self.pass[rows.len() - 1] * times);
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
        spell: NEVER,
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
        spell: NEVER,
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

/// Milliseconds of a pass by rows as a starting table has them: five and more rows cost far more
/// than four.
const TABLE: [f64; 8] = [18.8, 20.7, 23.5, 27.1, 41.4, 43.2, 45.1, 50.6];
/// A device on which eight rows take less, and one on which they take more.
const CHEAP: [f64; 8] = [18.5, 20.1, 23.3, 27.8, 31.4, 34.9, 38.5, 42.0];
const DEAR: [f64; 8] = [18.5, 20.1, 23.3, 27.8, 53.0, 53.0, 53.0, 53.0];

/// Passes that take so many times as long if they have more than four rows.
type Spell = (std::ops::Range<usize>, f64);

struct Beside {
    driver: Driver<Timed, NoisePicker>,
    /// Tokens per second until the first one ended.
    rate: f64,
    /// The same of the slowest one.
    least: f64,
    texts: Vec<Vec<Token>>,
}

/// Writes with drafts by cost from [`TABLE`] on a device whose passes take `pass` milliseconds.
fn beside(scripts: &[Script], pass: [f64; 8], probes: bool, each: u64, spell: Spell) -> Beside {
    let users = scripts.len();
    let clock = Arc::new(Hand::default());
    let model = Timed {
        scripts: scripts.to_vec(),
        pass: pass.to_vec(),
        steps: at_once,
        clock: Arc::clone(&clock),
        rows: Vec::new(),
        seen: (0, 0, 0),
        passes: Vec::new(),
        spell,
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
    driver.set_clock(clock.clone());
    let gate = driver.gate_mut();
    gate.set_cost_profile(CostProfile::new(TABLE.map(|ms| ms * 1e-3).to_vec()));
    gate.set_draft_probes(probes);
    gate.set_step_cost(0, at_once(users) * 1e-3 / users as f64);
    for (c, s) in scripts.iter().enumerate() {
        let stop = StopRules::max_new_tokens(each);
        driver.start(c as u64, &[s.0[0].0], stop).unwrap();
    }
    let mut tokens = 0;
    while driver.active() == users {
        tokens += driver.step().unwrap().tokens.len();
    }
    let seconds = clock.seconds();
    let written = (0..users).map(|c| driver.generated(c as u64).unwrap().len());
    let least = written.min().unwrap() as f64 / seconds;
    driver.run().unwrap();
    let text = |c| driver.generated(c as u64).unwrap().to_vec();
    let texts = (0..users).map(text).collect();
    Beside {
        driver,
        rate: tokens as f64 / seconds,
        least,
        texts,
    }
}

const NEVER: Spell = (0..0, 1.0);

fn drafted(passes: &[(usize, usize)]) -> usize {
    passes.iter().filter(|p| p.1 > 0).count()
}

/// The table holds eight rows for so dear that no pass has them, so their time is never
/// corrected. With probes it is, and the drafts come.
#[test]
fn a_table_that_is_too_dear_does_not_keep_drafts_out() {
    for users in [3, 4] {
        let scripts: Vec<_> = (0..users).map(|c| script(c + 1, 0.9)).collect();
        let off = beside(&scripts, CHEAP, false, 2000, NEVER);
        let on = beside(&scripts, CHEAP, true, 2000, NEVER);
        let wide = |b: &Beside| b.driver.model().passes.iter().filter(|p| p.0 > 4).count();
        assert!(wide(&off) * 10 < wide(&on), "{} {}", wide(&off), wide(&on));
        assert_eq!(off.driver.stats().draft_probes, 0);
        let tried = on.driver.stats().draft_probes;
        assert!((1..=8).contains(&tried), "{users}: {tried}");
        assert!(
            on.rate > 1.03 * off.rate,
            "{users}: {} {}",
            on.rate,
            off.rate
        );
        assert_eq!(on.texts, off.texts);
    }
}

/// Where the table is right, or drafts are wrong most of the time, a few tries are all there is,
/// and they cost next to nothing.
#[test]
fn draft_probes_give_up_where_drafts_do_not_pay() {
    for (pass, sure) in [(DEAR, 0.9), (CHEAP, 0.3)] {
        for users in [3, 4] {
            let scripts: Vec<_> = (0..users).map(|c| script(c + 1, sure)).collect();
            let on = beside(&scripts, pass, true, 3000, NEVER);
            let plain = users as f64 / pass[users as usize - 1] * 1e3;
            let tried = on.driver.stats().draft_probes;
            let passes = on.driver.stats().passes;
            let shape = format!(
                "{users} users, {sure}: {tried} of {passes}, {}",
                on.rate / plain
            );
            assert!(tried <= 8 + passes / 256, "{shape}");
            assert!(on.rate > 0.99 * plain, "{shape}");
            assert!(on.least > 0.98 * plain / users as f64, "{shape}");
        }
    }
}

/// A slow spell of the machine makes wide passes look dear. A later try finds out that it is over.
#[test]
fn drafts_come_back_after_a_slow_spell() {
    let scripts: Vec<_> = (0..4).map(|c| script(c + 1, 0.9)).collect();
    let on = beside(&scripts, CHEAP, true, 4000, (0..200, 1.8));
    let passes = &on.driver.model().passes;
    assert!(drafted(&passes[..200]) < 60, "{}", drafted(&passes[..200]));
    let late = &passes[700..1500];
    assert!(drafted(late) > 600, "{} of 800", drafted(late));
}

/// A pass that takes many times what the table says counts as a hiccup, not as its time. If all
/// passes of a row count do, the tries of it end all the same.
#[test]
fn a_row_count_that_never_gets_a_time_is_given_up() {
    let mut pass = CHEAP;
    pass[4..].fill(260.0);
    let scripts: Vec<_> = (0..4).map(|c| script(c + 1, 0.8)).collect();
    let on = beside(&scripts, pass, true, 2000, NEVER);
    let (tried, passes) = (on.driver.stats().draft_probes, on.driver.stats().passes);
    // Four for each of four row counts, and later a few more, ever further apart.
    assert!((1..=16 + 4 * 3).contains(&tried), "{tried} of {passes}");
    let late = &on.driver.model().passes[1000..];
    assert!(drafted(late) < 12, "{} of {}", drafted(late), late.len());
}

/// Two whose drafts are nearly always right write beside one whose drafts are not: alone they
/// would take all the gain, and each of their rows makes the pass of the third longer.
#[test]
fn nobody_is_left_behind_for_the_drafts_of_others() {
    let sure = [0.95, 0.95, 0.2];
    let scripts: Vec<_> = (1..).zip(sure).map(|(c, p)| script(c, p)).collect();
    let on = beside(&scripts, DEAR, true, 2000, NEVER);
    let off = beside(&scripts, DEAR, false, 2000, NEVER);
    let plain = 1e3 / DEAR[2];
    let shape = format!("{} {} {plain}", on.least, off.least);
    assert!(
        off.least < 0.95 * plain,
        "the rule without probes does: {shape}"
    );
    assert!(on.least > 0.97 * plain, "{shape}");
    assert_eq!(on.texts, off.texts);
}

/// A caller that has no time for a try now ([`Driver::hold_draft_probes`]) gets none.
#[test]
fn held_probes_try_nothing() {
    let scripts: Vec<_> = (0..4).map(|c| script(c + 1, 0.8)).collect();
    let mut on = beside(&scripts, CHEAP, true, 1, NEVER);
    on.driver.hold_draft_probes(true);
    for (c, s) in (10..).zip(&scripts) {
        let id = c as u64 - 10;
        on.driver.remove(id);
        let stop = StopRules::max_new_tokens(600);
        on.driver.start(id, &[s.0[0].0], stop).unwrap();
    }
    for _ in 0..200 {
        on.driver.step().unwrap();
    }
    assert_eq!(on.driver.stats().draft_probes, 0);
    on.driver.hold_draft_probes(false);
    for _ in 0..20 {
        on.driver.step().unwrap();
    }
    assert!(on.driver.stats().draft_probes > 0);
}
