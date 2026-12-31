//! Whole runs of `moe tune` on a machine of numbers: how often a switch without effect wins and
//! one with an effect does not. The times spread as measured ones do: around a mean, with passes
//! of other rows, with a clock that steps or wanders, and with something else running now and then.

use std::cell::Cell;

use super::*;

#[path = "tune_sim_mixed.rs"]
mod mixed;

/// Random numbers, the same in every run.
struct Dice(u64);
impl Dice {
    fn unit(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let r = (-2.0 * (self.unit() + 1e-300).ln()).sqrt();
        r * (std::f64::consts::TAU * self.unit()).cos()
    }
    fn between(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.unit()
    }
}

/// How equal measurements differ, in percent.
#[derive(Clone, Copy, Debug, Default)]
struct Spread {
    /// Each by itself.
    each: f64,
    /// Share of the readings whose passes have other rows.
    rows: f64,
    /// Size of the steps of the clock, one in ten minutes on average.
    steps: f64,
    /// Standard deviation of a slow wandering that forgets itself in three minutes.
    wanders: f64,
    /// What a cold machine is faster by. Gone after some minutes.
    cold: f64,
    /// Share of the readings beside which something else runs.
    beside: f64,
}

struct Machine {
    gains: Vec<(&'static str, f64)>,
    spread: Spread,
    dice: Dice,
    clock: std::rc::Rc<Cell<Instant>>,
    begun: Instant,
    /// Percent by the steps and the wandering so far, and when they were looked at.
    step: f64,
    wandered: f64,
    looked: Instant,
    /// Whether deeper drafts are faster with these texts.
    deeper: f64,
    blocks: usize,
}

impl Machine {
    fn pass_time(&mut self, seconds: u64) {
        self.clock
            .set(self.clock.get() + Duration::from_secs(seconds));
    }

    fn reading(&mut self, on: &[&str], task: Task) -> Reading {
        let s = self.spread;
        let now = self.clock.get();
        let since = (now - self.looked).as_secs_f64();
        self.looked = now;
        if self.dice.unit() < since / 600.0 {
            self.step = self.dice.between(-1.0, 1.0) * s.steps;
        }
        let keeps = (-since / 180.0).exp();
        self.wandered =
            self.wandered * keeps + (1.0 - keeps * keeps).sqrt() * s.wanders * self.dice.normal();
        let warm = (-(now - self.begun).as_secs_f64() / 120.0).exp();
        let mut speed = self.step + self.wandered + s.cold * warm;
        if self.dice.unit() < s.beside {
            speed -= self.dice.between(3.0, 5.0);
        }
        let gain = |prompts: bool| -> f64 {
            let of = self.gains.iter().filter(|g| {
                on.contains(&g.0)
                    && rules::find(g.0).is_some_and(|s| (s.part == Part::Prompts) == prompts)
            });
            of.map(|g| g.1).sum()
        };
        let (reads, writes) = (gain(true), gain(false));
        let mut r = Reading::default();
        let both = matches!(task, Task::Both { .. });
        let mut put = |r: &mut Reading, m: &str, at: f64, percent: f64| {
            let all = 1.0 + (percent + speed + s.each * self.dice.normal()) / 100.0;
            r.put(
                m,
                if rules::higher_is_better(m) {
                    at * all
                } else {
                    at / all
                },
            );
        };
        if both || task == Task::Prompts {
            for (m, at) in [
                (rules::READ_SHORT, 560.0),
                (rules::READ_MIDDLE, 890.0),
                (rules::READ_LONG, 4900.0),
            ] {
                put(&mut r, m, at, reads);
            }
        }
        if task != Task::Prompts {
            put(&mut r, rules::PASS[0].0, 17.8, writes);
            put(&mut r, rules::PASS[1].0, 20.2, writes);
            let other = self.dice.unit() < s.rows;
            let share = if other {
                self.dice.between(0.05, 0.7)
            } else {
                0.0
            };
            // By 6 percent if every pass had one row more: 4.4 at a share of 0.73 was measured.
            let more = writes + 6.0 * share * self.deeper;
            let mut put = |r: &mut Reading, m: &str, at: f64| {
                let all = 1.0 + (more + speed + s.each * self.dice.normal()) / 100.0;
                r.put(m, at * all);
            };
            put(&mut r, rules::WRITE, 77.0);
            put(&mut r, rules::EDIT, 130.0);
            let three = 100 + (600.0 * share) as u64;
            // At equal rows a reading spread as little as one with the same rows, and a little
            // more where the rows were others.
            let even = writes + speed + (s.each + 0.7 * share) * self.dice.normal();
            let by = 1.0 / (1.0 + even / 100.0);
            let rows = [
                (1, 30, 17.8),
                (2, 870 - three, 20.2 - 0.3 * share),
                (3, three, 23.0),
            ];
            let mut whole = rules::Whole::default();
            for (n, passes, ms) in rows {
                r.rows.insert(n, (passes, ms * by));
                let draft = passes as f64 * (n - 1) as f64 * 1.3 * by;
                whole.drafts += draft;
                whole.wall += passes as f64 * (ms + 0.13) * by + draft;
            }
            r.whole = Some(whole);
        }
        r.answers.insert("a".into(), "t".into());
        self.pass_time(if both { 34 } else { 17 });
        r
    }
}

impl Measure for Machine {
    fn block(
        &mut self,
        _: &Run,
        names: &[&'static str],
        upon: &[&'static str],
        task: Task,
        base: Option<Reading>,
    ) -> Result<Block, End> {
        self.blocks += 1;
        let before = match base {
            Some(r) => r,
            None => self.reading(upon, task),
        };
        let with = [upon, names].concat();
        self.pass_time(36);
        let first = self.reading(&with, task);
        let second = self.reading(&with, task);
        self.pass_time(12);
        Ok(Block {
            before,
            first,
            second,
            after: self.reading(upon, task),
            likeness: None,
            upon: upon.iter().map(|n| (*n).to_owned()).collect(),
        })
    }

    fn row(&mut self, _: &Run, _: &[&'static str]) -> Result<Reading, End> {
        unreachable!("only with --mixed")
    }
}

/// What came out of many runs, in percent.
#[derive(Debug, Default)]
struct Quota {
    /// Of the switches with a gain: on in the end.
    found: f64,
    /// Of all others: called faster, and on in the end by a gain of their own.
    wrong: f64,
    wrong_on: f64,
    /// Runs with at least one such switch on.
    runs: f64,
    minutes: f64,
}

/// `others`: percent gained by every switch that is not named.
fn quota(
    runs: u64,
    spread: Spread,
    gains: &[(&'static str, f64)],
    others: f64,
    repeat: bool,
) -> Quota {
    let list = chosen(1, false, false);
    let mut all = gains.to_vec();
    for s in &list {
        if !gains.iter().any(|g| g.0 == s.name) {
            all.push((s.name, others));
        }
    }
    let rest = (list.len() - gains.len()) as f64;
    let mut q = Quota::default();
    for i in 0..runs {
        let begun = Instant::now();
        let clock = std::rc::Rc::new(Cell::new(begun));
        let mut dice = Dice(0x9E37_79B9_7F4A_7C15 ^ (i + 1).wrapping_mul(0xD1B5_4A32_D192_ED03));
        for _ in 0..9 {
            dice.unit();
        }
        let deeper = if dice.unit() < 0.5 { 1.0 } else { -1.0 };
        let wandered = spread.wanders * dice.normal();
        let mut m = Machine {
            gains: all.clone(),
            spread,
            dice,
            clock: clock.clone(),
            begun,
            step: 0.0,
            wandered,
            looked: begun,
            deeper,
            blocks: 0,
        };
        let stop = AtomicBool::new(false);
        let now = || clock.get();
        let mut run = Run {
            prompts: Prompts {
                read: Vec::new(),
                write: Vec::new(),
                round: Vec::new(),
                users: Vec::new(),
                long: Vec::new(),
            },
            stop: &stop,
            deadline: begun + Duration::from_secs(36_000),
            dir: PathBuf::new(),
            key: Key::sample(),
            progress: Progress::default(),
            users: 1,
            allow_rounding: false,
            quick: false,
            repeat,
            longest: LONGEST,
            now: &now,
            power: &|| Key::sample().power,
        };
        assert!(run.switches(&mut m, &list).is_ok());
        let Ok((on, _)) = run.winners(&mut m) else {
            panic!("the run broke");
        };
        let verdicts = run.verdicts();
        let named = |n: &str| gains.iter().any(|g| g.0 == n);
        let wins = |n: &str| matches!(verdicts.get(n), Some(Verdict::Faster(_)));
        q.found += on.iter().filter(|n| named(n)).count() as f64;
        let faster = list.iter().filter(|s| !named(s.name) && wins(s.name));
        q.wrong += faster.count() as f64;
        let own = on.iter().filter(|n| !named(n) && wins(n)).count();
        q.wrong_on += own as f64;
        q.runs += f64::from(u8::from(own > 0));
        q.minutes += (clock.get() - begun).as_secs_f64() / 60.0;
    }
    let n = runs as f64;
    q.found *= 100.0 / n / gains.len().max(1) as f64;
    q.wrong *= 100.0 / n / rest;
    q.wrong_on *= 100.0 / n / rest;
    q.runs *= 100.0 / n;
    q.minutes /= n;
    q
}

const QUIET: Spread = Spread {
    each: 0.5,
    rows: 0.0,
    steps: 0.0,
    wanders: 0.0,
    cold: 0.0,
    beside: 0.0,
};

/// The kinds of spread that were seen, and larger ones of the same kind.
const SPREADS: [(&str, Spread); 11] = [
    ("each 0.5", QUIET),
    ("each 1", Spread { each: 1.0, ..QUIET }),
    ("each 2", Spread { each: 2.0, ..QUIET }),
    ("each 4", Spread { each: 4.0, ..QUIET }),
    (
        "other rows 11 %",
        Spread {
            rows: 0.11,
            ..QUIET
        },
    ),
    ("other rows 30 %", Spread { rows: 0.3, ..QUIET }),
    (
        "steps up to 4",
        Spread {
            steps: 4.0,
            ..QUIET
        },
    ),
    (
        "wanders 1.5",
        Spread {
            wanders: 1.5,
            ..QUIET
        },
    ),
    ("cold 4", Spread { cold: 4.0, ..QUIET }),
    (
        "beside 5 %",
        Spread {
            beside: 0.05,
            ..QUIET
        },
    ),
    (
        "all of it",
        Spread {
            each: 0.5,
            rows: 0.11,
            steps: 3.0,
            wanders: 1.0,
            cold: 3.0,
            beside: 0.03,
        },
    ),
];

/// Four of them, two for prompts and two for writing.
const FOUR: [&str; 4] = ["expert_lean", "even_rows", "join", "attn_uniform"];

/// The table for people: `cargo test ... table_of_spreads -- --ignored --nocapture`.
#[test]
#[ignore = "takes minutes; prints a table"]
fn table_of_spreads() {
    let runs = std::env::var("RUNS").ok().and_then(|r| r.parse().ok());
    let runs = runs.unwrap_or(200);
    let repeat = std::env::var_os("REPEAT").is_some();
    println!(
        "spread | others' effect | gain of four | found | wrong | wrong and on | runs with one | minutes"
    );
    for (name, spread) in SPREADS {
        for (gain, others) in [
            (0.0, 0.0),
            (0.0, -1.5),
            (1.5, 0.0),
            (2.0, 0.0),
            (3.0, 0.0),
            (5.0, 0.0),
        ] {
            let gains: Vec<_> = FOUR.iter().map(|n| (*n, gain)).collect();
            let gains = if gain > 0.0 { &gains[..] } else { &[] };
            let q = quota(runs, spread, gains, others, repeat);
            println!(
                "{name:16} | {others:+.1} | {gain:.1} | {:5.1} | {:5.2} | {:5.2} | {:5.1} | {:5.1}",
                q.found, q.wrong, q.wrong_on, q.runs, q.minutes
            );
        }
    }
}

/// What docs/tuning.md says of whole runs: a switch without effect wins in at most about one of
/// twenty cases with every kind of spread, one that costs something hardly ever, and with
/// `--repeat` both are rare. Gains of three percent are found also where the passes have other rows.
#[test]
fn chance_and_drift_rarely_win_in_whole_runs() {
    for (name, spread) in SPREADS {
        let none = quota(30, spread, &[], 0.0, false);
        assert!(none.wrong < 7.0, "{name}: {none:?}");
        let twice = quota(30, spread, &[], 0.0, true);
        assert!(twice.wrong < 2.0, "{name}: {twice:?}");
        let worse = quota(30, spread, &[], -1.5, false);
        assert!(worse.wrong_on < 2.5, "{name}: {worse:?}");
    }
    // Passes of other rows hide no gain.
    let rows = Spread { rows: 0.3, ..QUIET };
    let gains: Vec<_> = FOUR.iter().map(|n| (*n, 3.0)).collect();
    let q = quota(60, rows, &gains, 0.0, false);
    assert!(q.found > 95.0, "{q:?}");
}
