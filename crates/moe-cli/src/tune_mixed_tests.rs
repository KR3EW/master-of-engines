use std::cell::Cell;

use super::*;

/// A machine of numbers for whole calls of `--mixed`.
struct Numbers<'a> {
    gains: &'a [(&'static str, f64)],
    /// What these two do together, in percent.
    pair: Option<([&'static str; 2], f64)>,
    /// Every set with all of these has other tokens.
    wrong: &'a [&'static str],
    /// Ends the program.
    breaks: Option<&'static str>,
    /// Somebody stops it in this measurement.
    stops: Option<usize>,
    clock: &'a Cell<Instant>,
    done: Vec<String>,
}

/// Seconds of a measurement.
const TAKES: u64 = 60;

impl Numbers<'_> {
    fn reading(&self, on: &[&str], count: usize) -> Reading {
        let has = |n: &str| on.contains(&n);
        let own = self.gains.iter().filter(|g| has(g.0)).map(|g| g.1);
        let both = self.pair.filter(|(p, _)| p.iter().all(|n| has(n)));
        let gain = own.sum::<f64>() + both.map_or(0.0, |p| p.1);
        // Equal measurements differ by a tenth of a percent.
        let spread = |i: usize| ((count * 7 + i * 5) % 11) as f64 / 50.0 - 0.1;
        let mut r = Reading::default();
        for (i, m) in [rules::TOGETHER_EN, rules::TOGETHER_DE]
            .into_iter()
            .enumerate()
        {
            r.put(m, 100.0 + gain + spread(i));
        }
        r.rows.insert(8, (1000, 48.0));
        let other = !self.wrong.is_empty() && self.wrong.iter().all(|n| has(n));
        r.answers
            .insert("a".into(), if other { "u" } else { "t" }.into());
        r
    }

    /// A measurement of this set begins.
    fn begins(&mut self, on: &[&'static str]) -> Result<(), End> {
        if self.stops == Some(self.done.len()) {
            return Err(End::Asked);
        }
        self.done.push(on.join("+"));
        self.clock
            .set(self.clock.get() + Duration::from_secs(TAKES));
        match self.breaks.is_some_and(|b| on.contains(&b)) {
            true => Err(End::Broken("the device was lost".into())),
            false => Ok(()),
        }
    }
}

impl Measure for Numbers<'_> {
    fn block(
        &mut self,
        _: &Run,
        names: &[&'static str],
        upon: &[&'static str],
        _: Task,
        _: Option<Reading>,
    ) -> Result<Block, End> {
        self.begins(names)?;
        let with = [upon, names].concat();
        Ok(Block {
            before: self.reading(upon, 0),
            first: self.reading(&with, 1),
            second: self.reading(&with, 2),
            after: self.reading(upon, 3),
            likeness: None,
            upon: upon.iter().map(|n| (*n).to_owned()).collect(),
        })
    }

    fn row(&mut self, _: &Run, names: &[&'static str]) -> Result<Reading, End> {
        self.begins(names)?;
        Ok(self.reading(names, self.done.len()))
    }
}

/// Calls of `moe tune --mixed` one after the other, with the state on disk between them.
struct Calls {
    minutes: u64,
    gains: Vec<(&'static str, f64)>,
    pair: Option<([&'static str; 2], f64)>,
    wrong: Vec<&'static str>,
    breaks: Option<&'static str>,
    stops: Option<usize>,
    scratch: crate::kernels::Scratch,
    said: Vec<String>,
}

type On = Option<Vec<&'static str>>;

impl Calls {
    fn new(gains: &[(&'static str, f64)]) -> Calls {
        let name = format!("moe-tune-mixed-{:?}", std::thread::current().id());
        Calls {
            minutes: 600,
            gains: gains.to_vec(),
            pair: None,
            wrong: Vec::new(),
            breaks: None,
            stops: None,
            scratch: crate::kernels::Scratch::new(&name),
            said: Vec::new(),
        }
    }

    fn state(&self) -> Progress {
        Progress::open(&self.scratch.0, &Key::sample())
    }

    /// Changes the state on disk between two calls.
    fn change(&self, how: impl FnOnce(&mut Work)) {
        let mut state = self.state();
        how(state.users.entry(USERS).or_default());
        state.save(&self.scratch.0, &Key::sample()).unwrap();
    }

    fn mixed(&self) -> Mixed {
        self.state().users[&USERS].mixed.clone()
    }

    /// What was measured, and what is on in the end, if the call came to one.
    fn call(&mut self) -> (Vec<String>, On) {
        let clock = Cell::new(Instant::now());
        let now = || clock.get();
        let stop = AtomicBool::new(false);
        let mut progress = self.state();
        let work = progress.users.entry(USERS).or_default();
        self.said.extend(work.after_a_crash(false));
        let mut run = Run {
            prompts: Prompts {
                read: Vec::new(),
                write: Vec::new(),
                round: Vec::new(),
                users: Vec::new(),
                long: Vec::new(),
            },
            stop: &stop,
            deadline: clock.get() + Duration::from_secs(60 * self.minutes),
            dir: self.scratch.0.clone(),
            key: Key::sample(),
            progress,
            users: USERS,
            allow_rounding: false,
            quick: false,
            repeat: false,
            longest: LONGEST,
            now: &now,
            power: &|| Key::sample().power,
        };
        let mut m = Numbers {
            gains: &self.gains,
            pair: self.pair,
            wrong: &self.wrong,
            breaks: self.breaks,
            stops: self.stops,
            clock: &clock,
            done: Vec::new(),
        };
        let on = run.mixed(&mut m).ok().flatten();
        assert!(clock.get() <= run.deadline, "the time was used up");
        let on = on.map(|(names, block)| {
            let mut t = run.found(&names, block.as_ref(), (None, None));
            run.enter_mixed(&mut t);
            t.save(&run.dir).unwrap();
            names
        });
        assert!(self.state() == run.progress, "not as written");
        (m.done, on)
    }

    fn verdict(&self, name: &str) -> String {
        let t = Tuned::find(&self.scratch.0, &Key::sample()).unwrap();
        let verdict = &t.users[&USERS].measured[name]["verdict"];
        verdict.as_str().unwrap().to_owned()
    }
}

fn sorted(on: On) -> Vec<&'static str> {
    let mut on = on.expect("the call came to an end");
    on.sort_unstable();
    on
}

/// Gains too small for a single measurement of each switch, and a loss.
const SMALL_GAINS: [(&str, f64); 4] = [
    ("attn_fetch_users", 0.5),
    ("expert_start", 0.8),
    ("mtp_context", 0.6),
    ("small_ones_users", -0.8),
];
const THEIR_NAMES: [&str; 3] = ["attn_fetch_users", "expert_start", "mtp_context"];
/// The reading without any switch, the rows and the winners as one set.
const ALL: usize = 1 + 24 + 1;

/// Each switch is on in half of the rows, every two of them together in a quarter, none beside
/// one that excludes it, and all of them give the same tokens by their definition.
#[test]
fn every_row_can_be_measured_and_the_rows_are_balanced() {
    let line = backend_args(USERS, None).unwrap();
    let rows: Vec<Vec<&str>> = (0..ROWS.len()).map(on).collect();
    assert!(on(NOTHING).is_empty());
    let count = |names: &[&str]| {
        let all = |r: &&Vec<&str>| names.iter().all(|n| r.contains(n));
        rows.iter().filter(all).count()
    };
    let list = chosen(USERS, false, false);
    for (i, a) in NAMES.iter().enumerate() {
        let s = list.iter().find(|s| s.name == *a).unwrap();
        assert!(!s.rounds, "{a}");
        assert_eq!(count(&[a]), 12, "{a}");
        for b in &NAMES[i + 1..] {
            assert_eq!(count(&[a, b]), 6, "{a}, {b}");
            assert!(!rules::exclude_each_other(a, b), "{a}, {b}");
        }
    }
    for r in &rows {
        assert!(!r.is_empty() && r.len() < NAMES.len());
        let args = with(&line, &line, r).unwrap();
        assert!(model::vulkan_options(&args, CONTEXT).is_ok(), "{r:?}");
    }
    assert_eq!(widest(USERS).unwrap().len(), 6);
    assert_eq!(widest(1), None);
}

#[test]
fn small_gains_are_found_and_a_loss_is_not_on() {
    let mut calls = Calls::new(&SMALL_GAINS);
    let (done, on) = calls.call();
    assert_eq!(done.len(), ALL);
    assert_eq!(sorted(on), THEIR_NAMES);
    let said = calls.verdict("expert_start");
    assert!(said.starts_with("faster by 0."), "{said}");
    let said = calls.verdict("small_ones_users");
    assert!(said.starts_with("no clear gain"), "{said}");
    // Nothing is measured again.
    let (done, on) = calls.call();
    assert_eq!((done.len(), sorted(on)), (0, THEIR_NAMES.to_vec()));
}

/// Two switches that shorten the same time gain less together. That is no loss of a third.
#[test]
fn what_two_do_together_is_no_gain_of_a_third() {
    let gains = [("eight_rows_quad8", 1.5), ("gdp_waves_users", 1.5)];
    let mut calls = Calls::new(&gains);
    calls.pair = Some((["eight_rows_quad8", "gdp_waves_users"], -1.0));
    assert_eq!(
        sorted(calls.call().1),
        ["eight_rows_quad8", "gdp_waves_users"]
    );
}

#[test]
fn a_stop_costs_one_row() {
    let mut calls = Calls::new(&SMALL_GAINS);
    calls.stops = Some(7);
    let (first, on) = calls.call();
    assert_eq!((first.len(), on), (7, None));
    let kept = calls.mixed();
    assert_eq!((kept.rows.len(), kept.held.len()), (7, 0));
    assert_eq!(kept.trying, None);
    calls.stops = None;
    let (rest, on) = calls.call();
    assert_eq!(first.len() + rest.len(), ALL);
    // The set at the end may be one of the rows.
    let rows = &rest[..rest.len() - 1];
    assert!(rows.iter().all(|r| !first.contains(r)), "{rows:?}");
    assert_eq!(sorted(on), THEIR_NAMES);
}

/// A call ends in time, and the next ones go on without measuring anything twice.
#[test]
fn short_calls_come_to_an_end() {
    let mut calls = Calls::new(&SMALL_GAINS);
    calls.minutes = 9;
    let mut all = 0;
    for i in 0..20 {
        let (done, on) = calls.call();
        assert!(done.len() <= 9 && !done.is_empty(), "call {i}: {done:?}");
        all += done.len();
        if on.is_some() {
            assert_eq!(sorted(on), THEIR_NAMES);
            break;
        }
        // No file before the set was measured.
        assert!(Tuned::find(&calls.scratch.0, &Key::sample()).is_err());
    }
    assert_eq!(all, ALL);
}

/// Whatever ends the program is on in one row only.
#[test]
fn a_switch_that_ends_the_program_stays_off() {
    let gains = [("expert_start", 1.0), ("attn_fetch_users", 1.0)];
    let mut calls = Calls::new(&gains);
    calls.breaks = Some("gdp_waves_users");
    let mut crashed = 0;
    let mut end = None;
    for _ in 0..5 {
        let (done, on) = calls.call();
        crashed += done.iter().filter(|d| d.contains("gdp_waves")).count();
        end = on;
        if end.is_some() {
            break;
        }
    }
    assert_eq!(crashed, 1);
    let said = calls.said.join(" ");
    assert!(said.contains("no row to come has"), "{said}");
    // The other one was on in that row for the first time as well.
    let held: Vec<String> = calls.mixed().held.into_keys().collect();
    assert_eq!(held, ["final_stretch_users", "gdp_waves_users"]);
    assert_eq!(sorted(end), ["attn_fetch_users", "expert_start"]);
    let said = calls.verdict("gdp_waves_users");
    assert!(said.contains("the program ended"), "{said}");

    // One that a call without --mixed has locked is in no row.
    let mut calls = Calls::new(&gains);
    calls.change(|w| {
        w.left_out.insert("mtp_context".into(), "why".into());
    });
    let (done, on) = calls.call();
    assert!(done.iter().all(|d| !d.contains("mtp_context")), "{done:?}");
    assert_eq!(sorted(on), ["attn_fetch_users", "expert_start"]);
}

/// After a signal it was somebody else who ended it, but only once.
#[test]
fn a_signal_locks_nothing_the_first_time() {
    let names = vec!["expert_start".to_owned()];
    let mut work = Work::default();
    for held in [0, 1] {
        work.mixed.trying = Some((3, names.clone()));
        assert!(work.after_a_crash(true).is_some());
        assert_eq!((work.mixed.held.len(), work.mixed.rows.len()), (held, held));
    }
}

#[test]
fn a_set_with_other_tokens_ends_only_that_set() {
    // Two switches that are wrong only together: their six rows do not count.
    let gains = [("expert_start", 1.0), ("mtp_context", 1.0)];
    let mut calls = Calls::new(&gains);
    calls.wrong = vec!["attn_fetch_users", "attn_uniform_users"];
    let (done, on) = calls.call();
    assert_eq!(done.len(), ALL);
    assert_eq!(sorted(on), ["expert_start", "mtp_context"]);
    let mixed = calls.mixed();
    let wrong = mixed.rows.values().filter(|r| r.wrong.is_some());
    assert!(
        wrong
            .clone()
            .all(|r| r.names.contains(&"attn_fetch_users".to_owned()))
    );
    assert_eq!((wrong.count(), mixed.held.len()), (6, 0));

    // One that is wrong by itself is found out, and the others go on without it.
    let mut calls = Calls::new(&[("expert_start", 1.0), ("gdp_waves_users", 3.0)]);
    calls.wrong = vec!["gdp_waves_users"];
    let (done, on) = calls.call();
    assert_eq!(sorted(on), ["expert_start"]);
    let with = done.iter().filter(|d| d.contains("gdp_waves")).count();
    assert_eq!(with, LEAST_WRONG, "{done:?}");
    let said = calls.verdict("gdp_waves_users");
    assert!(said.starts_with("LOCKED"), "{said}");
}

/// Winners that slow each other down as one set stay off, and are not tried until they win.
#[test]
fn winners_that_are_not_faster_as_one_set_stay_off() {
    let mut calls = Calls::new(&[("expert_start", 1.0), ("mtp_context", 1.0)]);
    assert_eq!(sorted(calls.call().1), ["expert_start", "mtp_context"]);
    // The same rows, and a set that loses.
    calls.change(|w| w.mixed.check = None);
    calls.pair = Some((["expert_start", "mtp_context"], -5.0));
    let (done, on) = calls.call();
    assert_eq!((done.len(), on), (1, Some(Vec::new())));
    let said = calls.verdict("expert_start");
    assert!(said.contains("off: as one set"), "{said}");
    let (done, on) = calls.call();
    assert_eq!((done.len(), on), (0, Some(Vec::new())));

    // One that has other tokens as a whole.
    calls.change(|w| w.mixed.refused = None);
    calls.pair = None;
    calls.wrong = vec!["expert_start", "mtp_context"];
    assert_eq!(calls.call().1, Some(Vec::new()));
}

/// What a call without `--mixed` found and no row has stays on, and is on when the set is
/// measured.
#[test]
fn winners_that_no_row_has_stay() {
    let mut calls = Calls::new(&[("expert_start", 2.0)]);
    let mut reading = Reading::default();
    reading.put(rules::LAST_FIRST, 1000.0);
    reading.answers.insert("a".into(), "t".into());
    reading.rows.insert(8, (1000, 48.0));
    let mut with = reading.clone();
    with.put(rules::LAST_FIRST, 800.0);
    let block = Block {
        before: reading.clone(),
        first: with.clone(),
        second: with,
        after: reading,
        likeness: None,
        upon: Vec::new(),
    };
    calls.change(|w| {
        w.blocks.insert("join_prompts".into(), block);
    });
    let (done, on) = calls.call();
    assert_eq!(sorted(on), ["expert_start", "join_prompts"]);
    assert_eq!(done.last().unwrap(), "expert_start");
    let (_, check) = calls.mixed().check.unwrap();
    assert_eq!(check.upon, ["join_prompts"]);
}

#[test]
fn it_goes_only_with_what_it_can_do() {
    use clap::Parser as _;
    #[derive(clap::Parser)]
    struct Line {
        #[command(flatten)]
        args: Args,
    }
    let of = |more: &[&str]| {
        let line = ["tune", "--model", "/nonexistent/model", "--mixed"];
        Line::try_parse_from(line.iter().chain(more))
    };
    for other in [
        "--long",
        "--repeat",
        "--quick",
        "--sampling",
        "--allow-rounding",
    ] {
        assert!(of(&["--users", "8", other]).is_err(), "{other}");
    }
    for users in ["1", "2", "4"] {
        let args = of(&["--users", users]).ok().unwrap().args;
        let said = run(&args).unwrap_err();
        assert!(said.contains("only with --users 8"), "{said}");
    }
    assert!(of(&["--users", "8", "--fresh", "--minutes", "30"]).is_ok());
}
