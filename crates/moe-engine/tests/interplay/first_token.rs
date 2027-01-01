//! `EngineConfig::first_token_first`: when the first token of an answer comes while other prompts
//! wait to be read. The backend says what it computes in its order, on the clock of a stage: no
//! test looks at how fast this machine is.

use std::sync::atomic::Ordering::Relaxed;
use std::sync::mpsc::TryRecvError;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use super::model::{Did, INST, Machine, Model, PAGE, Size, cold};
use super::{Dir, UnderWay, exact, text};
use moe_engine::shelf::{Keep, ShelfConfig};
use moe_engine::stage::{Rounds, Stage};
use moe_engine::{
    DiskOptions, Engine, EngineConfig, Event, Generation, HOLD_ALL, PassRule, Policy, Priority,
    Request, SamplerParams,
};

const PAUSE: Duration = Duration::from_millis(200);
/// Longer than a writing pass of the model with four rows.
const PASS: Duration = Duration::from_millis(12);

pub(super) type Log = Vec<(Duration, Did)>;
pub(super) type Shared<T> = Arc<Mutex<T>>;

pub(super) struct User {
    pub(super) request: Request,
    pub(super) got: Vec<u32>,
    pub(super) cached: Option<u32>,
    /// The same as its end says it, which may be another time it was let in.
    pub(super) cached_at_end: Option<u32>,
    pub(super) first: Option<Duration>,
    pub(super) ended: bool,
    /// What the engine says it was.
    pub(super) seed: Option<u64>,
}

/// An engine whose rounds the test counts, and what its backend did.
pub(super) struct Table {
    // Goes before the engine does.
    rounds: Rounds,
    pub(super) engine: Engine,
    pub(super) machine: Arc<Machine>,
    log: Shared<Log>,
    pub(super) answers: Shared<Vec<Generation>>,
    /// Stops the answer of the second one when this happens.
    leaves: Shared<Option<(Did, usize)>>,
    /// Another program takes so many tokens of the memory when this happens.
    pub(super) squeeze: Shared<Option<(Did, u64)>>,
    pub(super) stage: Arc<Stage>,
    pub(super) users: Vec<User>,
}

pub(super) fn config(on: bool) -> EngineConfig {
    EngineConfig {
        draft: Policy::Off,
        prefill_chunk: 128,
        context_length: 49_152,
        max_active: 8,
        max_held: HOLD_ALL,
        max_rows_per_pass: 8,
        serial_prompts: true,
        conversations_per_pass: 4,
        exact_reuse: Some(exact()),
        read_pause: PAUSE,
        read_pause_long: PAUSE / 2,
        settle_after: Duration::from_secs(1000),
        first_token_first: on,
        ..EngineConfig::default()
    }
}

/// The prompt of a user: they have nothing in common, and the first token is the name.
pub(super) fn prompt(name: u32, len: usize) -> Vec<u32> {
    let mut p = text(name.into(), len);
    p[0] = name;
    p
}

pub(super) fn ask(name: u32, len: usize, max: u32) -> Request {
    Request {
        seed: Some(5),
        sampler: SamplerParams::greedy(),
        ..Request::new(prompt(name, len), max)
    }
}

impl Table {
    pub(super) fn new(config: EngineConfig, room: u64) -> Table {
        let stage = Arc::new(Stage::default());
        let machine = Arc::new(Machine::default());
        let log: Shared<Log> = Arc::default();
        let answers: Shared<Vec<Generation>> = Arc::default();
        let leaves: Shared<Option<(Did, usize)>> = Arc::default();
        let (clock, to) = (stage.clone(), log.clone());
        let (who, when) = (answers.clone(), leaves.clone());
        let squeeze: Shared<Option<(Did, u64)>> = Arc::default();
        let (takes, memory) = (squeeze.clone(), Arc::downgrade(&machine));
        *machine.watch.lock().unwrap() = Some(Box::new(move |did| {
            if let Some((_, i)) = when.lock().unwrap().take_if(|l| l.0 == did) {
                who.lock().unwrap()[i].cancel();
            }
            if let Some((_, tokens)) = takes.lock().unwrap().take_if(|t| t.0 == did) {
                memory.upgrade().unwrap().taken.store(tokens, Relaxed);
            }
            to.lock().unwrap().push((clock.time(), did));
        }));
        let size = Size {
            room,
            reserve: 0,
            token_us: 100,
        };
        let model = Model::new(size, machine.clone(), stage.clone());
        let rounds = stage.rounds();
        let engine = Engine::start_on_stage(model, config, stage.clone()).unwrap();
        Table {
            rounds,
            engine,
            machine,
            log,
            answers,
            leaves,
            squeeze,
            stage,
            users: Vec::new(),
        }
    }

    pub(super) fn ask(&mut self, request: Request) {
        let answer = self.engine.generate(request.clone()).unwrap();
        self.answers.lock().unwrap().push(answer);
        self.users.push(User {
            request,
            got: Vec::new(),
            cached: None,
            cached_at_end: None,
            first: None,
            ended: false,
            seed: None,
        });
    }

    pub(super) fn round(&mut self) {
        self.rounds.go(Duration::from_micros(10));
        let now = self
            .log
            .lock()
            .unwrap()
            .last()
            .map_or(Duration::ZERO, |l| l.0);
        for (answer, user) in self.answers.lock().unwrap().iter().zip(&mut self.users) {
            loop {
                let event = match answer.try_recv() {
                    Ok(event) => event,
                    Err(TryRecvError::Empty) => break,
                    // One that left while it waited hears no more.
                    Err(TryRecvError::Disconnected) => {
                        user.ended = true;
                        break;
                    }
                };
                match event {
                    Event::Token { id, .. } => {
                        user.first.get_or_insert(now);
                        user.got.push(id);
                    }
                    Event::Prompt { cached, .. } => _ = user.cached.get_or_insert(cached),
                    Event::End(end) => {
                        (user.ended, user.seed) = (true, Some(end.seed));
                        user.cached_at_end = Some(end.cached_tokens);
                    }
                }
            }
        }
    }

    pub(super) fn until(&mut self, what: &str, done: impl Fn(&Table) -> bool) {
        for _ in 0..100_000 {
            if done(self) {
                return;
            }
            self.round();
        }
        panic!("never: {what}");
    }

    /// Plays to the end; every answer has the tokens it has without an engine.
    pub(super) fn play(&mut self) {
        self.until("all answers end", |t| t.users.iter().all(|u| u.ended));
        for (i, u) in self.users.iter().enumerate() {
            assert_eq!(u.got, cold(&u.request.prompt, u.got.len()), "user {i}");
        }
    }

    pub(super) fn log(&self) -> Log {
        self.log.lock().unwrap().clone()
    }

    pub(super) fn did(&self) -> Vec<Did> {
        self.log().into_iter().map(|l| l.1).collect()
    }
}

/// Whoever is read first while nobody writes has the first token before anything else is read;
/// the next one waits for that one pass and no longer.
#[test]
fn the_first_answer_does_not_wait_for_the_next_prompt() {
    let play = |on| {
        let mut t = Table::new(config(on), 1 << 20);
        t.ask(ask(10, 500, 40));
        t.ask(ask(11, 1500, 40));
        t.play();
        let did = t.did();
        let read = did.iter().position(|d| *d == Did::Read(10, true)).unwrap();
        let first = [0, 1].map(|i| t.users[i].first.unwrap());
        (did[read + 1].clone(), first)
    };
    let (next, before) = play(false);
    assert_eq!(next, Did::Read(11, false), "switched off it is as it was");
    let (next, after) = play(true);
    assert_eq!(next, Did::Pass(vec![10]));
    assert!(before[0] - after[0] > PAUSE / 2, "{before:?} {after:?}");
    assert!(after[1] <= before[1] + PASS, "{before:?} {after:?}");
}

/// While somebody writes nothing changes, to the nanosecond: the pause belongs to them.
#[test]
fn a_running_answer_is_not_interrupted() {
    let play = |on| {
        let mut t = Table::new(config(on), 1 << 20);
        t.ask(ask(9, 300, 400));
        t.until("it writes", |t| t.users[0].got.len() > 3);
        for name in 10..14 {
            t.ask(ask(name, 200 * (name as usize - 8), 40));
        }
        t.play();
        t.log()
    };
    let log = play(true);
    assert_eq!(log, play(false));
    let between = |w: &[(Duration, Did)]| {
        matches!(w[0].1, Did::Read(_, true)) && matches!(w[1].1, Did::Read(_, false))
    };
    assert!(log.windows(2).any(between), "two are read in one pause");
}

/// One pass at the beginning, not one for each of them: the last one waits no longer for it.
#[test]
fn many_short_prompts_are_not_held_up() {
    let play = |on| {
        let mut t = Table::new(config(on), 1 << 20);
        (10..18).for_each(|name| t.ask(ask(name, 100, 60)));
        t.play();
        let did = t.did();
        let read = did
            .iter()
            .rposition(|d| matches!(d, Did::Read(..)))
            .unwrap();
        let passes = did[..read].iter().filter(|d| matches!(d, Did::Pass(_)));
        (passes.count(), t.users[7].first.unwrap())
    };
    let (before, after) = (play(false), play(true));
    assert_eq!(after.0, before.0 + 1);
    assert!(after.1 <= before.1 + PASS, "{before:?} {after:?}");
}

/// Somebody waits for the second one ([`Priority::Asked`]): it is not held up for the first. The
/// other way round, without the switch, or once it has left, the first one goes first.
#[test]
fn a_request_with_priority_is_read_first() {
    let play = |on, priority, urgent: [bool; 2], leaves| {
        let priority = EngineConfig {
            priority,
            ..config(on)
        };
        let mut t = Table::new(priority, 1 << 20);
        for (name, urgent) in [10, 11].into_iter().zip(urgent) {
            t.ask(Request {
                urgent,
                ..ask(name, 700, 40)
            });
            // The first one is being read when the other one comes.
            t.until("it is read", |t| t.did().contains(&Did::Read(10, false)));
        }
        if leaves {
            *t.leaves.lock().unwrap() = Some((Did::Read(10, true), 1));
        }
        t.play();
        let did = t.did();
        let read = did.iter().position(|d| *d == Did::Read(10, true)).unwrap();
        (did[read + 1] == Did::Pass(vec![10]), t.log())
    };
    let second = [false, true];
    let (first, log) = play(true, Priority::Asked, second, false);
    assert!(!first);
    assert_eq!(log, play(false, Priority::Asked, second, false).1);
    assert!(play(true, Priority::Asked, [true, false], false).0);
    assert!(play(true, Priority::Asked, [true, true], false).0);
    assert!(play(true, Priority::Off, second, false).0);
    assert!(play(true, Priority::Asked, second, true).0);
}

/// The same for one that waits for a place: while it does, the first token takes its turn; once it
/// has left, nobody waits for it.
#[test]
fn a_request_with_priority_that_left_the_queue_does_not_count() {
    let play = |leaves| {
        let full = EngineConfig {
            priority: Priority::Asked,
            max_active: 2,
            // Both places are taken before anything is read.
            exact_reuse: None,
            ..config(true)
        };
        let mut t = Table::new(full, 1 << 20);
        (10..12).for_each(|name| t.ask(ask(name, 700, 40)));
        t.until("it is read", |t| !t.did().is_empty());
        t.ask(Request {
            urgent: true,
            ..ask(12, 700, 40)
        });
        if leaves {
            *t.leaves.lock().unwrap() = Some((Did::Read(10, true), 2));
        }
        t.play();
        let did = t.did();
        let read = did.iter().position(|d| *d == Did::Read(10, true)).unwrap();
        did[read + 1].clone()
    };
    assert_eq!(play(false), Did::Read(11, false));
    assert_eq!(play(true), Did::Pass(vec![10]));
}

/// The first one leaves in the moment its prompt is read: no pass is made for it, and the next
/// one is the first then.
#[test]
fn an_answer_nobody_waits_for_does_not_count() {
    let mut t = Table::new(config(true), 1 << 20);
    (10..13).for_each(|name| t.ask(ask(name, 500, 40)));
    *t.leaves.lock().unwrap() = Some((Did::Read(10, true), 0));
    t.play();
    assert!(t.users[0].got.is_empty());
    let did = t.did();
    let after = |name| {
        let read = did.iter().position(|d| *d == Did::Read(name, true));
        did[read.unwrap() + 1].clone()
    };
    assert_eq!(after(10), Did::Read(11, false));
    assert_eq!(after(11), Did::Pass(vec![11]));
}

/// Prompts that wait together are still read together, and all of them have their first token
/// before the next ones are read, also if a pass does not hold them all.
#[test]
fn prompts_are_still_read_together() {
    let play = |on, alone: bool, each| {
        let joined = EngineConfig {
            join_prompts: 4,
            // The model reads only whole chunks together.
            prefill_chunk: 512,
            conversations_per_pass: each,
            ..config(on)
        };
        let mut t = Table::new(joined, 1 << 20);
        if alone {
            t.ask(ask(9, 700, 40));
            t.until("it is read", |t| !t.did().is_empty());
        }
        (10..16).for_each(|name| t.ask(ask(name, 200, 40)));
        t.play();
        t.did()
    };
    let groups = |did: &[Did]| -> Vec<Vec<u32>> {
        let whole = |d: &Did| match d {
            Did::Together(who, true) => Some(who.clone()),
            _ => None,
        };
        did.iter().filter_map(whole).collect()
    };
    // One is read alone, the others come meanwhile.
    let did = play(true, true, 4);
    let read = did.iter().position(|d| *d == Did::Read(9, true)).unwrap();
    assert_eq!(did[read + 1], Did::Pass(vec![9]));
    assert_eq!(groups(&did), [vec![10, 11, 12, 13], vec![14, 15]]);
    assert_eq!(groups(&did), groups(&play(false, true, 4)));
    // All come at once.
    for each in [4, 2] {
        let did = play(true, false, each);
        assert_eq!(groups(&did), groups(&play(false, false, each)));
        let read = did.iter().position(|d| matches!(d, Did::Together(_, true)));
        let passes = did[read.unwrap() + 1..].iter().map_while(|d| match d {
            Did::Pass(who) => Some(who.clone()),
            _ => None,
        });
        let mut first: Vec<u32> = passes.flatten().collect();
        first.sort_unstable();
        assert_eq!(first, [10, 11, 12, 13], "{each} in a pass");
    }
}

/// An answer that was set back for memory and is read again goes on, it does not begin.
#[test]
fn an_answer_that_is_read_again_does_not_count() {
    let play = |on| {
        let mut t = Table::new(config(on), 3000);
        t.ask(ask(10, 300, 100));
        t.ask(ask(11, 300, 100));
        t.until("both write", |t| t.users[1].got.len() > 3);
        // Another program takes nearly all that is left, until one of the two gives way.
        t.machine.taken.store(3000 - 640, Relaxed);
        t.until("one is set back", |t| t.engine.stats().room_restarts > 0);
        t.machine.taken.store(0, Relaxed);
        t.ask(ask(12, 200, 20));
        t.play();
        t.log()
    };
    let log = play(true);
    let again = log.iter().rposition(|l| l.1 == Did::Read(11, true));
    assert_eq!(log[again.unwrap() + 1].1, Did::Read(12, false));
    // Only the pass at the very beginning is another one.
    let did = |log: Log| -> Vec<Did> { log.into_iter().map(|l| l.1).collect() };
    let after = |log: Log| {
        let did = did(log);
        let at = did.iter().rposition(|d| *d == Did::Read(11, true)).unwrap();
        did[at..].to_vec()
    };
    assert_eq!(after(log), after(play(false)));
}

/// The pass that comes early is no place for a long chain, which would hold up the next prompt.
/// Without another prompt nothing changes.
#[test]
fn no_long_chain_while_a_prompt_waits() {
    let play = |on, users: u32| {
        let mut c = config(on);
        c.copy.blocks = 32;
        let mut t = Table::new(c, 1 << 20);
        (10..10 + users).for_each(|name| t.ask(ask(name, 500, 40)));
        t.play();
        t.did()
    };
    let did = play(true, 2);
    let read = did.iter().position(|d| *d == Did::Read(11, true)).unwrap();
    assert!(!did[..read].contains(&Did::Chain));
    assert_eq!(play(true, 1), play(false, 1));
    assert!(play(true, 1).contains(&Did::Chain));
}

/// Whatever is drafted, however the passes are shared and whoever leaves: every answer has the
/// tokens of a cold read, and the next turn of everybody finds as much of its conversation.
#[test]
fn answers_and_conversations_stay_the_same() {
    let play = |on, users: u32, policy, pass_rule, join_prompts| {
        let c = EngineConfig {
            draft: policy,
            pass_rule,
            join_prompts,
            prefill_chunk: 512,
            ..config(on)
        };
        let mut t = Table::new(c, 1 << 20);
        let max = |i: u32| [90, 1, 40, 0, 200, 7, 60, 25][i as usize];
        for i in 0..users {
            t.ask(ask(10 + i, 40 + 170 * i as usize, max(i)));
        }
        *t.leaves.lock().unwrap() = Some((Did::Pass(vec![10, 11]), 0));
        t.play();
        for i in 0..users as usize {
            let u = &t.users[i];
            let mut next = u.request.prompt.clone();
            next.extend(&u.got);
            next.push(INST);
            next.extend(text(99 + i as u64, 60));
            t.ask(Request {
                seed: Some(5),
                sampler: SamplerParams::greedy(),
                ..Request::new(next, 50)
            });
        }
        t.play();
        let stats = t.engine.stats();
        assert_eq!(stats.failed, 0);
        let cached: Vec<_> = t.users[users as usize..].iter().map(|u| u.cached).collect();
        let whole = |u: &User| u.got.len() as u32 == u.request.max_tokens;
        assert!(t.users[1..].iter().all(whole));
        (cached, stats.first_token_passes)
    };
    let mut early = 0;
    for users in [2, 4, 8] {
        for policy in [Policy::Off, Policy::FixedDepth(1), Policy::OneOrTwo] {
            for rule in [PassRule::Count, PassRule::Limits, PassRule::Cost] {
                for join in [1, 4] {
                    let (before, none) = play(false, users, policy, rule, join);
                    let (after, some) = play(true, users, policy, rule, join);
                    assert_eq!(after, before, "{users} {policy:?} {rule:?} {join}");
                    assert!(before.iter().all(|c| *c >= Some(32)), "{before:?}");
                    assert_eq!(none, 0);
                    early += some;
                }
            }
        }
    }
    assert!(early >= 54, "{early} passes came early");
}

/// What comes right after the last step of this prompt.
fn after(did: &[Did], name: u32) -> &[Did] {
    let read = did.iter().position(|d| *d == Did::Read(name, true));
    &did[read.unwrap() + 1..]
}

/// There is no memory for the pass until the disk has written another conversation. A pass that
/// does not take place is not counted, and the one that comes much later is one like any other:
/// it may take a long chain.
#[test]
fn a_pass_that_waits_for_the_disk_does_not_count() {
    const ROOM: u64 = 8000;
    let name = format!("moe-first-token-{}", std::process::id());
    let dir = Dir(std::env::temp_dir().join(name));
    let mut c = config(true);
    c.copy.blocks = 32;
    // Too long to be read together, but both have their places when the first one is read.
    c.join_prompts = 2;
    c.disk = Some(DiskOptions {
        shelf: ShelfConfig {
            dir: dir.0.clone(),
            keep: Keep::Run,
            max_bytes: 1 << 30,
            max_bytes_per_day: 1 << 40,
            keep_free: 0,
            page: PAGE,
            origin: "test".into(),
        },
        // Nobody asks the disk for the shorter ones.
        min_tokens: 550,
        rest: Duration::from_secs(1000),
        under_way: UnderWay {
            back: 16 << 10,
            away: 4 << 10,
        },
    });
    let mut t = Table::new(c, ROOM);
    t.ask(ask(9, 600, 5));
    t.play();
    // What lies idle now is written when its memory is needed, and that takes a while.
    t.stage.let_disk(0);
    *t.squeeze.lock().unwrap() = Some((Did::Read(10, true), ROOM));
    t.ask(ask(10, 500, 40));
    t.ask(ask(11, 500, 40));
    t.until("it is read", |t| t.did().contains(&Did::Read(10, true)));
    (0..20).for_each(|_| t.round());
    assert_eq!(after(&t.did(), 10), [], "nothing can be computed");
    assert_eq!(t.engine.stats().first_token_passes, 0);
    t.machine.taken.store(0, Relaxed);
    t.stage.let_disk(u64::MAX);
    t.play();
    let did = t.did();
    // The other one gave its memory back meanwhile and begins when this one has ended.
    assert_eq!(after(&did, 10)[..2], [Did::Chain, Did::Pass(vec![10])]);
    assert!(t.users[1..].iter().all(|u| u.got.len() == 40));
    assert_eq!(t.engine.stats().first_token_passes, 0);
}

/// A request in the background, and how long it is silent at most beside the others.
const SILENT: Duration = Duration::from_millis(50);

fn beside_the_background(names: std::ops::Range<u32>, len: usize, max: u32) -> Table {
    let mut t = Table::new(
        EngineConfig {
            background: true,
            background_pass_after: SILENT,
            ..config(true)
        },
        1 << 20,
    );
    t.ask(Request {
        background: true,
        ..ask(9, 300, 400)
    });
    t.until("it writes", |t| t.users[0].got.len() > 3);
    names.for_each(|name| t.ask(ask(name, len, max)));
    t.play();
    t
}

/// The pass of the background is due at the moment the first prompt is read: both have theirs
/// before the next prompt, the one somebody waits for first.
#[test]
fn a_pass_of_the_background_does_not_take_its_place() {
    let t = beside_the_background(10..12, 500, 40);
    let next = [
        Did::Pass(vec![10]),
        Did::Pass(vec![9]),
        Did::Read(11, false),
    ];
    assert_eq!(after(&t.did(), 10)[..3], next);
    assert_eq!(t.engine.stats().first_token_passes, 1);
}

/// Answers of one token to prompts of one step: writing begins anew in every round. Each has its
/// pass at once, and still the background is not silent for longer than it may be.
#[test]
fn the_background_goes_on_beside_many_first_tokens() {
    let names = 10..26;
    let t = beside_the_background(names.clone(), 100, 1);
    let did = t.did();
    // Nothing waits behind the last one.
    for name in names.start..names.end - 1 {
        assert_eq!(after(&did, name)[0], Did::Pass(vec![name]));
    }
    assert_eq!(t.engine.stats().first_token_passes, 15);
    let log = t.log();
    let end = log.iter().rposition(|l| matches!(l.1, Did::Read(..)));
    let passes = log[..=end.unwrap()].iter();
    let own: Vec<Duration> = passes
        .filter(|l| l.1 == Did::Pass(vec![9]))
        .map(|l| l.0)
        .collect();
    let longest = own.windows(2).map(|w| w[1] - w[0]).max().unwrap();
    // It is looked at in every round: a step of reading and the pass of the other one.
    assert!(longest <= SILENT + PASS * 3, "{longest:?}");
    assert!(own.len() >= 4 + 4, "{} passes", own.len());
}

/// The price of it for many answers of one token: a pass for each instead of one for several, so
/// the last one waits longer. By less than a pass for each that was before it.
#[test]
fn many_answers_of_one_token_have_a_pass_each() {
    let play = |on| {
        let mut t = Table::new(config(on), 1 << 20);
        (10..26).for_each(|name| t.ask(ask(name, 100, 1)));
        t.play();
        let did = t.did();
        let passes = did.iter().filter(|d| matches!(d, Did::Pass(_))).count();
        (passes, t.users[15].first.unwrap())
    };
    let (before, after) = (play(false), play(true));
    assert_eq!(after.0, 16);
    assert!(before.0 <= 4, "{before:?}");
    assert!(after.1 > before.1 && after.1 < before.1 + PASS * 16);
}

/// One step of reading is longer than the pause, or there is none: the first token still comes
/// before the pass of the background that is due, and before the next prompt.
#[test]
fn a_pause_that_is_over_does_not_cost_the_first_token_its_place() {
    let ms = Duration::from_millis;
    for (pause, long_pause, len) in [
        (ms(0), ms(0), 100),
        (ms(0), ms(0), 500),
        (ms(5), ms(5), 500),
        // Only the pause for long prompts is over.
        (PAUSE, ms(0), 2100),
        (PAUSE, ms(5), 2100),
    ] {
        let play = |on| {
            let mut t = Table::new(
                EngineConfig {
                    background: true,
                    // Due after every step.
                    background_pass_after: ms(1),
                    read_pause: pause,
                    read_pause_long: long_pause,
                    ..config(on)
                },
                1 << 20,
            );
            t.ask(Request {
                background: true,
                ..ask(9, 300, 400)
            });
            t.until("it writes", |t| t.users[0].got.len() > 3);
            (10..12).for_each(|name| t.ask(ask(name, len, 40)));
            t.play();
            let next = after(&t.did(), 10)[..3].to_vec();
            (next, t.engine.stats().first_token_passes)
        };
        let what = format!("{pause:?} {long_pause:?} {len}");
        let read = Did::Read(11, len == 100);
        let (own, background) = (Did::Pass(vec![10]), Did::Pass(vec![9]));
        let (next, early) = play(false);
        assert_eq!(next[..2], [background.clone(), read.clone()], "{what}");
        assert_eq!(early, 0);
        let (next, early) = play(true);
        assert_eq!(next, [own, background, read], "{what}");
        assert_eq!(early, 1, "{what}");
    }
}

/// A pause that is over changes nothing where the first token does not go first: beside an answer
/// that goes on, to the nanosecond, and before a request with priority. The background included.
#[test]
fn a_pause_that_is_over_gives_nobody_else_a_place() {
    let play = |on, pause, running: bool| {
        let mut t = Table::new(
            EngineConfig {
                background: true,
                background_pass_after: SILENT,
                priority: Priority::Asked,
                read_pause: pause,
                read_pause_long: pause,
                ..config(on)
            },
            1 << 20,
        );
        t.ask(Request {
            background: true,
            ..ask(9, 300, 400)
        });
        t.until("it writes", |t| t.users[0].got.len() > 3);
        if running {
            t.ask(ask(8, 300, 400));
            t.until("it writes", |t| t.users[1].got.len() > 3);
        }
        for name in 10..12 {
            t.ask(Request {
                urgent: !running && name == 11,
                ..ask(name, 500, 40)
            });
            // The first one is being read when the other one comes.
            let begun = |d: &Did| matches!(d, Did::Read(10, _));
            t.until("it is read", |t| t.did().iter().any(begun));
        }
        t.play();
        assert_eq!(t.engine.stats().first_token_passes, 0);
        t.log()
    };
    for pause in [Duration::ZERO, Duration::from_millis(5)] {
        for running in [true, false] {
            let (log, before) = (play(true, pause, running), play(false, pause, running));
            let did = |log: &Log| -> Vec<Did> { log.iter().map(|l| l.1.clone()).collect() };
            assert_eq!(did(&log), did(&before), "{pause:?} {running}");
            // Every look at the clock of the stage moves it by a nanosecond, and with priority
            // there is one more.
            let most = Duration::from_micros(u64::from(!running));
            let apart = |(a, b): (&(Duration, Did), &(Duration, Did))| a.0.abs_diff(b.0) <= most;
            assert!(log.iter().zip(&before).all(apart), "{pause:?} {running}");
        }
    }
}

/// Without a pause a group that does not fit into one pass has one pass, not one for everybody,
/// before the next prompt; with a pause the passes it still owes come first.
#[test]
fn a_wide_group_has_the_passes_it_is_owed() {
    let play = |on, pause| {
        let joined = EngineConfig {
            join_prompts: 4,
            prefill_chunk: 512,
            conversations_per_pass: 2,
            read_pause: pause,
            read_pause_long: pause,
            ..config(on)
        };
        let mut t = Table::new(joined, 1 << 20);
        (10..16).for_each(|name| t.ask(ask(name, 200, 40)));
        t.play();
        let did = t.did();
        let read = did.iter().position(|d| matches!(d, Did::Together(_, true)));
        let passes = did[read.unwrap() + 1..]
            .iter()
            .take_while(|d| matches!(d, Did::Pass(_)));
        (passes.count(), t.engine.stats().first_token_passes)
    };
    assert_eq!(play(true, PAUSE), (2, 1));
    assert_eq!(play(true, Duration::ZERO), (1, 1));
    assert_eq!(play(false, Duration::ZERO), (1, 0));
}

/// The background copies a long text. The pass it has right after a first token takes no long
/// chain, because a prompt nobody has begun to read waits behind it. It keeps that pass, it is not
/// counted, and long chains come again when nobody waits. Switched off nothing changes.
#[test]
fn the_background_takes_no_block_before_a_prompt_that_waits() {
    let ms = Duration::from_millis;
    // Blocks of 32 rows are allowed but never worth it ([`moe_draft::CopyConfig::blocks`]): there
    // the chains stay at four rows, and only the question to the backend shows the difference.
    for (most, rows) in [(128, 32), (32, 4)] {
        // A pass takes 7 ms and one for every row.
        let copies =
            |w: &[(Duration, Did)]| w[1].1 == Did::Pass(vec![9]) && w[1].0 - w[0].0 >= ms(7 + rows);
        let play = |on, pause| {
            let mut c = EngineConfig {
                draft: Policy::FixedDepth(1),
                background: true,
                background_pass_after: ms(1),
                read_pause: pause,
                read_pause_long: pause,
                ..config(on)
            };
            c.copy.max_rows = 4;
            c.copy.blocks = most;
            let mut t = Table::new(c, 1 << 20);
            let mut long = ask(9, 300, 3000);
            long.copy_texts = vec![cold(&long.prompt, 3000)];
            long.background = true;
            t.ask(long);
            t.until("it copies", |t| t.log().windows(2).any(copies));
            // Each is read in one step.
            (10..12).for_each(|name| t.ask(ask(name, 100, 20)));
            t.play();
            let log = t.log();
            let at = |name| log.iter().position(|l| l.1 == Did::Read(name, true));
            let (first, second) = (at(10).unwrap(), at(11).unwrap());
            assert!(log[second..].windows(2).any(copies), "it goes on");
            let between = log[first..=second].windows(2);
            let between: Vec<_> = between.map(|w| (w[1].1.clone(), copies(w))).collect();
            (between, t.engine.stats().first_token_passes)
        };
        let (own, background) = (Did::Pass(vec![10]), Did::Pass(vec![9]));
        let read = (Did::Read(11, true), false);
        for pause in [PAUSE, Duration::ZERO] {
            let (between, early) = play(true, pause);
            let asked = between.iter().any(|d| d.0 == Did::Chain);
            assert!(!asked, "{most} {pause:?} {between:?}");
            let who: Vec<Did> = between.iter().map(|d| d.0.clone()).collect();
            let all = [own.clone(), background.clone(), read.0.clone()];
            assert_eq!(who, all, "{most} {pause:?}");
            // Four rows are a pass like any other.
            assert!(most == 32 || !between[1].1, "{pause:?} {between:?}");
            assert_eq!(early, 1);
        }
        assert_eq!(play(false, PAUSE), (vec![read.clone()], 0));
        let as_before = vec![(Did::Chain, false), (background, true), read];
        assert_eq!(play(false, Duration::ZERO), (as_before, 0), "{most}");
    }
}

/// What the clients are waiting for is the second token, where the first one is a marker nobody
/// sees. Expected ([`Request::opening`]) it comes with the first, not behind the next prompts, and
/// the others wait no longer for it. A wrong guess changes nothing but a row.
#[test]
fn an_expected_marker_brings_the_first_visible_token_a_pass_sooner() {
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Guess {
        None,
        Right,
        Wrong,
    }
    let play = |first, users: u32, guess| {
        let c = EngineConfig {
            draft: Policy::OneOrTwo,
            ..config(first)
        };
        let mut t = Table::new(c, 1 << 20);
        for name in 10..10 + users {
            // So long that reading the next one takes more than one pause.
            let mut request = ask(name, 4000, 40);
            let marker = cold(&request.prompt, 1)[0];
            request.opening = match guess {
                Guess::None => None,
                Guess::Right => Some(marker),
                Guess::Wrong => Some(marker ^ 1),
            };
            t.ask(request);
        }
        let mut seen = vec![None; users as usize];
        while seen.contains(&None) {
            t.round();
            let now = t.stage.time();
            for (at, u) in seen.iter_mut().zip(&t.users) {
                if u.got.len() > 1 {
                    at.get_or_insert(now);
                }
            }
        }
        t.play();
        let openings = t.engine.stats().openings;
        (seen, (openings.rows, openings.accepted))
    };
    let ms = |t: Option<Duration>| t.unwrap().as_secs_f64() * 1e3;
    for first in [false, true] {
        for users in [1, 2, 4] {
            let n = u64::from(users);
            let (before, none) = play(first, users, Guess::None);
            let (after, right) = play(first, users, Guess::Right);
            let (wrong, missed) = play(first, users, Guess::Wrong);
            assert_eq!((none, right, missed), ((0, 0), (n, n), (n, 0)));
            let [before, after, wrong] =
                [before, after, wrong].map(|l| l.into_iter().map(ms).collect::<Vec<_>>());
            println!("first {first}, {users}: {before:.1?} {after:.1?} {wrong:.1?}");
            // Alone it is a pass, beside others also the reading between the two passes, which for
            // long prompts is half a pause.
            let least = match users {
                1 => 5.0,
                _ => PAUSE.as_secs_f64() * 1e3 / 4.0,
            };
            assert!(before[0] - after[0] > least, "{before:?} {after:?}");
            let pass = PASS.as_secs_f64() * 1e3;
            for i in 0..users as usize {
                assert!(after[i] <= before[i] + pass, "{i}: {before:?} {after:?}");
                assert!(wrong[i] <= before[i] + pass, "{i}: {before:?} {wrong:?}");
            }
        }
    }
}
