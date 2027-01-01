//! Random use of everything that shares the memory: several users, a disk that is slow, full or
//! hangs, other programs that need memory, requests with and without priority or in the
//! background, drafts, prompts that are read together, clients that leave and some that ask again
//! at once, stop sequences, drawn answers, conversations longer than proven, work of the
//! backend in idle time, a machine without memory for one more state, and restarts.
//!
//! Every answer is compared with one computed without the engine. No request may wait for ever, be
//! refused or be cut off while there is memory for it, and the engine has to stop in time.
//!
//! A run is played on a [`Stage`]: its seed decides who asks when, how far the disk is and what
//! time it is. The same seed gives the same run, event by event. No run sleeps, so the speed of
//! the machine changes nothing but how long the test takes.
//!
//! - `MOE_INTERPLAY_RUNS=5000` plays so many runs instead of the few of every test run.
//! - `MOE_INTERPLAY_FROM=1234` begins with another seed. With `MOE_INTERPLAY_RUNS=1` it is a
//!   single run again, for example one that was found.
//! - `MOE_INTERPLAY_WIDER=1` plays these runs in the wider scenes: the same number is another
//!   scene there, which may also have answers that keep to a form, texts that repeat themselves
//!   and are copied, states in host memory, a disk that has to keep something free, and another
//!   [`PassRule`]. Without it the scenes are what they were before there were wider ones. The few
//!   of every test run are of both.

mod crowd;
mod first_token;
mod model;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::mpsc::TryRecvError;
use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};
use std::time::Duration;

use model::{EOS, INST, MIN, Machine, Model, PAGE, Size, VOCAB, by_hand, cold, hash_mask, mix};
use moe_engine::shelf::{Keep, ShelfConfig};
use moe_engine::stage::Stage;
use moe_engine::{
    CopyConfig, DiskOptions, Engine, EngineConfig, Event, ExactReuse, Finish, Generation, HOLD_ALL,
    OutputMask, PassRule, Policy, Priority, Request, SamplerParams, Summary, UnderWay,
};

/// Seeds of the test as it is, from 0 on.
const RUNS: u64 = 300;
/// And these: each found something once. Another scene or another engine makes other runs of them,
/// but it costs nothing to keep them.
const FOUND: [u64; 12] = [
    406, 419, 609, 710, 827, 1106, 1578, 3143, 3535, 4477, 13174, 701978,
];
/// The same of the wider scenes.
const WIDER_RUNS: u64 = 120;
const WIDER_FOUND: [u64; 1] = [603915];
/// Widths are tried seldom: wider scenes in which it happens.
const WIDER_RARE: [u64; 2] = [129, 405];
/// So many counters at the end of [`used`] are of the wider scenes alone.
const WIDER_USED: usize = 9;
/// How long a request may wait without an event, on the clock of the stage. All others together
/// are done sooner.
const PATIENCE: Duration = Duration::from_secs(600);
/// How long all requests somebody waits for may be silent. The background may get on meanwhile, a
/// little at a time: it is there for when nobody waits. More than a disk that hangs costs.
const NOBODY: Duration = Duration::from_secs(90);
/// How long stopping may take besides the time given for saving.
const STOPS_IN: Duration = Duration::from_secs(3);
/// Real time without a single round of the worker: it is stuck in a call. Far more than the
/// slowest machine needs for one.
const STUCK: Duration = Duration::from_secs(120);

/// The key of a text for all ([`Request::common`]).
const EVERYBODY: Option<u64> = Some(0);

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        mix(self.0, 0x1234_5678)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn one_in(&mut self, n: u64) -> bool {
        self.below(n) == 0
    }
    fn of<T: Copy>(&mut self, list: &[T]) -> T {
        list[self.below(list.len() as u64) as usize]
    }
}

fn text(seed: u64, n: usize) -> Vec<u32> {
    let token = |i| 4 + (mix(seed, i) % (VOCAB as u64 - 4)) as u32;
    (0..n as u64).map(token).collect()
}

/// What of a prompt the model reads the same way again.
fn exact() -> ExactReuse {
    ExactReuse {
        step: 4,
        min: MIN,
        native: true,
        parts: vec![INST],
        grid: 512,
        slack: 0,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Disk {
    None,
    Good,
    Slow,
    Full,
    Hangs,
}

/// What a seed stands for. All of it is printed with a finding.
#[derive(Clone, Debug)]
struct Scene {
    users: usize,
    clients: usize,
    turns: u64,
    /// Nobody asks again before everybody has an answer. Who waits for each other is freed by the
    /// next request that comes, so there have to be times without one.
    rounds: bool,
    room: u64,
    reserve: u64,
    longest: u64,
    disk: Disk,
    disk_bytes: u64,
    /// Most milliseconds between two orders if it is slow.
    disk_ms: u64,
    rest_ms: u64,
    keep: bool,
    restarts: u64,
    /// Other programs take memory and give it back.
    pressure: bool,
    in_turns: bool,
    background: bool,
    /// One of so many requests is for the background.
    behind: u64,
    priority: Priority,
    join: usize,
    long_after_ms: u64,
    policy: Policy,
    chunk: usize,
    /// Microseconds it takes to read a token.
    token_us: u64,
    /// What the disk reads comes over many looks, not all in one.
    piecemeal: bool,
    /// A disk that hangs does so for good, and once a conversation is asked for.
    at_worst: bool,
    /// Other programs take their most as soon as an answer was set back for memory.
    squeeze: bool,
    /// [`EngineConfig::first_token_first`], and then so many milliseconds of reading at a time.
    first: bool,
    pause_ms: u64,
    /// [`EngineConfig::fetch_ahead`].
    ahead: bool,
    /// Tokens that are proven at the beginning; 0: all.
    proven: u64,
    /// Steps of work the backend has for idle time.
    spare: u64,
    /// Now and then there is no memory for a state or for reading a prompt.
    no_memory: bool,
    /// Who leaves asks the same again at once.
    impatient: bool,
    /// [`EngineConfig::separate_keys`]: some requests have a key, some have none, and some are
    /// beginnings for everybody.
    separate: bool,
    /// Reads for a while at a time also without [`Scene::first`].
    pauses: bool,
    /// Some requests end with a stop sequence, and some are drawn.
    own_way: bool,
    /// One of the wider scenes: what follows is drawn for these only.
    wider: bool,
    /// Some answers have a mask, and all end with [`EOS`].
    masks: bool,
    /// Texts repeat themselves, and chains of them are copied, in blocks of so many rows.
    echo: bool,
    copy_blocks: usize,
    /// [`EngineConfig::max_parked_bytes`].
    park: u64,
    /// The disk has less free than it has to keep.
    keep_free: bool,
    rule: PassRule,
    /// Some requests bring texts to copy from beside the prompt: their answer with a few other
    /// tokens, and texts that have nothing to do with it.
    texts: bool,
    /// Probes of drafts and of widths, and what the passes are said to take at the start.
    probe_drafts: bool,
    probe_widths: bool,
    table: Option<[f64; 8]>,
}

impl Scene {
    fn new(seed: u64, wider: bool) -> Scene {
        let mut r = Rng(seed.wrapping_mul(0x1_0001));
        let users = r.of(&[1, 2, 2, 3, 4, 4, 8]);
        let longest = r.of(&[600, 1500, 3000]);
        let mut scene = Scene {
            users,
            clients: r.of(&[2, 2, users, users + 1, users + 3]),
            turns: 2 + r.below(4),
            rounds: r.one_in(2),
            // Often just enough for one: then everything has to make way.
            room: longest * r.of(&[1, 1, 2, 3, 2 + users as u64]) + 1500,
            reserve: r.of(&[0, 0, 1000, 4000]),
            longest,
            disk: r.of(&[
                Disk::None,
                Disk::Good,
                Disk::Good,
                Disk::Slow,
                Disk::Full,
                Disk::Hangs,
            ]),
            disk_bytes: r.of(&[60_000, 200_000, 1 << 30]),
            disk_ms: r.of(&[10, 300, 3000]),
            rest_ms: r.of(&[0, 0, 5, 100_000]),
            keep: r.one_in(2),
            restarts: r.of(&[0, 0, 1, 2]),
            pressure: r.one_in(3),
            in_turns: r.one_in(2),
            background: r.one_in(2),
            behind: r.of(&[1, 2, 4]),
            priority: r.of(&[Priority::Off, Priority::Asked, Priority::Auto]),
            join: r.of(&[0, 0, 2, 4]),
            long_after_ms: r.of(&[0, 50, 1000]),
            policy: r.of(&[
                Policy::Off,
                Policy::All,
                Policy::OneOrTwo,
                Policy::FixedDepth(3),
            ]),
            chunk: r.of(&[128, 512, 2048]),
            token_us: r.of(&[10, 100, 700]),
            // Drawn last: the scenes from before stay what they were in everything else.
            piecemeal: r.one_in(2),
            at_worst: r.one_in(2),
            squeeze: r.one_in(2),
            first: r.one_in(2),
            pause_ms: r.of(&[50, 200]),
            ahead: r.one_in(2),
            proven: r.of(&[0, 0, 300, 900]),
            spare: r.of(&[0, 0, 20, 2000]),
            no_memory: r.one_in(3),
            impatient: r.one_in(3),
            own_way: r.one_in(2),
            pauses: r.one_in(3),
            separate: r.one_in(2),
            wider,
            masks: false,
            echo: false,
            copy_blocks: 0,
            park: 0,
            keep_free: false,
            rule: PassRule::Limits,
            texts: false,
            probe_drafts: false,
            probe_widths: false,
            table: None,
        };
        if wider {
            scene.widen(seed);
        }
        if r.one_in(3) {
            // Much room, and a machine that needs it now and then: what is on disk is fetched again,
            // also ahead of its turn.
            scene.room *= 8;
            (scene.pressure, scene.disk) = (true, Disk::Good);
            scene.clients = scene.clients.max(scene.users + 2);
        }
        scene
    }

    /// From a stream of its own: everything else is drawn as without it.
    fn widen(&mut self, seed: u64) {
        let mut q = Rng(mix(seed, 0x5EED_0032));
        self.masks = q.one_in(2);
        self.echo = q.one_in(2);
        self.copy_blocks = q.of(&[0, 32, 64, 128]);
        self.park = q.of(&[0, 0, 1 << 18, (1 << 24) + 1]);
        self.keep_free = q.one_in(2);
        if q.one_in(4) {
            // More to fetch ahead: many conversations, and memory for some of them.
            self.users = q.of(&[1, 1, 2]);
            self.clients = self.users + 4;
            self.turns = 5;
            self.rounds = false;
            self.room = self.longest * 4 + 4000 + q.below(4000);
            self.token_us = 700;
            (self.disk, self.disk_bytes) = (q.of(&[Disk::Good, Disk::Good, Disk::Slow]), 1 << 30);
            (self.disk_ms, self.ahead, self.pressure) = (300, true, q.one_in(2));
            (self.no_memory, self.park) = (false, 0);
        }
        self.rule = q.of(&[PassRule::Count, PassRule::Limits, PassRule::Cost]);
        if self.park > 0 {
            // What goes for want of memory is not put away: it has to be the number of places.
            self.room *= 8;
            self.clients = self.clients.max(self.users + 3);
        }
        // Drawn last: everything above is what it was before there were texts.
        self.texts = q.one_in(2);
        // A stream of its own again. What was found before there were probes stays what it was.
        let mut g = Rng(mix(seed, 0x6E6E_0033));
        if !WIDER_FOUND.contains(&seed) && !g.one_in(8) {
            self.rule = PassRule::Cost;
            self.probe_drafts = !g.one_in(8);
            self.probe_widths = g.one_in(2);
            self.users = g.of(&[2, 3, 4, self.users]);
            self.clients = self.clients.max(self.users);
            if self.policy == Policy::Off {
                self.policy = Policy::FixedDepth(3);
            }
            // As it is, far too dear for wide passes, and far too cheap.
            self.table = g.of(&[
                Some([8., 9., 10., 11., 12., 13., 14., 15.]),
                Some([8., 9., 10., 11., 40., 44., 48., 52.]),
                Some([8., 20., 30., 40., 50., 60., 70., 80.]),
                Some([20., 20., 20., 20., 20., 20., 20., 20.]),
                None,
            ]);
        }
    }

    /// Tokens there is room for whatever other programs take.
    fn sure(&self) -> u64 {
        match (self.pressure, self.squeeze) {
            (false, _) => self.room,
            (true, false) => self.room - self.room / 4,
            (true, true) => self.room / 2,
        }
    }

    fn pause(&self) -> Duration {
        Duration::from_millis(if self.first || self.pauses {
            self.pause_ms
        } else {
            0
        })
    }

    fn engine(&self, dir: &Path, machine: &Arc<Machine>, stage: &Arc<Stage>) -> Engine {
        let size = Size {
            room: self.room,
            reserve: self.reserve,
            token_us: self.token_us,
        };
        let disk = (self.disk != Disk::None).then(|| DiskOptions {
            shelf: ShelfConfig {
                dir: dir.to_path_buf(),
                keep: if self.keep { Keep::Restarts } else { Keep::Run },
                max_bytes: self.disk_bytes,
                max_bytes_per_day: match self.disk {
                    Disk::Full => 40_000,
                    _ => 1 << 40,
                },
                keep_free: match self.disk {
                    _ if !self.wider => 0,
                    Disk::Full if self.keep_free => u64::MAX / 2,
                    _ => 1,
                },
                page: PAGE,
                origin: "test".into(),
            },
            min_tokens: 64,
            rest: Duration::from_millis(self.rest_ms),
            // Pages of the model have 2 KB. On a device it is a few pages as well.
            under_way: UnderWay {
                back: 16 << 10,
                away: 4 << 10,
            },
        });
        let config = EngineConfig {
            draft: self.policy,
            prefill_chunk: self.chunk,
            context_length: 49_152,
            max_active: self.users,
            max_held: if self.park > 0 {
                self.users + 1 + self.park as usize % 3
            } else {
                HOLD_ALL
            },
            max_rows_per_pass: 8,
            serial_prompts: true,
            conversations_per_pass: 4,
            exact_reuse: Some(exact()),
            read_in_turns: self.in_turns,
            background: self.background,
            priority: self.priority,
            join_prompts: self.join,
            read_pause: self.pause(),
            read_pause_long: self.pause() / 2,
            first_token_first: self.first,
            fetch_ahead: self.ahead,
            separate_keys: self.separate,
            long_answer_after: Duration::from_millis(self.long_after_ms),
            disk,
            eos: if self.masks { vec![EOS] } else { Vec::new() },
            copy: if self.echo {
                CopyConfig {
                    max_rows: 4,
                    wide_rows: 8,
                    blocks: self.copy_blocks,
                    edits: self.texts,
                    ..CopyConfig::default()
                }
            } else {
                CopyConfig::default()
            },
            max_parked_bytes: self.park,
            pass_rule: self.rule,
            probe_drafts: self.probe_drafts,
            probe_widths: self.probe_widths,
            cost: self.table.map_or(moe_engine::CostChoice::Builtin, |t| {
                moe_engine::CostChoice::Given(moe_engine::DeviceCost {
                    name: "test".into(),
                    profile: moe_draft::CostProfile::new(t.map(|ms| ms * 1e-3).to_vec()).unwrap(),
                    draft_step_s: 0.002,
                    draft_step_list_s: None,
                    max_rows: None,
                })
            }),
            ..EngineConfig::default()
        };
        let model = Model::new(size, machine.clone(), stage.clone());
        Engine::start_on_stage(model, config, stage.clone()).unwrap()
    }

    /// A new chat: one of a few beginnings that others have too, and a message.
    fn first(&self, r: &mut Rng) -> Vec<u32> {
        let n = r.of(&[0, 300, self.longest / 2, self.longest]);
        let mut p = text(1000 + r.below(3), n as usize);
        p.push(INST);
        let more = 1 + r.below(400) as usize;
        p.extend(text(r.next(), more));
        p
    }
}

/// A request that has no end yet.
struct Open {
    answer: Generation,
    what: String,
    max: u32,
    /// Leaves after so many tokens.
    leaves: Option<usize>,
    /// Or at this time, whatever it waits for then.
    leaves_at: Option<Duration>,
    /// Or while the disk has something to do and this one has heard nothing.
    impatient: bool,
    left: bool,
    background: bool,
    /// Whose conversations it may go on from ([`Play::texts`]), and which of these is its own.
    key: Option<u64>,
    text: usize,
    /// Ends the answer.
    stop: Option<u32>,
    sampler: SamplerParams,
    seed: u64,
    mask: Option<OutputMask>,
    got: Vec<u32>,
    heard: Duration,
}

struct Client {
    prompt: Vec<u32>,
    rng: Rng,
    /// For what came later: the runs from before stay as they were without it.
    more: Rng,
    key: Option<u64>,
    turns: u64,
    /// Goes back to this text after a word about another one.
    back_to: Option<Vec<u32>>,
    /// Does not ask before.
    pause: Duration,
    open: Option<Open>,
}

/// One run: the clients, the disk and the other programs.
struct Play {
    seed: u64,
    scene: Scene,
    stage: Arc<Stage>,
    machine: Arc<Machine>,
    rng: Rng,
    clients: Vec<Client>,
    found: Vec<String>,
    /// Rounds of the worker, and those since something was heard.
    rounds: u64,
    silent: u64,
    /// When a request that somebody waits for was heard of last, or none was there.
    got_on: Duration,
    /// Rounds after which a hanging disk works again, or the other way round.
    disk_until: u64,
    disk_hangs: bool,
    hangs_for_good: bool,
    /// When a slow one does something again.
    disk_next: Duration,
    /// Conversations it was asked for before it hung.
    asked: u64,
    /// The round in which this part of the run stops, whoever is there.
    stop_at: Option<u64>,
    /// When it was asked to stop, and the time given for saving.
    stopped: Option<(Duration, Duration)>,
    quiet_since: Option<Duration>,
    /// Everything that was heard and when.
    trace: u64,
    requests: u64,
    /// When the last client left: how often the worker had looked at the disk, and what it had
    /// asked it for.
    alone: Option<(u64, u64)>,
    /// Files that nobody gives up were found once.
    strays: bool,
    /// So was an answer that fits no question.
    stray: bool,
    /// Everything that was asked and answered, and under which key. [`EVERYBODY`]: a beginning
    /// for all.
    texts: Vec<(Option<u64>, Vec<u32>)>,
    /// A request was set back for memory in this part of the run.
    set_back: bool,
}

impl Play {
    fn new(seed: u64, wider: bool, stage: Arc<Stage>) -> Play {
        let scene = Scene::new(seed, wider);
        let clients = (0..scene.clients as u64).map(|i| {
            let mut rng = Rng(mix(seed, i));
            Client {
                prompt: scene.first(&mut rng),
                turns: scene.turns,
                back_to: None,
                pause: Duration::from_millis(rng.below(40)),
                rng,
                more: Rng(mix(seed, 1000 + i)),
                key: [None, Some(1), Some(2)][mix(seed, 2000 + i) as usize % 3],
                open: None,
            }
        });
        Play {
            clients: clients.collect(),
            seed,
            stage,
            machine: Arc::default(),
            rng: Rng(seed ^ 0xD15C),
            found: Vec::new(),
            rounds: 0,
            silent: 0,
            got_on: Duration::ZERO,
            disk_until: 0,
            disk_hangs: false,
            hangs_for_good: false,
            disk_next: Duration::ZERO,
            asked: 0,
            stop_at: None,
            stopped: None,
            quiet_since: None,
            trace: 0,
            requests: 0,
            alone: None,
            strays: false,
            stray: false,
            texts: Vec::new(),
            set_back: false,
            scene,
        }
    }

    fn find(&mut self, kind: &str, what: &str) {
        self.found.push(format!(
            "{kind}: {what}\n    seed {} at {:.1} s: {:?}",
            self.seed,
            self.stage.time().as_secs_f64(),
            self.scene
        ));
    }

    /// A round of the worker, in its thread.
    fn round(&mut self, engine: &Engine) {
        self.rounds += 1;
        self.silent += 1;
        // The longer nothing happens the faster the time goes.
        let step = 200 * (1 + self.silent / 50).min(250);
        self.stage.advance(Duration::from_micros(step));
        self.listen();
        if self.stopped.is_some() {
            return;
        }
        self.set_back |= engine.stats().room_restarts > 0;
        self.leave();
        self.nobody_fetches();
        self.nobody_holds();
        self.disturb(engine);
        self.ask(engine);
        self.watch(engine);
        self.maybe_stop(engine);
    }

    /// Takes what came for each client.
    fn listen(&mut self) {
        for i in 0..self.clients.len() {
            while let Some(open) = &mut self.clients[i].open {
                let event = match open.answer.try_recv() {
                    Ok(event) => Some(event),
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => None,
                };
                let now = self.stage.time();
                self.silent = 0;
                self.trace = mix(self.trace ^ now.as_nanos() as u64, i as u64);
                open.heard = now;
                if !(open.background && self.scene.background) {
                    self.got_on = now;
                }
                match event {
                    Some(Event::Token { id, .. }) => {
                        self.trace = mix(self.trace, id.into());
                        open.got.push(id);
                    }
                    Some(Event::Prompt { processed, .. }) => {
                        self.trace = mix(self.trace, u64::from(processed) << 32);
                    }
                    Some(Event::End(summary)) => {
                        self.ended(i, Some(summary));
                        break;
                    }
                    None => {
                        self.ended(i, None);
                        break;
                    }
                }
                if open.leaves.is_some_and(|n| open.got.len() >= n) {
                    open.answer.cancel();
                }
            }
        }
    }

    /// Clients leave that hear nothing yet too, for example while the disk is asked for them.
    fn leave(&mut self) {
        let now = self.stage.time();
        let busy = self.stage.disk_owes() > 0 || self.stage.answers_wait();
        for c in &mut self.clients {
            let Some(open) = c.open.as_mut().filter(|o| !o.left) else {
                continue;
            };
            let asks = busy && open.impatient && open.got.is_empty();
            if open.leaves_at.is_some_and(|at| now >= at) || asks && c.rng.one_in(2) {
                open.left = true;
                open.answer.cancel();
            }
        }
    }

    /// Once nobody is there the disk is asked for nothing more. What it was asked for before may
    /// be put in its place when the worker looks at the disk for the first time after that, and not
    /// later. Neither depends on how many rounds pass until that look or until it is counted in
    /// the statistics.
    fn nobody_fetches(&mut self) {
        let there = |c: &Client| c.open.as_ref().is_some_and(|o| !o.left);
        if self.clients.iter().any(there) {
            self.alone = None;
            return;
        }
        let (looks, asked) = (self.stage.disk_looks(), self.stage.fetches_asked());
        let (since, before) = *self.alone.get_or_insert((looks, asked));
        if asked > before {
            self.alone = Some((since, asked));
            self.find("asked the disk for nobody", "all clients had left");
        }
        if self.stage.last_placed() > since + 1 {
            self.alone = Some((looks, asked));
            self.find("fetched for nobody", "all clients had left");
        }
    }

    /// Files nobody reads or writes are held for nobody: they could never be deleted. And the disk
    /// answers what it was asked, nothing else.
    fn nobody_holds(&mut self) {
        if !self.stray && self.stage.stray_answers() > 0 {
            self.stray = true;
            self.find("answer to another question", "from the disk");
        }
        if !self.strays && self.stage.held_for_nobody() > 0 {
            self.strays = true;
            self.find("held for nobody", "files that are never given up");
        }
    }

    /// Looks at a whole answer and thinks of the next message.
    fn ended(&mut self, i: usize, end: Option<Summary>) {
        let c = &mut self.clients[i];
        let Some(open) = c.open.take() else {
            return;
        };
        let left = open.left || open.leaves.is_some_and(|n| open.got.len() >= n);
        let (tokens, max) = (open.got.len(), open.max);
        let need = c.prompt.len() as u64 + u64::from(max) + 64;
        let fits = need <= self.scene.sure();
        let how = (&open.sampler, open.seed);
        let ends = self.scene.masks;
        let want = by_hand(
            &c.prompt,
            tokens,
            how,
            (self.scene.echo, ends),
            open.mask.as_ref(),
        );
        let mut wrong = Vec::new();
        // What it was spared of its prompt tells what others have asked. One that was set back
        // finds what it has read itself.
        self.texts[open.text].1.extend(&open.got);
        if self.scene.separate && !self.set_back {
            let shared = |text: &Vec<u32>| {
                let both = text.iter().zip(&c.prompt);
                both.take_while(|(a, b)| a == b).count()
            };
            let texts = self.texts.iter().enumerate();
            let known = texts
                .filter(|(i, t)| {
                    *i != open.text && (t.0 == EVERYBODY || t.0.is_some() && t.0 == open.key)
                })
                .map(|(_, t)| shared(&t.1))
                .max()
                .unwrap_or(0);
            let cached = end.as_ref().map_or(0, |e| e.cached_tokens as usize);
            if cached > known {
                wrong.push((
                    "knows of others",
                    format!("{cached} tokens, {known} are its own"),
                ));
            }
        }
        let stops = |t: &u32| Some(*t) == open.stop;
        if open.got.iter().rev().skip(1).any(stops) {
            wrong.push(("wrong answer", "it goes on behind its end".into()));
        }
        if open.got != want {
            let at = open.got.iter().zip(&want).position(|(a, b)| a != b);
            wrong.push(("wrong answer", format!("other tokens from {at:?} on")));
        }
        match end.map(|e| e.finish) {
            // One that left while it waited; or the engine stops.
            None if left || self.stopped.is_some() => {}
            None => wrong.push(("no end", "the engine dropped the request".into())),
            Some(Finish::StopSequence(0)) if open.got.last().is_some_and(stops) => {}
            Some(Finish::Length) if tokens < max as usize && fits => {
                wrong.push(("cut off", format!("{tokens} of {max} tokens")));
            }
            Some(Finish::Length) => {}
            Some(Finish::Eos) if ends && open.got.last() == Some(&EOS) => {}
            Some(Finish::Cancelled) if left => {}
            Some(Finish::Error(_)) if self.stopped.is_some() => {}
            Some(Finish::Error(m))
                if m.contains("out of conversation memory") && (!fits || self.scene.no_memory) => {}
            Some(other) => wrong.push(("refused", format!("{other:?}"))),
        }
        c.turns -= 1;
        let r = &mut c.rng;
        c.pause =
            self.stage.time() + Duration::from_millis(r.of(&[0, 0, 5, 50, 3000, 15_000, 40_000]));
        if let Some(text) = c.back_to.take() {
            c.prompt = text;
        } else if r.one_in(5) && c.turns > 1 && !open.got.is_empty() {
            // Another text in the place of the answer, as long as it, and then back.
            let mut whole = c.prompt.clone();
            whole.extend(&open.got);
            c.prompt.extend(text(r.next(), open.got.len()));
            c.back_to = Some(whole);
            c.pause = self.stage.time();
            self.report(wrong, &open.what);
            return;
        }
        if left && self.scene.impatient {
            c.pause = self.stage.time();
            self.report(wrong, &open.what);
            return;
        }
        let same = match r.below(7) {
            0 => {
                c.prompt = self.scene.first(r);
                false
            }
            1 => {
                let keep = 1 + r.below(c.prompt.len() as u64) as usize;
                c.prompt.truncate(keep);
                false
            }
            2 => false,
            3 => {
                // The last message once more with other words, as long as before.
                let n = c.prompt.len();
                let at = n - (1 + r.below(200) as usize).min(n - 1);
                c.prompt[at..].copy_from_slice(&text(r.next(), n - at));
                true
            }
            _ => {
                c.prompt.extend(&open.got);
                false
            }
        };
        if !same {
            c.prompt.push(INST);
            let more = 1 + r.below(300) as usize;
            c.prompt.extend(text(r.next(), more));
        }
        if c.prompt.len() as u64 > self.scene.longest * 2 {
            c.prompt = self.scene.first(r);
        }
        self.report(wrong, &open.what);
    }

    fn report(&mut self, wrong: Vec<(&str, String)>, who: &str) {
        for (kind, what) in wrong {
            self.find(kind, &format!("{who} | {what}"));
        }
    }

    /// The disk and the other programs.
    fn disturb(&mut self, engine: &Engine) {
        let r = &mut self.rng;
        if self.scene.piecemeal {
            self.stage.let_answers(r.of(&[0, 1, 1, 2, 5]));
        }
        let asked = self.stage.fetches_asked();
        if self.scene.disk == Disk::Hangs && self.scene.at_worst && asked > self.asked {
            // The question was answered, the conversation does not come.
            self.asked = asked;
            if r.one_in(2) {
                (self.disk_hangs, self.hangs_for_good) = (true, true);
                self.stage.let_disk(0);
            }
        }
        match self.scene.disk {
            Disk::Slow => {
                // One order at a time, or many that have gathered.
                let now = self.stage.time();
                let due = now >= self.disk_next;
                if due {
                    self.disk_next = now + Duration::from_millis(r.below(self.scene.disk_ms));
                }
                let some = if r.one_in(4) { 1000 } else { 1 };
                self.stage.let_disk(if due { some } else { 0 });
            }
            Disk::Hangs if self.rounds >= self.disk_until && !self.hangs_for_good => {
                self.disk_hangs = !self.disk_hangs && self.disk_until > 0;
                self.hangs_for_good = self.disk_hangs && r.one_in(4);
                self.disk_until = self.rounds + 20 + r.below(2000);
                // A few more, so that it also stops in the middle of something.
                let orders = if self.disk_hangs {
                    r.below(6)
                } else {
                    u64::MAX
                };
                self.stage.let_disk(orders);
            }
            _ => {}
        }
        if self.scene.pressure && r.one_in(30) {
            let m = &self.machine;
            m.short.store(r.of(&[0, 0, 0, 1, 2]), Relaxed);
            m.stuck.store(r.of(&[0, 0, 1]), Relaxed);
            let room = self.scene.room;
            m.taken.store(r.of(&[0, room / 8, room / 4]), Relaxed);
        }
        if self.scene.no_memory && r.one_in(20) {
            let m = &self.machine;
            r.of(&[
                &m.no_state,
                &m.no_point,
                &m.no_buffers,
                &m.no_step,
                &m.no_proof,
            ])
            .store(1 + r.below(2), Relaxed);
        }
        if self.scene.pressure && self.scene.squeeze && engine.stats().room_restarts > 0 {
            self.machine.taken.store(self.scene.room / 2, Relaxed);
        }
    }

    fn ask(&mut self, engine: &Engine) {
        let now = self.stage.time();
        if self.scene.rounds {
            // The turns of all are the same number apart from who has none left.
            let most = self.clients.iter().map(|c| c.turns).max().unwrap_or(0);
            let open = self.clients.iter().any(|c| c.open.is_some());
            let behind = |c: &Client| c.open.is_none() && c.turns < most;
            if open && self.clients.iter().any(behind) {
                return;
            }
        }
        let hangs = self.scene.disk == Disk::Hangs;
        for i in 0..self.clients.len() {
            let c = &mut self.clients[i];
            if c.open.is_some() || c.turns == 0 || now < c.pause {
                continue;
            }
            let r = &mut c.rng;
            let max = match c.back_to {
                Some(_) => 1,
                None => r.of(&[1, 5, 24, 60, 200, 700, 1500, 2500]),
            };
            let leaves = r.one_in(5).then(|| r.below(u64::from(max) + 1) as usize);
            let leaves_after = r.one_in(5).then(|| r.of(&[0, 1, 5, 30, 200, 1000, 5000]));
            let (urgent, background) = (r.one_in(4), r.one_in(self.scene.behind));
            // The scenes that found something once stay what they were.
            let expects = self.seed % 2 == 1 && !FOUND.contains(&self.seed);
            let opening = match mix(self.seed, self.requests) % 3 {
                1 if expects => Some(cold(&c.prompt, 1)[0]),
                2 if expects => Some(INST),
                _ => None,
            };
            let own = self.scene.own_way;
            let stop = (own && c.more.one_in(3)).then(|| c.more.below(VOCAB as u64) as u32);
            let (sampler, seed) = match own && c.more.one_in(3) {
                true => (SamplerParams::default(), Some(c.more.next())),
                false => (SamplerParams::greedy(), Some(5)),
            };
            // Without separate keys they only say whose conversation is taken over and whose copied.
            let common = self.scene.separate && c.more.one_in(8);
            let key = if common { EVERYBODY } else { c.key };
            let text = self.texts.len();
            self.texts.push((key, c.prompt.clone()));
            let request = Request {
                cache_key: c.key,
                common,
                seed,
                sampler: sampler.clone(),
                opening,
                stop_sequences: stop.iter().map(|t| vec![*t]).collect(),
                urgent,
                background,
                ..Request::new(c.prompt.clone(), max)
            };
            let what = format!(
                "client {i}, prompt {}, max_tokens {max}, leaves after {leaves:?} or {leaves_after:?} ms, \
                 urgent {urgent}, \
                 background {background}, stop {stop:?}, seed {seed:?}, \
                 key {key:?}",
                c.prompt.len()
            );
            self.requests += 1;
            let drawn = mix(self.seed ^ 0x3A5C, self.requests);
            let mask = (self.scene.masks && drawn.is_multiple_of(3))
                .then(|| hash_mask(drawn, drawn >> 9 & 1 == 1));
            let masked = u64::from(mask.is_some());
            self.machine.masked.fetch_add(masked, Relaxed);
            let drawn = mix(self.seed ^ 0x7E47, self.requests);
            let copy_texts = match self.scene.echo && self.scene.texts && !drawn.is_multiple_of(3) {
                true => {
                    let how = (&sampler, seed.unwrap_or(5));
                    let ends = self.scene.masks;
                    let mut like = by_hand(
                        &c.prompt,
                        max as usize,
                        how,
                        (self.scene.echo, ends),
                        mask.as_ref(),
                    );
                    // An older version in front of it, and something else behind it.
                    let mut old = like.clone();
                    for (text, every) in [(&mut old, 40), (&mut like, 300)] {
                        for (i, t) in text.iter_mut().enumerate() {
                            if mix(drawn ^ every, i as u64).is_multiple_of(every) {
                                *t = (*t + 1) % VOCAB as u32;
                            }
                        }
                    }
                    // And one where the same words are longer every time, which an edit makes short.
                    let word = (drawn % 97) as u32;
                    let more = |t: &u32| vec![*t; if t % 97 == word { 9 } else { 1 }];
                    let long = like.iter().flat_map(more).collect();
                    match drawn.is_multiple_of(2) {
                        true => vec![old, like, self::text(drawn, 200)],
                        false => vec![self::text(drawn, 200), long],
                    }
                }
                false => Vec::new(),
            };
            let what = format!(
                "{what}, mask {}, {} texts",
                mask.is_some(),
                copy_texts.len()
            );
            let request = Request {
                mask: mask.clone(),
                copy_texts,
                ..request
            };
            match engine.generate(request) {
                Ok(answer) => {
                    c.open = Some(Open {
                        answer,
                        what,
                        max,
                        leaves,
                        leaves_at: leaves_after.map(|ms| now + Duration::from_millis(ms)),
                        impatient: r.one_in(if hangs { 2 } else { 4 }),
                        left: false,
                        background,
                        key,
                        text,
                        stop,
                        sampler,
                        seed: seed.unwrap_or(5),
                        mask,
                        got: Vec::new(),
                        heard: now,
                    });
                }
                Err(e) => {
                    c.turns -= 1;
                    self.find("refused", &format!("{what} | {e}"));
                }
            }
        }
    }

    /// Nobody waits for ever.
    fn watch(&mut self, engine: &Engine) {
        let now = self.stage.time();
        let others = self.clients.iter().filter_map(|c| c.open.as_ref());
        if !others
            .clone()
            .any(|o| !(o.background && self.scene.background))
        {
            self.got_on = now;
        }
        if self.scene.background && others.clone().any(|o| !o.background) {
            // The background waits as long as anybody else is there.
            for c in &mut self.clients {
                if let Some(open) = c.open.as_mut().filter(|o| o.background) {
                    open.heard = now;
                }
            }
        }
        let quiet = |o: &Open| now.saturating_sub(o.heard);
        let others = self.clients.iter().filter_map(|c| c.open.as_ref());
        let waited_for = |o: &&Open| !self.scene.background || !o.background;
        // Somebody got on, whoever it was: then the others wait for that one.
        let nobody = (others.clone().find(waited_for)).filter(|_| now - self.got_on > NOBODY);
        let late = others.clone().find(|o| quiet(o) > PATIENCE);
        if let Some(open) = nobody.or(late) {
            let t = engine.stats();
            let what = format!(
                "{} | has {} tokens; {} requests open, {} active, {} queued, {} conversations held, \
                 {} written to disk, {} came from there, {} pauses",
                open.what,
                open.got.len(),
                others.count(),
                t.active,
                t.queued,
                t.held,
                t.disk_saved,
                t.disk_fetched,
                t.room_pauses
            );
            self.find("waits for ever", &what);
            self.stop(engine, Duration::ZERO);
        }
    }

    fn maybe_stop(&mut self, engine: &Engine) {
        let now = self.stage.time();
        let done = |c: &Client| c.open.is_none() && c.turns == 0;
        if !self.clients.iter().all(done) {
            self.quiet_since = None;
            if self.stop_at.is_some_and(|at| self.rounds >= at) {
                let save = self.rng.of(&[0, 0, 300, 7000]);
                self.stop(engine, Duration::from_millis(save));
            }
            return;
        }
        // A while in which nothing is asked: answers are read again, conversations written.
        let since = *self.quiet_since.get_or_insert(now);
        if now - since > Duration::from_secs(2) {
            let t = engine.stats();
            if (t.active, t.queued) != (0, 0) {
                let left = format!("{} active, {} queued, nobody there", t.active, t.queued);
                self.find("left over", &left);
            }
            let there = self.machine.open.load(Relaxed);
            if there != t.held {
                let left = format!("{there} conversations, the engine knows of {}", t.held);
                self.find("forgotten", &left);
            }
            let save = self.rng.of(&[0, 300]);
            self.stop(engine, Duration::from_millis(save));
        }
    }

    fn stop(&mut self, engine: &Engine, save: Duration) {
        if self.stopped.is_some() {
            return;
        }
        if !save.is_zero() {
            engine.save_until(self.stage.now() + save);
        }
        self.stage.let_answers(u64::MAX);
        engine.ask_to_stop();
        self.stopped = Some((self.stage.time(), save));
    }
}

struct Dir(PathBuf);

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// What a run left.
struct Seen {
    found: Vec<String>,
    trace: u64,
    requests: u64,
    /// How often what is to be tested came about: a run without it says nothing.
    used: Used,
}

/// Name and number of times.
type Used = Vec<(&'static str, u64)>;

fn used(t: &moe_engine::EngineStats, machine: &Machine) -> Used {
    vec![
        ("no memory for it", machine.refused.load(Relaxed)),
        ("proven", machine.proofs.load(Relaxed)),
        ("work in idle time", machine.spared.load(Relaxed)),
        ("written to disk", t.disk_saved),
        ("back from disk", t.disk_fetched),
        ("back before its turn", t.disk_fetched_ahead),
        ("left while the disk was at it", t.disk_fetch_left),
        ("given up on the disk", t.disk_fetch_slow + t.disk_errors),
        ("closed for memory", t.room_evictions),
        ("paused for memory", t.room_pauses),
        ("set back for memory", t.room_restarts),
        ("ended for memory", t.room_stops),
        ("background stopped", t.background_stops),
        ("read together", t.joint_reads),
        ("read in between", t.prefill_interleaved_passes),
        ("first token first", t.first_token_passes),
        ("drafts for several", t.mtp_groups),
        ("drafts accepted", t.accepted_draft_rows),
        ("continued", t.cache_hits),
        ("openings right", t.openings.accepted),
        // [`WIDER_USED`]
        ("answers in a form", machine.masked.load(Relaxed)),
        ("passes with a block", machine.blocks.load(Relaxed)),
        ("copied rows right", t.copied.accepted),
        ("put in host memory", machine.parked.load(Relaxed)),
        ("back from host memory", machine.unparked.load(Relaxed)),
        ("copied from a text right", t.copied.text_accepted),
        (
            "copied from a text wrong",
            t.copied.text_rows - t.copied.text_accepted,
        ),
        ("draft probes", t.draft_probes.unwrap_or(0)),
        (
            "width probes",
            t.width_probes.iter().flatten().map(|p| p.passes).sum(),
        ),
    ]
}

fn add(to: &mut Used, more: Used) {
    if to.is_empty() {
        *to = more;
    } else {
        to.iter_mut().zip(more).for_each(|(a, b)| a.1 += b.1);
    }
}

/// Plays the run of a seed. `name` tells runs apart that go on at the same time.
fn run(seed: u64, wider: bool, name: &str) -> Seen {
    let stage = Arc::new(Stage::default());
    let play = Arc::new(Mutex::new(Play::new(seed, wider, stage.clone())));
    let id = std::process::id();
    let dir = Dir(std::env::temp_dir().join(format!("moe-interplay-{name}-{wider}-{seed}-{id}")));
    let _ = std::fs::remove_dir_all(&dir.0);
    let scene = Scene::new(seed, wider);
    let mut all = Used::new();
    for part in 0..=scene.restarts {
        let machine = Arc::new(Machine::default());
        machine.proven.store(scene.proven, Relaxed);
        machine.spare.store(scene.spare, Relaxed);
        machine.echo.store(scene.echo.into(), Relaxed);
        {
            let mut p = play.lock().unwrap();
            p.machine = machine.clone();
            p.stopped = None;
            p.quiet_since = None;
            p.alone = None;
            (p.disk_until, p.disk_hangs, p.hangs_for_good) = (0, false, false);
            p.stop_at = (part < scene.restarts).then(|| p.rounds + p.rng.below(3000));
        }
        stage.let_disk(u64::MAX);
        stage.let_answers(u64::MAX);
        let engine: Arc<OnceLock<Weak<Engine>>> = Arc::default();
        let (theirs, played, rounds) = (engine.clone(), play.clone(), Arc::new(AtomicU64::new(0)));
        let count = rounds.clone();
        stage.direct(move || {
            count.fetch_add(1, Relaxed);
            // The first round may be there before the engine is.
            if let Some(engine) = theirs.wait().upgrade() {
                played.lock().unwrap().round(&engine);
            }
        });
        let started = Arc::new(scene.engine(&dir.0, &machine, &stage));
        let _ = engine.set(Arc::downgrade(&started));
        wait_for_the_end(&scene, seed, &machine, &rounds);
        started.shutdown();
        let t = started.stats();
        add(&mut all, used(&t, &machine));
        if t.mtp_errors > 0 {
            let mut p = play.lock().unwrap_or_else(PoisonError::into_inner);
            p.find("drafts failed", &format!("{} times", t.mtp_errors));
        }
        // One that is slower than reading may be given up; none of these is silent for so long. The
        // longest wait counts that for memory too, which is part of it when fetching ahead.
        let silent = t.disk_fetch_slow > 0 && t.disk_fetch_longest_s > 29.0;
        if [Disk::Good, Disk::Slow].contains(&scene.disk) && silent && !scene.ahead {
            let mut p = play.lock().unwrap_or_else(PoisonError::into_inner);
            p.find(
                "gave up on a disk that works",
                &format!("{} times", t.disk_fetch_slow),
            );
        }
        stage.direct(|| {});
        let mut p = play.lock().unwrap_or_else(PoisonError::into_inner);
        p.listen();
        match p.stopped {
            None => {
                p.find("panic", "the worker ended by itself; see above");
                break;
            }
            Some((asked, save)) => {
                let took = stage.time().saturating_sub(asked);
                if took > save + STOPS_IN {
                    let what = format!("{took:?} with {save:?} to save");
                    p.find("stops too late", &what);
                }
            }
        }
    }
    let mut p = play.lock().unwrap_or_else(PoisonError::into_inner);
    Seen {
        found: std::mem::take(&mut p.found),
        trace: mix(p.trace, stage.time().as_nanos() as u64),
        requests: p.requests,
        used: all,
    }
}

/// Waits until the worker has ended. It never waits for real time, so if it makes no round for
/// very long it is stuck, and nothing in this process can end it.
fn wait_for_the_end(scene: &Scene, seed: u64, machine: &Machine, rounds: &AtomicU64) {
    let (mut seen, mut since) = (0, std::time::Instant::now());
    while machine.gone.load(Relaxed) == 0 {
        std::thread::sleep(Duration::from_micros(200));
        let now = rounds.load(Relaxed);
        if now != seen {
            (seen, since) = (now, std::time::Instant::now());
        } else if since.elapsed() > STUCK {
            eprintln!("stuck: no round of the worker for {STUCK:?}\n    seed {seed}: {scene:?}");
            std::process::exit(101);
        }
    }
}

fn number(name: &str, otherwise: u64) -> u64 {
    match std::env::var(name) {
        Ok(v) => v.parse().unwrap_or_else(|_| panic!("{name}: not a number")),
        Err(_) => otherwise,
    }
}

#[test]
fn everything_at_once_keeps_every_answer() {
    let from = number("MOE_INTERPLAY_FROM", 0);
    let runs = number("MOE_INTERPLAY_RUNS", 0);
    let wider = number("MOE_INTERPLAY_WIDER", 0) > 0;
    let seeds: Vec<(u64, bool)> = match runs {
        0 => {
            let old = (from..from + RUNS).chain(FOUND).map(|n| (n, false));
            let more = (from..from + WIDER_RUNS)
                .chain(WIDER_FOUND)
                .chain(WIDER_RARE);
            old.chain(more.map(|n| (n, true))).collect()
        }
        n => (from..from + n).map(|n| (n, wider)).collect(),
    };
    let next = AtomicUsize::new(0);
    let all = Mutex::new((Vec::new(), 0, Used::new(), 0u64));
    std::thread::scope(|scope| {
        for _ in 0..2 {
            scope.spawn(|| {
                loop {
                    let Some(&(seed, wider)) = seeds.get(next.fetch_add(1, Relaxed)) else {
                        return;
                    };
                    let seen = run(seed, wider, "all");
                    for f in &seen.found {
                        println!("{f}");
                    }
                    let mut all = all.lock().unwrap();
                    all.0.extend(seen.found);
                    all.1 += seen.requests;
                    add(&mut all.2, seen.used);
                    all.3 = all.3.wrapping_add(mix(seed, seen.trace));
                }
            });
        }
    });
    let (found, requests, used, trace) = all.into_inner().unwrap();
    println!(
        "{} runs from seed {from}: {requests} requests, trace {trace:016x}, {used:?}",
        seeds.len()
    );
    let mut kinds: HashMap<&str, u32> = HashMap::new();
    for f in &found {
        *kinds.entry(f.split(':').next().unwrap_or(f)).or_default() += 1;
    }
    assert!(found.is_empty(), "{kinds:?}, first:\n{}", found[0]);
    let tested = used.len() - if runs == 0 || wider { 0 } else { WIDER_USED };
    let never: Vec<_> = used[..tested].iter().filter(|u| u.1 == 0).collect();
    // A few runs may do without.
    assert!(
        (1..RUNS).contains(&runs) || never.is_empty(),
        "not tested: {never:?}"
    );
}

/// Without this a finding could not be looked at.
#[test]
fn the_same_seed_is_the_same_run() {
    for (seed, wider) in (0..40)
        .map(|n| (n, false))
        .chain((0..20).map(|n| (n, true)))
    {
        let [a, b] = ["one", "two"].map(|name| run(seed, wider, name));
        let (a, b) = ((a.trace, a.requests), (b.trace, b.requests));
        assert_eq!(a, b, "seed {seed}, wider: {wider}");
    }
}
