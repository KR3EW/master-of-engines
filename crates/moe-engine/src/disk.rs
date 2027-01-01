//! The worker's side of the [`crate::shelf`]: one thread talks to the disk, the worker only
//! copies single pages between two passes. Nobody but the request that needs a conversation
//! back waits for the disk.
//!
//! * **Away:** a finished conversation is written page by page while nothing is asked of the
//!   engine; when its memory is needed before that is done, the request that needs it waits
//!   for the rest. Pages that are there already are skipped.
//! * **Back:** a prompt that begins like a conversation on disk is set aside while the pages
//!   come in; other requests go on. Then it is placed as if the conversation had been here all
//!   the time. Whatever fails on the way costs a read of the prompt, nothing else.
//! * **A slow disk** is not waited for: if the rest takes longer than reading the prompt again,
//!   or nothing comes at all, the prompt is read ([`Patience`]). What the disk does then goes on
//!   behind everybody's back until it answers; till then nothing else is asked of it.

use std::collections::{HashMap, VecDeque};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::Duration;

use serde_json::json;

use crate::shelf::{Point, Shelf, ShelfConfig, ShelfError, Traffic};
use crate::stage::{self, Instant};

/// Most bytes on their way between the worker and the disk. In bytes, not pages: a page has 6 MB
/// with one number format and 1.5 MB with another, and the worker looks after them only between
/// two submissions. A backend with much smaller pages needs less, or a whole conversation is on
/// its way at once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnderWay {
    /// From the disk.
    pub back: u64,
    /// To the disk.
    pub away: u64,
}

impl Default for UnderWay {
    fn default() -> Self {
        UnderWay {
            back: 128 << 20,
            away: 32 << 20,
        }
    }
}

/// How long the time a disk takes is not judged by its rate.
const RATE_AFTER: Duration = Duration::from_secs(10);

/// Whether what is on its way is worth waiting for.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Patience {
    /// Nothing came for this long: the disk hangs.
    pub(crate) silence: Duration,
    /// Seconds it takes to read a token of a prompt instead.
    pub(crate) per_token: f64,
}

impl Patience {
    /// Whether to give up: `done` of `all` tokens came within `since` the beginning, the last ones
    /// `quiet` ago.
    pub(crate) fn ends(&self, done: usize, all: usize, since: Duration, quiet: Duration) -> bool {
        if quiet > self.silence {
            return true;
        }
        let rest = since.as_secs_f64() / done.max(1) as f64 * all.saturating_sub(done) as f64;
        done > 0 && since > RATE_AFTER && rest > all as f64 * self.per_token
    }
}

/// What is on its way from the disk, in bytes. The thread waits while it is too much.
struct Gate {
    state: Mutex<Way>,
    changed: Condvar,
    most: u64,
}

#[derive(Default)]
struct Way {
    bytes: u64,
    /// Nobody wants more.
    stopped: bool,
    /// The thread waits for room for so many bytes.
    wants: Option<u64>,
    /// The thread waits for the next order.
    idle: bool,
}

impl Gate {
    fn new(most: u64) -> Self {
        Gate {
            state: Mutex::default(),
            changed: Condvar::new(),
            most,
        }
    }

    /// Changes the state. The thread goes on if there is room now, or nobody wants more.
    fn change(&self, how: impl FnOnce(&mut Way)) {
        let mut way = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        how(&mut way);
        if let Some(bytes) = way.wants
            && (way.stopped || way.bytes == 0 || way.bytes + bytes <= self.most)
        {
            way.wants = None;
        }
        self.changed.notify_all();
    }

    fn wait(&self, on: impl Fn(&Way) -> bool) -> MutexGuard<'_, Way> {
        let way = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        self.changed
            .wait_while(way, |way| on(way))
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Waits for room for `bytes`; a single record always has it. `false`: nobody wants more.
    fn enter(&self, bytes: u64) -> bool {
        self.change(|way| way.wants = Some(bytes));
        let mut way = self.wait(|way| way.wants.is_some());
        if !way.stopped {
            way.bytes += bytes;
        }
        !way.stopped
    }

    fn leave(&self, bytes: u64) {
        self.change(|way| way.bytes = way.bytes.saturating_sub(bytes));
    }

    /// Ends the reading that is under way, or allows the next one.
    fn stop(&self, stop: bool) {
        self.change(|way| way.stopped = stop);
    }

    /// The thread waits for an order, or gets one.
    fn idle(&self, idle: bool) {
        self.change(|way| way.idle = idle);
    }

    /// On a [`stage`]: waits until the thread has done all it can do now.
    fn quiet(&self) {
        drop(self.wait(|way| !way.idle && way.wants.is_none()));
    }
}

fn bytes_of(words: &[u32]) -> u64 {
    std::mem::size_of_val(words) as u64
}

/// Where finished conversations go when their memory is needed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiskOptions {
    /// The directory and its limits. The page and the origin are set by the engine and its
    /// caller.
    pub shelf: ShelfConfig,
    /// Conversations with fewer tokens are read again instead.
    pub min_tokens: usize,
    /// How long nobody has gone on with a conversation before it is written, unless its memory is
    /// about to be needed. Whoever goes on sooner leaves a state behind that is worth nothing.
    pub rest: Duration,
    /// How much may be on its way at once.
    pub under_way: UnderWay,
}

pub(crate) enum Order {
    /// What of a conversation is missing on disk? Holds the state until `State` or `Leave`.
    /// `alive`: the conversations in memory; only of these [`Answer::Gone`] tells.
    /// `owner`: only questions of the same one find it.
    Plan {
        conv: u64,
        owner: Option<u64>,
        tokens: Vec<u32>,
        alive: Vec<u64>,
    },
    /// A page of the conversation planned last.
    Page { index: usize, words: Vec<u32> },
    /// Its state; ends the plan.
    State { words: Vec<u32> },
    /// Ends the plan without a state.
    Leave,
    /// The longest beginning of `prompt[..limit]` of this owner that is there and longer than
    /// `above`.
    Find {
        owner: Option<u64>,
        prompt: Vec<u32>,
        limit: usize,
        above: usize,
    },
    /// Sends what `Find` found; it becomes this conversation.
    Fetch { conv: u64 },
    /// Does not want it.
    Forget,
}

pub(crate) enum Answer {
    /// The pages to write, in order; `there`: nothing is missing, the state neither.
    Plan { missing: Vec<usize>, there: bool },
    /// A page was written; `good` false: the plan is over.
    Wrote { good: bool, work: Traffic },
    /// The state was written, or not.
    Kept { good: bool, work: Traffic },
    /// Tokens of the longest beginning (0: none).
    Found(usize),
    /// A page, in order.
    Page(usize, Vec<u32>),
    /// The state: everything has come, with this much work since the beginning.
    State(Vec<u32>, Traffic),
    /// A record is damaged or gone.
    Failed,
    /// The states of these conversations are not on disk any more: others needed the space, a
    /// longer conversation with the same beginning replaced them, or a page was damaged. Comes
    /// before the answer to the order that did it.
    Gone(Vec<u64>),
}

/// A finished conversation on its way to the disk.
pub(crate) struct Saving {
    pub(crate) conv: u64,
    pub(crate) len: usize,
    /// Of the conversation when it was planned: another one is another text.
    pub(crate) edition: u64,
    /// Pages still to send; `None`: not planned yet.
    pub(crate) missing: Option<VecDeque<usize>>,
    /// Pages sent and not written yet, and their bytes.
    pub(crate) under_way: VecDeque<u64>,
    pub(crate) state_sent: bool,
    pub(crate) begun: Instant,
    /// New pages and all bytes written so far.
    pub(crate) pages: u64,
    pub(crate) bytes: u64,
}

impl Saving {
    pub(crate) fn new(conv: u64, len: usize, edition: u64) -> Self {
        Saving {
            conv,
            len,
            edition,
            missing: None,
            under_way: VecDeque::new(),
            state_sent: false,
            begun: Instant::now(),
            pages: 0,
            bytes: 0,
        }
    }

    /// Which conversation, how far, and which text.
    pub(crate) fn what(&self) -> (u64, usize, u64) {
        (self.conv, self.len, self.edition)
    }

    /// Whether so much is on its way that the next page has to wait.
    pub(crate) fn full(&self, most: u64) -> bool {
        let bytes: u64 = self.under_way.iter().sum();
        bytes > 0 && bytes + self.under_way[0] > most
    }
}

/// A conversation on its way back.
pub(crate) struct Fetching<R> {
    pub(crate) request: R,
    /// Tokens that are there (0: not known yet).
    pub(crate) len: usize,
    /// The pages are asked for.
    pub(crate) begun: bool,
    /// Its place in the backend while it is filled.
    pub(crate) conv: Option<u64>,
    /// When it was looked for, when the pages were asked for, and how many are here.
    pub(crate) since: Instant,
    pub(crate) asked: Option<Instant>,
    pub(crate) pages: usize,
    pub(crate) bytes: u64,
}

impl<R> Fetching<R> {
    pub(crate) fn new(request: R) -> Self {
        Fetching {
            request,
            len: 0,
            begun: false,
            conv: None,
            since: Instant::now(),
            asked: None,
            pages: 0,
            bytes: 0,
        }
    }
}

/// Counters for the statistics.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct DiskCounters {
    pub(crate) saved: u64,
    pub(crate) pages_written: u64,
    pub(crate) save_errors: u64,
    pub(crate) fetched: u64,
    pub(crate) fetched_tokens: u64,
    /// Of `fetched` those that were here before there was a place for their request.
    pub(crate) fetched_ahead: u64,
    pub(crate) fetch_errors: u64,
    /// Bytes of files.
    pub(crate) bytes_written: u64,
    pub(crate) bytes_read: u64,
    /// Seconds requests waited for their conversation, all and the longest.
    pub(crate) fetch_seconds: f64,
    pub(crate) fetch_longest_s: f64,
    /// Seconds of the thread on them: reading files, and checking and decrypting.
    pub(crate) read_seconds: f64,
    pub(crate) open_seconds: f64,
    /// Fetches that were given up because reading the prompt is faster.
    pub(crate) fetch_slow: u64,
    /// Fetches given up because their client left.
    pub(crate) fetch_left: u64,
}

pub(crate) struct Disk<R> {
    /// What is sent at once lies there at once.
    orders: Option<Sender<Vec<Order>>>,
    /// On a [`stage`]: orders the thread has not been given yet.
    kept: VecDeque<Order>,
    /// Most bytes on their way to the disk.
    pub(crate) away: u64,
    answers: Receiver<Answer>,
    thread: Option<JoinHandle<()>>,
    pub(crate) saving: Option<Saving>,
    /// Answers to a plan that was left; they mean nothing any more.
    pub(crate) stale: usize,
    pub(crate) fetching: Option<Fetching<R>>,
    /// Requests that may have a conversation on disk and wait for their turn to ask.
    pub(crate) queue: VecDeque<R>,
    pub(crate) counters: DiskCounters,
    gate: Arc<Gate>,
    /// A fetch was given up and the thread has not noticed yet.
    pub(crate) skipping: bool,
    /// That was because its client left, not because of the disk: those behind it still ask.
    pub(crate) left: bool,
    /// When the thread was last heard of.
    pub(crate) heard: Instant,
}

/// Which conversations are on disk; part of the worker's core, where room is made.
pub(crate) struct OnDisk {
    pub(crate) min_tokens: usize,
    /// Conversation and the length of the state that is there.
    pub(crate) saved: HashMap<u64, usize>,
    /// Lengths that could not be written; not tried again for [`REFUSED_FOR`].
    pub(crate) refused: HashMap<u64, usize>,
    /// Since when there are any.
    pub(crate) refused_since: Option<Instant>,
    /// Lengths that were on disk and had to go. They are written again only when their memory is
    /// needed: ahead of time two conversations could push each other out for ever.
    pub(crate) gone: HashMap<u64, usize>,
    /// The conversation whose memory is waited for.
    pub(crate) urgent: Option<u64>,
    /// Bytes of a page and of a state (0: none was read yet).
    pub(crate) page_bytes: u64,
    pub(crate) state_bytes: u64,
    /// Bytes written lately and the seconds they took. A single hard disk, until it is known.
    pub(crate) pace: (f64, f64),
}

/// How long what could not be written is left alone. Then the disk may have room again, or a new
/// day has begun.
const REFUSED_FOR: Duration = Duration::from_secs(3600);

impl OnDisk {
    /// A conversation could not be written at this length.
    pub(crate) fn refuse(&mut self, conv: u64, len: usize) {
        self.refused.insert(conv, len);
        self.refused_since.get_or_insert_with(Instant::now);
    }

    /// Lets everything be tried again that was refused long enough ago.
    pub(crate) fn forgive(&mut self) {
        if (self.refused_since).is_some_and(|since| since.elapsed() >= REFUSED_FOR) {
            self.refused.clear();
            self.refused_since = None;
        }
    }

    /// Whether a conversation with its last checkpoint at `len` should be written first.
    pub(crate) fn wants(&self, conv: u64, len: usize) -> bool {
        len >= self.min_tokens
            && self.saved.get(&conv) != Some(&len)
            && self.refused.get(&conv) != Some(&len)
    }

    /// The conversation was taken back to `len` tokens: what is known of a longer one is of
    /// another text from now on.
    pub(crate) fn cut(&mut self, conv: u64, len: usize) {
        for known in [&mut self.saved, &mut self.refused, &mut self.gone] {
            if known.get(&conv).is_some_and(|there| *there > len) {
                known.remove(&conv);
            }
        }
    }

    /// The files of `pages` pages and a state, and the seconds to write them, on the safe side.
    pub(crate) fn effort(&self, pages: usize) -> (f64, f64) {
        let bytes = (pages as u64 * self.page_bytes + self.state_bytes) as f64;
        (bytes, 1.25 * bytes * self.pace.1 / self.pace.0)
    }

    /// Of the conversations `open` (with their length) the one to write next if `left` seconds
    /// remain: one that will be whole by then, and of those the one that saves most reading for
    /// its bytes. Usually these are the last turns of one that is there already, in long
    /// conversations before short ones.
    pub(crate) fn best_before(
        &self,
        open: impl Iterator<Item = (u64, usize)>,
        page: usize,
        left: f64,
    ) -> Option<(u64, usize)> {
        /// A token after so many others takes twice as long to read as the first.
        const TWICE_AS_SLOW: f64 = 450_000.0;
        let mut best: Option<(f64, u64, usize)> = None;
        for (id, end) in open.filter(|(id, end)| self.wants(*id, *end)) {
            let there = self.saved.get(&id).map_or(0, |len| *len.min(&end));
            let (bytes, seconds) = self.effort(end / page - there / page);
            let depth = 1.0 + (there + end) as f64 / 2.0 / TWICE_AS_SLOW;
            let worth = (end - there) as f64 * depth / bytes.max(1.0);
            if seconds <= left && best.is_none_or(|b| (worth, b.1) > (b.0, id)) {
                best = Some((worth, id, end));
            }
        }
        best.map(|(_, id, end)| (id, end))
    }

    /// Notes what a record took. Old ones count less and less: a cache in between may be full.
    pub(crate) fn wrote(&mut self, work: &Traffic) {
        self.pace.0 = 0.9 * self.pace.0 + work.written as f64;
        self.pace.1 = 0.9 * self.pace.1 + work.write_s;
    }

    /// Whether to write it although nobody needs its memory yet.
    pub(crate) fn wants_early(&self, conv: u64, len: usize) -> bool {
        self.wants(conv, len) && self.gone.get(&conv) != Some(&len)
    }
}

impl<R> Disk<R> {
    /// Opens the shelf and starts its thread.
    pub(crate) fn start(
        mut config: ShelfConfig,
        page: usize,
        under_way: UnderWay,
    ) -> Result<Self, ShelfError> {
        config.page = page;
        let shelf = Shelf::open(config)?;
        if let Some(line) = not_read(&shelf) {
            note(&line);
        }
        let (orders, inbox) = channel();
        let (outbox, answers) = channel();
        let gate = Arc::new(Gate::new(under_way.back));
        let theirs = Arc::clone(&gate);
        let stage = stage::current();
        let thread = std::thread::Builder::new()
            .name("moe-shelf".into())
            .spawn(move || {
                stage::enter(stage);
                serve(shelf, &inbox, &outbox, &theirs);
                theirs.idle(true);
            })?;
        Ok(Disk {
            orders: Some(orders),
            kept: VecDeque::new(),
            away: under_way.away,
            answers,
            thread: Some(thread),
            saving: None,
            stale: 0,
            fetching: None,
            queue: VecDeque::new(),
            counters: DiskCounters::default(),
            gate,
            skipping: false,
            left: false,
            heard: Instant::now(),
        })
    }

    /// The next answer, if there is one.
    pub(crate) fn answer(&mut self) -> Option<Answer> {
        if let Some(stage) = stage::current() {
            self.play(&stage);
            if !stage.one_more_answer() {
                return None;
            }
        }
        let answer = self.answers.try_recv().ok()?;
        self.heard = Instant::now();
        if let Answer::Page(_, words) = &answer {
            self.gate.leave(bytes_of(words));
        }
        Some(answer)
    }

    /// Whether the thread has owed an answer nobody waits for longer than `silence`: the disk
    /// hangs. Nothing is asked of it until it is heard of again.
    pub(crate) fn hangs(&self, silence: Duration) -> bool {
        (self.stale > 0 || self.skipping) && self.heard.elapsed() > silence
    }

    /// How long nothing was heard although an answer is due.
    pub(crate) fn silent_for(&self) -> Duration {
        if self.owes() {
            self.heard.elapsed()
        } else {
            Duration::ZERO
        }
    }

    /// Asks for the pages of what was found.
    pub(crate) fn fetch(&mut self, conv: u64) {
        self.gate.stop(false);
        stage::at_disk(stage::AtDisk::Asks);
        self.send(Order::Fetch { conv });
    }

    /// Gives up what is being read; its last answer is still to come.
    pub(crate) fn skip(&mut self, left: bool) {
        self.skipping = true;
        self.left = left;
        self.gate.stop(true);
    }

    /// Whether an answer is due.
    fn owes(&self) -> bool {
        let saving = |s: &Saving| s.missing.is_none() || !s.under_way.is_empty() || s.state_sent;
        self.stale > 0
            || self.skipping
            || self.saving.as_ref().is_some_and(saving)
            || self
                .fetching
                .as_ref()
                .is_some_and(|f| f.len == 0 || f.begun)
    }

    pub(crate) fn send(&mut self, order: Order) {
        if !self.owes() {
            self.heard = Instant::now();
        }
        if stage::current().is_some() {
            self.kept.push_back(order);
        } else if let Some(orders) = &self.orders {
            // A thread that is gone answers nothing: `answers` reports it.
            let _ = orders.send(vec![order]);
        }
    }

    /// On a [`stage`]: gives the thread as many orders as the test allows, and lets it work until
    /// it waits again. What it answers then does not depend on how fast it is.
    fn play(&mut self, stage: &stage::Stage) {
        self.gate.quiet();
        let takes = stage.disk_takes(self.kept.len());
        if takes > 0
            && let Some(orders) = &self.orders
        {
            self.gate.idle(false);
            if orders.send(self.kept.drain(..takes).collect()).is_ok() {
                self.gate.quiet();
            }
        }
    }

    /// Gives up what is being written; its pages stay for the next time.
    pub(crate) fn leave(&mut self) {
        if let Some(s) = self.saving.take() {
            self.stale += s.under_way.len() + usize::from(s.missing.is_none() || s.state_sent);
            self.send(Order::Leave);
        }
    }

    /// Whether something is under way.
    pub(crate) fn busy(&self) -> bool {
        self.saving.is_some() || self.fetching.is_some() || !self.queue.is_empty()
    }
}

impl<R> Drop for Disk<R> {
    /// What is whole stays, what is not is given up. A disk that does not answer is not waited
    /// for: its thread ends with the process.
    fn drop(&mut self) {
        /// For the files under way, [`UnderWay::away`] at most.
        const LAST_FILES: Duration = Duration::from_millis(1500);
        let patience = LAST_FILES.saturating_sub(self.silent_for());
        let until = Instant::now() + patience.max(Duration::from_millis(100));
        self.leave();
        self.gate.stop(true);
        let staged = stage::current();
        if let Some(stage) = &staged {
            self.play(stage);
            if !self.kept.is_empty() {
                // It hangs. Its thread has nothing to do and ends all the same.
                stage.advance(patience);
            }
        }
        self.orders = None;
        loop {
            let left = match staged {
                Some(_) => Duration::from_secs(60),
                None => until.saturating_duration_since(Instant::now()),
            };
            match self.answers.recv_timeout(left) {
                Ok(_) => {}
                Err(RecvTimeoutError::Timeout) => return,
                Err(RecvTimeoutError::Disconnected) => break,
            }
        }
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// A line in the log, in the form of the server's. Numbers only, never anything of the text.
pub(crate) fn note(line: &serde_json::Value) {
    use std::io::Write as _;
    let _ = writeln!(std::io::stderr(), "{line}");
}

/// What the log says if some states could not be read at the start.
fn not_read(shelf: &Shelf) -> Option<serde_json::Value> {
    (shelf.unread() > 0).then(|| {
        json!({"event": "conversations_not_read", "level": "warn", "states": shelf.unread(),
            "reason": shelf.unread_because(), "next": "they stay and are tried again at the next start"})
    })
}

/// Says why something was not written or read; the same reason once an hour.
#[derive(Default)]
struct Reports(HashMap<String, Instant>);

impl Reports {
    fn say(&mut self, event: &str, error: &ShelfError) {
        let reason = error.to_string();
        let key = format!("{event} {reason}");
        let hour = Duration::from_secs(3600);
        if self.0.get(&key).is_some_and(|at| at.elapsed() < hour) {
            return;
        }
        if self.0.len() < 64 {
            self.0.insert(key, Instant::now());
        }
        note(&json!({"event": event, "level": "warn", "reason": reason}));
    }
}

fn wrote(before: Traffic, now: Traffic) -> Traffic {
    Traffic {
        written: now.written - before.written,
        write_s: now.write_s - before.write_s,
        ..Traffic::default()
    }
}

fn serve(mut shelf: Shelf, orders: &Receiver<Vec<Order>>, answers: &Sender<Answer>, gate: &Gate) {
    let mut reports = Reports::default();
    let mut writing: Option<(Point, Vec<u32>, Option<u64>)> = None;
    let mut found: Option<Point> = None;
    let mut waiting: VecDeque<Order> = VecDeque::new();
    // What the engine believes to be there: conversation and state.
    let mut known: HashMap<u64, Point> = HashMap::new();
    let mut planned = 0;
    let stage = stage::current();
    loop {
        if let Some(stage) = &stage {
            let owned = usize::from(writing.is_some()) + usize::from(found.is_some());
            stage.holds(shelf.held().saturating_sub(owned));
        }
        let order = match waiting.pop_front() {
            Some(order) => order,
            None => {
                gate.idle(true);
                match orders.recv() {
                    Ok(list) => waiting.extend(list),
                    Err(_) => return,
                }
                continue;
            }
        };
        let answer = match order {
            Order::Plan {
                conv,
                owner,
                tokens,
                alive,
            } => {
                known.retain(|id, _| alive.contains(id));
                planned = conv;
                let point = shelf.point_of(owner, &tokens);
                let there = shelf.has_point(&point.name);
                let missing = (0..point.pages.len())
                    .filter(|&i| !shelf.has_page(&point.pages[i]))
                    .collect();
                shelf.hold(&point);
                if there {
                    known.insert(conv, point.clone());
                }
                writing = Some((point, tokens, owner));
                Answer::Plan { missing, there }
            }
            Order::Page { index, words } => {
                let before = shelf.traffic();
                let result = match &writing {
                    Some((point, ..)) => shelf.put_page(&point.pages[index], &words).map(|_| ()),
                    // The plan failed before; this page was under way.
                    None => Err(ShelfError::Limit),
                };
                if let Err(e) = &result
                    && let Some((point, ..)) = writing.take()
                {
                    reports.say("conversation_not_saved", e);
                    shelf.release(&point.name);
                    shelf.drop_loose_pages();
                }
                Answer::Wrote {
                    good: result.is_ok(),
                    work: wrote(before, shelf.traffic()),
                }
            }
            Order::State { words } => {
                let before = shelf.traffic();
                let result = match writing.take() {
                    Some((point, tokens, owner)) => {
                        let result = shelf.put_point(&point, &words);
                        shelf.release(&point.name);
                        if result.is_ok() {
                            shelf.drop_superseded_of(owner, &point, &tokens);
                            known.insert(planned, point);
                        }
                        result
                    }
                    None => Err(ShelfError::Limit),
                };
                if let Err(e) = &result {
                    reports.say("conversation_not_saved", e);
                }
                Answer::Kept {
                    good: result.is_ok(),
                    work: wrote(before, shelf.traffic()),
                }
            }
            Order::Leave => {
                if let Some((point, ..)) = writing.take() {
                    shelf.release(&point.name);
                }
                continue;
            }
            Order::Find {
                owner,
                prompt,
                limit,
                above,
            } => {
                found = shelf
                    .best_of(owner, &prompt, limit)
                    .filter(|p| p.len > above);
                if let Some(point) = &found {
                    shelf.hold(point);
                }
                Answer::Found(found.as_ref().map_or(0, |p| p.len))
            }
            Order::Forget => {
                if let Some(point) = found.take() {
                    shelf.release(&point.name);
                }
                continue;
            }
            Order::Fetch { conv } => {
                let Some(point) = found.take() else {
                    // Somebody waits for an answer.
                    if answers.send(Answer::Failed).is_err() {
                        return;
                    }
                    continue;
                };
                let before = shelf.traffic();
                let mut good = true;
                for (i, name) in point.pages.iter().enumerate() {
                    match shelf.page(name) {
                        Ok(words) => {
                            if !gate.enter(bytes_of(&words)) {
                                good = false;
                                break;
                            }
                            if answers.send(Answer::Page(i, words)).is_err() {
                                return;
                            }
                        }
                        Err(e) => {
                            reports.say("conversation_not_fetched", &e);
                            good = false;
                            break;
                        }
                    }
                }
                let state = if good {
                    shelf.state(&point.name)
                } else {
                    Err(ShelfError::Damaged)
                };
                shelf.release(&point.name);
                match state {
                    Ok(words) => {
                        known.insert(conv, point);
                        let now = shelf.traffic();
                        let work = Traffic {
                            written: 0,
                            write_s: 0.0,
                            read: now.read - before.read,
                            read_s: now.read_s - before.read_s,
                            open_s: now.open_s - before.open_s,
                        };
                        Answer::State(words, work)
                    }
                    Err(_) => Answer::Failed,
                }
            }
        };
        // A damaged page may have been a part of others too.
        if matches!(
            answer,
            Answer::Wrote { .. } | Answer::Kept { .. } | Answer::Failed
        ) {
            let there = |point: &Point| shelf.has_point(&point.name);
            let gone: Vec<u64> = (known.iter())
                .filter(|(_, point)| !there(point))
                .map(|(id, _)| *id)
                .collect();
            if !gone.is_empty() {
                known.retain(|id, _| !gone.contains(id));
                if answers.send(Answer::Gone(gone)).is_err() {
                    return;
                }
            }
        }
        if answers.send(answer).is_err() {
            return;
        }
        // Someone waits for what is asked; writing can wait. What is asked stays in its order, and
        // `Forget` belongs to it: behind the next question it would take away its answer.
        waiting.extend(orders.try_iter().flatten());
        if let Some(i) = waiting
            .iter()
            .position(|o| matches!(o, Order::Find { .. } | Order::Fetch { .. } | Order::Forget))
            && let Some(first) = waiting.remove(i)
        {
            waiting.push_front(first);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const AHEAD: u64 = 1 << 20;

    #[test]
    fn a_disk_is_waited_for_as_long_as_reading_takes_longer() {
        let patience = Patience {
            silence: Duration::from_secs(30),
            per_token: 1e-3,
        };
        let s = Duration::from_secs;
        // 500,000 tokens are 500 s of reading. A tenth after 12 s: 108 s more.
        assert!(!patience.ends(50_000, 500_000, s(12), s(0)));
        // A hundredth after 12 s: 20 minutes more.
        assert!(patience.ends(5_000, 500_000, s(12), s(0)));
        // The beginning says nothing yet, and near the end it is not given up.
        assert!(!patience.ends(1, 500_000, s(9), s(0)));
        assert!(!patience.ends(400_000, 500_000, s(1000), s(0)));
        // Nothing at all.
        assert!(!patience.ends(0, 0, s(20), s(20)));
        assert!(patience.ends(0, 0, s(31), s(31)));
        assert!(patience.ends(499_000, 500_000, s(40), s(31)));
    }

    /// Sizes of `f32`: 5.9 MB for a page of 256 tokens, 32 MB for a state.
    #[test]
    fn before_the_end_comes_what_saves_most_and_will_be_whole() {
        let mut on_disk = OnDisk {
            min_tokens: 8192,
            saved: HashMap::from([(1, 490_000), (2, 60_000)]),
            refused: HashMap::new(),
            refused_since: None,
            gone: HashMap::new(),
            urgent: None,
            page_bytes: 5_900_000,
            state_bytes: 32_000_000,
            pace: (200e6, 1.0),
        };
        let mut open = vec![
            (1, 500_000),
            (2, 62_000),
            (3, 100_000),
            (4, 500_000),
            (5, 4000),
        ];
        let mut order = |on_disk: &OnDisk, mut left: f64| {
            let mut out = Vec::new();
            let mut rest = open.clone();
            while let Some((id, end)) = on_disk.best_before(rest.iter().copied(), 256, left) {
                let there = on_disk.saved.get(&id).copied().unwrap_or(0);
                left -= on_disk.effort(end / 256 - there / 256).1 / 1.25;
                rest.retain(|(other, _)| *other != id);
                out.push(id);
            }
            open.sort_unstable();
            out
        };
        // A single hard disk: only what was added to the two that are there.
        assert_eq!(order(&on_disk, 7.0), [1, 2]);
        // Several: a new one of 100,000 tokens as well, one of 500,000 never.
        on_disk.pace = (650e6, 1.0);
        assert_eq!(order(&on_disk, 7.0), [1, 3, 2]);
        assert_eq!(order(&on_disk, 0.05), [0u64; 0]);
        // The pace follows what is seen.
        for _ in 0..40 {
            on_disk.wrote(&Traffic {
                written: 5_900_000,
                write_s: 0.059,
                ..Traffic::default()
            });
        }
        let pace = on_disk.pace.0 / on_disk.pace.1;
        assert!((95e6..125e6).contains(&pace), "{pace}");
    }

    #[test]
    fn the_gate_counts_bytes_and_lets_one_record_through() {
        let gate = Arc::new(Gate::new(AHEAD));
        // Larger than all there is room for, but alone.
        assert!(gate.enter(2 * AHEAD));
        let theirs = Arc::clone(&gate);
        let waits = std::thread::spawn(move || theirs.enter(1));
        std::thread::sleep(Duration::from_millis(20));
        assert!(!waits.is_finished());
        gate.leave(2 * AHEAD);
        assert!(waits.join().unwrap());
        assert!(gate.enter(AHEAD - 1));
        let theirs = Arc::clone(&gate);
        let waits = std::thread::spawn(move || theirs.enter(1));
        gate.stop(true);
        assert!(!waits.join().unwrap(), "nobody wants more");
    }

    /// What was found first is not wanted any more, and the next question is there already: both
    /// are answered in the order they were asked, and asking for pages always has an answer.
    #[test]
    fn a_question_does_not_pass_the_word_that_ends_the_one_before() {
        let dir = std::env::temp_dir().join(format!("moe-disk-order-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut shelf = Shelf::open(ShelfConfig {
            dir: dir.clone(),
            keep: crate::shelf::Keep::Run,
            max_bytes: 1 << 24,
            max_bytes_per_day: 1 << 24,
            keep_free: 0,
            page: 2,
            origin: "x".into(),
        })
        .unwrap();
        for (tokens, words) in [([1, 2, 3], [7, 8]), ([4, 5, 6], [9, 10])] {
            let p = shelf.point(&tokens);
            shelf.hold(&p);
            shelf.put_page(&p.pages[0], &words).unwrap();
            shelf.put_point(&p, &[11]).unwrap();
            shelf.release(&p.name);
        }
        let find = |t: [u32; 3]| Order::Find {
            owner: None,
            prompt: t.to_vec(),
            limit: 3,
            above: 0,
        };
        let (orders, inbox) = channel();
        let (outbox, answers) = channel();
        // The thread was busy while these came.
        for order in [find([1, 2, 3]), Order::Forget, find([4, 5, 6])] {
            orders.send(vec![order]).unwrap();
        }
        let thread = std::thread::spawn(move || serve(shelf, &inbox, &outbox, &Gate::new(AHEAD)));
        let next = || answers.recv_timeout(Duration::from_secs(5)).ok();
        assert!(matches!(next(), Some(Answer::Found(3))));
        assert!(matches!(next(), Some(Answer::Found(3))));
        std::thread::sleep(Duration::from_millis(50));
        orders.send(vec![Order::Fetch { conv: 1 }]).unwrap();
        let page = next();
        assert!(
            matches!(&page, Some(Answer::Page(0, words)) if words[..] == [9, 10]),
            "the pages of the second one"
        );
        assert!(matches!(next(), Some(Answer::State(..))));
        // Nothing was found for this one: that has to be said, for somebody waits.
        orders.send(vec![Order::Fetch { conv: 2 }]).unwrap();
        assert!(matches!(next(), Some(Answer::Failed)));
        drop(orders);
        thread.join().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// What stays because it cannot be read now is told, or nobody would know why it is read again.
    #[cfg(unix)]
    #[test]
    fn states_that_cannot_be_read_at_the_start_are_told() {
        let dir = std::env::temp_dir().join(format!("moe-disk-unread-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let open = || {
            Shelf::open(ShelfConfig {
                dir: dir.clone(),
                keep: crate::shelf::Keep::Restarts,
                max_bytes: 1 << 24,
                max_bytes_per_day: 1 << 24,
                keep_free: 0,
                page: 2,
                origin: "x".into(),
            })
            .unwrap()
        };
        let mut shelf = open();
        let p = shelf.point(&[1]);
        shelf.put_point(&p, &[11]).unwrap();
        drop(shelf);
        assert_eq!(not_read(&open()), None);
        let files = std::fs::read_dir(&dir).unwrap().map(|f| f.unwrap().path());
        let head = files
            .into_iter()
            .find(|f| f.file_name().unwrap().to_string_lossy().starts_with("h-"));
        let head = head.unwrap();
        std::fs::remove_file(&head).unwrap();
        std::os::unix::fs::symlink(&head, &head).unwrap();
        let line = not_read(&open()).unwrap();
        assert_eq!(line["states"], 1);
        assert!(line["reason"].as_str().is_some_and(|r| !r.is_empty()));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A page two conversations share turns out to be damaged when one of them comes back. The other
    /// one is in memory and believed to be on disk: its memory would be given away for nothing.
    #[test]
    fn a_damaged_page_is_told_of_all_that_need_it() {
        let dir = std::env::temp_dir().join(format!("moe-disk-shared-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut shelf = Shelf::open(ShelfConfig {
            dir: dir.clone(),
            keep: crate::shelf::Keep::Run,
            max_bytes: 1 << 24,
            max_bytes_per_day: 1 << 24,
            keep_free: 0,
            page: 2,
            origin: "x".into(),
        })
        .unwrap();
        for tokens in [[1, 2, 3], [1, 2, 4]] {
            let p = shelf.point(&tokens);
            shelf.hold(&p);
            shelf.put_page(&p.pages[0], &[7, 8]).unwrap();
            shelf.put_point(&p, &[11]).unwrap();
            shelf.release(&p.name);
        }
        let (orders, inbox) = channel();
        let (outbox, answers) = channel();
        let thread = std::thread::spawn(move || serve(shelf, &inbox, &outbox, &Gate::new(AHEAD)));
        let next = || answers.recv_timeout(Duration::from_secs(5)).ok();
        let plan = Order::Plan {
            conv: 1,
            tokens: vec![1, 2, 3],
            owner: None,
            alive: vec![1],
        };
        orders.send(vec![plan]).unwrap();
        assert!(matches!(next(), Some(Answer::Plan { there: true, .. })));
        orders.send(vec![Order::Leave]).unwrap();
        for file in std::fs::read_dir(&dir).unwrap().map(|f| f.unwrap()) {
            if file.file_name().to_string_lossy().starts_with("p-") {
                std::fs::write(file.path(), "damaged").unwrap();
            }
        }
        let find = Order::Find {
            prompt: vec![1, 2, 4, 5],
            owner: None,
            limit: 3,
            above: 0,
        };
        orders.send(vec![find, Order::Fetch { conv: 2 }]).unwrap();
        assert!(matches!(next(), Some(Answer::Found(3))));
        assert!(matches!(next(), Some(Answer::Gone(convs)) if convs == [1]));
        assert!(matches!(next(), Some(Answer::Failed)));
        drop(orders);
        thread.join().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
