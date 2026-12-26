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
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use serde_json::json;

use crate::shelf::{Point, Shelf, ShelfConfig, ShelfError, Traffic};

/// Most bytes on their way from the disk. In bytes, not pages: a page has 6 MB with one number
/// format and 1.5 MB with another, and the worker looks after them only between two submissions.
const AHEAD: u64 = 128 << 20;
/// Most bytes on their way to the disk.
pub(crate) const BEHIND: u64 = 32 << 20;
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
#[derive(Default)]
struct Gate {
    state: Mutex<(u64, bool)>,
    changed: Condvar,
}

impl Gate {
    /// Waits for room for `bytes`; a single record always has it. `false`: nobody wants more.
    fn enter(&self, bytes: u64) -> bool {
        let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let full = |s: &mut (u64, bool)| !s.1 && s.0 > 0 && s.0 + bytes > AHEAD;
        let mut state = self
            .changed
            .wait_while(state, full)
            .unwrap_or_else(PoisonError::into_inner);
        if !state.1 {
            state.0 += bytes;
        }
        !state.1
    }

    fn leave(&self, bytes: u64) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.0 = state.0.saturating_sub(bytes);
        self.changed.notify_all();
    }

    /// Ends the reading that is under way, or allows the next one.
    fn stop(&self, stop: bool) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.1 = stop;
        self.changed.notify_all();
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
}

pub(crate) enum Order {
    /// What of a conversation is missing on disk? Holds the state until `State` or `Leave`.
    /// `alive`: the conversations in memory; only of these [`Answer::Gone`] tells.
    Plan {
        conv: u64,
        tokens: Vec<u32>,
        alive: Vec<u64>,
    },
    /// A page of the conversation planned last.
    Page { index: usize, words: Vec<u32> },
    /// Its state; ends the plan.
    State { words: Vec<u32> },
    /// Ends the plan without a state.
    Leave,
    /// The longest beginning of `prompt[..limit]` that is there and longer than `above`.
    Find {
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
    Wrote { good: bool, written: u64 },
    /// The state was written, or not.
    Kept { good: bool, written: u64 },
    /// Tokens of the longest beginning (0: none).
    Found(usize),
    /// A page, in order.
    Page(usize, Vec<u32>),
    /// The state: everything has come, with this much work since the beginning.
    State(Vec<u32>, Traffic),
    /// A record is damaged or gone.
    Failed,
    /// The states of these conversations are not on disk any more: others needed the space, or a
    /// longer conversation with the same beginning replaced them. Comes before the answer to the
    /// order that did it.
    Gone(Vec<u64>),
}

/// A finished conversation on its way to the disk.
pub(crate) struct Saving {
    pub(crate) conv: u64,
    pub(crate) len: usize,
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
    pub(crate) fn new(conv: u64, len: usize) -> Self {
        Saving {
            conv,
            len,
            missing: None,
            under_way: VecDeque::new(),
            state_sent: false,
            begun: Instant::now(),
            pages: 0,
            bytes: 0,
        }
    }

    /// Whether so much is on its way that the next page has to wait.
    pub(crate) fn full(&self) -> bool {
        let bytes: u64 = self.under_way.iter().sum();
        bytes > 0 && bytes + self.under_way[0] > BEHIND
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
}

pub(crate) struct Disk<R> {
    orders: Option<Sender<Order>>,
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
    /// When the thread was last heard of.
    pub(crate) heard: Instant,
}

/// Which conversations are on disk; part of the worker's core, where room is made.
pub(crate) struct OnDisk {
    pub(crate) min_tokens: usize,
    /// Conversation and the length of the state that is there.
    pub(crate) saved: HashMap<u64, usize>,
    /// Lengths that could not be written; not tried again.
    pub(crate) refused: HashMap<u64, usize>,
    /// Lengths that were on disk and had to go. They are written again only when their memory is
    /// needed: ahead of time two conversations could push each other out for ever.
    pub(crate) gone: HashMap<u64, usize>,
    /// The conversation whose memory is waited for.
    pub(crate) urgent: Option<u64>,
}

impl OnDisk {
    /// Whether a conversation with its last checkpoint at `len` should be written first.
    pub(crate) fn wants(&self, conv: u64, len: usize) -> bool {
        len >= self.min_tokens
            && self.saved.get(&conv) != Some(&len)
            && self.refused.get(&conv) != Some(&len)
    }

    /// Whether to write it although nobody needs its memory yet.
    pub(crate) fn wants_early(&self, conv: u64, len: usize) -> bool {
        self.wants(conv, len) && self.gone.get(&conv) != Some(&len)
    }
}

impl<R> Disk<R> {
    /// Opens the shelf and starts its thread.
    pub(crate) fn start(mut config: ShelfConfig, page: usize) -> Result<Self, ShelfError> {
        config.page = page;
        let shelf = Shelf::open(config)?;
        let (orders, inbox) = channel();
        let (outbox, answers) = channel();
        let gate = Arc::new(Gate::default());
        let theirs = Arc::clone(&gate);
        let thread = std::thread::Builder::new()
            .name("moe-shelf".into())
            .spawn(move || serve(shelf, &inbox, &outbox, &theirs))?;
        Ok(Disk {
            orders: Some(orders),
            answers,
            thread: Some(thread),
            saving: None,
            stale: 0,
            fetching: None,
            queue: VecDeque::new(),
            counters: DiskCounters::default(),
            gate,
            skipping: false,
            heard: Instant::now(),
        })
    }

    /// The next answer, if there is one.
    pub(crate) fn answer(&mut self) -> Option<Answer> {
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
        self.send(Order::Fetch { conv });
    }

    /// Gives up what is being read; its last answer is still to come.
    pub(crate) fn skip(&mut self) {
        self.skipping = true;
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
        if let Some(orders) = &self.orders {
            // A thread that is gone answers nothing: `answers` reports it.
            let _ = orders.send(order);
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
    fn drop(&mut self) {
        self.orders = None;
        self.gate.stop(true);
        if self.hangs(Duration::from_secs(1)) {
            // It ends with the process.
            return;
        }
        // The thread may be waiting to hand something over.
        while self.answers.recv().is_ok() {}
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

fn serve(mut shelf: Shelf, orders: &Receiver<Order>, answers: &Sender<Answer>, gate: &Gate) {
    let mut reports = Reports::default();
    let mut writing: Option<(Point, Vec<u32>)> = None;
    let mut found: Option<Point> = None;
    let mut waiting: VecDeque<Order> = VecDeque::new();
    // What the engine believes to be there: conversation and state.
    let mut known: HashMap<u64, Point> = HashMap::new();
    let mut planned = 0;
    loop {
        let order = match waiting.pop_front() {
            Some(order) => order,
            None => match orders.recv() {
                Ok(order) => order,
                Err(_) => return,
            },
        };
        let answer = match order {
            Order::Plan {
                conv,
                tokens,
                alive,
            } => {
                known.retain(|id, _| alive.contains(id));
                planned = conv;
                let point = shelf.point(&tokens);
                let there = shelf.has_point(&point.name);
                let missing = (0..point.pages.len())
                    .filter(|&i| !shelf.has_page(&point.pages[i]))
                    .collect();
                shelf.hold(&point);
                if there {
                    known.insert(conv, point.clone());
                }
                writing = Some((point, tokens));
                Answer::Plan { missing, there }
            }
            Order::Page { index, words } => {
                let before = shelf.traffic().written;
                let result = match &writing {
                    Some((point, _)) => shelf.put_page(&point.pages[index], &words).map(|_| ()),
                    // The plan failed before; this page was under way.
                    None => Err(ShelfError::Limit),
                };
                if let Err(e) = &result
                    && let Some((point, _)) = writing.take()
                {
                    reports.say("conversation_not_saved", e);
                    shelf.release(&point.name);
                    shelf.drop_loose_pages();
                }
                Answer::Wrote {
                    good: result.is_ok(),
                    written: shelf.traffic().written - before,
                }
            }
            Order::State { words } => {
                let before = shelf.traffic().written;
                let result = match writing.take() {
                    Some((point, tokens)) => {
                        let result = shelf.put_point(&point, &words);
                        shelf.release(&point.name);
                        if result.is_ok() {
                            shelf.drop_superseded(&point, &tokens);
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
                    written: shelf.traffic().written - before,
                }
            }
            Order::Leave => {
                if let Some((point, _)) = writing.take() {
                    shelf.release(&point.name);
                }
                continue;
            }
            Order::Find {
                prompt,
                limit,
                above,
            } => {
                found = shelf.best(&prompt, limit).filter(|p| p.len > above);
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
        if matches!(answer, Answer::Wrote { .. } | Answer::Kept { .. }) {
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
        // Someone waits for what is asked; writing can wait.
        waiting.extend(orders.try_iter());
        if let Some(i) = waiting
            .iter()
            .position(|o| matches!(o, Order::Find { .. } | Order::Fetch { .. }))
            && let Some(first) = waiting.remove(i)
        {
            waiting.push_front(first);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn the_gate_counts_bytes_and_lets_one_record_through() {
        let gate = Arc::new(Gate::default());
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
}
