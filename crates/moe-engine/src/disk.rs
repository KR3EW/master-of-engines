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

use std::collections::{HashMap, VecDeque};
use std::sync::mpsc::{Receiver, Sender, SyncSender, channel, sync_channel};
use std::thread::JoinHandle;

use crate::shelf::{Point, Shelf, ShelfConfig, ShelfError};

/// Records on their way in one direction. A page of a large model has 6 MB.
pub(crate) const AHEAD: usize = 4;

/// Where finished conversations go when their memory is needed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiskOptions {
    /// The directory and its limits. The page and the origin are set by the engine and its
    /// caller.
    pub shelf: ShelfConfig,
    /// Conversations with fewer tokens are read again instead.
    pub min_tokens: usize,
}

pub(crate) enum Order {
    /// What of a conversation is missing on disk? Holds the state until `State` or `Leave`.
    Plan { tokens: Vec<u32> },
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
    /// Sends what `Find` found.
    Fetch,
    /// Does not want it.
    Forget,
}

pub(crate) enum Answer {
    /// The pages to write, in order; `there`: nothing is missing, the state neither.
    Plan { missing: Vec<usize>, there: bool },
    /// A page was written; `false`: the plan is over.
    Wrote(bool),
    /// The state was written, or not.
    Kept(bool),
    /// Tokens of the longest beginning (0: none).
    Found(usize),
    /// A page, in order.
    Page(usize, Vec<u32>),
    /// The state: everything has come.
    State(Vec<u32>),
    /// A record is damaged or gone.
    Failed,
}

/// A finished conversation on its way to the disk.
pub(crate) struct Saving {
    pub(crate) conv: u64,
    pub(crate) len: usize,
    /// Pages still to send; `None`: not planned yet.
    pub(crate) missing: Option<VecDeque<usize>>,
    /// Pages sent and not written yet.
    pub(crate) under_way: usize,
    pub(crate) state_sent: bool,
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
}

pub(crate) struct Disk<R> {
    orders: Option<Sender<Order>>,
    pub(crate) answers: Receiver<Answer>,
    thread: Option<JoinHandle<()>>,
    pub(crate) saving: Option<Saving>,
    /// Answers to a plan that was left; they mean nothing any more.
    pub(crate) stale: usize,
    pub(crate) fetching: Option<Fetching<R>>,
    /// Requests that may have a conversation on disk and wait for their turn to ask.
    pub(crate) queue: VecDeque<R>,
    pub(crate) counters: DiskCounters,
}

/// Which conversations are on disk; part of the worker's core, where room is made.
pub(crate) struct OnDisk {
    pub(crate) min_tokens: usize,
    /// Conversation and the length of the state that is there.
    pub(crate) saved: HashMap<u64, usize>,
    /// Lengths that could not be written; not tried again.
    pub(crate) refused: HashMap<u64, usize>,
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
}

impl<R> Disk<R> {
    /// Opens the shelf and starts its thread.
    pub(crate) fn start(mut config: ShelfConfig, page: usize) -> Result<Self, ShelfError> {
        config.page = page;
        let shelf = Shelf::open(config)?;
        let (orders, inbox) = channel();
        let (outbox, answers) = sync_channel(AHEAD);
        let thread = std::thread::Builder::new()
            .name("moe-shelf".into())
            .spawn(move || serve(shelf, &inbox, &outbox))?;
        Ok(Disk {
            orders: Some(orders),
            answers,
            thread: Some(thread),
            saving: None,
            stale: 0,
            fetching: None,
            queue: VecDeque::new(),
            counters: DiskCounters::default(),
        })
    }

    pub(crate) fn send(&self, order: Order) {
        if let Some(orders) = &self.orders {
            // A thread that is gone answers nothing: `answers` reports it.
            let _ = orders.send(order);
        }
    }

    /// Gives up what is being written; its pages stay for the next time.
    pub(crate) fn leave(&mut self) {
        if let Some(s) = self.saving.take() {
            self.stale += s.under_way + usize::from(s.missing.is_none() || s.state_sent);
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
        // The thread may be waiting to hand something over.
        while self.answers.recv().is_ok() {}
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn report(what: &str, error: &ShelfError) {
    use std::io::Write as _;
    let _ = writeln!(std::io::stderr(), "conversations on disk: {what}: {error}");
}

fn serve(mut shelf: Shelf, orders: &Receiver<Order>, answers: &SyncSender<Answer>) {
    let mut writing: Option<Point> = None;
    let mut found: Option<Point> = None;
    let mut waiting: VecDeque<Order> = VecDeque::new();
    loop {
        let order = match waiting.pop_front() {
            Some(order) => order,
            None => match orders.recv() {
                Ok(order) => order,
                Err(_) => return,
            },
        };
        let answer = match order {
            Order::Plan { tokens } => {
                let point = shelf.point(&tokens);
                let there = shelf.has_point(&point.name);
                let missing = (0..point.pages.len())
                    .filter(|&i| !shelf.has_page(&point.pages[i]))
                    .collect();
                shelf.hold(&point);
                writing = Some(point);
                Answer::Plan { missing, there }
            }
            Order::Page { index, words } => {
                let result = match &writing {
                    Some(point) => shelf.put_page(&point.pages[index], &words).map(|_| ()),
                    // The plan failed before; this page was under way.
                    None => Err(ShelfError::Limit),
                };
                if let Err(e) = &result
                    && let Some(point) = writing.take()
                {
                    report("not written", e);
                    shelf.release(&point.name);
                    shelf.drop_loose_pages();
                }
                Answer::Wrote(result.is_ok())
            }
            Order::State { words } => {
                let result = match writing.take() {
                    Some(point) => {
                        let result = shelf.put_point(&point, &words);
                        shelf.release(&point.name);
                        result
                    }
                    None => Err(ShelfError::Limit),
                };
                if let Err(e) = &result {
                    report("not written", e);
                }
                Answer::Kept(result.is_ok())
            }
            Order::Leave => {
                if let Some(point) = writing.take() {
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
            Order::Fetch => {
                let Some(point) = found.take() else {
                    continue;
                };
                let mut good = true;
                for (i, name) in point.pages.iter().enumerate() {
                    match shelf.page(name) {
                        Ok(words) => {
                            if answers.send(Answer::Page(i, words)).is_err() {
                                return;
                            }
                        }
                        Err(e) => {
                            report("not read", &e);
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
                    Ok(words) => Answer::State(words),
                    Err(_) => Answer::Failed,
                }
            }
        };
        if answers.send(answer).is_err() {
            return;
        }
        // Someone waits for what is asked; writing can wait.
        waiting.extend(orders.try_iter());
        if let Some(i) = waiting
            .iter()
            .position(|o| matches!(o, Order::Find { .. } | Order::Fetch))
            && let Some(first) = waiting.remove(i)
        {
            waiting.push_front(first);
        }
    }
}
