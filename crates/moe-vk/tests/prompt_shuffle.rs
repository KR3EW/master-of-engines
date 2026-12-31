//! Prompts read step by step between everything else a server does with its conversations, in an
//! order made by chance: given up in the middle, with checkpoints, shared beginnings, going back,
//! passes of other conversations, several prompts in a chunk and a machine without room. On the
//! driver that computes nothing: what is checked is what every conversation holds afterwards, and
//! that all pages and recurrent states are free again at the end. Once with memory that grows,
//! once with a fixed one, where several prompts share a chunk.
//!
//! Needs `MOE_TINY_MODEL_DIR`; skips otherwise. `MOE_SHUFFLE_ROUNDS` makes it longer.

mod backend_support;

use std::collections::BTreeMap;

use backend_support::Checkpoint;
use moe_core::prefill::PrefillTask;
use moe_core::{Backend, PassOptions, PrefillRequest, Row, RowRequest};
use moe_vk::Error;
use moe_vk::backend::memory::{GrowOptions, Machine, UNLIMITED};
use moe_vk::backend::{VkBackend, VkCheckpoint, VkOptions};
use moe_vk::device::{WALK_DEVICES, WalkDevice};
use moe_vk::kernel_choice::KernelTuning;

const OPTIONS: PassOptions = PassOptions { mtp_context: true };
const CHUNK: usize = 512;

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 20) as usize % n
    }
}

/// What a conversation has to hold.
#[derive(Default)]
struct Held {
    len: u64,
    points: Vec<(u64, VkCheckpoint)>,
}

/// The prompt being read.
struct Reading {
    conversation: u64,
    base: u64,
    end: u64,
    task: PrefillTask,
}

struct Stage {
    b: VkBackend,
    machine: Machine,
    held: BTreeMap<u64, Held>,
    reading: Option<Reading>,
    next: u64,
    rng: Rng,
    /// What happened, for the message of a failure; and how often.
    log: Vec<String>,
    seen: BTreeMap<&'static str, u32>,
}

fn open(blocks: bool, grows: bool) -> (VkBackend, Machine) {
    let machine = Machine::from(UNLIMITED);
    let plain = serde_json::json!({"moe_kernel_tuning": 1});
    let mut options = VkOptions {
        max_context: 8192,
        max_conversations: 6,
        max_checkpoints: 24,
        prefill_chunk: CHUNK as u32,
        blocks,
        reuse: true,
        record_sources: true,
        kernels: Some(KernelTuning::from_json(&plain).unwrap()),
        device: moe_vk::DeviceConfig::for_test(64 << 20),
        grow: grows.then(|| GrowOptions {
            tokens: 32_768,
            host_reserve: 0,
            host_floor: 0,
            classes: vec![2048, 4096, 8192],
            segment_pages: 4,
            idle_release: None,
            draft_window: None,
            machine: Some(machine.clone()),
        }),
        ..VkOptions::default()
    };
    options.prefill.tail_rows = 64;
    options.device.sparse_buffers = grows;
    options.device.cache_walk = Some(WalkDevice::from_name(WALK_DEVICES[0].name).unwrap());
    let dir = Checkpoint::TinyX32.dir().unwrap();
    (VkBackend::open(&dir, options).unwrap(), machine)
}

fn tokens(n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| 1000 + i * 7919 % 60_000).collect()
}

impl Stage {
    fn count(&mut self, what: &'static str) {
        *self.seen.entry(what).or_default() += 1;
    }

    /// Whether it worked; only a lack of room may be the reason if not.
    fn worked<T>(&mut self, what: &'static str, r: Result<T, Error>) -> Option<T> {
        match r {
            Ok(v) => {
                self.count(what);
                Some(v)
            }
            Err(Error::NoRoom(_)) => {
                self.log.push(format!("  no room: {what}"));
                self.count("no room");
                None
            }
            Err(e) => panic!("{what}: {e}\n{}", self.log.join("\n")),
        }
    }

    /// A conversation that is not being read.
    fn idle(&mut self) -> Option<u64> {
        let busy = self.reading.as_ref().map(|r| r.conversation);
        let all: Vec<u64> = (self.held.keys())
            .copied()
            .filter(|c| Some(*c) != busy)
            .collect();
        (!all.is_empty()).then(|| all[self.rng.below(all.len())])
    }

    fn length(&mut self) -> usize {
        const EDGES: [usize; 12] = [1, 15, 16, 17, 31, 32, 33, 512, 513, 576, 577, 1100];
        match self.rng.below(3) {
            0 => 1 + self.rng.below(900),
            _ => EDGES[self.rng.below(EDGES.len())],
        }
    }

    fn request(&mut self, conversation: u64, n: usize) -> PrefillRequest {
        let base = self.held[&conversation].len;
        let mut at: Vec<u64> = (0..self.rng.below(5))
            .map(|_| base + 1 + self.rng.below(n) as u64)
            .collect();
        at.sort_unstable();
        at.dedup();
        PrefillRequest {
            conversation,
            tokens: tokens(n),
            checkpoints_at: at,
            outputs: Vec::new(),
            options: OPTIONS,
            chunk: CHUNK,
        }
    }

    fn act(&mut self) {
        let act = self.rng.below(100);
        self.log.push(format!("act {act}"));
        match act {
            0..45 => self.step(),
            45..55 => {
                let (Some(c), None) = (self.idle(), &self.reading) else {
                    return;
                };
                let n = self.length();
                let base = self.held[&c].len;
                if base + n as u64 > 8192 {
                    return self.close(c);
                }
                let request = self.request(c, n);
                self.log.push(format!(
                    "  read {c}: {base}+{n} {:?}",
                    request.checkpoints_at
                ));
                let r = self.b.prefill_begin(request);
                if let Some(task) = self.worked("begin", r) {
                    self.reading = Some(Reading {
                        conversation: c,
                        base,
                        end: base + n as u64,
                        task,
                    });
                }
            }
            55..60 => {
                let Some(r) = self.reading.take() else { return };
                let len = self.b.prefill_abort(r.task).unwrap();
                self.count("abort");
                let held = self.held.get_mut(&r.conversation).unwrap();
                let last = held.points.iter().map(|p| p.0).max().unwrap_or(0);
                self.log
                    .push(format!("  gave up {} at {len}", r.conversation));
                assert!(len == r.base || len == last, "{}", self.log.join("\n"));
                held.len = len;
            }
            60..75 => self.pass(),
            75..80 => {
                let c = self.next;
                if self.held.len() < 6 {
                    let r = self.b.open(c);
                    if self.worked("open", r).is_some() {
                        self.next += 1;
                        self.held.insert(c, Held::default());
                    }
                }
            }
            80..85 => {
                if let Some(c) = self.idle() {
                    self.close(c);
                }
            }
            85..90 => {
                let Some(c) = self.idle() else { return };
                let points = self.held[&c].points.len();
                if points == 0 {
                    return;
                }
                let i = self.rng.below(points);
                let (len, point) = &self.held[&c].points[i];
                let len = *len;
                self.b.rollback(c, point).unwrap();
                self.log.push(format!("  {c} back to {len}"));
                self.count("back");
                let held = self.held.get_mut(&c).unwrap();
                held.len = len;
                held.points.retain(|p| p.0 <= len);
            }
            90..95 => {
                let to = self.next;
                let Some(from) = self.idle() else { return };
                if self.held.len() >= 6 {
                    return;
                }
                let r = self.b.fork(from, to, None);
                if self.worked("fork", r).is_some() {
                    self.log.push(format!("  {from} also as {to}"));
                    self.next += 1;
                    let len = self.held[&from].len;
                    let points = Vec::new();
                    self.held.insert(to, Held { len, points });
                }
            }
            _ if self.b.memory_state().is_none() => self.together(),
            95..97 => self.machine.set(self.machine.taken()),
            _ => self.machine.set(UNLIMITED),
        }
    }

    fn step(&mut self) {
        let Some(mut r) = self.reading.take() else {
            return;
        };
        let step = self.b.prefill_step(&mut r.task);
        let Some(step) = self.worked("step", step) else {
            // The prompt is given up as a whole, or as far as it got pass by pass.
            let len = self.b.prefill_abort(r.task).unwrap();
            let held = self.held.get_mut(&r.conversation).unwrap();
            let handed = held.points.iter().map(|p| p.0).max().unwrap_or(0);
            assert!(
                (r.base..r.end).contains(&len) || len == handed,
                "{}",
                self.log.join("\n")
            );
            held.len = len;
            held.points.retain(|p| p.0 <= len);
            return;
        };
        let held = self.held.get_mut(&r.conversation).unwrap();
        held.points.extend(step.checkpoints);
        if step.done {
            held.len = r.end;
            self.count("read");
        } else {
            self.reading = Some(r);
        }
    }

    /// Prompts of several conversations in one chunk: read to the end or given up.
    fn together(&mut self) {
        if self.reading.is_some() || self.held.len() < 2 {
            return;
        }
        let all: Vec<u64> = self.held.keys().copied().collect();
        let mut requests = Vec::new();
        for c in all {
            let n = 1 + self.rng.below(90);
            if self.held[&c].len + n as u64 + 32 <= 8192 && self.rng.below(4) > 0 {
                requests.push(self.request(c, n));
            }
        }
        if requests.len() < 2 {
            return;
        }
        let Some(mut tasks) = self.b.prefill_begin_joint(&requests).unwrap() else {
            return self.count("not together");
        };
        let mut steps = self.rng.below(40);
        loop {
            let done = self.b.prefill_step_joint(&mut tasks).unwrap();
            if done.iter().all(|s| s.done) {
                self.count("together");
                for (r, step) in requests.iter().zip(done) {
                    let held = self.held.get_mut(&r.conversation).unwrap();
                    held.len += r.tokens.len() as u64;
                    held.points.extend(step.checkpoints);
                    held.points.retain(|p| p.0 <= held.len);
                }
                return;
            }
            if steps == 0 {
                self.count("together, given up");
                for task in tasks {
                    let len = self.held[&task.conversation()].len;
                    assert_eq!(self.b.prefill_abort(task).unwrap(), len);
                }
                return;
            }
            steps -= 1;
        }
    }

    /// A pass of one conversation, of one row, of a few, or long enough for the prompt path;
    /// some of its rows stay.
    fn pass(&mut self) {
        let Some(c) = self.idle() else { return };
        // While a prompt is read, a long chain has no path to go.
        let most = if self.reading.is_some() { 8 } else { 130 };
        let n = 1 + self.rng.below(most);
        let base = self.held[&c].len;
        if base + n as u64 > 8192 {
            return self.close(c);
        }
        let rows: Vec<RowRequest> = (0..n as u32)
            .map(|i| RowRequest {
                row: Row {
                    conversation: c,
                    position: base + u64::from(i),
                    parent: i.checked_sub(1),
                },
                token: 1000 + i,
                logits: false,
            })
            .collect();
        let r = self.b.forward(&rows, &OPTIONS).map(|_| ());
        if self.worked("pass", r).is_none() {
            return;
        }
        let keep = self.rng.below(n + 1);
        self.log.push(format!("  pass {c}: {base}+{keep} of {n}"));
        let kept: Vec<u32> = (0..keep as u32).collect();
        self.b
            .commit(&kept)
            .unwrap_or_else(|e| panic!("commit: {e}\n{}", self.log.join("\n")));
        self.held.get_mut(&c).unwrap().len += keep as u64;
    }

    fn close(&mut self, c: u64) {
        self.b.close(c).unwrap();
        self.held.remove(&c);
        self.log.push(format!("  closed {c}"));
        self.count("close");
    }

    /// Every conversation has the length it should have.
    fn check(&self) {
        for (c, held) in &self.held {
            if self.reading.as_ref().is_some_and(|r| r.conversation == *c) {
                continue;
            }
            let len = self.b.committed_len(*c);
            assert_eq!(len, Some(held.len), "{c}\n{}", self.log.join("\n"));
        }
        let (beside, _) = self.b.prompt_reads_beside_its_own();
        assert_eq!(beside, 0, "{}", self.log.join("\n"));
    }

    /// Ends everything; pages in use and recurrent states with memory.
    fn end(&mut self) -> (u64, u32) {
        self.machine.set(UNLIMITED);
        if let Some(r) = self.reading.take() {
            self.b.prefill_abort(r.task).unwrap();
        }
        for c in std::mem::take(&mut self.held).into_keys() {
            self.b.close(c).unwrap();
        }
        // States dropped with their checkpoints come back with the next conversation.
        let c = self.next;
        self.next += 1;
        self.b.open(c).unwrap();
        let mut points = Vec::new();
        let fixed = self.b.memory_state().is_none();
        while fixed && let Ok(point) = self.b.checkpoint(c) {
            points.push(point);
        }
        self.b.close(c).unwrap();
        self.b.give_back(0).unwrap();
        match self.b.memory_state() {
            Some(m) => (m.tokens - m.free_tokens, m.states),
            None => (0, points.len() as u32),
        }
    }
}

#[test]
fn prompts_among_everything_else_leave_what_they_should() {
    if Checkpoint::TinyX32.dir().is_none() {
        return;
    }
    moe_vk::null_driver::enable(WALK_DEVICES[0]);
    let rounds = std::env::var("MOE_SHUFFLE_ROUNDS").ok();
    let rounds = rounds.map_or(24, |n| n.parse().unwrap());
    for (blocks, grows) in [(false, true), (true, true), (false, false)] {
        let (b, machine) = open(blocks, grows);
        let mut s = Stage {
            b,
            machine,
            held: BTreeMap::new(),
            reading: None,
            next: 1,
            rng: Rng(1),
            log: Vec::new(),
            seen: BTreeMap::new(),
        };
        let start = s.end();
        assert_eq!(start.0, 0);
        for round in 0..rounds {
            s.rng = Rng((round + 1u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            s.log = vec![format!("blocks {blocks}, grows {grows}, round {round}")];
            for _ in 0..400 {
                s.act();
                s.check();
            }
            assert_eq!(
                s.end(),
                start,
                "blocks {blocks}, grows {grows}, round {round}"
            );
        }
        println!(
            "prompt_shuffle: blocks {blocks}, grows {grows}, {rounds} rounds: {:?}",
            s.seen
        );
        let own = if grows {
            ["no room", "step"]
        } else {
            ["together", "together, given up"]
        };
        for what in ["read", "abort", "back", "fork", "pass"]
            .into_iter()
            .chain(own)
        {
            assert!(s.seen.contains_key(what), "never: {what}");
        }
    }
}
