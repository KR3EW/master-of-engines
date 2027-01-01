//! Upkeep of the conversation memory between any two calls of the backend: it grows, goes back and
//! pages move while conversations write, draft, read prompts and come back from a disk. Whatever
//! still waits then (rows to commit, a prompt under way, a window that slides, a conversation that
//! is half filled) goes on as if nothing had happened, and a lack of memory is an answer that
//! leaves every conversation as it was. With the driver that computes nothing.
//!
//! Needs `MOE_TINY_MODEL_DIR` and no device; skips otherwise. `MOE_UPKEEP_SEEDS=A..B`: other runs.

use std::collections::BTreeMap;
use std::path::Path;

use moe_core::prefill::{PrefillRequest, PrefillTask};
use moe_core::{Backend as _, PassOptions, Row, RowRequest};
use moe_vk::backend::memory::{GrowOptions, Machine};
use moe_vk::backend::{VkBackend, VkCheckpoint, VkOptions};
use moe_vk::kvstore::StorePrecision;
use moe_vk::prefill::f16::attn::{Products, UnionOptions};

const RESERVE: u64 = 16 << 30;
const CONTEXT: u32 = 16_384;
const WINDOW: u32 = 1024;
const PASS: PassOptions = PassOptions { mtp_context: true };

fn open(dir: &Path, machine: Machine, format: StorePrecision, window: Option<u32>) -> VkBackend {
    let walk = moe_vk::device::WALK_DEVICES[0];
    moe_vk::null_driver::enable(walk);
    let mut options = VkOptions {
        max_context: CONTEXT,
        max_pass_rows: 32,
        prefill_chunk: 1024,
        record_sources: true,
        store_precision: format,
        device: moe_vk::DeviceConfig::for_test(64 << 20),
        prefill: moe_vk::prefill::run::PrefillOptions {
            attn_union: Some(UnionOptions {
                tile: 4,
                batch: 64,
                products: Products::Twin { tm: 64, tn: 64 },
            }),
            ..Default::default()
        },
        grow: Some(GrowOptions {
            tokens: 57_344,
            host_reserve: RESERVE,
            host_floor: RESERVE,
            classes: vec![4096, CONTEXT],
            segment_pages: 4,
            idle_release: None,
            draft_window: window,
            machine: Some(machine),
        }),
        ..VkOptions::default()
    };
    options.device.sparse_buffers = true;
    options.device.cache_walk =
        Some(moe_vk::device::WalkDevice::from_name(walk.name).expect("device"));
    options.hold(2, 1);
    options.max_conversations = 64;
    VkBackend::open(dir, options).expect("backend")
}

struct Dice(u64);

impl Dice {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) % n
    }
}

/// A conversation as it has to be.
struct Conv {
    len: u64,
    points: Vec<VkCheckpoint>,
    at: Vec<u64>,
}

/// A conversation that comes back: its tokens, pages and state.
struct Filling {
    id: u64,
    len: u64,
    pages: Vec<Vec<u32>>,
    state: Vec<u32>,
    next: usize,
}

struct Scene {
    vk: VkBackend,
    machine: Machine,
    segment: u64,
    dice: Dice,
    convs: BTreeMap<u64, Conv>,
    prompt: Option<(PrefillTask, u64)>,
    filling: Option<Filling>,
    next: u64,
    seen: BTreeMap<&'static str, u32>,
    log: Vec<String>,
}

fn words(len: u64) -> Vec<u32> {
    (0..len as u32).map(|i| 1000 + (i * 7) % 90_000).collect()
}

impl Scene {
    /// `None`: the memory was short, which is an answer.
    fn checked<T>(&mut self, what: &'static str, r: Result<T, moe_vk::Error>) -> Option<T> {
        self.log.push(what.into());
        match r {
            Ok(v) => {
                *self.seen.entry(what).or_default() += 1;
                Some(v)
            }
            Err(moe_vk::Error::NoRoom(_)) => {
                *self.seen.entry("short").or_default() += 1;
                None
            }
            Err(e) => panic!("{what}: {e}, after {:?}", self.last()),
        }
    }

    fn last(&self) -> &[String] {
        &self.log[self.log.len().saturating_sub(30)..]
    }

    /// Other programs come and go, and the backend looks after its memory.
    fn upkeep(&mut self) {
        if self.dice.below(3) == 0 {
            let segments = [4, 8, 12, 20, 60, 200][self.dice.below(6) as usize];
            self.machine.set(RESERVE + segments * self.segment);
        }
        let before = self.vk.memory_state().unwrap().returned;
        let done = match self.dice.below(6) {
            0 => self.vk.tend_memory(true).map(|_| ()),
            1 => self.vk.tend_memory(false).map(|_| ()),
            2 => self.vk.return_memory(),
            3 => self.vk.give_back(0),
            4 => self.vk.spare_buffers().map(|_| ()),
            _ => return,
        };
        self.checked("upkeep", done);
        if self.vk.memory_state().unwrap().returned > before {
            *self.seen.entry("returned").or_default() += 1;
        }
    }

    /// A conversation nobody reads into.
    fn any(&mut self) -> Option<u64> {
        let busy = self.prompt.as_ref().map(|p| p.0.conversation());
        let free: Vec<u64> = self
            .convs
            .keys()
            .copied()
            .filter(|c| Some(*c) != busy)
            .collect();
        (!free.is_empty()).then(|| free[self.dice.below(free.len() as u64) as usize])
    }

    fn write(&mut self) {
        // One or two conversations, a chain each.
        let mut rows = Vec::new();
        let mut kept = Vec::new();
        let mut chosen: Vec<(u64, u64)> = Vec::new();
        for _ in 0..1 + self.dice.below(2) {
            let Some(c) = self.any() else { return };
            let n = 1 + self.dice.below(4);
            let len = self.convs[&c].len;
            if chosen.iter().any(|(o, _)| *o == c) || len + n > u64::from(CONTEXT) {
                continue;
            }
            let keep = 1 + self.dice.below(n);
            for k in 0..n {
                let at = rows.len() as u32;
                rows.push(RowRequest {
                    row: Row {
                        conversation: c,
                        position: len + k,
                        parent: (k > 0).then(|| at - 1),
                    },
                    token: 1000 + k as u32,
                    logits: false,
                });
                if k < keep {
                    kept.push(at);
                }
            }
            chosen.push((c, keep));
        }
        let pass = self.vk.forward(&rows, &PASS);
        if self.checked("write", pass).is_none() {
            return;
        }
        self.upkeep();
        let r = self.vk.commit(&kept);
        assert!(
            self.checked("commit", r).is_some(),
            "rows that were computed have a place: {:?}",
            self.last()
        );
        for (c, keep) in chosen {
            self.convs.get_mut(&c).unwrap().len += keep;
        }
    }

    fn step(&mut self) {
        match self.dice.below(20) {
            0 | 1 if self.convs.len() < 6 => {
                let id = self.next;
                self.next += 1;
                let r = self.vk.open(id);
                if self.checked("open", r).is_some() {
                    let new = Conv {
                        len: 0,
                        points: Vec::new(),
                        at: Vec::new(),
                    };
                    self.convs.insert(id, new);
                }
            }
            2..=4 if self.prompt.is_none() => {
                let Some(c) = self.any() else { return };
                let n = [40, 300, 1500, 5000][self.dice.below(4) as usize];
                if self.convs[&c].len + n > u64::from(CONTEXT) {
                    return;
                }
                let r = self.vk.prefill_begin(PrefillRequest {
                    conversation: c,
                    tokens: words(n),
                    options: PASS,
                    checkpoints_at: Vec::new(),
                    outputs: Vec::new(),
                    chunk: 1024,
                });
                if let Some(task) = self.checked("prompt", r) {
                    self.prompt = Some((task, n));
                }
            }
            5..=9 => {
                let Some((mut task, n)) = self.prompt.take() else {
                    return;
                };
                let c = task.conversation();
                for _ in 0..1 + self.dice.below(40) {
                    let r = self.vk.prefill_step(&mut task);
                    let Some(step) = self.checked("prompt step", r) else {
                        // The conversation is as before.
                        return;
                    };
                    if step.done {
                        self.convs.get_mut(&c).unwrap().len += n;
                        *self.seen.entry("prompt read").or_default() += 1;
                        return;
                    }
                }
                if self.dice.below(12) == 0 {
                    let r = self.vk.prefill_abort(task);
                    self.checked("prompt stopped", r);
                    return;
                }
                self.prompt = Some((task, n));
            }
            10 => {
                let Some(c) = self.any() else { return };
                if self.convs[&c].len > 0 {
                    let steps = 1 + self.dice.below(3) as usize;
                    let r = self.vk.mtp_draft(c, 77, steps);
                    self.checked("draft", r);
                }
            }
            11 => {
                let Some(c) = self.any() else { return };
                let r = self.vk.checkpoint(c);
                if let Some(p) = self.checked("checkpoint", r) {
                    let conv = self.convs.get_mut(&c).unwrap();
                    conv.points.push(p);
                    conv.at.push(conv.len);
                }
            }
            12 => {
                let Some(c) = self.any() else { return };
                let conv = &self.convs[&c];
                let Some(p) = conv.points.last().cloned() else {
                    return;
                };
                let at = conv.at[conv.at.len() - 1];
                let r = self.vk.rollback(c, &p);
                if self.checked("rollback", r).is_some() {
                    self.convs.get_mut(&c).unwrap().len = at;
                }
            }
            13 if self.convs.len() < 6 => {
                let Some(c) = self.any() else { return };
                let id = self.next;
                self.next += 1;
                let r = self.vk.fork(c, id, None);
                if self.checked("fork", r).is_some() {
                    let new = Conv {
                        len: self.convs[&c].len,
                        points: Vec::new(),
                        at: Vec::new(),
                    };
                    self.convs.insert(id, new);
                }
            }
            14 => {
                let Some(c) = self.any() else { return };
                self.convs.remove(&c);
                let r = self.vk.close(c);
                self.checked("close", r);
            }
            15 if self.filling.is_none() => self.save(),
            16 | 17 => self.fill(),
            _ => self.write(),
        }
    }

    /// Reads a conversation as for a disk and begins a new one with it.
    fn save(&mut self) {
        let Some(c) = self.any() else { return };
        let len = self.convs[&c].len;
        if len < 300 {
            return;
        }
        let r = self.vk.checkpoint(c);
        let Some(point) = self.checked("checkpoint", r) else {
            return;
        };
        let mut pages = Vec::new();
        for page in 0..(len / 256) as usize {
            let r = self.vk.read_page(c, page);
            pages.push(self.checked("page read", r).unwrap().unwrap());
            self.upkeep();
        }
        let r = self.vk.read_state(c, &point);
        let state = self.checked("state read", r).unwrap().unwrap();
        let id = self.next;
        self.next += 1;
        let r = self.vk.fill_begin(id, &words(len));
        if self.checked("fill", r) == Some(true) {
            self.filling = Some(Filling {
                id,
                len,
                pages,
                state,
                next: 0,
            });
        }
    }

    fn fill(&mut self) {
        let Some(mut f) = self.filling.take() else {
            return;
        };
        if f.next < f.pages.len() {
            let r = self.vk.fill_page(f.id, f.next, &f.pages[f.next]);
            self.checked("page filled", r).unwrap();
            f.next += 1;
            self.filling = Some(f);
            return;
        }
        let r = self.vk.fill_end(f.id, &f.state);
        self.checked("filled", r).unwrap();
        let new = Conv {
            len: f.len,
            points: Vec::new(),
            at: Vec::new(),
        };
        self.convs.insert(f.id, new);
    }

    /// Every conversation has its length, and with memory it goes on.
    fn end(&mut self) {
        self.machine.set(RESERVE + 400 * self.segment);
        if let Some((task, _)) = self.prompt.take() {
            let r = self.vk.prefill_abort(task);
            self.checked("prompt stopped", r);
        }
        for (c, conv) in &self.convs {
            assert_eq!(
                self.vk.committed_len(*c),
                Some(conv.len),
                "{:?}",
                self.last()
            );
        }
        for _ in 0..12 {
            self.write();
        }
        for (c, conv) in &self.convs {
            assert_eq!(
                self.vk.committed_len(*c),
                Some(conv.len),
                "{:?}",
                self.last()
            );
        }
    }
}

#[test]
fn whatever_waits_goes_on_after_upkeep() {
    let Some(dir) = std::env::var_os("MOE_TINY_MODEL_DIR") else {
        eprintln!("SKIP whatever_waits_goes_on_after_upkeep: MOE_TINY_MODEL_DIR is not set");
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    let seeds = std::env::var("MOE_UPKEEP_SEEDS").unwrap_or("0..24".into());
    let (from, to) = seeds.split_once("..").expect("A..B");
    let mut seen: BTreeMap<&'static str, u32> = BTreeMap::new();
    for seed in from.parse::<u64>().unwrap()..to.parse().unwrap() {
        let machine = Machine::from(RESERVE + (64 << 30));
        let format = [StorePrecision::F32, StorePrecision::Fp8][(seed % 2) as usize];
        let window = (seed % 3 != 0).then_some(WINDOW);
        let mut vk = open(&dir, machine.clone(), format, window);
        vk.open(1000).unwrap();
        let state = vk.memory_state().unwrap();
        let segment = state.segment_bytes / (state.tokens / 1024).max(1);
        vk.close(1000).unwrap();
        println!("seed {seed}, {format:?}, window {window:?}");
        let mut scene = Scene {
            vk,
            machine,
            segment,
            dice: Dice(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            convs: BTreeMap::new(),
            prompt: None,
            filling: None,
            next: 1,
            seen: BTreeMap::new(),
            log: Vec::new(),
        };
        for _ in 0..500 {
            scene.step();
            scene.upkeep();
        }
        scene.end();
        for (k, n) in scene.seen {
            *seen.entry(k).or_default() += n;
        }
    }
    println!("{seen:?}");
    if std::env::var_os("MOE_UPKEEP_SEEDS").is_none() {
        for what in [
            "write",
            "draft",
            "prompt read",
            "prompt stopped",
            "rollback",
            "fork",
            "filled",
            "returned",
            "short",
        ] {
            assert!(seen.get(what).is_some_and(|n| *n >= 10), "{what}: {seen:?}");
        }
    }
}
