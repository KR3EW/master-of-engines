//! The page tables made while the device computes (`ahead` = `tables`), in the whole backend: a
//! random run of drafts and passes gives what it gives without them, and nearly all tables are
//! made ahead. Every table that is taken is compared with one made in front of the pass (debug
//! builds). Needs `MOE_TINY_MODEL_DIR` and no device: the driver that computes nothing.

use moe_core::{Backend, DraftPick, DraftPicker, PassOptions, PickSpec, Row, RowRequest};
use moe_core::{WriteTimes, prefill::PrefillRequest};
use moe_sample::SamplerParams;
use moe_vk::backend::{VkBackend, VkOptions};
use moe_vk::device::{WALK_DEVICES, WalkDevice};
use moe_vk::kernel_choice::KernelTuning;
use moe_vk::null_driver;

const OPTIONS: PassOptions = PassOptions { mtp_context: true };

struct Coupled(SamplerParams);

impl DraftPicker for Coupled {
    fn pick(&mut self, _: u64, _: u64, _: &[f32]) -> Option<DraftPick> {
        None
    }
    fn sampling(&self, _: u64) -> Option<(SamplerParams, u64)> {
        Some((self.0.clone(), 5))
    }
}

struct Dice(u64);

impl Dice {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

fn open(dir: &std::ffi::OsStr, ahead: &str, join: bool) -> VkBackend {
    let mut options = VkOptions {
        max_context: 4096,
        max_conversations: 3,
        page_tokens: 64,
        // Every new pool buffer records the programs anew, which is all the time this takes.
        pages_per_buffer: 32,
        draft_shortlist: true,
        device: moe_vk::DeviceConfig::for_test(64 << 20),
        ..VkOptions::default()
    };
    // This driver runs no command, so also not the one that writes the end word.
    options.device.submission_guard = false;
    options.device.cache_walk = Some(WalkDevice::from_name(WALK_DEVICES[0].name).unwrap());
    // Given when it opens, as a server does it.
    let mut tuning = KernelTuning::for_device(WALK_DEVICES[0].name);
    for (key, name) in [("draft_rows", "one"), ("ahead", ahead)] {
        tuning.fast.insert(key.into(), name.into());
    }
    options.kernels = Some(tuning);
    let mut vk = VkBackend::open(std::path::Path::new(dir), options).unwrap();
    vk.set_draft_chain(true);
    vk.set_draft_shortlist_in_step(true);
    vk.set_join(join);
    vk
}

/// Everything a caller sees of a random run.
fn run(vk: &mut VkBackend, seed: u64, join: bool) -> (Vec<u64>, WriteTimes) {
    let params = SamplerParams::greedy();
    let mut d = Dice(seed);
    let mut seen = Vec::new();
    for id in 1..=2 {
        vk.open(id).unwrap();
        vk.set_draft_shortlist(id, &(0..4096).collect::<Vec<_>>());
        let mut task = vk
            .prefill_begin(PrefillRequest {
                conversation: id,
                tokens: (0..60 + id as u32 * 40).collect(),
                checkpoints_at: Vec::new(),
                outputs: Vec::new(),
                options: OPTIONS,
                chunk: 0,
            })
            .unwrap();
        while !vk.prefill_step(&mut task).unwrap().done {}
    }
    let mut id = 1;
    for _ in 0..200 {
        if d.below(40) == 0 {
            id = 3 - id;
        }
        let at = vk.committed_len(id).unwrap();
        let mut tokens = vec![d.below(4000) as u32];
        let depth = d.below(4) as usize;
        if depth > 0 {
            vk.expect_pair(d.below(5) > 0);
            let draft = vk
                .mtp_draft_with(id, tokens[0], depth, &mut Coupled(params.clone()))
                .unwrap();
            seen.extend(draft.tokens.iter().map(|t| u64::from(*t)));
            tokens.extend(draft.tokens);
            if d.below(6) == 0 {
                tokens.pop();
            }
        }
        let rows: Vec<RowRequest> = (0u32..)
            .zip(&tokens)
            .map(|(i, &token)| RowRequest {
                row: Row {
                    conversation: id,
                    position: at + u64::from(i),
                    parent: i.checked_sub(1),
                },
                token,
                logits: false,
            })
            .collect();
        let specs: Vec<_> = rows
            .iter()
            .map(|r| {
                Some(PickSpec {
                    params: &params,
                    seed: 5,
                    position: r.row.position + 1,
                })
            })
            .collect();
        let pass = vk.forward_picked(&rows, &specs, &OPTIONS).unwrap();
        for p in &pass.picks {
            seen.push(u64::from(p.as_ref().unwrap().as_ref().unwrap().token));
        }
        let kept = 1 + d.below(rows.len() as u64) as u32;
        vk.commit(&(0..kept).collect::<Vec<_>>()).unwrap();
        seen.push(vk.committed_len(id).unwrap());
        // What the tables say has to be read.
        seen.push(vk.last.indexer_bytes_expected);
        // Whether a pass joins its draft depends on how long they took, so this one may differ.
        if !join {
            seen.push(u64::from(vk.last.dispatches));
        }
    }
    (seen, vk.write_times())
}

#[test]
fn a_random_run_is_the_same_and_the_tables_are_there() {
    let Some(dir) = std::env::var_os("MOE_TINY_MODEL_DIR") else {
        eprintln!("SKIP: MOE_TINY_MODEL_DIR is not set");
        return;
    };
    null_driver::enable(WALK_DEVICES[0]);
    null_driver::take_submissions(null_driver::Answer::Done);
    for join in [false, true] {
        for seed in [11, 12] {
            let (want, off) = run(&mut open(&dir, "std", join), seed, join);
            let (got, on) = run(&mut open(&dir, "tables", join), seed, join);
            assert_eq!(want, got);
            println!("join {join}: {on:?}\n  without: {off:?}");
            assert_eq!((off.tables_ahead, off.tables_late), (0, 0));
            assert!(on.tables_ahead > 2 * on.tables_late, "{on:?}");
            assert_eq!((off.passes, off.drafts), (on.passes, on.drafts));
            // Nothing of it is lost: the marks cover the whole run.
            assert!(on.submissions >= on.passes && on.device_s > 0.0);
        }
    }
}
