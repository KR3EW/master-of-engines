//! Every switch of the write path at the shape of the tiny model, on the driver that computes
//! nothing: passes of one to eight rows, drafts of one and two steps, drafts of several
//! conversations and a draft joined to its pass. A program refuses counts it was not recorded
//! for before anything runs, so this needs no device. The walks over the settings of a device
//! profile see the shape of the real model only, where other stages exist: the packed panel of
//! the draft head, for one.
//!
//! Needs `glslc` and `MOE_TINY_MODEL_DIR`; skips otherwise.

mod backend_support;

use backend_support::Checkpoint;
use moe_core::{Backend, DraftAsk, DraftPick, DraftPicker, PassOptions, PickSpec, Row, RowRequest};
use moe_sample::SamplerParams;
use moe_vk::backend::{VkBackend, VkOptions};
use moe_vk::device::{WALK_DEVICES, WalkDevice};
use moe_vk::kernel_choice::KernelTuning;

const OPTIONS: PassOptions = PassOptions { mtp_context: true };

struct Known(SamplerParams);

impl DraftPicker for Known {
    fn pick(&mut self, _: u64, _: u64, _: &[f32]) -> Option<DraftPick> {
        None
    }
    fn sampling(&self, c: u64) -> Option<(SamplerParams, u64)> {
        Some((self.0.clone(), c))
    }
}

fn tuning(fast: &serde_json::Value) -> KernelTuning {
    let v = serde_json::json!({"moe_kernel_tuning": 1, "fast": fast});
    KernelTuning::from_json(&v).unwrap()
}

fn open(fast: &serde_json::Value) -> Option<VkBackend> {
    moe_vk::null_driver::enable(WALK_DEVICES[0]);
    let mut options = VkOptions {
        max_context: 4096,
        max_conversations: 6,
        draft_shortlist: true,
        cost: moe_vk::CostModel {
            weight_bytes_per_s: 1e15,
            seconds_per_dispatch: 1e-12,
        },
        ..VkOptions::default()
    };
    // The layout of the experts these tunings read, not the one of the device's own.
    options.kernels = Some(tuning(fast));
    options.device.cache_walk = Some(WalkDevice::from_name(WALK_DEVICES[0].name).unwrap());
    let mut b = backend_support::backend(Checkpoint::TinyX32, "live_units", options)?;
    b.set_draft_chain(true);
    b.set_draft_shortlist_in_step(true);
    Some(b)
}

/// `chains` conversations with `length` rows each, one behind the other.
fn rows(b: &VkBackend, chains: u64, length: usize) -> Vec<RowRequest> {
    let mut out: Vec<RowRequest> = Vec::new();
    for c in 1..=chains {
        let at = b.committed_len(c).unwrap();
        for i in 0..length {
            out.push(RowRequest {
                row: Row {
                    conversation: c,
                    position: at + i as u64,
                    parent: (i > 0).then(|| out.len() as u32 - 1),
                },
                token: 1000 + i as u32,
                logits: false,
            });
        }
    }
    out
}

/// Everything the write path does, once for every number of rows and conversations.
fn write(b: &mut VkBackend) -> Result<(), String> {
    let text = |what: String| move |e: moe_vk::Error| format!("{what}: {e}");
    for c in 1..=4 {
        b.open(c).unwrap();
        // This driver always draws the token 0.
        b.set_draft_shortlist(c, &(0..1500 + c as u32).collect::<Vec<_>>());
    }
    let params = SamplerParams::greedy();
    for (chains, length) in [
        (1, 1),
        (1, 2),
        (1, 3),
        (1, 4),
        (1, 5),
        (1, 8),
        (2, 1),
        (2, 2),
        (3, 1),
        (4, 1),
        (4, 2),
    ] {
        let requests = rows(b, chains, length);
        let specs: Vec<_> = requests
            .iter()
            .map(|r| {
                Some(PickSpec {
                    params: &params,
                    seed: 1,
                    position: r.row.position + 1,
                })
            })
            .collect();
        let what = format!("{chains} x {length} rows");
        b.forward_picked(&requests, &specs, &OPTIONS)
            .map_err(text(what.clone()))?;
        b.commit(&(0..requests.len() as u32).collect::<Vec<_>>())
            .map_err(text(what.clone()))?;
        let mut whole = rows(b, chains, length);
        whole.iter_mut().for_each(|r| r.logits = true);
        b.forward(&whole, &OPTIONS).map_err(text(what.clone()))?;
        b.commit(&(0..whole.len() as u32).collect::<Vec<_>>())
            .map_err(text(what))?;
    }
    for c in 1..=4 {
        let requests = rows(b, 4, 1);
        b.forward(&requests, &OPTIONS)
            .map_err(text("a pass in front of a draft".into()))?;
        b.commit(&[0, 1, 2, 3])
            .map_err(text("a pass in front of a draft".into()))?;
        for steps in 1..=2 {
            b.mtp_draft_with(c, 7, steps, &mut Known(params.clone()))
                .map_err(text(format!("a draft of {steps} steps")))?;
        }
    }
    for users in 2..=4 {
        let asks: Vec<_> = (1..=users)
            .map(|c| DraftAsk {
                conversation: c,
                first_token: 7,
                steps: 1,
            })
            .collect();
        for sampler in [SamplerParams::greedy(), SamplerParams::default()] {
            let steps = b.grouped_drafts().1;
            b.mtp_draft_group(&asks, &mut Known(sampler))
                .map_err(text(format!("drafts of {users} conversations")))?;
            if b.drafts_together() > 1 && b.grouped_drafts().1 != steps + 1 {
                return Err(format!("drafts of {users} conversations: not in one step"));
            }
        }
    }
    Ok(())
}

/// Every name of every switch, with what it needs beside it.
fn tunings() -> Vec<serde_json::Value> {
    let mut out = Vec::new();
    for (key, names) in moe_vk::variant8::catalogue() {
        for name in names {
            // The packed panel exists at the width of the real model only.
            if key == "draft_panel" && name != "std" {
                continue;
            }
            let mut fast = serde_json::json!({"draft_rows": "one"});
            if key == "gdp_waves" {
                fast["gdp_input"] = "tile-any".into();
            }
            if key == "expert_start" {
                fast["decode_order"] = "wide".into();
            }
            fast[key] = name.clone().into();
            if fast["draft_rows"] != "one" {
                fast = serde_json::json!({ key: name });
            }
            // Drafts of several conversations go through other stages with every switch.
            if fast["draft_rows"] == "one" && key != "draft_group" {
                let mut both = fast.clone();
                both["draft_group"] = "together".into();
                out.push(both);
            }
            out.push(fast);
        }
    }
    out
}

#[test]
fn no_switch_counts_units_nothing_was_recorded_for() {
    let Some(mut usual) = open(&serde_json::json!({"draft_rows": "one"})) else {
        return;
    };
    let mut wrong = Vec::new();
    let all = tunings();
    for fast in &all {
        // One rounding per weight and the copies of the index keys are chosen when the model is
        // opened.
        let mut other = None;
        let at_start = |key: &str| fast.get(key).is_some_and(|v| v != "std");
        let b = if at_start("mul_add") || at_start("index_sieve") {
            other.insert(open(fast).unwrap())
        } else {
            usual.set_kernel_tuning(tuning(fast)).unwrap();
            &mut usual
        };
        for join in [false, true] {
            b.set_join(join);
            if let Err(e) = write(b) {
                wrong.push(format!("{fast}, join {join}: {e}"));
            }
            for c in 1..=4 {
                b.close(c).unwrap();
            }
        }
    }
    println!("live_units: {} choices of kernels", all.len());
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
