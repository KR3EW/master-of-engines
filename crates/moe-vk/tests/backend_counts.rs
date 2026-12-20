//! Counters of the Vulkan backend against the byte balance computed from
//! the arena and the router's choices: every dense trunk matrix once per
//! sub-pass, the routed experts once per item (an expert chosen by several
//! rows of a sub-pass is read once), the head when logits or draws are
//! asked for, indexer keys as the page tables say. Also: a pass is one
//! submission, and the dispatch table per step (printed with
//! `--nocapture`).
//!
//! Needs a device, `glslc` and `MOE_TINY_MODEL_DIR`; skips otherwise.

mod backend_support;

use std::collections::BTreeSet;

use backend_support::Checkpoint;
use moe_core::{Backend, PassOptions, Row, RowRequest};
use moe_vk::backend::{VkBackend, VkOptions};

fn tokens(seed: u64, n: usize) -> Vec<u32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % 262_144) as u32
        })
        .collect()
}

fn chain(conversation: u64, start: usize, toks: &[u32], logits: bool) -> Vec<RowRequest> {
    toks.iter()
        .enumerate()
        .map(|(i, t)| RowRequest {
            row: Row {
                conversation,
                position: (start + i) as u64,
                parent: (i > 0).then(|| i as u32 - 1),
            },
            token: *t,
            logits,
        })
        .collect()
}

fn placements(b: &VkBackend, keep: impl Fn(&str) -> bool) -> u64 {
    moe_vk::backend::arena_of(b)
        .plan()
        .placements()
        .iter()
        .filter(|p| keep(&p.name))
        .map(|p| p.bytes())
        .sum()
}

#[test]
fn counters_follow_the_byte_balance() {
    let test = "counters_follow_the_byte_balance";
    let opts = VkOptions {
        max_context: 4096,
        ..VkOptions::default()
    };
    let Some(mut b) = backend_support::backend(Checkpoint::TinyX32, test, opts) else {
        return;
    };
    let desc = b.desc().clone();
    for stage in [1u32, 2, 4, 8] {
        let table = b.dispatch_table(stage).unwrap();
        let total: usize = table.iter().map(|(_, n)| n).sum();
        println!("row stage {stage}: {total} recorded dispatches");
        if stage == 1 {
            for (label, n) in &table {
                println!("  {label:<40} {n}");
            }
        }
    }
    let trunk = placements(&b, |n| {
        n.starts_with("layers.") && !n.ends_with(".experts") && !n.ends_with(".idx_q")
    });
    let head = placements(&b, |n| n == "output");
    let es = b.model().moe.experts_shape();
    let w1 = u64::from(es.w2_code_offset()) * 4;
    let record = u64::from(es.record_words()) * 4;

    b.open(1).unwrap();
    let t = tokens(3, 40);
    let mtp = PassOptions { mtp_context: true };
    b.set_trace(true);
    // 40 rows: five sub-passes of eight.
    b.forward(&chain(1, 0, &t, false), &mtp).unwrap();
    b.commit(&(0..40).collect::<Vec<u32>>()).unwrap();
    let trace = b.take_trace();
    b.set_trace(false);
    let c = b.last.clone();
    println!("40 rows: {}", c.to_json());
    assert_eq!(c.subpasses, 5);
    assert_eq!(c.submissions, 5, "one submission per sub-pass");
    assert_eq!(
        c.trunk_bytes,
        5 * trunk,
        "every trunk matrix once per sub-pass"
    );
    assert_eq!(c.head_bytes, 0, "no logits asked for");
    assert!(c.mtp_bytes > 0);
    // Items: distinct experts per sub-pass and sublayer, from the router's
    // choices (the kernels count the trunk sublayers).
    let k = desc.moe.top_k;
    assert_eq!(trace.ints["mtp.router_topk"].len(), 39 * k);
    // The kernels count the trunk sublayers' items; the MTP block's are on top.
    let trunk_only: u64 = trace
        .ints
        .iter()
        .filter(|(k, _)| k.starts_with("router_topk."))
        .map(|(key, chosen)| {
            assert_eq!(chosen.len(), 40 * k, "{key}");
            chosen
                .chunks(8 * k)
                .map(|sub| sub.iter().collect::<BTreeSet<_>>().len() as u64)
                .sum::<u64>()
        })
        .sum();
    println!(
        "experts: {} items counted by the kernels, {trunk_only} from the choices",
        c.expert_items
    );
    assert_eq!(c.expert_items, trunk_only);
    assert!(c.expert_bytes >= trunk_only * w1);
    assert!(c.expert_bytes <= trunk_only * record);

    // One row with logits: one submission, the head once.
    b.forward(&chain(1, 40, &t[..1], true), &PassOptions::default())
        .unwrap();
    let c = b.last.clone();
    assert_eq!(c.submissions, 1);
    assert_eq!(c.head_bytes, head);
    assert_eq!(c.trunk_bytes, trunk);
    assert_eq!(c.host_read_bytes as usize % 4, 0);
    println!("1 row with logits: {}", c.to_json());
    b.commit(&[]).unwrap();

    // Long context: the indexer reads every committed key once per sub-pass.
    let long = tokens(9, 2100);
    b.open(2).unwrap();
    for (i, part) in long.chunks(64).enumerate() {
        b.forward(&chain(2, i * 64, part, false), &PassOptions::default())
            .unwrap();
        b.commit(&(0..part.len() as u32).collect::<Vec<u32>>())
            .unwrap();
    }
    b.forward(&chain(2, 2100, &t[..4], false), &PassOptions::default())
        .unwrap();
    let c = b.last.clone();
    println!("4 rows at 2100 context: {}", c.to_json());
    assert!(c.indexer_bytes > 0);
    assert_eq!(c.indexer_bytes, c.indexer_bytes_expected);
    let idx_q = placements(&b, |n| n.starts_with("layers.") && n.ends_with(".idx_q"));
    assert_eq!(
        c.trunk_bytes,
        trunk + idx_q,
        "the indexer query once when a row selects"
    );
    assert_eq!(c.submissions, 1);
}
