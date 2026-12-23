//! The MTP block over context rows computes only what later drafts read (keys, values and
//! indexer keys) unless its output is asked for (`VkOptions::mtp_context_output`). Both ways
//! must leave the same keys behind: every draft reads the keys of all context rows, so the
//! drafts after every pass, the logits and the hidden states of both runs are compared bit for
//! bit.

mod backend_support;

use backend_support::{Checkpoint, Golden};
use moe_core::{Backend, PassOptions, Row, RowRequest};
use moe_vk::backend::{VkBackend, VkOptions};
use moe_vk::kernel_choice::KernelTuning;
use moe_vk::mathfn::same_bits;
use moe_vk::model::{LoadOptions, Precision};

/// Rows per pass: every row stage, 64 rows in all.
const PARTS: [usize; 17] = [8, 4, 2, 1, 8, 1, 2, 4, 3, 5, 7, 6, 1, 2, 4, 2, 4];

fn chain(start: usize, tokens: &[u32]) -> Vec<RowRequest> {
    tokens
        .iter()
        .enumerate()
        .map(|(i, &token)| RowRequest {
            row: Row {
                conversation: 1,
                position: (start + i) as u64,
                parent: (i > 0).then(|| i as u32 - 1),
            },
            token,
            logits: true,
        })
        .collect()
}

/// A draft: its hidden states and tokens.
type Draft = (Vec<f32>, Vec<u32>);

/// Logits and hidden states of every row, and the drafts after every pass.
fn run(b: &mut VkBackend, tokens: &[u32]) -> (Vec<f32>, Vec<Draft>) {
    let options = PassOptions { mtp_context: true };
    b.open(1).unwrap();
    let (mut values, mut drafts) = (Vec::new(), Vec::new());
    let mut at = 0;
    for size in PARTS {
        let rows = chain(at, &tokens[at..at + size]);
        let out = b.forward(&rows, &options).unwrap();
        for r in 0..out.rows() {
            values.extend_from_slice(out.hidden(r));
            values.extend_from_slice(out.logits(r).unwrap());
        }
        b.commit(&(0..size as u32).collect::<Vec<_>>()).unwrap();
        at += size;
        let d = b.mtp_draft(1, tokens[at % tokens.len()], 3).unwrap();
        drafts.push((d.hidden, d.tokens));
    }
    b.close(1).unwrap();
    (values, drafts)
}

fn check(checkpoint: Checkpoint, rows: bool) {
    let test = "the_mtp_keys_of_context_rows_are_those_of_the_full_block";
    // The context by kernels for the rows of each pass, on top of the tuning of the test.
    let tuning = |full: bool| {
        let mut t = KernelTuning::standard();
        if rows && !full {
            t.fast.insert("mtp_context".into(), "rows".into());
        }
        Some(t)
    };
    let opts = |full: bool| VkOptions {
        kernels: tuning(full),
        load: LoadOptions {
            precision: Precision::exact(),
            ..LoadOptions::default()
        },
        max_pass_rows: 64,
        mtp_context_output: full,
        ..VkOptions::default()
    };
    let Some(mut keys_only) = backend_support::backend(checkpoint, test, opts(false)) else {
        return;
    };
    if keys_only.desc().mtp.is_none() {
        eprintln!("{}: no MTP block", checkpoint.name());
        return;
    }
    let tokens = Golden::open(checkpoint).tokens("s64");
    let a = run(&mut keys_only, &tokens);
    drop(keys_only);
    let mut full = backend_support::backend(checkpoint, test, opts(true)).unwrap();
    let b = run(&mut full, &tokens);
    assert_eq!(a.0.len(), b.0.len());
    let differ =
        a.0.iter()
            .zip(&b.0)
            .filter(|(x, y)| !same_bits(**x, **y))
            .count();
    assert_eq!(differ, 0, "{}: logits and hidden states", checkpoint.name());
    for (i, (x, y)) in a.1.iter().zip(&b.1).enumerate() {
        assert_eq!(
            x.1,
            y.1,
            "{}: draft tokens after pass {i}",
            checkpoint.name()
        );
        assert!(
            x.0.len() == y.0.len() && x.0.iter().zip(&y.0).all(|(p, q)| same_bits(*p, *q)),
            "{}: draft hidden states after pass {i}",
            checkpoint.name()
        );
    }
    println!(
        "{}: {} drafts and {} values bit-identical with and without the MTP output of context rows",
        checkpoint.name(),
        a.1.len(),
        a.0.len()
    );
}

#[test]
fn the_mtp_keys_of_context_rows_are_those_of_the_full_block_on_tiny() {
    for rows in [false, true] {
        check(Checkpoint::Tiny, rows);
    }
}

#[test]
fn the_mtp_keys_of_context_rows_are_those_of_the_full_block_on_tiny_x32() {
    for rows in [false, true] {
        check(Checkpoint::TinyX32, rows);
    }
}
