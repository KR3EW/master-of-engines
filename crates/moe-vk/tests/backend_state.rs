//! State of the Vulkan backend: rows in a bundle give the bits of rows
//! computed alone, dropped rows leave no trace, continuing in parts, trees,
//! checkpoints and rollback, forks, and moving a conversation between this
//! backend and the reference backend.
//!
//! Needs a device, `glslc` and `MOE_TINY_MODEL_DIR`; skips otherwise.

mod backend_support;

use backend_support::Checkpoint;
use moe_core::{Backend, PassOptions, Row, RowRequest};
use moe_ref::{RefBackend, RefModel, WeightMode};
use moe_vk::backend::{VkBackend, VkOptions};

fn opts() -> VkOptions {
    VkOptions {
        max_context: 4096,
        // These tests compare the output of the MTP block on its context rows.
        mtp_context_output: true,
        ..VkOptions::default()
    }
}

fn open(test: &str) -> Option<VkBackend> {
    backend_support::backend(Checkpoint::TinyX32, test, opts())
}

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

fn req(conversation: u64, position: u64, parent: Option<u32>, token: u32) -> RowRequest {
    RowRequest {
        row: Row {
            conversation,
            position,
            parent,
        },
        token,
        logits: true,
    }
}

fn chain(conversation: u64, start: u64, toks: &[u32]) -> Vec<RowRequest> {
    toks.iter()
        .enumerate()
        .map(|(i, t)| {
            req(
                conversation,
                start + i as u64,
                (i > 0).then(|| i as u32 - 1),
                *t,
            )
        })
        .collect()
}

fn prefill(b: &mut impl Backend, conversation: u64, toks: &[u32]) {
    let start = b.committed_len(conversation).expect("open");
    let rows = chain(conversation, start, toks);
    b.forward(&rows, &PassOptions::default()).expect("forward");
    let all: Vec<u32> = (0..rows.len() as u32).collect();
    b.commit(&all).expect("commit");
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Hidden and logits of every row, as bits.
fn outputs(out: &moe_core::PassOutput) -> Vec<(Vec<u32>, Vec<u32>)> {
    (0..out.rows())
        .map(|r| (bits(out.hidden(r)), bits(out.logits(r).expect("logits"))))
        .collect()
}

#[test]
fn rows_in_a_bundle_equal_rows_alone() {
    let Some(mut b) = open("rows_in_a_bundle_equal_rows_alone") else {
        return;
    };
    for (c, n) in [(1u64, 5usize), (2, 9), (3, 1), (4, 13)] {
        b.open(c).unwrap();
        prefill(&mut b, c, &tokens(c, n));
    }
    let t = tokens(99, 8);
    // Chain of three in 1, a tree in 2 (root and two children), single rows in 3 and 4.
    let rows = vec![
        req(1, 5, None, t[0]),
        req(2, 9, None, t[1]),
        req(1, 6, Some(0), t[2]),
        req(2, 10, Some(1), t[3]),
        req(2, 10, Some(1), t[4]),
        req(3, 1, None, t[5]),
        req(1, 7, Some(2), t[6]),
        req(4, 13, None, t[7]),
    ];
    let bundle = outputs(&b.forward(&rows, &PassOptions::default()).unwrap());
    println!(
        "bundle of 8 rows: {} dispatches, {} submissions",
        b.last.dispatches, b.last.submissions
    );
    // Every row alone, with its path of parents as a chain in front of it.
    for (i, r) in rows.iter().enumerate() {
        let mut path = vec![i];
        let mut p = r.row.parent;
        while let Some(x) = p {
            path.push(x as usize);
            p = rows[x as usize].row.parent;
        }
        path.reverse();
        let alone: Vec<RowRequest> = path
            .iter()
            .enumerate()
            .map(|(k, idx)| RowRequest {
                row: Row {
                    parent: (k > 0).then(|| k as u32 - 1),
                    ..rows[*idx].row
                },
                ..rows[*idx]
            })
            .collect();
        // One row per pass for the last element: compute the ancestors first
        // in their own pass only when the path has them.
        let out = outputs(&b.forward(&alone, &PassOptions::default()).unwrap());
        assert_eq!(out.last().unwrap(), &bundle[i], "row {i}");
    }
    // Stage 1 alone, without parents at all.
    let single = outputs(&b.forward(&rows[5..6], &PassOptions::default()).unwrap());
    assert_eq!(single[0], bundle[5]);
}

/// Up to `topk` tokens of context every row reads all of them; from there on the index picks. A
/// bundle may have rows on both sides, and each has to answer as it does alone.
#[test]
fn a_bundle_across_the_start_of_the_index_equals_rows_alone() {
    let Some(mut b) = open("a_bundle_across_the_start_of_the_index") else {
        return;
    };
    let dir = Checkpoint::TinyX32.dir().expect("model");
    let mut r = RefBackend::new(RefModel::load(&dir, WeightMode::Fp8).unwrap());
    // Both checkpoints pick 2048. The rows have 2047 to 2054 tokens of context, their own included.
    let (first, last) = (2046usize, 2054usize);
    let toks = tokens(31, last);
    // The long beginning comes from the reference: the device would need hundreds of passes.
    r.open(1).unwrap();
    prefill(&mut r, 1, &toks[..first]);
    b.import_state(1, r.export_state(1).unwrap()).unwrap();
    drop(r);

    // Every row alone, committed one by one.
    b.fork(1, 2, None).unwrap();
    let mut alone = Vec::new();
    for at in first..last {
        let row = chain(2, at as u64, &toks[at..=at]);
        alone.extend(outputs(&b.forward(&row, &PassOptions::default()).unwrap()));
        b.commit(&[0]).unwrap();
    }
    b.close(2).unwrap();
    let equal = |got: Vec<(Vec<u32>, Vec<u32>)>, positions: &[usize], what: &str| {
        assert_eq!(got.len(), positions.len(), "{what}");
        for (row, (got, at)) in got.iter().zip(positions).enumerate() {
            let want = &alone[at - first];
            assert!(got.0 == want.0, "{what}: hidden of row {row} at {at}");
            assert!(got.1 == want.1, "{what}: logits of row {row} at {at}");
        }
    };

    // One conversation: chains of 2, 3, 4 and 8 rows from every beginning. Conversation 1 goes on
    // token by token; the lengths the pairs below need stay open as 10 to 14.
    for start in first..last - 1 {
        if start <= 2050 {
            b.fork(1, (10 + start - first) as u64, None).unwrap();
        }
        for n in [2usize, 3, 4, 8] {
            if start + n > last {
                continue;
            }
            let rows = chain(1, start as u64, &toks[start..start + n]);
            let out = b.forward(&rows, &PassOptions::default()).unwrap();
            let positions: Vec<usize> = (start..start + n).collect();
            equal(outputs(&out), &positions, &format!("{n} rows from {start}"));
            b.commit(&[]).unwrap();
        }
        prefill(&mut b, 1, &toks[start..=start]);
    }

    // Two conversations in turns, one of them behind the other.
    for (one, two) in [(2046usize, 2048usize), (2047, 2050), (2049, 2046)] {
        let (mut rows, mut positions) = (Vec::new(), Vec::new());
        for i in 0..4 {
            for start in [one, two] {
                let parent = (i > 0).then(|| rows.len() as u32 - 2);
                let at = start + i;
                let conversation = (10 + start - first) as u64;
                rows.push(req(conversation, at as u64, parent, toks[at]));
                positions.push(at);
            }
        }
        let out = b.forward(&rows, &PassOptions::default()).unwrap();
        equal(outputs(&out), &positions, &format!("{one} with {two}"));
        b.commit(&[]).unwrap();
    }

    // A tree: the second branch must not see the first.
    let (c, at) = (10, first as u64);
    let rows = [
        req(c, at, None, toks[first]),
        req(c, at + 1, Some(0), toks[first + 1] ^ 1),
        req(c, at + 1, Some(0), toks[first + 1]),
        req(c, at + 2, Some(1), toks[first + 2]),
        req(c, at + 2, Some(2), toks[first + 2]),
        req(c, at + 3, Some(4), toks[first + 3]),
    ];
    let out = outputs(&b.forward(&rows, &PassOptions::default()).unwrap());
    let own = [0usize, 2, 4, 5].map(|i| out[i].clone()).to_vec();
    equal(own, &[first, first + 1, first + 2, first + 3], "tree");
}

#[test]
fn dropped_rows_leave_no_trace_and_parts_equal_the_whole() {
    let Some(mut b) = open("dropped_rows_leave_no_trace") else {
        return;
    };
    let t = tokens(7, 40);
    b.open(1).unwrap();
    prefill(&mut b, 1, &t[..10]);
    let rows = chain(1, 10, &t[10..14]);
    let first = outputs(&b.forward(&rows, &PassOptions::default()).unwrap());
    b.commit(&[]).unwrap();
    // Something else in between, also dropped.
    b.forward(&chain(1, 10, &t[20..26]), &PassOptions::default())
        .unwrap();
    let again = outputs(&b.forward(&rows, &PassOptions::default()).unwrap());
    assert_eq!(first, again);
    // A long chain in one call (several sub-passes) equals the same tokens
    // in parts of 1, 3 and 7 rows.
    let whole = outputs(
        &b.forward(&chain(1, 10, &t[10..40]), &PassOptions::default())
            .unwrap(),
    );
    b.commit(&[]).unwrap();
    for part in [1usize, 3, 7] {
        b.open(100 + part as u64).unwrap();
        let c = 100 + part as u64;
        prefill(&mut b, c, &t[..10]);
        let mut got = Vec::new();
        for (k, piece) in t[10..40].chunks(part).enumerate() {
            let out = b
                .forward(
                    &chain(c, 10 + (k * part) as u64, piece),
                    &PassOptions::default(),
                )
                .unwrap();
            got.extend(outputs(&out));
            let all: Vec<u32> = (0..piece.len() as u32).collect();
            b.commit(&all).unwrap();
        }
        assert_eq!(got, whole, "parts of {part}");
        b.close(c).unwrap();
    }
    // Committing a prefix of a long call keeps exactly that prefix.
    b.forward(&chain(1, 10, &t[10..30]), &PassOptions::default())
        .unwrap();
    b.commit(&(0..13).collect::<Vec<u32>>()).unwrap();
    assert_eq!(b.committed_len(1), Some(23));
    let next = outputs(
        &b.forward(&chain(1, 23, &t[23..24]), &PassOptions::default())
            .unwrap(),
    );
    assert_eq!(next[0], whole[13]);
}

#[test]
fn checkpoints_roll_back_and_forks_continue_alike() {
    let Some(mut b) = open("checkpoints_roll_back") else {
        return;
    };
    let t = tokens(11, 30);
    b.open(1).unwrap();
    prefill(&mut b, 1, &t[..12]);
    let cp = b.checkpoint(1).unwrap();
    let state = b.export_state(1).unwrap();
    let want = outputs(
        &b.forward(&chain(1, 12, &t[12..14]), &PassOptions::default())
            .unwrap(),
    );
    b.commit(&[]).unwrap();
    prefill(&mut b, 1, &t[20..28]);
    assert_eq!(b.committed_len(1), Some(20));
    b.rollback(1, &cp).unwrap();
    assert_eq!(b.committed_len(1), Some(12));
    assert_eq!(b.export_state(1).unwrap(), state);
    let got = outputs(
        &b.forward(&chain(1, 12, &t[12..14]), &PassOptions::default())
            .unwrap(),
    );
    assert_eq!(got, want);
    // A second rollback to the same checkpoint works; forwards is refused.
    prefill(&mut b, 1, &t[12..14]);
    let later = b.checkpoint(1).unwrap();
    b.rollback(1, &cp).unwrap();
    assert!(b.rollback(1, &later).is_err());
    // Fork at the committed end and at a checkpoint.
    prefill(&mut b, 1, &t[12..16]);
    b.fork(1, 2, None).unwrap();
    b.fork(1, 3, Some(&cp)).unwrap();
    assert_eq!(b.export_state(2).unwrap(), b.export_state(1).unwrap());
    assert_eq!(b.export_state(3).unwrap(), state);
    let a = outputs(
        &b.forward(&chain(1, 16, &t[16..18]), &PassOptions::default())
            .unwrap(),
    );
    let f = outputs(
        &b.forward(&chain(2, 16, &t[16..18]), &PassOptions::default())
            .unwrap(),
    );
    assert_eq!(a, f);
    // Export and import into a fresh conversation continue with the same bits.
    let s = b.export_state(1).unwrap();
    b.import_state(9, s).unwrap();
    let g = outputs(
        &b.forward(&chain(9, 16, &t[16..18]), &PassOptions::default())
            .unwrap(),
    );
    assert_eq!(a, g);
    drop(later);
    drop(cp);
}

/// A conversation with copies of its own answers with the same bits as one that shares its
/// pages, also after the first one went on and was closed.
#[test]
fn own_copies_of_shared_pages_hold_the_same_state() {
    let Some(mut b) = open("own_copies_of_shared_pages_hold_the_same_state") else {
        return;
    };
    let toks = tokens(21, 700);
    b.open(1).unwrap();
    for part in toks.chunks(8) {
        prefill(&mut b, 1, part);
    }
    b.fork(1, 2, None).unwrap();
    let next = tokens(22, 4);
    let ask = |b: &mut VkBackend, c: u64| {
        let out = b
            .forward(&chain(c, 700, &next), &PassOptions::default())
            .unwrap();
        let out = outputs(&out);
        b.commit(&[]).unwrap();
        out
    };
    let shared = ask(&mut b, 2);
    b.separate(2).unwrap();
    prefill(&mut b, 1, &tokens(23, 8));
    b.close(1).unwrap();
    assert_eq!(ask(&mut b, 2), shared);
}

fn max_scaled(a: &[f32], b: &[f32]) -> f64 {
    let rms = (b.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / b.len() as f64).sqrt();
    a.iter()
        .zip(b)
        .map(|(x, y)| (f64::from(*x) - f64::from(*y)).abs())
        .fold(0.0, f64::max)
        / rms.max(1e-30)
}

#[test]
fn state_moves_between_this_backend_and_the_reference() {
    let Some(mut b) = open("state_moves_between_backends") else {
        return;
    };
    let dir = Checkpoint::TinyX32.dir().expect("model");
    let mut r = RefBackend::new(RefModel::load(&dir, WeightMode::Fp8).unwrap());
    let t = tokens(5, 40);
    let mtp = PassOptions { mtp_context: true };
    // Device -> reference.
    b.open(1).unwrap();
    b.forward(&chain(1, 0, &t[..20]), &mtp).unwrap();
    b.commit(&(0..20).collect::<Vec<u32>>()).unwrap();
    r.import_state(1, b.export_state(1).unwrap()).unwrap();
    let dv = b.forward(&chain(1, 20, &t[20..24]), &mtp).unwrap();
    let rv = r.forward(&chain(1, 20, &t[20..24]), &mtp).unwrap();
    for row in 0..4 {
        let s = max_scaled(dv.logits(row).unwrap(), rv.logits(row).unwrap());
        assert!(s < 2e-4, "row {row}: {s}");
        let s = max_scaled(dv.mtp_hidden(row).unwrap(), rv.mtp_hidden(row).unwrap());
        assert!(s < 2e-4, "mtp row {row}: {s}");
    }
    // Reference -> device.
    r.open(2).unwrap();
    r.forward(&chain(2, 0, &t[..20]), &mtp).unwrap();
    r.commit(&(0..20).collect::<Vec<u32>>()).unwrap();
    b.import_state(2, r.export_state(2).unwrap()).unwrap();
    let dv = b.forward(&chain(2, 20, &t[20..24]), &mtp).unwrap();
    let rv = r.forward(&chain(2, 20, &t[20..24]), &mtp).unwrap();
    for row in 0..4 {
        let s = max_scaled(dv.logits(row).unwrap(), rv.logits(row).unwrap());
        assert!(s < 2e-4, "row {row}: {s}");
    }
    b.commit(&[0, 1, 2, 3]).unwrap();
    let draft_d = b.mtp_draft(2, t[24], 3).unwrap();
    r.commit(&[0, 1, 2, 3]).unwrap();
    let draft_r = r.mtp_draft(2, t[24], 3).unwrap();
    assert_eq!(draft_d.tokens, draft_r.tokens);
    assert!(max_scaled(&draft_d.hidden, &draft_r.hidden) < 2e-4);
}
