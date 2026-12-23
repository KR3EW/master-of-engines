//! Conversation memory that grows in segments gives the bits of the memory
//! that is planned for the longest context: across segments and context
//! classes, after a rollback, after other conversations closed and pages
//! moved, and after memory went back to the machine.
//!
//! Needs a device with sparse buffers, `glslc` and `MOE_TINY_MODEL_DIR`;
//! skips otherwise.

mod backend_support;

use backend_support::Checkpoint;
use moe_core::{Backend, PassOptions, Row, RowRequest};
use moe_vk::Error;
use moe_vk::backend::memory::GrowOptions;
use moe_vk::backend::{VkBackend, VkOptions};
use moe_vk::kvstore::StorePrecision;

fn growing(tokens: u32) -> GrowOptions {
    GrowOptions {
        tokens,
        host_reserve: 0,
        host_floor: 0,
        classes: vec![4096, 8192, 16_384]
            .into_iter()
            .filter(|c| *c <= tokens)
            .collect(),
        segment_pages: 4,
        idle_release: None,
        draft_window: None,
        machine: None,
    }
}

fn open(test: &str, grow: Option<GrowOptions>) -> Option<VkBackend> {
    open_with(test, grow, StorePrecision::F32, 32)
}

fn open_with(
    test: &str,
    grow: Option<GrowOptions>,
    store_precision: StorePrecision,
    prefill_threshold: u32,
) -> Option<VkBackend> {
    let mut opts = VkOptions {
        store_precision,
        prefill_threshold,
        max_context: 16_384,
        grow,
        ..VkOptions::default()
    };
    opts.device.sparse_buffers = true;
    backend_support::backend(Checkpoint::TinyX32, test, opts)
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

/// Reads or writes a chain of rows; hidden states of the last rows as bits.
fn feed(b: &mut VkBackend, c: u64, seed: u64, n: usize) -> Vec<u32> {
    let start = b.committed_len(c).expect("open");
    let rows: Vec<RowRequest> = tokens(seed, n)
        .into_iter()
        .enumerate()
        .map(|(i, token)| RowRequest {
            row: Row {
                conversation: c,
                position: start + i as u64,
                parent: (i > 0).then(|| i as u32 - 1),
            },
            token,
            logits: i + 1 == n,
        })
        .collect();
    let options = PassOptions { mtp_context: true };
    let out = b.forward(&rows, &options).expect("forward");
    let last = out.rows() - 1;
    let bits = out
        .hidden(last)
        .iter()
        .chain(out.logits(last).expect("logits"))
        .map(|x| x.to_bits())
        .collect();
    b.commit(&(0..n as u32).collect::<Vec<_>>())
        .expect("commit");
    bits
}

fn script(b: &mut VkBackend) -> Vec<Vec<u32>> {
    let mut out = Vec::new();
    b.open(1).unwrap();
    out.push(feed(b, 1, 1, 3000));
    out.push(feed(b, 1, 2, 3));
    let point = b.checkpoint(1).unwrap();
    // Over several segments and the first class.
    out.push(feed(b, 1, 3, 2500));
    out.push(feed(b, 1, 4, 1));
    b.rollback(1, &point).unwrap();
    out.push(feed(b, 1, 5, 500));
    b.open(2).unwrap();
    out.push(feed(b, 2, 6, 6000));
    b.open(3).unwrap();
    out.push(feed(b, 3, 7, 2900));
    b.fork(3, 4, None).unwrap();
    b.close(2).unwrap();
    let before = b.memory_state();
    b.give_back(0).unwrap();
    // The buffers for reading go and come back with the next prompt.
    b.release_prefill().unwrap();
    if let (Some(before), Some(after)) = (before, b.memory_state()) {
        assert!(after.returned >= 5, "{before:?} {after:?}");
        assert!(after.tokens < before.tokens, "{before:?} {after:?}");
        assert_eq!(after.prefill_context, 4096);
    }
    // Moved pages, shared pages, the write path and drafts.
    for (c, seed) in [(3, 8), (4, 9), (1, 10)] {
        out.push(feed(b, c, seed, 1));
        out.push(feed(b, c, seed + 20, 4));
        let draft = b.mtp_draft(c, 77, 2).unwrap();
        out.push(draft.tokens);
        out.push(feed(b, c, seed + 40, 1500));
    }
    for c in [1, 3, 4] {
        let s = b.export_state(c).unwrap();
        out.push(s.tokens.clone());
        out.push(vec![
            format!("{s:?}")
                .bytes()
                .fold(7u32, |h, x| h.wrapping_mul(16_777_619) ^ u32::from(x)),
        ]);
    }
    out
}

#[test]
fn growing_memory_gives_the_same_bits() {
    let name = "growing_memory_gives_the_same_bits";
    let Some(mut fixed) = open(name, None) else {
        return;
    };
    if !fixed.gpu().has_sparse_buffers() {
        eprintln!("SKIP {name}: no sparse buffers");
        return;
    }
    let want = script(&mut fixed);
    drop(fixed);
    let mut b = open(name, Some(growing(24_576))).expect("backend");
    let start = b.memory_state().unwrap();
    assert_eq!(start.tokens, 1024, "one segment at the start");
    let got = script(&mut b);
    assert_eq!(want.len(), got.len());
    for (i, (w, g)) in want.iter().zip(&got).enumerate() {
        assert!(w == g, "step {i} differs");
    }
    for c in [1, 3, 4] {
        b.close(c).unwrap();
    }
    b.give_back(0).unwrap();
    assert_eq!(b.memory_state().unwrap().tokens, 0);
    b.open(9).unwrap();
    feed(&mut b, 9, 1, 40);
}

/// All conversations together may hold more than the longest single one.
#[test]
fn the_total_is_apart_from_the_longest_conversation() {
    let name = "the_total_is_apart_from_the_longest_conversation";
    let two = GrowOptions {
        tokens: 16_384,
        ..growing(8192)
    };
    let Some(mut b) = open(name, Some(two)) else {
        return;
    };
    let mut bits = Vec::new();
    for c in 1..=2 {
        b.open(c).unwrap();
        bits.push(feed(&mut b, c, 1, 6000));
    }
    assert!(bits[0] == bits[1]);
    // One pass over both, wider than the longest conversation alone.
    let row = |c| RowRequest {
        row: Row {
            conversation: c,
            position: 6000,
            parent: None,
        },
        token: 9,
        logits: true,
    };
    let out = b
        .forward(&[row(1), row(2)], &PassOptions::default())
        .unwrap();
    assert_eq!(out.logits(0), out.logits(1));
    b.commit(&[0, 1]).unwrap();
    let one = b.forward(
        &[row(1)].map(|mut r| {
            r.row.position = 6001;
            r
        }),
        &PassOptions::default(),
    );
    assert!(one.is_ok());
    b.commit(&[0]).unwrap();
}

#[test]
fn a_full_memory_is_an_answer() {
    let name = "a_full_memory_is_an_answer";
    let Some(mut b) = open(name, None) else {
        return;
    };
    if !b.gpu().has_sparse_buffers() {
        eprintln!("SKIP {name}: no sparse buffers");
        return;
    }
    b.open(1).unwrap();
    let want = feed(&mut b, 1, 1, 5000);
    drop(b);
    let mut b = open(name, Some(growing(8192))).expect("backend");
    b.open(1).unwrap();
    assert!(feed(&mut b, 1, 1, 5000) == want);
    b.open(2).unwrap();
    assert!(!b.make_room(6000).unwrap());
    let rows: Vec<RowRequest> = (0..6000)
        .map(|i| RowRequest {
            row: Row {
                conversation: 2,
                position: i,
                parent: (i > 0).then(|| i as u32 - 1),
            },
            token: 5,
            logits: false,
        })
        .collect();
    let e = b.forward(&rows, &PassOptions::default()).unwrap_err();
    assert!(matches!(e, Error::NoRoom(_)), "{e}");
    // The long conversation goes, the short one fits.
    b.close(1).unwrap();
    assert!(b.make_room(5000).unwrap());
    assert!(feed(&mut b, 2, 1, 5000) == want);
}

/// The list of a tile and the places of its selections in it, over a
/// context longer than one bitmap window: against sets on the host. Rows
/// whose whole context is selected are covered by the short base.
#[test]
fn union_lists_over_several_windows() {
    use moe_vk::device::{BINDINGS, Cmd, GridSrc, PC_WORDS};
    use moe_vk::prefill::f16::attn::UnionKey;
    let name = "union_lists_over_several_windows";
    let shape = moe_vk::attn::AttnShape::NANO;
    let (rows, topk) = (8u32, shape.topk);
    let Some(b) = open(name, None) else { return };
    let cfg = b.gpu().config().clone();
    drop(b);
    let mut gpu = moe_vk::Gpu::new(cfg).expect("device");
    let mut kernels = moe_vk::Kernels::new(Some(std::env::temp_dir().join("moe-vk-test-cache")));
    let key = UnionKey {
        pad: 0,
        shape,
        tile: 4,
        batch: rows,
        context: 1 << 20,
    };
    // Without and with the membership bits.
    let mut pipes = Vec::new();
    for (id, glsl) in [key.union_glsl().unwrap(), key.union_own_glsl().unwrap()] {
        let words = kernels.compiler.spirv(&glsl).unwrap();
        pipes.push(gpu.pipeline(&id, &words).unwrap());
    }
    let own_words = key.u_cap() / 32;
    let tab = gpu
        .create_buffer(u64::from(key.tab_words() + rows * own_words) * 4)
        .unwrap();
    let aw = gpu.create_buffer(u64::from(rows * topk) * 4).unwrap();
    let ctl = gpu.create_buffer(64).unwrap();
    gpu.write_u32(ctl, 0, &[2, 1, 1, 0, 2, rows, 0, 0]).unwrap();
    let bases = [0u32, 2044, 131_068, 400_000, (1 << 20) - rows];
    for (base, own) in bases.into_iter().flat_map(|b| [(b, false), (b, true)]) {
        // Ascending distinct positions; the first and last of the context
        // and both sides of every window are among them.
        let mut sel = Vec::new();
        for r in 0..rows {
            let count = base + r + 1;
            let mut set = std::collections::BTreeSet::new();
            if count > topk {
                let edges = (0..8).flat_map(|w| [w << 17, (w << 17) + 131_071]);
                set.extend(edges.chain([count - 1]).filter(|p| *p < count));
                let mut s = u64::from(base) * 31 + u64::from(r / 2) + 1;
                while set.len() < topk as usize {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    set.insert((s % u64::from(count)) as u32);
                }
            } else {
                set.extend(0..count);
            }
            sel.push(set.into_iter().collect::<Vec<u32>>());
        }
        for (r, s) in sel.iter().enumerate() {
            gpu.write_u32(aw, (r * topk as usize) as u64, s).unwrap();
        }
        let mut pc = [0u32; PC_WORDS];
        pc[5] = base;
        pc[11] = rows;
        let mut buffers = [ctl; BINDINGS];
        buffers[1] = tab;
        buffers[2] = aw;
        let cmd = Cmd::Dispatch {
            pipeline: pipes[usize::from(own)],
            buffers,
            pc,
            grid: GridSrc::Fixed([1, 2, 1]),
        };
        gpu.run_once(&[vec![cmd]]).unwrap();
        for tile in 0..2usize {
            let part = &sel[tile * 4..tile * 4 + 4];
            let union: Vec<u32> = part
                .iter()
                .flatten()
                .copied()
                .collect::<std::collections::BTreeSet<u32>>()
                .into_iter()
                .collect();
            let head = gpu.read_u32(tab, tile as u64 * 4, 2).unwrap();
            assert_eq!(
                head,
                [union.len() as u32, 4 * shape.heads],
                "{base} tile {tile}"
            );
            let at = u64::from(key.tab_ul() + tile as u32 * key.u_cap());
            assert!(
                gpu.read_u32(tab, at, union.len()).unwrap() == union,
                "{base} list {tile}"
            );
            for (i, s) in part.iter().enumerate() {
                let want: Vec<u32> = s
                    .iter()
                    .map(|p| union.binary_search(p).unwrap() as u32)
                    .collect();
                let row = (tile * 4 + i) as u32;
                let got = gpu
                    .read_u32(tab, u64::from(key.tab_rk() + row * topk), s.len())
                    .unwrap();
                assert!(got == want, "{base} places of row {row}");
                if own {
                    let mut bits = vec![0u32; own_words as usize];
                    for r in want {
                        bits[(r / 32) as usize] |= 1 << (r % 32);
                    }
                    let at = u64::from(key.tab_words() + row * own_words);
                    let got = gpu.read_u32(tab, at, bits.len()).unwrap();
                    assert!(got == bits, "{base} membership of row {row}");
                }
            }
        }
    }
}

/// The block that proposes drafts sees only the last rows: hidden states and logits of the
/// model stay the same bits, through a rollback before what is held and through pages that were
/// read back; its drafts are those of a block that never saw the earlier rows.
#[test]
fn a_draft_window_changes_no_bit_of_the_model() {
    let name = "a_draft_window_changes_no_bit_of_the_model";
    let steps = |b: &mut VkBackend| {
        let mut out = Vec::new();
        b.open(1).unwrap();
        out.push(feed(b, 1, 1, 3000));
        let point = b.checkpoint(1).unwrap();
        for seed in 2..5 {
            out.push(feed(b, 1, seed, 2100));
            out.push(feed(b, 1, seed + 20, 3));
            b.mtp_draft(1, 77, 2).unwrap();
        }
        b.fork(1, 2, None).unwrap();
        out.push(feed(b, 2, 9, 700));
        b.rollback(1, &point).unwrap();
        out.push(feed(b, 1, 10, 5));
        b.mtp_draft(1, 77, 2).unwrap();
        out.push(feed(b, 1, 11, 1800));
        out
    };
    let Some(mut all) = open(name, Some(growing(24_576))) else {
        return;
    };
    if !all.gpu().has_sparse_buffers() {
        eprintln!("SKIP {name}: no sparse buffers");
        return;
    }
    let want = steps(&mut all);
    let whole = all.memory_state().unwrap();
    drop(all);
    let window = GrowOptions {
        draft_window: Some(2304),
        ..growing(24_576)
    };
    let mut b = open(name, Some(window)).expect("backend");
    let got = steps(&mut b);
    for (i, (w, g)) in want.iter().zip(&got).enumerate() {
        assert!(w == g, "step {i} differs");
    }
    let state = b.memory_state().unwrap();
    println!("bytes: {} of {}", state.segment_bytes, whole.segment_bytes);
    assert!(state.segment_bytes < whole.segment_bytes);
    // A page whose draft rows are gone goes to disk and back.
    let page = b.read_page(2, 0).unwrap().expect("a page");
    let last = b.read_page(2, 30).unwrap().expect("a page");
    b.fill_begin(3, &tokens(1, 31 * 256)).unwrap();
    b.fill_page(3, 0, &page).unwrap();
    b.fill_page(3, 30, &last).unwrap();
    assert!(b.read_page(3, 0).unwrap() == Some(page));
    assert!(b.read_page(3, 30).unwrap() == Some(last));
    b.close(3).unwrap();
}

/// Packed stores: the rows of the first attention layer, whose inputs do not depend on the
/// format, are those of `f32` stores rounded as the host rounds them. Reading a prompt stores
/// and computes the same bits as writing it row by row, and memory that grows, moves and goes
/// to disk changes none.
#[test]
fn packed_stores_round_like_the_host_and_read_as_they_write() {
    let name = "packed_stores_round_like_the_host_and_read_as_they_write";
    let Some(mut plain) = open(name, Some(growing(16_384))) else {
        return;
    };
    if !plain.gpu().has_sparse_buffers() {
        eprintln!("SKIP {name}: no sparse buffers");
        return;
    }
    plain.open(1).unwrap();
    feed(&mut plain, 1, 1, 2300);
    let exact = plain.export_state(1).unwrap().attn.swap_remove(0);
    drop(plain);
    for format in [StorePrecision::F16, StorePrecision::Fp8] {
        let mut b = open_with(name, Some(growing(16_384)), format, 32).expect("backend");
        b.open(1).unwrap();
        let read = feed(&mut b, 1, 1, 2300);
        let stored = b.export_state(1).unwrap();
        for (x, y, w) in [
            (&exact.k, &stored.attn[0].k, 256),
            (&exact.v, &stored.attn[0].v, 256),
            (&exact.ki, &stored.attn[0].ki, 128),
        ] {
            assert_eq!(x.len(), 2300 * w);
            for (t, (x, y)) in x.chunks(w).zip(y.chunks(w)).enumerate() {
                let want = moe_vk::store_format::round(format, x);
                let same = want.iter().zip(y).all(|(a, b)| a == b);
                assert!(same, "{format:?}: row {t} of width {w}");
            }
        }
        // The same tokens through the write path, a few rows at a time.
        let mut w = open_with(name, Some(growing(16_384)), format, 0).expect("backend");
        w.open(1).unwrap();
        let all = tokens(1, 2300);
        let mut written = Vec::new();
        for (i, part) in all.chunks(32).enumerate() {
            let rows: Vec<RowRequest> = part
                .iter()
                .enumerate()
                .map(|(k, token)| RowRequest {
                    row: Row {
                        conversation: 1,
                        position: (i * 32 + k) as u64,
                        parent: (k > 0).then(|| k as u32 - 1),
                    },
                    token: *token,
                    logits: i * 32 + k == 2299,
                })
                .collect();
            let out = w
                .forward(&rows, &PassOptions { mtp_context: true })
                .expect("forward");
            let last = out.rows() - 1;
            if rows[last].logits {
                let logits = out.logits(last).expect("logits");
                let all = out.hidden(last).iter().chain(logits);
                written = all.map(|x| x.to_bits()).collect();
            }
            w.commit(&(0..rows.len() as u32).collect::<Vec<_>>())
                .expect("commit");
        }
        assert!(read == written, "{format:?}: hidden states or logits");
        assert!(w.export_state(1).unwrap() == stored, "{format:?}: state");
        drop(w);
        // On with single rows, drafts, a copy and pages that move.
        let on = |b: &mut VkBackend, c: u64| {
            let mut out = vec![feed(b, c, 5, 1), feed(b, c, 6, 4)];
            out.push(b.mtp_draft(c, 77, 2).unwrap().tokens);
            out.push(feed(b, c, 7, 1500));
            out
        };
        b.open(2).unwrap();
        feed(&mut b, 2, 9, 5000);
        b.fork(1, 3, None).unwrap();
        let first = on(&mut b, 1);
        b.close(2).unwrap();
        b.give_back(0).unwrap();
        assert!(first == on(&mut b, 3), "{format:?}: after moving");
        let page = b.read_page(1, 2).unwrap().expect("a page");
        b.fill_begin(4, &tokens(1, 1024)).unwrap();
        b.fill_page(4, 2, &page).unwrap();
        assert!(b.read_page(4, 2).unwrap() == Some(page), "{format:?}: page");
    }
}
