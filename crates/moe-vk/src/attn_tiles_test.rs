//! The tables against the sorted maps they were made with before: word for word the same, whatever
//! happened to the conversations. The driver computes nothing; the page store is the real one.

use std::collections::{BTreeMap, HashSet};
use std::hint::black_box;
use std::time::Instant;

use super::super::early;
use super::*;
use crate::device::{DeviceConfig, WALK_DEVICES, WalkDevice};
use crate::kvstore::{StoreExport, StoreShape};

struct Dice(u64);
impl Dice {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = (self.0)
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) % n.max(1)
    }
    fn one_of<T: Copy>(&mut self, v: &[T]) -> T {
        v[self.below(v.len() as u64) as usize]
    }
}

/// How the tables were made up to version 0.2.3, with the sieve of 0.2.4.
fn before(
    l: &AttnLayout,
    store: &mut KvStore,
    pass: &PassLayout,
    src: &AttnSources,
) -> Result<PageTables> {
    let s = l.shape;
    let short = || Error::Plan("attention: the stages were built for a shorter context".into());
    let mut table = vec![0u32; l.pg() as usize];
    let mut parts: Vec<(u32, Vec<u32>)> = Vec::new();
    let (mut selecting, mut chunks, mut gather_bytes) = (0u32, 0u32, 0u64);
    let mut select_mask = vec![0u32; pass.groups.len()];
    for (r, row) in pass.rows.iter().enumerate() {
        let n = row.context();
        if n > l.scs() {
            return Err(Error::Range(format!(
                "attention: context of {n} tokens exceeds the capacity {}",
                l.scs()
            )));
        }
        let select = n > s.topk;
        let at = r * 16;
        table[at] = row.group;
        table[at + 1] = row.committed;
        table[at + 2] = row.path.len() as u32;
        table[at + 3] = u32::from(select);
        table[at + 4] = n.min(s.topk);
        table[at + 5] = n;
        table[at + 6] = r as u32;
        for (i, slot) in row.path.iter().enumerate() {
            table[at + 8 + i] = *slot;
        }
        if select {
            selecting += 1;
            chunks = chunks.max(n.div_ceil(l.page));
            select_mask[row.group as usize] |= 1 << r;
        }
        gather_bytes += u64::from(n.min(s.topk)) * u64::from(l.krec()) * 4;
    }
    let mut tiles: Vec<BTreeMap<(u32, u32, u32), u32>> = vec![BTreeMap::new(); src.buffers];
    let from = store.coarse_begin().filter(|_| src.sieve.is_some());
    let mut coarse: Vec<BTreeMap<(u32, u32), u32>> = vec![BTreeMap::new(); src.buffers];
    let mut pack: Vec<Vec<u32>> = vec![Vec::new(); src.buffers];
    let mut coarse_keys = 0u64;
    for (g, group) in pass.groups.iter().enumerate() {
        let mut list = Vec::with_capacity(group.pages.len() * 2);
        let full = &group.pages[..group.pages.len().min((group.committed / l.page) as usize)];
        let ready = full.iter().filter(|p| store.coarse_ready(**p)).count();
        let through = select_mask[g] != 0
            && from.is_some_and(|from| group.committed >= from)
            && ready as u64 * u64::from(l.page) >= u64::from(s.topk)
            && ready * 4 >= full.len() * 3;
        for (p, page) in group.pages.iter().enumerate() {
            let first = p as u32 * l.page;
            if first >= group.committed {
                break;
            }
            let (buf, slot) = store.locate(*page);
            list.extend([buf, slot * store.shape().kv_page_words()]);
            if select_mask[g] == 0 {
                continue;
            }
            let count = l.page.min(group.committed - first);
            if count == l.page {
                if through && store.coarse_ready(*page) {
                    let map = &mut coarse[buf as usize];
                    if !map.contains_key(&(slot, first)) {
                        coarse_keys += u64::from(l.page);
                    }
                    *map.entry((slot, first)).or_insert(0) |= select_mask[g];
                    continue;
                }
                let list = &mut pack[buf as usize];
                if from.is_some_and(|from| group.committed >= from)
                    && !store.coarse_ready(*page)
                    && list.len() < sieve::PACK_CAP as usize
                    && !list.contains(&slot)
                {
                    list.push(slot);
                    store.coarse_making(*page);
                }
            }
            *tiles[buf as usize].entry((slot, first, count)).or_insert(0) |= select_mask[g];
        }
        parts.push((l.pg() + g as u32 * l.max_pages * 2, list));
    }
    let live = pass.rows.len() as u32;
    let mut counts = vec![0u32; src.sources];
    counts[src.src_rows] = live;
    counts[src.src_chunks] = src.block_pages.map_or(0, |b| chunks.div_ceil(b));
    counts[src.src_pending] = if selecting > 0 { live } else { 0 };
    let most = tiles.iter().map(BTreeMap::len).max().unwrap_or(0);
    let most = most.max(coarse.iter().map(BTreeMap::len).max().unwrap_or(0));
    if chunks > src.chunk_cap || most > src.tile_cap as usize {
        return Err(short());
    }
    let mut expected = 0u64;
    for (b, list) in tiles.iter().enumerate() {
        let mut out = Vec::with_capacity(list.len() * 4);
        for ((slot, first, count), mask) in list {
            out.extend([slot * store.shape().idx_page_words(), *count, *first, *mask]);
            expected += u64::from(*count);
        }
        parts.push((l.tl() + b as u32 * src.tile_cap * 4, out));
        counts[src.src_tiles[b]] = list.len() as u32;
    }
    let mut pending = vec![0u32; (RMAX * 4) as usize];
    for (r, row) in pass.rows.iter().enumerate() {
        if row.context() > s.topk {
            pending[r * 4 + 1] = row.path.len() as u32;
            pending[r * 4 + 2] = row.committed;
            pending[r * 4 + 3] = 1 << r;
            expected += row.path.len() as u64;
        }
    }
    parts.push((l.tl() + src.buffers as u32 * src.tile_cap * 4, pending));
    if let Some(v) = &src.sieve {
        let any = coarse.iter().any(|c| !c.is_empty());
        for (b, (map, pack)) in coarse.iter().zip(pack).enumerate() {
            counts[v.src_tiles[b]] = map.len() as u32;
            counts[v.src_pack[b]] = pack.len() as u32;
            let words = map.iter().flat_map(|((s, f), m)| [*s, 0, *f, *m]).collect();
            parts.push((v.table + b as u32 * src.tile_cap * 4, words));
            let lists = v.table + src.buffers as u32 * src.tile_cap * 4;
            parts.push((lists + b as u32 * sieve::PACK_CAP, pack));
        }
        counts[v.src_rows] = if any { live } else { 0 };
    }
    parts.push((0, table));
    Ok(PageTables {
        parts,
        prepared: AttnPrepared {
            counts,
            selecting,
            indexer_bytes_expected: expected * u64::from(l.irec()) * 4,
            coarse_keys,
            gather_bytes,
        },
    })
}

fn sources(l: &AttnLayout, store: &KvStore, tile_cap: u32) -> AttnSources {
    let n = store.buffers();
    let sieve = store.has_coarse().then(|| sieve::SieveSources {
        table: l.tl() + (n as u32 * tile_cap + RMAX) * 4,
        src_rows: 3 + n,
        src_pack: (4 + n..4 + 2 * n).collect(),
        src_tiles: (4 + 2 * n..4 + 3 * n).collect(),
    });
    AttnSources {
        buffers: n,
        dense: Vec::new(),
        dense_qi: Vec::new(),
        src_rows: 0,
        src_pending: 1,
        src_chunks: 2,
        block_pages: Some(4),
        tile_cap,
        chunk_cap: l.max_pages,
        src_tiles: (3..3 + n).collect(),
        sieve,
        sources: 4 + 3 * n,
    }
}

fn layout(max_pages: u32) -> AttnLayout {
    AttnLayout {
        shape: AttnShape::NANO,
        page: 256,
        max_pages,
        stage: 8,
        store: StorePrecision::F32,
    }
}

fn device() -> Gpu {
    crate::null_driver::enable(WALK_DEVICES[0]);
    let mut gpu = Gpu::new(DeviceConfig {
        cache_walk: Some(WalkDevice::from_name(WALK_DEVICES[0].name).unwrap()),
        ..Default::default()
    })
    .unwrap();
    gpu.begin_cache_walk().unwrap();
    gpu
}

fn new_store(gpu: &mut Gpu, pages_per_buffer: u32, coarse_from: Option<u32>) -> KvStore {
    let shape = StoreShape {
        key_dim: AttnShape::NANO.head_dim,
        idx_dim: AttnShape::NANO.idx_dim,
        page_tokens: 256,
        pages_per_buffer,
        max_rows: RMAX,
        precision: StorePrecision::F32,
    };
    let mut store = KvStore::new(gpu, shape).unwrap();
    if let Some(from) = coarse_from {
        store.keep_coarse(gpu, from).unwrap();
    }
    store
}

/// Plans a pass and compares its tables; returns them.
fn compare(
    gpu: &Gpu,
    store: &mut KvStore,
    l: &AttnLayout,
    rows: &[StoreRow],
    tile_cap: u32,
) -> Option<PageTables> {
    let src = sources(l, store, tile_cap);
    let pass = store.plan_pass(rows).unwrap().clone();
    let old = before(l, &mut store.clone(), &pass, &src);
    let new = page_tables(l, gpu, store, &pass, &src);
    match (old, new) {
        (Ok(old), Ok(new)) => {
            assert_eq!(old, new);
            Some(new)
        }
        (Err(old), Err(new)) => {
            assert_eq!(old.to_string(), new.to_string());
            None
        }
        (old, new) => panic!("before: {old:?}\nnow: {new:?}"),
    }
}

/// The driver is chosen for a whole process: the test runs again in one of its own.
fn alone(name: &str) -> bool {
    if std::env::var_os("MOE_TEST_TILES").is_some() {
        return true;
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", &format!("attn::tiles::tests::{name}")])
        .args(["--nocapture", "--include-ignored"])
        .env("MOE_TEST_TILES", "1")
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&output.stdout);
    let errors = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{text}{errors}");
    assert!(text.contains("1 passed"), "{text}");
    print!("{text}");
    false
}

#[test]
fn a_list_is_the_map_it_replaces() {
    let mut d = Dice(3);
    for case in 0..5000 {
        let (mut list, mut map) = (Tiles::default(), BTreeMap::new());
        // Few places: many come again, next to each other and far apart.
        let places = d.one_of(&[1, 3, 40]);
        for i in 0..d.below(60) {
            let up = if case % 3 == 0 { i as u32 } else { 0 };
            let place = (
                up + d.below(places) as u32,
                d.below(3) as u32 * 256,
                d.one_of(&[0, 7, 256]),
            );
            let mask = 1 << d.below(8);
            list.add(place, mask);
            *map.entry(place).or_insert(0) |= mask;
        }
        list.settle();
        let words: Vec<u32> = (map.iter())
            .flat_map(|((s, f, c), m)| [s * 5, *c, *f, *m])
            .collect();
        assert_eq!(list.words(5), words);
        assert_eq!(list.len(), map.len());
        let positions = map.keys().map(|k| u64::from(k.2)).sum::<u64>();
        assert_eq!(list.positions(), positions);
    }
}

/// Conversations grow, are cut, branch, end, move, come back from disk and lose their first pages,
/// in any order.
#[test]
fn tables_are_the_same_whatever_happened() {
    if !alone("tables_are_the_same_whatever_happened") {
        return;
    }
    let mut gpu = device();
    let l = layout(64);
    let mut seen: BTreeMap<&str, u32> = BTreeMap::new();
    for seed in 0..60 {
        let mut d = Dice(seed);
        let ppb = d.one_of(&[7, 32, 200]);
        let coarse = d.one_of(&[None, Some(0), Some(3000)]);
        let mut store = new_store(&mut gpu, ppb, coarse);
        let windowed = seed % 5 == 4;
        if windowed {
            store.set_window(Some(4096));
        }
        let mut ids: Vec<u64> = Vec::new();
        let mut next = 1u64;
        for _ in 0..150 {
            let id = d.one_of(if ids.is_empty() { &[0] } else { &ids[..] });
            let what = match d.below(12) {
                _ if ids.is_empty() => "open",
                0 | 1 if ids.len() < 10 => "open",
                2 | 3 if ids.len() < 10 => "branch",
                4 => "cut",
                5 if ids.len() > 2 => "end",
                6 => "move",
                7 if ids.len() < 10 => "from disk",
                8 => "separate",
                _ => "grow",
            };
            match what {
                "open" | "from disk" => {
                    store.open(next).unwrap();
                    if what == "from disk" {
                        let n = 1 + d.below(900) as usize;
                        let row = AttnShape::NANO.head_dim as usize;
                        let data = StoreExport {
                            len: n as u64,
                            k: vec![0.0; n * row],
                            v: vec![0.0; n * row],
                            ki: vec![0.0; n * AttnShape::NANO.idx_dim as usize],
                        };
                        store.import(&mut gpu, next, &data).unwrap();
                    }
                    ids.push(next);
                    next += 1;
                }
                "branch" => {
                    store.fork(id, next).unwrap();
                    ids.push(next);
                    next += 1;
                }
                "cut" => {
                    let len = store.len(id).unwrap();
                    let to = d.one_of(&[len, len / 256 * 256, len.saturating_sub(1), len / 2]);
                    store.truncate(id, to).unwrap();
                }
                "end" => {
                    store.close(id).unwrap();
                    ids.retain(|i| *i != id);
                }
                "move" => {
                    let pages = store.pages_in_use() as u32 + store.free_pages() as u32;
                    let first = d.below(u64::from(pages) + 1) as u32;
                    // Not enough room below: nothing moves.
                    let _ = store.plan_moves(first, pages - first);
                }
                "separate" => store.separate(&mut gpu, id).unwrap(),
                _ => {
                    let rows = d.one_of(&[1, 3, 255, 256, 257, 2048, 2500]);
                    if store.rows(id).unwrap() + rows < 15_000 {
                        store.append_rows(&mut gpu, id, rows).unwrap();
                    }
                }
            }
            *seen.entry(what).or_insert(0) += 1;
            if ids.is_empty() {
                continue;
            }
            // Up to eight rows, chains and branches, of any conversations.
            let mut rows: Vec<StoreRow> = Vec::new();
            for i in 0..1 + d.below(8) as u32 {
                let earlier = rows.get(d.below(8) as usize).map(|r| r.conversation);
                let conversation = earlier.unwrap_or_else(|| d.one_of(&ids));
                let mut parents: Vec<Option<u32>> = vec![None];
                let same = |j: &u32| rows[*j as usize].conversation == conversation;
                parents.extend((0..i).filter(same).map(Some));
                rows.push(StoreRow {
                    conversation,
                    parent: d.one_of(&parents),
                });
            }
            let cap = d.one_of(&[ppb, ppb * 8]).max(1);
            let Some(made) = compare(&gpu, &mut store, &l, &rows, cap) else {
                *seen.entry("(refused)").or_insert(0) += 1;
                continue;
            };
            let groups: HashSet<u64> = rows.iter().map(|r| r.conversation).collect();
            *seen.entry("(compared)").or_insert(0) += 1;
            *seen.entry("(several conversations)").or_insert(0) += u32::from(groups.len() > 1);
            *seen.entry("(coarse)").or_insert(0) += u32::from(made.prepared.coarse_keys > 0);
            if d.below(4) > 0 {
                // The copies this pass made count from now on, sometimes with a pause after it.
                let fine = if d.below(9) == 0 {
                    made.prepared.coarse_keys
                } else {
                    0
                };
                store
                    .coarse_ran(&gpu, made.prepared.coarse_keys, fine)
                    .unwrap();
            }
            if d.below(3) > 0 {
                // The first row and what follows it is kept.
                let mut kept = vec![0u32];
                while let Some(j) = rows.iter().position(|r| r.parent == kept.last().copied()) {
                    kept.push(j as u32);
                }
                store.commit(&mut gpu, &kept).unwrap();
            }
        }
        store.free(&mut gpu);
    }
    println!("{seen:?}");
    for (what, least) in [
        ("(compared)", 5000),
        ("(several conversations)", 2000),
        ("(coarse)", 500),
    ] {
        assert!(
            seen.get(what).is_some_and(|n| *n >= least),
            "{what}: {seen:?}"
        );
    }
    for what in [
        "open",
        "branch",
        "cut",
        "end",
        "move",
        "from disk",
        "separate",
        "grow",
    ] {
        assert!(
            seen.get(what).is_some_and(|n| *n >= 100),
            "{what}: {seen:?}"
        );
    }
}

/// Passes of a few conversations in any order, with the tables of what may follow made behind
/// each: those that are taken are word for word the ones made in front of the pass, and those of
/// every other outcome are not.
#[test]
fn tables_made_ahead_are_those_of_the_pass() {
    if !alone("tables_made_ahead_are_those_of_the_pass") {
        return;
    }
    let mut gpu = device();
    let l = layout(64);
    let (mut used, mut late, mut others, mut crossed) = (0, 0, 0, 0);
    for seed in 0..60 {
        let mut d = Dice(seed);
        let coarse = d.one_of(&[None, None, None, Some(0), Some(3000)]);
        let mut store = new_store(&mut gpu, 200, coarse);
        store.early.on = true;
        if seed % 5 == 4 {
            store.set_window(Some(4096));
        }
        for id in 1..=3 {
            store.open(id).unwrap();
            let rows = d.one_of(&[1, 250, 2040, 2300, 2990, 5000]);
            store.append_rows(&mut gpu, id, rows).unwrap();
        }
        let mut id = 1;
        for _ in 0..200 {
            // Now and then something between two passes that nobody foresaw.
            match d.below(30) {
                0 => id = 1 + d.below(3),
                1 => {
                    let len = store.len(id).unwrap();
                    store.truncate(id, len - d.below(len.min(300))).unwrap();
                }
                2 => {
                    store.fork(id, 9).unwrap();
                    if d.below(2) == 0 {
                        store.separate(&mut gpu, id).unwrap();
                    }
                    store.close(9).unwrap();
                }
                3 => {
                    store.append_rows(&mut gpu, id, 1 + d.below(600)).unwrap();
                }
                _ => {}
            }
            if store.len(id).unwrap() == 0 {
                store.append_rows(&mut gpu, id, 5).unwrap();
            }
            let live = 1 + d.below(4) as u32;
            let mut rows: Vec<StoreRow> = (0..live)
                .map(|i| StoreRow {
                    conversation: id,
                    parent: i.checked_sub(1),
                })
                .collect();
            if live > 2 && d.below(9) == 0 {
                // A branch, which is never foreseen.
                rows[2].parent = Some(0);
            }
            let src = sources(&l, &store, d.one_of(&[200, 200, 200, 150]));
            let pass = store.plan_pass(&rows).unwrap().clone();
            let want = before(&l, &mut store.clone(), &pass, &src).unwrap();
            let had: Vec<_> = (store.early.tables().into_iter())
                .filter(|(p, _)| **p != pass)
                .map(|(_, t)| t.clone())
                .collect();
            let hits = store.early.used;
            let made = early::take(&l, &gpu, &mut store, &pass, &src).unwrap();
            assert_eq!(made, want);
            if store.early.used > hits {
                assert!(had.iter().all(|other| *other != want));
                others += had.len();
            }
            store
                .coarse_ran(&gpu, made.prepared.coarse_keys, 0)
                .unwrap();
            // Behind it, while the device would compute.
            store.early.clear();
            let held = store.rows(id).unwrap() as u32;
            let src = sources(&l, &store, 200);
            let known = store.clone();
            for accepted in 1..=live {
                for rows in 1..=4 {
                    let next = early::Next {
                        conversation: id,
                        committed: held + accepted,
                        rows,
                    };
                    early::make(&l, &mut store, next, &src);
                }
            }
            assert_eq!(known.pass(), store.pass(), "looking ahead plans nothing");
            assert_eq!(known.stats, store.stats);
            let accepted = 1 + d.below(u64::from(live)) as u32;
            let chain = if rows.get(2).is_some_and(|r| r.parent == Some(0)) {
                1
            } else {
                accepted
            };
            crossed += u32::from(held / 256 != (held + chain) / 256);
            let kept: Vec<u32> = (0..chain).collect();
            store.commit(&mut gpu, &kept).unwrap();
        }
        used += store.early.used;
        late += store.early.late;
        // Without the sieve only what nobody could foresee is made late.
        assert!(coarse.is_some() || store.early.used > 100, "{seed}");
        store.free(&mut gpu);
    }
    println!("{used} taken, {late} made late, {others} others differ, {crossed} new pages");
    assert!(used > 4000 && late > 1000 && others > 20_000 && crossed > 50);
}

/// Tables of another outcome under the name of the right one do not get through.
#[test]
#[cfg(debug_assertions)]
fn wrong_tables_are_noticed() {
    if !alone("wrong_tables_are_noticed") {
        return;
    }
    let mut gpu = device();
    let l = layout(64);
    let mut store = new_store(&mut gpu, 200, None);
    store.early.on = true;
    store.open(1).unwrap();
    store.append_rows(&mut gpu, 1, 2100).unwrap();
    let src = sources(&l, &store, 200);
    for committed in [2100, 2101] {
        let next = early::Next {
            conversation: 1,
            committed,
            rows: 1,
        };
        early::make(&l, &mut store, next, &src);
    }
    store.early.swap(0, 1);
    let row = StoreRow {
        conversation: 1,
        parent: None,
    };
    let pass = store.plan_pass(&[row]).unwrap().clone();
    let taken = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        early::take(&l, &gpu, &mut store, &pass, &src)
    }));
    assert!(taken.is_err());
}

/// A conversation of `tokens` whose pages ascend, or lie anywhere.
fn long(gpu: &mut Gpu, tokens: u64, mixed: bool, coarse: bool, users: u64) -> KvStore {
    let mut store = new_store(gpu, 4096, coarse.then_some(sieve::FROM));
    for c in 1..=2 * users {
        store.open(c).unwrap();
    }
    if mixed {
        // Others wrote in between and have ended.
        let mut d = Dice(9);
        while (1..=users).any(|c| store.len(c).unwrap() < tokens) {
            let c = 1 + d.below(2 * users);
            let left = tokens - store.len(c).unwrap();
            store.append_rows(gpu, c, left.min(256)).unwrap();
        }
        for c in users + 1..=2 * users {
            store.close(c).unwrap();
        }
        for c in 1..=users {
            // What is written next takes the lowest free pages.
            store.truncate(c, tokens / 2).unwrap();
        }
        while (1..=users).any(|c| store.len(c).unwrap() < tokens) {
            let c = 1 + d.below(users);
            let left = tokens - store.len(c).unwrap();
            store.append_rows(gpu, c, left.min(256)).unwrap();
        }
    } else {
        for c in 1..=users {
            store.append_rows(gpu, c, tokens).unwrap();
        }
    }
    store
}

fn two_rows_each(users: u64) -> Vec<StoreRow> {
    (1..=users)
        .flat_map(|conversation| {
            let first = 2 * (conversation as u32 - 1);
            [None, Some(first)].map(|parent| StoreRow {
                conversation,
                parent,
            })
        })
        .collect()
}

#[test]
fn a_million_tokens_have_the_same_tables() {
    if !alone("a_million_tokens_have_the_same_tables") {
        return;
    }
    let mut gpu = device();
    let l = layout(4096);
    for (mixed, coarse, users) in [
        (false, false, 1),
        (true, false, 1),
        (true, true, 1),
        (true, true, 2),
    ] {
        let mut store = long(&mut gpu, 1_040_000, mixed, coarse, users);
        let rows = two_rows_each(users);
        let mut keys = 0;
        for _ in 0..if coarse { 80 } else { 1 } {
            let made = compare(&gpu, &mut store, &l, &rows, 8192).unwrap();
            keys = made.prepared.coarse_keys;
            store.coarse_ran(&gpu, keys, 0).unwrap();
        }
        assert_eq!(keys > 0, coarse);
        store.free(&mut gpu);
    }
}

/// Times on the host, for eight layers. By hand, optimized, on a quiet machine.
#[test]
#[ignore = "a measurement"]
fn times() {
    if !alone("times") {
        return;
    }
    let mut gpu = device();
    let l = layout(4096);
    println!("tokens users pages coarse | before ms, now ms, of it the plan | words");
    for tokens in [65_536u64, 250_000, 533_000, 1_040_000] {
        for (mixed, coarse, users) in [
            (false, false, 1),
            (true, false, 1),
            (false, true, 1),
            (true, true, 1),
            (true, true, 2),
        ] {
            let mut store = long(&mut gpu, tokens, mixed, coarse, users);
            let rows = two_rows_each(users);
            let src = sources(&l, &store, 8192);
            for _ in 0..80 {
                let pass = store.plan_pass(&rows).unwrap().clone();
                let made = page_tables(&l, &gpu, &mut store, &pass, &src).unwrap();
                (store.coarse_ran(&gpu, made.prepared.coarse_keys, 0)).unwrap();
            }
            let mut times = [Vec::new(), Vec::new(), Vec::new()];
            let mut words = 0;
            for _ in 0..101 {
                for (way, times) in times.iter_mut().enumerate() {
                    let t = Instant::now();
                    for _ in 0..8 {
                        let pass = black_box(store.plan_pass(&rows).unwrap().clone());
                        let made = match way {
                            0 => before(&l, &mut store, &pass, &src).unwrap(),
                            1 => page_tables(&l, &gpu, &mut store, &pass, &src).unwrap(),
                            _ => continue,
                        };
                        words = made.parts.iter().map(|p| p.1.len()).sum();
                        black_box(made);
                    }
                    times.push(t.elapsed().as_secs_f64() * 1e3);
                }
            }
            let [old, new, plan] = times.map(|mut v| {
                v.sort_by(f64::total_cmp);
                v[v.len() / 2]
            });
            let pages = if mixed { "mixed" } else { "in turn" };
            println!("{tokens} {users} {pages} {coarse} | {old:.3} {new:.3} {plan:.3} | {words}");
            store.free(&mut gpu);
        }
    }
}
