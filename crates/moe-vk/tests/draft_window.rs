//! A store that keeps only the last rows of a conversation, through appends, single rows,
//! rollbacks, forks and closes in random order: every row it still names is where it was put,
//! no place belongs to two rows, and it holds enough rows and never more pages than it may. No
//! device needed.

use std::collections::{BTreeMap, HashMap};

use moe_vk::device::{WALK_DEVICES, WalkDevice};
use moe_vk::kvstore::{KvStore, StorePrecision, StoreRow, StoreShape};
use moe_vk::{DeviceConfig, Gpu, null_driver};

const PAGE: u64 = 64;
const WINDOW: u64 = 4 * PAGE;

/// What a conversation should hold: length and the places its rows were given.
#[derive(Clone, Default)]
struct Model {
    len: u64,
    /// Rows that must be there: those since the last rollback into what was dropped.
    since: u64,
    places: BTreeMap<u64, u64>,
}

fn places(s: &KvStore, c: u64, from: u64, to: u64) -> BTreeMap<u64, u64> {
    let row = u64::from(s.shape().kv_row_words());
    let mut out = BTreeMap::new();
    for r in s.page_runs(c, from, to).unwrap() {
        for i in 0..r.count {
            out.insert(r.first + i, r.kv.1 / row + i);
        }
    }
    out
}

fn check(s: &KvStore, all: &HashMap<u64, Model>) {
    let mut owner: HashMap<u64, u64> = HashMap::new();
    for (&c, m) in all {
        assert_eq!(s.len(c), Some(m.len));
        let (first, rows) = (s.first(c).unwrap(), s.rows(c).unwrap());
        assert_eq!(first + rows, m.len);
        assert!(rows >= (m.len - m.since).min(WINDOW - PAGE), "{rows} rows");
        let pages = s.pages(c).unwrap().len();
        assert_eq!(pages as u64, rows.div_ceil(PAGE));
        assert!(pages <= s.window_pages().unwrap());
        for (at, place) in places(s, c, first, m.len) {
            assert_eq!(m.places.get(&at), Some(&place), "row {at} of {c}");
            // Only rows of a common beginning share a place.
            assert_eq!(*owner.entry(place).or_insert(at), at);
        }
        if first > 0 {
            assert!(s.page_runs(c, first - 1, m.len).is_err(), "a dropped row");
        }
    }
}

#[test]
fn a_window_keeps_the_last_rows_where_they_are() {
    null_driver::enable(WALK_DEVICES[0]);
    let mut gpu = Gpu::new(DeviceConfig {
        cache_walk: Some(WalkDevice::from_name(WALK_DEVICES[0].name).unwrap()),
        sparse_buffers: true,
        ..DeviceConfig::default()
    })
    .unwrap();
    gpu.begin_cache_walk().unwrap();
    let mut s = KvStore::new_virtual(
        &mut gpu,
        StoreShape {
            key_dim: 256,
            idx_dim: 128,
            page_tokens: PAGE as u32,
            pages_per_buffer: 64,
            max_rows: 8,
            precision: StorePrecision::F32,
        },
    )
    .unwrap();
    s.set_window(Some(WINDOW as u32));
    let parts = s.page_parts(0, 48);
    let job = gpu.start_segment(&parts).unwrap();
    gpu.finish_segment(job).unwrap();
    s.add_pages(0, 48);
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut dice = move |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % n
    };
    let mut all: HashMap<u64, Model> = HashMap::new();
    let (mut next, mut slid, mut behind) = (0, 0, 0);
    for step in 0..6000 {
        let mut ids: Vec<u64> = all.keys().copied().collect();
        ids.sort_unstable();
        let c = ids.get(dice(ids.len().max(1) as u64) as usize).copied();
        match (c, dice(20)) {
            (None, _) | (Some(_), 0) if all.len() < 5 => {
                s.open(next).unwrap();
                all.insert(next, Model::default());
                next += 1;
            }
            (Some(c), 1) if all.len() < 5 => {
                s.fork(c, next).unwrap();
                all.insert(next, all[&c].clone());
                next += 1;
            }
            (Some(c), 2) => {
                s.close(c).unwrap();
                all.remove(&c);
            }
            // A prompt, sometimes far longer than the window.
            (Some(c), 3..8) => {
                let rows = 1 + dice(if step % 7 == 0 { 2000 } else { 150 });
                let before = s.first(c).unwrap();
                let runs = s.append_rows(&mut gpu, c, rows).unwrap();
                let m = all.get_mut(&c).unwrap();
                m.len += rows;
                let given: u64 = runs.iter().map(|r| r.count).sum();
                assert!(given == rows || given >= WINDOW - PAGE, "{given} of {rows}");
                // The page that was shared and begun may have moved.
                let first = s.first(c).unwrap();
                slid += u32::from(first > before);
                m.places = places(&s, c, first, m.len);
            }
            // Written tokens.
            (Some(c), 8..15) => {
                let rows = 1 + dice(4) as u32;
                let pass: Vec<StoreRow> = (0..rows)
                    .map(|i| StoreRow {
                        conversation: c,
                        parent: i.checked_sub(1),
                    })
                    .collect();
                let layout = s.plan_pass(&pass).unwrap().clone();
                assert_eq!(u64::from(layout.groups[0].committed), s.rows(c).unwrap());
                assert_eq!(layout.groups[0].pages, s.pages(c).unwrap());
                let taken: Vec<u32> = (0..rows).collect();
                let copies = s.commit_deferred(&mut gpu, &taken).unwrap();
                let m = all.get_mut(&c).unwrap();
                for (i, copy) in copies.iter().enumerate() {
                    assert_eq!(copy.position, m.len + i as u64);
                }
                m.len += u64::from(rows);
                m.places = places(&s, c, s.first(c).unwrap(), m.len);
                let row = s.shape().kv_row_words();
                for copy in &copies {
                    if let Some(place) = m.places.get(&copy.position) {
                        assert_eq!(*place, u64::from(copy.kv_word / row));
                    }
                }
            }
            (Some(c), _) => {
                let m = all.get_mut(&c).unwrap();
                let back = if step % 5 == 0 { m.len } else { m.len.min(40) };
                let len = m.len - dice(back + 1);
                behind += u32::from(len < s.first(c).unwrap());
                s.truncate(c, len).unwrap();
                m.len = len;
                m.since = m.since.max(s.first(c).unwrap());
                m.places.retain(|at, _| *at < len);
            }
            (None, _) => {}
        }
        // Where the held rows begin says since when all are there.
        for (c, m) in &mut all {
            let first = s.first(*c).unwrap();
            if m.len - first >= WINDOW - PAGE {
                m.since = 0;
            }
            m.since = m.since.min(m.len);
        }
        check(&s, &all);
        let mut used: Vec<u32> = all
            .keys()
            .flat_map(|c| s.pages(*c).unwrap().to_vec())
            .collect();
        used.sort_unstable();
        used.dedup();
        assert_eq!(used.len() + s.free_pages(), 48, "a page was lost");
    }
    assert!(slid > 100 && behind > 20, "{slid} {behind}");
}
