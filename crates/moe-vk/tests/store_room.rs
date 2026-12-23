//! A store whose memory grows runs out of pages in the middle of an append. The conversation is
//! then what it was: no page more, so that its last page is still the one with its last row, and
//! what it shares with another conversation stays shared. No device needed.

use moe_vk::device::{WALK_DEVICES, WalkDevice};
use moe_vk::kvstore::{KvStore, StorePrecision, StoreShape};
use moe_vk::{DeviceConfig, Error, Gpu, null_driver};

const PAGE: u32 = 64;

fn store(pages: u32) -> (Gpu, KvStore) {
    null_driver::enable(WALK_DEVICES[0]);
    let mut gpu = Gpu::new(DeviceConfig {
        cache_walk: Some(WalkDevice::from_name(WALK_DEVICES[0].name).unwrap()),
        sparse_buffers: true,
        ..DeviceConfig::default()
    })
    .unwrap();
    gpu.begin_cache_walk().unwrap();
    let mut store = KvStore::new_virtual(
        &mut gpu,
        StoreShape {
            key_dim: 256,
            idx_dim: 128,
            page_tokens: PAGE,
            pages_per_buffer: 64,
            max_rows: 8,
            precision: StorePrecision::F32,
        },
    )
    .unwrap();
    let parts = store.page_parts(0, pages);
    let job = gpu.start_segment(&parts).unwrap();
    gpu.finish_segment(job).unwrap();
    store.add_pages(0, pages);
    (gpu, store)
}

#[test]
fn an_append_without_room_leaves_the_conversation_as_it_was() {
    for shared in [false, true] {
        // Rows in the store, and free pages for one more page but not for two.
        for rows in [1u64, 63, 64, 65, 100, 128] {
            let held = rows.div_ceil(u64::from(PAGE)) as u32;
            let copy = u32::from(shared && rows % u64::from(PAGE) != 0);
            let (mut gpu, mut s) = store(held + copy + 1);
            s.open(1).unwrap();
            s.append_rows(&mut gpu, 1, rows).unwrap();
            if shared {
                s.fork(1, 2).unwrap();
            }
            let before = s.pages(1).unwrap().to_vec();
            let free = s.free_pages();
            let e = s.append_rows(&mut gpu, 1, 3 * u64::from(PAGE)).unwrap_err();
            assert!(matches!(e, Error::NoRoom(_)), "{e}");
            assert_eq!(s.len(1), Some(rows));
            let after = s.pages(1).unwrap().to_vec();
            assert_eq!(after.len(), held as usize, "{rows} rows, shared {shared}");
            assert_eq!(after.len(), before.len());
            // At most the last page is a copy of its own now.
            assert_eq!(after[..after.len() - 1], before[..before.len() - 1]);
            assert_eq!(s.free_pages(), free - copy as usize);
            // It goes on where it was.
            s.append_rows(&mut gpu, 1, 1).unwrap();
            assert_eq!(s.len(1), Some(rows + 1));
            if shared {
                assert_eq!(s.len(2), Some(rows));
                assert_eq!(
                    s.pages(2).unwrap(),
                    &before[..],
                    "the other one is untouched"
                );
            }
        }
    }
}

/// A copy of its own for every shared page: all of them, or none if there is no room.
#[test]
fn a_conversation_gets_all_of_its_own_pages_or_none() {
    // Five pages, one of them partly filled, of which a second conversation shares all.
    for (free, fits) in [(5, true), (4, false), (0, false)] {
        let (mut gpu, mut s) = store(5 + free);
        s.open(1).unwrap();
        s.append_rows(&mut gpu, 1, u64::from(PAGE) * 4 + 7).unwrap();
        s.fork(1, 2).unwrap();
        let before = s.pages(1).unwrap().to_vec();
        assert_eq!(s.separate(&mut gpu, 2).is_ok(), fits);
        assert_eq!(s.pages(1).unwrap(), before);
        let own = s.pages(2).unwrap().to_vec();
        assert_eq!(own.len(), 5);
        if fits {
            assert!(own.iter().all(|p| !before.contains(p)));
            // Nothing is shared any more, so a second call has nothing to do.
            s.separate(&mut gpu, 2).unwrap();
            assert_eq!(s.pages(2).unwrap(), own);
        } else {
            assert_eq!(own, before);
        }
        assert_eq!(s.pages_in_use(), if fits { 10 } else { 5 });
        s.close(2).unwrap();
        assert_eq!(s.pages_in_use(), 5);
    }
}
