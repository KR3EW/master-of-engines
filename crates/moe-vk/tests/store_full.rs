//! The page store when the memory runs out in the middle of an append. Needs no device: the
//! driver that computes nothing.

use moe_vk::device::{Gpu, WALK_DEVICES, WalkDevice};
use moe_vk::kvstore::{KvStore, StorePrecision, StoreShape};
use moe_vk::null_driver;

/// Two pages are missing and only one can be had: the append fails and leaves nothing behind.
/// A page left over would pass for the one the last token lies in; a copy of the conversation
/// would then write into the page it still shares.
#[test]
fn an_append_that_fails_gives_its_pages_back() {
    null_driver::enable(WALK_DEVICES[0]);
    let mut config = moe_vk::DeviceConfig::for_test(64 << 20);
    config.cache_walk = Some(WalkDevice::from_name(WALK_DEVICES[0].name).unwrap());
    let mut gpu = Gpu::new(config).unwrap();
    gpu.begin_cache_walk().unwrap();
    let shape = StoreShape {
        key_dim: 64,
        idx_dim: 32,
        page_tokens: 256,
        pages_per_buffer: 1,
        max_rows: 8,
        precision: StorePrecision::F32,
    };
    let mut store = KvStore::new(&mut gpu, shape).unwrap();
    store.open(1).unwrap();
    store.append_rows(&mut gpu, 1, 100).unwrap();
    let before = store.pages(1).unwrap().to_vec();
    assert_eq!(before.len(), 1);

    // A page is two buffers.
    null_driver::let_memory_run_out_after(2);
    assert!(store.append_rows(&mut gpu, 1, 600).is_err());
    null_driver::let_memory_run_out_after(u64::MAX);
    assert_eq!(store.len(1), Some(100));
    assert_eq!(store.pages(1).unwrap(), before);
    assert_eq!(store.pages_in_use(), 1);

    // The copy that goes on writes into pages of its own only.
    store.fork(1, 2).unwrap();
    store.append_rows(&mut gpu, 2, 10).unwrap();
    assert_eq!(store.pages(1).unwrap(), before);
    for page in store.pages(2).unwrap() {
        assert_eq!(store.page_refs(*page), 1);
    }
    // And the append that failed works once there is memory.
    assert_eq!(store.append_rows(&mut gpu, 1, 600).unwrap().len(), 3);
    assert_eq!(store.pages(1).unwrap().len(), 3);
}
