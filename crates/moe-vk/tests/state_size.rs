//! What the backend reports as the size of a conversation (`Backend::state_size`): its GDP
//! slot and last hidden state, and the pages of its stores; pages a fork shares count with
//! their share, so that the sizes of all conversations add up to what the backend holds.
//!
//! Needs a device, `glslc` (or a filled `MOE_VK_CACHE_DIR`) and `MOE_TINY_MODEL_DIR`; skips
//! otherwise.

mod backend_support;

use backend_support::Checkpoint;
use moe_core::{Backend, PassOptions, Row, RowRequest};
use moe_vk::backend::VkOptions;

#[test]
fn shared_pages_count_once() {
    let test = "shared_pages_count_once";
    let opts = VkOptions {
        max_context: 2048,
        max_pass_rows: 64,
        ..VkOptions::default()
    };
    let Some(mut vk) = backend_support::backend(Checkpoint::Tiny, test, opts) else {
        return;
    };
    assert_eq!(vk.state_size(1), None, "no such conversation");
    vk.open(1).unwrap();
    let empty = vk.state_size(1).unwrap();
    assert_eq!(empty.shared, 0);
    let prompt: Vec<u32> = (0..600).map(|i| (i * 7919 + 3) % 100_000).collect();
    let rows: Vec<RowRequest> = prompt
        .iter()
        .enumerate()
        .map(|(i, t)| RowRequest {
            row: Row {
                conversation: 1,
                position: i as u64,
                parent: i.checked_sub(1).map(|p| p as u32),
            },
            token: *t,
            logits: false,
        })
        .collect();
    vk.forward(&rows, &PassOptions::default()).unwrap();
    vk.commit(&(0..600).collect::<Vec<_>>()).unwrap();
    let alone = vk.state_size(1).unwrap();
    assert_eq!(alone.shared, 0);
    assert!(alone.exclusive > empty.exclusive);
    let cp = vk.checkpoint(1).unwrap();
    assert!(vk.checkpoint_bytes(&cp).unwrap() > 0);
    vk.fork(1, 2, None).unwrap();
    let (a, b) = (vk.state_size(1).unwrap(), vk.state_size(2).unwrap());
    println!("{test}: alone {alone:?}; after the fork {a:?} and {b:?}");
    assert!(a.shared > 0 && a.shared == b.shared);
    // The pages are held once: the two sizes add up to one store plus two slots.
    let slot_and_hidden = a.exclusive;
    assert_eq!(a.total() + b.total(), alone.total() + slot_and_hidden);
    vk.close(2).unwrap();
    assert_eq!(vk.state_size(1).unwrap(), alone);
}
