//! A submission that is reported complete without having reached its end: nobody knows whether
//! the rows that waited were copied. Their conversations are refused from then on and can be
//! closed. A process of its own: the driver that computes nothing answers for all of it.
//!
//! Needs `glslc` and `MOE_TINY_MODEL_DIR`; skips otherwise.

mod backend_support;

use backend_support::Checkpoint;
use moe_core::{Backend, PassOptions, Row, RowRequest};
use moe_vk::backend::VkOptions;
use moe_vk::device::{WALK_DEVICES, WalkDevice};
use moe_vk::null_driver;

fn row(conversation: u64, position: u64) -> RowRequest {
    RowRequest {
        row: Row {
            conversation,
            position,
            parent: None,
        },
        token: 7,
        logits: false,
    }
}

#[test]
fn a_conversation_whose_row_may_be_lost_is_not_used_again() {
    null_driver::enable(WALK_DEVICES[0]);
    let mut options = VkOptions {
        max_context: 4096,
        ..VkOptions::default()
    };
    options.device.submission_guard = true;
    options.device.cache_walk = Some(WalkDevice::from_name(WALK_DEVICES[0].name).unwrap());
    let Some(mut b) = backend_support::backend(Checkpoint::TinyX32, "unsure_rows", options) else {
        return;
    };
    let pass = PassOptions { mtp_context: true };
    for c in 1..=3 {
        b.open(c).unwrap();
        b.forward(&[row(c, 0)], &pass).unwrap();
        b.commit(&[0]).unwrap();
    }
    // Only the row of the third waits now.
    b.export_state(3).unwrap();
    // From here on work is taken, and nobody writes the word at its end.
    null_driver::take_submissions(null_driver::Answer::Done);
    assert!(b.forward(&[row(1, 1)], &pass).is_err());
    let e = b
        .export_state(3)
        .expect_err("a row may be lost")
        .to_string();
    assert!(e.contains("can only be closed"), "{e}");
    assert!(b.forward(&[row(3, 1)], &pass).is_err());
    assert!(b.checkpoint(3).is_err());
    b.export_state(2).expect("nothing of it waited");
    b.close(3).unwrap();
    assert_eq!(b.committed_len(3), None);
}
