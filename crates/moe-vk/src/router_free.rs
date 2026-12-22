//! Lets the first dispatch after a router run next to it.
//!
//! A router reads the router logits and the bias and writes the expert tables. The
//! mixer that follows reads neither the tables nor anything else the router writes, and
//! it writes none of the words the router reads: the logits have a region of their own
//! in the work buffer ([`crate::backend::Regions`]). The barrier in front of the router
//! already makes everything earlier visible to both. The next barrier, in front of the
//! second mixer stage, comes long before the first reader of the tables.
use crate::{device::BufferId, seq::Stage};

/// Mixer stages with proven regions: the recurrent state (reads the projections, writes
/// the gated region and the state pool), its input projection (reads the normed input,
/// writes the projections and the window) and the attention's input norm (writes the
/// attention's own buffer).
fn mixer_entry(label: &str) -> bool {
    label == "attn-prep" || label.ends_with(" state") || label.contains(" projections rows ")
}

/// Drops the barrier between every router and the mixer stage right behind it. A block
/// ordered by [`crate::decode_order`] has none there and stays as it is. Returns
/// how many were dropped. Any stage in between (a copy of a trace) keeps the barrier.
pub(crate) fn release(stages: &mut [Stage], tables: BufferId) -> usize {
    let mut dropped = 0;
    for i in 1..stages.len() {
        let (head, tail) = stages.split_at_mut(i);
        let (Some(Stage::Work(router)), Some(Stage::Work(next))) = (head.last(), tail.first_mut())
        else {
            continue;
        };
        if router.label.ends_with(" router")
            && router.barrier_before
            && router.buffers[1] == tables
            && next.barrier_before
            && mixer_entry(&next.label)
            && !next.buffers.contains(&tables)
        {
            next.barrier_before = false;
            dropped += 1;
        }
    }
    dropped
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{device::PipelineId, seq::Work};

    fn work(label: &str, buffer: u32) -> Stage {
        Stage::Work(Work {
            label: label.into(),
            pipeline: PipelineId(0),
            buffers: [
                BufferId(1),
                BufferId(buffer),
                BufferId(3),
                BufferId(3),
                BufferId(3),
            ],
            pc: [0; crate::device::PC_WORDS],
            x_groups: 1,
            max_units: 1,
            seconds_per_unit: 0.0,
            weight_bytes_per_unit: 0,
            barrier_before: true,
            count_source: 0,
        })
    }

    #[test]
    fn only_a_mixer_entry_right_behind_a_router_is_released() {
        let tables = BufferId(9);
        let kept = |s: &[Stage]| -> Vec<bool> {
            s.iter()
                .map(|s| matches!(s, Stage::Work(w) if w.barrier_before))
                .collect()
        };
        let mut s = vec![
            work("layers.1 router", 9),
            work("layers.1 state", 2),
            work("layers.1 output rows 0..", 2),
            work("layers.2 router", 9),
            work("layers.2 projections rows 0..", 2),
            work("layers.2 state", 2),
            work("layers.3 router", 9),
            work("attn-prep", 2),
            work("layers.4 router", 9),
            work("layers.4 read", 2),
            work("layers.5 router", 9),
            work("layers.5 state", 9),
        ];
        assert_eq!(release(&mut s, tables), 3);
        assert_eq!(
            kept(&s),
            [
                true, false, true, true, false, true, true, false, true, true, true, true
            ]
        );
        // A copy between the two keeps the order.
        let mut s = vec![
            work("a router", 9),
            Stage::Timestamp { query: 0 },
            work("a state", 2),
        ];
        assert_eq!(release(&mut s, tables), 0);
    }
}
