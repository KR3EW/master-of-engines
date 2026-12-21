//! `RefBackend::mtp_probe`: with the model's own pairing it gives the logits of the first
//! draft step; it keeps nothing; other pairings give other logits.
//!
//! Needs `MOE_TINY_MODEL_DIR`; skips otherwise.

use moe_core::{Backend, DraftPick, DraftPicker, PassOptions, Row, RowRequest};
use moe_ref::{RefBackend, RefModel, WeightMode};

struct Keep(Vec<f32>);

impl DraftPicker for Keep {
    fn pick(&mut self, _c: u64, _p: u64, logits: &[f32]) -> Option<DraftPick> {
        self.0 = logits.to_vec();
        None
    }
}

#[test]
fn the_probe_with_the_model_pairing_is_the_first_draft_step() {
    let Some(dir) = std::env::var_os("MOE_TINY_MODEL_DIR") else {
        eprintln!("SKIP: MOE_TINY_MODEL_DIR is not set");
        return;
    };
    let mut b = RefBackend::new(RefModel::load(&dir, WeightMode::Fp8).unwrap());
    let tokens: Vec<u32> = (0..12).map(|i| 1000 + 7919 * i % 50_000).collect();
    b.open(1).unwrap();
    let rows: Vec<RowRequest> = tokens
        .iter()
        .enumerate()
        .map(|(i, &token)| RowRequest {
            row: Row {
                conversation: 1,
                position: i as u64,
                parent: (i > 0).then(|| i as u32 - 1),
            },
            token,
            logits: false,
        })
        .collect();
    b.forward(&rows, &PassOptions { mtp_context: true })
        .unwrap();
    b.commit(&(0..rows.len() as u32).collect::<Vec<_>>())
        .unwrap();
    let mut keep = Keep(Vec::new());
    b.mtp_draft_with(1, 4242, 1, &mut keep).unwrap();
    let probe = b.mtp_probe(1, 4242, None, false).unwrap();
    assert_eq!(probe, keep.0);
    assert_eq!(
        b.mtp_probe(1, 4242, None, false).unwrap(),
        probe,
        "nothing kept"
    );
    assert_ne!(b.mtp_probe(1, 4242, None, true).unwrap(), probe);
    let other = vec![0.5f32; b.desc().dim];
    assert_ne!(b.mtp_probe(1, 4242, Some(&other), false).unwrap(), probe);
    assert!(b.mtp_probe(1, 4242, Some(&other[..3]), false).is_err());
    assert_eq!(b.committed_len(1), Some(12));
}
