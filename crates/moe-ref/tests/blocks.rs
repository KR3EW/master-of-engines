//! The pass block by block against the scalar backend, and packing with its inputs.
//!
//! Needs `MOE_TINY_MODEL_DIR`; skips itself without it.

mod common;

use common::Checkpoint;
use moe_core::{Backend, ModelDesc, PassOptions, Row, RowRequest};
use moe_format::MistralCheckpoint;
use moe_pack::{PackCache, Recipe, ScaleSearch};
use moe_ref::blocks::{Blocks, exact};
use moe_ref::calibrate::{final_states, pack_with_texts};
use moe_ref::{RefBackend, WeightMode};

fn texts() -> Vec<Vec<u32>> {
    let text =
        |n: u32, seed: u32| (0..n).map(move |i| 1000 + (i * i * 37 + seed * 911 + i) % 200_000);
    [(29, 1), (7, 2), (40, 3)]
        .map(|(n, s)| text(n, s).collect())
        .to_vec()
}

#[test]
fn final_states_agree_with_the_scalar_backend() {
    for c in [Checkpoint::Tiny, Checkpoint::TinyX32] {
        let Some(dir) = c.dir() else { return };
        let checkpoint = MistralCheckpoint::open(&dir).unwrap();
        let desc = ModelDesc::from_params(checkpoint.params()).unwrap();
        let blocks = Blocks::new(&checkpoint, &desc).unwrap();
        let mut lane = blocks.start(&texts()).unwrap();
        for i in 0..blocks.len() {
            blocks.step(i, &mut lane, &mut |v, _, _| exact(v)).unwrap();
        }
        let states = blocks.finish(&lane).unwrap();
        let mut rows = states.chunks_exact(desc.dim);
        let mut backend = RefBackend::new(c.load(WeightMode::Fp8).unwrap());
        for (n, text) in texts().into_iter().enumerate() {
            backend.open(n as u64).unwrap();
            for (i, token) in text.into_iter().enumerate() {
                let row = Row {
                    conversation: n as u64,
                    position: i as u64,
                    parent: None,
                };
                let out = backend
                    .forward(
                        &[RowRequest {
                            row,
                            token,
                            logits: false,
                        }],
                        &PassOptions::default(),
                    )
                    .unwrap();
                let (a, b) = (rows.next().unwrap(), out.hidden(0));
                let d: f32 = a.iter().zip(b).map(|(a, b)| (a - b) * (a - b)).sum();
                let e: f32 = b.iter().map(|b| b * b).sum();
                assert!(d <= 1e-8 * e, "{} text {n} row {i}: {}", c.name(), d / e);
                backend.commit(&[0]).unwrap();
            }
        }
        assert!(rows.next().is_none());
    }
}

#[test]
fn the_same_texts_give_the_same_file_with_any_number_of_threads() {
    let Some(dir) = Checkpoint::Tiny.dir() else {
        return;
    };
    let checkpoint = MistralCheckpoint::open(&dir).unwrap();
    let recipe = Recipe {
        scale_search: ScaleSearch::Feedback,
        ..Recipe::fast_v0()
    };
    let base = std::env::temp_dir().join(format!("moe-feedback-{}", std::process::id()));
    let alone = final_states(&checkpoint, &texts(), &mut |_, _| Ok(())).unwrap();
    let mut files = Vec::new();
    for threads in [1, 3, 8] {
        let out = base.join(threads.to_string());
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let (made, states) = pool
            .install(|| pack_with_texts(&checkpoint, &recipe, &out, &texts(), &mut |_, _| Ok(())))
            .unwrap();
        PackCache::open(&out, &recipe, &made.key)
            .unwrap()
            .verify()
            .unwrap();
        assert_eq!(made.files.len(), 1);
        assert_eq!(states.len(), 76 * checkpoint.params().dim);
        // Packing does not change what goes through the model.
        assert!(states == alone);
        files.push(std::fs::read(&made.files[0]).unwrap());
    }
    assert!(files.windows(2).all(|w| w[0] == w[1]));
    // Other bytes than plain rounding, under a name of their own.
    let plain = moe_pack::pack_checkpoint(
        &checkpoint,
        &Recipe::fast_v0(),
        base.join("p"),
        &Default::default(),
    )
    .unwrap();
    assert_eq!(plain.files.len(), 1);
    let own = std::fs::read_dir(base.join("1"))
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .file_name();
    assert_ne!(plain.files[0].file_name(), Some(own.as_os_str()));
    // Interrupted: no file.
    let stop = base.join("stop");
    assert!(
        pack_with_texts(
            &checkpoint,
            &recipe,
            &stop,
            &texts(),
            &mut |i, _| if i == 2 { Err("enough".into()) } else { Ok(()) }
        )
        .is_err()
    );
    assert!(!stop.exists());
    std::fs::remove_dir_all(&base).unwrap();
}
