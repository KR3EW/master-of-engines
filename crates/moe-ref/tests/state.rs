//! State handling of the reference backend: discarding, trees, checkpoints, forks, errors.
//!
//! "The same" always means the same bits. Needs `MOE_TINY_MODEL_DIR`; skips itself without it.

mod common;

use common::{Checkpoint, Golden};
use moe_core::{Backend, PassOptions, PassOutput, Row, RowError, RowRequest};
use moe_ref::{Error, RefBackend, WeightMode};

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn request(conversation: u64, position: u64, parent: Option<u32>, token: u32) -> RowRequest {
    RowRequest {
        row: Row {
            conversation,
            position,
            parent,
        },
        token,
        logits: false,
    }
}

/// Feeds tokens one pass per token and commits each.
fn feed(backend: &mut RefBackend, conversation: u64, tokens: &[u32], options: &PassOptions) {
    for &token in tokens {
        let position = backend.committed_len(conversation).expect("conversation");
        backend
            .forward(&[request(conversation, position, None, token)], options)
            .expect("forward");
        backend.commit(&[0]).expect("commit");
    }
}

/// Both checkpoints, with the tokens of the golden sequence `s64`.
fn backends() -> Vec<(RefBackend, Vec<u32>)> {
    [Checkpoint::Tiny, Checkpoint::TinyX32]
        .into_iter()
        .filter_map(|checkpoint| {
            let model = checkpoint.load(WeightMode::Fp8)?;
            let tokens = Golden::open(checkpoint).tokens("s64");
            Some((RefBackend::new(model), tokens))
        })
        .collect()
}

fn same_row(a: &PassOutput, row_a: usize, b: &PassOutput, row_b: usize) {
    assert_eq!(bits(a.hidden(row_a)), bits(b.hidden(row_b)));
    assert_eq!(a.logits(row_a).map(bits), b.logits(row_b).map(bits));
    assert_eq!(a.mtp_hidden(row_a).map(bits), b.mtp_hidden(row_b).map(bits));
}

#[test]
fn discarded_rows_leave_no_trace() {
    for (mut backend, tokens) in backends() {
        let options = PassOptions { mtp_context: true };
        backend.open(1).unwrap();
        feed(&mut backend, 1, &tokens[..6], &options);
        let before = backend.export_state(1).unwrap();
        let mut rows: Vec<RowRequest> = (0..5)
            .map(|i| {
                request(
                    1,
                    6 + i,
                    (i > 0).then(|| i as u32 - 1),
                    tokens[6 + i as usize],
                )
            })
            .collect();
        rows[4].logits = true;

        let first = backend.forward(&rows, &options).unwrap();
        assert_eq!(backend.export_state(1).unwrap(), before);
        // Drop the pass explicitly, compute other rows, drop them implicitly, compute again.
        backend.commit(&[]).unwrap();
        backend
            .forward(&[request(1, 6, None, tokens[40])], &options)
            .unwrap();
        let second = backend.forward(&rows, &options).unwrap();
        assert_eq!(first, second);
        for row in 0..rows.len() {
            same_row(&first, row, &second, row);
        }
        assert_eq!(backend.export_state(1).unwrap(), before);
        assert_eq!(backend.committed_len(1), Some(6));
    }
}

#[test]
fn tree_rows_equal_rows_computed_alone() {
    for (mut backend, tokens) in backends() {
        let options = PassOptions { mtp_context: true };
        backend.open(1).unwrap();
        feed(&mut backend, 1, &tokens[..5], &options);
        let base = backend.export_state(1).unwrap();
        let (a, b, c, d, e) = (tokens[10], tokens[11], tokens[12], tokens[13], tokens[14]);
        // 0: a ── 1: b
        //      └─ 2: c ── 3: d
        // 4: e (a second root)
        let mut tree = vec![
            request(1, 5, None, a),
            request(1, 6, Some(0), b),
            request(1, 6, Some(0), c),
            request(1, 7, Some(2), d),
            request(1, 5, None, e),
        ];
        for row in &mut tree {
            row.logits = true;
        }
        let out = backend.forward(&tree, &options).unwrap();

        // Every path on its own, in a fork of the same prefix, one token per pass.
        for (path, rows) in [
            (vec![a, b], vec![0, 1]),
            (vec![a, c, d], vec![0, 2, 3]),
            (vec![e], vec![4]),
        ] {
            backend.import_state(2, base.clone()).unwrap();
            for (token, row) in path.iter().zip(&rows) {
                let position = backend.committed_len(2).unwrap();
                let mut single = request(2, position, None, *token);
                single.logits = true;
                let alone = backend.forward(&[single], &options).unwrap();
                same_row(&out, *row, &alone, 0);
                backend.commit(&[0]).unwrap();
            }
        }

        // Committing one branch of the tree gives the state of that path fed alone.
        let again = backend.forward(&tree, &options).unwrap();
        assert_eq!(out, again);
        backend.commit(&[0, 2, 3]).unwrap();
        assert_eq!(backend.committed_len(1), Some(8));
        backend.import_state(3, base.clone()).unwrap();
        feed(&mut backend, 3, &[a, c, d], &options);
        assert_eq!(
            backend.export_state(1).unwrap(),
            backend.export_state(3).unwrap()
        );
        // The pass is gone after a commit.
        assert!(matches!(
            backend.commit(&[4]),
            Err(Error::Core(moe_core::Error::Rows(RowError::NoPendingPass)))
        ));
    }
}

#[test]
fn one_pass_equals_token_by_token() {
    for (mut backend, tokens) in backends() {
        let options = PassOptions { mtp_context: true };
        backend.open(1).unwrap();
        let rows: Vec<RowRequest> = tokens
            .iter()
            .enumerate()
            .map(|(i, &t)| request(1, i as u64, (i > 0).then(|| i as u32 - 1), t))
            .collect();
        let out = backend.forward(&rows, &options).unwrap();
        let all: Vec<u32> = (0..rows.len() as u32).collect();
        backend.commit(&all).unwrap();

        backend.open(2).unwrap();
        for (i, &token) in tokens.iter().enumerate() {
            let alone = backend
                .forward(&[request(2, i as u64, None, token)], &options)
                .unwrap();
            same_row(&out, i, &alone, 0);
            backend.commit(&[0]).unwrap();
        }
        assert_eq!(
            backend.export_state(1).unwrap(),
            backend.export_state(2).unwrap()
        );
        let state = backend.export_state(1).unwrap();
        assert_eq!(state.tokens, tokens);
        assert_eq!(state.mtp_len(), tokens.len() - 1);
        state.check(backend.desc()).unwrap();
    }
}

#[test]
fn rollback_returns_to_the_exact_earlier_state() {
    for (mut backend, tokens) in backends() {
        let options = PassOptions { mtp_context: true };
        backend.open(1).unwrap();
        feed(&mut backend, 1, &tokens[..20], &options);
        let checkpoint = backend.checkpoint(1).unwrap();
        let at20 = backend.export_state(1).unwrap();

        feed(&mut backend, 1, &tokens[20..33], &options);
        let at33 = backend.export_state(1).unwrap();
        let draft = backend.mtp_draft(1, tokens[33], 3).unwrap();
        assert_eq!(
            backend.export_state(1).unwrap(),
            at33,
            "a draft changes nothing"
        );

        // Back, other tokens, back again, the original tokens again.
        backend.rollback(1, &checkpoint).unwrap();
        assert_eq!(backend.export_state(1).unwrap(), at20);
        feed(&mut backend, 1, &tokens[40..47], &options);
        assert_ne!(backend.export_state(1).unwrap(), at20);
        backend.rollback(1, &checkpoint).unwrap();
        assert_eq!(backend.export_state(1).unwrap(), at20);
        feed(&mut backend, 1, &tokens[20..33], &options);
        assert_eq!(backend.export_state(1).unwrap(), at33);
        assert_eq!(backend.mtp_draft(1, tokens[33], 3).unwrap(), draft);

        // A checkpoint from a later position is refused and changes nothing.
        let later = backend.checkpoint(1).unwrap();
        backend.rollback(1, &checkpoint).unwrap();
        assert!(backend.rollback(1, &later).is_err());
        assert_eq!(backend.export_state(1).unwrap(), at20);
    }
}

#[test]
fn errors_are_reported_and_change_nothing() {
    let Some((mut backend, tokens)) = backends().into_iter().next() else {
        return;
    };
    let options = PassOptions::default();
    backend.open(1).unwrap();
    assert!(matches!(backend.open(1), Err(Error::ConversationExists(1))));
    assert!(matches!(
        backend.close(9),
        Err(Error::UnknownConversation(9))
    ));
    assert!(backend.committed_len(9).is_none());
    feed(&mut backend, 1, &tokens[..3], &options);
    let before = backend.export_state(1).unwrap();

    let rows_error = |result: Result<PassOutput, Error>| match result {
        Err(Error::Core(moe_core::Error::Rows(error))) => error,
        other => panic!("expected a row error, got {:?}", other.map(|_| ())),
    };
    assert!(matches!(
        rows_error(backend.forward(&[request(9, 0, None, 1)], &options)),
        RowError::UnknownConversation {
            row: 0,
            conversation: 9
        }
    ));
    assert!(matches!(
        rows_error(backend.forward(&[request(1, 5, None, 1)], &options)),
        RowError::Position {
            row: 0,
            expected: 3,
            found: 5
        }
    ));
    assert!(matches!(
        rows_error(backend.forward(&[request(1, 3, Some(0), 1)], &options)),
        RowError::ParentOutOfOrder { row: 0, parent: 0 }
    ));
    assert!(matches!(
        backend.forward(&[request(1, 3, None, 1 << 30)], &options),
        Err(Error::TokenOutOfRange { .. })
    ));
    // A failed pass leaves nothing to commit.
    assert!(backend.commit(&[0]).is_err());
    // Rows that are no chain.
    backend
        .forward(
            &[request(1, 3, None, 5), request(1, 4, Some(0), 6)],
            &options,
        )
        .unwrap();
    assert!(backend.commit(&[1]).is_err());
    // MTP needs its context from the first token on.
    assert!(matches!(
        backend.forward(
            &[request(1, 3, None, 5)],
            &PassOptions { mtp_context: true }
        ),
        Err(Error::Mtp(_))
    ));
    assert!(matches!(backend.mtp_draft(1, 5, 3), Err(Error::Mtp(_))));
    // A state of the wrong layout is refused.
    let mut broken = before.clone();
    broken.gdp.pop();
    assert!(backend.import_state(2, broken).is_err());
    assert!(backend.committed_len(2).is_none());
    assert_eq!(backend.export_state(1).unwrap(), before);
}

#[test]
fn threaded_logits_equal_the_plain_loop() {
    for (mut backend, tokens) in backends() {
        backend.open(1).unwrap();
        let mut rows: Vec<RowRequest> = (0..4)
            .map(|i| request(1, i, (i > 0).then(|| i as u32 - 1), tokens[i as usize]))
            .collect();
        rows.iter_mut().for_each(|row| row.logits = true);
        let out = backend.forward(&rows, &PassOptions::default()).unwrap();
        for row in 0..rows.len() {
            let serial = backend.model().logits_serial(out.hidden(row));
            assert_eq!(bits(out.logits(row).unwrap()), bits(&serial));
        }
    }
}
