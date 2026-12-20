//! Write path with the toy backend: an exact candidate reproduces the reference text token
//! for token, however it bundles; an inexact one deviates at a rate that grows with its
//! disturbance.

use std::cell::Cell;
use std::rc::Rc;

use moe_eval::corpus::{ByteTokenizer, TokenizedText, Tokenizer};
use moe_eval::toy::{KeyedGumbel, Perturbation, ToyBackend};
use moe_eval::write::{
    Chooser, DraftWriter, Greedy, StepWriter, WriteConfig, WriteReport, Writer, compare_write,
    prompts_from,
};

const VOCAB: usize = 400;

fn reference() -> ToyBackend {
    ToyBackend::new(VOCAB, 20, 0xBEEF)
}

fn prompts() -> Vec<TokenizedText> {
    let texts: Vec<TokenizedText> = [
        "The lighthouse at Carrow Point had not needed a keeper",
        "Eine Wärmepumpe erzeugt keine Wärme, sie verschiebt sie",
        "pub fn push(&mut self, item: T) -> Option<T> {",
        "{\"role\": \"assistant\", \"content\": null, \"tool_calls\": [",
        "| Week | Starts | Primary | Secondary | Notes |",
        "2^10 = 1024, 2^11 = 2048, 2^12 = 4096, 2^13 =",
        "Hallo zusammen, hi all, ich schreibe zweisprachig",
        "Entry 006. 4 January, 12:25. Grey Heron, berth 4,",
    ]
    .iter()
    .enumerate()
    .map(|(i, text)| TokenizedText {
        id: format!("prompt-{i}"),
        tokens: ByteTokenizer.encode(text).unwrap(),
    })
    .collect();
    prompts_from(&texts, 40)
}

/// A draft source that knows the reference text: it replays what a plain greedy or sampled
/// run of `oracle` would write, and gets every `wrong_every`-th proposal wrong on purpose.
fn oracle_drafts<C: Chooser + Copy + 'static>(
    oracle: ToyBackend,
    chooser: C,
    wrong_every: usize,
) -> impl FnMut(&[u32], usize) -> Vec<u32> {
    use moe_core::{Backend, PassOptions, Row, RowRequest};
    let mut backend = oracle;
    let mut calls = 0usize;
    move |text: &[u32], max: usize| {
        if max == 0 {
            return Vec::new();
        }
        let _ = backend.close(9);
        backend.open(9).unwrap();
        let mut out = Vec::new();
        let mut feed: Vec<u32> = text.to_vec();
        let mut position = 0u64;
        while out.len() < max {
            let rows: Vec<RowRequest> = feed
                .iter()
                .enumerate()
                .map(|(i, &token)| RowRequest {
                    row: Row {
                        conversation: 9,
                        position: position + i as u64,
                        parent: i.checked_sub(1).map(|p| p as u32),
                    },
                    token,
                    logits: i + 1 == feed.len(),
                })
                .collect();
            let pass = backend.forward(&rows, &PassOptions::default()).unwrap();
            let all: Vec<u32> = (0..rows.len() as u32).collect();
            backend.commit(&all).unwrap();
            position += feed.len() as u64;
            let mut token = chooser
                .choose(pass.logits(rows.len() - 1).unwrap(), position)
                .unwrap();
            calls += 1;
            if wrong_every > 0 && calls.is_multiple_of(wrong_every) {
                token = (token + 1) % VOCAB as u32;
            }
            out.push(token);
            feed = vec![token];
        }
        out
    }
}

fn run<W: Writer>(candidate: &mut W, chooser: &impl Chooser, new_tokens: usize) -> WriteReport {
    let mut reference = StepWriter::new(reference(), chooser);
    let config = WriteConfig {
        new_tokens,
        ..WriteConfig::default()
    };
    compare_write(
        &mut reference,
        candidate,
        &prompts(),
        &chooser.id(),
        &config,
    )
    .unwrap()
}

fn assert_exact(report: &WriteReport) {
    assert_eq!(report.token_mismatches, 0);
    assert_eq!(report.token_mismatch_rate, 0.0);
    assert_eq!(report.identical_texts, 8);
    assert_eq!(report.summary.kl_max, 0.0);
    assert_eq!(report.summary.logit_err_max, 0.0);
    assert_eq!(report.summary.top1_agreement, 1.0);
    assert_eq!(report.kl_at_mismatch_mean, None);
    assert_eq!(report.kl_at_match_mean, Some(0.0));
    assert_eq!(report.candidate_tokens_discarded, 0);
    assert!(report.per_text.iter().all(|t| t.first_mismatch.is_none()));
    let ci = report.token_mismatch_rate_ci.unwrap();
    assert_eq!((ci.lo, ci.hi), (0.0, 0.0));
}

#[test]
fn exact_step_writer_reproduces_the_reference() {
    for chooser in [
        KeyedGumbel {
            seed: 11,
            temperature: 1.0,
        },
        KeyedGumbel {
            seed: 12,
            temperature: 0.7,
        },
    ] {
        let mut candidate = StepWriter::new(reference(), chooser);
        let report = run(&mut candidate, &chooser, 60);
        assert_exact(&report);
        assert_eq!(report.summary.positions, 8 * 60);
        assert_eq!(report.candidate_rounds, 8 * 60);
        assert_eq!(report.candidate_tokens_per_round, 1.0);
        assert!(report.chooser.starts_with("toy-keyed-gumbel"));
    }
    let mut greedy = StepWriter::new(reference(), Greedy);
    assert_exact(&run(&mut greedy, &Greedy, 40));
}

#[test]
fn exact_bundled_writer_reproduces_the_reference_with_good_and_bad_drafts() {
    let chooser = KeyedGumbel {
        seed: 21,
        temperature: 1.0,
    };
    // Perfect drafts: full rounds. Drafts that are wrong every third token: short rounds.
    // Drafts from another model: almost always rejected. The text must be the same each time.
    let mut rounds = Vec::new();
    for (wrong_every, oracle) in [
        (0, reference()),
        (3, reference()),
        (0, ToyBackend::new(VOCAB, 20, 1)),
    ] {
        let drafts = oracle_drafts(oracle, chooser, wrong_every);
        let mut candidate = DraftWriter::new(reference(), chooser, drafts, 6);
        let report = run(&mut candidate, &chooser, 60);
        assert_exact(&report);
        assert_eq!(report.summary.positions, 8 * 60);
        rounds.push((report.candidate_rounds, report.candidate_tokens_per_round));
    }
    // 60 tokens in rounds of 6 are 10 rounds per text.
    assert_eq!(rounds[0], (80, 6.0));
    assert!(rounds[1].1 > 1.5 && rounds[1].1 < 4.0, "{:?}", rounds[1]);
    assert!(rounds[2].1 < 1.2, "{:?}", rounds[2]);
}

#[test]
fn reference_text_does_not_depend_on_the_candidate() {
    let chooser = KeyedGumbel {
        seed: 5,
        temperature: 1.0,
    };
    let mut exact = StepWriter::new(reference(), chooser);
    let a = run(&mut exact, &chooser, 50);
    let noisy = reference().perturbed(Perturbation::LogitNoise {
        sigma: 0.5,
        seed: 3,
    });
    let mut candidate = DraftWriter::new(noisy, chooser, oracle_drafts(reference(), chooser, 0), 5);
    let b = run(&mut candidate, &chooser, 50);
    for (x, y) in a.per_text.iter().zip(&b.per_text) {
        assert_eq!(x.reference_text_sha256, y.reference_text_sha256);
    }
    assert!(b.token_mismatches > 0);
}

#[test]
fn inexact_writer_deviates_in_proportion_to_its_disturbance() {
    let chooser = KeyedGumbel {
        seed: 31,
        temperature: 1.0,
    };
    let mut previous: Option<WriteReport> = None;
    for sigma in [0.05f32, 0.2, 0.8] {
        let noisy = reference().perturbed(Perturbation::LogitNoise { sigma, seed: 4 });
        // The candidate drafts with the reference text as oracle and verifies with its own,
        // disturbed logits: a writer that is fast and not exact.
        let drafts = oracle_drafts(reference(), chooser, 0);
        let mut candidate = DraftWriter::new(noisy, chooser, drafts, 6);
        let report = run(&mut candidate, &chooser, 100);
        let s = &report.summary;
        assert_eq!(s.positions, 800);

        // Every position was compared under the reference prefix: the KL divergence is that
        // of independent logit noise, sigma²/2 times a factor between 0.3 and 1.
        let in_units = s.kl_mean / (f64::from(sigma).powi(2) / 2.0);
        assert!((0.3..1.05).contains(&in_units), "sigma {sigma}: {in_units}");

        // Sampling with shared noise disagrees about as often as the distributions differ:
        // the mismatch rate is of the order of the total variation, roughly sqrt(KL / 2),
        // and never more than a few times that.
        let scale = (s.kl_mean / 2.0).sqrt();
        assert!(
            report.token_mismatch_rate < 4.0 * scale + 0.01,
            "sigma {sigma}"
        );
        if sigma >= 0.2 {
            assert!(report.token_mismatch_rate > 0.2 * scale, "sigma {sigma}");
            assert!(report.token_mismatches > 0);
            // Where the tokens differ the distributions differ more than elsewhere.
            assert!(report.kl_at_mismatch_mean.unwrap() > 0.0);
            assert!(report.identical_texts < 8);
            let ci = report.token_mismatch_rate_ci.unwrap();
            assert!(ci.lo <= report.token_mismatch_rate && report.token_mismatch_rate <= ci.hi);
        }
        assert_eq!(
            report.token_mismatches,
            report.per_text.iter().map(|t| t.mismatches).sum::<usize>()
        );
        for text in &report.per_text {
            assert_eq!(text.first_mismatch.is_some(), text.mismatches > 0);
            assert_eq!(text.positions, 100);
        }
        if let Some(before) = &previous {
            assert!(report.token_mismatch_rate >= before.token_mismatch_rate);
            assert!(s.kl_mean > 4.0 * before.summary.kl_mean);
            // More mismatches cut more rounds short.
            assert!(report.candidate_tokens_per_round <= before.candidate_tokens_per_round + 0.05);
        }
        previous = Some(report);
    }
}

#[test]
fn forcing_puts_the_candidate_back_on_the_reference_text() {
    // A candidate built from another model disagrees with the reference at most positions.
    // After the comparison its text must be the reference text: its state is the state after
    // the reference prefix. We check that through the rows it delivers: once the candidate
    // is swapped for the reference model mid-way, everything matches.
    let chooser = Greedy;
    let other = ToyBackend::new(VOCAB, 20, 0xD1FF);
    let drafts = oracle_drafts(ToyBackend::new(VOCAB, 20, 0xD1FF), chooser, 0);
    let mut candidate = DraftWriter::new(other, chooser, drafts, 4);
    let report = run(&mut candidate, &chooser, 40);
    assert!(
        report.token_mismatch_rate > 0.5,
        "{}",
        report.token_mismatch_rate
    );
    assert!(report.candidate_tokens_discarded > 0);
    assert_eq!(report.summary.positions, 8 * 40);
    assert!(report.summary.kl_mean > 0.1);
    assert_eq!(report.identical_texts, 0);

    // The same model as candidate, forced at every position by hand in a scripted run:
    // a writer whose first token of every round is wrong and whose rows are the reference's.
    struct Stubborn<W: Writer> {
        inner: W,
        forced: Rc<Cell<usize>>,
    }
    impl<W: Writer> Writer for Stubborn<W> {
        type Error = W::Error;
        fn vocab(&self) -> usize {
            self.inner.vocab()
        }
        fn start(&mut self, prompt: &[u32]) -> Result<(), W::Error> {
            self.inner.start(prompt)
        }
        fn round(
            &mut self,
            max: usize,
            tokens: &mut Vec<u32>,
            logits: &mut Vec<f32>,
        ) -> Result<(), W::Error> {
            let before = tokens.len();
            self.inner.round(max, tokens, logits)?;
            // Report a wrong first token although the logits are right.
            tokens[before] = (tokens[before] + 1) % VOCAB as u32;
            Ok(())
        }
        fn force(&mut self, keep: usize, token: u32) -> Result<(), W::Error> {
            self.forced.set(self.forced.get() + 1);
            self.inner.force(keep, token)
        }
    }
    let forced = Rc::new(Cell::new(0));
    let drafts = oracle_drafts(reference(), chooser, 0);
    let mut stubborn = Stubborn {
        inner: DraftWriter::new(reference(), chooser, drafts, 4),
        forced: forced.clone(),
    };
    let report = run(&mut stubborn, &chooser, 40);
    // Every round is cut at its first token and forced; because forcing really restores the
    // reference prefix, the logits of every position are exactly the reference's.
    assert_eq!(report.token_mismatches, 8 * 40);
    assert_eq!(forced.get(), 8 * 40);
    assert_eq!(report.summary.kl_max, 0.0);
    assert_eq!(report.summary.logit_err_max, 0.0);
    assert!(report.candidate_tokens_discarded > 0);
}

#[test]
fn protocol_violations_are_errors() {
    struct Silent(usize);
    impl Writer for Silent {
        type Error = moe_eval::write::WriterError;
        fn vocab(&self) -> usize {
            VOCAB
        }
        fn start(&mut self, _prompt: &[u32]) -> Result<(), Self::Error> {
            Ok(())
        }
        fn round(
            &mut self,
            _max: usize,
            tokens: &mut Vec<u32>,
            logits: &mut Vec<f32>,
        ) -> Result<(), Self::Error> {
            for _ in 0..self.0 {
                tokens.push(0);
            }
            logits.resize(self.0.saturating_sub(1) * VOCAB, 0.0);
            Ok(())
        }
        fn force(&mut self, _keep: usize, _token: u32) -> Result<(), Self::Error> {
            Ok(())
        }
    }
    let config = WriteConfig::default();
    for bad in [0usize, 2, 1000] {
        let mut reference = StepWriter::new(reference(), Greedy);
        let error = compare_write(
            &mut reference,
            &mut Silent(bad),
            &prompts(),
            "greedy",
            &config,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("candidate round delivered"), "{error}");
    }
    let mut a = StepWriter::new(reference(), Greedy);
    let mut b = StepWriter::new(ToyBackend::new(VOCAB + 1, 20, 1), Greedy);
    assert!(compare_write(&mut a, &mut b, &prompts(), "greedy", &config).is_err());
    let mut c = StepWriter::new(reference(), Greedy);
    let zero = WriteConfig {
        new_tokens: 0,
        ..config
    };
    assert!(compare_write(&mut a, &mut c, &prompts(), "greedy", &zero).is_err());
    let empty = vec![TokenizedText {
        id: "e".into(),
        tokens: vec![],
    }];
    assert!(compare_write(&mut a, &mut c, &empty, "greedy", &config).is_err());
    // A step writer cannot be used before start.
    let mut unstarted = StepWriter::new(reference(), Greedy);
    assert!(
        unstarted
            .round(1, &mut Vec::new(), &mut Vec::new())
            .is_err()
    );
}
