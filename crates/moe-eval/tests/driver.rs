//! The engine's write path (the draft driver of `moe-draft`), the production sampler and write
//! packs, with the toy backend. Runs without model files.

use std::cell::RefCell;
use std::rc::Rc;

use moe_draft::{DraftSource, Policy, Proposal};
use moe_eval::choose::SampleChooser;
use moe_eval::corpus::{ByteTokenizer, TokenizedText, Tokenizer};
use moe_eval::describe::{CorpusInfo, ModelInfo, SideInfo};
use moe_eval::draft::{DraftSettings, DriverWriter};
use moe_eval::pack::{Encoding, PackBuilder, PackMeta, ReplayWriter, WritePackInfo};
use moe_eval::read::PositionSelect;
use moe_eval::toy::{Perturbation, ToyBackend};
use moe_eval::write::{
    Chooser, StepWriter, WriteConfig, WriteReport, Writer, compare_write, prompts_from,
};

const VOCAB: usize = 300;
const NEW: usize = 40;

fn reference() -> ToyBackend {
    ToyBackend::new(VOCAB, 16, 0xC0FFEE)
}

fn prompts() -> Vec<TokenizedText> {
    let texts: Vec<TokenizedText> = [
        "The lighthouse at Carrow Point had not needed a keeper",
        "Eine Wärmepumpe erzeugt keine Wärme, sie verschiebt sie",
        "pub fn push(&mut self, item: T) -> Option<T> {",
        "| Week | Starts | Primary | Secondary | Notes |",
        "2^10 = 1024, 2^11 = 2048, 2^12 = 4096, 2^13 =",
    ]
    .iter()
    .enumerate()
    .map(|(i, text)| TokenizedText {
        id: format!("prompt-{i}"),
        tokens: ByteTokenizer.encode(text).unwrap(),
    })
    .collect();
    prompts_from(&texts, 24)
}

/// What the reference writes after every prompt.
fn reference_texts(chooser: &SampleChooser) -> Vec<Vec<u32>> {
    let mut writer = StepWriter::new(reference(), chooser.clone());
    prompts()
        .iter()
        .map(|prompt| {
            writer.start(&prompt.tokens).unwrap();
            let mut text = prompt.tokens.clone();
            let (mut tokens, mut rows) = (Vec::new(), Vec::new());
            while text.len() < prompt.tokens.len() + NEW {
                tokens.clear();
                writer.round(1, &mut tokens, &mut rows).unwrap();
                text.extend_from_slice(&tokens);
            }
            text
        })
        .collect()
}

/// Proposes the continuation of whichever known text the history is a prefix of.
struct Known {
    texts: Vec<Vec<u32>>,
    asked: Rc<RefCell<usize>>,
}

impl DraftSource for Known {
    fn name(&self) -> &str {
        "known"
    }

    fn propose(&mut self, _conversation: u64, history: &[u32], max_len: usize, out: &mut Proposal) {
        *self.asked.borrow_mut() += 1;
        if let Some(text) = self
            .texts
            .iter()
            .find(|t| t.len() > history.len() && t.starts_with(history))
        {
            for &token in text[history.len()..].iter().take(max_len) {
                out.push_chain(token, 0.95);
            }
        }
    }
}

fn config() -> WriteConfig {
    WriteConfig {
        new_tokens: NEW,
        ..WriteConfig::default()
    }
}

fn run<R: Writer, C: Writer>(
    reference: &mut R,
    candidate: &mut C,
    chooser: &SampleChooser,
) -> WriteReport {
    compare_write(reference, candidate, &prompts(), &chooser.id(), &config()).unwrap()
}

#[test]
fn the_draft_driver_writes_the_reference_text_in_bundles() {
    for chooser in [SampleChooser::greedy(), SampleChooser::vendor(3)] {
        let asked = Rc::new(RefCell::new(0));
        let mut candidate =
            DriverWriter::new(reference(), chooser.clone(), DraftSettings::default());
        candidate
            .add_source(Box::new(Known {
                texts: reference_texts(&chooser),
                asked: Rc::clone(&asked),
            }))
            .unwrap();
        let mut step = StepWriter::new(reference(), chooser.clone());
        let report = run(&mut step, &mut candidate, &chooser);
        assert_eq!(report.token_mismatches, 0);
        assert_eq!(report.identical_texts, 5);
        assert_eq!(report.summary.kl_max, 0.0);
        assert_eq!(report.summary.logit_err_max, 0.0);
        assert!(
            report.candidate_tokens_per_round > 3.0,
            "{}",
            report.candidate_tokens_per_round
        );
        assert!(*asked.borrow() > 0);
        assert!(candidate.stats().accepted_draft_rows > 0);
        assert!(candidate.description().contains("policy gate"));
    }
}

#[test]
fn the_numbers_do_not_depend_on_how_the_candidate_drafts() {
    let chooser = SampleChooser::vendor(9);
    let noisy = || {
        reference().perturbed(Perturbation::LogitNoise {
            sigma: 0.4,
            seed: 2,
        })
    };
    // The noisy model's own free text as drafts: rounds run past the first difference from
    // the reference, so the rest of a round is discarded and the writer returns to the round's
    // checkpoint.
    let own: Vec<Vec<u32>> = {
        let mut writer = StepWriter::new(noisy(), chooser.clone());
        prompts()
            .iter()
            .map(|prompt| {
                writer.start(&prompt.tokens).unwrap();
                let mut text = prompt.tokens.clone();
                let (mut tokens, mut rows) = (Vec::new(), Vec::new());
                while text.len() < prompt.tokens.len() + NEW {
                    tokens.clear();
                    writer.round(1, &mut tokens, &mut rows).unwrap();
                    text.extend_from_slice(&tokens);
                }
                text
            })
            .collect()
    };
    let mut reports = Vec::new();
    for (texts, policy) in [
        (own, Policy::Gate),
        (reference_texts(&chooser), Policy::Gate),
        (Vec::new(), Policy::FixedDepth(4)),
        (Vec::new(), Policy::Off),
    ] {
        let mut candidate = DriverWriter::new(
            noisy(),
            chooser.clone(),
            DraftSettings {
                policy,
                ..DraftSettings::default()
            },
        );
        candidate
            .add_source(Box::new(Known {
                texts,
                asked: Rc::new(RefCell::new(0)),
            }))
            .unwrap();
        let mut step = StepWriter::new(reference(), chooser.clone());
        reports.push(run(&mut step, &mut candidate, &chooser));
    }
    assert!(reports[0].token_mismatches > 0);
    assert!(reports[0].candidate_tokens_discarded > 0);
    assert!(reports[1].candidate_tokens_per_round > 1.0);
    assert_eq!(reports[3].candidate_tokens_per_round, 1.0);
    for other in &reports[1..] {
        assert_eq!(other.summary, reports[0].summary);
        assert_eq!(other.per_text, reports[0].per_text);
        assert_eq!(other.token_mismatches, reports[0].token_mismatches);
    }
}

fn meta() -> PackMeta {
    PackMeta {
        model: ModelInfo {
            id: String::from("toy"),
            files: Vec::new(),
        },
        reference: SideInfo {
            engine: String::from("moe"),
            tier: String::from("exact"),
            ..SideInfo::default()
        },
        corpus: CorpusInfo::default(),
    }
}

/// Writes a write pack of the reference, stopping after `stop` texts (to test resuming).
fn build_write_pack(
    path: &std::path::Path,
    chooser: &SampleChooser,
    stop: Option<usize>,
) -> Option<String> {
    let mut builder = PackBuilder::open(
        path,
        VOCAB,
        Encoding::F32Logits,
        &meta(),
        PositionSelect::default(),
        Some(WritePackInfo {
            chooser: chooser.id(),
            prompt_tokens: 24,
            new_tokens: NEW,
        }),
    )
    .unwrap();
    let mut writer = StepWriter::new(reference(), chooser.clone());
    let prompts = prompts();
    for prompt in &prompts[builder.done().len()..] {
        if stop.is_some_and(|s| builder.done().len() >= s) {
            return None;
        }
        writer.start(&prompt.tokens).unwrap();
        let mut text = prompt.tokens.clone();
        let mut rows = Vec::new();
        let mut tokens = Vec::new();
        while text.len() < prompt.tokens.len() + NEW {
            tokens.clear();
            writer.round(1, &mut tokens, &mut rows).unwrap();
            text.extend_from_slice(&tokens);
        }
        let from = prompt.tokens.len() - 1;
        let mut part = builder
            .begin_text(&prompt.id, &text, Some(from), Some(from + NEW))
            .unwrap();
        assert_eq!(part.expected_rows(), NEW);
        assert!(!part.wants(from - 1) && part.wants(from) && !part.wants(from + NEW));
        for row in rows.as_chunks::<VOCAB>().0 {
            part.push_row(row).unwrap();
        }
        part.finish().unwrap();
    }
    Some(builder.finish().unwrap().content_sha256)
}

#[test]
fn a_write_pack_replays_the_reference() {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("moe-eval-write-pack");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let chooser = SampleChooser::vendor(4);

    // Straight through, and interrupted after two texts and resumed: the same file.
    let straight = build_write_pack(&dir.join("straight.refpack"), &chooser, None).unwrap();
    let resumed_path = dir.join("resumed.refpack");
    assert!(build_write_pack(&resumed_path, &chooser, Some(2)).is_none());
    assert!(dir.join("resumed.refpack.parts").exists());
    let resumed = build_write_pack(&resumed_path, &chooser, None).unwrap();
    assert_eq!(straight, resumed);
    assert_eq!(
        std::fs::read(dir.join("straight.refpack")).unwrap(),
        std::fs::read(&resumed_path).unwrap()
    );
    assert!(!dir.join("resumed.refpack.parts").exists());

    // Replayed against a noisy candidate: the same numbers as the live reference.
    let noisy = || {
        reference().perturbed(Perturbation::LogitNoise {
            sigma: 0.3,
            seed: 8,
        })
    };
    let mut live_ref = StepWriter::new(reference(), chooser.clone());
    let mut candidate = DriverWriter::new(noisy(), chooser.clone(), DraftSettings::default());
    let live = run(&mut live_ref, &mut candidate, &chooser);

    let mut replay = ReplayWriter::open(&resumed_path).unwrap();
    assert_eq!(replay.info().new_tokens, NEW);
    let mut candidate = DriverWriter::new(noisy(), chooser.clone(), DraftSettings::default());
    let replayed = run(&mut replay, &mut candidate, &chooser);
    assert_eq!(replay.finish().unwrap(), straight);
    assert_eq!(replayed.summary, live.summary);
    assert_eq!(replayed.per_text, live.per_text);
    assert!(live.token_mismatches > 0);

    // Skipping the first texts (a resumed comparison) still verifies the whole pack.
    let mut replay = ReplayWriter::open(&resumed_path).unwrap();
    replay.skip().unwrap();
    replay.skip().unwrap();
    let mut candidate = DriverWriter::new(noisy(), chooser.clone(), DraftSettings::default());
    let rest = compare_write(
        &mut replay,
        &mut candidate,
        &prompts()[2..],
        &chooser.id(),
        &config(),
    )
    .unwrap();
    assert_eq!(rest.per_text, live.per_text[2..]);
    assert_eq!(replay.finish().unwrap(), straight);

    // A replayed reference is never forced, and refuses a prompt it does not continue.
    let mut replay = ReplayWriter::open(&resumed_path).unwrap();
    assert!(replay.force(0, 1).is_err());
    assert!(replay.start(&[1, 2, 3]).is_err());

    // Another plan for the same pack is refused while its parts exist.
    let other = dir.join("other.refpack");
    assert!(build_write_pack(&other, &chooser, Some(1)).is_none());
    let refused = PackBuilder::open(
        &other,
        VOCAB,
        Encoding::F32Logits,
        &meta(),
        PositionSelect::default(),
        Some(WritePackInfo {
            chooser: SampleChooser::greedy().id(),
            prompt_tokens: 24,
            new_tokens: NEW,
        }),
    );
    assert!(refused.is_err());
}
