//! Texts beside the prompt that copied chains may follow ([`Driver::start_with_texts`]): the
//! tokens stay the same, the chains are used, and none leaves its text or its conversation.

use std::collections::HashMap;

use moe_draft::toy::{NoisePicker, TestRng, ToyConfig, ToyModel};
use moe_draft::{
    COPY_TEXT_TOKENS, ConversationId, CopyConfig, DraftRequest, Driver, DriverConfig, FinishReason,
    ModelDraft, Policy, Row, RowModel, Stats, StopRules, Token, TokenPicker,
};

const VOCAB: u32 = 1_000_000;
/// What the model says behind a wrong token.
const LOST: Token = 999_999;

/// Writes a given text, whatever is proposed; behind a wrong token it says [`LOST`].
#[derive(Default)]
struct Script {
    /// Prompt and answer of every conversation.
    texts: HashMap<ConversationId, Vec<Token>>,
    at: HashMap<ConversationId, usize>,
    pass: Vec<(Row, bool)>,
    /// Every drafted token that was computed: conversation, position, token.
    drafted: Vec<(ConversationId, usize, Token)>,
}

impl RowModel for Script {
    type Error = String;

    fn vocab_size(&self) -> u32 {
        VOCAB
    }

    fn prefill(&mut self, c: ConversationId, tokens: &[Token]) -> Result<(), String> {
        assert!(self.texts[&c].starts_with(tokens), "the prompt was changed");
        self.at.insert(c, tokens.len());
        Ok(())
    }

    fn run_pass(
        &mut self,
        rows: &[Row],
        _: &dyn TokenPicker,
        picked: &mut Vec<Token>,
    ) -> Result<(), String> {
        self.pass.clear();
        for row in rows {
            assert!(row.token < VOCAB, "token {} was computed", row.token);
            let text = &self.texts[&row.conversation];
            let at = row.position as usize;
            let before = row.parent.is_none_or(|p| self.pass[p as usize].1);
            let right = before && text.get(at) == Some(&row.token);
            if row.parent.is_some() {
                self.drafted.push((row.conversation, at, row.token));
            }
            picked.push(if right {
                text.get(at + 1).copied().unwrap_or(LOST)
            } else {
                LOST
            });
            self.pass.push((*row, right));
        }
        Ok(())
    }

    fn commit(
        &mut self,
        accepted: &[u32],
        _: &[DraftRequest],
        _: &mut Vec<ModelDraft>,
    ) -> Result<(), String> {
        for &i in accepted {
            let (row, right) = self.pass[i as usize];
            let at = self.at.get_mut(&row.conversation).unwrap();
            assert!(right && *at == row.position as usize, "a wrong row is kept");
            *at += 1;
        }
        Ok(())
    }

    fn release(&mut self, c: ConversationId) {
        self.at.remove(&c);
    }
}

fn config(copy: CopyConfig) -> DriverConfig {
    DriverConfig {
        policy: Policy::FixedDepth(1),
        max_rows_per_pass: 128,
        copy,
        ..DriverConfig::default()
    }
}

fn copies() -> [CopyConfig; 3] {
    let edits = CopyConfig {
        edits: true,
        ..CopyConfig::up_to(8)
    };
    let blocks = CopyConfig {
        blocks: 128,
        ..edits
    };
    [CopyConfig::rows(4), edits, blocks]
}

const PICKER: NoisePicker = NoisePicker {
    seed: 1,
    temperature: 0.0,
};

type Rows = Vec<(ConversationId, usize, Token)>;

/// Writes `answer` behind `prompt`: its counters and all drafted rows.
fn write(
    copy: CopyConfig,
    prompt: &[Token],
    texts: &[Vec<Token>],
    answer: &[Token],
) -> (Stats, Rows) {
    let mut model = Script::default();
    model.texts.insert(1, [prompt, answer].concat());
    let mut driver = Driver::new(model, PICKER, config(copy));
    let stop = StopRules::max_new_tokens(answer.len() as u64);
    driver.start_with_texts(1, prompt, texts, stop).unwrap();
    driver.run().unwrap();
    assert_eq!(driver.generated(1).unwrap(), answer);
    (driver.stats().clone(), driver.model().drafted.clone())
}

/// `n` lines of 6 tokens each, and the same with a number of two tokens in front.
fn listing(first: Token, n: u32) -> (Vec<Token>, Vec<Token>) {
    let (mut plain, mut numbered) = (Vec::new(), Vec::new());
    for i in 0..n {
        let line = (0..6).map(|k| if k == 5 { 10 } else { first + 6 * i + k });
        numbered.extend([20 + i % 10, 30]);
        numbered.extend(line.clone());
        plain.extend(line);
    }
    (plain, numbered)
}

#[test]
fn a_file_without_its_line_numbers_is_copied() {
    let (plain, numbered) = listing(1000, 60);
    for copy in copies() {
        let (before, _) = write(copy, &numbered, &[], &plain);
        let (after, _) = write(copy, &numbered, std::slice::from_ref(&plain), &plain);
        assert_eq!((before.copy.text_rows, before.copy.text_accepted), (0, 0));
        assert!(after.copy.text_accepted > 200, "{:?}", after.copy);
        assert!(
            2 * after.passes < before.passes,
            "{} instead of {} passes",
            after.passes,
            before.passes
        );
    }
}

/// Two files in a row are not one, and the last one does not go on into the prompt.
#[test]
fn no_chain_leaves_its_text() {
    let texts: Vec<Vec<Token>> = (0..3).map(|i| listing(1000 * (i + 1), 40).0).collect();
    let (_, prompt) = listing(9000, 40);
    for copy in copies() {
        for text in &texts {
            // The answer ends every copy elsewhere than the source goes on.
            let answer = [&text[..], &[77, 78, 79], &text[60..], &[80]].concat();
            let (stats, rows) = write(copy, &prompt, &texts, &answer);
            assert!(stats.copy.text_accepted > 100, "{:?}", stats.copy);
            for (_, at, token) in rows {
                assert!(text.contains(&token), "{token} at {at}: from elsewhere");
            }
        }
    }
}

/// Whoever quotes the listing with its numbers copies the prompt, as without the texts.
#[test]
fn a_listing_is_still_quoted_with_its_numbers() {
    let (plain, numbered) = listing(1000, 60);
    let texts = [plain.clone(), plain];
    for copy in copies() {
        let (before, _) = write(copy, &numbered, &[], &numbered);
        let (after, _) = write(copy, &numbered, &texts, &numbered);
        assert_eq!(after.passes, before.passes);
        assert_eq!(after.copy, before.copy);
    }
}

/// Texts that have nothing to do with the answer, or go wrong after a few tokens, change no
/// token, whatever the policy and the noise.
#[test]
fn wrong_texts_change_no_token() {
    let toy = ToyConfig {
        vocab: 12,
        order: 2,
        mtp_depth: 2,
        ..ToyConfig::default()
    };
    let (mut right, mut wrong) = (0, 0);
    for run in 0..300u64 {
        let mut rng = TestRng(run + 1);
        let picker = NoisePicker {
            seed: run,
            temperature: [0.0, 0.3, 0.8][rng.below(3) as usize],
        };
        let prompt: Vec<Token> = (0..20).map(|_| rng.below(12) as Token).collect();
        let write = |copy, texts: &[Vec<Token>], policy| {
            let cfg = DriverConfig {
                policy,
                ..config(copy)
            };
            let mut driver = Driver::new(ToyModel::new(toy), picker, cfg);
            let stop = StopRules::max_new_tokens(150);
            driver.start_with_texts(1, &prompt, texts, stop).unwrap();
            driver.run().unwrap();
            (
                driver.generated(1).unwrap().to_vec(),
                driver.stats().copy.clone(),
            )
        };
        let (plain, _) = write(CopyConfig::default(), &[], Policy::Off);
        // The answer itself, with a wrong token now and then, between tokens by chance and
        // some no model has.
        let mut near = plain.clone();
        for t in &mut near {
            if rng.below(15) == 0 {
                *t = rng.below(14) as Token;
            }
        }
        let chance = (0..80).map(|_| rng.below(13) as Token).collect();
        let texts = [chance, near, vec![Token::MAX, 3, Token::MAX], Vec::new()];
        let policy = [Policy::OneOrTwo, Policy::Gate, Policy::FixedDepth(1)][run as usize % 3];
        let copy = CopyConfig {
            start: 1 + rng.below(8) as usize,
            ..copies()[rng.below(3) as usize]
        };
        let (tokens, stats) = write(copy, &texts, policy);
        assert_eq!(tokens, plain, "run {run}");
        right += stats.text_accepted;
        wrong += stats.text_rows - stats.text_accepted;
    }
    assert!(right > 1000 && wrong > 1000, "{right} right, {wrong} wrong");
}

/// Two conversations write at once: each copies from its own texts alone. One is given up, the
/// other goes on, and a new one under the same name has nothing of the old one.
#[test]
fn texts_belong_to_one_conversation() {
    let (plain, numbered) = listing(1000, 60);
    let (other, other_numbered) = listing(5000, 60);
    let mut model = Script::default();
    model.texts.insert(1, [&numbered[..], &plain].concat());
    model
        .texts
        .insert(2, [&other_numbered[..], &other].concat());
    let mut driver = Driver::new(model, PICKER, config(CopyConfig::up_to(8)));
    let stop = || StopRules::max_new_tokens(360);
    let texts = std::slice::from_ref(&plain);
    driver
        .start_with_texts(1, &numbered, texts, stop())
        .unwrap();
    let texts = std::slice::from_ref(&other);
    driver
        .start_with_texts(2, &other_numbered, texts, stop())
        .unwrap();
    for _ in 0..60 {
        driver.step().unwrap();
    }
    assert_eq!(driver.active(), 2);
    let both = driver.stats().copy.clone();
    assert!(both.text_accepted > 20, "{both:?}");
    let written = driver.remove(1).unwrap();
    assert!(plain.starts_with(&written) && written.len() < plain.len());
    driver.run().unwrap();
    assert_eq!(driver.generated(2).unwrap(), other);
    for (c, _, token) in &driver.model().drafted {
        assert_eq!(*token >= 5000, *c == 2 && *token > 30, "{token} for {c}");
    }
    // Conversation 1 again, without texts.
    let before = driver.stats().copy.text_rows;
    driver.start(1, &numbered, stop()).unwrap();
    driver.run().unwrap();
    assert_eq!(driver.generated(1).unwrap(), plain);
    assert_eq!(driver.stats().copy.text_rows, before);
}

/// An end token in the middle of a chain or a block ends the answer there; an answer given up
/// there leaves nothing behind for the next one under the same name.
#[test]
fn an_answer_ends_in_the_middle_of_a_chain() {
    let (plain, numbered) = listing(1000, 200);
    let texts = std::slice::from_ref(&plain);
    for copy in copies() {
        let (mut inside, mut widest) = (0, 0);
        for end in (0..plain.len()).step_by(7).filter(|end| end % 6 != 5) {
            let mut model = Script::default();
            model.texts.insert(1, [&numbered[..], &plain].concat());
            let mut driver = Driver::new(model, PICKER, config(copy));
            let stop = StopRules {
                eos: vec![plain[end]],
                ..StopRules::max_new_tokens(5000)
            };
            driver.start_with_texts(1, &numbered, texts, stop).unwrap();
            let mut last = 0;
            while driver.active() > 0 {
                last = driver.step().unwrap().rows;
            }
            assert_eq!(driver.generated(1).unwrap(), &plain[..=end]);
            assert_eq!(driver.finish_reason(1), Some(FinishReason::Eos(plain[end])));
            let beyond = numbered.len() + end;
            inside += usize::from(driver.model().drafted.iter().any(|r| r.1 > beyond));
            widest = widest.max(last);
            // The same again, given up after some passes, and then to its end.
            driver.remove(1).unwrap();
            for passes in [Some(end / 7), None] {
                let stop = StopRules::max_new_tokens(plain.len() as u64);
                driver.start_with_texts(1, &numbered, texts, stop).unwrap();
                for _ in 0..passes.unwrap_or(usize::MAX) {
                    if driver.active() == 0 {
                        break;
                    }
                    driver.step().unwrap();
                }
                let written = driver.remove(1).unwrap();
                assert!(plain.starts_with(&written));
                assert!(passes.is_some() || written == plain);
            }
        }
        assert!(inside > 50, "{inside} ends in the middle of a chain");
        assert_eq!(widest >= 32, copy.blocks > 0, "{widest} rows");
    }
}

/// More than fits is left out, the oldest first; the answer is the same.
#[test]
fn too_much_text_is_left_out() {
    let (plain, numbered) = listing(1000, 60);
    let large = vec![7; COPY_TEXT_TOKENS];
    let copy = CopyConfig::up_to(8);
    let used = |texts: &[Vec<Token>]| write(copy, &numbered, texts, &plain).0.copy.text_rows;
    assert!(used(&[large.clone(), plain.clone()]) > 200);
    assert_eq!(used(&[plain.clone(), large]), 0);
}

/// Lines that hold the same word, [`NAME`], between tokens of their own, without and with numbers.
const NAME: Token = 50;
const RENAMED: Token = 51;

fn named(first: Token, n: u32) -> (Vec<Token>, Vec<Token>) {
    let (mut plain, mut numbered) = listing(first, n);
    plain.iter_mut().skip(3).step_by(6).for_each(|t| *t = NAME);
    numbered
        .iter_mut()
        .skip(5)
        .step_by(8)
        .for_each(|t| *t = NAME);
    (plain, numbered)
}

/// A word renamed in one place only is proposed once more, not in every line that follows: that
/// the other view of the file has the old word too is no reason to go there.
#[test]
fn a_name_changed_once_is_proposed_once() {
    let head: Vec<Token> = (500..512).collect();
    let (plain, numbered) = named(1000, 40);
    let text = [&head[..], &plain].concat();
    let prompt = [&head[..], &[29, 30], &numbered].concat();
    let mut answer = text.clone();
    answer[head.len() + 3] = RENAMED;
    for copy in copies() {
        let (alone, _) = write(copy, &text, &[], &answer);
        let (stats, rows) = write(copy, &prompt, std::slice::from_ref(&text), &answer);
        let proposed = rows.iter().filter(|r| r.2 == RENAMED).count();
        assert_eq!(proposed, usize::from(copy.edits), "{:?}", stats.copy);
        assert!(
            stats.passes <= alone.passes + 1,
            "{} passes, {} with one view of the file",
            stats.passes,
            alone.passes
        );
    }
}

/// Where the copy goes over from a text into the prompt or back, the places in between were never
/// copied: that the old name stands there is no evidence against renaming it from now on.
#[test]
fn places_that_were_never_copied_say_nothing() {
    let (start, numbered_start) = listing(1000, 20);
    let (end, numbered_end) = named(3000, 20);
    let other: Vec<Token> = (0..60)
        .map(|i| if i % 6 == 3 { NAME } else { 7000 + i })
        .collect();
    let renamed = |tokens: &[Token]| -> Vec<Token> {
        let new = |&t: &Token| if t == NAME { RENAMED } else { t };
        tokens.iter().map(new).collect()
    };
    let plain = [&start[..], &end].concat();
    let numbered = [&numbered_start[..], &numbered_end].concat();
    // From the text into the prompt, and from one text over the prompt into a later one.
    let there = (
        vec![plain.clone()],
        [&other[..], &numbered].concat(),
        [&start[..], &renamed(&numbered_end)].concat(),
    );
    let back = (
        vec![start.clone(), [&other[..], &plain].concat()],
        numbered.clone(),
        [&start[..60], &numbered_start[80..], &renamed(&end)].concat(),
    );
    for (texts, prompt, answer) in [there, back] {
        for copy in copies().into_iter().filter(|c| c.edits) {
            let (stats, rows) = write(copy, &prompt, &texts, &answer);
            let right = |r: &&(ConversationId, usize, Token)| {
                r.2 == RENAMED && answer[r.1 - prompt.len()] == RENAMED
            };
            let proposed = rows.iter().filter(right).count();
            assert!(proposed >= 18, "{proposed} of 19, {:?}", stats.copy);
        }
    }
}
