//! What language the generated text is in, counted from common words.
//!
//! The language of a series is that of its tasks. An engine may still reason in English about a
//! German task, and a short run can end before the answer begins; the speed of an engine that
//! drafts tokens depends on the text it really writes. So the detail report says what was
//! written, for the reasoning and the answer apart. This is a count of words, not a judgement
//! of a language model, and it knows English and German only.

use serde_json::{Value, json};

use crate::runner::RunRecord;

/// The generated text of one request.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Written {
    /// Reasoning ("thinking") text, as the endpoint marks it.
    pub reasoning: String,
    /// All other text.
    pub answer: String,
}

/// Common words that only one of the two languages has. Words of both, such as "in", "so",
/// "was" or "will", are left out.
const ENGLISH: &[&str] = &[
    "the", "and", "of", "to", "is", "that", "it", "with", "for", "this", "are", "be", "as", "on",
    "have", "has", "not", "you", "we", "they", "but", "from", "or", "which", "there", "their",
    "its", "if", "by", "at", "should", "can", "would", "need", "each", "when", "then", "what",
];
const GERMAN: &[&str] = &[
    "der", "das", "und", "ist", "nicht", "ein", "eine", "einen", "einem", "einer", "den", "dem",
    "des", "zu", "von", "mit", "auf", "für", "im", "sich", "auch", "es", "sie", "wir", "ich",
    "sind", "wird", "werden", "oder", "aber", "wenn", "dass", "als", "nach", "bei", "aus", "wie",
    "nur", "noch", "kann", "zum", "zur",
];
/// Fewer common words than this say nothing.
const FEWEST: u64 = 5;
/// From this share on, in percent, a text counts as being in one language.
const CLEAR_PCT: u64 = 90;

/// Words of a text, and how many of them are common in one language only.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Words {
    /// All words.
    pub all: u64,
    /// Common English ones.
    pub english: u64,
    /// Common German ones.
    pub german: u64,
}

impl Words {
    /// Counts the words of a text.
    #[must_use]
    pub fn of(text: &str) -> Self {
        let mut words = Self::default();
        for word in text.split(|c: char| !c.is_alphabetic()) {
            if word.is_empty() {
                continue;
            }
            let word = word.to_lowercase();
            words.all += 1;
            words.english += u64::from(ENGLISH.contains(&word.as_str()));
            words.german += u64::from(GERMAN.contains(&word.as_str()));
        }
        words
    }

    fn add(self, other: Self) -> Self {
        Self {
            all: self.all + other.all,
            english: self.english + other.english,
            german: self.german + other.german,
        }
    }

    /// `none` (no words), `unclear` (too few common words, for example code), `en`, `de`, or
    /// `mixed`.
    #[must_use]
    pub fn language(self) -> &'static str {
        let known = self.english + self.german;
        if self.all == 0 {
            "none"
        } else if known < FEWEST {
            "unclear"
        } else if self.english * 100 >= known * CLEAR_PCT {
            "en"
        } else if self.german * 100 >= known * CLEAR_PCT {
            "de"
        } else {
            "mixed"
        }
    }

    fn json(self) -> Value {
        json!({
            "language": self.language(),
            "words": self.all,
            "english_words": self.english,
            "german_words": self.german,
        })
    }
}

/// Reasoning and answer of these runs.
#[must_use]
pub fn words(runs: &[RunRecord]) -> (Words, Words) {
    let texts = runs.iter().flat_map(|run| &run.written);
    texts.fold(Default::default(), |(reasoning, answer), text| {
        (
            Words::add(reasoning, Words::of(&text.reasoning)),
            Words::add(answer, Words::of(&text.answer)),
        )
    })
}

/// The language written in these runs, for the detail report.
#[must_use]
pub fn language_json(runs: &[RunRecord]) -> Value {
    let (reasoning, answer) = words(runs);
    json!({"reasoning": reasoning.json(), "answer": answer.json()})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_language_of_every_text_of_the_corpus() {
        let corpus = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../eval/corpus");
        let mut seen = 0;
        for (dir, language) in [("prose-en", "en"), ("prose-de", "de")] {
            for file in std::fs::read_dir(corpus.join(dir)).expect("corpus") {
                let file = file.expect("entry").path();
                let words = Words::of(&std::fs::read_to_string(&file).expect("text"));
                assert_eq!(words.language(), language, "{}: {words:?}", file.display());
                seen += 1;
            }
        }
        assert!(seen >= 8, "{seen} texts");
    }

    #[test]
    fn what_is_neither() {
        let english = "The keeper of the light went to the shore and it was dark. ";
        let german = "Der Wärter ist nicht mit dem Boot gekommen und wird auf der Insel bleiben. ";
        assert_eq!(Words::of(english).language(), "en");
        assert_eq!(Words::of(german).language(), "de");
        assert_eq!(
            Words::of(&(english.to_owned() + german)).language(),
            "mixed"
        );
        assert_eq!(Words::of("").language(), "none");
        assert_eq!(Words::of("12 + 30 = 42").language(), "none");
        assert_eq!(Words::of("let x = queue.pop();").language(), "unclear");
        // Not inside other words, and in capitals as well.
        assert_eq!(Words::of("Thermometer andere Island").english, 0);
        assert_eq!(Words::of("THE UND").english, 1);
    }
}
