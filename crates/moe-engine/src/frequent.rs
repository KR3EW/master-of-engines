//! Built-in frequency lists for the draft short list ([`crate::DraftShortlist`]).
//!
//! A cheap draft head reads only the rows of the output matrix of the tokens on a short list.
//! The list of a conversation is a fixed list of frequent tokens plus the tokens of the
//! conversation itself. The fixed part comes from here: per model family a small data file,
//! counted with the model's tokenizer over texts of this repository (English and German prose,
//! source code), with
//!
//! - tokens every list holds (control tokens of the prompt format, whitespace, digits, short
//!   punctuation, frequent word starts),
//! - a ranking that weighs English, German and code equally,
//! - and, for longer lists, the vocabulary in the order the tokenizer learnt its merges.
//!
//! The data file names its sources and their licences. Regenerate it with the example
//! `frequent_tokens` of this crate.

use moe_core::ModelFamily;
use serde_json::Value;

/// Tokens taken from the built-in list by default: frequent tokens of the traffic, before the
/// tokens of the conversation are added.
pub const DEFAULT_BUILTIN_TOKENS: usize = 2048;

/// The frequency data of the Mistral 5 Nano tokenizer.
const MISTRAL5_NANO: &str = include_str!("../data/mistral5-nano-frequent-tokens.json");

/// Vocabulary size the data of [`MISTRAL5_NANO`] was counted for.
const MISTRAL5_NANO_VOCAB: usize = 262_144;

fn ids(value: &Value) -> impl Iterator<Item = u32> + '_ {
    value
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|t| t.as_u64().and_then(|t| u32::try_from(t).ok()))
}

/// The first `len` tokens of the built-in frequency order of `family`, most frequent first:
/// the tokens every list holds, then the counted ranking, then the vocabulary in merge order.
/// Empty if the family has no list or the vocabulary is not the one the list was made for.
pub fn builtin_frequent(family: ModelFamily, vocab: usize, len: usize) -> Vec<u32> {
    let data = match family {
        ModelFamily::Mistral5Nano if vocab == MISTRAL5_NANO_VOCAB => MISTRAL5_NANO,
        _ => return Vec::new(),
    };
    let Ok(v) = serde_json::from_str::<Value>(data) else {
        return Vec::new();
    };
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::with_capacity(len);
    let fill_from = v["fill"]["from"]
        .as_u64()
        .and_then(|t| u32::try_from(t).ok())
        .unwrap_or(u32::MAX);
    let fill = (fill_from..u32::try_from(vocab).unwrap_or(u32::MAX)).take(vocab);
    for t in ids(&v["always"])
        .chain(ids(&v["lists"]["mixed"]))
        .chain(fill)
    {
        if out.len() >= len {
            break;
        }
        if (t as usize) < vocab && seen.insert(t) {
            out.push(t);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_builtin_list_starts_with_control_tokens_and_has_no_repeats() {
        let list = builtin_frequent(ModelFamily::Mistral5Nano, MISTRAL5_NANO_VOCAB, 4096);
        assert_eq!(list.len(), 4096);
        let unique: std::collections::HashSet<u32> = list.iter().copied().collect();
        assert_eq!(unique.len(), list.len());
        // End of sequence and the instruction markers of the prompt format are listed.
        assert!(list.iter().take(32).any(|&t| t == 2), "end of sequence");
        assert!(list.iter().all(|&t| (t as usize) < MISTRAL5_NANO_VOCAB));
        // A shorter list is a prefix of a longer one.
        assert_eq!(
            builtin_frequent(ModelFamily::Mistral5Nano, MISTRAL5_NANO_VOCAB, 300),
            list[..300]
        );
        // Another vocabulary gets nothing.
        assert!(builtin_frequent(ModelFamily::Mistral5Nano, 1000, 10).is_empty());
    }
}
