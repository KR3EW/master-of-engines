//! Several users at the same time: the sum, every single user, and how long all of them really
//! wrote together. No value is a peak: a rate covers the whole answer of a user, or the whole
//! time in which anybody wrote.

use std::collections::BTreeMap;

use crate::client::StreamTiming;
use crate::stats::{median, percentile};

/// A rate over a shorter time than this is marked `short-window`: it is closer to a peak than
/// to a speed anybody would see.
pub const SHORT_WINDOW_S: f64 = 1.0;

/// The metrics of simultaneous conversations, from `(moment the request was sent, stream)` of
/// every user, and the flags they deserve.
#[must_use]
pub fn parallel_metrics(users: &[(f64, StreamTiming)]) -> (BTreeMap<String, f64>, Vec<String>) {
    let mut metrics = BTreeMap::new();
    let mut flags = Vec::new();
    let ttfts: Vec<f64> = users
        .iter()
        .filter_map(|(_, timing)| timing.first_token_s())
        .map(|s| s * 1000.0)
        .collect();
    if ttfts.len() == users.len() {
        metrics.insert("ttft_p95_ms".to_owned(), percentile(&ttfts, 95.0));
        metrics.insert("ttft_median_ms".to_owned(), median(&ttfts));
    }
    let rates: Vec<f64> = users
        .iter()
        .filter_map(|(_, timing)| timing.decode_tok_s())
        .collect();
    if users.is_empty() || rates.len() != users.len() {
        flags.push("no-usage".to_owned());
        return (metrics, flags);
    }
    let tokens: u64 = users
        .iter()
        .filter_map(|(_, timing)| timing.usage)
        .map(|usage| usage.completion_tokens)
        .sum();
    // First request sent; first and last token of anybody; the time in which all write.
    let mut sent = f64::INFINITY;
    let (mut begin, mut end) = (f64::INFINITY, 0.0_f64);
    let (mut all_begin, mut all_end) = (0.0_f64, f64::INFINITY);
    for (start, timing) in users {
        sent = sent.min(*start);
        if let (Some(first), Some(last)) = (timing.first_token_s(), timing.last_token_s) {
            begin = begin.min(start + first);
            all_begin = all_begin.max(start + first);
            all_end = all_end.min(start + last);
            end = end.max(start + last);
        }
    }
    let all_writing = (all_end - all_begin).max(0.0);
    #[allow(clippy::cast_precision_loss)]
    for (name, value) in [
        ("completion_tokens", tokens as f64),
        ("total_tok_s", tokens as f64 / (end - sent)),
        (
            "write_total_tok_s",
            tokens.saturating_sub(1) as f64 / (end - begin),
        ),
        ("stream_tok_s", median(&rates)),
        (
            "stream_min_tok_s",
            rates.iter().copied().fold(f64::INFINITY, f64::min),
        ),
        ("all_writing_s", all_writing),
    ] {
        metrics.insert(name.to_owned(), value);
    }
    if all_writing <= 0.0 {
        flags.push("not-simultaneous".to_owned());
    } else if all_writing < SHORT_WINDOW_S {
        flags.push("short-window".to_owned());
    }
    (metrics, flags)
}
