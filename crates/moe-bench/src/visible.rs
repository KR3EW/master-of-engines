//! The answer a reader sees, apart from the reasoning before it.
//!
//! The `write-*` scenarios count only this: the tokens of the visible answer, and the time from
//! its first to its last one. Engines mark reasoning in different ways. Some send it in a field
//! of its own and count it, some send the field and no count, and some leave it in the text
//! between two tags. Here all of them come to the same two numbers, or to the reason why an
//! answer has none.

use crate::client::{MIN_PHASE_TOKENS, StreamTiming};

/// Pairs of tags that enclose reasoning inside the text.
const TAGS: [(&str, &str); 2] = [("<think>", "</think>"), ("[THINK]", "[/THINK]")];
/// Events that arrive within this time of the first one are one burst. No engine writes two
/// passes in it.
const BURST_S: f64 = 0.002;
/// Largest share of the answer, in percent, that may arrive in its first burst. The time in which
/// those tokens were written is not seen, so the rate comes out too high by about this share.
/// Later bursts do no harm: the time before them belongs to the answer.
const MAX_BURST_PCT: f64 = 5.0;
/// From this share of the token limit on, in percent, reasoning may have been ended by the
/// engine and not by the model. Some engines do so to leave room for an answer.
const MAX_REASONING_PCT: u64 = 70;
/// Reasoning that ends with a burst of at least this many characters, and of twice as many as
/// any burst before, ends with a sentence the engine put in.
const INSERTED_CHARS: usize = 80;

/// Every reason for which an answer does not count.
pub const REASONS: [&str; 8] = [
    "no-usage",
    "no-answer",
    "answer-not-countable",
    "answer-cut-off",
    "reasoning-near-limit",
    "reasoning-in-answer",
    "answer-too-short",
    "answer-in-pieces",
];

/// What one answer comes to.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Scored {
    /// Why this answer does not count, if it does not.
    pub reason: Option<&'static str>,
    /// Tokens of the visible answer.
    pub answer_tokens: Option<u64>,
    /// All other generated tokens: reasoning, its tags, and reasoning that was never sent.
    pub reasoning_tokens: Option<u64>,
    /// When the first token of the answer came, in seconds since the request was sent.
    pub answer_from_s: Option<f64>,
    /// Seconds from the first to the last token of the answer.
    pub answer_s: f64,
    /// The same for the reasoning; `None` if it was not seen, too short, or ends with text that
    /// the engine put in.
    pub reasoning_s: Option<f64>,
    /// Share of the characters of the answer in code blocks, in percent.
    pub code_pct: f64,
    /// Remarks that do not keep the answer from counting.
    pub flags: Vec<&'static str>,
}

/// A part of one of the two texts with the events that brought it.
struct Part<'a> {
    text: &'a str,
    /// Arrival and number of characters of every event, blanks at both ends left out.
    events: Vec<(f64, usize)>,
}

impl<'a> Part<'a> {
    /// The bytes `from..to` of a text, without the blanks around them.
    fn of(text: &'a str, events: &[(f64, usize)], from: usize, to: usize) -> Self {
        let part = &text[from..to];
        let from = to - part.trim_start().len();
        let to = from + text[from..to].trim_end().len();
        let mut start = 0;
        let mut own = Vec::new();
        for &(at, end) in events {
            let (low, high) = (start.max(from), end.min(to));
            if low < high {
                own.push((at, text[low..high].chars().count()));
            }
            start = end;
        }
        Self {
            text: &text[from..to],
            events: own,
        }
    }

    fn first(&self) -> Option<f64> {
        self.events.first().map(|event| event.0)
    }

    fn last(&self) -> Option<f64> {
        self.events.last().map(|event| event.0)
    }

    fn seconds(&self) -> f64 {
        self.last().zip(self.first()).map_or(0.0, |(b, a)| b - a)
    }

    /// Characters per burst, in order.
    fn bursts(&self) -> Vec<usize> {
        let mut bursts: Vec<(f64, usize)> = Vec::new();
        for &(at, chars) in &self.events {
            match bursts.last_mut() {
                Some((start, sum)) if at - *start < BURST_S => *sum += chars,
                _ => bursts.push((at, chars)),
            }
        }
        bursts.into_iter().map(|burst| burst.1).collect()
    }

    fn ends_with_inserted_text(&self) -> bool {
        let bursts = self.bursts();
        bursts.split_last().is_some_and(|(last, before)| {
            *last >= INSERTED_CHARS && before.iter().all(|burst| burst * 2 <= *last)
        })
    }
}

/// Where reasoning inside a text begins and ends, and where the answer begins. Without an
/// opening tag the chat template has opened the reasoning already.
fn tagged(text: &str) -> Option<(usize, usize, usize)> {
    let start = text.len() - text.trim_start().len();
    for (open, close) in TAGS {
        let opened = text[start..].starts_with(open);
        let from = if opened { start + open.len() } else { 0 };
        match text[from..].find(close) {
            Some(at) => return Some((from, from + at, from + at + close.len())),
            None if opened => return Some((from, text.len(), text.len())),
            None => {}
        }
    }
    None
}

/// Share of the characters in fenced blocks, the fences left out, in percent.
fn code_pct(text: &str) -> f64 {
    let (mut code, mut all, mut inside) = (0_usize, 0_usize, false);
    for line in text.lines() {
        if line.trim_start().starts_with("```") {
            inside = !inside;
            continue;
        }
        let chars = line.trim().chars().count();
        all += chars;
        if inside {
            code += chars;
        }
    }
    percent(code, all)
}

#[allow(clippy::cast_precision_loss)]
fn percent(part: usize, all: usize) -> f64 {
    part as f64 * 100.0 / all.max(1) as f64
}

/// Scores one finished answer. `count` asks the endpoint how many tokens a text has; it is used
/// only if the endpoint does not say how many tokens were reasoning.
#[must_use]
pub fn score(
    timing: &StreamTiming,
    max_tokens: u64,
    min_answer_tokens: u64,
    count: &mut dyn FnMut(&str) -> Option<u64>,
) -> Scored {
    let text = timing.text.as_str();
    let own_field = !timing.reasoning_text.trim().is_empty();
    // With a field of its own for the reasoning, a tag in the text belongs to the answer.
    let tags = if own_field { None } else { tagged(text) };
    let (reasoning, answer) = match tags {
        Some((from, to, answer)) => (
            Part::of(text, &timing.content_events, from, to),
            Part::of(text, &timing.content_events, answer, text.len()),
        ),
        None => (
            Part::of(
                &timing.reasoning_text,
                &timing.reasoning_events,
                0,
                timing.reasoning_text.len(),
            ),
            Part::of(text, &timing.content_events, 0, text.len()),
        ),
    };
    let mut scored = Scored {
        answer_from_s: answer.first(),
        answer_s: answer.seconds(),
        code_pct: code_pct(answer.text),
        ..Scored::default()
    };
    let Some(usage) = timing.usage else {
        scored.reason = Some("no-usage");
        return scored;
    };
    let all = usage.completion_tokens;
    let seen = !reasoning.events.is_empty();
    if answer.events.is_empty() {
        scored.reasoning_tokens = Some(all);
        scored.reason = Some("no-answer");
        return scored;
    }
    // A zero beside reasoning that can be seen is no count.
    let reported = usage
        .reasoning_tokens
        .filter(|tokens| *tokens > 0 || !seen)
        .and_then(|tokens| all.checked_sub(tokens));
    let tokens = reported.or_else(|| {
        scored.flags.push("answer-recounted");
        count(answer.text).filter(|tokens| *tokens <= all)
    });
    let Some(tokens) = tokens else {
        scored.reason = Some("answer-not-countable");
        return scored;
    };
    let thought = all - tokens;
    scored.answer_tokens = Some(tokens);
    scored.reasoning_tokens = Some(thought);
    if !seen {
        scored.flags.push("no-reasoning-seen");
    } else if reasoning.ends_with_inserted_text() {
        scored.flags.push("reasoning-ended-by-engine");
    } else if thought >= MIN_PHASE_TOKENS && reasoning.seconds() > 0.0 {
        scored.reasoning_s = Some(reasoning.seconds());
    }
    let at_once = answer.bursts().first().copied().unwrap_or(0);
    let chars = answer.text.chars().count();
    scored.reason = if timing.finish_reason.as_deref() == Some("length") || all >= max_tokens {
        Some("answer-cut-off")
    } else if thought * 100 >= max_tokens * MAX_REASONING_PCT {
        Some("reasoning-near-limit")
    } else if reasoning.last() > answer.first() {
        Some("reasoning-in-answer")
    } else if tokens < min_answer_tokens {
        Some("answer-too-short")
    } else if scored.answer_s <= 0.0 || percent(at_once, chars) > MAX_BURST_PCT {
        Some("answer-in-pieces")
    } else {
        None
    };
    scored
}
