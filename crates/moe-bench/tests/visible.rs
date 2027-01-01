//! The visible answer apart from the reasoning: every way the engines send the two, and every
//! way the numbers could be wrong.

use moe_bench::client::{Outcome, StreamTiming, Usage};
use moe_bench::visible::{Scored, score};

const LIMIT: u64 = 6144;
const FEWEST: u64 = 400;

#[derive(Clone, Copy, PartialEq)]
enum Field {
    Reasoning,
    Content,
}
use Field::{Content, Reasoning};

/// A stream from `(seconds, field, text)` of every event.
fn stream(events: &[(f64, Field, String)], tokens: u64, reasoning: Option<u64>) -> StreamTiming {
    let last = events.last().map_or(0.0, |event| event.0);
    let mut timing = StreamTiming::empty(Outcome::Complete, last);
    for (at, field, text) in events {
        let (all, list, first, end) = match field {
            Reasoning => (
                &mut timing.reasoning_text,
                &mut timing.reasoning_events,
                &mut timing.first_reasoning_s,
                &mut timing.last_reasoning_s,
            ),
            Content => (
                &mut timing.text,
                &mut timing.content_events,
                &mut timing.first_content_s,
                &mut timing.last_content_s,
            ),
        };
        all.push_str(text);
        list.push((*at, all.len()));
        first.get_or_insert(*at);
        *end = Some(*at);
        timing.last_token_s = Some(*at);
    }
    timing.finish_s = Some(last);
    timing.finish_reason = Some("stop".into());
    timing.usage = Some(Usage {
        prompt_tokens: 100,
        completion_tokens: tokens,
        reasoning_tokens: reasoning,
        ..Usage::default()
    });
    timing
}

/// `count` events of one token each, 10 ms apart, the first one at `from`.
fn words(field: Field, from: f64, count: u32) -> Vec<(f64, Field, String)> {
    (0..count)
        .map(|i| (from + f64::from(i) * 0.01, field, "word ".to_owned()))
        .collect()
}

/// 1000 tokens of reasoning from 1.0 s on, 501 of an answer from 12.0 s on, in 5 s.
fn thought_then(field: Field) -> Vec<(f64, Field, String)> {
    let mut events = words(field, 1.0, 1000);
    events.extend(words(Content, 12.0, 501));
    events
}

/// The endpoint is not to be asked.
fn silent(_: &str) -> Option<u64> {
    panic!("the endpoint said how many tokens were reasoning")
}

/// An endpoint for which every word is a token.
fn counting(text: &str) -> Option<u64> {
    Some(text.split_whitespace().count() as u64)
}

fn assert_plain(scored: &Scored) {
    assert_eq!(scored.reason, None);
    assert_eq!(scored.answer_tokens, Some(501));
    assert!((scored.answer_s - 5.0).abs() < 1e-9, "{scored:?}");
}

#[test]
fn a_field_of_its_own_with_a_count() {
    let timing = stream(&thought_then(Reasoning), 1501, Some(1000));
    let scored = score(&timing, LIMIT, FEWEST, &mut silent);
    assert_plain(&scored);
    assert_eq!(scored.reasoning_tokens, Some(1000));
    assert!((scored.reasoning_s.expect("seen") - 9.99).abs() < 1e-9);
    assert!(scored.flags.is_empty(), "{scored:?}");
}

#[test]
fn a_field_of_its_own_without_a_count_is_counted_by_the_endpoint() {
    for reported in [None, Some(0)] {
        // Two more tokens were generated than can be seen: the tags.
        let timing = stream(&thought_then(Reasoning), 1503, reported);
        let scored = score(&timing, LIMIT, FEWEST, &mut counting);
        assert_plain(&scored);
        assert_eq!(scored.reasoning_tokens, Some(1002));
        assert_eq!(scored.flags, ["answer-recounted"]);
    }
}

#[test]
fn an_answer_nobody_can_count_has_no_rate() {
    let timing = stream(&thought_then(Reasoning), 1501, None);
    let scored = score(&timing, LIMIT, FEWEST, &mut |_| None);
    assert_eq!(scored.reason, Some("answer-not-countable"));
    // More tokens than were generated at all: the count is of something else.
    let scored = score(&timing, LIMIT, FEWEST, &mut |_| Some(1600));
    assert_eq!(scored.reason, Some("answer-not-countable"));
    let mut without = timing.clone();
    without.usage = None;
    let scored = score(&without, LIMIT, FEWEST, &mut counting);
    assert_eq!(scored.reason, Some("no-usage"));
}

#[test]
fn reasoning_between_tags_in_the_text_is_not_the_answer() {
    for (open, close) in [
        ("<think>", "</think>"),
        ("[THINK]", "[/THINK]"),
        ("", "</think>"),
    ] {
        for reported in [None, Some(0)] {
            let mut events = thought_then(Content);
            events[0].2.insert_str(0, open);
            // The closing tag in two pieces, and the line break after it with the first word.
            let (one, two) = close.split_at(3);
            events.insert(1000, (11.0, Content, one.to_owned()));
            events.insert(1001, (11.5, Content, format!("{two}\n\n")));
            let timing = stream(&events, 1503, reported);
            let mut asked = String::new();
            let scored = score(&timing, LIMIT, FEWEST, &mut |text| {
                asked = text.to_owned();
                counting(text)
            });
            assert_plain(&scored);
            assert_eq!(scored.reasoning_tokens, Some(1002));
            assert!(asked.starts_with("word ") && !asked.contains("THINK") && !asked.contains('<'));
            assert!(
                (scored.reasoning_s.expect("seen") - 9.99).abs() < 1e-9,
                "{scored:?}"
            );
        }
    }
}

#[test]
fn tags_that_never_close_leave_no_answer() {
    let mut events = words(Content, 1.0, 1000);
    events[0].2.insert_str(0, "<think>");
    let scored = score(&stream(&events, 1000, None), LIMIT, FEWEST, &mut counting);
    assert_eq!(scored.reason, Some("no-answer"));
    let only = stream(&words(Reasoning, 1.0, 1000), 1000, Some(999));
    assert_eq!(
        score(&only, LIMIT, FEWEST, &mut silent).reason,
        Some("no-answer")
    );
}

#[test]
fn a_tag_the_answer_talks_about_ends_nothing() {
    // The reasoning has a field of its own, so a tag in the text is text.
    let mut events = thought_then(Reasoning);
    events[1200].2 = "</think> ".into();
    assert_plain(&score(
        &stream(&events, 1501, Some(1000)),
        LIMIT,
        FEWEST,
        &mut silent,
    ));
}

#[test]
fn a_blank_before_the_reasoning_does_not_start_the_answer() {
    let mut events = thought_then(Reasoning);
    events.insert(0, (0.9, Content, "\n".into()));
    events.push((18.0, Content, "\n".into()));
    assert_plain(&score(
        &stream(&events, 1501, Some(1000)),
        LIMIT,
        FEWEST,
        &mut silent,
    ));
}

#[test]
fn reasoning_within_the_answer_does_not_count() {
    let mut events = thought_then(Reasoning);
    events.insert(1200, (events[1199].0 + 0.005, Reasoning, "hm ".into()));
    let scored = score(
        &stream(&events, 1502, Some(1001)),
        LIMIT,
        FEWEST,
        &mut silent,
    );
    assert_eq!(scored.reason, Some("reasoning-in-answer"));
}

#[test]
fn a_short_answer_does_not_count_and_says_how_short_it_was() {
    let mut events = words(Reasoning, 1.0, 1000);
    events.extend(words(Content, 12.0, 399));
    let scored = score(
        &stream(&events, 1399, Some(1000)),
        LIMIT,
        FEWEST,
        &mut silent,
    );
    assert_eq!(scored.reason, Some("answer-too-short"));
    assert_eq!(scored.answer_tokens, Some(399));
    events.push((16.0, Content, "word ".into()));
    let scored = score(
        &stream(&events, 1400, Some(1000)),
        LIMIT,
        FEWEST,
        &mut silent,
    );
    assert_eq!(scored.reason, None);
}

#[test]
fn an_answer_cut_off_at_the_limit_does_not_count() {
    let mut timing = stream(&thought_then(Reasoning), 1501, Some(1000));
    timing.finish_reason = Some("length".into());
    let scored = score(&timing, LIMIT, FEWEST, &mut silent);
    assert_eq!(scored.reason, Some("answer-cut-off"));
    // Some endpoints say "stop" even then.
    timing.finish_reason = Some("stop".into());
    let scored = score(&timing, 1501, FEWEST, &mut silent);
    assert_eq!(scored.reason, Some("answer-cut-off"));
}

#[test]
fn reasoning_that_may_have_been_ended_for_the_limit_does_not_count() {
    let mut events = words(Reasoning, 1.0, 3000);
    events.extend(words(Content, 32.0, 501));
    let timing = stream(&events, 3501, Some(3000));
    let at = |limit| score(&timing, limit, FEWEST, &mut silent).reason;
    assert_eq!(at(4000), Some("reasoning-near-limit"));
    assert_eq!(at(4285), Some("reasoning-near-limit"));
    assert_eq!(at(4286), None);
}

#[test]
fn a_sentence_put_in_at_the_end_of_the_reasoning_is_noted_and_has_no_rate() {
    let mut events = words(Reasoning, 1.0, 1000);
    events.extend((0..24).map(|_| (11.1, Reasoning, "word ".to_owned())));
    events.extend(words(Content, 12.0, 501));
    let scored = score(
        &stream(&events, 1525, Some(1024)),
        LIMIT,
        FEWEST,
        &mut silent,
    );
    assert_plain(&scored);
    assert_eq!(scored.reasoning_s, None);
    assert_eq!(scored.flags, ["reasoning-ended-by-engine"]);
    // Eight tokens of an accepted draft at the end are no such sentence.
    let mut events = words(Reasoning, 1.0, 1000);
    events.extend((0..8).map(|_| (11.1, Reasoning, "word ".to_owned())));
    events.extend(words(Content, 12.0, 501));
    let scored = score(
        &stream(&events, 1509, Some(1008)),
        LIMIT,
        FEWEST,
        &mut silent,
    );
    assert!(scored.flags.is_empty() && scored.reasoning_s.is_some());
}

#[test]
fn several_tokens_in_one_event_are_fine_and_large_pieces_are_not() {
    let bundled = |size: usize| {
        let mut events = words(Reasoning, 1.0, 1000);
        let answer = words(Content, 12.0, 501);
        events.extend(answer.chunks(size).map(|chunk| {
            let text = chunk.iter().map(|event| event.2.as_str()).collect();
            (chunk[chunk.len() - 1].0, Content, text)
        }));
        score(
            &stream(&events, 1501, Some(1000)),
            LIMIT,
            FEWEST,
            &mut silent,
        )
    };
    let eight = bundled(8);
    assert_eq!(eight.reason, None);
    let rate = 500.0 / eight.answer_s;
    assert!((rate / 100.0 - 1.0).abs() < 0.02, "{rate}");
    assert_eq!(bundled(50).reason, Some("answer-in-pieces"));
    assert_eq!(bundled(501).reason, Some("answer-in-pieces"));
}

#[test]
fn an_answer_held_back_and_sent_at_once_does_not_count() {
    // One event per token, but all of them within a few milliseconds.
    let mut events = words(Reasoning, 1.0, 1000);
    events.extend((0..501).map(|i| (12.0 + f64::from(i) * 1e-5, Content, "word ".to_owned())));
    let scored = score(
        &stream(&events, 1501, Some(1000)),
        LIMIT,
        FEWEST,
        &mut silent,
    );
    assert_eq!(scored.reason, Some("answer-in-pieces"));
}

#[test]
fn many_tokens_at_once_within_the_answer_are_in_its_time() {
    // The reader stood still for a moment, or a long draft was accepted: the tokens come late
    // and together, but the time in which they were written has been seen.
    let mut events = thought_then(Reasoning);
    for event in &mut events[1200..1260] {
        event.0 = 14.6;
    }
    let timing = stream(&events, 1501, Some(1000));
    assert_plain(&score(&timing, LIMIT, FEWEST, &mut silent));
}

#[test]
fn an_endpoint_that_shows_no_reasoning_is_noted() {
    // It reasoned and did not send it: 1000 tokens more than can be seen.
    let timing = stream(&words(Content, 12.0, 501), 1501, None);
    let scored = score(&timing, LIMIT, FEWEST, &mut counting);
    assert_plain(&scored);
    assert_eq!(scored.reasoning_tokens, Some(1000));
    assert_eq!(scored.reasoning_s, None);
    assert_eq!(scored.flags, ["answer-recounted", "no-reasoning-seen"]);
}

#[test]
fn the_share_of_code_is_what_stands_in_code_blocks() {
    let mut events = thought_then(Reasoning);
    let share = |events: &[(f64, Field, String)]| {
        score(
            &stream(events, 1501, Some(1000)),
            LIMIT,
            FEWEST,
            &mut silent,
        )
        .code_pct
    };
    assert!(share(&events) < 1e-9);
    events[1100].2 = "\n```python\n".into();
    let open = share(&events);
    assert!((75.0..85.0).contains(&open), "{open}");
    events[1300].2 = "\n```\n".into();
    let closed = share(&events);
    assert!((35.0..45.0).contains(&closed), "{closed}");
}
