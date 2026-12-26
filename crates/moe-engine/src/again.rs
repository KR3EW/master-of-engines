//! An answer that gave its memory to others and is computed once more. Who gets it notices
//! nothing but a pause: what was sent is held back, and compared, because the same request with
//! the same seed has to write the same tokens.

use std::time::Duration;

use crate::types::{Event, Finish};
use crate::worker::Sink;

/// Passes on what was not sent yet.
pub(crate) struct Again {
    inner: Box<dyn Sink>,
    /// The tokens that were sent.
    sent: Vec<u32>,
    /// How many of them have been computed again.
    at: usize,
    /// A token was another one: nothing more is passed on.
    broken: bool,
    /// When the first token came, and what was held of the prompt then.
    first_token: Option<Duration>,
    cached: u32,
}

impl Again {
    pub(crate) fn new(
        inner: Box<dyn Sink>,
        sent: Vec<u32>,
        first_token: Option<Duration>,
        cached: u32,
    ) -> Again {
        Again {
            inner,
            sent,
            at: 0,
            broken: false,
            first_token,
            cached,
        }
    }
}

impl Sink for Again {
    fn send(&mut self, event: Event) -> bool {
        match event {
            // The client has seen its prompt read and the beginning of the answer.
            Event::Prompt { .. } => !self.inner.cancelled(),
            Event::Token { id, .. } if self.at < self.sent.len() => {
                self.broken |= self.sent[self.at] != id;
                self.at += 1;
                !self.broken && !self.inner.cancelled()
            }
            Event::Token { .. } if self.broken => false,
            Event::Token { .. } => self.inner.send(event),
            Event::End(mut summary) => {
                let ended = !matches!(summary.finish, Finish::Error(_) | Finish::Cancelled);
                let shorter = self.at < self.sent.len();
                if !self.broken && shorter && summary.finish == Finish::Length {
                    // The same tokens, but this time there was memory for less of them.
                    summary.completion_tokens = self.written();
                } else if self.broken || ended && shorter {
                    summary.finish = Finish::Error(format!(
                        "an answer that made room for others came out differently after {} tokens",
                        self.at.saturating_sub(usize::from(self.broken))
                    ));
                }
                summary.first_token_time = self.first_token;
                summary.cached_tokens = self.cached;
                self.inner.send(Event::End(summary))
            }
        }
    }

    fn cancelled(&self) -> bool {
        self.broken || self.inner.cancelled()
    }

    fn waiting(&mut self) {
        self.inner.waiting();
    }

    fn written(&self) -> u32 {
        u32::try_from(self.sent.len()).unwrap_or(u32::MAX)
    }

    fn rewind(&mut self, written: &[u32]) -> bool {
        if written.len() > self.sent.len() {
            self.sent = written.to_vec();
        }
        self.at = 0;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Summary;
    use std::sync::{Arc, Mutex};

    struct Seen(Arc<Mutex<Vec<Event>>>);
    impl Sink for Seen {
        fn send(&mut self, event: Event) -> bool {
            self.0.lock().unwrap().push(event);
            true
        }
        fn cancelled(&self) -> bool {
            false
        }
    }

    fn run(sent: &[u32], again: &[u32], finish: Finish) -> (Vec<u32>, Finish, bool) {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let inner = Box::new(Seen(seen.clone()));
        let mut sink = Again::new(inner, sent.to_vec(), Some(Duration::from_secs(1)), 7);
        for &id in again {
            sink.send(Event::Token { id, logprob: None });
        }
        let stopped = sink.cancelled();
        sink.send(Event::End(Summary {
            finish,
            prompt_tokens: 1,
            cached_tokens: 0,
            completion_tokens: again.len() as u32,
            prompt_time: Duration::ZERO,
            generation_time: Duration::ZERO,
            first_token_time: None,
            seed: 0,
        }));
        let (mut tokens, mut end) = (Vec::new(), None);
        for event in seen.lock().unwrap().drain(..) {
            match event {
                Event::Token { id, .. } => tokens.push(id),
                Event::End(s) => {
                    assert_eq!((s.cached_tokens, s.first_token_time.is_some()), (7, true));
                    end = Some(s.finish);
                }
                Event::Prompt { .. } => panic!("the prompt was read before"),
            }
        }
        (tokens, end.unwrap(), stopped)
    }

    #[test]
    fn only_what_is_new_goes_on_and_another_answer_never_does() {
        let (tokens, finish, stopped) = run(&[1, 2], &[1, 2, 3, 4], Finish::Length);
        assert_eq!(
            (tokens, finish, stopped),
            (vec![3, 4], Finish::Length, false)
        );
        // Another token: the worker sees the request as cancelled, the client gets the reason.
        let (tokens, finish, stopped) = run(&[1, 2], &[1, 9, 3], Finish::Cancelled);
        assert!(tokens.is_empty() && stopped);
        assert!(matches!(finish, Finish::Error(m) if m.contains("differently after 1 tokens")));
        // It ended for want of memory, earlier than the first time: no other answer.
        let (_, finish, _) = run(&[1, 2], &[1], Finish::Length);
        assert_eq!(finish, Finish::Length);
        // Shorter than what the client has.
        let (_, finish, _) = run(&[1, 2], &[1], Finish::Eos);
        assert!(matches!(finish, Finish::Error(_)));
    }
}
