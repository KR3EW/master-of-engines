//! Incremental decoding for streamed output.

use crate::error::{Error, Result};
use crate::tekken::{SpecialTokenPolicy, Tekken};

/// Turns a stream of token ids into text, one token at a time.
///
/// Tokens are byte strings, so a multi-byte character can be spread over
/// several tokens. The decoder holds such an unfinished character back (at
/// most three bytes) until the rest arrives, and never emits half a
/// character. Bytes that cannot become valid UTF-8 are emitted as U+FFFD
/// right away.
///
/// Feeding all ids and then calling [`finish`](Self::finish) yields exactly
/// the text of [`Tekken::decode`] for the same ids and policy.
///
/// ```no_run
/// use moe_tokenizer::{SpecialTokenPolicy, Tekken};
///
/// let tokenizer = Tekken::from_file("/path/to/model/tekken.json")?;
/// let mut decoder = tokenizer.stream_decoder(SpecialTokenPolicy::Ignore);
/// let mut text = String::new();
/// for id in tokenizer.encode("naïve café")? {
///     text.push_str(&decoder.push(id)?);
/// }
/// text.push_str(&decoder.finish());
/// assert_eq!(text, "naïve café");
/// # Ok::<(), moe_tokenizer::Error>(())
/// ```
#[derive(Debug)]
pub struct StreamDecoder<'a> {
    tokenizer: &'a Tekken,
    policy: SpecialTokenPolicy,
    /// Bytes of a character that is not complete yet.
    pending: Vec<u8>,
}

impl<'a> StreamDecoder<'a> {
    pub(crate) fn new(tokenizer: &'a Tekken, policy: SpecialTokenPolicy) -> Self {
        StreamDecoder {
            tokenizer,
            policy,
            pending: Vec::with_capacity(8),
        }
    }

    /// Feeds one token and returns the text that became complete (possibly
    /// empty).
    pub fn push(&mut self, id: u32) -> Result<String> {
        let mut text = String::new();
        self.push_into(id, &mut text)?;
        Ok(text)
    }

    /// Like [`push`](Self::push), appending to `text`.
    ///
    /// On an error (unknown id, or a special token under
    /// [`SpecialTokenPolicy::Raise`]) nothing is appended and the decoder
    /// state is unchanged.
    pub fn push_into(&mut self, id: u32, text: &mut String) -> Result<()> {
        if let Some(special) = self.tokenizer.special_token(id) {
            if self.policy == SpecialTokenPolicy::Raise {
                return Err(Error::UnexpectedSpecialToken(id));
            }
            // A special token ends the current run of text.
            self.flush_into(text);
            if self.policy == SpecialTokenPolicy::Keep {
                text.push_str(&special.text);
            }
            return Ok(());
        }
        let bytes = self
            .tokenizer
            .token_bytes(id)
            .ok_or(Error::UnknownToken(id))?;
        if self.pending.is_empty() {
            let kept = Self::drain_complete(bytes, text);
            self.pending.extend_from_slice(&bytes[bytes.len() - kept..]);
        } else {
            self.pending.extend_from_slice(bytes);
            let kept = Self::drain_complete(&self.pending, text);
            let start = self.pending.len() - kept;
            self.pending.drain(..start);
        }
        Ok(())
    }

    /// Appends everything in `bytes` that is decided to `text` and returns
    /// how many trailing bytes form an unfinished character.
    fn drain_complete(mut bytes: &[u8], text: &mut String) -> usize {
        loop {
            match std::str::from_utf8(bytes) {
                Ok(valid) => {
                    text.push_str(valid);
                    return 0;
                }
                Err(error) => {
                    let (valid, rest) = bytes.split_at(error.valid_up_to());
                    // `valid` was just checked by `from_utf8`.
                    text.push_str(std::str::from_utf8(valid).unwrap_or_default());
                    match error.error_len() {
                        Some(invalid) => {
                            text.push(char::REPLACEMENT_CHARACTER);
                            bytes = &rest[invalid..];
                        }
                        None => return rest.len(),
                    }
                }
            }
        }
    }

    fn flush_into(&mut self, text: &mut String) {
        if !self.pending.is_empty() {
            // An unfinished character is one invalid sequence.
            text.push(char::REPLACEMENT_CHARACTER);
            self.pending.clear();
        }
    }

    /// Number of bytes currently held back.
    pub fn pending_bytes(&self) -> usize {
        self.pending.len()
    }

    /// Ends the stream. An unfinished character is returned as U+FFFD; the
    /// decoder can be reused afterwards.
    pub fn finish(&mut self) -> String {
        let mut text = String::new();
        self.flush_into(&mut text);
        text
    }
}
