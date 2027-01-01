//! A toy grammar over the bytes of [`ToyCodec`]: small JSON objects without white space. Every
//! question is answered by reading the whole text again, so there is no state to get wrong.
#![allow(dead_code)]

use moe_grammar::{MaskError, TokenMask};
use moe_server::{ChatCodec, CodecError, MaskSource, OutputSplitter, OutputTokens, ToyCodec};
use moe_tokenizer::{ChatRequest, EncodedPrompt};

#[derive(Clone, Copy, PartialEq)]
enum Fault {
    /// The text ends in the middle: it can go on.
    Short,
    Bad,
}

fn literal(text: &[u8], at: usize, want: &[u8]) -> Result<usize, Fault> {
    let rest = &text[at..];
    if rest.starts_with(want) {
        Ok(at + want.len())
    } else if want.starts_with(rest) {
        Err(Fault::Short)
    } else {
        Err(Fault::Bad)
    }
}

fn string(text: &[u8], at: usize) -> Result<usize, Fault> {
    let mut at = literal(text, at, b"\"")?;
    for _ in 0..4 {
        match text.get(at) {
            Some(b'a'..=b'z') => at += 1,
            _ => break,
        }
    }
    literal(text, at, b"\"")
}

fn value(text: &[u8], at: usize, depth: usize) -> Result<usize, Fault> {
    match text.get(at) {
        None => Err(Fault::Short),
        Some(b'0'..=b'9') => Ok(at + 1),
        Some(b't') => literal(text, at, b"true"),
        Some(b'"') => string(text, at),
        Some(b'{') if depth < 2 => object(text, at, depth + 1),
        _ => Err(Fault::Bad),
    }
}

fn object(text: &[u8], at: usize, depth: usize) -> Result<usize, Fault> {
    let mut at = literal(text, at, b"{")?;
    if text.get(at) == Some(&b'}') {
        return Ok(at + 1);
    }
    for member in 0..3 {
        at = string(text, at)?;
        at = literal(text, at, b":")?;
        at = value(text, at, depth)?;
        match text.get(at) {
            None => return Err(Fault::Short),
            Some(b',') if member < 2 => at += 1,
            Some(b'}') => return Ok(at + 1),
            _ => return Err(Fault::Bad),
        }
    }
    Err(Fault::Bad)
}

/// Follows a text; `exact`: the only one there is.
#[derive(Clone, Default)]
pub struct ByteJson {
    exact: Option<Vec<u8>>,
    text: Vec<u8>,
}

impl ByteJson {
    pub fn exactly(text: &str) -> Self {
        ByteJson {
            exact: Some(text.as_bytes().to_vec()),
            text: Vec::new(),
        }
    }

    fn read(&self) -> Result<(), Fault> {
        let end = match &self.exact {
            Some(exact) => literal(&self.text, 0, exact)?,
            None => object(&self.text, 0, 0)?,
        };
        if end == self.text.len() {
            Ok(())
        } else {
            Err(Fault::Bad)
        }
    }
}

impl TokenMask for ByteJson {
    fn fill(&mut self, allowed: &mut [u64]) {
        allowed.fill(0);
        for byte in 0..=255u8 {
            self.text.push(byte);
            if self.read() != Err(Fault::Bad) {
                let token = ToyCodec::BYTE_BASE + u32::from(byte);
                allowed[token as usize / 64] |= 1 << (token % 64);
            }
            self.text.pop();
        }
    }
    fn accept(&mut self, token: u32) -> Result<(), MaskError> {
        let byte = token.checked_sub(ToyCodec::BYTE_BASE);
        let byte = byte.and_then(|b| u8::try_from(b).ok());
        self.text.push(byte.ok_or(MaskError::NoText { token })?);
        if self.read() == Err(Fault::Bad) {
            self.text.pop();
            return Err(MaskError::Rejected { token });
        }
        Ok(())
    }
    fn rollback(&mut self, tokens: usize) -> Result<(), MaskError> {
        let available = self.text.len();
        let left = available.checked_sub(tokens);
        let left = left.ok_or(MaskError::Rollback {
            asked: tokens,
            available,
        })?;
        self.text.truncate(left);
        Ok(())
    }
    fn may_end(&self) -> bool {
        self.read().is_ok()
    }
    fn clone_box(&self) -> Box<dyn TokenMask> {
        Box::new(self.clone())
    }
}

/// Objects of [`ByteJson`]; a schema `{"const": ...}` allows that text only, one with `refuse` is
/// refused.
pub struct ToyMasks;

impl MaskSource for ToyMasks {
    fn json(&self) -> Result<Box<dyn TokenMask>, String> {
        Ok(Box::new(ByteJson::default()))
    }
    fn schema(&self, schema: &str) -> Result<Box<dyn TokenMask>, String> {
        let schema: serde_json::Value = serde_json::from_str(schema).map_err(|e| e.to_string())?;
        if schema.get("refuse").is_some() {
            return Err("'refuse' is not supported".to_owned());
        }
        Ok(Box::new(match schema.get("const") {
            Some(value) => ByteJson::exactly(&value.to_string()),
            None => ByteJson::default(),
        }))
    }
}

/// [`ToyCodec`] with [`ToyMasks`].
pub struct MaskedToyCodec {
    /// The model can think.
    pub thinks: bool,
}

impl ChatCodec for MaskedToyCodec {
    fn encode_chat(&self, request: &ChatRequest) -> Result<EncodedPrompt, CodecError> {
        ToyCodec.encode_chat(request)
    }
    fn splitter(&self, in_thinking: bool) -> Box<dyn OutputSplitter + '_> {
        static CODEC: ToyCodec = ToyCodec;
        CODEC.splitter(in_thinking)
    }
    fn token_bytes(&self, id: u32) -> Option<Vec<u8>> {
        ToyCodec.token_bytes(id)
    }
    fn reasoning_efforts(&self) -> Vec<String> {
        ToyCodec.reasoning_efforts()
    }
    fn default_reasoning_effort(&self) -> Option<String> {
        ToyCodec.default_reasoning_effort()
    }
    fn output_tokens(&self) -> Option<OutputTokens> {
        let tokens = ToyCodec.output_tokens()?;
        Some(OutputTokens {
            think: tokens.think.filter(|_| self.thinks),
            ..tokens
        })
    }
    fn token_id(&self, bytes: &[u8]) -> Option<u32> {
        ToyCodec.token_id(bytes)
    }
    fn masks(&self) -> Option<&dyn MaskSource> {
        Some(&ToyMasks)
    }
}
