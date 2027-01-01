//! The form an answer must have: JSON by `response_format`, a tool call by `tool_choice`, the
//! arguments of strict tools.
//!
//! [`OutputShape`] is what a request asks for. [`OutputShape::mask`] turns it into the token mask
//! of the whole output: reasoning first if the model wants it, then the answer or the calls, with
//! the control tokens between the parts. The JSON itself is the matter of the masks a
//! [`MaskSource`] makes.

use std::sync::{Arc, Mutex, PoisonError};

use moe_grammar::{MaskError, TokenMask};
use moe_sample::OutputMask;

use crate::codec::ChatCodec;
use crate::engine::Grammar;

/// Longest tool name a mask is made for, in bytes.
const MAX_NAME: usize = 256;

/// The arguments of a tool that is not strict but has to be called: any object.
const ANY_OBJECT: &str = r#"{"type":"object"}"#;

/// The arguments of a strict tool without parameters.
const NO_ARGUMENTS: &str = r#"{"type":"object","properties":{},"additionalProperties":false}"#;

/// Makes masks for JSON over the text tokens of one tokenizer. Control tokens are in none of
/// them.
pub trait MaskSource: Send + Sync {
    /// Any JSON object.
    ///
    /// # Errors
    /// Why there is none, in words for the client.
    fn json(&self) -> Result<Box<dyn TokenMask>, String>;

    /// JSON that follows this JSON Schema (JSON text of an object).
    ///
    /// # Errors
    /// What of the schema is wrong or not supported, in words for the client.
    fn schema(&self, schema: &str) -> Result<Box<dyn TokenMask>, String>;
}

/// The tokens of an output, as far as its form depends on them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutputTokens {
    /// One bit per token that stands for text (bit `t % 64` of word `t / 64`).
    pub text: Arc<[u64]>,
    /// Begin and end of reasoning.
    pub think: Option<(u32, u32)>,
    /// Begin of a tool call; the name follows.
    pub tool_calls: u32,
    /// Begin of the arguments of a call.
    pub args: u32,
}

/// A tool the output may call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolShape {
    /// Its name.
    pub name: String,
    /// The JSON Schema of its arguments if they have to follow it; `None`: not strict.
    pub strict: Option<String>,
    /// The request field to name when the schema is refused.
    pub param: String,
}

/// What a request asks of the form of its answer.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OutputShape {
    /// The answer is JSON (`response_format`).
    pub grammar: Option<Grammar>,
    /// The tools that may be called.
    pub tools: Vec<ToolShape>,
    /// There is a call and no other answer (`tool_choice` `"required"` or a function).
    pub must_call: bool,
    /// Only one call (`tool_choice` with a function).
    pub one_call: bool,
}

/// A form no mask can be made for: the request field and why.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShapeError {
    /// The request field.
    pub param: String,
    /// Why, in words for the client.
    pub message: String,
}

type Shared = Mutex<Box<dyn TokenMask>>;

fn copy(mask: &Shared) -> Box<dyn TokenMask> {
    mask.lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone_box()
}

struct Tool {
    name_len: usize,
    /// For every place in the name, the text tokens that go on from there, and their lengths.
    steps: Vec<Vec<(usize, u32)>>,
    /// `None`: free.
    args: Option<Shared>,
}

/// What stays the same during an output.
struct Rules {
    tokens: OutputTokens,
    /// The JSON answer; `None` where any text or none at all is allowed.
    answer: Option<Shared>,
    tools: Vec<Tool>,
    one_call: bool,
}

/// Where the output stands.
#[derive(Clone)]
enum Phase {
    /// Before the answer.
    Start { thought: bool },
    /// In the reasoning before the answer.
    Thinking,
    /// Any token at all; the model may think, write, call and end as it likes.
    Free,
    /// In the JSON answer.
    Answer(Box<dyn TokenMask>),
    /// In the name of a tool, behind `at` bytes, with the tools it can still be.
    Name { at: usize, fits: Vec<usize> },
    /// In the arguments of a call.
    Args(Box<dyn TokenMask>),
}

/// How to take back a token.
#[derive(Clone)]
enum Undo {
    Nothing,
    /// In the mask of the phase.
    Inner,
    /// The phase before.
    Phase(Box<Phase>),
}

#[derive(Clone)]
struct ShapeMask {
    rules: Arc<Rules>,
    phase: Phase,
    undo: Vec<Undo>,
}

fn set(allowed: &mut [u64], token: u32) {
    if let Some(word) = allowed.get_mut(token as usize / 64) {
        *word |= 1 << (token % 64);
    }
}

impl ShapeMask {
    fn is_text(&self, token: u32) -> bool {
        let word = self.rules.tokens.text.get(token as usize / 64);
        word.is_some_and(|w| w >> (token % 64) & 1 == 1)
    }

    fn name(&self) -> Phase {
        Phase::Name {
            at: 0,
            fits: (0..self.rules.tools.len()).collect(),
        }
    }

    /// Whether another call may follow the arguments in `mask`.
    fn calls_on(&self, mask: &dyn TokenMask) -> bool {
        !self.rules.one_call && mask.may_end()
    }

    /// Goes on by one token; the result says how to take it back.
    fn step(&mut self, token: u32) -> Result<Undo, MaskError> {
        let refused = MaskError::Rejected { token };
        let tokens = &self.rules.tokens;
        let call = token == tokens.tool_calls && !self.rules.tools.is_empty();
        let next = match &mut self.phase {
            Phase::Start { thought } => {
                if !*thought && tokens.think.is_some_and(|(begin, _)| begin == token) {
                    Phase::Thinking
                } else if call {
                    self.name()
                } else {
                    let mut mask = copy(self.rules.answer.as_ref().ok_or(refused)?);
                    mask.accept(token)?;
                    Phase::Answer(mask)
                }
            }
            Phase::Thinking => {
                if tokens.think.is_some_and(|(_, end)| end == token) {
                    Phase::Start { thought: true }
                } else if self.is_text(token) {
                    return Ok(Undo::Nothing);
                } else {
                    return Err(refused);
                }
            }
            Phase::Free if call => self.name(),
            Phase::Free => return Ok(Undo::Nothing),
            Phase::Answer(mask) => {
                mask.accept(token)?;
                return Ok(Undo::Inner);
            }
            Phase::Args(mask) => {
                if token != tokens.tool_calls {
                    mask.accept(token)?;
                    return Ok(Undo::Inner);
                }
                if self.rules.one_call || !mask.may_end() {
                    return Err(refused);
                }
                self.name()
            }
            Phase::Name { at, fits } => {
                let at = *at;
                let tools = &self.rules.tools;
                if token == tokens.args {
                    let whole = fits.iter().find(|&&t| tools[t].name_len == at);
                    match &tools[*whole.ok_or(refused)?].args {
                        Some(mask) => Phase::Args(copy(mask)),
                        None => Phase::Free,
                    }
                } else {
                    let length = |t: usize| {
                        let steps = tools[t].steps.get(at)?;
                        steps.iter().find(|s| s.1 == token).map(|s| s.0)
                    };
                    let fits: Vec<usize> = (fits.iter().copied())
                        .filter(|&t| length(t).is_some())
                        .collect();
                    let first = *fits.first().ok_or(refused)?;
                    Phase::Name {
                        at: at + length(first).unwrap_or(0),
                        fits,
                    }
                }
            }
        };
        let before = std::mem::replace(&mut self.phase, next);
        Ok(Undo::Phase(Box::new(before)))
    }
}

impl TokenMask for ShapeMask {
    fn fill(&mut self, allowed: &mut [u64]) {
        let calls_on = match &self.phase {
            Phase::Args(mask) => self.calls_on(mask.as_ref()),
            _ => false,
        };
        let rules = Arc::clone(&self.rules);
        let tokens = &rules.tokens;
        match &mut self.phase {
            Phase::Start { thought } => {
                match &rules.answer {
                    Some(mask) => copy(mask).fill(allowed),
                    None => allowed.fill(0),
                }
                if let (false, Some((begin, _))) = (*thought, tokens.think) {
                    set(allowed, begin);
                }
                if !rules.tools.is_empty() {
                    set(allowed, tokens.tool_calls);
                }
            }
            Phase::Thinking => {
                allowed.fill(0);
                for (word, text) in allowed.iter_mut().zip(tokens.text.iter()) {
                    *word = *text;
                }
                if let Some((_, end)) = tokens.think {
                    set(allowed, end);
                }
            }
            Phase::Free => allowed.fill(u64::MAX),
            Phase::Answer(mask) => mask.fill(allowed),
            Phase::Args(mask) => {
                mask.fill(allowed);
                if calls_on {
                    set(allowed, tokens.tool_calls);
                }
            }
            Phase::Name { at, fits } => {
                allowed.fill(0);
                for tool in fits.iter().map(|&t| &rules.tools[t]) {
                    for &(_, token) in tool.steps.get(*at).into_iter().flatten() {
                        set(allowed, token);
                    }
                    if tool.name_len == *at {
                        set(allowed, tokens.args);
                    }
                }
            }
        }
    }

    fn accept(&mut self, token: u32) -> Result<(), MaskError> {
        let undo = self.step(token)?;
        self.undo.push(undo);
        Ok(())
    }

    fn rollback(&mut self, tokens: usize) -> Result<(), MaskError> {
        let available = self.undo.len();
        if tokens > available {
            return Err(MaskError::Rollback {
                asked: tokens,
                available,
            });
        }
        for _ in 0..tokens {
            match self.undo.last() {
                Some(Undo::Inner) => {
                    if let Phase::Answer(mask) | Phase::Args(mask) = &mut self.phase {
                        mask.rollback(1)?;
                    }
                    self.undo.pop();
                }
                _ => {
                    if let Some(Undo::Phase(before)) = self.undo.pop() {
                        self.phase = *before;
                    }
                }
            }
        }
        Ok(())
    }

    fn may_end(&self) -> bool {
        match &self.phase {
            Phase::Free => true,
            Phase::Answer(mask) | Phase::Args(mask) => mask.may_end(),
            Phase::Start { .. } | Phase::Thinking | Phase::Name { .. } => false,
        }
    }

    fn clone_box(&self) -> Box<dyn TokenMask> {
        Box::new(self.clone())
    }
}

impl OutputShape {
    /// Whether the output needs a mask at all.
    pub fn is_free(&self) -> bool {
        self.grammar.is_none() && !self.must_call && self.tools.iter().all(|t| t.strict.is_none())
    }

    /// The mask of the output. `in_thinking`: the prompt ends inside reasoning.
    ///
    /// # Errors
    /// The part of the request no mask can be made for.
    pub fn mask(&self, codec: &dyn ChatCodec, in_thinking: bool) -> Result<OutputMask, ShapeError> {
        let error = |param: &str, message: String| ShapeError {
            param: param.to_owned(),
            message,
        };
        let (Some(source), Some(tokens)) = (codec.masks(), codec.output_tokens()) else {
            let message = "the server has no grammar masking".to_owned();
            return Err(error("response_format", message));
        };
        let answer = match &self.grammar {
            _ if self.must_call => None,
            None => None,
            Some(Grammar::JsonObject) => {
                Some((source.json()).map_err(|m| error("response_format", m))?)
            }
            Some(Grammar::JsonSchema(schema)) => {
                let mask = source.schema(schema);
                Some(mask.map_err(|m| error("response_format.json_schema.schema", m))?)
            }
        };
        let free = answer.is_none() && !self.must_call;
        let mut tools = Vec::with_capacity(self.tools.len());
        for tool in &self.tools {
            let args = match &tool.strict {
                Some(schema) => Some(source.schema(schema)),
                None if free => None,
                None => Some(source.schema(ANY_OBJECT)),
            };
            let args = args.transpose().map_err(|m| error(&tool.param, m))?;
            let name = tool.name.as_bytes();
            if name.is_empty() || name.len() > MAX_NAME {
                let message = format!("a tool name has 1 to {MAX_NAME} bytes here");
                return Err(error(&tool.param, message));
            }
            let from = |at: usize| {
                let ends = at + 1..=name.len();
                ends.filter_map(|end| Some((end - at, codec.token_id(&name[at..end])?)))
                    .collect::<Vec<_>>()
            };
            tools.push(Tool {
                name_len: name.len(),
                steps: (0..name.len()).map(from).collect(),
                args: args.map(Mutex::new),
            });
        }
        let phase = match (free, in_thinking) {
            (true, _) => Phase::Free,
            (false, true) => Phase::Thinking,
            (false, false) => Phase::Start { thought: false },
        };
        let (enter, leave) = match tokens.think {
            _ if free => (vec![], vec![tokens.tool_calls]),
            Some((begin, end)) => (vec![begin], vec![end]),
            None => (vec![], vec![]),
        };
        let mask = ShapeMask {
            rules: Arc::new(Rules {
                tokens,
                answer: answer.map(Mutex::new),
                tools,
                one_call: self.one_call,
            }),
            phase,
            undo: Vec::new(),
        };
        Ok(OutputMask::new(Box::new(mask)).with_free(free || in_thinking, &enter, &leave))
    }
}

impl ToolShape {
    /// The shape of a tool with this name and these parameters (JSON text).
    pub fn new(name: &str, strict: bool, parameters: Option<&str>, param: String) -> Self {
        ToolShape {
            name: name.to_owned(),
            strict: strict.then(|| parameters.unwrap_or(NO_ARGUMENTS).to_owned()),
            param,
        }
    }
}
