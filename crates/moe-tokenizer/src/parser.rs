//! Splits generated tokens into reasoning, answer text and tool calls.

use crate::decode::StreamDecoder;
use crate::error::Result;
use crate::prompt::ControlTokens;
use crate::tekken::{SpecialTokenPolicy, Tekken};

/// One piece of parsed model output.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OutputEvent {
    /// More reasoning text (inside `[THINK]...[/THINK]`).
    Thinking(String),
    /// More answer text.
    Text(String),
    /// A tool call begins; its name is complete.
    ToolCallStart {
        /// Position of the call in this output, starting at 0.
        index: usize,
        /// Name of the called function.
        name: String,
    },
    /// More JSON text of the arguments of the call `index`.
    ToolCallArguments {
        /// Position of the call in this output.
        index: usize,
        /// The next piece of the JSON text.
        delta: String,
    },
    /// The arguments of the call `index` are complete.
    ToolCallEnd {
        /// Position of the call in this output.
        index: usize,
    },
    /// The model ended its turn with `</s>`.
    End,
}

/// A tool call collected from the output.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ParsedToolCall {
    /// Name of the called function.
    pub name: String,
    /// Arguments as the JSON text the model wrote (not validated).
    pub arguments: String,
}

/// The whole output of one assistant turn.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ParsedOutput {
    /// All reasoning text.
    pub thinking: String,
    /// All answer text.
    pub text: String,
    /// The tool calls in order.
    pub tool_calls: Vec<ParsedToolCall>,
    /// `true` if the output ended with `</s>`, `false` if it was cut off.
    pub finished: bool,
}

impl ParsedOutput {
    /// Adds one event to the collected output.
    pub fn apply(&mut self, event: OutputEvent) {
        match event {
            OutputEvent::Thinking(text) => self.thinking.push_str(&text),
            OutputEvent::Text(text) => self.text.push_str(&text),
            OutputEvent::ToolCallStart { name, .. } => {
                self.tool_calls.push(ParsedToolCall {
                    name,
                    arguments: String::new(),
                });
            }
            OutputEvent::ToolCallArguments { delta, .. } => {
                if let Some(call) = self.tool_calls.last_mut() {
                    call.arguments.push_str(&delta);
                }
            }
            OutputEvent::ToolCallEnd { .. } => {}
            OutputEvent::End => self.finished = true,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Text,
    Thinking,
    /// After `[TOOL_CALLS]`: collecting the function name.
    ToolName,
    /// After `[CALL_ID]` (older formats): the id is skipped.
    ToolCallId,
    /// After `[ARGS]`: streaming the arguments.
    ToolArguments,
    /// After `</s>` or [`OutputParser::finish`].
    Done,
}

/// Incremental parser for the tokens a model generates in format v15:
///
/// ```text
/// [THINK]reasoning[/THINK]answer[TOOL_CALLS]name[ARGS]{"json": 1}[TOOL_CALLS]other[ARGS]{}</s>
/// ```
///
/// Feed every generated token to [`push`](Self::push); it appends the events
/// that became certain. Text is only emitted in complete UTF-8 characters.
/// The parser is lenient: control tokens that make no sense at their position
/// are skipped, so odd model output never causes an error. The only error is
/// a token id outside of the vocabulary.
///
/// ```no_run
/// use moe_tokenizer::{ChatRequest, Message, OutputEvent, PromptFormat, Tekken};
///
/// let tokenizer = Tekken::from_file("/path/to/model/tekken.json")?;
/// let format = PromptFormat::new(&tokenizer)?;
/// let mut parser = format.output_parser();
/// let mut events = Vec::new();
/// # let generated: Vec<u32> = Vec::new();
/// for id in generated {
///     parser.push(id, &mut events)?;
///     for event in events.drain(..) {
///         match event {
///             OutputEvent::Text(text) => print!("{text}"),
///             OutputEvent::End => println!(),
///             _ => {}
///         }
///     }
/// }
/// # Ok::<(), moe_tokenizer::Error>(())
/// ```
#[derive(Debug)]
pub struct OutputParser<'a> {
    decoder: StreamDecoder<'a>,
    control: ControlTokens,
    state: State,
    /// Index of the current tool call, if one was started.
    call_index: Option<usize>,
    name: String,
    buffer: String,
    saw_eos: bool,
}

impl<'a> OutputParser<'a> {
    pub(crate) fn new(tokenizer: &'a Tekken, control: ControlTokens) -> Self {
        OutputParser {
            decoder: tokenizer.stream_decoder(SpecialTokenPolicy::Ignore),
            control,
            state: State::Text,
            call_index: None,
            name: String::new(),
            buffer: String::new(),
            saw_eos: false,
        }
    }

    /// Starts inside a reasoning block; use it when the prompt ended with an
    /// open `[THINK]` (see
    /// [`EncodedPrompt::ends_in_thinking`](crate::EncodedPrompt::ends_in_thinking)).
    pub fn start_in_thinking(mut self, in_thinking: bool) -> Self {
        if in_thinking && self.state == State::Text {
            self.state = State::Thinking;
        }
        self
    }

    /// `true` once `</s>` was seen; later tokens are ignored.
    pub fn is_finished(&self) -> bool {
        self.saw_eos
    }

    /// `true` while the parser is inside a reasoning block.
    pub fn in_thinking(&self) -> bool {
        self.state == State::Thinking
    }

    /// Feeds one generated token and appends the resulting events.
    pub fn push(&mut self, id: u32, events: &mut Vec<OutputEvent>) -> Result<()> {
        if self.state == State::Done {
            return Ok(());
        }
        let control = self.control;
        if id == control.eos {
            self.flush(events);
            self.close_call(events);
            self.state = State::Done;
            self.saw_eos = true;
            events.push(OutputEvent::End);
        } else if Some(id) == control.begin_think {
            self.flush(events);
            self.close_call(events);
            self.state = State::Thinking;
        } else if Some(id) == control.end_think {
            self.flush(events);
            if self.state == State::Thinking {
                self.state = State::Text;
            }
        } else if id == control.tool_calls {
            self.flush(events);
            self.close_call(events);
            self.name.clear();
            self.state = State::ToolName;
        } else if Some(id) == control.call_id {
            self.flush(events);
            if self.state == State::ToolName {
                self.state = State::ToolCallId;
            }
        } else if id == control.args {
            self.flush(events);
            if matches!(self.state, State::ToolName | State::ToolCallId) {
                self.start_call(events);
                self.state = State::ToolArguments;
            }
        } else {
            // Ordinary text, or a control token without meaning here (the
            // decoder drops those and ends the current run of bytes).
            self.buffer.clear();
            self.decoder.push_into(id, &mut self.buffer)?;
            self.emit(events);
        }
        Ok(())
    }

    /// Ends the output without `</s>`, for example at a length limit:
    /// flushes held-back bytes and closes an open tool call. Tokens pushed
    /// afterwards are ignored.
    pub fn finish(&mut self, events: &mut Vec<OutputEvent>) {
        if self.state == State::Done {
            return;
        }
        self.flush(events);
        self.close_call(events);
        self.state = State::Done;
    }

    /// Parses a complete output in one go.
    pub fn parse(mut self, ids: &[u32]) -> Result<ParsedOutput> {
        let mut events = Vec::new();
        let mut output = ParsedOutput::default();
        for &id in ids {
            self.push(id, &mut events)?;
            events.drain(..).for_each(|event| output.apply(event));
        }
        self.finish(&mut events);
        events.drain(..).for_each(|event| output.apply(event));
        Ok(output)
    }

    /// Emits what the decoder still holds back for the current state.
    fn flush(&mut self, events: &mut Vec<OutputEvent>) {
        self.buffer = self.decoder.finish();
        self.emit(events);
    }

    /// Routes the text in `self.buffer` according to the current state.
    fn emit(&mut self, events: &mut Vec<OutputEvent>) {
        if self.buffer.is_empty() {
            return;
        }
        let text = std::mem::take(&mut self.buffer);
        match self.state {
            State::Text => events.push(OutputEvent::Text(text)),
            State::Thinking => events.push(OutputEvent::Thinking(text)),
            State::ToolName => self.name.push_str(&text),
            State::ToolArguments => {
                if let Some(index) = self.call_index {
                    events.push(OutputEvent::ToolCallArguments { index, delta: text });
                }
            }
            State::ToolCallId | State::Done => {}
        }
    }

    fn start_call(&mut self, events: &mut Vec<OutputEvent>) {
        let index = self.call_index.map_or(0, |index| index + 1);
        self.call_index = Some(index);
        events.push(OutputEvent::ToolCallStart {
            index,
            name: std::mem::take(&mut self.name),
        });
    }

    /// Closes the tool call that is being read, if any.
    fn close_call(&mut self, events: &mut Vec<OutputEvent>) {
        match self.state {
            // `[TOOL_CALLS]name` without `[ARGS]`: report it with empty arguments.
            State::ToolName | State::ToolCallId => {
                self.start_call(events);
                if let Some(index) = self.call_index {
                    events.push(OutputEvent::ToolCallEnd { index });
                }
            }
            State::ToolArguments => {
                if let Some(index) = self.call_index {
                    events.push(OutputEvent::ToolCallEnd { index });
                }
            }
            State::Text | State::Thinking | State::Done => {}
        }
    }
}
