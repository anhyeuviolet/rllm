//! Splits what a model writes into reasoning, answer and tool calls.
//!
//! The input is what the engine thread produces: text, and the numbers of control tokens that
//! were kept out of the text. The output is what the HTTP layer turns into deltas. Joining the
//! parts of one kind gives the same result however the input was cut into pieces.
mod qwen4;
pub(crate) use qwen4::is_space;
#[cfg(test)]
mod tests;

use rllm_text::tokenizer::Tokenizer;
use std::ops::Range;

#[derive(Debug, Clone, PartialEq)]
pub enum Piece {
    /// Whole characters only.
    Text(String),
    /// A control token, by its ID.
    Special(u32),
}

#[derive(Debug, Clone, PartialEq)]
pub enum Part {
    Reasoning(String),
    Content(String),
    ToolStart {
        index: usize,
        name: String,
    },
    /// The `ToolArgs` of one call join into one JSON object, written as Python's `json.dumps`,
    /// once the call has its `ToolEnd`. Before that they are the start of one.
    ToolArgs {
        index: usize,
        text: String,
    },
    /// The call is whole. A call that never gets one was cut short (the answer ended, or a tag
    /// ended it in the middle of a parameter): its arguments are not a JSON object, and it must
    /// not be run. The next call may start without it.
    ToolEnd {
        index: usize,
    },
}

/// Where a stretch of content came from. Places count what [`ModelParser::push`] was given: the
/// bytes of a text, and one for a control token.
#[derive(Debug, Clone, PartialEq)]
pub struct Source {
    /// Its length as content, in bytes. That of `from`, but for a control token that is text.
    pub len: usize,
    pub from: Range<usize>,
}

/// What became of the pieces, for who wants to know which tokens are in the content.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Sources {
    /// Of every [`Part::Content`], in order. One part may have several.
    pub all: Vec<Source>,
    /// Nothing before this place can become content any more.
    pub behind: usize,
}

pub trait ModelParser: Send {
    fn push(&mut self, piece: Piece) -> Vec<Part>;
    /// For an answer that is calls or JSON, with words before them ([`crate::constrain::Words`]).
    /// What they are shows after them: before a call they are content, before a `</think>` they are
    /// reasoning, and they are held until then. The next `note` bytes after that `</think>` are
    /// dropped ([`crate::constrain::Note`]).
    fn hold(&mut self, note: usize);
    /// Notes [`Self::sources`] from now on. Only those who ask for logprobs need them.
    fn note_sources(&mut self);
    /// Of the content since this was last asked.
    fn sources(&mut self) -> Sources;
    /// The answer ended, perhaps in the middle of something.
    fn finish(&mut self) -> Vec<Part>;
    /// The index of the first call that was begun and left unfinished, also if it had no name yet
    /// and so no `ToolStart`. One that may still go on is none of them, until [`Self::finish`].
    fn cut(&self) -> Option<usize>;
}

#[derive(Debug, PartialEq)]
pub enum ParserError {
    /// The tokenizer has no control token with this name: it is not that of the Qwen4 family.
    MissingToken(&'static str),
}

impl std::fmt::Display for ParserError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingToken(name) => write!(f, "the tokenizer has no token {name}"),
        }
    }
}
impl std::error::Error for ParserError {}

/// The parser of the checkpoint, which the tokenizer tells: this server serves the Qwen4 family
/// only, and the name that clients call the model by (`--model`) is a label, not a choice.
/// `thinking`: the answer starts inside the reasoning. `tools`: the `tools` list of the request,
/// in the OpenAI form; it gives the types of the arguments. Calls are read with or without it.
/// The caller drops the tool parts when `tool_choice` is `none` and when the request has no
/// `tools`.
pub fn parser(
    tokenizer: &Tokenizer,
    thinking: bool,
    tools: &[serde_json::Value],
) -> Result<Box<dyn ModelParser>, ParserError> {
    Ok(Box::new(qwen4::Qwen4::new(
        qwen4::Ids::read(tokenizer)?,
        thinking,
        tools,
    )))
}
