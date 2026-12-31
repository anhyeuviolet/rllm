//! An answer split into reasoning, content and tool calls, for the interfaces that have them.
use crate::{
    App,
    answer::End,
    constrain::Form,
    engine_thread::{Generation, Output},
    error::ApiError,
    parser::{self, ModelParser, Part, Sources},
    request::Request,
    several::Source,
};
use rllm_text::{scores::Scores, stream::Finish};
use serde_json::Value;
use std::ops::Range;

pub struct Reply {
    generation: Generation,
    parser: Box<dyn ModelParser>,
    /// Tool calls the client gets. The parser reads them all.
    max_calls: usize,
    /// Tokens of the prompt that were known already. Right from the first parts on.
    pub cached: usize,
    /// Of the tokens since somebody last took them, for a request with `logprobs`.
    pub scores: Vec<Scores>,
    /// Of the last parts only.
    pub origin: Origin,
    /// Whether a whole tool call came out.
    called: bool,
    /// Whether one was left unfinished, for any reason.
    cut: bool,
    /// Whether the model did that, and not the limit or a stop string.
    broken: bool,
}

/// Which tokens are in the content.
#[derive(Debug, Default)]
pub struct Origin {
    /// [`crate::answer::Slice::spans`] of the tokens that came.
    pub spans: Vec<Option<Range<usize>>>,
    pub sources: Sources,
}

impl Source for Reply {
    type Item = Result<(Vec<Part>, Option<End>), ApiError>;
    fn pull(&mut self) -> impl Future<Output = Self::Item> + Send {
        self.next()
    }
}

#[derive(Debug, PartialEq)]
pub enum Reason {
    Stop,
    Length,
    ToolCalls,
}

impl Reply {
    /// Puts the request in the queue. Tool calls after the first `max_calls` are dropped: 0 for
    /// a client that wants none, 1 for one that cannot take several. With 1 the answer ends after
    /// that call; a form already leaves room for no other.
    pub async fn start(
        app: &App,
        mut request: Request,
        tools: &[Value],
        max_calls: usize,
    ) -> Result<Self, ApiError> {
        request.one_call = max_calls == 1 && request.form.is_none();
        let thinking = request.prompt.thinking;
        let mut parser = parser::parser(&app.tokenizer, thinking, tools)
            .map_err(|e| ApiError::internal(e.to_string()))?;
        if request.extras.logprobs.is_some() {
            parser.note_sources();
        }
        if let Some(note) = request.form.as_ref().and_then(Form::either) {
            parser.hold(note.bytes);
        }
        Ok(Self {
            generation: app.engine.submit(request).await?,
            parser,
            max_calls,
            cached: 0,
            scores: Vec::new(),
            origin: Origin::default(),
            called: false,
            cut: false,
            broken: false,
        })
    }

    pub fn ticket(&self) -> u64 {
        self.generation.ticket()
    }

    /// Waits until the engine works on the request. Need not be called.
    pub async fn started(&mut self) -> Result<(), ApiError> {
        match self.generation.next().await? {
            Output::Started { cached } => self.cached = cached,
            Output::Slice(_) => return Err(ApiError::internal("an answer before its start")),
        }
        Ok(())
    }

    /// What the next slice of tokens added, perhaps nothing. Nothing comes after the end.
    /// Nothing is lost if the caller stops waiting.
    pub async fn next(&mut self) -> Result<(Vec<Part>, Option<End>), ApiError> {
        let slice = loop {
            match self.generation.next().await? {
                Output::Slice(slice) => break slice,
                Output::Started { cached } => self.cached = cached,
            }
        };
        let mut parts = Vec::new();
        for piece in slice.pieces {
            parts.extend(self.parser.push(piece));
        }
        let wanted = |cut: Option<usize>| cut.is_some_and(|index| index < self.max_calls);
        self.cut = wanted(self.parser.cut());
        self.broken = self.cut;
        if let Some(end) = &slice.end {
            parts.extend(self.parser.finish());
            self.cut = wanted(self.parser.cut());
            if end.finish == Finish::Stop && end.stop.is_none() {
                self.broken = self.cut;
            }
        }
        self.scores.extend(slice.scores);
        self.origin = Origin {
            spans: slice.spans,
            sources: self.parser.sources(),
        };
        parts.retain(|part| match part {
            Part::Reasoning(_) | Part::Content(_) => true,
            Part::ToolStart { index, .. }
            | Part::ToolArgs { index, .. }
            | Part::ToolEnd { index } => *index < self.max_calls,
        });
        self.called |= parts.iter().any(|p| matches!(p, Part::ToolEnd { .. }));
        Ok((parts, slice.end))
    }

    /// Fails once the model has left a call unfinished and gone on or ended its answer. Such an
    /// answer lacks something that the client cannot see.
    pub fn check(&self) -> Result<(), ApiError> {
        if self.broken {
            let message = "the model ended its answer in the middle of a tool call";
            eprintln!("request {:016x}: {message}", self.ticket());
            return Err(ApiError::internal(message));
        }
        Ok(())
    }

    /// Why the answer ended. Only right after the last parts. `ToolCalls` says that all of them
    /// are whole.
    pub fn reason(&self, end: &End) -> Reason {
        match end.finish {
            Finish::Length => Reason::Length,
            Finish::Stop if self.called && !self.cut => Reason::ToolCalls,
            Finish::Stop => Reason::Stop,
        }
    }

    /// Waits for the whole answer.
    pub async fn collect(&mut self) -> Result<(Message, End), ApiError> {
        let mut message = Message::default();
        let mut call = None;
        loop {
            let (parts, end) = self.next().await?;
            for part in parts {
                match part {
                    Part::Reasoning(text) => message.reasoning += &text,
                    Part::Content(text) => message.content += &text,
                    Part::ToolStart { name, .. } => call = Some((name, String::new())),
                    Part::ToolArgs { text, .. } => {
                        if let Some((_, arguments)) = &mut call {
                            *arguments += &text;
                        }
                    }
                    Part::ToolEnd { .. } => message.calls.extend(call.take()),
                }
            }
            if let Some(end) = end {
                if !message.calls.is_empty() || self.cut {
                    // As vLLM does, but only here: a stream has sent the blanks by now.
                    message.content = message.content.trim().into();
                }
                return Ok((message, end));
            }
        }
    }
}

#[derive(Debug, Default)]
pub struct Message {
    pub reasoning: String,
    pub content: String,
    /// The name of each tool and its arguments, the text of a JSON object. Only whole calls.
    pub calls: Vec<(String, String)>,
}
