//! From drawn tokens to text and control tokens, and where the answer ends.
use crate::{
    constrain::Form,
    parser::{self, ModelParser, Part, Piece},
    request::Request,
};
use rllm_runtime::engine::Taken;
use rllm_text::{
    Error, Result,
    scores::Scores,
    stream::{Finish, TextStream},
    tokenizer::Tokenizer,
};
use serde_json::{Value, json};
use std::{ops::Range, sync::Arc};

#[derive(Debug, Clone, PartialEq)]
pub struct End {
    pub finish: Finish,
    /// The stop string that ended the answer.
    pub stop: Option<String>,
    /// The end token that ended it, unless that is `<|im_end|>`, the usual one.
    pub token: Option<u32>,
    /// All tokens drawn, the one that ended the answer included.
    pub completion_tokens: usize,
    pub reasoning_tokens: usize,
}

impl End {
    /// `stop_reason` of a whole answer of `/v1/completions` as vLLM gives it: the stop string, or
    /// the ID of an unusual end token (`completion_sum_too_long` in the recorded
    /// `api/replies-more.json`).
    pub fn stop_reason(&self) -> Value {
        match (&self.stop, self.token) {
            (Some(stop), _) => json!(stop),
            (None, token) => json!(token),
        }
    }
}

/// What one slice of tokens added to the answer.
#[derive(Debug)]
pub struct Slice {
    pub pieces: Vec<Piece>,
    /// Set on the last slice.
    pub end: Option<End>,
    /// Of each of its tokens, those without a text included. Only for a request with `logprobs`.
    pub scores: Vec<Scores>,
    /// Where the text of each of these tokens is, in the places of [`crate::parser::Source`]. A
    /// stop string is after all that the parser gets. Empty for a token that ends in the middle
    /// of a character: the one that completes it begins at the same place. None for a token that
    /// ends an answer.
    pub spans: Vec<Option<Range<usize>>>,
    /// Which of its tokens are of a note ([`crate::constrain::Note`]). The client gets nothing of
    /// them: they are not in `spans`, and have to be left out of `scores`.
    pub noted: Range<usize>,
}

/// Counts the text of the tokens as if nothing were held back or cut off.
struct Places {
    text: TextStream,
    at: usize,
    spans: Vec<Option<Range<usize>>>,
}

impl Places {
    fn text(&mut self, tokenizer: &Tokenizer, id: u32) -> Result<()> {
        let from = self.at;
        self.at += self.text.push(tokenizer, id)?.len();
        self.spans.push(Some(from..self.at));
        Ok(())
    }

    fn special(&mut self) {
        // A character that nothing completes any more.
        self.at += self.text.finish().len();
        self.spans.push(Some(self.at..self.at + 1));
        self.at += 1;
    }
}

/// Tells when the only call that a client takes is whole. It reads the answer as the reader of the
/// client does ([`crate::reply::Reply`]), so that a `</tool_call>` in the reasoning, in a text or in
/// a value, or after a call that was left unfinished, ends nothing.
struct OneCall {
    parser: Box<dyn ModelParser>,
    whole: bool,
}

impl OneCall {
    fn push(&mut self, piece: Piece) {
        let first = |part: &Part| matches!(part, Part::ToolEnd { index: 0 });
        self.whole |= self.parser.push(piece).iter().any(first);
    }
}

pub struct Answer {
    tokenizer: Arc<Tokenizer>,
    end: Arc<[u32]>,
    think_end: Option<u32>,
    turn_end: Option<u32>,
    stop: Vec<String>,
    ignore_eos: bool,
    min_tokens: usize,
    max_tokens: usize,
    text: TextStream,
    /// The tokens given to `text` since it was last emptied, and how much text they gave.
    run: Vec<u32>,
    shown: usize,
    thinking: bool,
    tokens: usize,
    reasoning: usize,
    /// The tokens after the reasoning that may turn out to be more of it, for an answer that is
    /// calls or JSON ([`crate::parser::ModelParser::hold`]). A stop string is not looked for in
    /// them: it would end the answer before there is one.
    words: Option<usize>,
    /// The tokens of the note that follows them where they are more reasoning
    /// ([`crate::constrain::Note`]), and those that are still to come. They count as reasoning, and
    /// no stop string is looked for in them either.
    note: usize,
    noting: usize,
    /// For a request with `logprobs`.
    places: Option<Places>,
    /// For [`Request::one_call`].
    one_call: Option<OneCall>,
}

impl Answer {
    pub fn new(tokenizer: Arc<Tokenizer>, end: Arc<[u32]>, request: &Request) -> Result<Self> {
        let places = || -> Result<Places> {
            Ok(Places {
                text: TextStream::new(Vec::new())?,
                at: 0,
                spans: Vec::new(),
            })
        };
        let one_call = || match parser::parser(&tokenizer, request.prompt.thinking, &[]) {
            // The tools only give the types of the arguments, which nobody reads here.
            Ok(parser) => Ok(OneCall {
                parser,
                whole: false,
            }),
            Err(e) => Err(Error(e.to_string())),
        };
        let note = request.form.as_ref().and_then(Form::either);
        // Also where they come later: one that is not right is refused here.
        let mut text = TextStream::new(request.stop.clone())?;
        if note.is_some() && !request.prompt.thinking {
            text = TextStream::new(Vec::new())?;
        }
        Ok(Self {
            one_call: request.one_call.then(one_call).transpose()?,
            places: request.extras.logprobs.map(|_| places()).transpose()?,
            think_end: tokenizer.special("</think>"),
            turn_end: tokenizer.special("<|im_end|>"),
            tokenizer,
            end,
            stop: request.stop.clone(),
            ignore_eos: request.ignore_eos,
            min_tokens: request.min_tokens,
            max_tokens: request.max_tokens,
            text,
            run: Vec::new(),
            shown: 0,
            thinking: request.prompt.thinking,
            tokens: 0,
            reasoning: 0,
            words: note.map(|_| 0),
            note: note.map_or(0, |note| note.tokens.len()),
            noting: 0,
        })
    }

    pub fn tokens(&self) -> usize {
        self.tokens
    }

    /// Takes the tokens of a slice up to the one that ends the answer.
    pub fn push(&mut self, slice: &[u32]) -> Result<(Slice, Taken)> {
        let mut pieces = Vec::new();
        let mut used = 0;
        let mut finish = None;
        let mut noted = 0..0;
        while finish.is_none() && used < slice.len() {
            if self.noting > 0 {
                let from = if noted.is_empty() { used } else { noted.start };
                noted = from..used + 1;
            }
            finish = self.token(slice[used], &mut pieces)?;
            used += 1;
        }
        let last = used.checked_sub(1).map(|last| slice[last]);
        let token = last.filter(|id| self.end.contains(id) && last != self.turn_end);
        let end = finish.map(|finish| End {
            finish,
            stop: self.text.stopped().then(|| self.found()).flatten(),
            // Not one that was only skipped, up to the limit.
            token: token.filter(|_| finish == Finish::Stop && !self.text.stopped()),
            completion_tokens: self.tokens,
            reasoning_tokens: self.reasoning,
        });
        let places = self.places.as_mut();
        let spans = places.map(|places| std::mem::take(&mut places.spans));
        Ok((
            Slice {
                pieces,
                end,
                scores: Vec::new(),
                spans: spans.unwrap_or_default(),
                noted,
            },
            Taken { used, finish },
        ))
    }

    fn token(&mut self, id: u32, pieces: &mut Vec<Piece>) -> Result<Option<Finish>> {
        self.tokens += 1;
        if self.end.contains(&id) {
            if let Some(places) = &mut self.places {
                places.spans.push(None);
            }
            // The model cannot be kept from drawing an end token, so an early one is skipped.
            if !self.ignore_eos && self.tokens > self.min_tokens {
                self.flush(pieces);
                return Ok(Some(Finish::Stop));
            }
        } else {
            let thought = std::mem::take(&mut self.thinking);
            self.thinking = thought && Some(id) != self.think_end;
            self.reasoning += usize::from(self.thinking);
            let name = std::str::from_utf8(self.tokenizer.token_bytes(id)?);
            let special = name.is_ok_and(|name| self.tokenizer.special(name) == Some(id));
            if !thought {
                match &mut self.words {
                    Some(words) if !special => *words += 1,
                    words => {
                        let words = words.take().filter(|_| Some(id) == self.think_end);
                        if let Some(words) = words {
                            self.reasoning += words;
                            self.noting = self.note;
                        }
                    }
                }
            }
            if special {
                if let Some(places) = &mut self.places {
                    places.special();
                }
                // Its name is not part of the text, and the text before it comes first.
                self.flush(pieces);
                if !self.text.stopped() {
                    pieces.push(Piece::Special(id));
                    self.run.clear();
                    self.shown = 0;
                    let stop = match self.words.is_some() || self.noting > 0 {
                        true => Vec::new(),
                        false => self.stop.clone(),
                    };
                    self.text = TextStream::new(stop)?;
                    if let Some(call) = &mut self.one_call {
                        call.push(Piece::Special(id));
                        // As a stop string, whatever `min_tokens` and `ignore_eos` say. The
                        // `</tool_call>` belongs to the call, though it is whole before.
                        if call.whole {
                            return Ok(Some(Finish::Stop));
                        }
                    }
                }
            } else {
                if let Some(places) = &mut self.places {
                    places.text(&self.tokenizer, id)?;
                    if self.noting > 0 {
                        places.spans.pop();
                    }
                }
                self.run.push(id);
                let text = self.text.push(&self.tokenizer, id)?;
                self.show(text, pieces);
                if self.noting > 0 {
                    self.reasoning += 1;
                    self.noting -= 1;
                    if self.noting == 0 {
                        self.flush(pieces);
                        self.run.clear();
                        self.shown = 0;
                        self.text = TextStream::new(self.stop.clone())?;
                    }
                }
            }
        }
        if !self.text.stopped() && self.tokens == self.max_tokens {
            self.flush(pieces);
            if !self.text.stopped() {
                return Ok(Some(Finish::Length));
            }
        }
        Ok(self.text.stopped().then_some(Finish::Stop))
    }

    fn flush(&mut self, pieces: &mut Vec<Piece>) {
        let text = self.text.finish();
        self.show(text, pieces);
    }

    fn show(&mut self, text: String, pieces: &mut Vec<Piece>) {
        self.shown += text.len();
        if let Some(call) = self.one_call.as_mut().filter(|_| !text.is_empty()) {
            call.push(Piece::Text(text.clone()));
        }
        match pieces.last_mut() {
            _ if text.is_empty() => {}
            Some(Piece::Text(last)) => last.push_str(&text),
            _ => pieces.push(Piece::Text(text)),
        }
    }

    /// The stop string found. `TextStream` does not tell, but it starts where its text ended.
    fn found(&self) -> Option<String> {
        let text = self.tokenizer.decode(&self.run).ok()?;
        let rest = text.get(self.shown..)?;
        self.stop.iter().find(|s| rest.starts_with(*s)).cloned()
    }
}
