//! The items of an answer, and the events that tell of them.
use super::{
    super::logprobs::{MessageLogprobs, pop_if},
    tools::Names,
};
use crate::{
    answer::End,
    error::ApiError,
    parser::Part,
    reply::{Origin, Reason, Reply},
};
use rllm_text::scores::Scores;
use serde_json::{Map, Value, json};
use std::{collections::VecDeque, time::Duration};
use tokio::time::{Instant, timeout_at};

/// Writes an answer down as items. Every method returns the events of what it did, for a stream;
/// a whole answer only wants [`Self::whole`] at the end.
pub struct Writer {
    /// The answer object, with the items that are done.
    whole: Value,
    names: Names,
    prompt: usize,
    sequence: u64,
    /// The item that is being written.
    open: Option<Open>,
    /// Blanks of the text that wait for what follows. Before a call they are dropped, as chat drops
    /// them from a whole answer. Those between two calls would else be a message, and given back
    /// it would part the calls of one answer.
    blank: String,
    /// The call being written: its name and its arguments. A client must not see it before it is
    /// whole, as on `/v1/messages`: Codex runs a call once its item is done, whatever the status
    /// of the item says (`handle_output_item_done` in core/src/stream_events_utils.rs,
    /// rust-v0.180.0).
    call: Option<(String, String)>,
    /// For a request that asks for them.
    logprobs: Option<MessageLogprobs>,
    /// Of the tokens whose text no event told yet, with its place in all content.
    scored: VecDeque<(usize, Value)>,
    /// Bytes of all content that an event told of, or that were dropped.
    told: usize,
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Reasoning,
    Message,
}

struct Open {
    kind: Kind,
    id: String,
    text: String,
    logprobs: Vec<Value>,
}

impl Writer {
    /// `prompt`: its tokens.
    pub fn new(
        whole: Value,
        names: Names,
        prompt: usize,
        logprobs: Option<MessageLogprobs>,
    ) -> Self {
        Self {
            whole,
            names,
            prompt,
            sequence: 0,
            open: None,
            blank: String::new(),
            call: None,
            logprobs,
            scored: VecDeque::new(),
            told: 0,
        }
    }

    pub fn whole(&self) -> &Value {
        &self.whole
    }

    fn event(&mut self, kind: &str, more: Value) -> String {
        let mut event = Map::new();
        event.insert("type".into(), json!(kind));
        event.insert("sequence_number".into(), json!(self.sequence));
        if let Value::Object(more) = more {
            event.extend(more);
        }
        self.sequence += 1;
        format!("event: {kind}\ndata: {}\n\n", Value::Object(event))
    }

    /// An event with the answer object.
    fn state(&mut self, kind: &str) -> String {
        let response = self.whole.clone();
        self.event(kind, json!({"response": response}))
    }

    /// Before anything else.
    fn begin(&mut self) -> String {
        self.state("response.created") + &self.alive()
    }

    /// Nothing new. No type of event says only this, and one that clients do not know may be an
    /// error to them.
    fn alive(&mut self) -> String {
        self.state("response.in_progress")
    }

    fn index(&self) -> usize {
        self.whole["output"].as_array().map_or(0, Vec::len)
    }

    /// `scores`: of the tokens that came with them, for a request that asks for the logprobs.
    pub fn parts(&mut self, parts: Vec<Part>, scores: Vec<Scores>, origin: &Origin) -> String {
        if let Some(logprobs) = &mut self.logprobs {
            self.scored.extend(logprobs.next(scores, origin));
        }
        let mut out = String::new();
        for part in parts {
            match part {
                Part::Reasoning(text) => self.text(Kind::Reasoning, text, &mut out),
                Part::Content(text) => {
                    let mut text = std::mem::take(&mut self.blank) + &text;
                    self.blank = text.split_off(text.trim_end().len());
                    self.text(Kind::Message, text, &mut out);
                }
                Part::ToolStart { name, .. } => {
                    let blank = std::mem::take(&mut self.blank);
                    self.told(&blank);
                    self.close("completed", &mut out);
                    self.call = Some((name, String::new()));
                }
                Part::ToolArgs { text, .. } => {
                    if let Some((_, arguments)) = &mut self.call {
                        *arguments += &text;
                    }
                }
                Part::ToolEnd { .. } => {
                    if let Some((name, arguments)) = self.call.take() {
                        self.function_call(name, arguments, &mut out);
                    }
                }
            }
        }
        out
    }

    /// The next `text` of the content is told now, or dropped. Returns the logprobs of the tokens
    /// that begin in it, also of one that goes on after it.
    fn told(&mut self, text: &str) -> Vec<Value> {
        self.told += text.len();
        let mut scored = Vec::new();
        while let Some((_, one)) = pop_if(&mut self.scored, |(at, _)| *at < self.told) {
            scored.push(one);
        }
        scored
    }

    fn text(&mut self, kind: Kind, text: String, out: &mut String) {
        if text.is_empty() {
            return;
        }
        if self.open.as_ref().is_none_or(|open| open.kind != kind) {
            self.close("completed", out);
            let id = match kind {
                Kind::Reasoning => id("rs"),
                Kind::Message => id("msg"),
            };
            let open = Open {
                kind,
                id,
                text: String::new(),
                logprobs: Vec::new(),
            };
            let index = self.index();
            let mut item = open.item("in_progress");
            item["content"] = json!([]);
            *out += &self.event(
                "response.output_item.added",
                json!({"output_index": index, "item": item}),
            );
            *out += &self.event(
                "response.content_part.added",
                json!({"item_id": open.id, "output_index": index, "content_index": 0,
                       "part": open.part()}),
            );
            self.open = Some(open);
        }
        let index = self.index();
        let scored = match kind {
            Kind::Reasoning => Vec::new(),
            Kind::Message => self.told(&text),
        };
        let Some(open) = &mut self.open else { return };
        open.text += &text;
        let id = open.id.clone();
        *out += &match kind {
            Kind::Reasoning => self.event(
                "response.reasoning_text.delta",
                json!({"item_id": id, "output_index": index, "content_index": 0, "delta": text}),
            ),
            Kind::Message => {
                let logprobs = without_bytes(&scored);
                open.logprobs.extend(scored);
                self.event(
                    "response.output_text.delta",
                    json!({"item_id": id, "output_index": index, "content_index": 0,
                           "delta": text, "logprobs": logprobs}),
                )
            }
        };
    }

    /// Ends the item that is being written, if any.
    fn close(&mut self, status: &str, out: &mut String) {
        let Some(open) = self.open.take() else { return };
        let index = self.index();
        let mut done = json!({"item_id": open.id, "output_index": index, "content_index": 0,
                              "text": open.text});
        let kind = match open.kind {
            Kind::Reasoning => "response.reasoning_text.done",
            Kind::Message => {
                done["logprobs"] = json!(without_bytes(&open.logprobs));
                "response.output_text.done"
            }
        };
        *out += &self.event(kind, done);
        *out += &self.event(
            "response.content_part.done",
            json!({"item_id": open.id, "output_index": index, "content_index": 0,
                   "part": open.part()}),
        );
        self.done(open.item(status), out);
    }

    /// A call, which is whole: all its events at once.
    fn function_call(&mut self, name: String, arguments: String, out: &mut String) {
        let index = self.index();
        let id = id("fc");
        let mut item = json!({"id": id, "type": "function_call", "status": "in_progress",
            "arguments": "", "call_id": self::id("call"), "name": name});
        if let Some((namespace, name)) = self.names.get(&name) {
            item["name"] = json!(name);
            item["namespace"] = json!(namespace);
        }
        *out += &self.event(
            "response.output_item.added",
            json!({"output_index": index, "item": item}),
        );
        *out += &self.event(
            "response.function_call_arguments.delta",
            json!({"item_id": id, "output_index": index, "delta": arguments}),
        );
        *out += &self.event(
            "response.function_call_arguments.done",
            json!({"item_id": id, "output_index": index, "name": item["name"],
                   "arguments": arguments}),
        );
        item["status"] = json!("completed");
        item["arguments"] = json!(arguments);
        self.done(item, out);
    }

    fn done(&mut self, item: Value, out: &mut String) {
        let index = self.index();
        *out += &self.event(
            "response.output_item.done",
            json!({"output_index": index, "item": item}),
        );
        if let Some(output) = self.whole["output"].as_array_mut() {
            output.push(item);
        }
    }

    /// The answer ended, and all its parts were written. A call that was cut short is not there.
    pub fn end(&mut self, reply: &Reply, end: &End) -> String {
        let status = match reply.reason(end) {
            Reason::Length => "incomplete",
            Reason::Stop | Reason::ToolCalls => "completed",
        };
        let mut out = String::new();
        // Those after the reasoning alone are no message.
        if self
            .open
            .as_ref()
            .is_some_and(|open| open.kind == Kind::Message)
        {
            let blank = std::mem::take(&mut self.blank);
            self.text(Kind::Message, blank, &mut out);
        }
        self.close(status, &mut out);
        self.whole["status"] = json!(status);
        if status == "incomplete" {
            self.whole["incomplete_details"] = json!({"reason": "max_output_tokens"});
        }
        self.whole["usage"] = json!({"input_tokens": self.prompt,
            "input_tokens_details": {"cached_tokens": reply.cached, "cache_write_tokens": 0},
            "output_tokens": end.completion_tokens,
            "output_tokens_details": {"reasoning_tokens": end.reasoning_tokens},
            "total_tokens": self.prompt + end.completion_tokens});
        out + &self.state(&format!("response.{status}"))
    }

    /// The answer failed. An item that is open stays so: a closed one would look whole.
    fn fail(&mut self, error: &ApiError) -> String {
        // Of the codes that OpenAI has, those that fit. Codex asks again after a `server_error`,
        // and not after an `invalid_prompt`.
        let code = match error.status.is_client_error() {
            true => "invalid_prompt",
            false => "server_error",
        };
        self.whole["status"] = json!("failed");
        self.whole["error"] = json!({"code": code, "message": error.message});
        self.state("response.failed")
    }
}

impl Open {
    fn part(&self) -> Value {
        match self.kind {
            Kind::Reasoning => json!({"type": "reasoning_text", "text": self.text}),
            Kind::Message => json!({"type": "output_text", "text": self.text, "annotations": [],
                                    "logprobs": self.logprobs}),
        }
    }

    fn item(&self, status: &str) -> Value {
        let content = json!([self.part()]);
        match self.kind {
            Kind::Reasoning => json!({"id": self.id, "type": "reasoning", "summary": [],
                "content": content, "encrypted_content": null,
                "status": status}),
            Kind::Message => json!({"id": self.id, "type": "message", "status": status,
                "role": "assistant", "content": content}),
        }
    }
}

/// The logprobs as the events of the text have them: without the bytes, which only the item has
/// (`_to_stream_logprobs` of vLLM, and the types of OpenAI).
fn without_bytes(all: &[Value]) -> Vec<Value> {
    let bare = |one: &Value| json!({"token": one["token"], "logprob": one["logprob"]});
    all.iter()
        .map(|one| {
            let mut out = bare(one);
            let top = one["top_logprobs"].as_array();
            out["top_logprobs"] = top.into_iter().flatten().map(bare).collect();
            out
        })
        .collect()
}

/// Codex sends an ID back only if it has a prefix (`is_prefixed` in
/// protocol/src/response_item_id.rs, rust-v0.180.0).
fn id(prefix: &str) -> String {
    format!("{prefix}_{:016x}", crate::random())
}

pub struct Stream {
    writer: Writer,
    reply: Reply,
    ping: Duration,
    begun: bool,
    ended: bool,
}

impl Stream {
    pub fn new(writer: Writer, reply: Reply, ping: Duration) -> Self {
        Self {
            writer,
            reply,
            ping,
            begun: false,
            ended: false,
        }
    }

    /// The next events. The first ones come at once, also while the request waits.
    pub async fn next(&mut self) -> Option<String> {
        if !self.begun {
            self.begun = true;
            return Some(self.writer.begin());
        }
        let silent = Instant::now() + self.ping;
        while !self.ended {
            let text = match timeout_at(silent, self.step()).await {
                // Codex gives a silent stream up after five minutes, and a comment is silence.
                Err(_) => self.writer.alive(),
                Ok(Ok(text)) => text,
                Ok(Err(error)) => {
                    self.ended = true;
                    self.writer.fail(&error)
                }
            };
            if !text.is_empty() {
                return Some(text);
            }
        }
        None
    }

    /// Nothing is lost if the caller stops waiting.
    async fn step(&mut self) -> Result<String, ApiError> {
        let (parts, end) = self.reply.next().await?;
        // At once, so that no call after the broken one is sent.
        self.reply.check()?;
        let scores = std::mem::take(&mut self.reply.scores);
        let mut out = self.writer.parts(parts, scores, &self.reply.origin);
        if let Some(end) = end {
            self.ended = true;
            out += &self.writer.end(&self.reply, &end);
        }
        Ok(out)
    }
}
