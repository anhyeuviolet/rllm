//! `POST /v1/messages` and `POST /v1/messages/count_tokens`.
use super::{Failure, convert, failure};
use crate::{
    App, Shared,
    answer::End,
    constrain::{Choice, Form},
    error::ApiError,
    extras::{Extras, LEAST_BUDGET},
    http,
    parser::Part,
    reply::{Reason, Reply},
    request::{Arrival, Body, Fields, Prompt, Request, Thinking, blocking},
};
use axum::{extract::State, http::StatusCode, response::Response};
use serde_json::{Map, Value, json};
use std::time::Duration;
use tokio::time::{Instant, timeout_at};

struct Call {
    request: Request,
    tools: Vec<Value>,
    max_calls: usize,
    stream: bool,
}

pub async fn answer(
    State(app): Shared,
    arrival: Arrival,
    body: Result<Body, ApiError>,
) -> Result<Response, Failure> {
    let Body(body) = body?;
    let reader = app.clone();
    let call = blocking(move || {
        let begun = std::time::Instant::now();
        let mut call = read(&reader, &body)?;
        call.request.arrived(&arrival, begun)?;
        Ok(call)
    })
    .await?;
    let prompt = call.request.prompt.tokens.len();
    let mut reply = Reply::start(&app, call.request, &call.tools, call.max_calls).await?;
    let id = format!("chatcmpl-{:016x}", reply.ticket());
    let model = app.config.model.clone();
    if call.stream {
        let stream = Stream {
            id,
            model,
            reply,
            prompt,
            ping: app.config.ping,
            begun: false,
            ended: false,
            block: None,
            index: 0,
            call: None,
        };
        return Ok(http::events(stream, |mut stream| async move {
            let text = stream.next().await?;
            Some((text, stream))
        }));
    }
    let (message, end) = reply.collect().await?;
    reply.check()?;
    let mut content = Vec::new();
    if !message.reasoning.is_empty() {
        content.push(json!({"type": "thinking", "thinking": message.reasoning,
                            "signature": signature()}));
    }
    if !message.content.is_empty() {
        content.push(json!({"type": "text", "text": message.content}));
    }
    for (name, arguments) in message.calls {
        let input: Map<_, _> =
            serde_json::from_str(&arguments).map_err(|e| ApiError::internal(e.to_string()))?;
        content.push(json!({"type": "tool_use", "id": tool_id(), "name": name, "input": input}));
    }
    if content.is_empty() {
        // Some clients count on a first block.
        content.push(json!({"type": "text", "text": ""}));
    }
    let (reason, sequence) = stop_reason(&reply, &end);
    let mut whole = json!({"id": id, "type": "message", "role": "assistant", "content": content,
                           "model": model, "stop_reason": reason});
    if let Some(sequence) = sequence {
        whole["stop_sequence"] = json!(sequence);
    }
    whole["usage"] = usage(prompt, reply.cached, end.completion_tokens);
    Ok(http::json(StatusCode::OK, &whole))
}

/// What [`answer`] would give the model for this body. Needs no engine.
pub fn prompt(app: &App, body: &[u8]) -> Result<Prompt, ApiError> {
    let mut fields = Fields::parse(body)?;
    let mut talk = Talk::take(app, &mut fields, false)?;
    fields.model(app)?;
    fields.finish(app)?;
    talk.prompt(app)
}

pub async fn count(State(app): Shared, body: Result<Body, ApiError>) -> Result<Response, Failure> {
    let Body(body) = body?;
    let count = blocking(move || Ok(prompt(&app, &body)?.tokens.len())).await?;
    let body = json!({"input_tokens": count,
                      "context_management": {"original_input_tokens": count}});
    Ok(http::json(StatusCode::OK, &body))
}

/// What makes the prompt, and what becomes of the calls in the answer.
struct Talk {
    messages: Vec<Value>,
    tools: Vec<Value>,
    thinking: Thinking,
    /// The most tokens of the reasoning.
    limit: Option<usize>,
    choice: Choice,
    /// Whether several calls may come.
    parallel: bool,
    /// Whether there will be an answer: then images are decoded, else only counted.
    answer: bool,
}

impl Talk {
    /// `answer`: whether there will be one. What only changes the answer is no error before that.
    fn take(app: &App, fields: &mut Fields, answer: bool) -> Result<Self, ApiError> {
        let messages = convert::messages(fields, app.engine.vision().is_some())?;
        let tools = convert::tools(fields)?;
        let (thinking, limit) = thinking(app, fields, answer)?;
        let mut choice = fields.take_object("tool_choice")?;
        let kind = choice.take::<String>("type")?;
        let single = choice.take("disable_parallel_tool_use")?.unwrap_or(false);
        let made = match kind.as_deref() {
            Some("none") => Choice::None,
            None | Some("auto") => Choice::Auto,
            // What only changes the answer.
            Some("any" | "tool") if !answer => Choice::Auto,
            Some("any" | "tool") if !app.config.constrain => {
                let message = "`tool_choice.type` may only be \"auto\" or \"none\"";
                return Err(ApiError::bad_request(message).at("tool_choice"));
            }
            Some("any") => Choice::Required,
            Some("tool") => match choice.take::<String>("name")?.filter(|n| !n.is_empty()) {
                Some(name) => Choice::Named(name),
                None => {
                    let message = "Value error, tool_choice.name is required when type is 'tool'";
                    return Err(choice.wrong("name", "value_error", message));
                }
            },
            Some(_) => {
                let message = "Input should be 'auto', 'any', 'tool' or 'none'";
                return Err(choice.wrong("type", "literal_error", message));
            }
        };
        choice.finish(app)?;
        Ok(Self {
            messages,
            choice: made,
            parallel: !single,
            tools,
            thinking,
            limit,
            answer,
        })
    }

    fn prompt(&mut self, app: &App) -> Result<Prompt, ApiError> {
        let messages = std::mem::take(&mut self.messages);
        let images = app.images(self.answer);
        Prompt::chat_with(
            &app.tokenizer,
            messages,
            &self.tools,
            &self.thinking,
            true,
            images,
        )
    }
}

/// Takes `output_config`, which has the effort, and `thinking`, which can turn it off or limit its
/// tokens. The `display` of the reasoning is ignored as in vLLM: it is always returned.
fn thinking(
    app: &App,
    fields: &mut Fields,
    answer: bool,
) -> Result<(Thinking, Option<usize>), ApiError> {
    let mut thinking = fields.thinking(app)?;
    let mut output = fields.take_object("output_config")?;
    if let Some(effort) = output.take::<String>("effort")? {
        // Which of them the model has is for the template to say.
        if !["low", "medium", "high", "xhigh", "max"].contains(&effort.as_str()) {
            let message = "Input should be 'low', 'medium', 'high', 'xhigh' or 'max'";
            return Err(output.wrong("effort", "literal_error", message));
        }
        thinking.effort = Some(effort);
    }
    if output.take::<Value>("format")?.is_some() && answer {
        let message = "`output_config.format` is not supported";
        return Err(ApiError::bad_request(message).at("output_config.format"));
    }
    output.finish(app)?;

    let mut given = fields.take_object("thinking")?;
    let mut limit = None;
    match given.take::<String>("type")?.as_deref() {
        // Only with "enabled" is there a `budget_tokens`. Elsewhere it is ignored, and named in
        // the log, and so it is without the extras.
        Some("enabled") if answer && app.config.extras.is_some() => {
            // vLLM also refuses one that is missing or not below `max_tokens`. Here the first is no
            // limit and the second one that is never reached.
            if let Some(budget) = given.take_int::<i64>("budget_tokens")? {
                if budget < LEAST_BUDGET {
                    let message =
                        format!("Input should be greater than or equal to {LEAST_BUDGET}");
                    return Err(given.wrong("budget_tokens", "greater_than_equal", &message));
                }
                limit = Some(usize::try_from(budget).unwrap_or(usize::MAX));
            }
        }
        None | Some("adaptive" | "enabled") => {}
        Some("disabled" | "between_tools") => thinking.effort = Some("off".into()),
        Some(_) => {
            let message = "Input should be 'enabled', 'disabled', 'adaptive' or 'between_tools'";
            return Err(given.wrong("type", "literal_error", message));
        }
    }
    given.take::<String>("display")?;
    given.finish(app)?;
    Ok((thinking, limit))
}

fn read(app: &App, body: &[u8]) -> Result<Call, ApiError> {
    let mut fields = Fields::parse(body)?;
    let mut talk = Talk::take(app, &mut fields, true)?;
    let max_tokens: i64 = fields.require_int("max_tokens")?;
    let max_tokens = match usize::try_from(max_tokens) {
        Ok(n) if n > 0 => n,
        _ => {
            let message = "Value error, max_tokens must be positive";
            return Err(fields.wrong("max_tokens", "value_error", message));
        }
    };
    let stream = fields.take("stream")?.unwrap_or(false);
    let mut settings = fields.settings()?;
    if let Some(stop) = fields.take::<Vec<String>>("stop_sequences")? {
        fields.few_stops("stop_sequences", &stop)?;
        settings.stop = stop;
    }
    fields.model(app)?;
    fields.finish(app)?;
    let prompt = talk.prompt(app)?;
    let Talk {
        mut tools,
        choice,
        parallel,
        limit,
        ..
    } = talk;
    let extras = Extras {
        thinking: limit,
        ..Extras::default()
    };
    let max_calls = choice.most_calls(&tools, parallel);
    let request = Request::new(app, prompt, Some(("max_tokens", max_tokens)), settings)?;
    let mut request = request.with(app, extras)?;
    // Last, as in chat.
    request.form = Form::of_answer(app, None, &choice, &mut tools, parallel, request.max_tokens)?;
    Ok(Call {
        request,
        tools,
        max_calls,
        stream,
    })
}

fn tool_id() -> String {
    format!("chatcmpl-tool-{:016x}", crate::random())
}

/// Anthropic signs the reasoning, and clients expect something there.
fn signature() -> String {
    format!("{:016x}{:016x}", crate::random(), crate::random())
}

/// `input_tokens` are only those that were not cached.
fn usage(prompt: usize, cached: usize, output: usize) -> Value {
    json!({"input_tokens": prompt.saturating_sub(cached), "output_tokens": output,
           "cache_creation_input_tokens": 0, "cache_read_input_tokens": cached})
}

/// Why the answer ended, and the stop string that did it.
fn stop_reason<'a>(reply: &Reply, end: &'a End) -> (&'static str, Option<&'a str>) {
    match (reply.reason(end), end.stop.as_deref()) {
        (Reason::Length, _) => ("max_tokens", None),
        // As in vLLM, also if a stop string ended the text after the calls.
        (Reason::ToolCalls, _) => ("tool_use", None),
        (Reason::Stop, Some(stop)) => ("stop_sequence", Some(stop)),
        (Reason::Stop, None) => ("end_turn", None),
    }
}

fn event(value: &Value) -> String {
    let name = value["type"].as_str().unwrap_or_default();
    format!("event: {name}\ndata: {value}\n\n")
}

struct Stream {
    id: String,
    model: String,
    reply: Reply,
    prompt: usize,
    ping: Duration,
    begun: bool,
    ended: bool,
    /// The type of the block that is open, and its number or that of the next one.
    block: Option<&'static str>,
    index: usize,
    /// The call being written: its name and the text of its input. A client must not see it
    /// before it is whole: some mend JSON that was cut short, and would run half a command.
    call: Option<(String, String)>,
}

impl Stream {
    async fn next(&mut self) -> Option<String> {
        let silent = Instant::now() + self.ping;
        while !self.ended {
            let text = match timeout_at(silent, self.step()).await {
                Err(_) => event(&json!({"type": "ping"})),
                Ok(Ok(text)) => text,
                // The open block stays open: a closed one would look whole.
                Ok(Err(error)) => {
                    self.ended = true;
                    event(&failure(&error))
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
        if !self.begun {
            self.reply.started().await?;
            self.begun = true;
            return Ok(event(&json!({"type": "message_start", "message": {
                "id": self.id, "type": "message", "role": "assistant", "content": [],
                "model": self.model, "stop_reason": null, "stop_sequence": null,
                "usage": usage(self.prompt, self.reply.cached, 0)}})));
        }
        let (parts, end) = self.reply.next().await?;
        // At once, so that no call after the broken one is sent.
        self.reply.check()?;
        Ok(self.events(parts, end))
    }

    fn events(&mut self, parts: Vec<Part>, end: Option<End>) -> String {
        let mut out = String::new();
        for part in parts {
            self.part(part, &mut out);
        }
        if let Some(end) = end {
            self.ended = true;
            if self.index == 0 && self.block.is_none() {
                // As in a whole answer: some clients count on a first block.
                self.open("text", json!({"type": "text", "text": ""}), &mut out);
            }
            self.close(&mut out);
            let (reason, sequence) = stop_reason(&self.reply, &end);
            out += &event(&json!({"type": "message_delta",
                "delta": {"stop_reason": reason, "stop_sequence": sequence},
                "usage": usage(self.prompt, self.reply.cached, end.completion_tokens)}));
            out += &event(&json!({"type": "message_stop"}));
        }
        out
    }

    fn part(&mut self, part: Part, out: &mut String) {
        let delta = match part {
            Part::Reasoning(text) => {
                if self.block != Some("thinking") {
                    self.open("thinking", json!({"type": "thinking", "thinking": ""}), out);
                }
                json!({"type": "thinking_delta", "thinking": text})
            }
            Part::Content(text) => {
                if self.block != Some("text") {
                    self.open("text", json!({"type": "text", "text": ""}), out);
                }
                json!({"type": "text_delta", "text": text})
            }
            Part::ToolStart { name, .. } => {
                self.call = Some((name, String::new()));
                return;
            }
            Part::ToolArgs { text, .. } => {
                if let Some((_, input)) = &mut self.call {
                    *input += &text;
                }
                return;
            }
            Part::ToolEnd { .. } => {
                let Some((name, input)) = self.call.take() else {
                    return;
                };
                let block = json!({"type": "tool_use", "id": tool_id(), "name": name,
                                   "input": {}});
                self.open("tool_use", block, out);
                self.delta(
                    json!({"type": "input_json_delta", "partial_json": input}),
                    out,
                );
                self.close(out);
                return;
            }
        };
        self.delta(delta, out);
    }

    fn open(&mut self, kind: &'static str, block: Value, out: &mut String) {
        self.close(out);
        self.block = Some(kind);
        *out += &event(
            &json!({"type": "content_block_start", "content_block": block,
                               "index": self.index}),
        );
    }

    fn delta(&self, delta: Value, out: &mut String) {
        *out += &event(&json!({"type": "content_block_delta", "delta": delta,
                               "index": self.index}));
    }

    fn close(&mut self, out: &mut String) {
        let Some(kind) = self.block.take() else {
            return;
        };
        if kind == "thinking" {
            let signature = signature();
            self.delta(
                json!({"type": "signature_delta", "signature": signature}),
                out,
            );
        }
        *out += &event(&json!({"type": "content_block_stop", "index": self.index}));
        self.index += 1;
    }
}
