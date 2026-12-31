//! `POST /v1/chat/completions`.
use super::{
    DONE, FINGERPRINT, Head, KEEP_ALIVE, Streaming, Total, all, event, failure, logprobs::Logprobs,
    or_silent, silent_at,
};
use crate::{
    App, Shared,
    answer::End,
    constrain::{self, Choice, Form},
    error::ApiError,
    extras::{self, Extras},
    http,
    parser::Part,
    reply::{Reason, Reply},
    request::{Arrival, Body, Fields, Prompt, Request, blocking},
    several::Several,
};
use axum::{extract::State, http::StatusCode, response::Response};
use serde_json::{Value, json};
use std::time::{Duration, Instant};

struct Call {
    request: Request,
    /// How many answers.
    count: usize,
    /// For the reader of the calls.
    tools: Vec<Value>,
    max_calls: usize,
    choice: Choice,
    streaming: Streaming,
}

pub async fn answer(
    State(app): Shared,
    arrival: Arrival,
    Body(body): Body,
) -> Result<Response, ApiError> {
    let reader = app.clone();
    let call = blocking(move || {
        let begun = Instant::now();
        let mut call = read(&reader, &body)?;
        call.request.arrived(&arrival, begun)?;
        Ok(call)
    })
    .await?;
    let prompt = call.request.prompt.tokens.len();
    let images = call.request.prompt.image_tokens();
    let named = matches!(call.choice, Choice::Named(_));
    let top = call.request.extras.logprobs;
    let logprobs = || top.map(|top| Logprobs::new(app.tokenizer.clone(), top));
    let start = |request| Reply::start(&app, request, &call.tools, call.max_calls);
    let replies = all(call.request.times(call.count)?, start).await?;
    let ticket = replies[0].ticket();
    let head = |object| Head::new(&app, "chatcmpl", ticket, object);
    if call.streaming.on {
        let stream = Stream {
            head: head("chat.completion.chunk"),
            logprobs: replies.iter().map(|_| logprobs()).collect(),
            left: replies.len(),
            replies: Several::new(replies),
            total: Total::default(),
            named,
            prompt,
            usage: call.streaming.usage,
            images,
            begun: false,
            keep_alive: app.config.keep_alive,
        };
        return Ok(http::events(stream, |mut stream| async move {
            let text = stream.next().await?;
            Some((text, stream))
        }));
    }
    let head = head("chat.completion");
    let (mut choices, mut total) = (Vec::new(), Total::default());
    // One after the other: what the later ones say meanwhile waits for its turn.
    for (index, mut reply) in replies.into_iter().enumerate() {
        let (message, end) = reply.collect().await?;
        let text = |text: String| (!text.is_empty()).then_some(text);
        let mut fields = json!({"role": "assistant", "content": text(message.content),
            "refusal": null, "audio": null, "function_call": null});
        if call.choice.forces() && fields["content"].is_null() {
            // As vLLM (`_forces_tool_calls`).
            fields["content"] = json!("");
        }
        if !message.calls.is_empty() {
            let calls = message.calls.iter().map(|(name, arguments)| {
                json!({"id": tool_id(), "type": "function",
                       "function": {"name": name, "arguments": arguments}})
            });
            fields["tool_calls"] = calls.collect();
        }
        fields["reasoning"] = json!(text(message.reasoning));
        let scores = std::mem::take(&mut reply.scores);
        choices.push(json!({"index": index, "message": fields,
            "logprobs": logprobs().map(|mut logprobs| logprobs.chat(scores)),
            "finish_reason": reason(&reply, &end, named), "stop_reason": end.stop,
            "token_ids": null, "routed_experts": null, "weight_versions": null}));
        total.add(&end, reply.cached);
    }
    let mut whole = head.with(json!(choices));
    whole["service_tier"] = Value::Null;
    whole["system_fingerprint"] = json!(FINGERPRINT);
    whole["usage"] = details(prompt, &total);
    // As vLLM: the tokens of the images, without their two marks; null without images.
    whole["usage"]["prompt_tokens_details"]["multimodal_tokens"] = match images {
        0 => Value::Null,
        n => json!({"image": n}),
    };
    for name in [
        "prompt_logprobs",
        "prompt_token_ids",
        "prompt_text",
        "kv_transfer_params",
        "ec_transfer_params",
        "metrics",
    ] {
        whole[name] = Value::Null;
    }
    Ok(http::json(StatusCode::OK, &whole))
}

fn read(app: &App, body: &[u8]) -> Result<Call, ApiError> {
    let mut fields = Fields::parse(body)?;
    let messages: Vec<Value> = fields.require("messages")?;
    let streaming = Streaming::take(&mut fields)?;
    let thinking = fields.thinking(app)?;
    let settings = fields.settings()?;
    fields.few_stops("stop", &settings.stop)?;
    let extras = Extras::chat(app, &mut fields)?;
    let count = extras::answers(app, &mut fields, &settings.sampling)?;
    let old = fields.take_int("max_tokens")?.map(|n| ("max_tokens", n));
    let new = fields.take_int("max_completion_tokens")?;
    let max_tokens = new.map(|n| ("max_completion_tokens", n)).or(old);
    let tools: Vec<Value> = fields.take("tools")?.unwrap_or_default();
    let choice = fields.take::<Value>("tool_choice")?;
    let parallel = fields.take("parallel_tool_calls")?.unwrap_or(true);
    let format = constrain::response_format(app, &mut fields)?;
    fields.model(app)?;
    fields.finish(app)?;
    if messages.is_empty() {
        let message = "messages must be a non-empty list.";
        return Err(ApiError::bad_request(message).at("messages"));
    }
    let choice = Choice::openai(choice, app.config.constrain)?;
    let images = app.images(true);
    let prompt = Prompt::chat_with(&app.tokenizer, messages, &tools, &thinking, true, images)?;
    let max_calls = choice.most_calls(&tools, parallel);
    let mut tools = tools;
    let mut request = Request::new(app, prompt, max_tokens, settings)?.with(app, extras)?;
    // Last, since it may wait: only a request that fits the context does.
    request.form = Form::of_answer(
        app,
        format,
        &choice,
        &mut tools,
        parallel,
        request.max_tokens,
    )?;
    Ok(Call {
        request,
        count,
        tools,
        max_calls,
        choice,
        streaming,
    })
}

fn tool_id() -> String {
    format!("chatcmpl-tool-{:016x}", crate::random())
}

/// `named`: `tool_choice` names the one tool to call. Then OpenAI says `stop`, and so does vLLM.
fn reason(reply: &Reply, end: &End, named: bool) -> &'static str {
    match reply.reason(end) {
        Reason::Length => "length",
        Reason::ToolCalls if !named => "tool_calls",
        Reason::Stop | Reason::ToolCalls => "stop",
    }
}

fn details(prompt: usize, total: &Total) -> Value {
    let mut usage = total.usage(prompt);
    usage["prompt_tokens_details"] =
        json!({"cached_tokens": total.cached(), "created_cache_tokens": 0});
    usage["completion_tokens_details"] = json!({"reasoning_tokens": total.reasoning});
    usage
}

struct Stream {
    head: Head,
    replies: Several<Reply>,
    /// Of each answer, for a request that asks for them.
    logprobs: Vec<Option<Logprobs>>,
    /// Answers that have not ended.
    left: usize,
    total: Total,
    named: bool,
    prompt: usize,
    usage: bool,
    /// Tokens of its images, for `multimodal_tokens`.
    images: usize,
    begun: bool,
    /// [`crate::Config::keep_alive`].
    keep_alive: Duration,
}

impl Stream {
    async fn next(&mut self) -> Option<String> {
        let silent = silent_at(self.keep_alive);
        while self.left > 0 {
            let Some(next) = or_silent(silent, self.replies.next()).await else {
                return Some(KEEP_ALIVE.into());
            };
            let (index, mut reply, item) = next?;
            let text = match item {
                Ok((parts, end)) => {
                    let ended = end.is_some();
                    let text = self.events(index, &mut reply, parts, end);
                    if !ended {
                        self.replies.put(index, reply);
                    }
                    text
                }
                Err(error) => {
                    // One that fails ends them all, as in vLLM. The others are cancelled here.
                    self.left = 0;
                    self.replies = Several::new(Vec::new());
                    failure(&error)
                }
            };
            if !text.is_empty() {
                return Some(text);
            }
        }
        None
    }

    fn events(
        &mut self,
        index: usize,
        reply: &mut Reply,
        parts: Vec<Part>,
        end: Option<End>,
    ) -> String {
        let mut out = String::new();
        if !self.begun {
            self.begun = true;
            for index in 0..self.logprobs.len() {
                let mut chunk = self.head.with(json!([{"index": index,
                    "delta": {"role": "assistant", "content": ""}, "logprobs": null,
                    "finish_reason": null}]));
                chunk["prompt_token_ids"] = Value::Null;
                chunk["prompt_text"] = Value::Null;
                out += &event(&chunk);
            }
        }
        let scores = std::mem::take(&mut reply.scores);
        // They come with the tokens, also with those that say nothing yet, and once.
        let mut logprobs = self.logprobs[index]
            .as_mut()
            .filter(|_| !scores.is_empty())
            .map(|logprobs| logprobs.chat(scores));
        let mut deltas: Vec<Value> = parts.into_iter().filter_map(delta).collect();
        if (end.is_some() || logprobs.is_some()) && deltas.is_empty() {
            deltas.push(json!({}));
        }
        let count = deltas.len();
        for (i, delta) in deltas.into_iter().enumerate() {
            let mut choice = json!({"index": index, "delta": delta, "logprobs": logprobs.take(),
                "finish_reason": null});
            let last = end.as_ref().filter(|_| i + 1 == count);
            if let Some(end) = last {
                choice["finish_reason"] = json!(reason(reply, end, self.named));
                choice["stop_reason"] = json!(end.stop);
            }
            choice["token_ids"] = Value::Null;
            if last.is_some() {
                choice["weight_versions"] = Value::Null;
            }
            let mut chunk = self.head.with(json!([choice]));
            if last.is_some() && !self.usage {
                chunk["system_fingerprint"] = json!(FINGERPRINT);
            }
            chunk["kv_transfer_params"] = Value::Null;
            out += &event(&chunk);
        }
        if let Some(end) = end {
            self.left -= 1;
            self.total.add(&end, reply.cached);
            if self.left > 0 {
                return out;
            }
            if self.usage {
                let mut chunk = self.head.with(json!([]));
                chunk["usage"] = details(self.prompt, &self.total);
                // As the whole answer. Only with images: no stream of vLLM with one was recorded,
                // and those without stay as they were.
                if self.images > 0 {
                    let tokens = json!({"image": self.images});
                    chunk["usage"]["prompt_tokens_details"]["multimodal_tokens"] = tokens;
                }
                chunk["system_fingerprint"] = json!(FINGERPRINT);
                out += &event(&chunk);
            }
            out += DONE;
        }
        out
    }
}

fn delta(part: Part) -> Option<Value> {
    Some(match part {
        Part::Reasoning(text) => json!({"reasoning": text}),
        Part::Content(text) => json!({"content": text}),
        Part::ToolStart { index, name } => json!({"tool_calls": [{"id": tool_id(),
            "type": "function", "index": index, "function": {"name": name}}]}),
        Part::ToolArgs { index, text } => {
            json!({"tool_calls": [{"index": index, "function": {"arguments": text}}]})
        }
        Part::ToolEnd { .. } => return None,
    })
}
