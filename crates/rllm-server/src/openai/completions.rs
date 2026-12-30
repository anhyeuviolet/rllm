//! `POST /v1/completions`: continues a text or token IDs, without the chat template.
use super::{
    DONE, FINGERPRINT, Head, KEEP_ALIVE, Streaming, Total, all, event, failure, logprobs::Logprobs,
    or_silent, silent_at,
};
use crate::{
    App, Shared,
    answer::{End, Slice},
    constrain::{self, Form},
    engine_thread::{Generation, Output},
    error::ApiError,
    extras::{self, Extras},
    http,
    parser::Piece,
    request::{Arrival, Body, Fields, Prompt, Request, Timing, blocking},
    several::{Several, Source},
};
use axum::{extract::State, http::StatusCode, response::Response};
use rllm_text::stream::Finish;
use serde_json::{Value, json};
use std::time::{Duration, Instant};

/// As in vLLM and the OpenAI interface.
const MAX_TOKENS: usize = 16;

pub async fn answer(
    State(app): Shared,
    arrival: Arrival,
    Body(body): Body,
) -> Result<Response, ApiError> {
    let reader = app.clone();
    let (requests, streaming) = blocking(move || {
        let begun = Instant::now();
        let (mut request, count, streaming) = read(&reader, &body)?;
        request.arrived(&arrival, begun)?;
        Ok((request.times(count)?, streaming))
    })
    .await?;
    let prompt = requests[0].prompt.tokens.len();
    let top = requests[0].extras.logprobs;
    let start = |request| async {
        Ok(One {
            generation: app.engine.submit(request).await?,
            cached: 0,
            logprobs: top.map(|top| Logprobs::new(app.tokenizer.clone(), top)),
        })
    };
    let answers = all(requests, start).await?;
    let ticket = answers[0].generation.ticket();
    let head = Head::new(&app, "cmpl", ticket, "text_completion");
    if streaming.on {
        let stream = Stream {
            head,
            left: answers.len(),
            answers: Several::new(answers),
            total: Total::default(),
            prompt,
            usage: streaming.usage,
            keep_alive: app.config.keep_alive,
        };
        return Ok(http::events(stream, |mut stream| async move {
            let text = stream.next().await?;
            Some((text, stream))
        }));
    }
    let (mut choices, mut total) = (Vec::new(), Total::default());
    for (index, mut one) in answers.into_iter().enumerate() {
        let (mut text, mut scores) = (String::new(), Vec::new());
        let end = loop {
            let slice = one.pull().await?;
            text += &joined(slice.pieces);
            scores.extend(slice.scores);
            if let Some(end) = slice.end {
                break end;
            }
        };
        let logprobs = one.logprobs.as_mut();
        choices.push(json!({"index": index, "text": text,
            "logprobs": logprobs.map(|logprobs| logprobs.completion(scores)),
            "finish_reason": reason(&end), "stop_reason": end.stop_reason(), "token_ids": null,
            "prompt_logprobs": null, "prompt_token_ids": null, "routed_experts": null,
            "weight_versions": null}));
        total.add(&end, one.cached);
    }
    let mut whole = head.with(json!(choices));
    whole["service_tier"] = Value::Null;
    whole["system_fingerprint"] = json!(FINGERPRINT);
    whole["usage"] = total.usage(prompt);
    whole["usage"]["prompt_tokens_details"] = json!({"cached_tokens": total.cached(),
        "created_cache_tokens": null, "multimodal_tokens": null});
    whole["usage"]["completion_tokens_details"] = Value::Null;
    for name in ["kv_transfer_params", "ec_transfer_params", "metrics"] {
        whole[name] = Value::Null;
    }
    Ok(http::json(StatusCode::OK, &whole))
}

/// The request, how many answers it wants, and how.
fn read(app: &App, body: &[u8]) -> Result<(Request, usize, Streaming), ApiError> {
    let mut fields = Fields::parse(body)?;
    let prompt = fields.require_value("prompt")?;
    let streaming = Streaming::take(&mut fields)?;
    let settings = fields.settings()?;
    fields.few_stops("stop", &settings.stop)?;
    let extras = Extras::text(app, &mut fields)?;
    let count = extras::answers(app, &mut fields, &settings.sampling)?;
    let max_tokens = fields.take_int("max_tokens")?.unwrap_or(MAX_TOKENS);
    // Adds no token here: the model has no start token. Only its type is checked.
    fields.take::<bool>("add_special_tokens")?;
    fields.model(app)?;
    let prompt = match one_prompt(prompt) {
        // A control token in the text counts as one, as in vLLM.
        Some(Value::String(text)) => {
            let started = Instant::now();
            let ids = app.tokenizer.encode(&text, true)?;
            Prompt {
                timing: Timing::template(started),
                ..Prompt::ids(&app.tokenizer, ids)?
            }
        }
        Some(ids) => {
            let ids = serde_json::from_value(ids).map_err(|_| {
                let message = "must be one text or one list of token IDs";
                fields.wrong("prompt", "type_error", message)
            })?;
            Prompt::ids(&app.tokenizer, ids)?
        }
        None => {
            let message = "only one prompt per request is supported";
            return Err(fields.wrong("prompt", "value_error", message));
        }
    };
    let format = constrain::response_format(app, &mut fields)?;
    fields.finish(app)?;
    let request = Request::new(app, prompt, Some(("max_tokens", max_tokens)), settings)?;
    let mut request = request.with(app, extras)?;
    // Last, as in chat.
    request.form = Form::of_format(app, format)?;
    Ok((request, count, streaming))
}

/// A list of one text or one list of IDs is that prompt, as in vLLM. More than one is a batch,
/// which this server does not run: `None`. Anything else is left for the caller to judge.
fn one_prompt(prompt: Value) -> Option<Value> {
    match prompt {
        Value::Array(mut list)
            if !list.is_empty() && list.iter().all(|p| p.is_string() || p.is_array()) =>
        {
            let one = list.len() == 1;
            list.pop().filter(|_| one)
        }
        other => Some(other),
    }
}

fn reason(end: &End) -> &'static str {
    match end.finish {
        Finish::Stop => "stop",
        Finish::Length => "length",
    }
}

/// Control tokens are not part of the text.
fn joined(pieces: Vec<Piece>) -> String {
    let text = pieces.into_iter().filter_map(|piece| match piece {
        Piece::Text(text) => Some(text),
        Piece::Special(_) => None,
    });
    text.collect()
}

/// One answer of a request.
struct One {
    generation: Generation,
    cached: usize,
    logprobs: Option<Logprobs>,
}

impl Source for One {
    type Item = Result<Slice, ApiError>;
    async fn pull(&mut self) -> Self::Item {
        loop {
            match self.generation.next().await? {
                Output::Slice(slice) => return Ok(slice),
                Output::Started { cached } => self.cached = cached,
            }
        }
    }
}

struct Stream {
    head: Head,
    answers: Several<One>,
    /// Answers that have not ended.
    left: usize,
    total: Total,
    prompt: usize,
    usage: bool,
    /// [`crate::Config::keep_alive`].
    keep_alive: Duration,
}

impl Stream {
    async fn next(&mut self) -> Option<String> {
        if self.left == 0 {
            return None;
        }
        let silent = silent_at(self.keep_alive);
        let Some(next) = or_silent(silent, self.answers.next()).await else {
            return Some(KEEP_ALIVE.into());
        };
        let (index, mut one, slice) = next?;
        let Slice {
            pieces,
            end,
            scores,
            ..
        } = match slice {
            Ok(slice) => slice,
            Err(error) => {
                // One that fails ends them all. The others are cancelled here.
                self.left = 0;
                self.answers = Several::new(Vec::new());
                return Some(failure(&error));
            }
        };
        let logprobs = one.logprobs.as_mut();
        // One event per slice, also without text: the speed tests count them.
        let mut chunk = self
            .head
            .with(json!([{"index": index, "text": joined(pieces),
            "logprobs": logprobs.map(|logprobs| logprobs.completion(scores)),
            "finish_reason": end.as_ref().map(reason),
            "stop_reason": end.as_ref().and_then(|end| end.stop.as_ref()),
            "prompt_token_ids": null, "token_ids": null, "weight_versions": null}]));
        chunk["kv_transfer_params"] = Value::Null;
        let mut out = event(&chunk);
        let Some(end) = end else {
            self.answers.put(index, one);
            return Some(out);
        };
        self.left -= 1;
        self.total.add(&end, one.cached);
        if self.left == 0 {
            if self.usage {
                let mut chunk = self.head.with(json!([]));
                chunk["usage"] = self.total.usage(self.prompt);
                chunk["usage"]["prompt_tokens_details"] =
                    json!({"cached_tokens": self.total.cached()});
                chunk["system_fingerprint"] = json!(FINGERPRINT);
                out += &event(&chunk);
            }
            out += DONE;
        }
        Some(out)
    }
}
