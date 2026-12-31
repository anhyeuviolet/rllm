//! `POST /v1/responses`, whose main client is the Codex CLI.
//!
//! The server keeps nothing between requests: a client sends the whole conversation each time, the
//! reasoning too, which is given as plain text and never encrypted.
mod events;
mod input;
mod tools;

use super::logprobs::MessageLogprobs;
use crate::{
    App, Shared,
    constrain::{self, Form},
    error::ApiError,
    extras::Extras,
    http,
    reply::Reply,
    request::{Arrival, Body, Fields, Prompt, Request, blocking},
};
use axum::{
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
};
use events::{Stream, Writer};
use serde_json::{Value, json};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

struct Call {
    request: Request,
    /// In the form of `/v1/chat/completions`, for the parser.
    tools: Vec<Value>,
    names: tools::Names,
    max_calls: usize,
    stream: bool,
    /// The answer object as far as the request decides it.
    whole: Value,
}

pub async fn answer(
    state: Shared,
    arrival: Arrival,
    body: Result<Body, ApiError>,
) -> Result<Response, Failure> {
    let State(app) = state;
    let Body(body) = body?;
    let reader = app.clone();
    let mut call = blocking(move || {
        let begun = Instant::now();
        let mut call = read(&reader, &body)?;
        call.request.arrived(&arrival, begun)?;
        Ok(call)
    })
    .await?;
    let prompt = call.request.prompt.tokens.len();
    let logprobs =
        (call.request.extras.logprobs).map(|top| MessageLogprobs::new(app.tokenizer.clone(), top));
    let mut reply = Reply::start(&app, call.request, &call.tools, call.max_calls).await?;
    call.whole["id"] = json!(format!("resp_{:016x}", reply.ticket()));
    let mut writer = Writer::new(call.whole, call.names, prompt, logprobs);
    if call.stream {
        let stream = Stream::new(writer, reply, app.config.ping);
        return Ok(http::events(stream, |mut stream| async move {
            let text = stream.next().await?;
            Some((text, stream))
        }));
    }
    // The same items as in a stream, made by the same code.
    loop {
        let (parts, end) = reply.next().await?;
        reply.check()?;
        writer.parts(parts, std::mem::take(&mut reply.scores), &reply.origin);
        if let Some(end) = end {
            writer.end(&reply, &end);
            return Ok(http::json(StatusCode::OK, writer.whole()));
        }
    }
}

/// What [`answer`] would give the model for this body. For tests.
pub fn prompt(app: &App, body: &[u8]) -> Result<Prompt, ApiError> {
    Ok(read(app, body)?.request.prompt)
}

/// The messages that the chat template gets for `input`. For tests.
pub use input::messages;

/// An error as on the other OpenAI interfaces, but for a prompt that is too long: its `code` is
/// the text that OpenAI gives. Codex knows it only by that, and then drops its oldest turns
/// (`parse_terminal_provider_error` in codex-api/src/error.rs, rust-v0.180.0).
pub struct Failure(ApiError);

impl From<ApiError> for Failure {
    fn from(e: ApiError) -> Self {
        Self(e)
    }
}

impl IntoResponse for Failure {
    fn into_response(self) -> Response {
        let Self(error) = self;
        // The name that `Request::new` gives to a prompt that leaves no room.
        if error.param.as_deref() != Some("input_tokens") {
            return error.into_response();
        }
        let mut body = error.body();
        body["error"]["param"] = json!("input");
        body["error"]["code"] = json!("context_length_exceeded");
        http::json(error.status, &body)
    }
}

/// Fields that need something kept on the server or run by it.
const NOTHING_KEPT: [&str; 3] = ["previous_response_id", "conversation", "prompt"];

/// What `include` may name, as in openai-python v3.76.1 (`ResponseIncludable`).
const INCLUDABLE: [&str; 8] = [
    "code_interpreter_call.outputs",
    "computer_call_output.output.image_url",
    "file_search_call.results",
    "message.input_image.image_url",
    "message.output_text.logprobs",
    "reasoning.encrypted_content",
    "web_search_call.action.sources",
    "web_search_call.results",
];

fn read(app: &App, body: &[u8]) -> Result<Call, ApiError> {
    let mut fields = Fields::parse(body)?;
    let input = fields.require_value("input")?;
    let instructions = fields.take::<String>("instructions")?;
    let tools = tools::take(&mut fields, app)?;
    let choice = fields.take::<Value>("tool_choice")?;
    let parallel = fields.take("parallel_tool_calls")?.unwrap_or(true);
    let stream = fields.take("stream")?.unwrap_or(false);
    // Only `include_obfuscation` and how summaries come, neither of which is made here.
    fields.take::<Value>("stream_options")?;
    let max_tokens = fields.take_int("max_output_tokens")?;
    let metadata = fields.take::<serde_json::Map<String, Value>>("metadata")?;
    let logprobs = include(app, &mut fields)?;

    let mut thinking = fields.thinking(app)?;
    let mut reasoning = fields.take_object("reasoning")?;
    let effort = reasoning.take::<String>("effort")?;
    if let Some(effort) = &effort {
        // Which of them the model has is for the template to say, as in chat.
        const LEVELS: [&str; 7] = ["none", "minimal", "low", "medium", "high", "xhigh", "max"];
        if !LEVELS.contains(&effort.as_str()) {
            let message =
                "Input should be 'none', 'minimal', 'low', 'medium', 'high', 'xhigh' or 'max'";
            return Err(reasoning.wrong("effort", "literal_error", message));
        }
        let effort = if effort == "none" { "off" } else { effort };
        thinking.effort = Some(effort.into());
    }
    // No summaries are made: the reasoning itself is given.
    for name in ["summary", "generate_summary", "context"] {
        reasoning.take::<Value>(name)?;
    }
    reasoning.finish(app)?;

    let mut text = fields.take_object("text")?;
    let format = text.take::<Value>("format")?;
    text.finish(app)?;

    let truncation = fields.take::<String>("truncation")?;
    if !matches!(truncation.as_deref(), None | Some("disabled" | "auto")) {
        let message = "Input should be 'auto' or 'disabled'";
        return Err(fields.wrong("truncation", "literal_error", message));
    }
    let background = fields.take::<bool>("background")?.unwrap_or(false);
    // True is what OpenAI takes for a request that does not say, so it is no error, as in vLLM.
    // The answer says that nothing was stored.
    fields.take::<bool>("store")?;
    let mut kept = None;
    for name in NOTHING_KEPT {
        if fields.take::<Value>(name)?.is_some() {
            kept.get_or_insert(name);
        }
    }
    let settings = fields.settings()?;
    fields.few_stops("stop", &settings.stop)?;
    let extras = Extras::responses(app, &mut fields, logprobs)?;
    fields.model(app)?;
    fields.finish(app)?;

    if let Some(name) = kept {
        let message = format!(
            "`{name}` is not supported: this server keeps nothing between requests, send the \
             whole conversation in `input`"
        );
        return Err(ApiError::bad_request(message).at(name));
    }
    if background {
        let message = "`background` is not supported: this server keeps no answers";
        return Err(ApiError::bad_request(message).at("background"));
    }
    let given = format.clone();
    let format = constrain::text_format(app, format)?;
    let shown = match format {
        Some(_) => given,
        None => Some(json!({"type": "text"})),
    };
    let (choice, given) = tools::choice(choice, &tools, app.config.constrain)?;
    let messages = input::messages(input, instructions.as_deref())?;

    let sampling = &settings.sampling;
    let now = SystemTime::now().duration_since(UNIX_EPOCH);
    let mut whole = json!({"id": null, "object": "response",
        "created_at": now.unwrap_or_default().as_secs(), "status": "in_progress",
        "background": false, "error": null, "incomplete_details": null,
        "instructions": instructions, "max_output_tokens": max_tokens,
        "metadata": metadata.unwrap_or_default(), "model": app.config.model, "output": [],
        "parallel_tool_calls": parallel, "previous_response_id": null,
        "reasoning": {"effort": effort, "summary": null}, "store": false,
        "temperature": decimal(sampling.temperature), "text": {"format": shown},
        "tool_choice": given, "tools": tools.given, "top_p": decimal(sampling.top_p),
        "truncation": "disabled", "usage": null});
    // Only where they were asked for: other answers stay as they were.
    if let Some(top) = extras.logprobs {
        whole["top_logprobs"] = json!(top);
    }
    if let Some(penalty) = &extras.penalty {
        whole["presence_penalty"] = json!(decimal(penalty.presence));
        whole["frequency_penalty"] = json!(decimal(penalty.frequency));
    }
    let max_calls = choice.most_calls(&tools.chat, parallel);
    let images = app.images(true);
    let prompt = Prompt::chat_with(
        &app.tokenizer,
        messages,
        &tools.chat,
        &thinking,
        true,
        images,
    )?;
    let max_tokens = max_tokens.map(|n| ("max_output_tokens", n));
    let mut chat = tools.chat;
    let mut request = Request::new(app, prompt, max_tokens, settings)?.with(app, extras)?;
    // Last, as in chat.
    request.form = Form::of_answer(
        app,
        format,
        &choice,
        &mut chat,
        parallel,
        request.max_tokens,
    )?;
    Ok(Call {
        request,
        tools: chat,
        names: tools.names,
        max_calls,
        stream,
        whole,
    })
}

/// Takes `include`. All it may name but the logprobs is something that this server never has, or
/// that the answer has anyway: Codex always asks for the encrypted reasoning, so as to give it
/// back, and gets the text, which it gives back just so (`should_serialize_reasoning_content` in
/// protocol/src/models.rs, rust-v0.180.0). Returns whether it asks for the logprobs, which
/// without [`crate::Config::extras`] are refused.
fn include(app: &App, fields: &mut Fields) -> Result<bool, ApiError> {
    let include = fields.take::<Vec<String>>("include")?.unwrap_or_default();
    if include.iter().any(|name| !INCLUDABLE.contains(&&**name)) {
        let message = format!("Input should be one of {}", INCLUDABLE.join(", "));
        return Err(fields.wrong("include", "literal_error", &message));
    }
    let logprobs = include
        .iter()
        .any(|name| name == "message.output_text.logprobs");
    if logprobs && app.config.extras.is_none() {
        let message = "`message.output_text.logprobs` is not supported";
        return Err(ApiError::bad_request(message).at("include"));
    }
    Ok(logprobs)
}

/// 0.95 and not 0.949999988079071.
fn decimal(number: f32) -> f64 {
    number.to_string().parse().unwrap_or(number.into())
}
