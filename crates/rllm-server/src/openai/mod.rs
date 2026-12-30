//! The OpenAI interfaces, with the fields vLLM adds to them.
pub mod chat;
pub mod completions;
pub mod logprobs;
pub mod responses;

use crate::{
    App,
    answer::End,
    error::ApiError,
    request::{Fields, Request},
};
use axum::{Router, routing::post};
use serde_json::{Value, json};
use std::{
    sync::Arc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tokio::time::{Instant, timeout_at};

const FINGERPRINT: &str = concat!("rllm-", env!("CARGO_PKG_VERSION"));
const DONE: &str = "data: [DONE]\n\n";

/// `responses`: whether there is a `/v1/responses` ([`crate::Config::responses`]).
pub fn routes(responses: bool) -> Router<Arc<App>> {
    let routes = Router::new()
        .route("/v1/chat/completions", post(chat::answer))
        .route("/v1/completions", post(completions::answer));
    match responses {
        true => routes.route("/v1/responses", post(responses::answer)),
        false => routes,
    }
}

/// What every chunk and every whole answer of one request starts with.
struct Head {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
}

impl Head {
    fn new(app: &App, prefix: &str, ticket: u64, object: &'static str) -> Self {
        let now = SystemTime::now().duration_since(UNIX_EPOCH);
        Self {
            id: format!("{prefix}-{ticket:016x}"),
            object,
            created: now.unwrap_or_default().as_secs(),
            model: app.config.model.clone(),
        }
    }
    fn with(&self, choices: Value) -> Value {
        json!({"id": self.id, "object": self.object, "created": self.created,
               "model": self.model, "choices": choices})
    }
}

fn event(value: &Value) -> String {
    format!("data: {value}\n\n")
}

/// The last events of a stream that failed.
fn failure(error: &ApiError) -> String {
    event(&error.body()) + DONE
}

/// What a stream says that has nothing to say: a comment, which clients read over, and the blank
/// line that ends every event.
const KEEP_ALIVE: &str = ": keep-alive\n\n";

/// When a stream that says nothing from now on has to say [`KEEP_ALIVE`]. Never, if `after`
/// ([`crate::Config::keep_alive`]) is zero.
fn silent_at(after: Duration) -> Option<Instant> {
    let after = (!after.is_zero()).then_some(after)?;
    Instant::now().checked_add(after)
}

/// Waits for `next`, but not beyond `silent`: then there is none. Only for a `next` that loses
/// nothing when it is dropped.
async fn or_silent<T>(silent: Option<Instant>, next: impl Future<Output = T>) -> Option<T> {
    match silent {
        None => Some(next.await),
        Some(at) => timeout_at(at, next).await.ok(),
    }
}

/// The tokens of all answers of a request. The prompt counts once.
#[derive(Default)]
struct Total {
    completion: usize,
    reasoning: usize,
    /// Tokens of the prompt that were known already, of the answer that knew the fewest: as in
    /// vLLM (`observe_prefill`), and so what reading the prompt cost.
    cached: Option<usize>,
}

impl Total {
    fn add(&mut self, end: &End, cached: usize) {
        self.completion += end.completion_tokens;
        self.reasoning += end.reasoning_tokens;
        self.cached = Some(self.cached.map_or(cached, |least| least.min(cached)));
    }
    fn cached(&self) -> usize {
        self.cached.unwrap_or(0)
    }
    fn usage(&self, prompt: usize) -> Value {
        json!({"prompt_tokens": prompt, "total_tokens": prompt + self.completion,
               "completion_tokens": self.completion})
    }
}

/// Starts all answers of a request. If one of them is refused, the others are dropped, which
/// cancels them.
async fn all<T, F: Future<Output = Result<T, ApiError>>>(
    requests: Vec<Request>,
    start: impl Fn(Request) -> F,
) -> Result<Vec<T>, ApiError> {
    let mut all = Vec::with_capacity(requests.len());
    for request in requests {
        all.push(start(request).await?);
    }
    Ok(all)
}

/// Whether to stream, and whether to end the stream with the usage.
#[derive(Clone, Copy)]
struct Streaming {
    on: bool,
    usage: bool,
}

impl Streaming {
    fn take(fields: &mut Fields) -> Result<Self, ApiError> {
        let on = fields.take("stream")?.unwrap_or(false);
        let options = fields.take::<Value>("stream_options")?;
        // As in vLLM of 2026-12-03: without a stream the options are read and left alone, and so is
        // `continuous_usage_stats`.
        if !on {
            return Ok(Self { on, usage: false });
        }
        let options = options.unwrap_or_default();
        if options["continuous_usage_stats"] == true {
            let message = "`continuous_usage_stats` is not supported";
            return Err(ApiError::bad_request(message).at("stream_options"));
        }
        let usage = options["include_usage"] == true;
        Ok(Self { on, usage })
    }
}
