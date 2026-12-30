//! `rllm-server`: the HTTP interfaces of the vLLM service that rllm replaces.
//!
//! One thread owns the model and the engine ([`engine_thread`]). A request goes through
//! [`request`] (fields, prompt, limits), then [`engine_thread::EngineHandle::submit`], and its
//! answer comes back as a [`engine_thread::Generation`] of text and control tokens, or as a
//! [`reply::Reply`] split into reasoning, content and tool calls. Each interface only writes
//! that down in its own form and adds its routes to [`router`].

pub mod answer;
pub mod anthropic;
pub mod auth;
pub mod build_info;
pub mod constrain;
pub mod drafts;
pub mod engine_thread;
pub mod error;
pub mod exit;
pub mod extras;
pub mod front;
pub mod http;
pub mod metrics;
pub mod misc;
pub mod openai;
pub mod parser;
pub mod policy;
pub mod quiet;
pub mod reply;
pub mod request;
pub mod scripted;
pub mod self_check;
pub mod served;
pub mod several;
pub mod vision;

use axum::{
    Router,
    extract::{DefaultBodyLimit, State},
    http::{StatusCode, header},
    middleware,
    response::IntoResponse,
    routing::get,
    serve::ListenerExt,
};
use engine_thread::EngineHandle;
use error::ApiError;
use metrics::Metrics;
use rllm_text::tokenizer::Tokenizer;
use std::{
    hash::{BuildHasher, RandomState},
    sync::Arc,
    time::Duration,
};
use tokio::net::TcpListener;

pub struct Config {
    /// The name clients ask for.
    pub model: String,
    /// The most tokens of one request, prompt and answer together.
    pub context: usize,
    /// The most tokens of an answer whose request does not say. None is all the context leaves,
    /// as in vLLM, and the request then holds that much KV until it ends.
    pub max_tokens: Option<usize>,
    /// Without a key every request is let in.
    pub key: Option<String>,
    /// [`policy::PING`], but for tests.
    pub ping: Duration,
    /// After so long without an event, a stream of `/v1/chat/completions` or `/v1/completions` says
    /// a comment ([`policy::keep_alive`]). Zero: it stays silent. The other two interfaces have
    /// [`Config::ping`].
    pub keep_alive: Duration,
    /// Whether `/v1/responses` is there. Without (`--no-responses`) it is a 404, as before it was
    /// built.
    pub responses: bool,
    /// Whether `response_format` and a `tool_choice` that asks for a call are taken
    /// ([`constrain`]). Else they are refused, as before there were any.
    pub constrain: bool,
    /// Whether `logprobs`, penalties, several answers and a limit of the reasoning are taken
    /// ([`extras`]), and the most answers of one request: as many as the engine runs at once. None
    /// refuses them, and ignores `thinking.budget_tokens`, as before there were any.
    pub extras: Option<usize>,
}

pub struct App {
    pub config: Config,
    pub tokenizer: Arc<Tokenizer>,
    pub engine: EngineHandle,
    pub metrics: Arc<Metrics>,
}

impl App {
    /// How the images of a request are read: refused without an encoder, counted from their
    /// headers where no answer follows, decoded where one does.
    pub fn images(&self, answer: bool) -> vision::source::Use {
        use vision::source::Use;
        match self.engine.vision() {
            None => Use::Refuse,
            Some(_) if !answer => Use::Count,
            Some(_) => Use::Prepare,
        }
    }
}

pub type Shared = State<Arc<App>>;

/// The interfaces. New ones go here, and then they need the key. A test asks every route that
/// the server has.
fn interfaces(config: &Config) -> Router<Arc<App>> {
    Router::new()
        .merge(openai::routes(config.responses))
        .merge(anthropic::routes())
        .merge(misc::routes())
}

/// What scripts read without the key. Nothing else belongs here.
fn open() -> Router<Arc<App>> {
    Router::new()
        .route("/health", get(health))
        .route("/metrics", get(scrape))
}

pub fn router(app: Arc<App>) -> Router {
    interfaces(&app.config)
        .layer(DefaultBodyLimit::max(policy::MAX_BODY))
        .layer(middleware::from_fn_with_state(app.clone(), auth::check))
        .merge(open())
        .fallback(|| async { ApiError::status(StatusCode::NOT_FOUND) })
        .method_not_allowed_fallback(|| async { ApiError::status(StatusCode::METHOD_NOT_ALLOWED) })
        .with_state(app)
}

/// 200 only while the engine takes requests: scripts read it as "ready". Its body says what the
/// second card is doing, as `rllm:front_state` does from the same cell: a server that reads on one
/// card still answers, and says why.
async fn health(State(app): Shared) -> axum::response::Response {
    match app.engine.check() {
        Ok(()) => {
            let front = app.metrics.front.state().name();
            let body = format!("{{\"front\":\"{front}\"}}");
            ([(header::CONTENT_TYPE, "application/json")], body).into_response()
        }
        Err(e) => e.status.into_response(),
    }
}

async fn scrape(State(app): Shared) -> impl IntoResponse {
    let kind = "text/plain; version=0.0.4; charset=utf-8";
    let text = app.metrics.render(&app.config.model);
    ([(header::CONTENT_TYPE, kind)], text)
}

/// Serves until `stop` resolves or the engine ends. Running requests then have `drain` to
/// finish, unless the engine cannot work on them. The engine thread is told to end in any case.
pub async fn serve(
    listener: TcpListener,
    app: Arc<App>,
    stop: impl Future<Output = ()> + Send + 'static,
    drain: Duration,
) -> std::io::Result<()> {
    let engine = app.engine.clone();
    let (stopping, stopped) = tokio::sync::oneshot::channel();
    let until = {
        let engine = engine.clone();
        async move {
            let stop = std::pin::pin!(stop);
            let ended = std::pin::pin!(engine.ended());
            futures_util::future::select(stop, ended).await;
            let _ = stopping.send(());
        }
    };
    // A stream sends many small pieces. None may wait for the acknowledgement of the last one.
    let listener = listener.tap_io(|tcp| {
        let _ = tcp.set_nodelay(true);
    });
    let server = axum::serve(listener, router(app)).with_graceful_shutdown(until);
    let mut server = tokio::spawn(server.into_future());
    let _ = stopped.await;
    let drain = match engine.check() {
        Ok(()) => drain,
        Err(_) => Duration::ZERO,
    };
    let mut done = tokio::time::timeout(drain, &mut server).await;
    engine.shutdown();
    if done.is_err() {
        // The engine has told the clients that remain. One that does not read is left behind.
        done = tokio::time::timeout(Duration::from_secs(2), &mut server).await;
        server.abort();
    }
    match done {
        Ok(Ok(result)) => result,
        // Not its message, which may quote a request.
        Ok(Err(_)) => Err(std::io::Error::other("the HTTP side panicked")),
        Err(_) => Ok(()),
    }
}

/// Differs with every call and every process. Not for secrets.
pub(crate) fn random() -> u64 {
    RandomState::new().hash_one(0)
}
