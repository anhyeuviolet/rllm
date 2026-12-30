//! The two kinds of response every interface gives: one JSON value, or a stream of events.
use axum::{
    body::Body,
    http::{StatusCode, header},
    response::{IntoResponse, Response},
};
use futures_util::stream;
use serde_json::Value;
use std::convert::Infallible;

pub fn json(status: StatusCode, value: &Value) -> Response {
    let kind = [(header::CONTENT_TYPE, "application/json")];
    (status, kind, value.to_string()).into_response()
}

/// Sends what `next` returns, one or more whole events each time, until it returns `None`. The
/// state is dropped when the client leaves.
pub fn events<S, F>(state: S, next: impl Fn(S) -> F + Send + 'static) -> Response
where
    S: Send + 'static,
    F: Future<Output = Option<(String, S)>> + Send + 'static,
{
    let pieces = stream::unfold((state, next), |(state, next)| async {
        let (text, state) = next(state).await?;
        Some((Ok::<_, Infallible>(text), (state, next)))
    });
    let kind = [(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")];
    (kind, Body::from_stream(pieces)).into_response()
}
