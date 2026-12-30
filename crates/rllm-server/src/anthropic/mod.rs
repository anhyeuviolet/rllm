//! The Anthropic interface as vLLM has it. Its main client is Claude Code.
mod convert;
mod messages;

pub use messages::prompt;

use crate::{App, error::ApiError};
use axum::{
    Router,
    body::Body,
    response::{IntoResponse, Response},
    routing::post,
};
use serde_json::{Value, json};
use std::sync::Arc;

pub fn routes() -> Router<Arc<App>> {
    Router::new()
        .route("/v1/messages", post(messages::answer))
        .route("/v1/messages/count_tokens", post(messages::count))
}

/// An error in one of two forms, as in vLLM: a request with a wrong form gets the one of the
/// OpenAI interfaces, everything after that the one of Anthropic.
struct Failure(ApiError);

impl From<ApiError> for Failure {
    fn from(e: ApiError) -> Self {
        Self(e)
    }
}

impl IntoResponse for Failure {
    fn into_response(self) -> Response {
        let Self(error) = self;
        let body = (error.kind != ApiError::SCHEMA).then(|| failure(&error).to_string());
        let response = error.into_response();
        match body {
            Some(body) => Response::from_parts(response.into_parts().0, Body::from(body)),
            None => response,
        }
    }
}

/// Also the last event of a stream that failed.
fn failure(error: &ApiError) -> Value {
    let kind = match error.status.as_u16() {
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        413 => "request_too_large",
        429 => "rate_limit_error",
        503 => "overloaded_error",
        500.. => "api_error",
        _ => "invalid_request_error",
    };
    json!({"type": "error", "error": {"type": kind, "message": error.message}})
}
