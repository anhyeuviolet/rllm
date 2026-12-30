//! Errors in the form vLLM gives them, on every interface.
use crate::{http, policy};
use axum::{
    extract::rejection::BytesRejection,
    http::{HeaderValue, StatusCode, header},
    response::{IntoResponse, Response},
};
use rllm_runtime::engine::Rejected;
use serde_json::{Value, json};

#[derive(Debug, Clone, PartialEq)]
pub struct ApiError {
    pub status: StatusCode,
    pub kind: &'static str,
    pub message: String,
    pub param: Option<String>,
}

impl ApiError {
    /// The kind of an error in the form of a request, found before anything else is looked at.
    pub const SCHEMA: &str = "Bad Request";

    fn new(status: StatusCode, kind: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            kind,
            message: message.into(),
            param: None,
        }
    }
    pub fn bad_request(message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, "BadRequestError", message)
    }
    /// A field with the wrong form, as the schema check of vLLM reports it.
    pub fn field(at: &str, kind: &str, message: &str) -> Self {
        // As Python writes a string.
        let quote = if message.contains('\'') { '"' } else { '\'' };
        let message = format!(
            "1 validation error:\n  {{'type': '{kind}', 'loc': '{at}', 'msg': {quote}{message}{quote}}}"
        );
        Self::new(StatusCode::BAD_REQUEST, Self::SCHEMA, message).at(at)
    }
    /// A body that does not say it is JSON. vLLM checks this before the schema.
    pub fn media_type() -> Self {
        let message = "1 validation error:\n  Unsupported Media Type: Only 'application/json' is \
                       allowed";
        Self::new(StatusCode::BAD_REQUEST, Self::SCHEMA, message)
    }
    pub fn not_found(message: impl Into<String>) -> Self {
        Self::new(StatusCode::NOT_FOUND, "NotFoundError", message)
    }
    pub fn internal(message: impl Into<String>) -> Self {
        let status = StatusCode::INTERNAL_SERVER_ERROR;
        Self::new(status, "InternalServerError", message)
    }
    pub fn not_implemented(message: impl Into<String>) -> Self {
        Self::new(StatusCode::NOT_IMPLEMENTED, "NotImplementedError", message)
    }
    pub fn unavailable(message: impl Into<String>) -> Self {
        let status = StatusCode::SERVICE_UNAVAILABLE;
        Self::new(status, "ServiceUnavailableError", message)
    }
    /// Too many wait already. Says when to ask again, as the queue of the engine does.
    pub fn busy(message: impl Into<String>) -> Self {
        let status = StatusCode::TOO_MANY_REQUESTS;
        Self::new(status, "RateLimitError", message)
    }
    pub fn timeout() -> Self {
        let message = "the request took longer than this server allows";
        Self::new(StatusCode::GATEWAY_TIMEOUT, "TimeoutError", message)
    }
    /// A status that says everything.
    pub fn status(status: StatusCode) -> Self {
        let reason = status.canonical_reason().unwrap_or("Error");
        Self::new(status, reason, reason)
    }
    pub fn at(mut self, param: &str) -> Self {
        self.param = Some(param.into());
        self
    }
    pub fn body(&self) -> Value {
        json!({"error": {
            "message": self.message, "type": self.kind, "param": self.param,
            "code": self.status.as_u16(),
        }})
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let mut response = http::json(self.status, &self.body());
        if self.status == StatusCode::TOO_MANY_REQUESTS {
            let wait = HeaderValue::from(policy::RETRY_AFTER_SECONDS);
            response.headers_mut().insert(header::RETRY_AFTER, wait);
        }
        response
    }
}

impl From<BytesRejection> for ApiError {
    fn from(e: BytesRejection) -> Self {
        Self {
            message: e.body_text(),
            ..Self::status(e.status())
        }
    }
}

impl From<rllm_text::Error> for ApiError {
    fn from(e: rllm_text::Error) -> Self {
        Self::bad_request(e.0)
    }
}

impl From<Rejected> for ApiError {
    fn from(e: Rejected) -> Self {
        match e {
            Rejected::Invalid(why) => Self::bad_request(why),
            Rejected::TooLong => Self::bad_request(
                "the prompt and max_tokens together need more memory than this server has",
            ),
            Rejected::QueueFull => Self::new(
                StatusCode::TOO_MANY_REQUESTS,
                "RateLimitError",
                "too many requests are waiting, try again later",
            ),
        }
    }
}
