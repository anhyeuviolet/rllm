//! `GET /v1/models` and `POST /tokenize`. Neither gives the engine any work.
use crate::{
    App, Shared,
    error::ApiError,
    http, policy,
    request::{Body, Fields, Prompt, blocking},
};
use axum::{
    Router,
    extract::State,
    http::StatusCode,
    response::Response,
    routing::{get, post},
};
use serde_json::{Value, json};
use std::{
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};

pub fn routes() -> Router<Arc<App>> {
    Router::new()
        .route("/v1/models", get(models))
        .route("/tokenize", post(tokenize))
}

/// The one model, with the fields vLLM gives. Its `root` is a path there, and here the name.
/// As `/health`, it says 503 while the model loads or the engine is broken: the gate asks
/// here whether the machine is alive.
async fn models(State(app): Shared) -> Result<Response, ApiError> {
    app.engine.check()?;
    let now = SystemTime::now().duration_since(UNIX_EPOCH);
    let created = now.unwrap_or_default().as_secs();
    let name = &app.config.model;
    let permission = json!({"id": format!("modelperm-{:016x}", crate::random()),
        "object": "model_permission", "created": created, "allow_create_engine": false,
        "allow_sampling": true, "allow_logprobs": app.config.extras.is_some(), "allow_search_indices": false,
        "allow_view": true, "allow_fine_tuning": false, "organization": "*", "group": null,
        "is_blocking": false});
    let model = json!({"id": name, "object": "model", "created": created, "owned_by": "vllm",
        "root": name, "parent": null, "max_model_len": app.config.context,
        "permission": [permission]});
    let list = json!({"object": "list", "data": [model]});
    Ok(http::json(StatusCode::OK, &list))
}

/// The tokens of a text, or of the chat that a request would make. A prompt that is longer than
/// the context is counted as well, as in vLLM.
async fn tokenize(State(app): Shared, Body(body): Body) -> Result<Response, ApiError> {
    let reader = app.clone();
    let reply = blocking(move || read(&reader, &body)).await?;
    Ok(http::json(StatusCode::OK, &reply))
}

fn read(app: &App, body: &[u8]) -> Result<Value, ApiError> {
    let mut fields = Fields::parse(body)?;
    fields.model(app)?;
    let strs = fields.take("return_token_strs")?.unwrap_or(false);
    // The model has no start token, so this changes nothing. Only its type is checked.
    fields.take::<bool>("add_special_tokens")?;
    let generation = fields.take("add_generation_prompt")?.unwrap_or(true);
    let text: Option<String> = fields.take("prompt")?;
    let messages: Option<Vec<Value>> = fields.take("messages")?;
    let tools: Vec<Value> = fields.take("tools")?.unwrap_or_default();
    let thinking = fields.thinking(app)?;
    fields.finish(app)?;
    let tokens = match (text, messages) {
        // A control token in the text counts as one, as in vLLM.
        (Some(text), None) => app.tokenizer.encode(&text, true)?,
        (None, Some(messages)) => {
            // Images are counted from their headers, not decoded.
            let images = app.images(false);
            let prompt = Prompt::chat_with(
                &app.tokenizer,
                messages,
                &tools,
                &thinking,
                generation,
                images,
            );
            prompt?.tokens
        }
        (None, None) => {
            let message = "one of `prompt` and `messages` is required";
            return Err(ApiError::field("body", "missing", message));
        }
        (Some(_), Some(_)) => {
            let message = "`prompt` and `messages` cannot both be given";
            return Err(ApiError::field("body", "value_error", message));
        }
    };
    // Before anything is built from them: each token is a number of the answer.
    let limit = policy::tokenize_limit(app.config.context);
    if tokens.len() > limit {
        let message = format!(
            "The prompt has {} tokens, and /tokenize counts no more than {limit}.",
            tokens.len()
        );
        return Err(ApiError::bad_request(message));
    }
    let strs = match strs {
        true => {
            let text = |&id| app.tokenizer.token_bytes(id).map(String::from_utf8_lossy);
            Some(tokens.iter().map(text).collect::<Result<Vec<_>, _>>()?)
        }
        false => None,
    };
    Ok(
        json!({"count": tokens.len(), "max_model_len": app.config.context, "tokens": tokens,
              "token_strs": strs}),
    )
}
