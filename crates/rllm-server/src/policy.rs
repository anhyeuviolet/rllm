//! What the server does with requests it cannot fully serve.
//!
//! These are choices of this project. All of them are in this file.
use crate::{error::ApiError, metrics::Metrics};
use rllm_runtime::model::DEFAULT_POSITIONS;
use serde_json::{Map, Value};
use std::{sync::atomic::Ordering::Relaxed, time::Duration};

/// Requests that may wait beside the running ones. The next one gets 429.
pub const QUEUE: usize = 64;
/// The first tokens of an answer whose prompt was read between two chunks of another that go ahead
/// of the next chunk ([`rllm_runtime::engine::Engine::set_between_answer_tokens`]).
pub const BETWEEN_ANSWER: usize = 256;
pub const RETRY_AFTER_SECONDS: u32 = 5;
pub const MAX_BODY: usize = 32 << 20;
/// How long the server reads the body of a request without the right key, only to drop it. At
/// most [`MAX_BODY`] bytes of it, and it waits for no more.
pub const REFUSED: Duration = Duration::from_secs(3);
/// Bodies that are parsed at the same time. Measured on a body of 32 MiB: a list of token IDs
/// takes some 75 times its size (2.4 GiB), a text of digits for `/tokenize` 7 times, and the same
/// as the content of a message 12 times. Four of the first would take 9.5 GiB.
pub const READERS: usize = 4;
/// Grammars that are made at the same time, in places of their own. Each takes a second and 100 MiB
/// at most ([`rllm_text::constrain`]), and [`QUEUE`] more may wait.
pub const BUILDERS: usize = 2;
/// A grammar that was refused so soon may be looked at once more, to say what was wrong with it:
/// half of the second that one may take.
pub const BUILD_AGAIN: Duration = Duration::from_millis(500);
/// With work but without a step for so long, the engine counts as stuck. The longest step, one
/// chunk of a prompt, takes well under a second.
pub const STALL: Duration = Duration::from_secs(60);
/// How long a request may wait for the engine to take it or refuse it, which happens between
/// two steps.
pub const ACCEPT: Duration = Duration::from_secs(10);
/// A stream of `/v1/messages` says `ping`, and one of `/v1/responses` `response.in_progress`, after so long without an event: in the queue, while the
/// prompt is read, and while the model writes a call, which is only sent once it is whole.
pub const PING: Duration = Duration::from_secs(10);
/// The same for the streams of `/v1/chat/completions` and `/v1/completions`, which have no event for
/// it and say a comment. Only with a context above the default, whose prompts read for more than a
/// minute: else they stay silent, as they always were.
pub const KEEP_ALIVE: Duration = Duration::from_secs(15);
/// What `--keep-alive-secs` gives for a server of this context; `given` is the flag, 0 for never.
pub fn keep_alive(context: usize, given: Option<Duration>) -> Duration {
    given.unwrap_or(match context > DEFAULT_POSITIONS {
        true => KEEP_ALIVE,
        false => Duration::ZERO,
    })
}
/// The most strings of `stop` and of `stop_sequences`, as `VLLM_MAX_STOP_STRINGS` of vLLM has it by
/// default.
pub const MAX_STOPS: usize = 4;
/// The most tokens that `/tokenize` counts for one prompt, as in vLLM: twice the context, and
/// not less than 131072. A longer one would only fill memory, since each token is a number in
/// the answer.
pub fn tokenize_limit(context: usize) -> usize {
    (2 * context).max(131_072)
}
/// Fields that clients are known to send and that change nothing here. The log names an ignored
/// field only if it is one of these: any other name is a text of the client.
const KNOWN: [&str; 32] = [
    "add_special_tokens",
    "betas",
    "budget_tokens",
    "cache_control",
    "cache_salt",
    "client_metadata",
    "container",
    "context_management",
    "display",
    "ec_transfer_params",
    "kv_transfer_params",
    "max_tool_calls",
    "metadata",
    "name",
    "priority",
    "prompt_cache_key",
    "prompt_cache_options",
    "prompt_cache_retention",
    "request_id",
    "return_tokens_as_token_ids",
    "safety_identifier",
    "service_tier",
    "session_id",
    "spaces_between_special_tokens",
    "store",
    "stream_interval",
    "truncation_side",
    "user",
    "verbosity",
    "vllm_xargs",
    "watermarking",
    "web_search_options",
];

/// For a field the server knows but does not support: whether this value asks for nothing.
/// `None` for a field it does not know.
fn harmless(name: &str, value: &Value) -> Option<bool> {
    let number = |x: f64| value.as_f64() == Some(x);
    Some(match name {
        "logprobs"
        | "echo"
        | "use_beam_search"
        | "include_stop_str_in_output"
        | "continue_final_message"
        | "return_token_ids"
        | "return_prompt_text" => *value == false,
        "include_reasoning" | "add_generation_prompt" | "skip_special_tokens" => *value == true,
        "top_logprobs" | "presence_penalty" | "frequency_penalty" => number(0.0),
        "repetition_penalty" | "length_penalty" | "n" | "best_of" => number(1.0),
        "response_format" => value.get("type").is_some_and(|kind| kind == "text"),
        "logit_bias" => value.as_object().is_some_and(Map::is_empty),
        "stop_token_ids" | "bad_words" | "functions" | "documents" => {
            value.as_array().is_some_and(Vec::is_empty)
        }
        // How vLLM would cut or read the images of this request: this server prepares every image
        // as the service does, so only an empty one asks for nothing.
        "mm_processor_kwargs" | "media_io_kwargs" => value.as_object().is_some_and(Map::is_empty),
        "suffix"
        | "prompt_logprobs"
        | "logprob_token_ids"
        | "allowed_token_ids"
        | "structured_outputs"
        | "chat_template"
        | "truncate_prompt_tokens"
        | "thinking_token_budget"
        | "repetition_detection"
        | "function_call" => false,
        _ => return None,
    })
}

/// Judges the fields of a request that nobody read. One that would change the answer is an
/// error. The others are ignored and counted, and the log names those of [`KNOWN`].
pub fn leftover(fields: &Map<String, Value>, metrics: &Metrics) -> Result<(), ApiError> {
    let mut ignored = Vec::new();
    for (name, value) in fields.iter().filter(|(_, value)| !value.is_null()) {
        match harmless(name, value) {
            Some(true) => {}
            Some(false) => {
                let message = format!("`{name}` is not supported with this value");
                return Err(ApiError::bad_request(message).at(name));
            }
            None => ignored.push(name.as_str()),
        }
    }
    if !ignored.is_empty() {
        metrics
            .ignored_fields
            .fetch_add(ignored.len() as u64, Relaxed);
        eprintln!("{}", note(&ignored));
    }
    Ok(())
}

fn note(ignored: &[&str]) -> String {
    let names: Vec<_> = KNOWN.iter().filter(|name| ignored.contains(name)).collect();
    let others = ignored.iter().filter(|name| !KNOWN.contains(name)).count();
    format!(
        "ignored fields: {} in all, known {names:?}, unknown {others}",
        ignored.len()
    )
}

/// Past reasoning is read from `reasoning`. The older name `reasoning_content` counts where that
/// is missing, as in `_normalize_messages_before` of vLLM.
pub fn clean_history(messages: &mut [Value]) {
    for message in messages.iter_mut().filter_map(Value::as_object_mut) {
        let old = message.remove("reasoning_content");
        if let Some(old) = old.filter(|old| !old.is_null())
            && message.get("reasoning").is_none_or(Value::is_null)
        {
            message.insert("reasoning".into(), old);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_request_cannot_fill_the_log() {
        let line = note(&["user", "a secret", "metadata"]);
        let known = r#"known ["metadata", "user"], unknown 1"#;
        assert_eq!(line, format!("ignored fields: 3 in all, {known}"));
        let line = note(&vec!["user"; 500]);
        assert_eq!(
            line,
            r#"ignored fields: 500 in all, known ["user"], unknown 0"#
        );
    }

    #[test]
    fn only_fields_that_change_the_answer_are_refused() {
        let metrics = Metrics::default();
        let judge = |fields: Value| leftover(fields.as_object().unwrap(), &metrics);
        for fine in [
            json!({"logprobs": false, "top_logprobs": 0, "n": 1, "presence_penalty": 0}),
            json!({"logprobs": null, "repetition_penalty": 1.0, "logit_bias": {}}),
            json!({"response_format": {"type": "text"}, "stop_token_ids": []}),
            json!({"mm_processor_kwargs": {}, "media_io_kwargs": null}),
        ] {
            assert_eq!(judge(fine), Ok(()));
        }
        assert_eq!(metrics.ignored_fields.load(Relaxed), 0);
        assert_eq!(
            judge(json!({"user": "a", "metadata": {}, "x": null})),
            Ok(())
        );
        assert_eq!(metrics.ignored_fields.load(Relaxed), 2);
        for (name, value) in [
            ("logprobs", json!(true)),
            ("logprobs", json!(0)),
            ("top_logprobs", json!(2)),
            ("response_format", json!({"type": "json_object"})),
            ("presence_penalty", json!(0.1)),
            ("repetition_penalty", json!(1.1)),
            ("logit_bias", json!({"5": 1})),
            ("n", json!(2)),
            // Not ignored: how the images are cut or read.
            ("mm_processor_kwargs", json!({"max_pixels": 32768})),
            ("media_io_kwargs", json!({"image": {"mode": "L"}})),
            ("mm_processor_kwargs", json!("fast")),
        ] {
            let error = judge(json!({name: value})).unwrap_err();
            assert_eq!(
                (error.status.as_u16(), error.param.as_deref()),
                (400, Some(name))
            );
        }
    }
}
