//! From the items of `input` to the messages of the chat template, as
//! `_construct_message_from_response_item` in `entrypoints/openai/responses/utils.py` of vLLM puts
//! them together.
//!
//! Follows code of vLLM, Apache-2.0: see `THIRD_PARTY_NOTICES.md`.
use super::tools;
use crate::error::ApiError;
use serde_json::{Map, Value, json};

type Item = Map<String, Value>;

pub fn messages(input: Value, instructions: Option<&str>) -> Result<Vec<Value>, ApiError> {
    let mut out = Vec::new();
    if let Some(text) = instructions.filter(|text| !text.is_empty()) {
        out.push(json!({"role": "system", "content": text}));
    }
    let items = match input {
        Value::String(text) => {
            out.push(json!({"role": "user", "content": text}));
            return Ok(out);
        }
        Value::Array(items) => items,
        _ => {
            let message = "Input should be a valid string or a list of items";
            return Err(ApiError::field("body.input", "list_type", message));
        }
    };
    if items.is_empty() {
        let message = "input must be a non-empty string or list.";
        return Err(ApiError::bad_request(message).at("input"));
    }
    let count = items.len();
    for (i, value) in items.into_iter().enumerate() {
        let at = format!("input.{i}");
        let Value::Object(item) = value else {
            let at = format!("body.{at}");
            let message = "Input should be a valid dictionary";
            return Err(ApiError::field(&at, "dict_type", message));
        };
        add(item, &at, i + 1 == count, &mut out)?;
    }
    Ok(out)
}

fn add(mut item: Item, at: &str, last: bool, out: &mut Vec<Value>) -> Result<(), ApiError> {
    let kind = match item.remove("type") {
        // The short form of a message.
        None | Some(Value::Null) => "message".into(),
        Some(Value::String(kind)) => kind,
        Some(_) => return Err(not_text(at, "type")),
    };
    match kind.as_str() {
        "message" => message(item, at, last, out),
        "reasoning" => {
            finished(&item, at, last)?;
            if let Some(text) = reasoning(&mut item, at)? {
                assistant(out, Some("reasoning"))["reasoning"] = json!(text);
            }
            Ok(())
        }
        "function_call" => {
            let name = text(&mut item, "name", at)?;
            let name = match item.remove("namespace") {
                None | Some(Value::Null) => name,
                // An empty one is none, as in vLLM.
                Some(Value::String(namespace)) if namespace.is_empty() => name,
                Some(Value::String(namespace)) => tools::flat(&namespace, &name),
                Some(_) => return Err(not_text(at, "namespace")),
            };
            let call = json!({"id": text(&mut item, "call_id", at)?, "type": "function",
                "function": {"name": name, "arguments": text(&mut item, "arguments", at)?}});
            let message = assistant(out, None);
            match message["tool_calls"].as_array_mut() {
                Some(calls) => calls.push(call),
                None => message["tool_calls"] = json!([call]),
            }
            Ok(())
        }
        "function_call_output" => {
            // Without the ID it answers no call. Codex puts goals, approved plans and other context
            // into the history so (`FunctionCallOutput` in protocol/src/models.rs, rust-v0.180.0), and
            // the template renders the turn of a tool all the same.
            let id = match item.remove("call_id") {
                None | Some(Value::Null) => Value::Null,
                Some(Value::String(id)) => json!(id),
                Some(_) => return Err(not_text(at, "call_id")),
            };
            let output = content(item.remove("output"), &format!("{at}.output"))?;
            out.push(json!({"role": "tool", "tool_call_id": id, "content": output}));
            Ok(())
        }
        // What one agent of Codex tells another. As in vLLM it speaks as the user, and what it calls
        // encrypted is plain text where the server is not that of OpenAI. Texts side by side are one
        // there: cut in two, they could make other tokens.
        "agent_message" => {
            let mut parts = item.remove("content");
            for part in parts.iter_mut().filter_map(Value::as_array_mut).flatten() {
                if part["type"] == "encrypted_content" {
                    *part = json!({"type": "input_text", "text": part["encrypted_content"]});
                }
            }
            let mut content = content(parts, &format!("{at}.content"))?;
            if let Some(parts) = content.as_array_mut() {
                parts.dedup_by(|next, last| {
                    let (Some(more), Some(text)) = (next["text"].as_str(), last["text"].as_str())
                    else {
                        return false;
                    };
                    last["text"] = json!(text.to_string() + more);
                    true
                });
            }
            out.push(json!({"role": "user", "content": content}));
            Ok(())
        }
        "item_reference" => {
            let message = format!(
                "{at}: `item_reference` is not supported: this server keeps nothing between \
                 requests, send the item itself"
            );
            Err(ApiError::bad_request(message).at(at))
        }
        other => {
            let message = format!("{at}: items of the type `{other}` are not supported");
            Err(ApiError::bad_request(message).at(at))
        }
    }
}

fn message(mut item: Item, at: &str, last: bool, out: &mut Vec<Value>) -> Result<(), ApiError> {
    let role = text(&mut item, "role", at)?;
    if !["user", "assistant", "system", "developer"].contains(&role.as_str()) {
        let at = format!("body.{at}.role");
        let message = "Input should be 'user', 'assistant', 'system' or 'developer'";
        return Err(ApiError::field(&at, "literal_error", message));
    }
    let content = content(item.remove("content"), &format!("{at}.content"))?;
    if role != "assistant" {
        out.push(json!({"role": role, "content": content}));
        return Ok(());
    }
    finished(&item, at, last)?;
    let content = match content {
        Value::Array(parts) => {
            let mut all = String::new();
            for part in &parts {
                match part["text"].as_str() {
                    Some(text) => all += text,
                    None => return Err(part_unsupported("input_image", at)),
                }
            }
            json!(all)
        }
        text => text,
    };
    assistant(out, Some("content"))["content"] = content;
    Ok(())
}

/// Refuses a last item that the model has not finished. vLLM goes on writing it, message or
/// reasoning (`should_continue_final_message`). As `continue_final_message` in chat, that is not
/// built, and closing the item would make the model take half a thought for a whole one.
fn finished(item: &Item, at: &str, last: bool) -> Result<(), ApiError> {
    let status = item.get("status").and_then(Value::as_str);
    if last && matches!(status, Some("in_progress" | "incomplete")) {
        let message = format!("{at}: going on with an unfinished item is not supported");
        return Err(ApiError::bad_request(message).at(at));
    }
    Ok(())
}

/// The message of the model that an item belongs to: the last one, unless that is none of the
/// model or already has `field`. The items of one answer so become one message again.
fn assistant<'a>(out: &'a mut Vec<Value>, field: Option<&str>) -> &'a mut Value {
    let fits = out.last().is_some_and(|message| {
        message["role"] == "assistant" && field.is_none_or(|field| message.get(field).is_none())
    });
    if !fits {
        out.push(json!({"role": "assistant"}));
    }
    let last = out.len() - 1;
    &mut out[last]
}

/// The reasoning that an item gives back: its text, or else its summary. None when it holds
/// nothing. One that is there only encrypted cannot be read, and is refused as in vLLM.
fn reasoning(item: &mut Item, at: &str) -> Result<Option<String>, ApiError> {
    let content = joined(item.remove("content"), "", &format!("{at}.content"))?;
    let summary = joined(item.remove("summary"), "\n\n", &format!("{at}.summary"))?;
    let sealed = match item.remove("encrypted_content") {
        None | Some(Value::Null) => false,
        Some(Value::String(_)) => true,
        Some(_) => return Err(not_text(at, "encrypted_content")),
    };
    if content.is_none() && sealed {
        let at = format!("{at}.encrypted_content");
        let message = format!("{at}: this server cannot read encrypted reasoning");
        return Err(ApiError::bad_request(message).at(&at));
    }
    Ok(content.or(summary).filter(|text| !text.is_empty()))
}

/// The texts of a list of parts. None for no list or an empty one.
fn joined(parts: Option<Value>, between: &str, at: &str) -> Result<Option<String>, ApiError> {
    let parts = match parts {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::Array(parts)) => parts,
        Some(_) => return Err(not_parts(at)),
    };
    let text = |(i, part): (usize, &Value)| {
        let text = part["text"].as_str().map(str::to_owned);
        text.ok_or_else(|| not_text(&format!("{at}.{i}"), "text"))
    };
    let texts: Vec<_> = parts
        .iter()
        .enumerate()
        .map(text)
        .collect::<Result<_, _>>()?;
    Ok((!texts.is_empty()).then(|| texts.join(between)))
}

/// The content of a message or of the result of a tool, with its parts in the form of chat.
fn content(content: Option<Value>, at: &str) -> Result<Value, ApiError> {
    let parts = match content {
        Some(Value::String(text)) => return Ok(json!(text)),
        Some(Value::Array(parts)) => parts,
        None | Some(Value::Null) => {
            let at = format!("body.{at}");
            return Err(ApiError::field(&at, "missing", "Field required"));
        }
        Some(_) => return Err(not_parts(at)),
    };
    let mut out = Vec::with_capacity(parts.len());
    for (i, mut part) in parts.into_iter().enumerate() {
        let at = format!("{at}.{i}");
        match part["type"].as_str() {
            Some("input_text" | "output_text") => {
                let Value::String(text) = part["text"].take() else {
                    return Err(not_text(&at, "text"));
                };
                out.push(json!({"type": "text", "text": text}));
            }
            Some("input_image") => {
                let Value::String(url) = part["image_url"].take() else {
                    let message = format!(
                        "{at}: an `input_image` part needs `image_url`, a data URL of the image"
                    );
                    return Err(ApiError::bad_request(message).at(&at));
                };
                let mut image = json!({"url": url});
                if !part["detail"].is_null() {
                    image["detail"] = part["detail"].take();
                }
                out.push(json!({"type": "image_url", "image_url": image}));
            }
            Some(other) => return Err(part_unsupported(other, &at)),
            None => return Err(not_text(&at, "type")),
        }
    }
    Ok(Value::Array(out))
}

fn text(item: &mut Item, name: &str, at: &str) -> Result<String, ApiError> {
    match item.remove(name) {
        Some(Value::String(text)) => Ok(text),
        None | Some(Value::Null) => {
            let at = format!("body.{at}.{name}");
            Err(ApiError::field(&at, "missing", "Field required"))
        }
        Some(_) => Err(not_text(at, name)),
    }
}

fn not_text(at: &str, name: &str) -> ApiError {
    let at = format!("body.{at}.{name}");
    ApiError::field(&at, "string_type", "Input should be a valid string")
}

fn not_parts(at: &str) -> ApiError {
    let message = "Input should be a valid string or a list of parts";
    ApiError::field(&format!("body.{at}"), "list_type", message)
}

fn part_unsupported(kind: &str, at: &str) -> ApiError {
    let message = format!("{at}: parts of the type `{kind}` are not supported here");
    ApiError::bad_request(message).at(at)
}
