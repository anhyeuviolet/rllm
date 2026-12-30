//! From the Anthropic form of a conversation to the one of the chat template, as the `_convert`
//! functions in `entrypoints/anthropic/serving.py` of vLLM do it.
//!
//! Follows code of vLLM, Apache-2.0: see `THIRD_PARTY_NOTICES.md`.
use crate::{error::ApiError, request::Fields};
use serde_json::{Map, Value, json};

/// Claude Code puts a block that starts with this before its system text. It differs between
/// conversations, so with it no two of them would share the start of their prompts.
const BILLING: &str = "x-anthropic-billing-header";

/// The kinds of block vLLM knows. Not all of them are supported.
const KINDS: [&str; 9] = [
    "text",
    "image",
    "tool_use",
    "tool_result",
    "tool_reference",
    "thinking",
    "redacted_thinking",
    "tool_addition",
    "tool_removal",
];

/// Takes `system` and `messages`. `images`: whether `image` blocks are taken, as `image_url` parts
/// with a data URL, which is how vLLM's `_convert_image_source_to_url` gives them on. Without, they
/// are refused, as by a server that takes no images.
pub fn messages(fields: &mut Fields, images: bool) -> Result<Vec<Value>, ApiError> {
    let given: Vec<Value> = fields.require("messages")?;
    let mut out = Vec::new();
    let ask = Ask { images };
    match fields.take::<Value>("system")? {
        None => {}
        Some(Value::String(text)) if text.is_empty() => {}
        Some(Value::String(text)) => out.push(json!({"role": "system", "content": text})),
        Some(content) => ask.system(content, "body.system", &mut out)?,
    }
    if given.is_empty() {
        let message = "messages must be a non-empty list.";
        return Err(ApiError::bad_request(message).at("messages"));
    }
    for (i, message) in given.into_iter().enumerate() {
        let at = format!("body.messages.{i}");
        let mut message = object(message, &at)?;
        let role = message.remove("role");
        let content = message.remove("content");
        let at = format!("{at}.content");
        let content = content.ok_or_else(|| ApiError::field(&at, "missing", "Field required"))?;
        match role.as_ref().and_then(Value::as_str) {
            Some("system") => match content {
                Value::String(text) if text.is_empty() || text.starts_with(BILLING) => {}
                Value::String(text) => out.push(json!({"role": "system", "content": text})),
                content => ask.system(content, &at, &mut out)?,
            },
            Some(role @ ("user" | "assistant")) => match content {
                Value::String(text) => out.push(json!({"role": role, "content": text})),
                content => ask.turn(role == "user", content, &at, &mut out)?,
            },
            _ => {
                let at = format!("body.messages.{i}.role");
                let message = "Input should be 'user', 'assistant' or 'system'";
                return Err(ApiError::field(&at, "literal_error", message));
            }
        }
    }
    Ok(out)
}

/// What the request may hold.
struct Ask {
    images: bool,
}

impl Ask {
    /// Adds the blocks of a system text as one message. Its texts are joined, as in vLLM. An image
    /// stays where it is between them: vLLM's `_convert_system_message` drops images from the
    /// system text, but the template renders them in every role.
    fn system(&self, content: Value, at: &str, out: &mut Vec<Value>) -> Result<(), ApiError> {
        let mut all = String::new();
        let mut parts = Vec::new();
        for mut block in blocks(content, at)? {
            match block.kind {
                "text" => {
                    let text = block.text("text")?;
                    if !text.starts_with(BILLING) {
                        all += &text;
                    }
                }
                "image" if self.images => {
                    if let Some(image) = image_part(&mut block) {
                        if !all.is_empty() {
                            parts.push(json!({"type": "text", "text": std::mem::take(&mut all)}));
                        }
                        parts.push(image);
                    }
                }
                _ => return Err(block.unsupported()),
            }
        }
        if parts.is_empty() {
            if !all.is_empty() {
                out.push(json!({"role": "system", "content": all}));
            }
            return Ok(());
        }
        if !all.is_empty() {
            parts.push(json!({"type": "text", "text": all}));
        }
        out.push(json!({"role": "system", "content": parts}));
        Ok(())
    }

    /// Adds the blocks of one message. Tool results become messages of their own, and the text
    /// beside them comes after them.
    fn turn(
        &self,
        user: bool,
        content: Value,
        at: &str,
        out: &mut Vec<Value>,
    ) -> Result<(), ApiError> {
        let mut texts = Vec::new();
        let mut reasoning = String::new();
        let mut calls = Vec::new();
        for mut block in blocks(content, at)? {
            match block.kind {
                "text" => {
                    let text = block.text("text")?;
                    if !text.is_empty() {
                        texts.push(json!({"type": "text", "text": text}));
                    }
                }
                // As vLLM: a block without a source is dropped.
                "image" if self.images => texts.extend(image_part(&mut block)),
                // The signature says nothing here, and Claude Code sends an empty one if it got none.
                "thinking" if !user => reasoning += &block.text("thinking")?,
                // Nobody but Anthropic can read it.
                "redacted_thinking" if !user => {}
                "tool_use" if !user => {
                    let input = match block.fields.remove("input") {
                        None | Some(Value::Null) => Map::new(),
                        Some(input) => object(input, &format!("{}.input", block.at))?,
                    };
                    calls.push(json!({"id": block.text("id")?, "type": "function",
                    "function": {"name": block.text("name")?, "arguments": input}}));
                }
                "tool_result" if user => {
                    let id = block.text("tool_use_id")?;
                    let (text, images) = self.result(block)?;
                    out.push(json!({"role": "tool", "tool_call_id": id, "content": text}));
                    // As `_convert_user_tool_result` of vLLM: the images of a result come in a user
                    // message of their own, right after it.
                    if !images.is_empty() {
                        out.push(json!({"role": "user", "content": images}));
                    }
                }
                _ => return Err(block.unsupported()),
            }
        }
        if user {
            if !texts.is_empty() {
                out.push(json!({"role": "user", "content": texts}));
            }
        } else {
            out.push(
                json!({"role": "assistant", "content": texts, "reasoning": reasoning,
                        "tool_calls": calls}),
            );
        }
        Ok(())
    }

    /// The text of a tool result, and its images. As in vLLM, the model is not told whether it
    /// `is_error`.
    fn result(&self, mut block: Block) -> Result<(String, Vec<Value>), ApiError> {
        let content = match block.fields.remove("content") {
            None | Some(Value::Null) => return Ok((String::new(), Vec::new())),
            Some(Value::String(text)) => return Ok((text, Vec::new())),
            Some(content) => content,
        };
        let mut lines = Vec::new();
        let mut images = Vec::new();
        for mut part in blocks(content, &format!("{}.content", block.at))? {
            match part.kind {
                "text" => lines.push(part.text("text")?),
                // vLLM takes one without a source too, as an empty JPEG, which then fails.
                "image" if self.images => {
                    let source = match part.fields.remove("source") {
                        Some(Value::Object(source)) => source,
                        _ => Map::new(),
                    };
                    images.push(json!({"type": "image_url", "image_url": {"url": url(&source)}}));
                }
                _ => return Err(part.unsupported()),
            }
        }
        Ok((lines.join("\n"), images))
    }
}

/// An `image` block as an `image_url` part, as `_convert_block` of vLLM makes it. None for a
/// block without a source, which vLLM drops.
fn image_part(block: &mut Block) -> Option<Value> {
    match block.fields.remove("source") {
        Some(Value::Object(source)) if !source.is_empty() => {
            Some(json!({"type": "image_url", "image_url": {"url": url(&source)}}))
        }
        _ => None,
    }
}

/// `_convert_image_source_to_url` of vLLM: a `url` source as it is, any other as a data URL of
/// base64, which is image/jpeg when it does not say.
fn url(source: &Map<String, Value>) -> String {
    let text = |name: &str, default: &str| match source.get(name) {
        None => default.to_string(),
        Some(Value::String(text)) => text.clone(),
        Some(other) => other.to_string(),
    };
    if source.get("type").and_then(Value::as_str) == Some("url") {
        return text("url", "");
    }
    format!(
        "data:{};base64,{}",
        text("media_type", "image/jpeg"),
        text("data", "")
    )
}

/// Takes `tools` and gives them the OpenAI form.
pub fn tools(fields: &mut Fields) -> Result<Vec<Value>, ApiError> {
    let given: Vec<Value> = fields.take("tools")?.unwrap_or_default();
    let mut out = Vec::new();
    for (i, tool) in given.into_iter().enumerate() {
        let at = format!("body.tools.{i}");
        let mut tool = object(tool, &at)?;
        if let Some(kind) = tool.get("type").filter(|k| !k.is_null() && *k != "custom") {
            let message = format!(
                "Value error, tool type {kind} is not supported; only custom tools with an \
                 input_schema are supported"
            );
            return Err(ApiError::field(&at, "value_error", &message));
        }
        for (name, kind) in [("name", "string"), ("input_schema", "dictionary")] {
            let right = match tool.get(name) {
                Some(Value::String(_)) => kind == "string",
                Some(Value::Object(_)) => kind == "dictionary",
                _ => false,
            };
            if !right {
                let message = format!("Field required, a valid {kind}");
                return Err(ApiError::field(
                    &format!("{at}.{name}"),
                    "missing",
                    &message,
                ));
            }
        }
        if tool["input_schema"].get("type").is_none() {
            tool["input_schema"]["type"] = json!("object");
        }
        // In this order the model sees them.
        let mut function = Map::new();
        for (name, new) in [
            ("name", "name"),
            ("description", "description"),
            ("input_schema", "parameters"),
            ("strict", "strict"),
            ("defer_loading", "defer_loading"),
        ] {
            if let Some(value) = tool.remove(name).filter(|value| !value.is_null()) {
                function.insert(new.into(), value);
            }
        }
        out.push(json!({"type": "function", "function": function}));
    }
    Ok(out)
}

struct Block {
    kind: &'static str,
    fields: Map<String, Value>,
    /// Where it is in the request.
    at: String,
}

impl Block {
    /// Takes a string. An absent one is empty.
    fn text(&mut self, name: &str) -> Result<String, ApiError> {
        match self.fields.remove(name) {
            None | Some(Value::Null) => Ok(String::new()),
            Some(Value::String(text)) => Ok(text),
            Some(_) => {
                let at = format!("{}.{name}", self.at);
                let message = "Input should be a valid string";
                Err(ApiError::field(&at, "string_type", message))
            }
        }
    }

    fn unsupported(&self) -> ApiError {
        let at = self.at.trim_start_matches("body.");
        let message = format!("{at}: `{}` blocks are not supported here", self.kind);
        ApiError::bad_request(message).at(at)
    }
}

fn blocks(content: Value, at: &str) -> Result<Vec<Block>, ApiError> {
    let Value::Array(list) = content else {
        let message = "Input should be a valid string or a list of blocks";
        return Err(ApiError::field(at, "list_type", message));
    };
    let block = |(i, block)| {
        let at = format!("{at}.{i}");
        let fields = object(block, &at)?;
        let kind = fields.get("type").and_then(Value::as_str);
        let Some(kind) = KINDS.into_iter().find(|&known| Some(known) == kind) else {
            let message = format!("Input should be one of {}", KINDS.join(", "));
            return Err(ApiError::field(
                &format!("{at}.type"),
                "literal_error",
                &message,
            ));
        };
        Ok(Block { kind, fields, at })
    };
    list.into_iter().enumerate().map(block).collect()
}

fn object(value: Value, at: &str) -> Result<Map<String, Value>, ApiError> {
    match value {
        Value::Object(fields) => Ok(fields),
        _ => {
            let message = "Input should be a valid dictionary";
            Err(ApiError::field(at, "dict_type", message))
        }
    }
}
