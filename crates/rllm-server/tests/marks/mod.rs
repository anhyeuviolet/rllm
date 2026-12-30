//! Requests full of strange texts, to look for in what the server prints.
use crate::common::{CHAT, TEXT};
use serde_json::{Map, Value, json};

const MESSAGES: &str = "/v1/messages";
const COUNT: &str = "/v1/messages/count_tokens";
const TOKENIZE: &str = "/tokenize";
/// In no word that the server prints by itself.
pub const MARK: &str = "zqxj";

/// A mark of its own for every place, so that the log shows which one got through.
pub struct Marks(pub usize);

impl Marks {
    pub fn next(&mut self) -> String {
        self.0 += 1;
        // A character of two bytes, which a wrong cut would split.
        format!("{MARK}é{}", self.0)
    }
}

/// `value` with one change in each: a value that is a mark instead, a field with a mark as its
/// name, a field more.
pub fn changes(value: &Value, marks: &mut Marks) -> Vec<Value> {
    let mut out = vec![
        json!(marks.next()),
        json!([marks.next()]),
        json!({marks.next(): 1}),
    ];
    match value {
        Value::Object(fields) => {
            let mut more = fields.clone();
            more.insert(marks.next(), json!(marks.next()));
            out.push(more.into());
            for (name, inner) in fields {
                let rename = |new: String| -> Map<String, Value> {
                    let named = |(k, v): (&String, &Value)| {
                        (if k == name { new.clone() } else { k.clone() }, v.clone())
                    };
                    fields.iter().map(named).collect()
                };
                out.push(rename(marks.next()).into());
                for changed in changes(inner, marks) {
                    let mut whole = fields.clone();
                    whole.insert(name.clone(), changed);
                    out.push(whole.into());
                }
            }
        }
        Value::Array(list) => {
            for (i, inner) in list.iter().enumerate() {
                for changed in changes(inner, marks) {
                    let mut whole = list.clone();
                    whole[i] = changed;
                    out.push(whole.into());
                }
            }
        }
        _ => {}
    }
    out
}

/// Requests that are right as they are, with marks where a client writes what it likes.
pub fn right(marks: &mut Marks) -> Vec<(&'static str, Value)> {
    let schema = json!({"type": "object", "properties": {marks.next(): {"type": "string",
        "description": marks.next()}}, "required": [marks.next()]});
    let name = marks.next();
    let tool = json!({"type": "function", "function": {"name": name, "description": marks.next(),
        "parameters": schema}});
    let call = json!({"id": marks.next(), "type": "function", "function": {"name": name,
        "arguments": json!({marks.next(): marks.next()}).to_string()}});
    let chat = json!([{"role": "system", "content": marks.next()},
        {"role": "user", "name": marks.next(), "content": [{"type": "text", "text": marks.next()}]},
        {"role": "assistant", "reasoning": marks.next(), "content": marks.next(),
         "tool_calls": [call]},
        {"role": "tool", "tool_call_id": marks.next(), "content": marks.next()}]);
    let blocks = json!([{"role": "user", "content": marks.next()},
        {"role": "assistant", "content": [{"type": "thinking", "thinking": marks.next(),
          "signature": marks.next()}, {"type": "tool_use", "id": marks.next(), "name": name,
          "input": {marks.next(): marks.next()}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": marks.next(),
          "content": [{"type": "text", "text": marks.next()}]}]}]);
    let system = json!([{"type": "text", "text": marks.next(), "cache_control":
        {"type": "ephemeral"}}]);
    let tools = json!([{"name": name, "description": marks.next(), "input_schema": schema}]);
    vec![
        (
            CHAT,
            json!({"model": "qwen4-35b-a3b", "messages": chat, "tools": [tool],
                "tool_choice": "auto", "parallel_tool_calls": true, "max_tokens": 3,
                "temperature": 0, "top_p": 1, "top_k": 1, "min_p": 0, "seed": 1,
                "stop": [marks.next()], "stream": false, "reasoning_effort": "low",
                "chat_template_kwargs": {"preserve_thinking": true}, "logprobs": false, "n": 1,
                "response_format": {"type": "text"}, "logit_bias": {}, "user": marks.next(),
                "metadata": {marks.next(): marks.next()}, "ignore_eos": false}),
        ),
        (
            CHAT,
            json!({"messages": chat, "stream": true, "max_completion_tokens": 3,
                "stream_options": {"include_usage": true}}),
        ),
        (
            TEXT,
            json!({"model": "qwen4-35b-a3b", "prompt": marks.next(), "max_tokens": 3,
                "stop": marks.next(), "add_special_tokens": false, "echo": false,
                "suffix": null}),
        ),
        (
            MESSAGES,
            json!({"model": "qwen4-35b-a3b", "max_tokens": 3, "system": system,
                "messages": blocks, "tools": tools, "tool_choice": {"type": "auto"},
                "stop_sequences": [marks.next()], "stream": true,
                "thinking": {"type": "enabled", "budget_tokens": 1024, "display": "omitted"},
                "output_config": {"effort": "low"}, "metadata": {"user_id": marks.next()},
                "context_management": {"edits": [{"type": marks.next()}]}}),
        ),
        (
            COUNT,
            json!({"model": "qwen4-35b-a3b", "system": system, "messages": blocks,
                "tools": tools}),
        ),
        (
            TOKENIZE,
            json!({"model": "qwen4-35b-a3b", "messages": chat, "tools": [tool],
                "add_generation_prompt": true}),
        ),
        (
            TOKENIZE,
            json!({"prompt": marks.next(), "return_token_strs": true}),
        ),
    ]
}
