//! The name that clients call the model by (`--model`) is a label. Nothing but the replies, the
//! metrics and the check of `model` says it: the parser of the answer is the checkpoint's. Once
//! every chat under a name that no parser goes by was a 500.
#[allow(dead_code)]
mod common;

use common::*;
use serde_json::{Value, json};

const NAME: &str = "my-model";
const MESSAGES: &str = "/v1/messages";
const MODELS: &str = "/v1/models";
/// Reasoning, a content, and a call, in the form of the model.
const CALL: &str = "I look.</think>On it.\n\n\
    <tool_call>\n<function=stock>\n<parameter=code>\nABC-200\n</parameter>\n\
    <parameter=place>\nHN\n</parameter>\n</function>\n</tool_call>";
const ARGUMENTS: &str = "{\"code\": \"ABC-200\", \"place\": \"HN\"}";

fn named() -> Server {
    let setup = Setup {
        model: NAME,
        answer: CALL,
        ..Setup::default()
    };
    Server::start(setup, |m| m.slice = 4)
}

fn chat(more: Value) -> Value {
    let properties = json!({"code": {"type": "string"}, "place": {"type": "string"}});
    let tool = json!({"type": "function", "function": {"name": "stock",
        "parameters": {"type": "object", "properties": properties}}});
    let mut body = json!({"model": NAME, "tools": [tool],
                          "messages": [{"role": "user", "content": "hi"}]});
    for (field, value) in more.as_object().unwrap() {
        body[field] = value.clone();
    }
    body
}

fn message(more: Value) -> Value {
    let tool = json!({"name": "stock", "description": "Stock of an item.",
        "input_schema": {"type": "object", "properties": {
            "code": {"type": "string"}, "place": {"type": "string"}}}});
    let mut body = json!({"model": NAME, "max_tokens": 1000, "tools": [tool],
                          "messages": [{"role": "user", "content": "hi"}]});
    for (field, value) in more.as_object().unwrap() {
        body[field] = value.clone();
    }
    body
}

/// The JSON of every `data:` line of a stream.
fn data(reply: &Response) -> Vec<Value> {
    assert_eq!(reply.status, 200, "{}", reply.body);
    let lines = reply.body.lines().filter_map(|l| l.strip_prefix("data: "));
    let lines = lines.filter(|data| *data != "[DONE]");
    lines
        .map(|data| serde_json::from_str(data).unwrap())
        .collect()
}

#[test]
fn a_chat_under_another_name_is_parsed_and_says_the_name() {
    let server = named();
    let reply = server.post(CHAT, &chat(json!({})));
    assert_eq!(reply.status, 200, "{}", reply.body);
    let body = reply.json();
    assert_eq!(body["model"], NAME);
    let choice = &body["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    let message = &choice["message"];
    assert_eq!(message["reasoning"], "I look.");
    assert_eq!(message["content"], "On it.");
    let call = &message["tool_calls"][0]["function"];
    assert_eq!(*call, json!({"name": "stock", "arguments": ARGUMENTS}));

    let reply = server.post(CHAT, &chat(json!({"stream": true})));
    let events = data(&reply);
    assert!(events.iter().all(|event| event["model"] == NAME));
    let texts = |field: &str| -> String {
        let deltas = events.iter().flat_map(|e| e["choices"].as_array().unwrap());
        deltas.filter_map(|c| c["delta"][field].as_str()).collect()
    };
    assert_eq!(texts("reasoning"), "I look.");
    // A stream has sent the blanks before the call already.
    assert_eq!(texts("content").trim_end(), "On it.");
    let calls = events
        .iter()
        .filter_map(|e| e["choices"][0]["delta"]["tool_calls"].as_array());
    let calls: Vec<_> = calls.flatten().collect();
    assert_eq!(calls[0]["function"]["name"], "stock");
    let arguments: String = (calls.iter())
        .filter_map(|call| call["function"]["arguments"].as_str())
        .collect();
    assert_eq!(arguments, ARGUMENTS);
    let last = events.last().unwrap();
    assert_eq!(last["choices"][0]["finish_reason"], "tool_calls");
    server.stop();
}

#[test]
fn a_text_completion_under_another_name_says_the_name() {
    let server = named();
    let body = json!({"model": NAME, "prompt": [1, 2, 3, 4, 5], "max_tokens": 1000});
    let reply = server.post(TEXT, &body);
    assert_eq!(reply.status, 200, "{}", reply.body);
    let body = reply.json();
    assert_eq!(body["model"], NAME);
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    let more =
        json!({"stream": true, "model": NAME, "prompt": [1, 2, 3, 4, 5], "max_tokens": 1000});
    let events = data(&server.post(TEXT, &more));
    assert!(events.iter().all(|event| event["model"] == NAME));
    server.stop();
}

#[test]
fn messages_under_another_name_are_parsed_and_say_the_name() {
    let server = named();
    let reply = server.post(MESSAGES, &message(json!({})));
    assert_eq!(reply.status, 200, "{}", reply.body);
    let body = reply.json();
    assert_eq!(body["model"], NAME);
    assert_eq!(body["stop_reason"], "tool_use");
    let content = body["content"].as_array().unwrap();
    assert_eq!(content[0]["type"], "thinking");
    assert_eq!(content[0]["thinking"], "I look.");
    assert_eq!(content[1]["text"].as_str().unwrap().trim_end(), "On it.");
    let call = content.last().unwrap();
    assert_eq!(call["type"], "tool_use");
    assert_eq!(call["name"], "stock");
    assert_eq!(call["input"], json!({"code": "ABC-200", "place": "HN"}));

    let reply = server.post(MESSAGES, &message(json!({"stream": true})));
    let events = data(&reply);
    let start = events
        .iter()
        .find(|e| e["type"] == "message_start")
        .unwrap();
    assert_eq!(start["message"]["model"], NAME);
    let kinds: Vec<_> = events
        .iter()
        .filter(|e| e["type"] == "content_block_start")
        .map(|e| e["content_block"]["type"].as_str().unwrap())
        .collect();
    assert_eq!(kinds, ["thinking", "text", "tool_use"]);
    server.stop();
}

#[test]
fn the_models_and_the_metrics_list_the_name() {
    let server = named();
    let reply = server.get(MODELS);
    assert_eq!(reply.status, 200, "{}", reply.body);
    let body = reply.json();
    let list = body["data"].as_array().unwrap();
    assert_eq!(list.len(), 1);
    assert_eq!(
        (&list[0]["id"], &list[0]["root"]),
        (&json!(NAME), &json!(NAME))
    );
    // The metrics are those of a server that has answered.
    assert_eq!(server.post(CHAT, &chat(json!({}))).status, 200);
    let metrics = server.get("/metrics");
    assert_eq!(metrics.status, 200);
    let labelled: Vec<_> = metrics
        .body
        .lines()
        .filter(|l| l.contains("model_name="))
        .collect();
    assert!(!labelled.is_empty());
    for line in labelled {
        assert!(line.contains(&format!("model_name=\"{NAME}\"")), "{line}");
    }
    assert!(
        !metrics.body.contains("qwen4"),
        "the default name is in the metrics"
    );
    server.stop();
}

#[test]
fn the_name_of_the_checkpoint_is_not_a_name_of_the_server() {
    let server = named();
    let message = format!("The model `{MODEL}` does not exist. Valid aliases: {NAME}.");
    for (path, body) in [
        (
            CHAT,
            json!({"model": MODEL, "messages": [{"role": "user", "content": "hi"}]}),
        ),
        (
            TEXT,
            json!({"model": MODEL, "prompt": [1, 2, 3], "max_tokens": 5}),
        ),
        (
            MESSAGES,
            json!({"model": MODEL, "max_tokens": 5,
                   "messages": [{"role": "user", "content": "hi"}]}),
        ),
    ] {
        let reply = server.post(path, &body);
        assert_eq!(reply.status, 404, "{path}: {}", reply.body);
        assert_eq!(reply.json()["error"]["message"], message, "{path}");
    }
    server.stop();
}
