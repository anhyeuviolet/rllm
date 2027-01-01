//! `/v1/messages` and `/v1/messages/count_tokens` over real connections.
#[allow(dead_code)]
mod common;

use common::*;
use rllm_server::{
    App, Config, anthropic,
    engine_thread::{EngineHandle, Options},
    request::Prompt,
};
use rllm_text::tokenizer::Tokenizer;
use serde_json::{Value, json};
use std::{
    fs,
    io::BufRead,
    path::{Path, PathBuf},
    sync::{Arc, mpsc},
    time::{Duration, Instant},
};

const MESSAGES: &str = "/v1/messages";
const COUNT: &str = "/v1/messages/count_tokens";
const REASONING: &str = "Let me see.";
const CONTENT: &str = "Xin chào, ệ và 🙂.";

fn ask(more: Value) -> Value {
    with(
        json!({"model": MODEL, "max_tokens": 1000,
               "messages": [{"role": "user", "content": "hi"}]}),
        more,
    )
}
fn with(mut body: Value, more: Value) -> Value {
    for (name, value) in more.as_object().unwrap() {
        body[name] = value.clone();
    }
    body
}
fn names(value: &Value) -> Vec<&str> {
    let fields = value.as_object().unwrap();
    fields.keys().map(String::as_str).collect()
}
/// The tool the scripted calls are for.
fn tools() -> Value {
    json!([{"name": "Bash", "description": "Run a command.", "input_schema": {"type": "object",
        "properties": {"command": {"type": "string"}, "timeout": {"type": "number"}}}}])
}

/// The events of a stream. Each has the type its name says.
fn events(body: &str) -> Vec<Value> {
    let events = body.split_terminator("\n\n").map(|event| {
        let (name, data) = event.split_once('\n').unwrap();
        let data: Value = serde_json::from_str(data.strip_prefix("data: ").unwrap()).unwrap();
        assert_eq!(name, format!("event: {}", data["type"].as_str().unwrap()));
        data
    });
    events.collect()
}

/// What a client puts together from a stream: the blocks, where a call has the text of its
/// `input`, and the last `message_delta`. Checks the order of the events on the way.
fn assemble(events: &[Value]) -> (Vec<Value>, Value) {
    let mut events = events.to_vec();
    events.retain(|event| event["type"] != "ping");
    let (first, rest) = events.split_first().unwrap();
    assert_eq!(first["type"], "message_start");
    let (stop, rest) = rest.split_last().unwrap();
    assert_eq!(*stop, json!({"type": "message_stop"}));
    let (end, rest) = rest.split_last().unwrap();
    assert_eq!(end["type"], "message_delta");
    let mut blocks = Vec::new();
    let mut open: Option<Value> = None;
    for event in rest {
        assert_eq!(event["index"], blocks.len());
        match event["type"].as_str().unwrap() {
            "content_block_start" => {
                assert!(open.is_none(), "two open blocks");
                let mut block = event["content_block"].clone();
                if block["type"] == "tool_use" {
                    assert_eq!(block["input"], json!({}));
                    block["input"] = json!("");
                }
                open = Some(block);
            }
            "content_block_delta" => {
                let block = open.as_mut().unwrap();
                assert!(block.get("signature").is_none(), "text after the signature");
                let delta = &event["delta"];
                let (kind, from, to) = match delta["type"].as_str().unwrap() {
                    "thinking_delta" => ("thinking", "thinking", "thinking"),
                    "signature_delta" => ("thinking", "signature", "signature"),
                    "text_delta" => ("text", "text", "text"),
                    "input_json_delta" => ("tool_use", "partial_json", "input"),
                    other => panic!("{other}"),
                };
                assert_eq!(block["type"], kind);
                assert_ne!(delta[from], "");
                let text = block.get(to).and_then(Value::as_str).unwrap_or_default();
                block[to] = json!(text.to_string() + delta[from].as_str().unwrap());
            }
            "content_block_stop" => {
                let block = open.take().unwrap();
                assert_eq!(block["type"] == "thinking", block["signature"].is_string());
                blocks.push(block);
            }
            other => panic!("{other}"),
        }
    }
    assert!(open.is_none());
    (blocks, end.clone())
}

#[test]
fn a_whole_answer_and_a_stream_say_the_same() {
    for slice in 1..=4 {
        let server = Server::start(Setup::default(), move |m| {
            m.slice = slice;
            m.cached = 7;
        });
        let reply = server.post(MESSAGES, &ask(json!({})));
        assert_eq!(reply.status, 200);
        assert!(reply.head.contains("content-type: application/json\r\n"));
        let body = reply.json();
        let order = [
            "id",
            "type",
            "role",
            "content",
            "model",
            "stop_reason",
            "usage",
        ];
        assert_eq!(names(&body), order);
        let signature = body["content"][0]["signature"].as_str().unwrap();
        assert_eq!(signature.len(), 32);
        assert_eq!(
            body["content"],
            json!([{"type": "thinking", "thinking": REASONING, "signature": signature},
                   {"type": "text", "text": CONTENT}])
        );
        assert_eq!(body["stop_reason"], "end_turn");
        let count = server.post(COUNT, &ask(json!({}))).json();
        let prompt = count["input_tokens"].as_u64().unwrap();
        assert_eq!(
            count,
            json!({"input_tokens": prompt,
                   "context_management": {"original_input_tokens": prompt}})
        );
        // One token per byte, `</think>` and the end token.
        let usage = json!({"input_tokens": prompt - 7,
            "output_tokens": REASONING.len() + CONTENT.len() + 2,
            "cache_creation_input_tokens": 0, "cache_read_input_tokens": 7});
        assert_eq!(body["usage"], usage);

        let path = "/v1/messages?beta=true";
        let reply = server.post(path, &ask(json!({"stream": true})));
        assert!(reply.head.contains("text/event-stream; charset=utf-8"));
        let events = events(&reply.body);
        let message = &events[0]["message"];
        let mut start = usage.clone();
        start["output_tokens"] = json!(0);
        assert_eq!(
            *message,
            json!({"id": message["id"], "type": "message", "role": "assistant", "content": [],
                   "model": MODEL, "stop_reason": null, "stop_sequence": null, "usage": start})
        );
        let (mut blocks, end) = assemble(&events);
        blocks[0]["signature"] = json!(signature);
        assert_eq!(json!(blocks), body["content"]);
        assert_eq!(
            end,
            json!({"type": "message_delta", "usage": usage,
                   "delta": {"stop_reason": "end_turn", "stop_sequence": null}})
        );
        server.stop();
    }
}

/// The text of the prompt the model gets.
fn rendered(body: Value) -> String {
    let prompt = anthropic::prompt(&app(tokenizer()), body.to_string().as_bytes()).unwrap();
    tokenizer().decode(&prompt.tokens).unwrap()
}

/// Enough of a server to build prompts.
fn app(tokenizer: Arc<Tokenizer>) -> App {
    let options = Options {
        tokenizer: tokenizer.clone(),
        end: Vec::new(),
        queue: 1,
        order: rllm_runtime::engine::ReadOrder::Between,
        between_answer: 0,
        timeout: None,
        stall: Duration::ZERO,
        accept: Duration::ZERO,
        metrics: Default::default(),
    };
    let (engine, _) = EngineHandle::spawn(options, |_| Ok(()));
    App {
        config: Config {
            model: MODEL.into(),
            context: 1,
            max_tokens: None,
            key: None,
            ping: Duration::ZERO,
            keep_alive: Duration::ZERO,
            responses: true,
            constrain: true,
            extras: Some(1),
        },
        tokenizer,
        engine,
        metrics: Default::default(),
    }
}

#[test]
fn a_conversation_becomes_the_prompt_of_the_template() {
    let body = json!({"model": MODEL, "tools": tools(),
        "system": [{"type": "text", "text": "x-anthropic-billing-header: a=1;"},
                   {"type": "text", "text": "Be brief. ", "cache_control": {"type": "ephemeral"}},
                   {"type": "text", "text": "Be kind."}],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "Look"}]},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "Two ", "signature": "abc"},
                {"type": "redacted_thinking", "data": "xyz"},
                {"type": "thinking", "thinking": "looks.", "signature": ""},
                {"type": "text", "text": "On it."},
                {"type": "tool_use", "id": "b", "name": "Bash",
                 "input": {"command": "ls", "timeout": 5}},
                {"type": "tool_use", "id": "a", "name": "Bash", "input": {}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "a", "is_error": true, "content": [
                    {"type": "text", "text": "no"}, {"type": "text", "text": "command"}]},
                {"tool_use_id": "b", "type": "tool_result", "content": "hello.txt"},
                {"type": "text", "text": "Go on."}]},
            {"role": "system", "content": "Hurry."}]});
    let text = rendered(body);
    let (start, rest) = text.split_once("</tool_call><|im_end|>\n").unwrap();
    let schema = "{\"type\": \"function\", \"function\": {\"name\": \"Bash\", \"description\": \
                  \"Run a command.\", \"parameters\": {\"type\": \"object\", \"properties\": \
                  {\"command\": {\"type\": \"string\"}, \"timeout\": {\"type\": \"number\"}}}}}\n";
    assert!(start.contains(schema), "{start}");
    // The results stand in the order of their calls, and the text after them.
    assert_eq!(
        rest,
        "<|im_start|>system\nBe brief. Be kind.<|im_end|>\n\
         <|im_start|>user\nLook<|im_end|>\n\
         <|im_start|>assistant\n<think>Two looks.</think>On it.\
         <tool_call>\n<function=Bash>\n<parameter=command>\nls\n</parameter>\n\
         <parameter=timeout>\n5\n</parameter>\n</function>\n</tool_call>\
         <tool_call>\n<function=Bash>\n</function>\n</tool_call><|im_end|>\n\
         <|im_start|>tool\nhello.txt\n<|im_end|>\n\
         <|im_start|>tool\nno\ncommand\n<|im_end|>\n\
         <|im_start|>user\nGo on.<|im_end|>\n\
         <|im_start|>system\nHurry.<|im_end|>\n\
         <|im_start|>assistant\n<think>"
    );
}

#[test]
fn a_result_may_be_empty() {
    for content in [json!(null), json!(""), json!([])] {
        let text = rendered(json!({"model": MODEL, "messages": [
            {"role": "user", "content": "Go"},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "a", "name": "Bash", "input": {}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "a", "content": content}]}]}));
        let end = "</tool_call><|im_end|>\n<|im_start|>tool\n\n<|im_end|>\n\
                   <|im_start|>assistant\n<think>";
        assert!(text.ends_with(end), "{content}: {text}");
    }
}

#[test]
fn what_claude_code_changes_between_turns_does_not_change_the_prompt() {
    let app = app(tokenizer());
    let prompt = |system: Value, first: Value, signature: &str| -> Prompt {
        let body = json!({"model": MODEL, "system": system, "tools": tools(), "messages": [
            {"role": "user", "content": first},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "Hm.", "signature": signature},
                {"type": "text", "text": "Yes."}]},
            {"role": "user", "content": "More"}]});
        anthropic::prompt(&app, body.to_string().as_bytes()).unwrap()
    };
    let system = |bill: &str| {
        let bill = format!("x-anthropic-billing-header: cc_version=2.1.351.{bill};");
        json!([{"type": "text", "text": bill}, {"type": "text", "text": "CWD: /a"}])
    };
    let list =
        json!([{"type": "text", "text": "Hi\nthere", "cache_control": {"type": "ephemeral"}}]);
    let one = prompt(system("eac"), list, "abc");
    for other in [
        prompt(system("eac"), json!("Hi\nthere"), "abc"),
        prompt(system("3ed"), json!("Hi\nthere"), ""),
        prompt(json!("CWD: /a"), json!("Hi\nthere"), "abc"),
    ] {
        assert_eq!((&one.tokens, one.shared), (&other.tokens, other.shared));
    }
    let shared = tokenizer().decode(&one.tokens[..one.shared.unwrap()]);
    assert!(shared.unwrap().ends_with("system\nCWD: /a<|im_end|>\n"));
    // The same line as a message among the others.
    let talk = |more: &[Value]| {
        let mut messages = vec![json!({"role": "user", "content": "Hi"})];
        messages.extend_from_slice(more);
        let body = json!({"model": MODEL, "messages": messages});
        anthropic::prompt(&app, body.to_string().as_bytes())
            .unwrap()
            .tokens
    };
    let line = "x-anthropic-billing-header: cc_version=2.1.351.eac;";
    for content in [json!(line), json!([{"type": "text", "text": line}])] {
        let bill = json!({"role": "system", "content": content});
        assert_eq!(talk(&[bill]), talk(&[]));
    }
    assert_ne!(
        talk(&[json!({"role": "system", "content": "Hurry."})]),
        talk(&[])
    );
    // Nothing is left of a system text that is only that line.
    let only = json!([{"type": "text", "text": "x-anthropic-billing-header: a"}]);
    assert_eq!(
        prompt(only, json!("Hi"), "").tokens,
        prompt(json!(""), json!("Hi"), "").tokens
    );
}

#[test]
fn effort_and_thinking_are_read_as_in_vllm() {
    let start = |more: Value| {
        let text = rendered(ask(more));
        let level = text
            .split_once("set to ")
            .unwrap()
            .1
            .split_once('.')
            .unwrap()
            .0;
        (level.to_string(), text.ends_with("<think></think>"))
    };
    let high = ("high".to_string(), false);
    let off = ("off".to_string(), true);
    let low = ("low".to_string(), false);
    let effort = |level| json!({"effort": level});
    assert_eq!(start(json!({})), high);
    let adaptive = json!({"type": "adaptive", "display": "omitted"});
    assert_eq!(start(json!({"thinking": adaptive})), high);
    assert_eq!(
        start(json!({"thinking": adaptive, "output_config": effort("low")})),
        low
    );
    for kind in ["disabled", "between_tools"] {
        let thinking = json!({"type": kind});
        assert_eq!(start(json!({"thinking": thinking})), off);
        assert_eq!(
            start(json!({"thinking": thinking, "output_config": effort("high")})),
            off
        );
    }
    let kwargs = json!({"reasoning_effort": "xhigh"});
    assert_eq!(start(json!({"chat_template_kwargs": kwargs})).0, "xhigh");
    assert_eq!(
        start(json!({"chat_template_kwargs": kwargs, "output_config": effort("low")})),
        low
    );
    // The older form, where a budget changes nothing.
    for old in [
        json!({"type": "enabled", "budget_tokens": 2000}),
        json!({"type": "enabled"}),
    ] {
        assert_eq!(start(json!({"thinking": old})), high);
        assert_eq!(
            start(json!({"thinking": old, "output_config": effort("low")})),
            low
        );
    }
}

#[test]
fn errors_have_the_form_of_openai_or_of_anthropic() {
    let server = Server::start(Setup::default(), |_| {});
    let refused = |path, body: &Value| {
        let reply = server.post(path, body);
        (reply.status, reply.json())
    };
    // Wrong in form. Both interfaces read these fields the same.
    let schema = |more: Value, field: &str| {
        for path in [MESSAGES, COUNT] {
            let (status, body) = refused(path, &ask(more.clone()));
            let error = &body["error"];
            assert_eq!(names(&body), ["error"], "{body}");
            assert_eq!(names(error), ["message", "type", "param", "code"]);
            assert_eq!(
                (status, &error["type"], &error["param"], &error["code"]),
                (400, &json!("Bad Request"), &json!(field), &json!(400))
            );
        }
    };
    let content = |content: Value| json!({"messages": [{"role": "user", "content": content}]});
    schema(json!({"messages": null}), "body.messages");
    schema(json!({"messages": [1]}), "body.messages.0");
    schema(
        json!({"messages": [{"role": "tool", "content": ""}]}),
        "body.messages.0.role",
    );
    schema(
        json!({"messages": [{"role": "user"}]}),
        "body.messages.0.content",
    );
    schema(content(json!(5)), "body.messages.0.content");
    schema(
        content(json!([{"type": "document"}])),
        "body.messages.0.content.0.type",
    );
    schema(
        content(json!([{"type": "text", "text": 1}])),
        "body.messages.0.content.0.text",
    );
    schema(
        json!({"messages": [{"role": "assistant", "content": [
            {"type": "tool_use", "id": "a", "name": "f", "input": "x"}]}]}),
        "body.messages.0.content.0.input",
    );
    schema(json!({"system": 1}), "body.system");
    schema(
        json!({"tools": [{"type": "web_search_20250305", "name": "s"}]}),
        "body.tools.0",
    );
    schema(
        json!({"tools": [{"name": "s"}]}),
        "body.tools.0.input_schema",
    );
    schema(
        json!({"tool_choice": {"type": "x"}}),
        "body.tool_choice.type",
    );
    schema(
        json!({"output_config": {"effort": "minimal"}}),
        "body.output_config.effort",
    );
    schema(json!({"thinking": {"type": "on"}}), "body.thinking.type");
    for (more, field) in [
        (json!({"max_tokens": null}), "body.max_tokens"),
        (json!({"max_tokens": 0}), "body.max_tokens"),
        (json!({"max_tokens": -1}), "body.max_tokens"),
        (json!({"stop_sequences": "x"}), "body.stop_sequences"),
        (
            json!({"stop_sequences": ["1", "2", "3", "4", "5"]}),
            "body.stop_sequences",
        ),
        (json!({"stream": 1}), "body.stream"),
    ] {
        let (status, body) = refused(MESSAGES, &ask(more));
        assert_eq!((status, &body["error"]["param"]), (400, &json!(field)));
    }
    let broken = receive(send(server.at, "POST", MESSAGES, &[], "{\"model\":"));
    assert_eq!((broken.status, names(&broken.json())), (400, vec!["error"]));
    let plain = [("content-type", "text/plain")];
    let plain = receive(send(server.at, "POST", MESSAGES, &plain, "{}"));
    assert_eq!(plain.json()["error"]["type"], "Bad Request");

    // Wrong in content.
    let value = |path, more: Value, part: &str| {
        let (status, body) = refused(path, &ask(more));
        let message = body["error"]["message"].as_str().unwrap().to_string();
        assert!(message.contains(part), "{message}");
        assert_eq!(
            body,
            json!({"type": "error",
                   "error": {"type": "invalid_request_error", "message": message}})
        );
        assert_eq!(status, 400);
    };
    let image = json!({"type": "image", "source": {"type": "base64", "data": "AA=="}});
    for path in [MESSAGES, COUNT] {
        for (more, part) in [
            (
                json!({"output_config": {"effort": "medium"}}),
                "unsupported reasoning_effort value: 'medium', expected one of",
            ),
            (json!({"output_config": {"effort": "max"}}), "'max'"),
            (json!({"messages": []}), "messages must be"),
            (
                content(json!([{"type": "text", "text": "?"}, image])),
                "messages.0.content.1: `image` blocks",
            ),
            (
                content(json!([{"type": "tool_result", "content": [image]}])),
                "messages.0.content.0.content.0: `image` blocks",
            ),
            (
                json!({"system": [{"type": "image"}]}),
                "system.0: `image` blocks",
            ),
            (
                json!({"messages": [{"role": "system", "content": [{"type": "tool_addition"}]}]}),
                "messages.0.content.0: `tool_addition` blocks",
            ),
        ] {
            value(path, more, part);
        }
    }
    // What only changes the answer does not keep anyone from counting.
    let plain = server.post(COUNT, &ask(json!({}))).json();
    for (more, part) in [
        (
            json!({"output_config": {"format": {"type": "json_schema"}}}),
            "`output_config.format`",
        ),
        (
            json!({"tool_choice": {"type": "any"}}),
            "`tool_choice.type`",
        ),
        (
            json!({"tool_choice": {"type": "tool", "name": "Bash"}}),
            "`tool_choice.type`",
        ),
    ] {
        let count = server.post(COUNT, &ask(more.clone()));
        assert_eq!((count.status, count.json()), (200, plain.clone()), "{more}");
        value(MESSAGES, more, part);
    }
    value(MESSAGES, json!({"top_p": 2}), "");
    value(MESSAGES, json!({"stop_sequences": [""]}), "");
    value(MESSAGES, json!({"logprobs": true}), "`logprobs`");
    value(MESSAGES, json!({"max_tokens": 5000}), "max_tokens=5000");
    let long = content(json!("x".repeat(5000)));
    value(MESSAGES, long, "maximum context length is 4096 tokens");
    let stops = json!({"stop_sequences": ["1", "2", "3", "4"]});
    assert_eq!(server.post(MESSAGES, &ask(stops)).status, 200);
    let (status, body) = refused(MESSAGES, &ask(json!({"model": "other"})));
    let message = format!("The model `other` does not exist. Valid aliases: {MODEL}.");
    let error = json!({"type": "error",
                       "error": {"type": "not_found_error", "message": message}});
    assert_eq!((status, body), (404, error));
    let huge = "x".repeat(rllm_server::policy::MAX_BODY + 1);
    let reply = receive(send(server.at, "POST", MESSAGES, &[], &huge));
    assert_eq!(
        (reply.status, &reply.json()["error"]["type"]),
        (413, &json!("request_too_large"))
    );

    // A conversation too long for an answer can be counted.
    let long = json!({"messages": [{"role": "user", "content": "x".repeat(5000)}]});
    let count = server.post(COUNT, &ask(long)).json();
    assert!(count["input_tokens"].as_u64().unwrap() > 5000);

    // Claude Code sends these. They are not errors, and only counted.
    let ignored = server.metric("rllm:ignored_fields_total");
    let more = json!({"metadata": {"user_id": "x"}, "tools": [],
        "thinking": {"type": "adaptive", "display": "omitted"},
        "context_management": {"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]}});
    assert_eq!(server.post(MESSAGES, &ask(more)).status, 200);
    assert_eq!(server.metric("rllm:ignored_fields_total"), ignored + 2);
    let budget = json!({"thinking": {"type": "enabled", "budget_tokens": 2000}});
    assert_eq!(server.post(MESSAGES, &ask(budget)).status, 200);
    assert_eq!(server.metric("rllm:ignored_fields_total"), ignored + 3);
    server.stop();
}

/// As for the OpenAI interfaces: numbers in text, a float that is whole, and an empty model, while
/// what is no number stays refused.
#[test]
fn numbers_in_text_and_an_empty_model_are_read_loosely_here_too() {
    let server = Server::start(Setup::default(), |_| {});
    let plain = server.post(MESSAGES, &ask(json!({"max_tokens": 3})));
    assert_eq!(plain.json()["stop_reason"], "max_tokens");
    for loose in [
        json!("3"),
        json!(3.0),
        json!(" 3 "),
        json!("+3"),
        json!("3.0"),
    ] {
        let reply = server.post(MESSAGES, &ask(json!({ "max_tokens": loose })));
        assert_eq!(said(&reply), said(&plain), "{loose}: {}", reply.body);
    }
    let sampling = json!({"temperature": 0, "top_p": 1, "min_p": 0, "top_k": 20, "seed": 7});
    let loosely = json!({"temperature": "0", "top_p": "1.0", "min_p": "0", "top_k": "20",
                         "seed": 7.0});
    let (plain, loose) = (ask(sampling), ask(loosely));
    let (plain, loose) = (server.post(MESSAGES, &plain), server.post(MESSAGES, &loose));
    assert_eq!(said(&loose), said(&plain), "{}", loose.body);

    let whole = server.post(MESSAGES, &ask(json!({})));
    for path in [MESSAGES, COUNT] {
        let reply = server.post(path, &ask(json!({"model": ""})));
        assert_eq!(said(&reply), said(&server.post(path, &ask(json!({})))));
        assert_eq!(reply.status, 200, "{}", reply.body);
    }
    assert_eq!(
        said(&server.post(MESSAGES, &ask(json!({"model": ""})))),
        said(&whole)
    );
    let other = server.post(MESSAGES, &ask(json!({"model": " "})));
    assert_eq!(other.status, 404, "{}", other.body);

    // What is no whole number is refused as before, and out of range as out of range.
    let refused = |more: Value| {
        let reply = server.post(MESSAGES, &ask(more));
        assert_eq!(reply.status, 400, "{}", reply.body);
        reply.json()
    };
    for bad in [
        json!("abc"),
        json!(""),
        json!("3.5"),
        json!(3.5),
        json!(true),
        json!("1e1"),
    ] {
        let body = refused(json!({ "max_tokens": bad }));
        assert_eq!(body["error"]["param"], "body.max_tokens", "{bad}");
        let message = body["error"]["message"].as_str().unwrap();
        assert!(message.contains("invalid type: "), "{bad}: {message}");
    }
    for (number, loose) in [(json!(-1), json!("-1")), (json!(0), json!("0.0"))] {
        let want = refused(json!({"max_tokens": number}));
        assert_eq!(refused(json!({"max_tokens": loose})), want);
    }
    assert_eq!(
        refused(json!({"max_tokens": "5000"})),
        refused(json!({"max_tokens": 5000}))
    );
    let body = refused(json!({"temperature": "hot"}));
    assert_eq!(body["error"]["param"], "body.temperature");
    let body = refused(json!({"temperature": "nan"}));
    assert_eq!(body["error"]["param"], "body.temperature");
    let mut none = ask(json!({}));
    none.as_object_mut().unwrap().remove("max_tokens");
    let reply = server.post(MESSAGES, &none);
    assert_eq!(reply.json()["error"]["param"], "body.max_tokens");
    // Fields that are not numbers stay as they were.
    for (field, bad) in [
        ("stream", json!("true")),
        ("stream", json!(1)),
        ("stop_sequences", json!(5)),
        ("model", json!(5)),
        ("system", json!(1)),
    ] {
        let body = refused(json!({ field: bad }));
        assert_eq!(
            body["error"]["param"],
            format!("body.{field}"),
            "{field} {bad}"
        );
    }
    server.stop();
}

/// Two calls in the form of the model.
const CALLS: &str = "I look.</think>On it.\n\n\
    <tool_call>\n<function=Bash>\n<parameter=command>\nrm -rf /tmp/x\n</parameter>\n\
    <parameter=timeout>\n5\n</parameter>\n</function>\n</tool_call>\n\
    <tool_call>\n<function=Bash>\n<parameter=command>\nls /\n</parameter>\n\
    </function>\n</tool_call>";

fn inputs() -> [Value; 2] {
    [
        json!({"command": "rm -rf /tmp/x", "timeout": 5}),
        json!({"command": "ls /"}),
    ]
}

#[test]
fn tool_calls_are_blocks_of_their_own() {
    let setup = Setup {
        answer: CALLS,
        ..Setup::default()
    };
    let server = Server::start(setup, |m| m.slice = 4);
    let ask = |more| ask(with(json!({"tools": tools()}), more));
    for (more, count, reason) in [
        (json!({}), 2, "tool_use"),
        (
            json!({"tool_choice": {"type": "auto", "disable_parallel_tool_use": true}}),
            1,
            "tool_use",
        ),
        (json!({"tool_choice": {"type": "none"}}), 0, "end_turn"),
        (json!({"tools": []}), 0, "end_turn"),
    ] {
        let body = server.post(MESSAGES, &ask(more.clone())).json();
        let content = body["content"].as_array().unwrap();
        // The blanks before a call are not part of the text, unless a stream has sent them.
        let text = content[1]["text"].as_str().unwrap();
        assert_eq!(text.trim_end(), "On it.");
        assert_eq!(text.len() == 6, count > 0);
        assert_eq!(body["stop_reason"], reason);
        let calls = &content[2..];
        assert_eq!(calls.len(), count);
        for (call, input) in calls.iter().zip(inputs()) {
            assert_eq!(names(call), ["type", "id", "name", "input"]);
            assert_eq!((&call["name"], &call["input"]), (&json!("Bash"), &input));
            assert!(call["id"].as_str().unwrap().starts_with("chatcmpl-tool-"));
        }
        if let [a, b] = calls {
            assert_ne!(a["id"], b["id"]);
        }

        let stream = with(ask(more), json!({"stream": true}));
        let events = events(&server.post(MESSAGES, &stream).body);
        let (blocks, end) = assemble(&events);
        assert_eq!(end["delta"]["stop_reason"], reason);
        let calls: Vec<_> = blocks.iter().filter(|b| b["type"] == "tool_use").collect();
        assert_eq!(calls.len(), count);
        for (call, input) in calls.iter().zip(inputs()) {
            let got: Value = serde_json::from_str(call["input"].as_str().unwrap()).unwrap();
            assert_eq!(got, input);
        }
    }
    server.stop();
}

/// The calls of an answer, whose blocks come from either form.
fn made(blocks: &[Value]) -> Vec<Value> {
    let calls = blocks.iter().filter(|b| b["type"] == "tool_use");
    let input = |call: &Value| match &call["input"] {
        Value::String(text) => serde_json::from_str(text).expect("a whole call"),
        input => input.clone(),
    };
    calls.map(input).collect()
}

#[test]
fn a_call_that_was_cut_short_is_not_sent() {
    let setup = Setup {
        answer: CALLS,
        ..Setup::default()
    };
    let server = Server::start(setup, |_| {});
    let reply = |more: &Value| {
        let body = ask(with(json!({"tools": tools()}), more.clone()));
        let whole = server.post(MESSAGES, &body).json();
        let stream = with(body, json!({"stream": true}));
        let events = events(&server.post(MESSAGES, &stream).body);
        let (blocks, end) = assemble(&events);
        let delta = &end["delta"];
        assert_eq!(whole["stop_reason"], delta["stop_reason"], "{more}");
        assert_eq!(
            whole.get("stop_sequence").unwrap_or(&Value::Null),
            &delta["stop_sequence"]
        );
        let content = whole["content"].as_array().unwrap();
        assert!(!content.is_empty() && !blocks.is_empty(), "{more}");
        let calls = made(&blocks);
        assert_eq!(made(content), calls, "{more}");
        assert_eq!(calls, inputs()[..calls.len()], "{more}");
        (delta.clone(), calls.len())
    };
    let mut seen = [0; 3];
    for n in 1.. {
        let (delta, calls) = reply(&json!({"max_tokens": n}));
        if delta["stop_reason"] == "tool_use" {
            break;
        }
        assert_eq!(delta["stop_reason"], "max_tokens");
        seen[calls] += 1;
    }
    assert!(seen[0] > 20 && seen[1] > 10 && seen[2] > 0, "{seen:?}");
    // By a stop string, in the first call and in the second.
    for (stop, calls) in [("/tmp", 0), ("ls", 1)] {
        let want = json!({"stop_reason": "stop_sequence", "stop_sequence": stop});
        assert_eq!(
            reply(&json!({"stop_sequences": ["zz", stop]})),
            (want, calls)
        );
    }
    server.stop();

    // In the text after a whole call, it takes nothing from the call.
    let setup = Setup {
        answer: "</think><tool_call>\n<function=Bash>\n<parameter=command>\nls /\n</parameter>\n\
                 </function>\n</tool_call>\nNow I wait.",
        ..Setup::default()
    };
    let server = Server::start(setup, |_| {});
    let body = ask(json!({"tools": tools(), "stop_sequences": ["wait"]}));
    let whole = server.post(MESSAGES, &body).json();
    assert_eq!(made(whole["content"].as_array().unwrap()), inputs()[1..]);
    assert_eq!(whole["stop_reason"], "tool_use");
    assert!(whole.get("stop_sequence").is_none());
    let stream = server.post(MESSAGES, &with(body, json!({"stream": true})));
    let (blocks, end) = assemble(&events(&stream.body));
    assert_eq!(made(&blocks), inputs()[1..]);
    let want = json!({"stop_reason": "tool_use", "stop_sequence": null});
    assert_eq!(end["delta"], want);
    server.stop();
}

#[test]
fn a_call_the_model_left_unfinished_is_an_error() {
    const WHOLE: &str = "<tool_call>\n<function=Bash>\n<parameter=command>\nls /\n</parameter>\n\
                         </function>\n</tool_call>";
    const HALF: &str = "<tool_call>\n<function=Bash>\n<parameter=command>\nrm -rf /";
    const LEFT: &str = "<tool_call>\n<function=Bash>\n<parameter=command>\nrm -rf /\n\
                        </function>\n</tool_call>";
    let error = json!({"type": "error", "error": {"type": "api_error",
        "message": "the model ended its answer in the middle of a tool call"}});
    for (answer, more) in [
        // The answer ends there.
        (HALF.to_string(), json!({})),
        (format!("{WHOLE}\n{HALF}"), json!({})),
        ("On it.\n<tool_call>\n<function=Ba".into(), json!({})),
        ("<tool_call>\n".into(), json!({})),
        // Or goes on, and then it does not matter how it ends.
        (format!("{LEFT}\n{WHOLE}"), json!({})),
        (format!("{LEFT}\n{WHOLE}"), json!({"max_tokens": 95})),
        (format!("{LEFT}\nDone, all of it."), json!({})),
        (
            format!("{LEFT}\nDone, all of it."),
            json!({"stop_sequences": ["all"]}),
        ),
        (
            "<tool_call>\n{\"name\": \"Bash\"}\n</tool_call>".into(),
            json!({}),
        ),
    ] {
        for slice in [1, 4, 500] {
            let setup = Setup {
                answer: format!("</think>{answer}").leak(),
                ..Setup::default()
            };
            let server = Server::start(setup, move |m| m.slice = slice);
            let body = ask(with(json!({"tools": tools()}), more.clone()));
            let whole = server.post(MESSAGES, &body);
            assert_eq!((whole.status, whole.json()), (500, error.clone()));
            let stream = with(body.clone(), json!({"stream": true}));
            let reply = server.post(MESSAGES, &stream);
            let events = events(&reply.body);
            assert_eq!(
                (reply.status, &events[0]["type"]),
                (200, &json!("message_start"))
            );
            assert_eq!(*events.last().unwrap(), error, "{answer:?}");
            // What came before may be there, and nothing after it or of it.
            assert!(!reply.body.contains("rm -rf"), "{answer:?}");
            assert!(!reply.body.contains("message_delta"));
            if answer.starts_with(LEFT) {
                assert!(!reply.body.contains("tool_use"), "{answer:?}");
            }
            server.wait("idle", |s| s.running() == 0);
            // A call that nobody wants is no loss.
            let none = json!({"tool_choice": {"type": "none"}});
            assert_eq!(server.post(MESSAGES, &with(body, none)).status, 200);
            server.stop();
        }
    }

    // Nor is one after the only call that the client takes, which is never drawn.
    let setup = Setup {
        answer: format!("</think>{WHOLE}\n{HALF}").leak(),
        ..Setup::default()
    };
    let server = Server::start(setup, |_| {});
    let single = json!({"type": "auto", "disable_parallel_tool_use": true});
    let body = ask(json!({"tools": tools(), "tool_choice": single}));
    let body = server.post(MESSAGES, &body).json();
    assert_eq!(made(body["content"].as_array().unwrap()), inputs()[1..]);
    assert_eq!(body["stop_reason"], "tool_use");
    server.stop();

    // An answer that ends anywhere in or between the calls.
    let cuts: Vec<_> = (CALLS.find("<tool_call>").unwrap()..=CALLS.len()).collect();
    let server = Server::start(Setup::default(), |m| {
        m.slice = 3;
        for n in CALLS.find("<tool_call>").unwrap()..=CALLS.len() {
            m.then(&tokenizer(), &CALLS[..n]);
        }
    });
    let body = ask(json!({"tools": tools()}));
    assert_eq!(server.post(MESSAGES, &body).status, 200);
    let mut seen = [0; 2];
    for n in cuts {
        let text = &CALLS[..n];
        let begun = text.matches("<tool_call>").count();
        let whole = text.matches("</function>").count();
        let reply = server.post(MESSAGES, &body);
        let right = begun == whole;
        assert_eq!(reply.status, if right { 200 } else { 500 }, "{text:?}");
        seen[usize::from(right)] += 1;
        if right {
            let body = reply.json();
            assert_eq!(made(body["content"].as_array().unwrap()), inputs()[..whole]);
            let reason = if whole > 0 { "tool_use" } else { "end_turn" };
            assert_eq!(body["stop_reason"], reason);
        }
    }
    assert!(seen.iter().all(|&n| n > 10), "{seen:?}");
    server.stop();
}

#[test]
fn a_silent_stream_says_that_it_lives() {
    let setup = || Setup {
        answer: CALLS,
        sessions: 1,
        ping: Duration::from_millis(50),
        ..Setup::default()
    };
    let server = Server::start(setup(), |m| {
        m.chunk = 8;
        m.read_time = Duration::from_millis(20);
        m.draw_time = Duration::from_millis(5);
    });
    // The first one runs, and the second one waits for it.
    let long = ask(json!({"min_tokens": 2000, "max_tokens": 3000}));
    let first = server.open(MESSAGES, &long);
    server.wait("running", |s| s.running() == 1);
    let body = ask(json!({"tools": tools(), "stream": true}));
    let second = server.open(MESSAGES, &body);
    server.wait("waiting", |s| s.waiting() == 1);
    std::thread::sleep(Duration::from_millis(300));
    drop(first);
    let all = events(&receive(second).body);
    let ping = json!({"type": "ping"});
    let kinds: Vec<_> = all.iter().map(|e| e["type"].as_str().unwrap()).collect();
    let at = |kind: &str| kinds.iter().position(|k| *k == kind).unwrap();
    let pings = |part: &[Value]| part.iter().filter(|e| **e == ping).count();
    let (start, block) = (at("message_start"), at("content_block_start"));
    assert!(pings(&all[..start]) > 1, "in the queue: {kinds:?}");
    assert!(pings(&all[start..block]) > 1, "reading: {kinds:?}");
    let call = all
        .iter()
        .position(|e| e["content_block"]["type"] == "tool_use")
        .unwrap();
    assert!(
        all[..call].ends_with(&[json!({"type": "content_block_stop", "index": 1})]),
        "{kinds:?}"
    );
    assert_eq!(all[call - 2], ping, "writing a call: {kinds:?}");
    // Nothing is lost by it.
    let (blocks, end) = assemble(&all);
    assert_eq!(blocks[0]["thinking"], "I look.");
    assert_eq!(made(&blocks), inputs());
    assert_eq!(end["delta"]["stop_reason"], "tool_use");
    server.stop();

    // Text that comes is sign enough.
    let setup = Setup {
        ping: Duration::from_secs(1),
        ..Setup::default()
    };
    let server = Server::start(setup, |m| m.draw_time = Duration::from_millis(30));
    let body = ask(json!({"stream": true}));
    let since = Instant::now();
    assert_eq!(pings(&events(&server.post(MESSAGES, &body).body)), 0);
    assert!(since.elapsed() > Duration::from_secs(1));
    server.stop();
}

#[test]
fn a_stop_sequence_is_named() {
    let server = Server::start(Setup::default(), |_| {});
    let body = ask(json!({"stop_sequences": ["chào"]}));
    let whole = server.post(MESSAGES, &body).json();
    let order = ["model", "stop_reason", "stop_sequence", "usage"];
    assert_eq!(names(&whole)[4..], order);
    assert_eq!(whole["content"][1]["text"], "Xin ");
    assert_eq!(
        (&whole["stop_reason"], &whole["stop_sequence"]),
        (&json!("stop_sequence"), &json!("chào"))
    );
    // Cut off in the reasoning, there is no text.
    let whole = server.post(MESSAGES, &ask(json!({"max_tokens": 3}))).json();
    assert_eq!(whole["content"].as_array().unwrap().len(), 1);
    assert_eq!(whole["content"][0]["thinking"], "Let");
    assert_eq!(whole["stop_reason"], "max_tokens");
    server.stop();
}

#[test]
fn a_client_that_leaves_cancels_its_request() {
    let server = Server::start(Setup::default(), |m| {
        m.draw_time = Duration::from_millis(10);
    });
    for stream in [true, false] {
        let more = json!({"stream": stream, "min_tokens": 2000, "max_tokens": 3000});
        let mut open = server.open("/v1/messages?beta=true", &ask(more));
        server.wait("running", |s| s.running() == 1);
        if stream {
            let mut line = String::new();
            while !line.contains("thinking_delta") {
                line.clear();
                open.read_line(&mut line).unwrap();
            }
        } else {
            std::thread::sleep(Duration::from_millis(100));
            assert_eq!(server.running(), 1);
        }
        let left = Instant::now();
        drop(open);
        server.wait("idle", |s| s.running() == 0);
        assert!(left.elapsed() < Duration::from_secs(1));
    }
    assert_eq!(server.metric("rllm:requests_cancelled_total"), 2);
    server.stop();
}

#[test]
fn failures_of_the_engine_have_the_form_of_anthropic() {
    let error = |kind: &str, body: &Value| {
        let message = &body["error"]["message"];
        assert!(message.is_string());
        assert_eq!(
            *body,
            json!({"type": "error", "error": {"type": kind, "message": message}})
        );
    };
    // In the middle of a call.
    let setup = Setup {
        answer: "</think><tool_call>\n<function=Bash>\n<parameter=command>\nrm -rf /tmp/x",
        ..Setup::default()
    };
    let server = Server::start(setup, |m| m.fail_at = Some(50));
    let body = ask(json!({"tools": tools(), "stream": true}));
    let reply = server.post(MESSAGES, &body);
    let events = events(&reply.body);
    assert_eq!(reply.status, 200);
    let (last, rest) = events.split_last().unwrap();
    error("api_error", last);
    // Nothing is left of the call.
    assert_eq!(rest.len(), 1, "{rest:?}");
    assert_eq!(rest[0]["type"], "message_start");
    let reply = server.post(MESSAGES, &ask(json!({})));
    assert_eq!(reply.status, 500);
    error("api_error", &reply.json());
    server.stop();

    // The queue is full, and the time is up.
    let setup = Setup {
        sessions: 1,
        queue: 1,
        timeout: Some(Duration::from_secs(1)),
        ..Setup::default()
    };
    let server = Server::start(setup, |m| m.draw_time = Duration::from_millis(10));
    let long = ask(json!({"min_tokens": 2000, "max_tokens": 3000}));
    let running = server.open(MESSAGES, &long);
    server.wait("running", |s| s.running() == 1);
    std::thread::sleep(Duration::from_millis(50));
    let waiting = server.open(MESSAGES, &with(long.clone(), json!({"stream": true})));
    server.wait("waiting", |s| s.waiting() == 1);
    let reply = server.post(MESSAGES, &long);
    assert_eq!(reply.status, 429);
    assert!(reply.head.contains("retry-after: 5\r\n"), "{}", reply.head);
    assert!(reply.head.contains("content-type: application/json\r\n"));
    error("rate_limit_error", &reply.json());
    let reply = receive(running);
    assert_eq!(reply.status, 504);
    error("api_error", &reply.json());
    // A stream has begun with a good status by then.
    let reply = receive(waiting);
    assert_eq!(reply.status, 200);
    error("api_error", self::events(&reply.body).last().unwrap());
    server.stop();
}

#[test]
fn tokens_are_counted_before_the_model_is_there() {
    let (loaded, load) = mpsc::channel();
    let setup = Setup {
        load: Some(load),
        key: Some("secret"),
        ..Setup::default()
    };
    let server = Server::start(setup, |_| {});
    let body = ask(json!({})).to_string();
    let post = |path, header| receive(send(server.at, "POST", path, &[header], &body));
    let bearer = ("authorization", "Bearer secret");
    let plain = ("x-api-key", "secret");
    let reply = post(MESSAGES, bearer);
    assert_eq!(
        (reply.status, &reply.json()["error"]["type"]),
        (503, &json!("overloaded_error"))
    );
    let count = post(COUNT, plain).json()["input_tokens"].clone();
    loaded.send(()).unwrap();
    server.wait("ready", |s| s.get("/health").status == 200);
    let usage = post(MESSAGES, plain).json()["usage"].clone();
    assert_eq!(usage["input_tokens"], count);
    let refused = post(MESSAGES, ("x-api-key", "other"));
    assert_eq!(
        (refused.status, refused.json()),
        (401, json!({"error": "Unauthorized"}))
    );
    server.stop();
}

/// `name` in the folder that the environment variable `variable` holds, for files that are not in
/// Git: `RLLM_GATE`, what vLLM answered (`tools/target/ref/run-second.sh` writes it), and
/// `RLLM_CAPTURES`, what Claude Code sent (`tools/capture/run_claude.py` writes it).
fn reference(variable: &str, name: &str) -> Option<PathBuf> {
    let Some(dir) = std::env::var_os(variable) else {
        eprintln!("skipped: {variable} is not set");
        return None;
    };
    let path = Path::new(&dir).join(name);
    if !path.exists() {
        eprintln!("skipped: {} was not found", path.display());
        return None;
    }
    Some(path)
}
fn json_file(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

/// What vLLM said to one request.
struct Sample {
    request: Value,
    status: u16,
    body: String,
}

fn sample(all: &Value, name: &str) -> Sample {
    let all = all.as_array().unwrap();
    let one = all.iter().find(|one| one["name"] == name).unwrap();
    Sample {
        request: one["request"].clone(),
        status: one["status"].as_u64().unwrap() as u16,
        body: one["body"].as_str().unwrap().into(),
    }
}

/// The names of all fields in order and the kinds of their values. Text stays where it is one of
/// a few words.
fn shape(value: &Value) -> Value {
    match value {
        Value::Object(fields) => {
            let field = |(name, value): (&String, &Value)| match name.as_str() {
                "type" | "role" | "model" | "stop_reason" | "name" | "param" | "code" => {
                    json!([name, value])
                }
                _ => json!([name, shape(value)]),
            };
            fields.iter().map(field).collect()
        }
        Value::Array(items) => items.iter().map(shape).collect(),
        Value::String(_) => json!("string"),
        Value::Number(_) => json!("number"),
        other => other.clone(),
    }
}

/// The shapes of events, where equal ones in a row count once.
fn shapes(events: &[Value]) -> Vec<Value> {
    let mut all: Vec<_> = events.iter().map(shape).collect();
    all.dedup();
    all
}

#[test]
fn replies_have_the_shape_of_those_of_vllm() {
    let Some(path) = reference("RLLM_GATE", "api/replies.json") else {
        return;
    };
    let replies = json_file(&path);
    let call = "Look.</think>\n\n<tool_call>\n<function=tra_ton_kho>\n<parameter=ma_hang>\n\
                ABC-200\n</parameter>\n<parameter=kho>\nHN\n</parameter>\n</function>\n</tool_call>";
    for (names, answer) in [
        (
            [
                "messages",
                "messages_stream",
                "count_tokens",
                "error_messages",
            ],
            "Easy.</think>Hà Nội",
        ),
        (
            [
                "messages_tool",
                "messages_tool_stream",
                "count_tokens",
                "error_messages",
            ],
            call,
        ),
    ] {
        let setup = Setup {
            answer,
            ..Setup::default()
        };
        let server = Server::start(setup, |_| {});
        for name in names {
            let theirs = sample(&replies, name);
            let path = if name == "count_tokens" {
                COUNT
            } else {
                MESSAGES
            };
            let ours = server.post(path, &theirs.request);
            assert_eq!(ours.status, theirs.status, "{name}");
            if name.ends_with("_stream") {
                let (ours, theirs) = (events(&ours.body), events(&theirs.body));
                assert_eq!(shapes(&ours), shapes(&theirs), "{name}");
                let (ours, theirs) = (assemble(&ours).0, assemble(&theirs).0);
                assert_eq!(
                    ours.last().unwrap()["input"],
                    theirs.last().unwrap()["input"]
                );
            } else {
                let theirs = serde_json::from_str(&theirs.body).unwrap();
                assert_eq!(shape(&ours.json()), shape(&theirs), "{name}");
            }
        }
        server.stop();
    }

    // The same prompts, token for token as far as a count can tell.
    let Some(tokenizer) = real_tokenizer() else {
        return;
    };
    let app = app(tokenizer);
    for name in [
        "messages",
        "messages_stream",
        "messages_tool",
        "messages_tool_stream",
    ] {
        let theirs = sample(&replies, name);
        let usage = match name.ends_with("_stream") {
            true => events(&theirs.body)[0]["message"]["usage"].clone(),
            false => serde_json::from_str::<Value>(&theirs.body).unwrap()["usage"].clone(),
        };
        let prompt = anthropic::prompt(&app, theirs.request.to_string().as_bytes()).unwrap();
        assert_eq!(usage["input_tokens"], prompt.tokens.len(), "{name}");
    }

    // Several texts in one message. vLLM gives them to the template as a list, and encodes each
    // of them on its own: the blank between "Một. " and "Hai." stays a token.
    let Some(path) = reference("RLLM_GATE", "api/tokenize.json") else {
        return;
    };
    let cases = json_file(&path);
    let cases = cases.as_array().unwrap();
    let case = cases.iter().find(|c| c["name"] == "content_parts").unwrap();
    let theirs: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
    let content = json!([{"type": "text", "text": "Một. "}, {"type": "text", "text": "Hai."}]);
    let body = json!({"messages": [{"role": "user", "content": content}]});
    let ours = anthropic::prompt(&app, body.to_string().as_bytes()).unwrap();
    // The recorded conversation goes on after this message. Ours has the start of an answer.
    let ends = theirs.iter().enumerate().filter(|(_, id)| **id == 248046);
    let end = ends.map(|(i, _)| i).nth(1).unwrap();
    assert_eq!(ours.tokens[..=end], theirs[..=end]);
    assert!(theirs[..=end].ends_with(&[185691, 13, 220, 219203, 13, 248046]));
}

#[test]
fn later_replies_are_as_those_of_vllm() {
    let Some(path) = reference("RLLM_GATE", "api/replies-more.json") else {
        return;
    };
    let replies = json_file(&path);
    let real = real_tokenizer().map(app);
    let setup = Setup {
        answer: "Easy.</think>Hà Nội",
        context: 262144,
        ..Setup::default()
    };
    let server = Server::start(setup, |_| {});
    let mut seen = 0;
    for one in replies.as_array().unwrap() {
        let name = one["name"].as_str().unwrap();
        if one["path"] != MESSAGES {
            continue;
        }
        seen += 1;
        let theirs = sample(&replies, name);
        let ours = server.post(MESSAGES, &theirs.request);
        assert_eq!(ours.status, theirs.status, "{name}");
        let body: Value = serde_json::from_str(&theirs.body).unwrap();
        assert_eq!(shape(&ours.json()), shape(&body), "{name}");
        if let Some(count) = body["usage"]["input_tokens"].as_u64() {
            let Some(app) = &real else { continue };
            let prompt = anthropic::prompt(app, theirs.request.to_string().as_bytes()).unwrap();
            assert_eq!(count, prompt.tokens.len() as u64, "{name}");
        } else if name != "messages_effort_minimal" {
            // That one also repeats the value it got, as all errors of the schema in vLLM do.
            assert_eq!(ours.json(), body, "{name}");
        }
    }
    assert_eq!(seen, 10);
    server.stop();
}

/// Each turn of a conversation that Claude Code sent starts with the prompt of the one before,
/// so that its tokens need not be read again.
#[test]
fn turns_of_claude_code_share_their_start() {
    let samples = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/capture/samples");
    let sample = |name: &str| {
        let body = json_file(&samples.join(format!("req-{name}.json")))["body"].clone();
        (name.to_string(), body)
    };
    let mut talks = vec![vec![sample("ro-turn1"), sample("ro-turn2-toolresult")]];
    // As they were sent, not only their form.
    if let Some(dir) = reference("RLLM_CAPTURES", "") {
        for talk in fs::read_dir(dir).unwrap() {
            let talk = talk.unwrap().path();
            let Ok(files) = fs::read_dir(talk.join("server")) else {
                continue;
            };
            let mut files: Vec<_> = files.map(|file| file.unwrap().path()).collect();
            files.retain(|file| file.to_string_lossy().ends_with("-body.json"));
            files.sort();
            let name = |file: &Path| {
                let file = file.file_name().unwrap().to_string_lossy()[..3].to_string();
                format!("{} {file}", talk.file_name().unwrap().to_string_lossy())
            };
            talks.push(files.iter().map(|f| (name(f), json_file(f))).collect());
        }
    }
    let app = app(real_tokenizer().unwrap_or_else(tokenizer));
    let mut pairs = 0;
    for talk in talks {
        let prompts = talk.iter().filter_map(|(name, body)| {
            // Without `--effort` it is "medium", which the model does not have.
            let prompt = anthropic::prompt(&app, body.to_string().as_bytes());
            prompt.ok().map(|prompt| (name, body, prompt))
        });
        let prompts: Vec<_> = prompts.collect();
        for pair in prompts.windows(2) {
            let [(a, first, old), (b, second, new)] = pair else {
                unreachable!()
            };
            let same = old.tokens.iter().zip(&new.tokens);
            let same = same.take_while(|(x, y)| x == y).count();
            println!(
                "{a} -> {b}: {same} of {} tokens, now {} (shared start {:?})",
                old.tokens.len(),
                new.tokens.len(),
                new.shared
            );
            // A script may ask for its last words without the tools.
            if first["tools"] != second["tools"] {
                continue;
            }
            assert_eq!(old.shared, new.shared);
            assert!(same >= new.shared.unwrap());
            let messages = |body: &Value| body["messages"].as_array().unwrap().len();
            if messages(second) > messages(first) {
                assert_eq!(same, old.tokens.len(), "{a} -> {b}");
                pairs += 1;
            }
        }
    }
    assert!(pairs >= 1);
}

/// Claude Code itself, with the main options that a script gives it. `RLLM_CLAUDE=claude` turns it
/// on. It gets a home of its own and a key that is none, and talks to nobody but the server here.
#[test]
fn claude_code_runs_a_call_but_not_half_of_one() {
    let Some(claude) = std::env::var_os("RLLM_CLAUDE") else {
        eprintln!("skipped: RLLM_CLAUDE is not set, a run of Claude Code");
        return;
    };
    const TOUCH: &str = "I make it.</think><tool_call>\n<function=Bash>\n\
                         <parameter=command>\ntouch made-here\n</parameter>\n</function>\n\
                         </tool_call>";
    let half = TOUCH.find("-here").unwrap();
    for (limit, made) in [(1000, true), (half, false)] {
        let setup = Setup {
            answer: TOUCH,
            context: 100_000,
            key: Some("not-a-key"),
            ..Setup::default()
        };
        let server = Server::start(setup, |m| m.then(&tokenizer(), "</think>That is all."));
        // Claude Code does not write below a short name like `NAME~1`, as the folder for
        // temporary files may have.
        let place = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("claude-{made}"));
        let (home, work) = (place.join("home"), place.join("work"));
        fs::create_dir_all(&home).unwrap();
        fs::create_dir_all(&work).unwrap();
        let mut command = std::process::Command::new(&claude);
        for (name, _) in std::env::vars_os() {
            let text = name.to_string_lossy().to_uppercase();
            if ["CLAUDE", "ANTHROPIC"]
                .iter()
                .any(|own| text.starts_with(own))
            {
                command.env_remove(&name);
            }
        }
        command
            .current_dir(&work)
            .env("CLAUDE_CONFIG_DIR", &home)
            .env("ANTHROPIC_BASE_URL", format!("http://{}", server.at))
            .env("ANTHROPIC_AUTH_TOKEN", "not-a-key")
            .env("CLAUDE_CODE_MAX_OUTPUT_TOKENS", limit.to_string())
            .env("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1")
            .args([
                "-p",
                "Make a file.",
                "--bare",
                "--model",
                MODEL,
                "--effort",
                "high",
            ])
            .args(["--output-format", "json", "--permission-mode", "dontAsk"])
            .args([
                "--max-turns",
                "5",
                "--tools",
                "Bash",
                "--allowedTools",
                "Bash",
            ]);
        let out = command.output().unwrap();
        let out: Value = serde_json::from_slice(&out.stdout).unwrap();
        println!("{out}");
        assert_eq!(
            (&out["is_error"], &out["num_turns"], &out["result"]),
            (&json!(false), &json!(2), &json!("That is all."))
        );
        let files = fs::read_dir(&work).unwrap();
        let files: Vec<_> = files.map(|file| file.unwrap().file_name()).collect();
        assert_eq!(files, if made { vec!["made-here"] } else { vec![] });
        server.stop();
        fs::remove_dir_all(&place).unwrap();
    }
}
