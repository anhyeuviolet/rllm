//! Without a card: a model that draws slices of one to four tokens, as one that drafts does, gives
//! every interface the reply of one token a step, also where a tool call, a stop string or
//! `max_tokens` falls in the middle of a slice.
#[allow(dead_code)]
mod common;

use common::*;
use serde_json::{Value, json};

/// Thinking, text, two tool calls and an end.
const CALLS: &str = "I look.</think>On it, at once.\n\n\
    <tool_call>\n<function=stock>\n<parameter=code>\nABC-200\n</parameter>\n\
    <parameter=place>\nHN\n</parameter>\n</function>\n</tool_call>\n\
    <tool_call>\n<function=stock>\n<parameter=code>\nABC-300\n</parameter>\n\
    </function>\n</tool_call>";

fn requests() -> Vec<(&'static str, Value)> {
    let tools = json!([{"type": "function", "function": {"name": "stock",
        "parameters": {"type": "object", "properties": {"code": {"type": "string"},
                                                        "place": {"type": "string"}}}}}]);
    let user = json!([{"role": "user", "content": "hi"}]);
    let chat = |more: Value| {
        let mut body = json!({"model": MODEL, "messages": user, "tools": tools,
                              "chat_template_kwargs": {"enable_thinking": true}});
        body.as_object_mut()
            .unwrap()
            .extend(more.as_object().unwrap().clone());
        body
    };
    let text = |more: Value| {
        let mut body = json!({"model": MODEL, "prompt": "Kho", "max_tokens": 200});
        body.as_object_mut()
            .unwrap()
            .extend(more.as_object().unwrap().clone());
        body
    };
    let messages = |more: Value| {
        let mut body = json!({"model": MODEL, "max_tokens": 200, "messages": user,
            "thinking": {"type": "enabled", "budget_tokens": 2000},
            "tools": [{"name": "stock", "input_schema": {"type": "object",
                "properties": {"code": {"type": "string"}}}}]});
        body.as_object_mut()
            .unwrap()
            .extend(more.as_object().unwrap().clone());
        body
    };
    let stream = json!({"stream": true, "stream_options": {"include_usage": true}});
    vec![
        (CHAT, chat(json!({}))),
        (CHAT, chat(stream.clone())),
        (CHAT, chat(json!({"max_tokens": 23}))),
        (CHAT, chat(json!({"max_tokens": 29, "stream": true}))),
        (TEXT, text(json!({}))),
        (TEXT, text(json!({"stop": ["at once"]}))),
        (TEXT, text(json!({"stop": ["ABC-"], "stream": true}))),
        (TEXT, text(json!({"max_tokens": 17, "stream": true}))),
        ("/v1/messages", messages(json!({}))),
        ("/v1/messages", messages(json!({"stream": true}))),
        (
            "/v1/messages",
            messages(json!({"stream": true, "max_tokens": 31})),
        ),
    ]
}

/// `x-rllm-mtp: off` reaches the model as `no_drafts`, `on` is as without it, and any other value is
/// refused, as for `x-rllm-prefix`. A server without `--mtp` answers either way, and `/metrics` has
/// nothing of drafts.
#[test]
fn a_request_that_says_mtp_off_reaches_the_model_and_changes_nothing_else() {
    let asked = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let without = asked.clone();
    let server = Server::start(Setup::default(), move |m| m.without_drafts = without);
    let body = json!({"model": MODEL, "prompt": "Kho", "max_tokens": 5});
    let ask = |headers: &[(&str, &str)]| {
        let reply = receive(send(server.at, "POST", TEXT, headers, &body.to_string()));
        (reply.status, reply.json())
    };
    let (status, plain) = ask(&[]);
    assert_eq!(status, 200);
    let text = |reply: &Value| reply["choices"][0]["text"].clone();
    for off in ["off", "OFF", " off "] {
        let (status, reply) = ask(&[("x-rllm-mtp", off)]);
        assert_eq!((status, text(&reply)), (200, text(&plain)), "{off:?}");
    }
    assert_eq!(asked.load(std::sync::atomic::Ordering::Relaxed), 3);
    assert_eq!(ask(&[("x-rllm-mtp", "on")]).0, 200);
    for bad in ["of", "no", "", "off,on"] {
        let (status, reply) = ask(&[("x-rllm-mtp", bad)]);
        assert_eq!(status, 400, "{bad:?}");
        assert!(reply.to_string().contains("x-rllm-mtp"), "{reply}");
    }
    assert_eq!(asked.load(std::sync::atomic::Ordering::Relaxed), 3);
    let metrics = server.get("/metrics").body;
    assert!(
        !metrics.contains("draft") && !metrics.contains("mtp"),
        "{metrics}"
    );
    server.stop();
}

/// The same header on every interface, streaming and not: it reaches the model, and the reply is
/// that without it; a wrong value is refused before anything is read.
#[test]
fn every_interface_hears_mtp_off_and_answers_as_without_it() {
    let asked = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let without = asked.clone();
    let setup = Setup {
        answer: CALLS,
        ..Setup::default()
    };
    let server = Server::start(setup, move |m| m.without_drafts = without);
    let count = || asked.load(std::sync::atomic::Ordering::Relaxed);
    let ask = |path: &str, body: &Value, headers: &[(&str, &str)]| {
        receive(send(server.at, "POST", path, headers, &body.to_string()))
    };
    let requests = requests();
    for (i, (path, body)) in requests.iter().enumerate() {
        let plain = said(&ask(path, body, &[]));
        assert_eq!(count(), i, "{path} without the header");
        let off = said(&ask(path, body, &[("x-rllm-mtp", "off")]));
        assert_eq!(count(), i + 1, "{path} {body}");
        assert_eq!(off, plain, "{path} {body}");
        let refused = ask(path, body, &[("x-rllm-mtp", "maybe")]);
        assert_eq!(refused.status, 400, "{path} {body}");
        assert_eq!(count(), i + 1, "{path} {body}");
    }
    let streamed = requests.iter().filter(|(_, b)| b["stream"] == true).count();
    assert!(streamed >= 4 && requests.len() - streamed >= 4);
    server.stop();
}

#[test]
fn slices_of_several_tokens_give_the_replies_of_one_token_a_step() {
    let ask = |slice: usize| {
        let setup = Setup {
            answer: CALLS,
            ..Setup::default()
        };
        let server = Server::start(setup, move |m| m.slice = slice);
        let replies: Vec<_> = requests()
            .iter()
            .map(|(path, body)| said(&server.post(path, body)))
            .collect();
        server.stop();
        replies
    };
    let one = ask(1);
    let finishes: Vec<&Value> = one
        .iter()
        .filter_map(|(r, _)| r.get(".choices[0].finish_reason"))
        .collect();
    assert!(finishes.contains(&&json!("tool_calls")), "{finishes:?}");
    assert!(finishes.contains(&&json!("length")), "{finishes:?}");
    assert!(finishes.contains(&&json!("stop")), "{finishes:?}");
    for slice in 2..=4 {
        let many = ask(slice);
        for (i, ((want, events), (got, now))) in one.iter().zip(&many).enumerate() {
            assert_eq!(got, want, "request {i} in slices of {slice}");
            if *events > 1 {
                assert!(
                    now < events,
                    "request {i}: {now} events in slices of {slice}"
                );
            }
        }
    }
}
