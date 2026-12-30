//! A client that takes one tool call only (`parallel_tool_calls: false`, `disable_parallel_tool_use`):
//! the answer ends with the first call that is whole, and what the model would write after it is
//! never drawn. And the most `stop` strings.
#[allow(dead_code)]
mod common;

use common::*;
use serde_json::{Value, json};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering::Relaxed},
};

const MESSAGES: &str = "/v1/messages";
const RESPONSES: &str = "/v1/responses";
const HEAD: &str = "I look.</think>On it.\n\n";
const FIRST: &str = "<tool_call>\n<function=stock>\n<parameter=code>\nABC-200\n</parameter>\n\
                     </function>\n</tool_call>";
const SECOND: &str = "\n<tool_call>\n<function=stock>\n<parameter=code>\nABC-300\n</parameter>\n\
                      </function>\n</tool_call>";
/// A call that another tag ends inside its parameter.
const LEFT: &str = "<tool_call>\n<function=stock>\n<parameter=code>\nABC-100\n</function>\n\
                    </tool_call>";

fn tokens(text: &str) -> usize {
    tokenizer().encode(text, true).unwrap().len()
}

fn with(mut body: Value, more: Value) -> Value {
    let fields = body.as_object_mut().unwrap();
    fields.extend(more.as_object().unwrap().clone());
    body
}

/// The same question on every interface that has tools. `one`: only one call is taken.
fn ask(path: &str, one: bool, stream: bool) -> Value {
    let schema = json!({"type": "object", "properties": {"code": {"type": "string"}}});
    let user = json!([{"role": "user", "content": "hi"}]);
    let body = json!({"model": MODEL, "stream": stream});
    let body = match path {
        CHAT => with(
            body,
            json!({"messages": user, "chat_template_kwargs": {"enable_thinking": true},
                "tools": [{"type": "function", "function": {"name": "stock", "parameters": schema}}]}),
        ),
        MESSAGES => with(
            body,
            json!({"messages": user, "max_tokens": 2000,
                "tools": [{"name": "stock", "input_schema": schema}]}),
        ),
        _ => with(
            body,
            json!({"input": "hi", "tools": [{"type": "function", "name": "stock", "parameters": schema}]}),
        ),
    };
    match (path, one) {
        (_, false) => body,
        (MESSAGES, _) => with(
            body,
            json!({"tool_choice": {"type": "auto", "disable_parallel_tool_use": true}}),
        ),
        _ => with(body, json!({"parallel_tool_calls": false})),
    }
}

/// What a client gets, in whatever form it comes.
#[derive(Debug, Clone, PartialEq, Default)]
struct Got {
    reasoning: String,
    text: String,
    /// The code of each call.
    codes: Vec<String>,
    /// Why it ended, and the tokens of the answer.
    end: String,
    tokens: u64,
}

fn code(arguments: &str) -> String {
    let arguments: Value = serde_json::from_str(arguments).expect("a whole call");
    arguments["code"].as_str().unwrap().into()
}

fn chat(reply: &Response, stream: bool) -> Got {
    let mut got = Got::default();
    let mut calls: Vec<String> = Vec::new();
    let all = match stream {
        true => reply.events(),
        false => vec![reply.json()],
    };
    for event in &all {
        if let Some(n) = event["usage"]["completion_tokens"].as_u64() {
            got.tokens = n;
        }
        let Some(choice) = event["choices"].get(0) else {
            continue;
        };
        let said = &choice[if stream { "delta" } else { "message" }];
        got.reasoning += said["reasoning"].as_str().unwrap_or_default();
        got.text += said["content"].as_str().unwrap_or_default();
        for call in said["tool_calls"].as_array().into_iter().flatten() {
            if call.get("id").is_some() {
                calls.push(String::new());
            }
            let more = call["function"]["arguments"].as_str().unwrap_or_default();
            *calls.last_mut().unwrap() += more;
        }
        if let Some(why) = choice["finish_reason"].as_str() {
            got.end = why.into();
        }
    }
    got.codes = calls.iter().map(|call| code(call)).collect();
    got
}

fn events(reply: &Response) -> Vec<Value> {
    let data = |event: &str| {
        event
            .lines()
            .find_map(|l| l.strip_prefix("data: "))
            .map(String::from)
    };
    let events = reply.body.split_terminator("\n\n").filter_map(data);
    events
        .map(|data| serde_json::from_str(&data).unwrap())
        .collect()
}

fn messages(reply: &Response, stream: bool) -> Got {
    let mut got = Got::default();
    if !stream {
        let body = reply.json();
        for block in body["content"].as_array().unwrap() {
            got.reasoning += block["thinking"].as_str().unwrap_or_default();
            got.text += block["text"].as_str().unwrap_or_default();
            if block["type"] == "tool_use" {
                got.codes
                    .push(block["input"]["code"].as_str().unwrap().into());
            }
        }
        got.end = body["stop_reason"].as_str().unwrap().into();
        got.tokens = body["usage"]["output_tokens"].as_u64().unwrap();
        return got;
    }
    for event in events(reply) {
        let delta = &event["delta"];
        got.reasoning += delta["thinking"].as_str().unwrap_or_default();
        got.text += delta["text"].as_str().unwrap_or_default();
        // The arguments come at once.
        if let Some(whole) = delta["partial_json"]
            .as_str()
            .filter(|part| !part.is_empty())
        {
            got.codes.push(code(whole));
        }
        if let Some(why) = delta["stop_reason"].as_str() {
            got.end = why.into();
            got.tokens = event["usage"]["output_tokens"].as_u64().unwrap();
        }
    }
    got
}

fn responses(reply: &Response, stream: bool) -> Got {
    let whole = match stream {
        true => events(reply).last().unwrap()["response"].clone(),
        false => reply.json(),
    };
    let mut got = Got {
        end: whole["status"].as_str().unwrap().into(),
        tokens: whole["usage"]["output_tokens"].as_u64().unwrap(),
        ..Got::default()
    };
    for item in whole["output"].as_array().unwrap() {
        let text = item["content"][0]["text"].as_str().unwrap_or_default();
        match item["type"].as_str().unwrap() {
            "reasoning" => got.reasoning += text,
            "message" => got.text += text,
            "function_call" => {
                assert_eq!(item["status"], "completed");
                got.codes.push(code(item["arguments"].as_str().unwrap()));
            }
            other => panic!("{other}"),
        }
    }
    got
}

const PATHS: [&str; 3] = [CHAT, MESSAGES, RESPONSES];

/// Asks `path` and reads the reply. The blanks around a call depend on the form: they are cut.
fn get(server: &Server, path: &str, body: &Value) -> Got {
    let mut body = body.clone();
    let stream = body["stream"] == true;
    if stream && path == CHAT {
        body["stream_options"] = json!({"include_usage": true});
    }
    let reply = server.post(path, &body);
    assert_eq!(reply.status, 200, "{path} {}", reply.body);
    let read = match path {
        CHAT => chat,
        MESSAGES => messages,
        _ => responses,
    };
    let mut got = read(&reply, stream);
    got.text = got.text.trim_end().into();
    got
}

fn serve(answer: &str, slice: usize) -> Server {
    let setup = Setup {
        answer: answer.to_string().leak(),
        extras: Some(2),
        ..Setup::default()
    };
    Server::start(setup, move |m| m.slice = slice)
}

/// The end of an answer with calls, on this interface.
fn called(path: &str) -> &'static str {
    match path {
        CHAT => "tool_calls",
        MESSAGES => "tool_use",
        _ => "completed",
    }
}

#[test]
fn the_answer_ends_with_the_only_call_that_is_taken() {
    let until = tokens(&format!("{HEAD}{FIRST}"));
    let all = format!("{HEAD}{FIRST}{SECOND}");
    // Another call, a text, and both.
    for rest in [
        SECOND.to_string(),
        "\nNow I wait.".into(),
        format!("\nAnd one more.{SECOND}"),
    ] {
        for slice in 1..=4 {
            let server = serve(&format!("{HEAD}{FIRST}{rest}"), slice);
            for path in PATHS {
                for stream in [false, true] {
                    let got = get(&server, path, &ask(path, true, stream));
                    let want = Got {
                        reasoning: "I look.".into(),
                        text: "On it.".into(),
                        codes: vec!["ABC-200".into()],
                        end: called(path).into(),
                        tokens: until as u64,
                    };
                    assert_eq!(got, want, "{path} stream={stream} slice={slice} {rest:?}");
                }
            }
            server.stop();
        }
    }
    // Who does not ask for one gets both, and every token to the end.
    let server = serve(&all, 3);
    for path in PATHS {
        for stream in [false, true] {
            let got = get(&server, path, &ask(path, false, stream));
            assert_eq!(got.codes, ["ABC-200", "ABC-300"], "{path}");
            assert_eq!(got.tokens as usize, tokens(&all) + 1, "{path}");
        }
    }
    server.stop();
}

/// The model fails if it draws one token more.
#[test]
fn nothing_is_drawn_after_that_call() {
    let until = tokens(&format!("{HEAD}{FIRST}"));
    let setup = Setup {
        answer: format!("{HEAD}{FIRST}{SECOND}").leak(),
        ..Setup::default()
    };
    let without_drafts = Arc::<AtomicUsize>::default();
    let count = without_drafts.clone();
    let server = Server::start(setup, move |m| {
        m.fail_at = Some(until);
        m.without_drafts = count;
    });
    for path in PATHS {
        let got = get(&server, path, &ask(path, true, false));
        assert_eq!((got.codes.len(), got.tokens as usize), (1, until), "{path}");
        assert_eq!(server.post(path, &ask(path, false, false)).status, 500);
    }
    // It stays one that the model may draft for.
    assert_eq!(without_drafts.load(Relaxed), 0);
    server.wait("idle", |s| s.running() == 0);
    server.stop();
}

/// What only looks like the end of a call. The reply is then that of a client that takes them all.
#[test]
fn a_marker_that_ends_no_call_ends_nothing() {
    for answer in [
        // In the reasoning, in a text, and a call that is only spoken of.
        "I </tool_call> think.</think>Hi.",
        "I think.</think>Hi </tool_call> there.",
        "I may write <tool_call> here.</think>Hi.",
        "I may write <tool_call> or </tool_call> here.</think>Hi.",
    ] {
        for slice in [1, 4] {
            let server = serve(answer, slice);
            // The other two say that a call was left unfinished where one was opened.
            for stream in [false, true] {
                let one = get(&server, CHAT, &ask(CHAT, true, stream));
                assert_eq!(
                    one,
                    get(&server, CHAT, &ask(CHAT, false, stream)),
                    "{answer}"
                );
                assert_eq!(one.tokens as usize, tokens(answer) + 1, "{answer}");
            }
            server.stop();
        }
    }
    // In a value it is text, before a real call it changes nothing, and that one ends the answer.
    let value = FIRST.replace("ABC-200", "a</tool_call>b");
    for (before, call, wanted) in [
        ("I look.</think>", value.as_str(), "a</tool_call>b"),
        ("I </tool_call> look.</think>", FIRST, "ABC-200"),
        ("I may write <tool_call> here.</think>", FIRST, "ABC-200"),
        // As in vLLM, a call in the reasoning is one.
        ("I look.", FIRST, "ABC-200"),
    ] {
        for slice in 1..=4 {
            let server = serve(&format!("{before}{call}{SECOND}"), slice);
            for path in PATHS {
                for stream in [false, true] {
                    let got = get(&server, path, &ask(path, true, stream));
                    assert_eq!(got.codes, [wanted], "{path} {before:?}");
                    assert_eq!(got.end, called(path), "{path} {before:?}");
                    assert_eq!(got.tokens as usize, tokens(&format!("{before}{call}")));
                }
            }
            server.stop();
        }
    }
}

/// A first call that is left unfinished ends nothing: the answer goes on to its end, and every
/// interface says what it said before there was an early end. `/v1/messages` and `/v1/responses`
/// give an error, and chat, as vLLM, an answer without that call that says `stop`.
#[test]
fn a_first_call_that_is_not_whole_is_told_as_before() {
    const WHY: &str = "the model ended its answer in the middle of a tool call";
    let answer = format!("{HEAD}{LEFT}\nDone.{SECOND}");
    for slice in [1, 4] {
        let server = serve(&answer, slice);
        for stream in [false, true] {
            let mut body = ask(CHAT, true, stream);
            if stream {
                body["stream_options"] = json!({"include_usage": true});
            }
            let reply = server.post(CHAT, &body);
            assert!(!reply.body.contains("ABC-300"));
            let last = match stream {
                true => reply.events(),
                false => vec![reply.json()],
            };
            let ends = |e: &Value| e["choices"][0]["finish_reason"].as_str().map(String::from);
            assert_eq!(last.iter().find_map(ends).unwrap(), "stop");
            let used = &last.last().unwrap()["usage"]["completion_tokens"];
            assert_eq!(*used, tokens(&answer) + 1);
            let part = if stream { "delta" } else { "message" };
            let text = |e: &Value| e["choices"][0][part]["content"].as_str().map(String::from);
            let text: String = last.iter().filter_map(text).collect();
            assert!(text.contains("Done."), "{text:?}");

            for path in [MESSAGES, RESPONSES] {
                let reply = server.post(path, &ask(path, true, stream));
                assert_eq!(reply.status, if stream { 200 } else { 500 }, "{path}");
                assert!(reply.body.contains(WHY), "{path} {}", reply.body);
            }
        }
        server.stop();
    }
    // One that never had a name. The next is the first that a client can get, and as before chat
    // gives it and says `stop`, and the others give the error.
    let answer = format!("{HEAD}<tool_call>\n{{\"name\": 1}}\n</tool_call>\n{FIRST}{SECOND}");
    let server = serve(&answer, 1);
    let got = get(&server, CHAT, &ask(CHAT, true, false));
    assert_eq!(
        (got.codes, got.end.as_str()),
        (vec!["ABC-200".into()], "stop")
    );
    for path in [MESSAGES, RESPONSES] {
        let reply = server.post(path, &ask(path, true, false));
        assert_eq!(
            (reply.status, reply.body.contains(WHY)),
            (500, true),
            "{path}"
        );
    }
    server.stop();
}

/// As a stop string: whatever `min_tokens` and `ignore_eos` say, and before `max_tokens`.
#[test]
fn it_ends_as_a_stop_string_does() {
    let until = tokens(&format!("{HEAD}{FIRST}"));
    let server = serve(&format!("{HEAD}{FIRST}{SECOND}"), 3);
    let chat = |more: Value| get(&server, CHAT, &with(ask(CHAT, true, false), more));
    let plain = chat(json!({}));
    for more in [
        json!({"min_tokens": 500, "max_tokens": 600}),
        json!({"ignore_eos": true, "max_tokens": 600}),
        json!({"max_tokens": until}),
        json!({"stop": ["ABC-300"]}),
    ] {
        assert_eq!(chat(more.clone()), plain, "{more}");
    }
    let short = chat(json!({"max_tokens": until - 1}));
    assert_eq!((short.end.as_str(), short.codes.len()), ("length", 1));
    // Every token of the answer has its score, the last one too, and there are no others.
    let body = with(ask(CHAT, true, false), json!({"logprobs": true}));
    let body = server.post(CHAT, &body).json();
    let scores = body["choices"][0]["logprobs"]["content"]
        .as_array()
        .unwrap();
    assert_eq!(
        (scores.len(), &body["usage"]["completion_tokens"]),
        (until, &json!(until))
    );
    server.stop();
}

/// A whole call without its `</tool_call>`: the next control token ends the answer, or its own end.
#[test]
fn a_whole_call_that_is_not_closed_ends_at_the_next_marker() {
    let open = FIRST.strip_suffix("\n</tool_call>").unwrap();
    let another = "\n<function=stock>\n</function>\n</tool_call>";
    for (answer, until) in [
        // The model ends its answer, begins another call, or puts two in one.
        (
            format!("{HEAD}{open}"),
            tokens(&format!("{HEAD}{open}")) + 1,
        ),
        (
            format!("{HEAD}{open}{SECOND}"),
            tokens(&format!("{HEAD}{open}\n<tool_call>")),
        ),
        (
            format!("{HEAD}{open}{another}{SECOND}"),
            tokens(&format!("{HEAD}{open}{another}")),
        ),
    ] {
        for slice in [1, 4] {
            let server = serve(&answer, slice);
            for path in PATHS {
                for stream in [false, true] {
                    let got = get(&server, path, &ask(path, true, stream));
                    assert_eq!(got.codes, ["ABC-200"], "{path} {answer:?}");
                    assert_eq!(got.end, called(path), "{path} {answer:?}");
                    assert_eq!(got.tokens as usize, until, "{path} {answer:?}");
                }
            }
            server.stop();
        }
    }
}

/// More than four `stop` strings are refused where vLLM refuses them, with the type and the field
/// that it gives.
#[test]
fn at_most_four_stop_strings() {
    let server = Server::start(Setup::default(), |_| {});
    let text = json!({"model": MODEL, "prompt": "hi", "max_tokens": 5});
    for (path, body) in [
        (CHAT, ask(CHAT, false, false)),
        (RESPONSES, ask(RESPONSES, false, false)),
        (TEXT, text),
    ] {
        let stop = |n: usize| (0..n).map(|i| format!("zz{i}")).collect::<Vec<_>>();
        for fine in [json!(stop(4)), json!([]), json!("zz"), json!(null)] {
            let reply = server.post(path, &with(body.clone(), json!({"stop": fine})));
            assert_eq!(reply.status, 200, "{path} {}", reply.body);
        }
        for stream in [false, true] {
            let body = with(body.clone(), json!({"stop": stop(5), "stream": stream}));
            let reply = server.post(path, &body);
            let error = &reply.json()["error"];
            assert_eq!(
                (reply.status, &error["type"], &error["param"]),
                (400, &json!("Bad Request"), &json!("body.stop")),
                "{path}"
            );
            let words = "List should have at most 4 items after validation, not 5";
            assert!(error["message"].as_str().unwrap().contains(words));
        }
    }
    server.stop();
}
