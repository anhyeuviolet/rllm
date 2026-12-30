//! `logprobs`, the penalties, `n` and the limit of the reasoning over HTTP. The model is the
//! scripted one, whose logits say its script: 8 for the next token of it, 7.5 for the token after
//! that one, 0 for all others. Scores, penalties and forced tokens go through the code of the
//! runtime.
#[allow(dead_code)]
mod common;

use common::*;
use serde_json::{Value, json};
use std::{
    io::BufRead,
    sync::{Arc, Mutex, atomic::Ordering::Relaxed},
};

const MESSAGES: &str = "/v1/messages";
const ANSWER: &str = "Let me see.</think>Xin chào, ệ và 🙂.";

fn setup() -> Setup {
    Setup {
        sessions: 4,
        extras: Some(4),
        constrain: true,
        ..Setup::default()
    }
}
fn with(mut body: Value, more: Value) -> Value {
    for (name, value) in more.as_object().unwrap() {
        body[name] = value.clone();
    }
    body
}
fn chat(more: Value) -> Value {
    let hi = json!([{"role": "user", "content": "hi"}]);
    with(json!({"model": MODEL, "messages": hi}), more)
}
fn text(more: Value) -> Value {
    with(
        json!({"model": MODEL, "prompt": "a", "max_tokens": 100}),
        more,
    )
}
fn message(more: Value) -> Value {
    with(chat(json!({"max_tokens": 3000})), more)
}

/// The bytes of all tokens of a list of `logprobs` of a chat.
fn bytes(content: &[Value]) -> Vec<u8> {
    let all = content.iter().flat_map(|one| {
        let bytes = one["bytes"].as_array().unwrap().iter();
        bytes.map(|b| b.as_u64().unwrap() as u8)
    });
    all.collect()
}

/// Every token has its score, those of the reasoning and the end too, and the numbers are those
/// of the logits.
#[test]
fn a_chat_has_the_scores_of_all_its_tokens() {
    let server = Server::start(setup(), |_| {});
    let vocab = tokenizer().vocab_size() as f64;
    let sum = 8f64.exp() + 7.5f64.exp() + (vocab - 2.);
    let ask = json!({"logprobs": true, "top_logprobs": 3, "temperature": 0});
    let whole = server.post(CHAT, &chat(ask.clone()));
    assert_eq!(whole.status, 200, "{}", whole.body);
    let choice = &whole.json()["choices"][0];
    let content = choice["logprobs"]["content"].as_array().unwrap();
    let said = String::from_utf8(bytes(content)).unwrap();
    assert_eq!(said, format!("{ANSWER}<|im_end|>"));
    assert_eq!(
        whole.json()["usage"]["completion_tokens"],
        content.len(),
        "one for each token"
    );
    for one in content {
        let top = one["top_logprobs"].as_array().unwrap();
        assert_eq!(top.len(), 3);
        for name in ["token", "logprob", "bytes"] {
            assert_eq!(one[name], top[0][name], "the drawn one is the first");
        }
        for (i, logit) in [8., 7.5, 0.].into_iter().enumerate() {
            let wanted = logit - sum.ln();
            let got = top[i]["logprob"].as_f64().unwrap();
            assert!((got - wanted).abs() < 1e-4, "{got} for {wanted}");
        }
    }
    // `ệ` is several tokens here, one for each byte: the text comes with the last.
    let split = content.iter().filter(|one| one["token"] == "");
    assert!(split.count() > 0);
    let tokens: String = content
        .iter()
        .filter_map(|one| one["token"].as_str())
        .collect();
    assert_eq!(tokens, said);

    // The same in a stream, however the tokens come.
    let stream = server.post(CHAT, &chat(with(ask, json!({"stream": true}))));
    let events = stream.events();
    let mut all = Vec::new();
    for event in &events {
        let logprobs = &event["choices"][0]["logprobs"];
        all.extend(
            logprobs["content"]
                .as_array()
                .into_iter()
                .flatten()
                .cloned(),
        );
    }
    assert_eq!(all, *content);

    // Without `top_logprobs` only the drawn ones; without `logprobs` null.
    let some = server.post(CHAT, &chat(json!({"logprobs": true})));
    let one = some.json()["choices"][0]["logprobs"]["content"][0].clone();
    assert_eq!(one["top_logprobs"], json!([]));
    let none = server.post(CHAT, &chat(json!({"logprobs": false})));
    assert_eq!(none.json()["choices"][0]["logprobs"], Value::Null);
    assert_eq!(server.metric("rllm:extras_requests_total"), 3);
    server.stop();
}

#[test]
fn a_completion_has_its_scores_in_lists() {
    let server = Server::start(setup(), |_| {});
    for stream in [false, true] {
        let body = text(json!({"logprobs": 2, "stream": stream, "temperature": 0}));
        let reply = server.post(TEXT, &body);
        assert_eq!(reply.status, 200, "{}", reply.body);
        let choices: Vec<Value> = match stream {
            true => reply
                .events()
                .iter()
                .map(|e| e["choices"][0].clone())
                .collect(),
            false => vec![reply.json()["choices"][0].clone()],
        };
        let list = |name: &str| -> Vec<Value> {
            let all = choices
                .iter()
                .filter_map(|c| c["logprobs"][name].as_array());
            all.flatten().cloned().collect()
        };
        let (tokens, scores) = (list("tokens"), list("token_logprobs"));
        let (offsets, top) = (list("text_offset"), list("top_logprobs"));
        assert!(tokens.len() > 5 && tokens.len() == scores.len());
        assert!(offsets.len() == tokens.len() && top.len() == tokens.len());
        let mut at = 0;
        for i in 0..tokens.len() {
            assert_eq!(offsets[i], at, "in characters, {i}");
            at += tokens[i].as_str().unwrap().chars().count();
            let of = top[i].as_object().unwrap();
            assert!((1..=3).contains(&of.len()));
            assert_eq!(of[tokens[i].as_str().unwrap()], scores[i]);
        }
        let said: String = tokens.iter().filter_map(Value::as_str).collect();
        assert_eq!(said, "Xin chào, ệ và 🙂.<|im_end|>");
    }
    // 0 is the drawn token alone.
    let reply = server.post(TEXT, &text(json!({"logprobs": 0})));
    let logprobs = &reply.json()["choices"][0]["logprobs"];
    assert_eq!(logprobs["top_logprobs"][0].as_object().unwrap().len(), 1);
    server.stop();
}

/// With a call and with a form: the scores are of what the model wrote, tags and all.
#[test]
fn scores_beside_calls_and_forms() {
    let call = "Hm.</think><tool_call>\n<function=now>\n</function>\n</tool_call>";
    let setup = Setup {
        answer: call,
        ..setup()
    };
    let server = Server::start(setup, |_| {});
    let tools = json!([{"type": "function", "function": {"name": "now",
        "parameters": {"type": "object", "properties": {}}}}]);
    let ask = json!({"tools": tools, "logprobs": true, "top_logprobs": 1});
    for more in [json!({}), json!({"tool_choice": "required"})] {
        for stream in [false, true] {
            let body = with(
                chat(with(ask.clone(), more.clone())),
                json!({"stream": stream}),
            );
            let reply = server.post(CHAT, &body);
            let (key, choices): (_, Vec<Value>) = match stream {
                false => ("message", vec![reply.json()["choices"][0].clone()]),
                true => {
                    let events = reply.events();
                    (
                        "delta",
                        events.iter().map(|e| e["choices"][0].clone()).collect(),
                    )
                }
            };
            let content = choices.iter();
            let content = content.filter_map(|c| c["logprobs"]["content"].as_array());
            let content: Vec<Value> = content.flatten().cloned().collect();
            let said = String::from_utf8(bytes(&content)).unwrap();
            assert_eq!(said, format!("{call}<|im_end|>"));
            let calls = |c: &&Value| c[key]["tool_calls"][0]["function"]["name"] == "now";
            assert_eq!(choices.iter().filter(calls).count(), 1);
        }
    }
    // What may not come has no chance and is not listed. The chances of the others sum to one.
    let form = json!({"response_format": {"type": "json_object"}, "logprobs": true,
        "top_logprobs": 20, "seed": 3, "reasoning_effort": "none"});
    let reply = server.post(CHAT, &chat(form));
    let content = reply.json()["choices"][0]["logprobs"]["content"].clone();
    for one in content.as_array().unwrap() {
        assert!(one["logprob"].as_f64().unwrap() > -20., "{one}");
    }
    let first = content[0]["top_logprobs"].as_array().unwrap();
    let chance: f64 = first
        .iter()
        .map(|t| t["logprob"].as_f64().unwrap().exp())
        .sum();
    assert!(
        (chance - 1.).abs() < 1e-3,
        "only `{{` and few more may come: {chance}"
    );
    assert!(first.len() < 20, "no others are made up");
    server.stop();
}

/// The script says a token again and again. A penalty above the distance to the next likeliest
/// makes the model say that one in between.
#[test]
fn penalties_change_what_is_drawn() {
    let setup = Setup {
        answer: "</think>aaaaaa",
        ..setup()
    };
    let server = Server::start(setup, |_| {});
    let say = |more: Value| {
        let reply = server.post(TEXT, &text(with(json!({"temperature": 0}), more)));
        assert_eq!(reply.status, 200, "{}", reply.body);
        reply.json()["choices"][0]["text"]
            .as_str()
            .unwrap()
            .to_string()
    };
    assert_eq!(say(json!({})), "aaaaaa");
    // 0.4 is less than the distance of 0.5. 0.6 is more, but once both are there they are as far
    // from each other as before.
    assert_eq!(say(json!({"presence_penalty": 0.4})), "aaaaaa");
    assert_eq!(say(json!({"presence_penalty": 0.6})), "abaaaa");
    // By how often: 0.3 is not enough the first time.
    assert_eq!(say(json!({"frequency_penalty": 0.3})), "aababa");
    // The prompt is `a`, which only this one counts: 8 / 1.1 is less than 7.5.
    assert_eq!(say(json!({"repetition_penalty": 1.1})), "baaaaa");
    // Below zero they make it likelier, here of what is the likeliest anyway.
    assert_eq!(say(json!({"presence_penalty": -2})), "aaaaaa");
    // Those of the scores are the ones before any penalty.
    let body = text(json!({"presence_penalty": 0.6, "logprobs": 1, "temperature": 0}));
    let scores = server.post(TEXT, &body).json()["choices"][0]["logprobs"].clone();
    assert_eq!(scores["tokens"][1], "b");
    let (a, b) = (&scores["token_logprobs"][0], &scores["token_logprobs"][1]);
    let apart = a.as_f64().unwrap() - b.as_f64().unwrap();
    assert!((apart - 0.5).abs() < 1e-4, "{apart}");
    server.stop();
}

/// Each of the answers of `n` is the one of a request of its own with the seed that is as much
/// higher.
#[test]
fn several_answers_are_those_of_as_many_requests() {
    let seeds: Arc<Mutex<Vec<String>>> = Arc::default();
    let seen = seeds.clone();
    let server = Server::start(setup(), move |m| m.seeds = seen);
    let form = json!({"response_format": {"type": "json_object"}, "max_tokens": 1500});
    for (path, body) in [(CHAT, chat(form.clone())), (TEXT, text(form))] {
        seeds.lock().unwrap().clear();
        let ask = |more: Value| server.post(path, &with(body.clone(), more));
        let several = ask(json!({"n": 3, "seed": 7})).json();
        let mut started = seeds.lock().unwrap().clone();
        started.sort();
        let choices = several["choices"].as_array().unwrap();
        assert_eq!(choices.len(), 3);
        let mut tokens = 0;
        seeds.lock().unwrap().clear();
        for (i, choice) in choices.iter().enumerate() {
            assert_eq!(choice["index"], i);
            let one = ask(json!({"seed": 7 + i})).json();
            let mut wanted = one["choices"][0].clone();
            wanted["index"] = json!(i);
            assert_eq!(*choice, wanted, "{path} {i}");
            tokens += one["usage"]["completion_tokens"].as_u64().unwrap();
            assert_eq!(
                several["usage"]["prompt_tokens"],
                one["usage"]["prompt_tokens"]
            );
        }
        assert!(choices[0] != choices[1]);
        let mut wanted = seeds.lock().unwrap().clone();
        wanted.sort();
        assert_eq!(started, wanted);
        assert_eq!(several["usage"]["completion_tokens"], tokens);

        // The same in a stream, where the choices come in any order, each to its end.
        let more = json!({"n": 3, "seed": 7, "stream": true,
            "stream_options": {"include_usage": true}});
        let events = ask(more).events();
        let mut texts = vec![String::new(); 3];
        let mut ends = vec![0; 3];
        for event in &events {
            for choice in event["choices"].as_array().unwrap() {
                let i = choice["index"].as_u64().unwrap() as usize;
                assert_eq!(ends[i], 0, "nothing after its end");
                let more = match path {
                    CHAT => &choice["delta"]["content"],
                    _ => &choice["text"],
                };
                texts[i] += more.as_str().unwrap_or_default();
                ends[i] += usize::from(!choice["finish_reason"].is_null());
            }
        }
        assert_eq!(ends, [1; 3]);
        for (i, choice) in choices.iter().enumerate() {
            let wanted = match path {
                CHAT => &choice["message"]["content"],
                _ => &choice["text"],
            };
            assert_eq!(texts[i], *wanted, "{path} {i}");
        }
        let last = events.last().unwrap();
        assert_eq!(last["choices"], json!([]));
        assert_eq!(last["usage"]["completion_tokens"], tokens);
        assert_eq!(events.iter().filter(|e| !e["usage"].is_null()).count(), 1);
    }
    server.stop();
}

/// The client that leaves ends all of them, and so does one that fails.
#[test]
fn several_answers_end_together() {
    let server = Server::start(setup(), |m| {
        m.draw_time = std::time::Duration::from_millis(2);
        m.then(&tokenizer(), &"một hai ba ".repeat(300));
    });
    server.post(CHAT, &chat(json!({})));
    let long = json!({"n": 3, "stream": true, "max_tokens": 3000});
    let mut stream = server.open(CHAT, &chat(long));
    let mut line = String::new();
    stream.read_line(&mut line).unwrap();
    server.wait("three run", |s| s.running() == 3);
    drop(stream);
    server.wait("none is left", |s| s.running() == 0);
    server.stop();

    let server = Server::start(setup(), |m| m.fail_at = Some(4));
    let whole = server.post(CHAT, &chat(json!({"n": 2})));
    assert_eq!(whole.status, 500, "{}", whole.body);
    let stream = server.post(CHAT, &chat(json!({"n": 2, "stream": true})));
    let events = stream.events();
    let failed = events.iter().filter(|e| !e["error"].is_null()).count();
    assert_eq!(
        (failed, events.last().unwrap()["error"].is_null()),
        (1, false)
    );
    server.stop();
}

/// The reasoning ends at the limit, and the answer goes on.
#[test]
fn the_reasoning_ends_at_its_limit() {
    let without = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let seen = without.clone();
    let reasoning = "x".repeat(2000);
    let answer: &'static str = Box::leak(format!("{reasoning}</think>Done.").into_boxed_str());
    let server = Server::start(Setup { answer, ..setup() }, move |m| {
        m.without_drafts = seen;
        m.slice = 7;
    });
    // One token for each byte.
    for (limit, wanted) in [
        (0, 0),
        (1, 1),
        (5, 5),
        (50, 50),
        (1999, 1999),
        (2000, 2000),
        (9999, 2000),
    ] {
        let body = chat(json!({"thinking_token_budget": limit}));
        let reply = server.post(CHAT, &body).json();
        let said = &reply["choices"][0]["message"];
        let got = said["reasoning"].as_str().unwrap_or_default().len();
        assert_eq!(got, wanted, "{limit}");
        assert_eq!(said["content"], "Done.", "{limit}");
    }
    for value in [json!(-1), json!(null)] {
        let reply = server.post(CHAT, &chat(json!({"thinking_token_budget": value})));
        let said = &reply.json()["choices"][0]["message"];
        assert_eq!(said["reasoning"].as_str().unwrap().len(), 2000);
    }
    // Where nothing is reasoned nothing is forced.
    let body = chat(json!({"thinking_token_budget": 0, "reasoning_effort": "none"}));
    let reply = server.post(CHAT, &body).json();
    assert_eq!(reply["choices"][0]["message"]["content"], "Done.");

    // `/v1/messages`, whole and in a stream.
    let think = |more: Value| message(json!({"thinking": with(json!({"type": "enabled"}), more)}));
    for (body, wanted) in [
        (think(json!({"budget_tokens": 1024})), 1024),
        (think(json!({"budget_tokens": 1500})), 1500),
        // Taken here, a 400 of vLLM: one that `max_tokens` ends first, and none at all.
        (think(json!({"budget_tokens": 5000})), 2000),
        (think(json!({})), 2000),
        (
            message(json!({"thinking": {"type": "adaptive", "budget_tokens": 5}})),
            2000,
        ),
    ] {
        let reply = server.post(MESSAGES, &body).json();
        let blocks = &reply["content"];
        assert_eq!(
            blocks[0]["thinking"].as_str().unwrap().len(),
            wanted,
            "{body}"
        );
        assert_eq!(blocks[1]["text"], "Done.");
        assert_eq!(reply["stop_reason"], "end_turn");
        let stream = server.post(MESSAGES, &with(body, json!({"stream": true})));
        let events = stream.body.lines().filter_map(|l| l.strip_prefix("data: "));
        let thought = events.map(|event| {
            let event: Value = serde_json::from_str(event).unwrap();
            event["delta"]["thinking"].as_str().map_or(0, str::len)
        });
        assert_eq!(thought.sum::<usize>(), wanted);
    }
    // All of these kept their drafts.
    assert_eq!(without.load(Relaxed), 0);
    let other = chat(json!({"thinking_token_budget": 5, "logprobs": true}));
    let reply = server.post(CHAT, &other).json();
    assert_eq!(reply["choices"][0]["message"]["reasoning"], "xxxxx");
    assert_eq!(without.load(Relaxed), 1);
    server.stop();
}

/// The words of vLLM, and nothing is ignored in silence.
#[test]
fn what_cannot_be_taken_is_refused_and_named() {
    let server = Server::start(setup(), |_| {});
    let refused = |path: &str, body: Value, part: &str| {
        let reply = server.post(path, &body);
        assert_eq!(reply.status, 400, "{body}: {}", reply.body);
        let message = reply.json()["error"]["message"]
            .as_str()
            .unwrap()
            .to_string();
        assert!(message.contains(part), "{message}");
    };
    for (more, part) in [
        (json!({"top_logprobs": 2}), "`logprobs` must be set to true"),
        (
            json!({"logprobs": true, "top_logprobs": 21}),
            "logprobs of 21, which is greater than max allowed: 20",
        ),
        (
            json!({"logprobs": true, "top_logprobs": -1}),
            "greater than max allowed: 20",
        ),
        (
            json!({"logprobs": true, "top_logprobs": -2}),
            "must be a positive value or -1",
        ),
        (json!({"logprobs": 1.5}), "logprobs"),
        (
            json!({"presence_penalty": 2.1}),
            "presence_penalty must be in [-2, 2], got 2.1.",
        ),
        (
            json!({"frequency_penalty": -3}),
            "frequency_penalty must be in [-2, 2], got -3.0.",
        ),
        (
            json!({"repetition_penalty": 0}),
            "repetition_penalty must be greater than zero, got 0.0.",
        ),
        (json!({"n": 0}), "n must be at least 1, got 0."),
        (json!({"n": 5}), "n must be at most 4, got 5."),
        (
            json!({"n": 2, "temperature": 0}),
            "n must be 1 when using greedy sampling, got 2.",
        ),
        (json!({"best_of": 2}), "best_of"),
        (
            json!({"thinking_token_budget": -2}),
            "must be a non-negative integer or -1",
        ),
        (
            json!({"thinking_token_budget": 1.5}),
            "must be a non-negative integer or -1",
        ),
        (
            json!({"thinking_token_budget": true}),
            "must be a non-negative integer or -1",
        ),
    ] {
        refused(CHAT, chat(more), part);
    }
    refused(
        TEXT,
        text(json!({"logprobs": 21})),
        "greater than max allowed: 20",
    );
    refused(
        TEXT,
        text(json!({"logprobs": -2})),
        "must be a positive value or -1",
    );
    refused(TEXT, text(json!({"n": 5})), "n must be at most 4");
    for budget in [json!(1023), json!(0), json!(-1), json!("a")] {
        let thinking = json!({"thinking": {"type": "enabled", "budget_tokens": budget}});
        let part = if budget == "a" {
            "budget_tokens"
        } else {
            "greater than or equal to 1024"
        };
        refused(MESSAGES, message(thinking.clone()), part);
        // What only changes the answer is no error where there is none.
        let count = "/v1/messages/count_tokens";
        assert_eq!(server.post(count, &message(thinking)).status, 200);
    }
    server.stop();
}

/// The flag off is the server of before.
#[test]
fn without_the_flag_the_fields_are_refused_as_before() {
    let server = Server::start(Setup::default(), |_| {});
    for more in [
        json!({"logprobs": true}),
        json!({"presence_penalty": 0.5}),
        json!({"repetition_penalty": 1.1}),
        json!({"n": 2}),
        json!({"thinking_token_budget": 5}),
    ] {
        let name = more.as_object().unwrap().keys().next().unwrap().clone();
        let reply = server.post(CHAT, &chat(more));
        assert_eq!(reply.status, 400, "{name}");
        let wanted = format!("`{name}` is not supported with this value");
        assert_eq!(reply.json()["error"]["message"], wanted);
    }
    let thinking = json!({"thinking": {"type": "enabled", "budget_tokens": 5}});
    assert_eq!(server.post(MESSAGES, &message(thinking)).status, 200);
    assert!(!server.get("/metrics").body.contains("extras"));
    let models = server.get("/v1/models").json();
    assert_eq!(models["data"][0]["permission"][0]["allow_logprobs"], false);
    server.stop();
    let server = Server::start(setup(), |_| {});
    let models = server.get("/v1/models").json();
    assert_eq!(models["data"][0]["permission"][0]["allow_logprobs"], true);
    server.stop();
}

/// Every answer is a request of its own in `/metrics`, with the prompt. `usage` has that once.
#[test]
fn several_answers_count_as_several_requests_in_the_metrics() {
    let server = Server::start(setup(), |_| {});
    let usage = server.post(CHAT, &chat(json!({"n": 3}))).json()["usage"].clone();
    let prompt = usage["prompt_tokens"].as_u64().unwrap();
    server.wait("three ended", |s| {
        s.metric("rllm:requests_finished_total") == 3
    });
    assert_eq!(server.metric("rllm:prompt_tokens_total"), 3 * prompt);
    let drawn = usage["completion_tokens"].as_u64().unwrap();
    assert_eq!(server.metric("rllm:generated_tokens_total"), drawn);
    // It asks nothing of the draws.
    assert!(!server.get("/metrics").body.contains("extras_requests"));
    server.stop();
}

/// Whatever a server without these fields and without forms takes, which has them as values that
/// ask for nothing, is taken with them too, and switches nothing on. Every field of both against
/// every small value, on every interface.
#[test]
fn what_was_taken_before_the_fields_is_taken_with_them() {
    const RESPONSES: &str = "/v1/responses";
    let old = Setup {
        extras: None,
        constrain: false,
        ..setup()
    };
    let without = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let seen = without.clone();
    let old = Server::start(old, |_| {});
    let new = Server::start(setup(), move |m| m.without_drafts = seen);
    let small = [
        json!(null),
        json!(false),
        json!(true),
        json!(0),
        json!(0.0),
        json!(-0.0),
        json!(1),
        json!(1.0),
        json!(-1),
        json!(""),
        json!("0"),
        json!("1"),
        json!([]),
    ];
    let objects = [
        json!(null),
        json!(false),
        json!([]),
        json!({}),
        json!({"type": "text"}),
        json!({"type": "text", "schema": null}),
        json!("auto"),
        json!("none"),
        json!({"type": "auto"}),
        json!({"type": "none"}),
        json!({"type": "disabled", "budget_tokens": 0}),
        json!({"type": "adaptive", "budget_tokens": 0}),
        json!({"type": "enabled", "budget_tokens": null}),
        json!({"type": "enabled"}),
        json!({"format": null}),
        json!({"format": {"type": "text"}}),
    ];
    let input = json!({"model": MODEL, "input": "hi", "max_output_tokens": 100});
    let mut taken = 0;
    for (path, body) in [
        (CHAT, chat(json!({}))),
        (TEXT, text(json!({}))),
        (MESSAGES, message(json!({}))),
        (RESPONSES, input),
    ] {
        for (name, values) in [
            ("logprobs", &small[..]),
            ("top_logprobs", &small),
            ("presence_penalty", &small),
            ("frequency_penalty", &small),
            ("repetition_penalty", &small),
            ("n", &small),
            ("thinking_token_budget", &small),
            ("thinking", &objects),
            ("response_format", &objects),
            ("tool_choice", &objects),
            ("text", &objects),
            ("include", &objects),
        ] {
            for value in values {
                let body = with(body.clone(), json!({(name): value}));
                if old.post(path, &body).status != 200 {
                    continue;
                }
                taken += 1;
                let reply = new.post(path, &body);
                assert_eq!(reply.status, 200, "{path} {name} {value}: {}", reply.body);
            }
        }
    }
    println!("TAKEN {taken}");
    assert!(taken > 150, "{taken}");
    assert_eq!(without.load(Relaxed), 0);
    let metrics = new.get("/metrics").body;
    assert!(!metrics.contains("extras") && !metrics.contains("formed"));
    old.stop();
    new.stop();
}

/// Values that ask for nothing are a request of before, which keeps its drafts and its path.
#[test]
fn values_that_ask_for_nothing_change_nothing() {
    let without = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let seen = without.clone();
    let server = Server::start(setup(), move |m| m.without_drafts = seen);
    let nothing = json!({"logprobs": false, "top_logprobs": 0, "presence_penalty": 0,
        "frequency_penalty": 0.0, "repetition_penalty": 1, "n": 1, "thinking_token_budget": null});
    let plain = said(&server.post(CHAT, &chat(json!({}))));
    assert_eq!(said(&server.post(CHAT, &chat(nothing))).0, plain.0);
    assert_eq!(without.load(Relaxed), 0);
    assert!(!server.get("/metrics").body.contains("extras"));
    server.stop();
}

/// A model that cannot steer refuses these too, and serves the rest.
#[test]
fn without_the_kernel_they_get_a_503() {
    let mut setup = setup();
    let engines = engine(&mut setup, |_| {});
    let failed = rllm_runtime::RuntimeError::Invalid("no kernel".into());
    rllm_server::constrain::prepared(&engines.metrics, Err(failed));
    let server = Server::over(setup, tokenizer(), engines);
    server.wait("ready", |s| s.get("/health").status == 200);
    for more in [
        json!({"logprobs": true}),
        json!({"presence_penalty": 0.5}),
        json!({"thinking_token_budget": 5}),
    ] {
        assert_eq!(server.post(CHAT, &chat(more)).status, 503);
    }
    assert_eq!(server.post(CHAT, &chat(json!({"n": 2}))).status, 200);
    server.stop();
}
