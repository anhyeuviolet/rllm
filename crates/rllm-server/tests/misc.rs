//! `/v1/completions` beyond the minimum, `/tokenize` and `/v1/models`, over real connections. What
//! the real vLLM said is in the folder that `RLLM_GATE` names (`tools/target/ref/run-second.sh`
//! writes it), and its tokenizer in that of `RLLM_TOKENIZER`: a test that needs them says so and
//! passes when they are missing.
#[allow(dead_code)]
mod common;

use common::*;
use rllm_server::{
    App, Config,
    engine_thread::EngineHandle,
    policy,
    request::{BUILDERS, READERS},
    serve,
};
use rllm_text::{
    chat::{Options, render_tokens},
    tokenizer::Tokenizer,
};
use serde_json::{Value, json};
use std::{
    cell::RefCell,
    io::{BufRead, BufReader, ErrorKind},
    net::{SocketAddr, TcpStream},
    path::PathBuf,
    sync::{Arc, Mutex, mpsc},
    thread::JoinHandle,
    time::{Duration, Instant},
};

const TOKENIZE: &str = "/tokenize";
const MODELS: &str = "/v1/models";

fn names(value: &Value) -> Vec<&str> {
    value
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect()
}

fn tokens(reply: &Response) -> Vec<u32> {
    let ids = reply.json()["tokens"].clone();
    serde_json::from_value(ids).unwrap()
}

/// What the error of a refused request says: status, type, param and message.
fn refused(server: &Server, path: &str, body: &str) -> (u16, String, Value, String) {
    let reply = receive(send(server.at, "POST", path, &[], body));
    let error = reply.json()["error"].clone();
    assert_eq!(
        names(&error),
        ["message", "type", "param", "code"],
        "{body}"
    );
    assert_eq!(error["code"], reply.status);
    let text = |name: &str| error[name].as_str().unwrap().to_string();
    (
        reply.status,
        text("type"),
        error["param"].clone(),
        text("message"),
    )
}

/// Counters that move when a request reaches the engine.
fn reached(server: &Server) -> u64 {
    let names = [
        "rllm:prompt_tokens_total",
        "rllm:requests_finished_total",
        "rllm:requests_failed_total",
        "rllm:requests_cancelled_total",
        "rllm:requests_rejected_total",
    ];
    names.iter().map(|name| server.metric(name)).sum()
}

// What vLLM answered.

fn read(path: &str) -> Option<Value> {
    let Some(gate) = std::env::var_os("RLLM_GATE") else {
        eprintln!("skipped: RLLM_GATE is not set");
        return None;
    };
    let file = PathBuf::from(gate).join(path);
    match std::fs::read(&file) {
        Ok(bytes) => Some(serde_json::from_slice(&bytes).unwrap()),
        Err(e) => {
            eprintln!("skipped: {}: {e}", file.display());
            None
        }
    }
}

/// The recorded call of that name, and the recorded body as JSON when it is.
fn recorded(name: &str) -> Option<(Value, String)> {
    let all = read("api/replies.json")?;
    let call = all
        .as_array()?
        .iter()
        .find(|call| call["name"] == name)?
        .clone();
    let body = call["body"].as_str()?.to_string();
    Some((call, body))
}

/// Where two answers differ in field names and their order, or in the kind of a value. A null
/// on either side says nothing: logprobs are null here and an object there.
fn differences(want: &Value, got: &Value, at: &str, out: &mut Vec<String>) {
    match (want, got) {
        (Value::Null, _) | (_, Value::Null) => {}
        (Value::Object(want), Value::Object(got)) => {
            let (a, b): (Vec<_>, Vec<_>) = (want.keys().collect(), got.keys().collect());
            if a != b {
                out.push(format!("{at}: {a:?} against {b:?}"));
            }
            for (name, value) in want {
                if let Some(other) = got.get(name) {
                    differences(value, other, &format!("{at}.{name}"), out);
                }
            }
        }
        (Value::Array(want), Value::Array(got)) => {
            if let (Some(a), Some(b)) = (want.first(), got.first()) {
                differences(a, b, &format!("{at}[0]"), out);
            }
        }
        (a, b) if std::mem::discriminant(a) != std::mem::discriminant(b) => {
            out.push(format!("{at}: {a} against {b}"));
        }
        _ => {}
    }
}

fn same_form(want: &Value, got: &Value, what: &str) {
    let mut out = Vec::new();
    differences(want, got, what, &mut out);
    assert!(out.is_empty(), "{out:#?}");
}

#[test]
fn models_have_the_fields_of_vllm() {
    let setup = Setup {
        context: 262144,
        ..Setup::default()
    };
    let server = Server::start(setup, |_| {});
    let reply = server.get(MODELS);
    assert_eq!(reply.status, 200);
    assert!(reply.head.contains("content-type: application/json\r\n"));
    let body = reply.json();
    assert_eq!(names(&body), ["object", "data"]);
    assert_eq!(body["object"], "list");
    let model = &body["data"][0];
    assert_eq!(body["data"].as_array().unwrap().len(), 1);
    let fields = [
        "id",
        "object",
        "created",
        "owned_by",
        "root",
        "parent",
        "max_model_len",
    ];
    assert_eq!(names(model)[..7], fields);
    assert_eq!(
        (&model["id"], &model["object"], &model["max_model_len"]),
        (&json!(MODEL), &json!("model"), &json!(262144))
    );
    // The values, which the comparison with the sample below does not look at. Where it differs
    // from vLLM: `root` is the name and not a path, and logprobs are not allowed.
    assert_eq!(model["owned_by"], "vllm");
    assert_eq!(model["root"], MODEL);
    assert_eq!(model["parent"], json!(null));
    let permission = &model["permission"][0];
    assert_eq!(permission["created"], model["created"]);
    assert!(permission["id"].as_str().unwrap().starts_with("modelperm-"));
    let flags = [
        ("allow_create_engine", json!(false)),
        ("allow_sampling", json!(true)),
        ("allow_logprobs", json!(false)),
        ("allow_search_indices", json!(false)),
        ("allow_view", json!(true)),
        ("allow_fine_tuning", json!(false)),
        ("organization", json!("*")),
        ("group", json!(null)),
        ("is_blocking", json!(false)),
        ("object", json!("model_permission")),
    ];
    for (name, value) in &flags {
        assert_eq!(&permission[*name], value, "{name}");
    }
    assert_eq!(permission.as_object().unwrap().len(), flags.len() + 2);
    if let Some((call, sample)) = recorded("models") {
        assert_eq!(call["status"], 200);
        let sample: Value = serde_json::from_str(&sample).unwrap();
        same_form(&sample, &body, "models");
        let (then, now) = (&sample["data"][0], model);
        assert_eq!(then["max_model_len"], now["max_model_len"]);
        assert_eq!(then["owned_by"], now["owned_by"]);
        for (name, value) in then["permission"][0].as_object().unwrap() {
            let skipped = ["id", "created", "allow_logprobs"].contains(&name.as_str());
            assert!(skipped || *value == permission[name], "{name}");
        }
    }
    assert_eq!(
        receive(send(server.at, "POST", MODELS, &[], "{}")).status,
        405
    );
    server.stop();
}

#[test]
fn tokenize_counts_a_text() {
    let server = Server::start(Setup::default(), |_| {});
    let ask = |body: Value| server.post(TOKENIZE, &body);
    let reply = ask(json!({"model": MODEL, "prompt": "ab"}));
    assert_eq!(reply.status, 200);
    assert!(reply.head.contains("content-type: application/json\r\n"));
    let body = reply.json();
    // The form of the vLLM answer, kept from memory: it was not compared with vLLM's code.
    assert_eq!(
        names(&body),
        ["count", "max_model_len", "tokens", "token_strs"]
    );
    assert_eq!(
        body,
        json!({"count": 2, "max_model_len": 4096, "tokens": [97, 98], "token_strs": null})
    );
    // An empty model is none, as for the other interfaces; another name is not there.
    assert_eq!(ask(json!({"model": "", "prompt": "ab"})).json(), body);
    assert_eq!(ask(json!({"model": " ", "prompt": "ab"})).status, 404);
    // `add_special_tokens` adds nothing to this model, and the model may be left out.
    for more in [
        json!({"add_special_tokens": true}),
        json!({"add_special_tokens": false}),
    ] {
        let body = ask(with(json!({"prompt": "ab"}), more)).json();
        assert_eq!(body["tokens"], json!([97, 98]));
    }
    // A control token in a text is one token.
    let body = ask(json!({"prompt": "a<|im_end|>b", "return_token_strs": true})).json();
    assert_eq!(body["tokens"], json!([97, 257, 98]));
    assert_eq!(body["token_strs"], json!(["a", "<|im_end|>", "b"]));
    let body = ask(json!({"prompt": "", "return_token_strs": false})).json();
    assert_eq!(
        body,
        json!({"count": 0, "max_model_len": 4096, "tokens": [], "token_strs": null})
    );
    // Longer than the context is still counted. The same text is refused as a prompt.
    let long = "a".repeat(5000);
    let body = ask(json!({"prompt": long})).json();
    assert_eq!(
        (&body["count"], &body["max_model_len"]),
        (&json!(5000), &json!(4096))
    );
    let before = reached(&server);
    assert_eq!(
        server
            .post(TEXT, &json!({"prompt": long, "max_tokens": 1}))
            .status,
        400
    );
    assert_eq!(reached(&server), before);
    server.stop();
}

fn with(mut body: Value, more: Value) -> Value {
    for (name, value) in more.as_object().unwrap() {
        body[name] = value.clone();
    }
    body
}

#[test]
fn tokenize_renders_a_chat_as_a_request_would() {
    let server = Server::start(Setup::default(), |_| {});
    let hi = json!([{"role": "user", "content": "hi"}]);
    let render = |tools: &[Value], options: &Options| {
        let messages = hi.as_array().unwrap();
        render_tokens(&tokenizer(), messages, tools, options).unwrap()
    };
    let ask = |more: Value| {
        let reply = server.post(
            TOKENIZE,
            &with(json!({"model": MODEL, "messages": hi}), more),
        );
        assert_eq!(reply.status, 200, "{}", reply.body);
        let body = reply.json();
        assert_eq!(body["count"], body["tokens"].as_array().unwrap().len());
        tokens(&reply)
    };
    let whole = render(&[], &Options::default());
    assert_eq!(ask(json!({})), whole);
    assert_eq!(ask(json!({"add_generation_prompt": true})), whole);
    let tail = ask(json!({"add_generation_prompt": false}));
    let options = Options {
        add_generation_prompt: false,
        ..Options::default()
    };
    assert_eq!(tail, render(&[], &options));
    assert!(tail.len() < whole.len() && whole.starts_with(&tail));

    let end = tokenizer().special("</think>").unwrap();
    for (more, thinks) in [
        (
            json!({"chat_template_kwargs": {"enable_thinking": false}}),
            false,
        ),
        (
            json!({"chat_template_kwargs": {"reasoning_effort": "off"}}),
            false,
        ),
        (json!({"reasoning_effort": "none"}), false),
        (
            json!({"chat_template_kwargs": {"enable_thinking": true, "reasoning_effort": "low"}}),
            true,
        ),
        (json!({"reasoning_effort": "xhigh"}), true),
    ] {
        let got = ask(more.clone());
        assert_eq!(got.last() == Some(&end), !thinks, "{more}");
        assert_ne!(got, whole, "{more}");
    }
    let low = Options {
        reasoning_effort: Some("low"),
        ..Options::default()
    };
    assert_eq!(
        ask(json!({"chat_template_kwargs": {"reasoning_effort": "low"}})),
        render(&[], &low)
    );
    // The same without the generation prompt, as `witness_api.py` asks for it.
    let both = json!({"add_generation_prompt": false, "chat_template_kwargs": {"reasoning_effort": "low"}});
    let options = Options {
        add_generation_prompt: false,
        ..low
    };
    assert_eq!(ask(both), render(&[], &options));

    let tools = json!([{"type": "function", "function": {"name": "tra_ton_kho",
        "description": "d", "parameters": {"type": "object", "properties": {}}}}]);
    let with_tools = ask(json!({"tools": tools}));
    assert_eq!(
        with_tools,
        render(tools.as_array().unwrap(), &Options::default())
    );
    assert!(with_tools.len() > whole.len());

    // A chat longer than the context is counted too.
    let words = json!([{"role": "user", "content": "x".repeat(5000)}]);
    let reply = server.post(TOKENIZE, &json!({"messages": words}));
    assert!(reply.json()["count"].as_u64().unwrap() > 5000);
    let strs = server.post(
        TOKENIZE,
        &json!({"messages": hi, "return_token_strs": true}),
    );
    let strs = strs.json()["token_strs"].as_array().unwrap().len();
    assert_eq!(strs, whole.len());
    server.stop();
}

#[test]
fn tokenize_refuses_what_it_cannot_read() {
    let server = Server::start(Setup::default(), |_| {});
    let chat = r#""messages": [{"role": "user", "content": "x"}]"#;
    let at = |param: &str| json!(param);
    for (body, status, param) in [
        ("{}".to_string(), 400, at("body")),
        (r#"{"prompt": "a", "messages": []}"#.into(), 400, at("body")),
        (r#"{"prompt": 5}"#.into(), 400, at("body.prompt")),
        (r#"{"prompt": ["a"]}"#.into(), 400, at("body.prompt")),
        (r#"{"messages": "x"}"#.into(), 400, at("body.messages")),
        (r#"{"messages": [1]}"#.into(), 400, json!(null)),
        (format!("{{{chat}, \"tools\": 1}}"), 400, at("body.tools")),
        (
            format!("{{{chat}, \"add_generation_prompt\": 0}}"),
            400,
            at("body.add_generation_prompt"),
        ),
        (
            r#"{"prompt": "a", "add_special_tokens": "yes"}"#.into(),
            400,
            at("body.add_special_tokens"),
        ),
        (
            r#"{"prompt": "a", "return_token_strs": 1}"#.into(),
            400,
            at("body.return_token_strs"),
        ),
        (
            format!("{{{chat}, \"reasoning_effort\": \"off\"}}"),
            400,
            at("body.reasoning_effort"),
        ),
        (
            format!("{{{chat}, \"reasoning_effort\": \"medium\"}}"),
            400,
            json!(null),
        ),
        (
            format!("{{{chat}, \"chat_template\": \"x\"}}"),
            400,
            at("chat_template"),
        ),
        (
            format!("{{{chat}, \"continue_final_message\": true}}"),
            400,
            at("continue_final_message"),
        ),
        (
            r#"{"prompt": "a", "model": "other"}"#.into(),
            404,
            at("model"),
        ),
        (r#"{"prompt":"#.into(), 400, at("body")),
        (String::new(), 400, at("body")),
    ] {
        let (got, _, at, message) = refused(&server, TOKENIZE, &body);
        assert_eq!(
            (got, at.clone()),
            (status, param.clone()),
            "{body}: {message}"
        );
    }
    // Not JSON, and not a POST.
    let send = |headers: &[(&str, &str)], method| {
        receive(send(
            server.at,
            method,
            TOKENIZE,
            headers,
            r#"{"prompt": "a"}"#,
        ))
        .status
    };
    assert_eq!(send(&[("content-type", "text/plain")], "POST"), 400);
    assert_eq!(send(&[], "GET"), 405);
    assert_eq!(server.metric("rllm:ignored_fields_total"), 0);
    server.stop();
}

#[test]
fn tokenize_and_models_need_the_key() {
    let setup = Setup {
        key: Some("secret"),
        ..Setup::default()
    };
    let server = Server::start(setup, |_| {});
    let body = r#"{"prompt": "a"}"#;
    for (method, path) in [("POST", TOKENIZE), ("GET", MODELS)] {
        let call = |headers: &[(&str, &str)]| receive(send(server.at, method, path, headers, body));
        for headers in [
            &[][..],
            &[("authorization", "Bearer wrong")],
            &[("x-api-key", "x")],
        ] {
            let reply = call(headers);
            assert_eq!(
                (reply.status, reply.json()),
                (401, json!({"error": "Unauthorized"}))
            );
        }
        assert_eq!(
            call(&[("authorization", "Bearer secret")]).status,
            200,
            "{path}"
        );
        assert_eq!(call(&[("x-api-key", "secret")]).status, 200, "{path}");
    }
    server.stop();
}

#[test]
fn many_long_texts_are_counted_at_once() {
    let server = Server::start(Setup::default(), |_| {});
    let long = "word ".repeat(20_000);
    let body = json!({"prompt": long}).to_string();
    let calls: Vec<_> = (0..12)
        .map(|_| {
            let (at, body) = (server.at, body.clone());
            std::thread::spawn(move || receive(send(at, "POST", TOKENIZE, &[], &body)))
        })
        .collect();
    for call in calls {
        let reply = call.join().unwrap();
        assert_eq!(
            (reply.status, reply.json()["count"].clone()),
            (200, json!(100_000))
        );
    }
    // The engine was not asked.
    assert_eq!(reached(&server), 0);
    server.stop();
}

#[test]
fn completions_take_the_fields_of_the_speed_tests_and_refuse_the_rest() {
    let server = Server::start(Setup::default(), |_| {});
    let ask = |more: Value| {
        let body = with(
            json!({"model": MODEL, "prompt": [1, 2, 3], "max_tokens": 4}),
            more,
        );
        server.post(TEXT, &body)
    };
    // As `speed.py` and `witness.py` send it, less what is refused.
    let more = json!({"temperature": 0, "min_p": 0, "top_p": 1, "top_k": 0, "seed": 3,
                      "ignore_eos": true, "add_special_tokens": false});
    let reply = ask(more);
    assert_eq!(reply.status, 200, "{}", reply.body);
    assert_eq!(reply.json()["usage"]["completion_tokens"], 4);
    for special in [true, false] {
        assert_eq!(ask(json!({"add_special_tokens": special})).status, 200);
    }
    for nothing in [
        json!({"echo": false}),
        json!({"logprobs": null}),
        json!({"best_of": 1, "n": 1}),
        json!({"user": "a", "return_tokens_as_token_ids": false}),
    ] {
        assert_eq!(ask(nothing.clone()).status, 200, "{nothing}");
    }
    assert_eq!(server.metric("rllm:ignored_fields_total"), 2);
    let (status, kind, param, _) = refused(
        &server,
        TEXT,
        &json!({"prompt": "a", "add_special_tokens": "no"}).to_string(),
    );
    assert_eq!(
        (status, kind.as_str(), param),
        (400, "Bad Request", json!("body.add_special_tokens"))
    );

    // One prompt in a list is that prompt. Two or more is a batch, which is not run.
    let usage =
        |prompt: Value| ask(json!({"prompt": prompt})).json()["usage"]["prompt_tokens"].clone();
    assert_eq!(usage(json!(["abc"])), 3);
    assert_eq!(usage(json!([[7, 8]])), 2);
    assert_eq!(usage(json!("a<|im_end|>")), 2);
    for batch in [json!(["a", "b"]), json!([[1], [2]]), json!(["a", [1]])] {
        let (status, _, param, message) = refused(
            &server,
            TEXT,
            &json!({"prompt": batch, "max_tokens": 1}).to_string(),
        );
        assert_eq!((status, param), (400, json!("body.prompt")), "{batch}");
        assert!(message.contains("only one prompt"), "{message}");
    }
    for bad in [
        json!([]),
        json!(""),
        json!([[]]),
        json!([""]),
        json!([[1.5]]),
        json!([true]),
        json!(5),
    ] {
        assert_eq!(ask(json!({"prompt": bad})).status, 400, "{bad}");
    }

    // The fields that would change the answer, by name.
    for (field, value) in [
        ("logprobs", json!(2)),
        ("logprobs", json!(0)),
        ("logprobs", json!(true)),
        ("echo", json!(true)),
        ("suffix", json!("end")),
        ("best_of", json!(2)),
        ("n", json!(2)),
        ("prompt_logprobs", json!(1)),
        ("presence_penalty", json!(0.5)),
        ("stop_token_ids", json!([5])),
    ] {
        let body = json!({"prompt": "a", "max_tokens": 1, field: value}).to_string();
        let (status, kind, param, message) = refused(&server, TEXT, &body);
        assert_eq!(
            (status, kind.as_str(), param),
            (400, "BadRequestError", json!(field)),
            "{body}"
        );
        assert!(message.contains(field), "{message}");
    }

    // `min_tokens` cannot be more than the answer may be.
    let (status, _, param, message) = refused(
        &server,
        TEXT,
        &json!({"prompt": "a", "max_tokens": 4, "min_tokens": 5}).to_string(),
    );
    assert_eq!((status, param), (400, json!(null)));
    assert_eq!(
        message,
        "min_tokens must be less than or equal to max_tokens=4, got 5."
    );
    assert_eq!(ask(json!({"min_tokens": 4})).status, 200);
    assert_eq!(ask(json!({"min_tokens": -1})).status, 400);
    let chat =
        json!({"messages": [{"role": "user", "content": "a"}], "max_tokens": 2, "min_tokens": 3});
    assert_eq!(server.post(CHAT, &chat).status, 400);
    server.stop();
}

#[test]
fn a_token_that_does_not_exist_never_reaches_the_engine() {
    let server = Server::start(Setup::default(), |_| {});
    let before = reached(&server);
    let size = tokenizer().vocab_size();
    for ids in [
        json!([1, size]),
        json!([999_999]),
        json!([-1]),
        json!([4_294_967_296_u64]),
    ] {
        let body = json!({"prompt": ids, "max_tokens": 1}).to_string();
        let (status, _, param, message) = refused(&server, TEXT, &body);
        assert_eq!(status, 400, "{ids}");
        assert!(
            param == json!("prompt") || param == json!("body.prompt"),
            "{ids}: {param}"
        );
        assert!(!message.is_empty());
    }
    assert_eq!(reached(&server), before);
    // The last token that exists does.
    let ok = json!({"prompt": [1, size - 1], "max_tokens": 1});
    assert_eq!(server.post(TEXT, &ok).status, 200);
    assert!(reached(&server) > before);
    server.stop();
}

// Against what vLLM answered.

#[test]
fn completions_have_the_form_that_vllm_gave() {
    let setup = Setup {
        answer: " Paris. The capital",
        context: 262144,
        ..Setup::default()
    };
    let server = Server::start(setup, |_| {});
    let fixed = json!({"model": MODEL, "max_tokens": 4, "temperature": 0, "seed": 1});

    // `completion_ids`, less `logprobs`, which a server with `--no-extras` refuses, as this one is
    // set up.
    if let Some((call, sample)) = recorded("completion_ids") {
        // The IDs of the real vocabulary are not all in the small one of this test.
        let mut asked: Value = call["request"].clone();
        assert_eq!(asked["logprobs"], 2);
        asked["prompt"] = json!([1, 2, 3, 4, 5]);
        let (status, _, param, _) = refused(&server, TEXT, &asked.to_string());
        assert_eq!((status, param), (400, json!("logprobs")));
        asked.as_object_mut().unwrap().remove("logprobs");
        let reply = server.post(TEXT, &asked);
        assert_eq!(reply.status, 200);
        let (want, got): (Value, Value) = (serde_json::from_str(&sample).unwrap(), reply.json());
        same_form(&want, &got, "completion_ids");
        assert_eq!(
            got["choices"][0]["finish_reason"],
            want["choices"][0]["finish_reason"]
        );
        assert_eq!(got["usage"], want["usage"]);
        assert_eq!(got["object"], want["object"]);
    }

    if let Some((call, sample)) = recorded("completion_stream") {
        let reply = server.post(TEXT, &call["request"]);
        assert_eq!(reply.status, 200);
        let events = reply.events();
        let want: Vec<Value> = sample
            .strip_suffix("data: [DONE]\n\n")
            .unwrap()
            .split_terminator("\n\n")
            .map(|e| serde_json::from_str(e.strip_prefix("data: ").unwrap()).unwrap())
            .collect();
        // The answer comes in as many slices as the engine draws: one token each here.
        same_form(&want[0], &events[0], "first event");
        let (last, usage) = (&events[events.len() - 2], &events[events.len() - 1]);
        same_form(&want[want.len() - 2], last, "last event");
        same_form(&want[want.len() - 1], usage, "usage event");
        // The prompt is a text, which this test's tokenizer cuts into bytes.
        let (got, want) = (&usage["usage"], &want[want.len() - 1]["usage"]);
        assert_eq!(got["completion_tokens"], want["completion_tokens"]);
        assert_eq!(got["prompt_tokens_details"], want["prompt_tokens_details"]);
        assert_eq!(last["choices"][0]["finish_reason"], "length");
    }

    // The same refusals and the same words.
    let too_long = json!({"model": MODEL, "max_tokens": 300000, "temperature": 0, "seed": 1,
                          "prompt": [1, 2, 3, 4, 5]});
    let reply = server.post(TEXT, &too_long);
    if let Some((call, sample)) = recorded("error_too_long") {
        assert_eq!(
            with(call["request"].clone(), json!({"prompt": [1, 2, 3, 4, 5]})),
            too_long
        );
        assert_eq!(
            (reply.status, reply.body),
            (call["status"].as_u64().unwrap() as u16, sample)
        );
    }
    assert_eq!(reply.status, 400);
    let other = server.post(TEXT, &with(fixed, json!({"prompt": "a", "model": "other"})));
    if let Some((call, sample)) = recorded("error_model") {
        assert_eq!(
            (other.status, other.body),
            (call["status"].as_u64().unwrap() as u16, sample)
        );
    }
    server.stop();
}

#[test]
fn later_replies_have_the_form_that_vllm_gave() {
    let Some(all) = read("api/replies-more.json") else {
        return;
    };
    let setup = Setup {
        answer: "Easy.</think>Hà Nội",
        context: 262144,
        ..Setup::default()
    };
    let server = Server::start(setup, |_| {});
    let real = real_tokenizer().map(Real::start);
    let mut seen = 0;
    for call in all.as_array().unwrap() {
        let (name, path) = (
            call["name"].as_str().unwrap(),
            call["path"].as_str().unwrap(),
        );
        if path == "/v1/messages" {
            continue;
        }
        seen += 1;
        let mut asked = call["request"].clone();
        if path == TEXT {
            // The IDs of the real vocabulary are not all in the small one of this test.
            asked["prompt"] = json!([1, 2, 3, 4, 5]);
        }
        let reply = server.post(path, &asked);
        let want: Value = serde_json::from_str(call["body"].as_str().unwrap()).unwrap();
        assert_eq!(call["status"], reply.status, "{name}");
        let got = reply.json();
        if reply.status != 200 {
            assert_eq!(got, want, "{name}");
            continue;
        }
        same_form(&want, &got, name);
        let finish = |body: &Value| body["choices"][0]["finish_reason"].clone();
        assert_eq!(finish(&got), finish(&want), "{name}");
        let words = |body: &Value| body["choices"][0]["message"]["reasoning"].is_string();
        assert_eq!(words(&got), words(&want), "{name}");
        // The same prompt, as far as a count can tell.
        if let (Some(real), CHAT) = (&real, path) {
            let mut counted = json!({"messages": asked["messages"]});
            if let Some(effort) = asked.get("reasoning_effort") {
                counted["reasoning_effort"] = effort.clone();
            }
            let reply = receive(send(
                real.at,
                "POST",
                "/tokenize",
                &[],
                &counted.to_string(),
            ));
            assert_eq!(
                reply.json()["count"],
                want["usage"]["prompt_tokens"],
                "{name}"
            );
        }
    }
    assert_eq!(seen, 9);
    if let Some(load) = read("api/load.json") {
        let plain = [("content-type", "text/plain")];
        let reply = receive(send(server.at, "POST", CHAT, &plain, "{}"));
        let want = &load["text_plain"];
        assert_eq!(
            (json!(reply.status), json!(reply.body)),
            (want["status"].clone(), want["body"].clone())
        );
        // Without `max_tokens` a completion ends soon, and by its limit.
        assert_eq!(load["no_limit"]["finish"], "length");
        let reply = server.post(TEXT, &json!({"prompt": "a", "ignore_eos": true}));
        assert_eq!(reply.json()["choices"][0]["finish_reason"], "length");
    }
    if let Some(real) = real {
        real.stop();
    }
    server.stop();
}

// The recorded conversations, with the real vocabulary.

struct Real {
    at: SocketAddr,
    stop: tokio::sync::oneshot::Sender<()>,
    http: JoinHandle<()>,
    handle: EngineHandle,
    engine: JoinHandle<Result<(), String>>,
}

impl Real {
    fn start(tokenizer: Arc<Tokenizer>) -> Self {
        let mut setup = Setup::default();
        let engines = engine(&mut setup, |_| {});
        let app = Arc::new(App {
            config: Config {
                model: MODEL.into(),
                context: 262144,
                max_tokens: None,
                key: None,
                ping: setup.ping,
                keep_alive: setup.keep_alive,
                responses: true,
                constrain: setup.constrain,
                extras: setup.extras,
            },
            tokenizer,
            engine: engines.handle.clone(),
            metrics: engines.metrics,
        });
        let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
        let (bound, at) = mpsc::channel();
        let http = std::thread::spawn(move || {
            let runtime = tokio::runtime::Runtime::new().unwrap();
            runtime.block_on(async {
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                bound.send(listener.local_addr().unwrap()).unwrap();
                let stop = async {
                    let _ = stopped.await;
                };
                serve(listener, app, stop, Duration::from_secs(5))
                    .await
                    .unwrap();
            });
        });
        Self {
            at: at.recv().unwrap(),
            stop,
            http,
            handle: engines.handle,
            engine: engines.thread,
        }
    }

    fn stop(self) {
        self.stop.send(()).unwrap();
        self.http.join().unwrap();
        self.handle.join(self.engine).unwrap();
    }
}

/// The conversation in the form the API takes, as `as_openai` of `witness_api.py` has it.
fn as_openai(case: &Value) -> (Vec<Value>, Vec<Value>) {
    let mut messages = case["messages"].as_array().unwrap().clone();
    for message in &mut messages {
        let message = message.as_object_mut().unwrap();
        if let Some(reasoning) = message.remove("reasoning_content") {
            message.insert("reasoning".into(), reasoning);
        }
        let calls = message.get_mut("tool_calls").and_then(Value::as_array_mut);
        for (i, call) in calls.into_iter().flatten().enumerate() {
            call.as_object_mut()
                .unwrap()
                .entry("id")
                .or_insert(json!(format!("made-{i}")));
            let arguments = &mut call["function"]["arguments"];
            // Python: `arguments if arguments and isinstance(arguments, str) else dumps(arguments or {})`
            let empty = match &*arguments {
                Value::Null => true,
                Value::String(text) => text.is_empty(),
                Value::Array(list) => list.is_empty(),
                Value::Object(map) => map.is_empty(),
                _ => false,
            };
            if empty || !arguments.is_string() {
                let given = std::mem::take(arguments);
                *arguments = json!(if empty { json!({}) } else { given }.to_string());
            }
        }
        if message["role"] == "tool" {
            message.entry("tool_call_id").or_insert(json!("unknown"));
        }
    }
    let tools = case["tools"].as_array().cloned().unwrap_or_default();
    let tools = tools.into_iter().map(|tool| {
        let tool = if tool.get("function").is_some() {
            tool
        } else {
            json!({"function": tool})
        };
        with(json!({"type": "function"}), tool)
    });
    (messages, tools.collect())
}

#[test]
fn tokenize_gives_the_ids_that_vllm_gave() {
    let Some(cases) = read("template.json") else {
        return;
    };
    let Some(recorded) = read("api/tokenize.json") else {
        return;
    };
    let Some(tokenizer) = real_tokenizer() else {
        return;
    };
    let server = Real::start(tokenizer);
    let (cases, recorded) = (
        cases["conversations"].as_array().unwrap(),
        recorded.as_array().unwrap(),
    );
    assert_eq!(cases.len(), recorded.len());
    let mut equal = 0;
    for (case, vllm) in cases.iter().zip(recorded) {
        let name = case["name"].as_str().unwrap();
        assert_eq!(vllm["name"], name);
        // The call that `main` of `witness_api.py` makes.
        let mut options = case["options"].as_object().unwrap().clone();
        let generation = options
            .remove("add_generation_prompt")
            .unwrap_or(json!(true));
        let (messages, tools) = as_openai(case);
        let mut body = json!({"model": MODEL, "messages": messages,
            "add_generation_prompt": generation, "chat_template_kwargs": options});
        if !tools.is_empty() {
            body["tools"] = json!(tools);
        }
        let reply = receive(send(server.at, "POST", TOKENIZE, &[], &body.to_string()));
        match vllm["ids"].as_array() {
            Some(want) => {
                assert_eq!(reply.status, 200, "{name}: {}", reply.body);
                let got = reply.json()["tokens"].clone();
                assert_eq!(got.as_array().unwrap(), want, "{name}");
                assert_eq!(reply.json()["count"], want.len(), "{name}");
                equal += 1;
            }
            // vLLM refused it: so must we, with the same status.
            None => assert_eq!(
                reply.status as u64,
                vllm["ids"]["status"].as_u64().unwrap(),
                "{name}"
            ),
        }
    }
    eprintln!("tokenize: {equal} of {} conversations equal", cases.len());
    assert_eq!(
        equal,
        recorded
            .iter()
            .filter(|case| case["ids"].is_array())
            .count()
    );
    // The texts of the same file, as `witness.py` sends them with `add_special_tokens` false.
    let checks = read("template.json").unwrap();
    for row in checks["texts"].as_array().unwrap() {
        let text = row["text"].as_str().unwrap();
        let body = json!({"model": MODEL, "prompt": text, "add_special_tokens": false});
        let reply = receive(send(server.at, "POST", TOKENIZE, &[], &body.to_string()));
        assert_eq!(reply.json()["tokens"], row["special"], "{text:?}");
    }
    server.stop();
}

#[test]
fn models_say_503_as_health_does() {
    // While the model loads.
    let (loaded, load) = mpsc::channel();
    let setup = Setup {
        load: Some(load),
        ..Setup::default()
    };
    let server = Server::start(setup, |_| {});
    let reply = server.get(MODELS);
    assert_eq!(
        (reply.status, reply.json()["error"]["code"].clone()),
        (503, json!(503))
    );
    assert_eq!(server.get("/health").status, 503);
    // The text needs no model.
    assert_eq!(server.post(TOKENIZE, &json!({"prompt": "a"})).status, 200);
    loaded.send(()).unwrap();
    server.wait("ready", |s| s.get(MODELS).status == 200);
    server.stop();

    // While the engine does not respond.
    let setup = Setup {
        stall: Duration::from_millis(400),
        ..Setup::default()
    };
    let server = Server::start(setup, |m| m.draw_time = Duration::from_secs(2));
    assert_eq!(server.get(MODELS).status, 200);
    let slow = server.open(TEXT, &json!({"prompt": [1, 2], "max_tokens": 2}));
    server.wait("stuck", |s| s.get("/health").status == 503);
    assert_eq!(server.get(MODELS).status, 503);
    assert_eq!(receive(slow).status, 200);
    server.wait("healthy", |s| s.get(MODELS).status == 200);
    server.stop();
}

#[test]
fn tokenize_counts_no_more_than_a_limit() {
    let server = Server::start(Setup::default(), |_| {});
    // Twice the context of 4096, but not less than 131072.
    let limit = policy::tokenize_limit(4096);
    assert_eq!(limit, 131_072);
    assert_eq!(policy::tokenize_limit(262_144), 524_288);
    let ask = |more: Value| server.post(TOKENIZE, &more);
    let at = ask(json!({"prompt": "7".repeat(limit), "return_token_strs": true}));
    assert_eq!((at.status, at.json()["count"].clone()), (200, json!(limit)));
    for body in [
        json!({"prompt": "7".repeat(limit + 1)}),
        json!({"prompt": "7".repeat(limit + 1), "return_token_strs": true}),
        json!({"messages": [{"role": "user", "content": "7".repeat(limit)}]}),
    ] {
        let (status, kind, param, message) = refused(&server, TOKENIZE, &body.to_string());
        assert_eq!(
            (status, kind.as_str(), param),
            (400, "BadRequestError", json!(null))
        );
        assert!(message.contains("131072"), "{message}");
    }
    // The limit follows the context.
    server.stop();
    let setup = Setup {
        context: 100_000,
        ..Setup::default()
    };
    let server = Server::start(setup, |_| {});
    let body = json!({"prompt": "7".repeat(200_000)});
    assert_eq!(server.post(TOKENIZE, &body).status, 200);
    let body = json!({"prompt": "7".repeat(200_001)});
    assert_eq!(server.post(TOKENIZE, &body).status, 400);
    server.stop();
}

#[test]
fn token_strs_of_a_token_that_is_not_a_whole_character() {
    let server = Server::start(Setup::default(), |_| {});
    // `ệ` is three bytes, and every byte is a token here.
    let body = json!({"prompt": "aệb", "return_token_strs": true});
    let body = server.post(TOKENIZE, &body).json();
    assert_eq!(body["tokens"], json!([97, 225, 187, 135, 98]));
    assert_eq!(
        body["token_strs"],
        json!(["a", "\u{fffd}", "\u{fffd}", "\u{fffd}", "b"])
    );
    server.stop();
}

#[test]
fn an_empty_prompt_is_refused_before_the_engine() {
    let server = Server::start(Setup::default(), |_| {});
    let before = (
        reached(&server),
        server.metric("rllm:requests_rejected_total"),
    );
    for prompt in [json!(""), json!([]), json!([[]]), json!([""])] {
        let body = json!({"prompt": prompt, "max_tokens": 1}).to_string();
        let (status, kind, param, message) = refused(&server, TEXT, &body);
        assert_eq!(
            (status, kind.as_str(), param),
            (400, "BadRequestError", json!("prompt"))
        );
        assert_eq!(
            message, "Either prompt or prompt_embeds must be provided and non-empty.",
            "{prompt}"
        );
    }
    assert_eq!(
        (
            reached(&server),
            server.metric("rllm:requests_rejected_total")
        ),
        before
    );
    server.stop();
}

#[test]
fn every_body_waits_for_a_place_to_be_read() {
    let server = Server::start(Setup::default(), |_| {});
    let runtime = tokio::runtime::Runtime::new().unwrap();
    // All the places are taken, as by long bodies. A request that is read in `blocking` waits.
    let held = runtime
        .block_on(READERS.acquire_many(policy::READERS as u32))
        .unwrap();
    let chat = json!({"messages": [{"role": "user", "content": "a"}], "max_tokens": 1});
    let calls = [
        (TOKENIZE, json!({"prompt": "a"})),
        (TEXT, json!({"prompt": "a", "max_tokens": 1})),
        (CHAT, chat),
    ];
    let mut pending: Vec<_> = calls
        .iter()
        .map(|(path, body)| (path, server.open(path, body)))
        .collect();
    for (path, reply) in &mut pending {
        reply
            .get_ref()
            .set_read_timeout(Some(Duration::from_millis(250)))
            .unwrap();
        let waiting = reply.fill_buf().map(|buffer| buffer.len());
        let kind = waiting.as_ref().map_err(|e| e.kind());
        assert!(
            matches!(kind, Err(ErrorKind::WouldBlock | ErrorKind::TimedOut)),
            "{path} was answered while every place to read was taken: {waiting:?}"
        );
    }
    drop(held);
    for (path, reply) in pending {
        reply.get_ref().set_read_timeout(None).unwrap();
        assert_eq!(receive(reply).status, 200, "{path}");
    }
    server.stop();
}

/// While the places to make a grammar are taken, requests with a schema wait for one, but no more
/// than the queue holds, and none without a schema does. One that is too long is told so at once.
#[test]
fn only_so_many_schemas_wait_to_be_prepared() {
    let setup = Setup {
        constrain: true,
        ..Setup::default()
    };
    let server = Server::start(setup, |_| {});
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let held = runtime
        .block_on(BUILDERS.acquire_many(policy::BUILDERS as u32))
        .unwrap();
    // Refused once it is prepared, so none of them reaches the queue of the engine.
    let with = |content: &str| {
        let schema = json!({"type": "integer", "multipleOf": 3});
        json!({"messages": [{"role": "user", "content": content}], "max_tokens": 1,
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "a", "schema": schema}}})
    };
    let all: Vec<_> = (0..policy::QUEUE + 5)
        .map(|_| server.open(CHAT, &with("a")))
        .collect();
    let plain = json!({"messages": [{"role": "user", "content": "a"}], "max_tokens": 1});
    assert_eq!(server.post(CHAT, &plain).status, 200);
    let long = server.post(CHAT, &with(&"a".repeat(5000)));
    assert_eq!(long.json()["error"]["param"], "input_tokens");
    // Until the five that are too many have their answers.
    let mut waiting = Vec::new();
    let mut refused = 0;
    for mut reply in all {
        let brief = Some(Duration::from_millis(20));
        reply.get_ref().set_read_timeout(brief).unwrap();
        let answered = reply.fill_buf().is_ok_and(|buffer| !buffer.is_empty());
        reply.get_ref().set_read_timeout(None).unwrap();
        match answered {
            false => waiting.push(reply),
            true => {
                let reply = receive(reply);
                assert_eq!(reply.status, 429, "{}", reply.body);
                assert!(reply.head.contains("retry-after: 5\r\n"), "{}", reply.head);
                refused += 1;
            }
        }
    }
    assert_eq!((refused, waiting.len()), (5, policy::QUEUE));
    drop(held);
    for reply in waiting {
        let reply = receive(reply);
        assert_eq!(reply.status, 400);
        assert!(reply.body.contains("multipleOf"), "{}", reply.body);
    }

    // Clients that leave while they wait give their places back, and nothing is prepared for
    // them: each of these takes most of a second.
    let held = runtime
        .block_on(BUILDERS.acquire_many(policy::BUILDERS as u32))
        .unwrap();
    let slow: Vec<_> = (0..200)
        .map(|i| json!({"type": "string", "pattern": format!("^(a|b)*a(a|b){{12}}{i}$")}))
        .collect();
    let mut body = with("a");
    body["response_format"]["json_schema"]["schema"] = json!({ "anyOf": slow });
    // How many of them have an answer, which is a 429 while nothing is prepared.
    let answered = |all: &mut [BufReader<TcpStream>]| {
        let brief = Some(Duration::from_millis(1));
        let answered = all.iter_mut().filter_map(|reply| {
            reply.get_ref().set_read_timeout(brief).unwrap();
            let answered = reply.fill_buf().is_ok_and(|buffer| !buffer.is_empty());
            answered.then_some(())
        });
        answered.count()
    };
    let line = |more: usize, body: &Value| -> Vec<_> {
        let count = policy::QUEUE + more;
        (0..count).map(|_| server.open(CHAT, body)).collect()
    };
    let gone = RefCell::new(line(1, &body));
    server.wait("all of them wait", |_| {
        answered(&mut gone.borrow_mut()) == 1
    });
    drop(gone);
    // As many again fit, and so all of those have left.
    let next = RefCell::new(Vec::new());
    // Not until patience ends: every round takes 64 ports, which Windows gives back late.
    let left = (0..20).any(|_| {
        next.take();
        std::thread::sleep(Duration::from_millis(100));
        next.replace(line(0, &with("a")));
        std::thread::sleep(Duration::from_millis(200));
        answered(&mut next.borrow_mut()) == 0
    });
    assert!(left, "clients that left still wait");
    let last = next.take().pop().unwrap();
    last.get_ref().set_read_timeout(None).unwrap();
    let begun = Instant::now();
    drop(held);
    assert!(receive(last).body.contains("multipleOf"));
    let took = begun.elapsed();
    assert!(took < Duration::from_secs(5), "{took:?}");
    server.stop();
}

#[test]
fn the_seed_reaches_the_engine() {
    let seeds = Arc::new(Mutex::new(Vec::new()));
    let shared = seeds.clone();
    let server = Server::start(Setup::default(), move |m| m.seeds = shared);
    let ask = |path: &str, more: Value| {
        let body = json!({"prompt": [1, 2], "messages": [{"role": "user", "content": "a"}],
                          "max_tokens": 1});
        let mut body = body;
        let own = if path == TEXT { "messages" } else { "prompt" };
        body.as_object_mut().unwrap().remove(own);
        assert_eq!(server.post(path, &with(body, more)).status, 200);
    };
    ask(TEXT, json!({"seed": 7}));
    ask(TEXT, json!({"seed": 7}));
    ask(TEXT, json!({"seed": 8}));
    ask(TEXT, json!({"seed": -1}));
    ask(CHAT, json!({"seed": 5}));
    ask(TEXT, json!({}));
    ask(TEXT, json!({}));
    server.stop();
    let seeds = seeds.lock().unwrap().clone();
    assert_eq!(
        seeds[..5],
        [
            "Random(7)",
            "Random(7)",
            "Random(8)",
            "Random(18446744073709551615)",
            "Random(5)"
        ]
    );
    // Without one it is drawn, and differs.
    assert!(seeds[5] != seeds[6] && !seeds[5..].contains(&"Random(7)".to_string()));
}
