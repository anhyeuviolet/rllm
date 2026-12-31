//! The server over real connections, with a scripted model instead of a GPU.
mod common;

use common::*;
use rllm_runtime::model::PrefixStats;
use rllm_server::{
    engine_thread::Output,
    request::{Prompt, Request, Thinking},
};
use rllm_text::sampler::Sampling;
use serde_json::{Value, json};
use std::{
    io::{BufRead, Write},
    net::TcpStream,
    sync::{atomic::Ordering::Relaxed, mpsc},
    time::{Duration, Instant},
};

const REASONING: &str = "Let me see.";
const CONTENT: &str = "Xin chào, ệ và 🙂.";

fn ask(more: Value) -> Value {
    with(
        json!({"model": MODEL, "messages": [{"role": "user", "content": "hi"}]}),
        more,
    )
}
fn text(more: Value) -> Value {
    with(
        json!({"model": MODEL, "prompt": [1, 2, 3, 4, 5], "max_tokens": 1000}),
        more,
    )
}
fn with(mut body: Value, more: Value) -> Value {
    for (name, value) in more.as_object().unwrap() {
        body[name] = value.clone();
    }
    body
}
/// The names of the fields of an object, in order.
fn names(value: &Value) -> Vec<&str> {
    value
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect()
}
fn joined(events: &[Value], field: &str) -> String {
    let deltas = events.iter().flat_map(|e| e["choices"].as_array().unwrap());
    deltas.filter_map(|c| c["delta"][field].as_str()).collect()
}

#[test]
fn a_whole_answer_has_the_fields_of_vllm() {
    let server = Server::start(Setup::default(), |_| {});
    let reply = server.post(CHAT, &ask(json!({})));
    assert_eq!(reply.status, 200);
    assert!(reply.head.contains("content-type: application/json\r\n"));
    let body = reply.json();
    assert_eq!(
        names(&body),
        [
            "id",
            "object",
            "created",
            "model",
            "choices",
            "service_tier",
            "system_fingerprint",
            "usage",
            "prompt_logprobs",
            "prompt_token_ids",
            "prompt_text",
            "kv_transfer_params",
            "ec_transfer_params",
            "metrics"
        ]
    );
    assert!(body["id"].as_str().unwrap().starts_with("chatcmpl-"));
    assert_eq!(
        (&body["object"], &body["model"]),
        (&json!("chat.completion"), &json!(MODEL))
    );
    let choice = &body["choices"][0];
    assert_eq!(
        choice["message"],
        json!({"role": "assistant", "content": CONTENT, "refusal": null, "audio": null,
               "function_call": null, "reasoning": REASONING})
    );
    assert_eq!(
        (&choice["finish_reason"], &choice["stop_reason"]),
        (&json!("stop"), &json!(null))
    );
    // One token per byte, `</think>` and the end token.
    let drawn = REASONING.len() + CONTENT.len() + 2;
    let usage = &body["usage"];
    let prompt = usage["prompt_tokens"].as_u64().unwrap();
    assert_eq!(
        *usage,
        json!({"prompt_tokens": prompt, "total_tokens": prompt + drawn as u64,
               "completion_tokens": drawn,
               "prompt_tokens_details": {"cached_tokens": 0, "created_cache_tokens": 0,
                                         "multimodal_tokens": null},
               "completion_tokens_details": {"reasoning_tokens": REASONING.len()}})
    );

    // Cut off inside the reasoning, there is no content.
    let body = server
        .post(
            CHAT,
            &ask(json!({"max_completion_tokens": 3, "max_tokens": 9})),
        )
        .json();
    let choice = &body["choices"][0];
    assert_eq!(choice["message"]["content"], Value::Null);
    assert_eq!(choice["message"]["reasoning"], "Let");
    assert_eq!(choice["finish_reason"], "length");
    assert_eq!(
        body["usage"]["completion_tokens_details"]["reasoning_tokens"],
        3
    );
    server.stop();
}

#[test]
fn a_stream_gives_the_same_answer_in_pieces() {
    for slice in 1..=4 {
        let server = Server::start(Setup::default(), move |m| {
            m.slice = slice;
            m.cached = 7;
        });
        let body = ask(json!({"stream": true, "stream_options": {"include_usage": true}}));
        let events = server.post(CHAT, &body).events();
        assert_eq!(
            events[0]["choices"][0]["delta"],
            json!({"role": "assistant", "content": ""})
        );
        assert_eq!(joined(&events, "reasoning"), REASONING);
        assert_eq!(joined(&events, "content"), CONTENT);
        let (usage, rest) = events.split_last().unwrap();
        assert_eq!(
            names(usage),
            [
                "id",
                "object",
                "created",
                "model",
                "choices",
                "usage",
                "system_fingerprint"
            ]
        );
        assert_eq!(usage["choices"], json!([]));
        assert_eq!(
            usage["usage"]["completion_tokens"],
            REASONING.len() + CONTENT.len() + 2
        );
        assert_eq!(usage["usage"]["prompt_tokens_details"]["cached_tokens"], 7);
        for event in rest {
            assert!(event.get("usage").is_none());
            assert_eq!(event["object"], "chat.completion.chunk");
            assert_eq!(event["id"], usage["id"]);
        }
        let ends: Vec<_> = rest
            .iter()
            .map(|e| &e["choices"][0]["finish_reason"])
            .collect();
        assert!(ends[..ends.len() - 1].iter().all(|end| end.is_null()));
        assert_eq!(*ends[ends.len() - 1], "stop");
        // The last text ends the answer if the end token came with it, else an empty delta does.
        let last = &rest[rest.len() - 1]["choices"][0]["delta"];
        match slice {
            1 => assert_eq!(*last, json!({})),
            4 => assert_eq!(names(last), ["content"]),
            _ => {}
        }

        let events = server.post(CHAT, &ask(json!({"stream": true}))).events();
        let last = events.last().unwrap();
        assert_eq!(last["choices"][0]["finish_reason"], "stop");
        assert!(last["system_fingerprint"].is_string());
        server.stop();
    }
}

#[test]
fn completions_give_one_event_per_slice() {
    let setup = Setup {
        answer: "ệ🙂",
        ..Setup::default()
    };
    let server = Server::start(setup, |_| {});
    let body = server.post(TEXT, &text(json!({}))).json();
    assert_eq!(body["choices"][0]["text"], "ệ🙂");
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    assert_eq!(body["object"], "text_completion");
    assert_eq!(body["usage"]["prompt_tokens"], 5);
    assert_eq!(body["usage"]["completion_tokens"], 8);

    // As the speed tests ask. End tokens count, but they are not text.
    let more = json!({"max_tokens": 20, "ignore_eos": true, "stream": true,
                      "stream_options": {"include_usage": true}});
    let events = server.post(TEXT, &text(more)).events();
    let (usage, rest) = events.split_last().unwrap();
    assert_eq!(rest.len(), 20);
    let all: String = rest
        .iter()
        .map(|e| e["choices"][0]["text"].as_str().unwrap())
        .collect();
    assert_eq!(all, "ệ🙂");
    assert_eq!(rest[19]["choices"][0]["finish_reason"], "length");
    assert_eq!(
        usage["usage"],
        json!({"prompt_tokens": 5, "total_tokens": 25, "completion_tokens": 20,
               "prompt_tokens_details": {"cached_tokens": 0}})
    );
    // An end token before `min_tokens` others does not end the answer.
    for (min, drawn) in [(7, 8), (8, 9), (12, 13)] {
        let body = server.post(TEXT, &text(json!({"min_tokens": min}))).json();
        assert_eq!(body["usage"]["completion_tokens"], drawn);
    }
    // Without `max_tokens` it is 16, and a text is a prompt too.
    let body = json!({"prompt": "a<|im_end|>", "ignore_eos": true});
    let usage = &server.post(TEXT, &body).json()["usage"];
    assert_eq!(
        (&usage["prompt_tokens"], &usage["completion_tokens"]),
        (&json!(2), &json!(16))
    );
    server.stop();
}

#[test]
fn a_stop_string_is_found_across_tokens_and_slices() {
    for slice in 1..=4 {
        let server = Server::start(Setup::default(), move |m| m.slice = slice);
        let off = json!({"reasoning_effort": "none", "stop": ["zzz", "chào, ệ"]});
        for stream in [false, true] {
            let body = with(ask(off.clone()), json!({"stream": stream}));
            let reply = server.post(CHAT, &body);
            let (content, choice) = if stream {
                let events = reply.events();
                let last = events.last().unwrap()["choices"][0].clone();
                (joined(&events, "content"), last)
            } else {
                let body = reply.json();
                assert_eq!(body["usage"]["completion_tokens"], "Xin chào, ệ".len());
                let content = body["choices"][0]["message"]["content"].as_str().unwrap();
                (content.to_string(), body["choices"][0].clone())
            };
            assert_eq!(content, "Xin ");
            assert_eq!(choice["finish_reason"], "stop");
            assert_eq!(choice["stop_reason"], "chào, ệ");
        }
        // Also inside the reasoning, and text held back for nothing is shown.
        let body = server.post(CHAT, &ask(json!({"stop": "me"}))).json();
        assert_eq!(body["choices"][0]["message"]["reasoning"], "Let ");
        let body = server.post(CHAT, &ask(json!({"stop": "see.X"}))).json();
        assert_eq!(body["choices"][0]["message"]["reasoning"], REASONING);
        assert_eq!(body["choices"][0]["stop_reason"], Value::Null);
        server.stop();
    }
}

#[test]
fn the_start_is_heard_before_the_first_text() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap();
    for (slice, chunk) in [(1, 100), (4, 100), (4, 2)] {
        let engines = engine(&mut Setup::default(), move |m| {
            m.slice = slice;
            m.chunk = chunk;
            m.cached = 3;
        });
        let request = |max_tokens| Request {
            prompt: Prompt::ids(&tokenizer(), vec![1; 5]).unwrap(),
            max_tokens,
            sampling: Sampling::default(),
            seed: 0,
            stop: Vec::new(),
            ignore_eos: false,
            min_tokens: 0,
            form: None,
            one_call: false,
            extras: Default::default(),
            penalties: None,
        };
        // With one token the request starts, draws and ends in a single step.
        for max_tokens in [1, 6] {
            runtime.block_on(async {
                while engines.handle.check().is_err() {
                    std::thread::yield_now();
                }
                let mut heard = engines.handle.submit(request(max_tokens)).await.unwrap();
                let first = heard.next().await.unwrap();
                assert!(matches!(first, Output::Started { cached: 3 }), "{first:?}");
                let mut drawn = 0;
                while drawn == 0 {
                    let Output::Slice(slice) = heard.next().await.unwrap() else {
                        panic!("started twice");
                    };
                    drawn = slice.end.map_or(0, |end| end.completion_tokens);
                }
                assert_eq!(drawn, max_tokens);
            });
        }
        engines.handle.shutdown();
        engines.thread.join().unwrap().unwrap();
        assert_eq!(engines.left.recv().unwrap(), (0, 0));
        assert_eq!(engines.metrics.finished.load(Relaxed), 2);
    }
}

#[test]
fn a_client_that_leaves_cancels_its_request() {
    let setup = Setup {
        sessions: 1,
        ..Setup::default()
    };
    let server = Server::start(setup, |m| {
        m.chunk = 1;
        m.read_time = Duration::from_millis(10);
        m.draw_time = Duration::from_millis(10);
    });
    // Each of these would take 20 seconds to end by itself.
    let reads = text(json!({"prompt": vec![1; 2000], "max_tokens": 1}));
    let draws = text(json!({"ignore_eos": true, "max_tokens": 2000}));
    for stream in [false, true] {
        let stream = json!({"stream": stream});
        let cancelled = server.metric("rllm:requests_cancelled_total");
        // While its prompt is read, with another one in the queue that leaves first.
        let reading = server.open(TEXT, &with(reads.clone(), stream.clone()));
        server.wait("running", |s| s.running() == 1);
        let waiting = server.open(TEXT, &with(draws.clone(), stream.clone()));
        server.wait("waiting", |s| s.waiting() == 1);
        drop(waiting);
        server.wait("the queue is empty", |s| s.waiting() == 0);
        assert_eq!(server.running(), 1);
        drop(reading);
        server.wait("idle", |s| s.running() == 0);
        // While it draws.
        let mut drawing = server.open(TEXT, &with(draws.clone(), stream.clone()));
        if stream["stream"] == true {
            let mut line = String::new();
            while !line.starts_with("data: ") {
                line.clear();
                drawing.read_line(&mut line).unwrap();
            }
        } else {
            std::thread::sleep(Duration::from_millis(200));
            assert_eq!(server.running(), 1);
        }
        let left = Instant::now();
        drop(drawing);
        server.wait("idle", |s| s.running() == 0);
        assert!(left.elapsed() < Duration::from_secs(1));
        assert_eq!(
            server.metric("rllm:requests_cancelled_total"),
            cancelled + 3
        );
    }
    // The only slot is free again.
    assert_eq!(
        server.post(TEXT, &text(json!({"max_tokens": 1}))).status,
        200
    );
    server.stop();
}

/// The bytes of a stream with nothing in them that differs from one request to the next.
fn steady(body: &str) -> String {
    let events = body.split_inclusive("\n\n").map(|event| {
        let json = (event.strip_prefix("data: ")).and_then(|data| serde_json::from_str(data).ok());
        let Some(mut json) = json else {
            return event.to_string();
        };
        let fields: &mut Value = &mut json;
        (fields["id"], fields["created"]) = (json!("id"), json!(0));
        format!("data: {json}\n\n")
    });
    events.collect()
}

/// While a prompt waits or is read, a stream says a comment now and then, if it is asked to, and
/// not a byte more. Without the comments it is the stream of a server that says none.
#[test]
fn a_silent_stream_is_kept_alive_by_comments() {
    const ALIVE: &str = ": keep-alive\n\n";
    let bodies = [
        (CHAT, ask(json!({"stream": true}))),
        (
            CHAT,
            ask(json!({"stream": true, "stream_options": {"include_usage": true}})),
        ),
        (TEXT, text(json!({"stream": true}))),
    ];
    let streams = |keep_alive: Duration| {
        let setup = Setup {
            sessions: 1,
            keep_alive,
            ..Setup::default()
        };
        let server = Server::start(setup, |m| {
            m.chunk = 2;
            m.read_time = Duration::from_millis(80);
            m.draw_time = Duration::from_millis(2);
        });
        let all = bodies.each_ref().map(|(path, body)| {
            // The first one runs, and the second one waits for it.
            let long = text(json!({"ignore_eos": true, "max_tokens": 3000}));
            let first = server.open(TEXT, &long);
            server.wait("running", |s| s.running() == 1);
            let second = server.open(path, body);
            server.wait("waiting", |s| s.waiting() == 1);
            std::thread::sleep(Duration::from_millis(200));
            drop(first);
            let reply = receive(second);
            assert_eq!(reply.status, 200);
            assert!(reply.head.contains("text/event-stream; charset=utf-8"));
            reply.body
        });
        server.stop();
        all
    };
    let silent = streams(Duration::ZERO);
    let alive = streams(Duration::from_millis(30));
    for (silent, alive) in silent.iter().zip(&alive) {
        assert!(silent.starts_with("data: "), "{silent}");
        assert!(!silent.contains("keep-alive"));
        assert!(alive.starts_with(&ALIVE.repeat(3)), "{alive}");
        assert_eq!(steady(&alive.replace(ALIVE, "")), steady(silent));
    }
}

/// Text that comes is sign enough, a failure still ends the stream as it did, and a client that
/// leaves between two comments ends its request.
#[test]
fn comments_change_nothing_else_of_a_stream() {
    let setup = |keep_alive| Setup {
        sessions: 1,
        keep_alive,
        ..Setup::default()
    };
    let server = Server::start(setup(Duration::from_secs(1)), |m| {
        m.draw_time = Duration::from_millis(40);
    });
    let since = Instant::now();
    let reply = server.post(CHAT, &ask(json!({"stream": true})));
    assert!(since.elapsed() > Duration::from_secs(1));
    assert!(!reply.body.contains("keep-alive"), "{}", reply.body);
    server.stop();

    let late = Setup {
        timeout: Some(Duration::from_millis(400)),
        ..setup(Duration::from_millis(50))
    };
    let server = Server::start(late, |m| {
        m.chunk = 1;
        m.read_time = Duration::from_millis(10);
    });
    let long = json!({"prompt": vec![1; 2000], "stream": true});
    let reply = server.post(TEXT, &text(long.clone()));
    let said = reply.body.replace(": keep-alive\n\n", "");
    assert!(reply.body.starts_with(": keep-alive\n\n"), "{}", reply.body);
    let error = said.strip_suffix("data: [DONE]\n\n").expect("an end");
    let error: Value = serde_json::from_str(error.strip_prefix("data: ").unwrap()).unwrap();
    assert!(!error["error"].is_null(), "{error}");
    server.stop();

    let server = Server::start(setup(Duration::from_millis(50)), |m| {
        m.chunk = 1;
        m.read_time = Duration::from_millis(10);
    });
    for (path, body) in [
        (TEXT, text(long)),
        (
            CHAT,
            ask(
                json!({"stream": true, "messages": [{"role": "user", "content": "x".repeat(2000)}]}),
            ),
        ),
    ] {
        let mut stream = server.open(path, &body);
        let mut line = String::new();
        while !line.starts_with(": keep-alive") {
            line.clear();
            stream.read_line(&mut line).unwrap();
        }
        assert_eq!(server.running(), 1);
        let left = Instant::now();
        drop(stream);
        server.wait("idle", |s| s.running() == 0);
        assert!(left.elapsed() < Duration::from_secs(1));
    }
    server.stop();
}

/// The tokens of a call that the client does not get come as items without text. They are no sign for
/// the client, so they do not put the comment off: silence counts from what it last heard.
#[test]
fn tokens_that_say_nothing_do_not_put_a_comment_off() {
    let setup = Setup {
        answer: CALLS,
        sessions: 1,
        keep_alive: Duration::from_millis(300),
        ..Setup::default()
    };
    // Far less than the 300 ms between two tokens, and some 150 of them in the two calls.
    let server = Server::start(setup, |m| m.draw_time = Duration::from_millis(15));
    let tool = json!({"type": "function", "function": {"name": "stock", "parameters": {}}});
    let body = json!({"stream": true, "tools": [tool], "tool_choice": "none"});
    let reply = server.post(CHAT, &ask(body));
    assert_eq!(reply.status, 200, "{}", reply.body);
    // All but the calls comes a token at a time, so that no comment is due there.
    let comments = reply.body.matches(": keep-alive\n\n").count();
    assert!(comments > 1, "{}", reply.body);
    assert!(!reply.body.contains("ABC"), "{}", reply.body);
    server.stop();
}

#[test]
fn the_usage_of_every_interface_counts_what_was_kept() {
    for cached in [0, 4] {
        let server = Server::start(Setup::default(), move |m| m.cached = cached);
        let openai = |usage: &Value, prompt: usize| {
            assert_eq!(usage["prompt_tokens"], prompt);
            assert_eq!(usage["prompt_tokens_details"]["cached_tokens"], cached);
        };
        let stream = json!({"stream": true, "stream_options": {"include_usage": true}});
        let last = |events: Vec<Value>| events.last().unwrap()["usage"].clone();
        // The scripted model knows nothing of templates, so any prompt will do.
        let body = ask(json!({"max_tokens": 3}));
        let usage = server.post(CHAT, &body).json()["usage"].clone();
        let prompt = usage["prompt_tokens"].as_u64().unwrap() as usize;
        openai(&usage, prompt);
        let reply = server.post(CHAT, &with(body, stream.clone()));
        openai(&last(reply.events()), prompt);
        let body = text(json!({"max_tokens": 3}));
        openai(&server.post(TEXT, &body).json()["usage"], 5);
        openai(&last(server.post(TEXT, &with(body, stream)).events()), 5);

        let anthropic = |usage: &Value| {
            assert_eq!(usage["input_tokens"], prompt - cached);
            assert_eq!(usage["cache_read_input_tokens"], cached);
            assert_eq!(usage["cache_creation_input_tokens"], 0);
        };
        let body = ask(json!({"max_tokens": 3}));
        anthropic(&server.post("/v1/messages", &body).json()["usage"]);
        let reply = server.post("/v1/messages", &with(body, json!({"stream": true})));
        let data = reply.body.lines().filter_map(|l| l.strip_prefix("data: "));
        let events: Vec<Value> = data.map(|d| serde_json::from_str(d).unwrap()).collect();
        let of = |kind| events.iter().find(|e| e["type"] == kind).unwrap();
        anthropic(&of("message_start")["message"]["usage"]);
        anthropic(&of("message_delta")["usage"]);
        assert_eq!(server.metric("rllm:cached_tokens_total"), 6 * cached as u64);
        server.stop();
    }
}

#[test]
fn the_metrics_follow_the_memory_of_the_model() {
    let (send, hear) = mpsc::channel();
    let server = Server::start(Setup::default(), move |m| {
        m.draw_time = Duration::from_millis(5);
        m.cached = 2;
        let mut kept = PrefixStats::default();
        kept.store.bytes = 1 << 33;
        kept.store.blocks = 200;
        m.prefixes = Some(kept);
        send.send(m.rests.clone()).unwrap();
    });
    let rests = hear.recv().unwrap();
    let pages = |name| server.metric(&format!("rllm:kv_pages_{name}"));
    let kept = |name| server.metric(&format!("rllm:prefix_cache_{name}"));
    let used = || server.number("vllm:kv_cache_usage_perc").unwrap();
    // There before the first request: a script takes no line for another server.
    assert_eq!((pages("used"), pages("total"), used()), (0, 2 * 4096, 0.));
    assert_eq!(
        (kept("bytes"), kept("blocks"), kept("failed")),
        (1 << 33, 200, 0)
    );
    let rested = rests.load(Relaxed);
    assert!(rested > 0);

    let request = server.open(TEXT, &text(json!({"ignore_eos": true, "max_tokens": 2000})));
    server.wait("some tokens", |_| pages("used") > 20);
    // One page a token. The last one is never read back.
    assert_eq!(pages("reserved"), 5 + 2000 - 1);
    let share = used();
    assert!(share > 20. / 8192. && share < 1., "{share}");
    assert_eq!((kept("prompts_total"), kept("hits_total")), (1, 1));
    assert_eq!(kept("hit_tokens_total"), 2);
    assert_eq!(rests.load(Relaxed), rested, "there was work");
    drop(request);
    server.wait("the pages", |_| used() == 0.);
    assert_eq!(pages("reserved"), 0);
    assert!(pages("peak") > 20);
    server.wait("the rest", |_| rests.load(Relaxed) > rested);
    server.stop();

    // Nothing is said of kept prefixes when none are.
    let server = Server::start(Setup::default(), |_| {});
    assert!(server.number("rllm:prefix_cache_bytes").is_none());
    assert_eq!(server.metric("rllm:kv_pages_total"), 2 * 4096);
    server.stop();
}

#[test]
fn a_request_that_never_fits_is_refused_at_once() {
    let server = Server::start(Setup::default(), |m| {
        m.tokens = 1000;
        m.draw_time = Duration::from_millis(5);
    });
    // Also while another one runs, behind which it must not wait.
    let other = server.open(TEXT, &text(json!({"ignore_eos": true, "max_tokens": 900})));
    server.wait("running", |s| s.running() == 1);
    // The second one says no limit, so it may fill the context.
    for (path, body) in [
        (TEXT, text(json!({"max_tokens": 997}))),
        (CHAT, ask(json!({}))),
    ] {
        for stream in [false, true] {
            let reply = server.post(path, &with(body.clone(), json!({"stream": stream})));
            assert_eq!(reply.status, 400, "{}", reply.body);
            assert!(reply.body.contains("more memory than this server has"));
        }
    }
    assert_eq!((server.running(), server.waiting()), (1, 0));
    assert_eq!(server.metric("rllm:requests_rejected_total"), 4);
    drop(other);
    let body = text(json!({"max_tokens": 996}));
    assert_eq!(server.post(TEXT, &body).status, 200);
    server.stop();
}

#[test]
fn an_answer_without_a_limit_may_be_given_one() {
    for (most, full) in [(None, true), (Some(100), false), (Some(9999), true)] {
        let setup = Setup {
            max_tokens: most,
            ..Setup::default()
        };
        let server = Server::start(setup, |m| m.draw_time = Duration::from_millis(5));
        let one = server.post(CHAT, &ask(json!({"max_tokens": 1}))).json();
        let prompt = one["usage"]["prompt_tokens"].as_u64().unwrap();
        let endless = ask(json!({"ignore_eos": true}));
        let request = server.open(CHAT, &endless);
        server.wait("running", |s| s.metric("rllm:kv_pages_used") > 0);
        let reserved = if full { 4095 } else { prompt + 99 };
        assert_eq!(server.metric("rllm:kv_pages_reserved"), reserved);
        drop(request);
        // One that says so may have more.
        let request = server.open(CHAT, &with(endless, json!({"max_tokens": 200})));
        let reserved = |s: &Server| s.metric("rllm:kv_pages_reserved");
        server.wait("the other", |s| reserved(s) == prompt + 199);
        drop(request);
        server.stop();
    }
}

#[test]
fn only_health_and_metrics_are_open_without_the_key() {
    let setup = Setup {
        key: Some("secret"),
        ..Setup::default()
    };
    let server = Server::start(setup, |_| {});
    let body = ask(json!({"max_tokens": 1})).to_string();
    let call =
        |path, headers: &[(&str, &str)]| receive(send(server.at, "POST", path, headers, &body));
    for path in [CHAT, TEXT] {
        for headers in [
            &[][..],
            &[("authorization", "Bearer wrong")],
            &[("x-api-key", "wrong")],
        ] {
            let reply = call(path, headers);
            assert_eq!(
                (reply.status, reply.json()),
                (401, json!({"error": "Unauthorized"}))
            );
        }
    }
    assert_eq!(
        call(CHAT, &[("authorization", "Bearer secret")]).status,
        200
    );
    assert_eq!(call(CHAT, &[("x-api-key", "secret")]).status, 200);
    let health = server.get("/health");
    // It says what the second card is doing.
    let body = (health.status, health.body.as_str());
    assert_eq!(body, (200, "{\"front\":\"off\"}"));
    let metrics = server.get("/metrics");
    let line = format!("vllm:num_preemptions_total{{engine=\"0\",model_name=\"{MODEL}\"}} 0\n");
    assert!(metrics.status == 200 && metrics.body.contains(&line));
    server.stop();
}

/// Sends the head of a request without a key, and waits, as a client may that sends the body
/// on its own.
fn refused(server: &Server, length: &str) -> TcpStream {
    let mut stream = TcpStream::connect(server.at).unwrap();
    let head = format!("POST {CHAT} HTTP/1.1\r\nhost: test\r\n{length}\r\n\r\n");
    stream.write_all(head.as_bytes()).unwrap();
    std::thread::sleep(Duration::from_millis(20));
    stream
}

#[test]
fn a_client_without_the_key_hears_so_after_its_body() {
    let setup = Setup {
        key: Some("secret"),
        ..Setup::default()
    };
    let server = Server::start(setup, |_| {});
    let answer = |stream: TcpStream| {
        let reply = receive(std::io::BufReader::new(stream));
        assert_eq!(
            (reply.status, reply.json()),
            (401, json!({"error": "Unauthorized"}))
        );
    };
    let body = vec![b'x'; 2 << 20];
    for _ in 0..20 {
        let length = format!("content-length: {}\r\nconnection: close", body.len());
        let mut stream = refused(&server, &length);
        for piece in body.chunks(1 << 18) {
            stream.write_all(piece).expect("the server still reads");
        }
        answer(stream);
    }

    // Nobody without the key holds the server up: not with a body that never comes,
    let limit = rllm_server::policy::REFUSED;
    let since = Instant::now();
    answer(refused(&server, "content-length: 100\r\nconnection: close"));
    let took = since.elapsed();
    assert!(took >= limit && took < 2 * limit, "{took:?}");
    // not with one that is too long for anyone,
    let long = rllm_server::policy::MAX_BODY + 1;
    let since = Instant::now();
    answer(refused(
        &server,
        &format!("content-length: {long}\r\nconnection: close"),
    ));
    // and who asks first is told first.
    answer(refused(
        &server,
        "content-length: 100\r\nexpect: 100-continue\r\nconnection: close",
    ));
    assert!(since.elapsed() < limit / 2);
    // Nor with one that has no end.
    let mut stream = refused(&server, "transfer-encoding: chunked");
    stream.set_write_timeout(Some(2 * limit)).unwrap();
    let mut piece = b"100000\r\n".to_vec();
    piece.resize(piece.len() + (1 << 20), b'x');
    piece.extend(b"\r\n");
    let since = Instant::now();
    let sent = (0..4096).take_while(|_| stream.write_all(&piece).is_ok());
    assert!(sent.count() < 4096, "all 4 GiB were read");
    assert!(since.elapsed() < 2 * limit, "{:?}", since.elapsed());
    server.stop();
}

#[test]
fn every_route_but_two_needs_the_key() {
    let mut setup = Setup {
        key: Some("secret"),
        ..Setup::default()
    };
    // What the server has, read from what the router prints: also routes added later.
    let engines = engine(&mut setup, |_| {});
    let app = rllm_server::App {
        config: rllm_server::Config {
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
        tokenizer: tokenizer(),
        engine: engines.handle.clone(),
        metrics: engines.metrics.clone(),
    };
    let printed = format!("{:?}", rllm_server::router(app.into()));
    engines.handle.shutdown();
    engines.handle.join(engines.thread).unwrap();
    let (routes, _) = printed.split_once("fallback_router").unwrap();
    let paths: std::collections::BTreeSet<_> = routes
        .split('"')
        .filter(|path| path.starts_with('/') && !path.contains("__private"))
        .collect();
    for known in [CHAT, TEXT, "/health", "/metrics"] {
        assert!(paths.contains(known), "{known} is not in {printed}");
    }
    let server = Server::start(setup, |_| {});
    for path in paths {
        let ask = |method| receive(send(server.at, method, path, &[], "{}")).status;
        let mut all: Vec<_> = ["GET", "POST", "PUT", "DELETE"].map(ask).into();
        // A method that a route does not have is refused without asking for the key.
        all.retain(|&status| status != 405);
        let open = ["/health", "/metrics"].contains(&path);
        let right = all.iter().all(|&status| (status != 401) == open);
        assert!(right && !all.is_empty(), "{path}: {all:?}");
    }
    server.stop();
}

#[test]
fn a_body_must_say_that_it_is_json() {
    let server = Server::start(Setup::default(), |_| {});
    for (path, body) in [(CHAT, ask(json!({}))), (TEXT, text(json!({})))] {
        let body = body.to_string();
        let send = |kind| {
            receive(send(
                server.at,
                "POST",
                path,
                &[("content-type", kind)],
                &body,
            ))
        };
        for kind in ["application/json", "Application/JSON; charset=utf-8"] {
            assert_eq!(send(kind).status, 200, "{kind}");
        }
        for kind in [
            "",
            "text/plain",
            "application/jsonx",
            "application/x-www-form-urlencoded",
        ] {
            let reply = send(kind);
            let message = "1 validation error:\n  Unsupported Media Type: Only \
                           'application/json' is allowed";
            let error = json!({"error": {"message": message, "type": "Bad Request",
                                         "param": null, "code": 400}});
            assert_eq!((reply.status, reply.json()), (400, error), "{kind}");
        }
    }
    server.stop();
}

#[test]
fn bad_requests_are_refused_as_vllm_does() {
    let server = Server::start(Setup::default(), |_| {});
    let refused = |path, body: &str| {
        let reply = receive(send(server.at, "POST", path, &[], body));
        let error = reply.json()["error"].clone();
        assert_eq!(names(&error), ["message", "type", "param", "code"]);
        assert_eq!(error["code"], reply.status);
        (
            reply.status,
            error["type"].as_str().unwrap().to_string(),
            error["param"].clone(),
            error["message"].as_str().unwrap().to_string(),
        )
    };
    for broken in ["{\"model\":", "", "[]", "{\"messages\": 1}", "\u{1}"] {
        assert_eq!(refused(CHAT, broken).0, 400, "{broken}");
    }
    let schema = |more: Value, field: &str| {
        let (status, kind, param, _) = refused(CHAT, &ask(more).to_string());
        assert_eq!(
            (status, kind.as_str(), param),
            (400, "Bad Request", json!(field))
        );
    };
    schema(json!({"messages": null}), "body.messages");
    schema(json!({"temperature": "hot"}), "body.temperature");
    schema(json!({"max_tokens": -1}), "body.max_tokens");
    schema(json!({"reasoning_effort": "off"}), "body.reasoning_effort");
    schema(json!({"stop": [1]}), "body.stop");
    schema(
        json!({"chat_template_kwargs": {"enable_thinking": 1}}),
        "body.chat_template_kwargs.enable_thinking",
    );

    let value = |more: Value, param: Value| {
        let (status, kind, at, message) = refused(CHAT, &ask(more).to_string());
        assert_eq!((status, kind.as_str(), at), (400, "BadRequestError", param));
        message
    };
    assert_eq!(
        value(json!({"reasoning_effort": "medium"}), json!(null)),
        "unsupported reasoning_effort value: 'medium', expected one of ('xhigh', 'high', 'low', 'off')"
    );
    for (field, bad) in [
        ("logprobs", json!(true)),
        ("top_logprobs", json!(2)),
        ("n", json!(2)),
        ("tool_choice", json!("required")),
        ("response_format", json!({"type": "json_object"})),
        ("frequency_penalty", json!(0.5)),
        ("messages", json!([])),
        ("max_tokens", json!(0)),
    ] {
        value(json!({field: bad}), json!(field));
    }
    value(json!({"top_p": 2}), json!(null));
    value(json!({"stop": ""}), json!(null));
    let image = json!([{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}]);
    assert!(value(json!({"messages": image}), json!(null)).contains("image_url"));

    let (status, kind, param, message) = refused(CHAT, &ask(json!({"model": "other"})).to_string());
    assert_eq!(
        (status, kind.as_str(), param),
        (404, "NotFoundError", json!("model"))
    );
    assert_eq!(
        message,
        format!("The model `other` does not exist. Valid aliases: {MODEL}.")
    );

    // Too long: the limit alone, then the prompt alone.
    let long = |more| refused(TEXT, &text(more).to_string());
    let (status, _, param, message) = long(json!({"max_tokens": 300000}));
    assert_eq!((status, param), (400, json!("max_tokens")));
    assert_eq!(
        message,
        "max_tokens=300000 cannot be greater than max_model_len=4096. Please request fewer \
         output tokens. (parameter=max_tokens, value=300000)"
    );
    for (length, status) in [(4095, 200), (4096, 400), (5000, 400)] {
        let body = text(json!({"prompt": vec![1; length], "max_tokens": 9}));
        assert_eq!(server.post(TEXT, &body).status, status, "{length}");
    }
    let (_, _, param, message) = long(json!({"prompt": vec![1; 5000]}));
    assert_eq!(param, "input_tokens");
    assert!(message.contains("4096 tokens") && message.contains("5000 input tokens"));
    let words = json!([{"role": "user", "content": "x".repeat(5000)}]);
    assert_eq!(
        refused(CHAT, &ask(json!({"messages": words})).to_string()).0,
        400
    );
    assert_eq!(
        server
            .post(TEXT, &text(json!({"max_tokens": 4091, "seed": -1})))
            .status,
        200
    );
    assert_eq!(long(json!({"prompt": [1, 999_999]})).2, "prompt");
    assert_eq!(long(json!({"prompt": []})).0, 400);
    assert_eq!(long(json!({"prompt": [[1], [2]]})).0, 400);

    assert_eq!(refused("/v1/nothing", "{}").0, 404);
    let reply = server.get(CHAT);
    assert_eq!(
        (reply.status, reply.json()["error"]["code"].clone()),
        (405, json!(405))
    );

    // Unknown fields do no harm, and neither do known ones that ask for nothing.
    assert_eq!(server.metric("rllm:ignored_fields_total"), 0);
    let more = json!({"metadata": {"a": 1}, "user": "x", "cache_control": null, "logprobs": false,
                      "n": 1, "chat_template_kwargs": {"what": 1}});
    assert_eq!(server.post(CHAT, &ask(more)).status, 200);
    assert_eq!(server.metric("rllm:ignored_fields_total"), 3);
    server.stop();
}

/// `ask` or `text`: the plain body of an interface, with more fields.
type Make = fn(Value) -> Value;

/// What vLLM reads loosely, and clients rely on: numbers in text, a float that is whole, an empty
/// model, and the options of a stream where there is none.
#[test]
fn what_vllm_reads_loosely_is_read_so_here() {
    let server = Server::start(Setup::default(), |_| {});
    // The same answer, and in the same words, as for the plain request.
    let same = |path: &str, plain: Value, loose: Value| {
        let (plain, loose) = (server.post(path, &plain), server.post(path, &loose));
        assert_eq!(said(&loose), said(&plain), "{}", loose.body);
    };
    let more = |path: &str, base: Make, plain: Value, loose: &[Value]| {
        for loose in loose {
            same(path, base(plain.clone()), base(loose.clone()));
        }
    };
    let (chat, text): (Make, Make) = (ask, text);

    // A limit of 8 cuts the answer inside its reasoning, so that the number is seen at work.
    let cut = server.post(CHAT, &ask(json!({"max_tokens": 8}))).json();
    assert_eq!(cut["choices"][0]["finish_reason"], "length");
    assert_eq!(cut["usage"]["completion_tokens"], 8);
    for name in ["max_tokens", "max_completion_tokens"] {
        let plain = json!({ name: 8 });
        let loose = [
            json!({ name: "8" }),
            json!({ name: 8.0 }),
            json!({ name: " 8 " }),
            json!({ name: "+8" }),
            json!({ name: "08" }),
            json!({ name: "8.0" }),
            json!({ name: "8.00" }),
            json!({ name: 8e0 }),
        ];
        more(CHAT, chat, plain, &loose);
    }
    let all = server.post(CHAT, &ask(json!({"max_tokens": "8"}))).json();
    assert_eq!(all["choices"][0]["finish_reason"], "length");
    assert_eq!(all["usage"]["completion_tokens"], 8);
    // `max_completion_tokens` still goes first.
    let both = json!({"max_tokens": 1000, "max_completion_tokens": "3"});
    let plain = json!({"max_tokens": 1000, "max_completion_tokens": 3});
    more(CHAT, chat, plain, &[both]);
    more(
        TEXT,
        text,
        json!({"max_tokens": 5}),
        &[
            json!({"max_tokens": "5"}),
            json!({"max_tokens": 5.0}),
            json!({"max_tokens": "5.0"}),
        ],
    );
    let cut = server
        .post(TEXT, &text(json!({"max_tokens": "5.0"})))
        .json();
    assert_eq!(cut["usage"]["completion_tokens"], 5);

    // The sampling fields, all of them.
    let sampling = json!({"temperature": 0, "top_p": 1, "min_p": 0, "top_k": 20, "seed": 7,
                          "min_tokens": 2});
    let loosely = json!({"temperature": "0", "top_p": "1", "min_p": "0.0", "top_k": "20",
                         "seed": " 7 ", "min_tokens": 2.0});
    more(CHAT, chat, sampling.clone(), std::slice::from_ref(&loosely));
    more(TEXT, text, sampling, &[loosely]);
    for (name, loose) in [
        ("temperature", "0"),
        ("temperature", "0.0"),
        ("temperature", "1e-3"),
    ] {
        let reply = server.post(CHAT, &ask(json!({ name: loose })));
        assert_eq!(reply.status, 200, "{}", reply.body);
    }
    let reply = server.post(CHAT, &ask(json!({"top_k": "-1"})));
    assert_eq!(reply.status, 200, "{}", reply.body);

    // An empty model is none, any other name is still not there.
    more(CHAT, chat, json!({}), &[json!({"model": ""})]);
    more(TEXT, text, json!({}), &[json!({"model": ""})]);
    for (path, base) in [(CHAT, chat), (TEXT, text)] {
        let reply = server.post(path, &base(json!({"model": " "})));
        assert_eq!(reply.status, 404, "{}", reply.body);
    }

    // Options of a stream where there is none are read and left alone.
    let usage = json!({"include_usage": true, "continuous_usage_stats": true});
    for options in [
        json!({}),
        json!({"include_usage": true}),
        usage.clone(),
        json!(5),
    ] {
        let loose = [
            json!({"stream_options": options}),
            json!({"stream_options": options, "stream": false}),
        ];
        more(CHAT, chat, json!({}), &loose);
        more(TEXT, text, json!({}), &loose);
    }
    let whole = server
        .post(CHAT, &ask(json!({"stream_options": usage})))
        .json();
    assert_eq!(whole["object"], "chat.completion");
    assert_eq!(whole["choices"][0]["finish_reason"], "stop");
    // With a stream, nothing is different.
    let stream = server.post(CHAT, &ask(json!({"stream": true, "stream_options": {}})));
    let last = &stream.events()[stream.events().len() - 1];
    assert!(last.get("usage").is_none());
    let each = json!({"stream": true, "stream_options": {"continuous_usage_stats": true}});
    for (path, body) in [(CHAT, ask(each.clone())), (TEXT, text(each))] {
        let reply = server.post(path, &body);
        assert_eq!(reply.status, 400, "{}", reply.body);
        assert_eq!(reply.json()["error"]["param"], "stream_options");
        assert_eq!(
            reply.json()["error"]["message"],
            "`continuous_usage_stats` is not supported"
        );
    }
    server.stop();
}

/// What stays refused when numbers in text are read, in the words it was refused in, and what
/// does not read loosely at all.
#[test]
fn what_is_no_number_is_refused_and_other_fields_stay_strict() {
    let server = Server::start(Setup::default(), |_| {});
    let refused = |path: &str, body: Value| {
        let reply = server.post(path, &body);
        assert_eq!(reply.status, 400, "{}", reply.body);
        let error = reply.json()["error"].clone();
        (
            error["type"].clone(),
            error["param"].clone(),
            error["message"].clone(),
        )
    };
    // The words of serde, as the server has always said them.
    let type_error = |param: &str, message: &str| {
        let said = format!(
            "1 validation error:\n  {{'type': 'type_error', 'loc': '{param}', 'msg': '{message}'}}"
        );
        (json!("Bad Request"), json!(param), json!(said))
    };
    let both: [(&str, Make); 2] = [(CHAT, ask), (TEXT, text)];
    for (path, base) in both {
        // Integers.
        for (field, kind) in [
            ("max_tokens", "usize"),
            ("top_k", "i64"),
            ("seed", "i64"),
            ("min_tokens", "usize"),
        ] {
            for (bad, said) in [
                (json!("abc"), "string \"abc\""),
                (json!(""), "string \"\""),
                (json!("8.5"), "string \"8.5\""),
                (json!("1e3"), "string \"1e3\""),
                (json!(8.5), "floating point `8.5`"),
                (json!(true), "boolean `true`"),
                (json!(false), "boolean `false`"),
                (json!([8]), "sequence"),
                (json!("nan"), "string \"nan\""),
                (json!("inf"), "string \"inf\""),
            ] {
                let message = format!("invalid type: {said}, expected {kind}");
                let at = format!("body.{field}");
                assert_eq!(
                    refused(path, base(json!({ field: bad }))),
                    type_error(&at, &message),
                    "{field} {bad}"
                );
            }
        }
        // Real numbers.
        for field in ["temperature", "top_p", "min_p"] {
            for (bad, said) in [
                (json!("hot"), "string \"hot\""),
                (json!(""), "string \"\""),
                (json!("nan"), "string \"nan\""),
                (json!("inf"), "string \"inf\""),
                (json!("-inf"), "string \"-inf\""),
                (json!("1e999"), "string \"1e999\""),
                (json!(true), "boolean `true`"),
                (json!(false), "boolean `false`"),
                (json!({"a": 1}), "map"),
            ] {
                let message = format!("invalid type: {said}, expected f32");
                let at = format!("body.{field}");
                assert_eq!(
                    refused(path, base(json!({ field: bad }))),
                    type_error(&at, &message),
                    "{field} {bad}"
                );
            }
        }
        // Out of range is out of range, as a number or as text, with the same words.
        for (number, loose) in [(json!(-1), json!("-1")), (json!(-1), json!(-1.0))] {
            let want = refused(path, base(json!({"max_tokens": number})));
            assert_eq!(refused(path, base(json!({"max_tokens": loose}))), want);
        }
        let want = refused(path, base(json!({"max_tokens": 300000})));
        assert_eq!(refused(path, base(json!({"max_tokens": "300000"}))), want);
        assert_eq!(refused(path, base(json!({"max_tokens": 300000.0}))), want);
        let want = refused(path, base(json!({"max_tokens": 0})));
        assert_eq!(refused(path, base(json!({"max_tokens": "0"}))), want);
        let want = refused(path, base(json!({"min_tokens": -1})));
        assert_eq!(refused(path, base(json!({"min_tokens": "-1"}))), want);
        let want = refused(path, base(json!({"max_tokens": 4, "min_tokens": 5})));
        let loose = json!({"max_tokens": "4", "min_tokens": "5"});
        assert_eq!(refused(path, base(loose)), want);
        let want = refused(path, base(json!({"top_k": -2})));
        assert_eq!(refused(path, base(json!({"top_k": "-2"}))), want);
        let want = refused(path, base(json!({"seed": 9223372036854775808u64})));
        assert_eq!(
            refused(path, base(json!({"seed": "9223372036854775808"}))),
            want
        );
        assert_eq!(
            refused(path, base(json!({"top_p": 2}))).0,
            json!("BadRequestError")
        );
        assert_eq!(
            refused(path, base(json!({"top_p": "2"}))).0,
            json!("BadRequestError")
        );

        // Fields that are not numbers do not read numbers or text for what they are not.
        let own = if path == CHAT {
            ("reasoning_effort", [json!(5), json!("5"), json!(1.0)])
        } else {
            ("add_special_tokens", [json!("true"), json!(1), json!("1")])
        };
        let strict = [
            ("stop", json!(5)),
            ("stop", json!(8.0)),
            ("model", json!(5)),
            ("model", json!(8.0)),
            ("model", json!(true)),
            ("stream", json!("true")),
            ("stream", json!(1)),
            ("stream", json!("1")),
            ("ignore_eos", json!("true")),
            ("ignore_eos", json!(1)),
            ("ignore_eos", json!("1")),
        ];
        let own = own.1.map(|bad| (own.0, bad));
        for (field, bad) in strict.into_iter().chain(own) {
            let reply = server.post(path, &base(json!({ field: bad })));
            assert_eq!(reply.status, 400, "{field} {bad}: {}", reply.body);
            let want = json!(format!("body.{field}"));
            assert_eq!(reply.json()["error"]["param"], want, "{field} {bad}");
        }
    }
    let (_, param, message) = refused(CHAT, ask(json!({"messages": "x"})));
    assert_eq!(param, json!("body.messages"));
    let message = message.as_str().unwrap();
    assert!(message.contains("invalid type: string \"x\""), "{message}");
    let (_, param, _) = refused(CHAT, ask(json!({"tools": "1"})));
    assert_eq!(param, json!("body.tools"));
    let (_, param, _) = refused(CHAT, ask(json!({"parallel_tool_calls": "1"})));
    assert_eq!(param, json!("body.parallel_tool_calls"));
    server.stop();
}

#[test]
fn a_body_may_be_large_but_not_without_end() {
    let server = Server::start(Setup::default(), |_| {});
    // Above the 2 MiB that axum allows by default: refused for its tokens, not for its size.
    let words = json!([{"role": "user", "content": "x".repeat(3 << 20)}]);
    assert_eq!(
        server.post(CHAT, &ask(json!({"messages": words}))).status,
        400
    );
    let huge = "x".repeat(rllm_server::policy::MAX_BODY + 1);
    let reply = receive(send(server.at, "POST", CHAT, &[], &huge));
    assert_eq!(
        (reply.status, reply.json()["error"]["code"].clone()),
        (413, json!(413))
    );
    server.stop();
}

#[test]
fn thinking_follows_the_request() {
    let server = Server::start(Setup::default(), |_| {});
    for (more, thinks) in [
        (json!({"reasoning_effort": "low"}), true),
        (json!({"reasoning_effort": "xhigh"}), true),
        (json!({"reasoning_effort": "none"}), false),
        (
            json!({"chat_template_kwargs": {"enable_thinking": false}}),
            false,
        ),
        (
            json!({"chat_template_kwargs": {"reasoning_effort": "off"}}),
            false,
        ),
        (
            json!({"chat_template_kwargs": {"thinking": false, "enable_thinking": true}}),
            false,
        ),
    ] {
        let body = server.post(CHAT, &ask(more.clone())).json();
        let message = &body["choices"][0]["message"];
        let reasoning = if thinks {
            json!(REASONING)
        } else {
            json!(null)
        };
        assert_eq!(
            (&message["reasoning"], &message["content"]),
            (&reasoning, &json!(CONTENT)),
            "{more}"
        );
        let count = if thinks { REASONING.len() } else { 0 };
        assert_eq!(
            body["usage"]["completion_tokens_details"]["reasoning_tokens"],
            count
        );
    }
    server.stop();
}

#[test]
fn a_prompt_keeps_its_shared_start_and_reads_the_old_name_of_reasoning() {
    let prompt = |messages: Value, tools: &[Value]| {
        let Value::Array(messages) = messages else {
            unreachable!()
        };
        let thinking = Thinking {
            enable: None,
            effort: None,
            preserve: true,
        };
        Prompt::chat(&tokenizer(), messages, tools, &thinking, true).unwrap()
    };
    let tools = [json!({"type": "function", "function": {"name": "f"}})];
    let system = json!({"role": "system", "content": "Be brief."});
    let a = prompt(json!([system, {"role": "user", "content": "one"}]), &tools);
    let b = prompt(json!([system, {"role": "user", "content": "two"}]), &tools);
    let shared = a.shared.unwrap();
    assert_eq!(
        (b.shared, &a.tokens[..shared]),
        (Some(shared), &b.tokens[..shared])
    );
    let start = tokenizer().decode(&a.tokens[..shared]).unwrap();
    assert!(start.ends_with("Be brief.<|im_end|>\n"), "{start}");
    assert!(a.thinking);

    let history = |field: &str, text: &str| {
        prompt(
            json!([{"role": "user", "content": "q"},
                      {"role": "assistant", "content": "a", field: text}]),
            &[],
        )
        .tokens
    };
    let none = history("other", "");
    let named = history("reasoning", "why");
    assert_ne!(named, none);
    assert_eq!(history("reasoning_content", "why"), named);
    let both = |reasoning: Value| {
        let answer = json!({"role": "assistant", "content": "a", "reasoning_content": "old",
                            "reasoning": reasoning});
        prompt(json!([{"role": "user", "content": "q"}, answer]), &[]).tokens
    };
    assert_eq!(both(json!("why")), named);
    assert_eq!(both(Value::Null), history("reasoning", "old"));
}

#[test]
fn a_full_queue_answers_429() {
    let setup = Setup {
        sessions: 1,
        queue: 1,
        ..Setup::default()
    };
    let server = Server::start(setup, |m| m.draw_time = Duration::from_millis(10));
    let body = text(json!({"ignore_eos": true, "max_tokens": 4000}));
    let running = server.open(TEXT, &body);
    server.wait("running", |s| s.running() == 1);
    // Its place in the queue is free only once it runs.
    std::thread::sleep(Duration::from_millis(100));
    let waiting = server.open(TEXT, &body);
    server.wait("waiting", |s| s.waiting() == 1);
    for path in [CHAT, TEXT] {
        let body = if path == CHAT {
            ask(json!({"stream": true}))
        } else {
            body.clone()
        };
        let reply = server.post(path, &body);
        assert_eq!(reply.status, 429);
        assert!(reply.head.contains("retry-after: 5\r\n"), "{}", reply.head);
        assert_eq!(reply.json()["error"]["code"], 429);
    }
    assert_eq!(server.metric("rllm:requests_rejected_total"), 2);
    drop((running, waiting));
    server.wait("idle", |s| s.running() == 0);
    server.stop();
}

/// `--read-order`: while one prompt is read, a long and a short one wait. The short one has its answer
/// before the long one, or after it with the order of arrival, and `/metrics` says which it was.
#[test]
fn a_short_prompt_has_its_answer_before_a_long_one_that_waits() {
    use rllm_runtime::engine::ReadOrder;
    for (order, ahead) in [(ReadOrder::Short, 1), (ReadOrder::Arrival, 0)] {
        let setup = Setup {
            sessions: 4,
            context: 40_000,
            order,
            ..Setup::default()
        };
        let server = Server::start(setup, |m| m.read_time = Duration::from_millis(150));
        let ask = |len: usize| {
            let body = text(json!({"prompt": vec![1; len], "max_tokens": 1}));
            server.open(TEXT, &body)
        };
        // 2.4 s, in which the two others have to come.
        let first = ask(16 * 2048);
        server.wait("running", |s| s.running() == 1);
        let long = ask(9 * 2048);
        server.wait("waiting", |s| s.waiting() == 1);
        let short = ask(100);
        assert_eq!(receive(short).status, 200);
        let finished = server.metric("rllm:requests_finished_total");
        assert_eq!(finished, 3 - ahead, "{order:?}");
        for reply in [first, long] {
            assert_eq!(receive(reply).status, 200);
        }
        assert_eq!(server.metric("rllm:prompts_read_ahead_total"), ahead);
        let held_up = server.number("rllm:prompt_held_up_seconds_max").unwrap();
        assert_eq!(held_up >= 0.15, ahead == 1, "{held_up}");
        server.stop();
    }
}

#[test]
fn a_client_that_reads_slowly_holds_nobody_up() {
    let setup = Setup {
        context: 100_000,
        ..Setup::default()
    };
    let server = Server::start(setup, |_| {});
    // Some 20 MB of events, far more than the buffers of a connection.
    let body = text(json!({"ignore_eos": true, "max_tokens": 80_000, "stream": true}));
    let slow = server.open(TEXT, &body);
    let quick = server.post(TEXT, &text(json!({"max_tokens": 20})));
    assert_eq!(quick.json()["usage"]["completion_tokens"], 20);
    // The engine is done with the slow one too, although nobody has read a byte.
    server.wait("both done", |s| {
        s.metric("rllm:requests_finished_total") == 2
    });
    assert_eq!(server.running(), 0);
    let events = receive(slow).events();
    assert_eq!(events.len(), 80_000);
    server.stop();
}

#[test]
fn a_hundred_requests_at_once() {
    let setup = Setup {
        sessions: 4,
        queue: 100,
        ..Setup::default()
    };
    let server = Server::start(setup, |m| m.slice = 3);
    std::thread::scope(|scope| {
        for i in 0..100 {
            let at = server.at;
            scope.spawn(move || {
                let body = ask(json!({"stream": i % 2 == 0})).to_string();
                let reply = receive(send(at, "POST", CHAT, &[], &body));
                let content = if i % 2 == 0 {
                    joined(&reply.events(), "content")
                } else {
                    let body = reply.json();
                    body["choices"][0]["message"]["content"]
                        .as_str()
                        .unwrap()
                        .to_string()
                };
                assert_eq!(content, CONTENT);
            });
        }
    });
    server.wait("idle", |s| s.running() == 0);
    assert_eq!(server.metric("rllm:requests_finished_total"), 100);
    server.stop();
}

#[test]
fn an_engine_error_ends_its_request_and_not_the_server() {
    // The model works up to the fourth token, so it never counts as broken.
    let server = Server::start(Setup::default(), |m| m.fail_at = Some(4));
    for _ in 0..3 {
        let reply = server.post(CHAT, &ask(json!({})));
        assert_eq!(reply.status, 500);
        assert_eq!(reply.json()["error"]["type"], "InternalServerError");
        let reply = server.post(CHAT, &ask(json!({"stream": true})));
        assert_eq!(reply.status, 200);
        let events = reply.events();
        let (error, rest) = events.split_last().unwrap();
        assert_eq!(error["error"]["code"], 500);
        assert_eq!(joined(rest, "reasoning"), REASONING[..4]);
        let events = server.post(TEXT, &text(json!({"stream": true}))).events();
        assert_eq!(events.len(), 4 + 1);
    }
    assert_eq!(server.metric("rllm:requests_failed_total"), 9);
    assert_eq!((server.running(), server.get("/health").status), (0, 200));
    server.stop();
}

#[test]
fn a_model_that_only_fails_ends_the_server() {
    // While it reads, when it decodes, and when no request can even start.
    for (fail_at, sessions) in [(0, 2), (1, 2), (9, 0)] {
        let server = Server::start(Setup::default(), move |m| {
            m.fail_at = Some(fail_at);
            m.sessions = sessions;
        });
        for left in [2, 1, 0] {
            // A request that is refused says nothing about the model.
            assert_eq!(server.post(TEXT, &text(json!({"top_p": 2}))).status, 400);
            assert_eq!(server.get("/health").status, 200, "{left} left");
            assert_eq!(server.post(TEXT, &text(json!({}))).status, 500);
        }
        let why = server.ended();
        assert!(
            why.starts_with("the model failed 3 times in a row: "),
            "{why}"
        );
    }
}

/// Chunks that are read well between the failures do not hide a model that never draws a second token.
#[test]
fn a_model_that_reads_long_prompts_and_cannot_decode_ends_the_server() {
    let setup = Setup {
        context: 10_000,
        ..Setup::default()
    };
    let server = Server::start(setup, |m| m.fail_at = Some(1));
    for _ in 0..3 {
        let long = text(json!({"prompt": vec![65; 3 * 2048]}));
        assert_eq!(server.post(TEXT, &long).status, 500);
    }
    server.ended();
}

#[test]
fn tokens_that_do_not_exist_are_a_failure_of_the_model() {
    let setup = Setup {
        answer: "a",
        ..Setup::default()
    };
    // Every decode step works, but what it draws is no token.
    let server = Server::start(setup, |m| m.end = 1 << 30);
    for _ in 0..3 {
        assert_eq!(server.post(TEXT, &text(json!({}))).status, 500);
    }
    server.ended();
}

#[test]
fn work_between_two_failures_counts() {
    // Reading works, decoding does not: a request for one token is a success.
    let server = Server::start(Setup::default(), |m| m.fail_at = Some(1));
    for _ in 0..4 {
        for _ in 0..2 {
            assert_eq!(server.post(TEXT, &text(json!({}))).status, 500);
        }
        assert_eq!(
            server.post(TEXT, &text(json!({"max_tokens": 1}))).status,
            200
        );
    }
    server.stop();

    // A step that fails for three sessions is one failure, not three.
    let setup = Setup {
        sessions: 3,
        ..Setup::default()
    };
    let server = Server::start(setup, |m| {
        m.fail_step = 20;
        m.draw_time = Duration::from_millis(20);
    });
    let body = text(json!({"ignore_eos": true}));
    let all: Vec<_> = (0..3).map(|_| server.open(TEXT, &body)).collect();
    server.wait("three at once", |s| s.running() == 3);
    for one in all {
        assert_eq!(receive(one).status, 500);
    }
    server.stop();
}

/// A client may tell by the first event that a prompt is read, and leave before.
#[test]
fn a_stream_has_no_event_while_its_prompt_is_read() {
    let server = Server::start(Setup::default(), |m| m.read_time = Duration::from_secs(2));
    let mut stream = server.open(CHAT, &ask(json!({"stream": true, "max_tokens": 3})));
    server.wait("running", |s| s.running() == 1);
    let wait = Some(Duration::from_millis(200));
    stream.get_ref().set_read_timeout(wait).unwrap();
    let (since, mut early) = (Instant::now(), Vec::new());
    while since.elapsed() < Duration::from_secs(1) {
        let mut piece = [0; 4096];
        if let Ok(n) = std::io::Read::read(&mut stream, &mut piece) {
            early.extend_from_slice(&piece[..n]);
        }
    }
    let early = String::from_utf8(early).unwrap();
    assert!(!early.contains("data:"), "{early}");
    stream.get_ref().set_read_timeout(None).unwrap();
    let mut rest = String::new();
    std::io::Read::read_to_string(&mut stream, &mut rest).unwrap();
    assert!(rest.contains("data: [DONE]"), "{rest}");
    server.stop();
}

#[test]
fn a_stuck_engine_is_not_healthy_and_keeps_nothing_it_refused() {
    let setup = Setup {
        stall: Duration::from_millis(400),
        accept: Duration::from_millis(100),
        ..Setup::default()
    };
    // The second token takes two seconds.
    let server = Server::start(setup, |m| m.draw_time = Duration::from_secs(2));
    // Without work nobody waits for a step.
    std::thread::sleep(Duration::from_millis(600));
    assert_eq!(server.get("/health").status, 200);
    let body = text(json!({"max_tokens": 2}));
    let slow = server.open(TEXT, &body);
    server.wait("running", |s| s.running() == 1);
    // Sent before anyone can tell, it waits for as long as it may.
    let sent = Instant::now();
    let reply = server.post(TEXT, &body);
    assert_eq!(reply.status, 503);
    assert_eq!(
        reply.json()["error"]["message"],
        "the engine does not respond"
    );
    assert!(sent.elapsed() >= Duration::from_millis(100));
    server.wait("stuck", |s| s.get("/health").status == 503);
    assert_eq!(server.post(TEXT, &body).status, 503);
    assert_eq!(receive(slow).status, 200);
    server.wait("healthy", |s| s.get("/health").status == 200);
    server.wait("idle", |s| s.running() + s.waiting() == 0);
    // Also after some work.
    std::thread::sleep(Duration::from_millis(600));
    assert_eq!(server.get("/health").status, 200);
    assert_eq!(server.metric("rllm:requests_finished_total"), 1);
    // The one that waited came to the engine in the end, and then its cancel.
    assert_eq!(server.metric("rllm:requests_cancelled_total"), 1);
    server.stop();

    // Many steps may take long together.
    let setup = Setup {
        stall: Duration::from_millis(400),
        ..Setup::default()
    };
    let server = Server::start(setup, |m| m.draw_time = Duration::from_millis(50));
    let long = server.open(TEXT, &text(json!({"max_tokens": 20, "ignore_eos": true})));
    let since = Instant::now();
    while since.elapsed() < Duration::from_millis(800) {
        assert_eq!(server.get("/health").status, 200);
    }
    assert_eq!(receive(long).status, 200);
    server.stop();
}

#[test]
fn a_request_may_not_take_longer_than_the_limit() {
    let setup = Setup {
        timeout: Some(Duration::from_millis(300)),
        ..Setup::default()
    };
    let server = Server::start(setup, |m| m.draw_time = Duration::from_millis(10));
    let body = text(json!({"ignore_eos": true, "max_tokens": 4000}));
    assert_eq!(server.post(TEXT, &body).status, 504);
    let events = server
        .post(TEXT, &with(body, json!({"stream": true})))
        .events();
    assert_eq!(events.last().unwrap()["error"]["code"], 504);
    server.wait("idle", |s| s.running() == 0);
    assert_eq!(
        server.post(TEXT, &text(json!({"max_tokens": 2}))).status,
        200
    );
    server.stop();
}

/// `completion_sum_too_long` of the recorded `api/replies-more.json`: `/v1/completions` of vLLM
/// names the end token when it is not the usual one, and `chat_off` has null for that. No stream
/// and no reply of the chat that ended so was recorded: they stay null.
#[test]
fn an_unusual_end_token_is_the_stop_reason() {
    // The tests have no `<|endoftext|>`: another control token ends the answer as well.
    let setup = Setup {
        answer: "a</think>one<tool_call>",
        ends: &["<|im_end|>", "<tool_call>"],
        ..Setup::default()
    };
    let server = Server::start(setup, |model| {
        model.then(&tokenizer(), "a</think>one<tool_call>");
        model.then(&tokenizer(), "a</think>two");
        model.then(&tokenizer(), "a</think>three<tool_call>");
    });
    let unusual = tokenizer().special("<tool_call>");
    let reasons = |stream: bool| -> [Value; 2] {
        let body = text(json!({"max_tokens": 50, "stream": stream}));
        let choice = match stream {
            true => {
                let events = server.post(TEXT, &body).events();
                let last = events.iter().rfind(|e| e["choices"][0].is_object());
                last.unwrap()["choices"][0].clone()
            }
            false => server.post(TEXT, &body).json()["choices"][0].clone(),
        };
        [
            choice["finish_reason"].clone(),
            choice["stop_reason"].clone(),
        ]
    };
    assert_eq!(reasons(false), [json!("stop"), json!(unusual)]);
    assert_eq!(reasons(true), [json!("stop"), Value::Null]);
    assert_eq!(reasons(false), [json!("stop"), Value::Null]);
    let chat = server.post(CHAT, &ask(json!({"max_tokens": 50})));
    let choice = &chat.json()["choices"][0];
    assert_eq!(
        (&choice["finish_reason"], &choice["stop_reason"]),
        (&json!("stop"), &Value::Null)
    );
    assert_eq!(choice["message"]["content"], "three");
    server.stop();
}

#[test]
fn health_waits_for_the_model() {
    let (loaded, load) = mpsc::channel();
    let setup = Setup {
        load: Some(load),
        ..Setup::default()
    };
    let server = Server::start(setup, |_| {});
    assert_eq!(server.get("/health").status, 503);
    assert_eq!(server.get("/metrics").status, 200);
    assert_eq!(server.post(CHAT, &ask(json!({}))).status, 503);
    loaded.send(()).unwrap();
    server.wait("ready", |s| s.get("/health").status == 200);
    assert_eq!(server.post(CHAT, &ask(json!({}))).status, 200);
    server.stop();
}

#[test]
fn a_server_stops_while_its_model_loads() {
    let (loaded, load) = mpsc::channel();
    let setup = Setup {
        load: Some(load),
        ..Setup::default()
    };
    let server = Server::start(setup, |_| {});
    assert_eq!(server.get("/health").status, 503);
    let since = Instant::now();
    server.give_up();
    assert!(since.elapsed() < Duration::from_secs(1));
    drop(loaded);
}

#[test]
fn a_stopping_server_lets_requests_finish() {
    for (drain, whole) in [(20_000, true), (100, false)] {
        let setup = Setup {
            drain: Duration::from_millis(drain),
            ..Setup::default()
        };
        let server = Server::start(setup, |m| m.draw_time = Duration::from_millis(5));
        let at = server.at;
        let more = json!({"ignore_eos": true, "max_tokens": 100, "stream": true});
        let reply = server.open(TEXT, &text(more));
        server.wait("running", |s| s.running() == 1);
        let since = Instant::now();
        let end = server.stopping();
        let events = receive(reply).events();
        let last = events.last().unwrap();
        if whole {
            assert_eq!(events.len(), 100);
            assert_eq!(last["choices"][0]["finish_reason"], "length");
        } else {
            assert_eq!(last["error"]["message"], "the server is shutting down");
        }
        end();
        assert!(since.elapsed() < Duration::from_secs(5));
        assert!(std::net::TcpStream::connect(at).is_err());
    }
}

/// Two calls of one tool, in the form of the model.
const CALLS: &str = "I look.</think>On it.\n\n\
    <tool_call>\n<function=stock>\n<parameter=code>\nABC-200\n</parameter>\n\
    <parameter=place>\nHN\n</parameter>\n</function>\n</tool_call>\n\
    <tool_call>\n<function=stock>\n<parameter=code>\nABC-300\n</parameter>\n\
    </function>\n</tool_call>";

/// The prompt and `max_tokens` fit the context, but not together.
#[test]
fn an_answer_ends_where_the_context_does() {
    let server = Server::start(Setup::default(), |m| m.slice = 4);
    let usage = |path, more| {
        let body = with(json!({"model": MODEL, "ignore_eos": true}), more);
        let reply = server.post(path, &body);
        assert_eq!(reply.status, 200, "{}", reply.body);
        reply.json()
    };
    let messages = json!([{"role": "user", "content": "hi"}]);
    for max in [4092, 4096] {
        let body = usage(TEXT, json!({"prompt": [1, 2, 3, 4, 5], "max_tokens": max}));
        assert_eq!(body["choices"][0]["finish_reason"], "length");
        assert_eq!(body["usage"]["completion_tokens"], 4091);
        let body = usage(CHAT, json!({"messages": messages, "max_tokens": max}));
        assert_eq!(body["choices"][0]["finish_reason"], "length");
        assert_eq!(body["usage"]["total_tokens"], 4096);
        let more = json!({"messages": messages, "max_tokens": max});
        let body = usage("/v1/messages", more);
        assert_eq!(body["stop_reason"], "max_tokens");
        let count = |name: &str| body["usage"][name].as_u64().unwrap();
        assert_eq!(count("input_tokens") + count("output_tokens"), 4096);
    }
    // One that fits stays as it is.
    let body = usage(TEXT, json!({"prompt": [1, 2, 3, 4, 5], "max_tokens": 4090}));
    assert_eq!(body["usage"]["completion_tokens"], 4090);
    server.stop();
}

#[test]
fn tool_calls_have_the_form_of_vllm() {
    let setup = || Setup {
        answer: CALLS,
        ..Setup::default()
    };
    let server = Server::start(setup(), |m| m.slice = 4);
    let properties = json!({"code": {"type": "string"}, "place": {"type": "string"}});
    let tools = json!([{"type": "function", "function": {"name": "stock",
        "parameters": {"type": "object", "properties": properties}}}]);
    let ask = |more| ask(with(json!({"tools": tools}), more));

    let body = server.post(CHAT, &ask(json!({}))).json();
    let choice = &body["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    let message = &choice["message"];
    let order = [
        "role",
        "content",
        "refusal",
        "audio",
        "function_call",
        "tool_calls",
        "reasoning",
    ];
    assert_eq!(names(message), order);
    // The blanks before a call are not part of the content.
    assert_eq!(message["content"], "On it.");
    let calls = message["tool_calls"].as_array().unwrap();
    assert_eq!(calls.len(), 2);
    assert_eq!(names(&calls[0]), ["id", "type", "function"]);
    assert!(
        calls[0]["id"]
            .as_str()
            .unwrap()
            .starts_with("chatcmpl-tool-")
    );
    assert_ne!(calls[0]["id"], calls[1]["id"]);
    let first = json!({"name": "stock", "arguments": "{\"code\": \"ABC-200\", \"place\": \"HN\"}"});
    assert_eq!(
        (&calls[0]["type"], &calls[0]["function"]),
        (&json!("function"), &first)
    );
    assert_eq!(calls[1]["function"]["arguments"], "{\"code\": \"ABC-300\"}");

    let events = server.post(CHAT, &ask(json!({"stream": true}))).events();
    let deltas: Vec<_> = events.iter().map(|e| &e["choices"][0]["delta"]).collect();
    let calls: Vec<_> = deltas
        .iter()
        .filter_map(|d| d["tool_calls"].as_array())
        .inspect(|calls| assert_eq!(calls.len(), 1))
        .map(|calls| &calls[0])
        .collect();
    assert_eq!(names(calls[0]), ["id", "type", "index", "function"]);
    assert_eq!(calls[0]["function"], json!({"name": "stock"}));
    assert_eq!(names(calls[1]), ["index", "function"]);
    let arguments = |index: u64| -> String {
        let mine = calls.iter().filter(|call| call["index"] == index);
        mine.filter_map(|call| call["function"]["arguments"].as_str())
            .collect()
    };
    assert_eq!(arguments(0), first["arguments"]);
    assert_eq!(arguments(1), "{\"code\": \"ABC-300\"}");
    let last = events.last().unwrap();
    assert_eq!(last["choices"][0]["finish_reason"], "tool_calls");

    let body = server
        .post(CHAT, &ask(json!({"parallel_tool_calls": false})))
        .json();
    let calls = body["choices"][0]["message"]["tool_calls"]
        .as_array()
        .unwrap()
        .len();
    assert_eq!(calls, 1);
    // Cut off in a call, and with calls that nobody wants.
    let cut = CALLS.find("ABC-300").unwrap();
    for (more, reason) in [
        (json!({"max_tokens": 40}), "length"),
        (json!({"max_tokens": cut - 60}), "length"),
        (json!({"tool_choice": "none"}), "stop"),
        (json!({"tools": null}), "stop"),
    ] {
        let body = server
            .post(CHAT, &with(ask(json!({})), more.clone()))
            .json();
        assert_eq!(body["choices"][0]["finish_reason"], reason, "{more}");
        if reason == "stop" {
            assert!(body["choices"][0]["message"].get("tool_calls").is_none());
        }
    }
    // One call is whole, the other is not.
    for (more, reason) in [
        (json!({"stop": "ABC-300"}), "stop"),
        (json!({"max_tokens": cut - 45}), "length"),
    ] {
        let body = with(ask(json!({})), more);
        let whole = server.post(CHAT, &body).json();
        assert_eq!(whole["choices"][0]["finish_reason"], reason);
        let calls = whole["choices"][0]["message"]["tool_calls"].as_array();
        assert_eq!(calls.unwrap().len(), 1);
        assert_eq!(calls.unwrap()[0]["function"], first);
        let events = server.post(CHAT, &with(body, json!({"stream": true})));
        let events = events.events();
        assert_eq!(
            events.last().unwrap()["choices"][0]["finish_reason"],
            reason
        );
    }
    server.stop();

    // The model ends its answer in the middle of the second call, or leaves one and makes another.
    let (one, two) = CALLS.split_at(CALLS.rfind("<tool_call>").unwrap());
    let left = one.replace("</parameter>\n</function>", "</function>");
    for answer in [CALLS[..cut].to_string(), format!("{left}{two}")] {
        let setup = Setup {
            answer: answer.leak(),
            ..Setup::default()
        };
        let server = Server::start(setup, |_| {});
        let whole = server.post(CHAT, &ask(json!({}))).json();
        assert_eq!(whole["choices"][0]["finish_reason"], "stop");
        let calls = whole["choices"][0]["message"]["tool_calls"].as_array();
        for call in calls.unwrap() {
            let arguments = call["function"]["arguments"].as_str().unwrap();
            assert!(serde_json::from_str::<Value>(arguments).is_ok());
        }
        assert_eq!(calls.unwrap().len(), 1);
        let events = server.post(CHAT, &ask(json!({"stream": true}))).events();
        assert_eq!(
            events.last().unwrap()["choices"][0]["finish_reason"],
            "stop"
        );
        server.stop();
    }

    // Only blanks before a call are no content at all.
    let setup = Setup {
        answer: "I look.</think>\n\n<tool_call>\n<function=stock>\n</function>\n</tool_call>",
        ..Setup::default()
    };
    let server = Server::start(setup, |_| {});
    let body = server.post(CHAT, &ask(json!({}))).json();
    let message = &body["choices"][0]["message"];
    assert_eq!(message["content"], Value::Null);
    assert_eq!(message["tool_calls"][0]["function"]["arguments"], "{}");
    server.stop();
}
