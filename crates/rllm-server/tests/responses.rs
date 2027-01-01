//! `/v1/responses` over real connections.
#[allow(dead_code)]
mod common;

use common::*;
use rllm_server::{
    App, Config,
    engine_thread::{EngineHandle, Options},
    openai::responses,
    vision::FakeEncoder,
};
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    io::BufRead,
    path::Path,
    sync::Arc,
    time::{Duration, Instant},
};

const RESPONSES: &str = "/v1/responses";
const REASONING: &str = "Let me see.";
const CONTENT: &str = "Xin chào, ệ và 🙂.";
const CALLS: &str = "I look.</think>On it.\n\n\
                     <tool_call>\n<function=exec_command>\n<parameter=cmd>\nls /\n</parameter>\n\
                     <parameter=yield>\n5\n</parameter>\n</function>\n</tool_call>\n\
                     <tool_call>\n<function=mcp__docs__find>\n<parameter=q>\nệ \"x\"\n</parameter>\n\
                     </function>\n</tool_call>";

fn ask(more: Value) -> Value {
    with(json!({"model": MODEL, "input": "hi"}), more)
}
fn with(mut body: Value, more: Value) -> Value {
    for (name, value) in more.as_object().unwrap() {
        body[name] = value.clone();
    }
    body
}
/// The tools the scripted calls are for, as Codex sends its own.
fn tools() -> Value {
    json!([
        {"type": "function", "name": "exec_command", "description": "Run a command.",
         "strict": false, "parameters": {"type": "object", "properties":
            {"cmd": {"type": "string"}, "yield": {"type": "number"}}}},
        {"type": "namespace", "name": "mcp__docs", "description": "The docs.", "tools": [
            {"type": "function", "name": "find", "description": "Find.", "strict": false,
             "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}]},
        {"type": "web_search", "external_web_access": false}])
}
fn arguments() -> [Value; 2] {
    [json!({"cmd": "ls /", "yield": 5}), json!({"q": "ệ \"x\""})]
}
fn calling() -> Setup {
    Setup {
        answer: CALLS,
        ..Setup::default()
    }
}

/// The events of a stream. Each has the type its name says, and they are numbered.
fn events(body: &str) -> Vec<Value> {
    let events = body.split_terminator("\n\n").enumerate().map(|(n, event)| {
        let (name, data) = event.split_once('\n').unwrap();
        let data: Value = serde_json::from_str(data.strip_prefix("data: ").unwrap()).unwrap();
        assert_eq!(name, format!("event: {}", data["type"].as_str().unwrap()));
        assert_eq!(data["sequence_number"], n);
        data
    });
    events.collect()
}

/// Takes the bytes out of the logprobs of a part: the events of a text do not have them.
fn bare(part: &mut Value) {
    let all = part.get_mut("logprobs").and_then(Value::as_array_mut);
    for one in all.into_iter().flatten() {
        let object = one.as_object_mut().unwrap();
        object.remove("bytes").expect("the bytes of a token");
        for top in one["top_logprobs"].as_array_mut().unwrap() {
            let object = top.as_object_mut().unwrap();
            object.remove("bytes").expect("the bytes of a token");
        }
    }
}

/// Reads a stream as a strict client does: checks the order of the events and that they say the
/// same thing twice, and returns the last answer object. An item that failed may stay open.
fn assemble(events: &[Value]) -> Value {
    let first = &events[0];
    assert_eq!(first["type"], "response.created");
    assert_eq!(events[1]["type"], "response.in_progress");
    let id = &first["response"]["id"];
    let mut output: Vec<Value> = Vec::new();
    let mut open: Option<Value> = None;
    // The part that is being written, and the text of its deltas.
    let mut part: Option<Value> = None;
    let (last, middle) = events[1..].split_last().unwrap();
    for event in middle {
        let kind = event["type"].as_str().unwrap();
        if kind == "response.in_progress" {
            assert_eq!(event["response"]["status"], "in_progress");
            assert_eq!(event["response"]["id"], *id);
            assert_eq!(event["response"]["output"], json!(output));
            continue;
        }
        assert_eq!(event["output_index"], output.len(), "{event}");
        if kind == "response.output_item.added" {
            assert!(open.is_none(), "two open items");
            assert_eq!(event["item"]["status"], "in_progress");
            open = Some(event["item"].clone());
            continue;
        }
        let item = open.as_mut().expect("an open item");
        if kind != "response.output_item.done" {
            assert_eq!(event["item_id"], item["id"]);
        }
        let texts = match item["type"].as_str().unwrap() {
            "reasoning" => "response.reasoning_text.",
            "message" => "response.output_text.",
            "function_call" => "response.function_call_arguments.",
            other => panic!("{other}"),
        };
        match kind {
            "response.content_part.added" => {
                assert!(part.is_none() && item["content"] == json!([]));
                assert_eq!(
                    (&event["content_index"], &event["part"]["text"]),
                    (&json!(0), &json!(""))
                );
                part = Some(event["part"].clone());
            }
            "response.content_part.done" => {
                let mut done = event["part"].clone();
                bare(&mut done);
                assert_eq!(part.take().unwrap(), done);
                item["content"] = json!([event["part"]]);
            }
            "response.output_item.done" => {
                assert!(part.is_none());
                let mut done = event["item"].clone();
                assert_ne!(done["status"], "in_progress");
                output.push(done.clone());
                // What only the end knows.
                if let Some(status) = item.get("status") {
                    done["status"] = status.clone();
                }
                assert_eq!(done, *item);
                open = None;
            }
            kind if kind.strip_prefix(texts) == Some("delta") => {
                assert_ne!(event["delta"], "");
                if item["type"] == "message" {
                    let scored = event["logprobs"].as_array().unwrap().iter().cloned();
                    let part = part.as_mut().expect("an open part");
                    part["logprobs"].as_array_mut().unwrap().extend(scored);
                }
                let to = match &mut part {
                    Some(part) => &mut part["text"],
                    None => &mut item["arguments"],
                };
                let text = to.as_str().unwrap().to_string() + event["delta"].as_str().unwrap();
                *to = json!(text);
            }
            kind if kind.strip_prefix(texts) == Some("done") => match &part {
                Some(part) => {
                    assert_eq!(part["text"], event["text"]);
                    assert_eq!(part.get("logprobs"), event.get("logprobs"));
                }
                None => {
                    assert_eq!(item["arguments"], event["arguments"]);
                    assert_eq!(item["name"], event["name"]);
                }
            },
            other => panic!("{other} in {item}"),
        }
    }
    let kind = last["type"].as_str().unwrap();
    let whole = &last["response"];
    let status = whole["status"].as_str().unwrap();
    assert_eq!(kind, format!("response.{status}"));
    assert!(["completed", "incomplete", "failed"].contains(&status));
    assert!(open.is_none() || status == "failed");
    assert_eq!((&whole["id"], &whole["output"]), (id, &json!(output)));
    whole.clone()
}

/// With its IDs numbered in the order they come, and without its time.
fn masked(value: &Value) -> Value {
    fn walk(value: &mut Value, ids: &mut HashMap<String, usize>) {
        match value {
            Value::Object(fields) => {
                for (name, value) in fields {
                    if name == "created_at" {
                        *value = json!(0);
                    }
                    walk(value, ids);
                }
            }
            Value::Array(items) => items.iter_mut().for_each(|item| walk(item, ids)),
            Value::String(text) => {
                let id = text.split_once('_').filter(|(kind, id)| {
                    ["resp", "rs", "msg", "fc", "call"].contains(kind)
                        && id.len() == 16
                        && id.bytes().all(|b| b.is_ascii_hexdigit())
                });
                if let Some((kind, _)) = id {
                    let kind = kind.to_string();
                    let next = ids.len();
                    let n = *ids.entry(text.clone()).or_insert(next);
                    *text = format!("{kind}_{n}");
                }
            }
            _ => {}
        }
    }
    let mut value = value.clone();
    walk(&mut value, &mut HashMap::new());
    value
}

/// Every event of three answers, byte for byte but for IDs and times: one with reasoning, text and
/// two calls, one that reaches its limit, and one that fails. `RLLM_BLESS=1` writes the files anew.
#[test]
fn the_streams_are_the_recorded_ones() {
    let whole = json!({"stream": true, "store": false, "tools": tools(), "metadata": {"a": "b"},
        "instructions": "Be brief.", "include": ["reasoning.encrypted_content"],
        "reasoning": {"effort": "low", "summary": "auto"}, "max_output_tokens": 500});
    let short = |limit| json!({"stream": true, "max_output_tokens": limit});
    for (name, body, fail_at) in [
        ("responses-stream", whole, None),
        ("responses-incomplete", short(11), None),
        ("responses-failed", short(500), Some(11)),
    ] {
        let server = Server::start(calling(), move |m| {
            m.slice = 1000;
            m.cached = 7;
            if fail_at.is_some() {
                m.slice = 5;
                m.fail_at = fail_at;
            }
        });
        let reply = server.post(RESPONSES, &ask(body));
        server.stop();
        let kind = "content-type: text/event-stream; charset=utf-8\r\n";
        assert!(reply.head.contains(kind));
        let events = events(&reply.body);
        assemble(&events);
        let text: String = masked(&json!(events))
            .as_array()
            .unwrap()
            .iter()
            .map(|event| format!("{event}\n"))
            .collect();
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/golden/{name}.jsonl"));
        if std::env::var_os("RLLM_BLESS").is_some() {
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, &text).unwrap();
        }
        let recorded = std::fs::read_to_string(&path)
            .unwrap()
            .replace("\r\n", "\n");
        for (n, (got, want)) in text.lines().zip(recorded.lines()).enumerate() {
            assert_eq!(got, want, "event {n} of {name}");
        }
        assert_eq!(text.lines().count(), recorded.lines().count());
    }
}

#[test]
fn a_whole_answer_and_a_stream_say_the_same() {
    for slice in 1..=4 {
        let server = Server::start(calling(), move |m| {
            m.slice = slice;
            m.cached = 7;
            m.then(&tokenizer(), "Let me see.</think>Xin chào, ệ và 🙂.");
        });
        let reply = |body: &Value| {
            let whole = server.post(RESPONSES, body);
            assert_eq!(whole.status, 200, "{}", whole.body);
            assert!(whole.head.contains("content-type: application/json\r\n"));
            whole.json()
        };
        let body = ask(json!({"tools": tools()}));
        let calls = reply(&body);
        let text = reply(&body);
        let stream = server.post(RESPONSES, &with(body, json!({"stream": true})));
        let streamed = assemble(&events(&stream.body));
        assert_eq!(masked(&streamed), masked(&text));

        let output = text["output"].as_array().unwrap();
        let kinds: Vec<_> = output.iter().map(|item| &item["type"]).collect();
        assert_eq!(kinds, ["reasoning", "message"]);
        assert_eq!(
            output[0]["content"],
            json!([{"type": "reasoning_text", "text": REASONING}])
        );
        assert_eq!(output[0]["encrypted_content"], Value::Null);
        assert_eq!(output[0]["summary"], json!([]));
        assert_eq!(output[1]["content"][0]["text"], CONTENT);
        let drawn = REASONING.len() + CONTENT.len() + 2;
        let input = &text["usage"]["input_tokens"];
        assert_eq!(
            text["usage"],
            json!({"input_tokens": input,
                "input_tokens_details": {"cached_tokens": 7, "cache_write_tokens": 0},
                "output_tokens": drawn,
                "output_tokens_details": {"reasoning_tokens": REASONING.len()},
                "total_tokens": input.as_u64().unwrap() + drawn as u64})
        );
        assert_eq!(
            (&text["status"], &text["incomplete_details"], &text["error"]),
            (&json!("completed"), &Value::Null, &Value::Null)
        );
        assert_eq!(
            (&text["temperature"], &text["top_p"]),
            (&json!(1.0), &json!(0.95))
        );

        // The calls, by the names that the client gave its tools.
        let made = &calls["output"].as_array().unwrap()[2..];
        assert_eq!(calls["status"], "completed");
        assert_eq!(made.len(), 2);
        // The blanks before a call and between two are not part of the text.
        assert_eq!(calls["output"][1]["content"][0]["text"], "On it.");
        for (call, wanted) in made.iter().zip(arguments()) {
            assert_eq!(
                (&call["type"], &call["status"]),
                (&json!("function_call"), &json!("completed"))
            );
            let got: Value = serde_json::from_str(call["arguments"].as_str().unwrap()).unwrap();
            assert_eq!(got, wanted);
        }
        assert_eq!(
            (&made[0]["name"], made[0].get("namespace")),
            (&json!("exec_command"), None)
        );
        assert_eq!(
            (&made[1]["name"], &made[1]["namespace"]),
            (&json!("find"), &json!("mcp__docs"))
        );
        assert_ne!(made[0]["call_id"], made[1]["call_id"]);
        // The web search is not offered to the model, and the answer does not say it was.
        assert_eq!(calls["tools"], json!(tools().as_array().unwrap()[..2]));
        server.stop();
    }
}

/// Blanks count only with text around them, whatever slices they come in, also after reasoning.
#[test]
fn blanks_are_kept_in_a_text_and_dropped_around_calls() {
    const CALL: &str = "<tool_call>\n<function=exec_command>\n</function>\n</tool_call>";
    let answer = |text: &str| format!("Hm.</think>{}", text.replace("CALL", CALL)).leak();
    for (text, wanted) in [
        ("a \n b \n", json!(["a \n b \n"])),
        ("a\n\nCALL\n\nCALL\n", json!(["a", "CALL", "CALL"])),
        ("CALL\n b CALL", json!(["CALL", "b", "CALL"])),
        ("\n\n", json!([])),
        ("CALL\n\n", json!(["CALL"])),
    ] {
        for slice in [1, 3, 500] {
            let setup = Setup {
                answer: answer(text),
                ..Setup::default()
            };
            let server = Server::start(setup, move |m| m.slice = slice);
            let body = ask(json!({"tools": tools(), "stream": true}));
            let whole = assemble(&events(&server.post(RESPONSES, &body).body));
            let (thought, rest) = whole["output"].as_array().unwrap().split_first().unwrap();
            assert_eq!(thought["type"], "reasoning");
            let said = rest.iter().map(|item| match item["type"] == "message" {
                true => item["content"][0]["text"].clone(),
                false => json!("CALL"),
            });
            assert_eq!(said.collect::<Value>(), wanted, "{text:?}");
            server.stop();
        }
    }
}

#[test]
fn calls_are_dropped_where_none_or_one_is_wanted() {
    let server = Server::start(calling(), |_| {});
    for (more, count) in [
        (json!({}), 2),
        (json!({"tool_choice": "auto"}), 2),
        (json!({"parallel_tool_calls": false}), 1),
        (json!({"tool_choice": "none"}), 0),
        (json!({"tools": []}), 0),
        (json!({"tools": [{"type": "web_search"}]}), 0),
    ] {
        let body = with(ask(json!({"tools": tools(), "stream": true})), more.clone());
        let whole = assemble(&events(&server.post(RESPONSES, &body).body));
        let output = whole["output"].as_array().unwrap();
        let calls = output.iter().filter(|item| item["type"] == "function_call");
        assert_eq!(calls.count(), count, "{more}");
        assert_eq!(whole["status"], "completed");
    }
    server.stop();
}

/// Enough of a server to build prompts.
fn app() -> App {
    let options = Options {
        tokenizer: tokenizer(),
        end: Vec::new(),
        queue: 1,
        order: rllm_runtime::engine::ReadOrder::Arrival,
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
            context: 100_000,
            max_tokens: None,
            key: None,
            ping: Duration::ZERO,
            keep_alive: Duration::ZERO,
            responses: true,
            constrain: true,
            extras: None,
        },
        tokenizer: tokenizer(),
        engine,
        metrics: Arc::default(),
    }
}

fn rendered(app: &App, body: &Value) -> String {
    let prompt = responses::prompt(app, body.to_string().as_bytes()).unwrap();
    tokenizer().decode(&prompt.tokens).unwrap()
}

#[test]
fn a_conversation_becomes_the_prompt_of_the_template() {
    let app = app();
    let input = json!([
        {"type": "message", "role": "developer", "id": "msg_1",
         "content": [{"type": "input_text", "text": "Be kind."}]},
        {"role": "user", "content": [{"type": "input_text", "text": "Lo"},
                                     {"type": "input_text", "text": "ok"}]},
        {"type": "reasoning", "id": "rs_1", "summary": [],
         "content": [{"type": "reasoning_text", "text": "Two looks."}]},
        {"type": "message", "role": "assistant", "id": "msg_2", "status": "completed",
         "phase": "commentary",
         "content": [{"type": "output_text", "text": "On it.", "annotations": []}]},
        {"type": "function_call", "id": "fc_1", "call_id": "b", "name": "exec_command",
         "arguments": "{\"cmd\": \"ls\", \"yield\": 5}", "status": "completed"},
        {"type": "function_call", "call_id": "a", "name": "find", "namespace": "mcp__docs",
         "arguments": ""},
        {"type": "function_call_output", "call_id": "a",
         "output": [{"type": "input_text", "text": "none"}, {"type": "input_text", "text": " there"}]},
        {"type": "function_call_output", "call_id": "b", "output": "hello.txt"},
        {"role": "assistant", "content": "Done."},
        {"role": "user", "content": "Go on."},
        {"role": "system", "content": "Hurry."}]);
    let body = json!({"instructions": "Be brief.", "tools": tools(), "input": input});
    let text = rendered(&app, &body);
    let (start, rest) = text.split_once("</tool_call><|im_end|>\n").unwrap();
    let schemas = "<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"exec_command\", \
                   \"description\": \"Run a command.\", \"parameters\": {\"type\": \"object\", \
                   \"properties\": {\"cmd\": {\"type\": \"string\"}, \"yield\": {\"type\": \
                   \"number\"}}}, \"strict\": false}}\n{\"type\": \"function\", \"function\": \
                   {\"name\": \"mcp__docs__find\", \"description\": \"Find.\", \"parameters\": \
                   {\"type\": \"object\", \"properties\": {\"q\": {\"type\": \"string\"}}}, \
                   \"strict\": false}}\n</tools>";
    assert!(start.contains(schemas), "{start}");
    assert_eq!(
        rest,
        "<|im_start|>system\nBe brief.<|im_end|>\n\
         <|im_start|>system\nBe kind.<|im_end|>\n\
         <|im_start|>user\nLook<|im_end|>\n\
         <|im_start|>assistant\n<think>Two looks.</think>On it.\
         <tool_call>\n<function=exec_command>\n<parameter=cmd>\nls\n</parameter>\n\
         <parameter=yield>\n5\n</parameter>\n</function>\n</tool_call>\
         <tool_call>\n<function=mcp__docs__find>\n</function>\n</tool_call><|im_end|>\n\
         <|im_start|>tool\nhello.txt\n<|im_end|>\n\
         <|im_start|>tool\nnone there\n<|im_end|>\n\
         <|im_start|>assistant\n<think></think>Done.<|im_end|>\n\
         <|im_start|>user\nGo on.<|im_end|>\n\
         <|im_start|>system\nHurry.<|im_end|>\n\
         <|im_start|>assistant\n<think>"
    );
    // An item that was cut short is no hindrance where something follows it.
    let cut = json!({"type": "reasoning", "status": "incomplete", "summary": [],
                     "content": [{"type": "reasoning_text", "text": "Hal"}]});
    let user = json!({"role": "user", "content": "Go on."});
    let text = rendered(&app, &json!({"input": [cut, user]}));
    assert!(text.contains("<think>Hal</think><|im_end|>\n<|im_start|>user\nGo on."));
    // What a sub agent of Codex reports speaks as the user.
    let mail = json!({"input": [{"type": "agent_message", "id": "amsg_1", "author": "/root/a",
        "recipient": "/root", "content": [{"type": "input_text", "text": "Payload:\n"},
            {"type": "encrypted_content", "encrypted_content": "Done."}]}]});
    assert!(rendered(&app, &mail).contains("<|im_start|>user\nPayload:\nDone.<|im_end|>\n"));
    // A text is the shortest conversation.
    let short = rendered(&app, &json!({"input": "Look"}));
    let long = rendered(
        &app,
        &json!({"input": [{"role": "user", "content": "Look"}]}),
    );
    assert_eq!(short, long);
    assert!(short.ends_with("<|im_start|>user\nLook<|im_end|>\n<|im_start|>assistant\n<think>"));
}

/// Text between two calls of one answer comes as a message between them, for that is where the model
/// wrote it. Given back it begins a turn of its own, as in vLLM: the template has no place for text
/// after a call. No call and no output is lost by it.
#[test]
fn text_between_two_calls_keeps_its_place() {
    let call = |name: &str| format!("<tool_call>\n<function={name}>\n</function>\n</tool_call>");
    let setup = Setup {
        answer: format!("Hm.</think>A\n\n{}\nB\n{}", call("f"), call("g")).leak(),
        ..Setup::default()
    };
    let server = Server::start(setup, |_| {});
    let tools = json!([{"type": "function", "name": "f"}, {"type": "function", "name": "g"}]);
    let whole = server.post(RESPONSES, &ask(json!({"tools": tools}))).json();
    server.stop();
    let output = whole["output"].as_array().unwrap();
    let kinds: Vec<_> = output.iter().map(|item| &item["type"]).collect();
    let wanted = [
        "reasoning",
        "message",
        "function_call",
        "message",
        "function_call",
    ];
    assert_eq!(kinds, wanted);
    let mut input = output.clone();
    for (call, said) in [(2, "1"), (4, "2")] {
        let id = &output[call]["call_id"];
        input.push(json!({"type": "function_call_output", "call_id": id, "output": said}));
    }
    let text = rendered(&app(), &json!({"input": input}));
    let turns = format!(
        "<|im_start|>assistant\n<think>Hm.</think>A{}<|im_end|>\n\
         <|im_start|>assistant\n<think></think>B{}<|im_end|>\n\
         <|im_start|>tool\n1\n<|im_end|>\n<|im_start|>tool\n2\n<|im_end|>\n",
        call("f"),
        call("g")
    );
    assert!(text.contains(&turns), "{text}");
}

/// Codex puts a goal or an approved plan into the history as the output of a tool that nobody
/// called, and it stays there. It takes nothing from the outputs that do answer a call.
#[test]
fn an_output_may_answer_no_call() {
    let app = app();
    let goal = json!({"type": "function_call_output", "name": "goal_objective",
                      "namespace": "agent", "output": "Fix it."});
    for goal in [goal.clone(), with(goal, json!({"call_id": null}))] {
        let user = json!({"role": "user", "content": "hi"});
        let text = rendered(&app, &json!({"input": [user, goal]}));
        assert!(text.ends_with(
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>tool\nFix it.\n<|im_end|>\n\
             <|im_start|>assistant\n<think>"
        ));
        let call = |id: &str| {
            json!({"type": "function_call", "call_id": id, "name": "f",
                                          "arguments": "{}"})
        };
        let out = |id: &str| json!({"type": "function_call_output", "call_id": id, "output": id});
        let input = json!([
            user,
            goal,
            call("a"),
            call("b"),
            out("b"),
            out("a"),
            user,
            goal
        ]);
        let text = rendered(&app, &json!({"input": input}));
        let turns = "<|im_start|>tool\na\n<|im_end|>\n<|im_start|>tool\nb\n<|im_end|>\n\
                     <|im_start|>user\nhi<|im_end|>\n<|im_start|>tool\nFix it.\n<|im_end|>\n";
        assert!(text.contains(turns), "{text}");
    }
}

/// The next request of a client goes on where the answer ended, when it gives the items back as
/// Codex and the SDK of OpenAI do: the reasoning with its text.
#[test]
fn what_a_client_gives_back_is_what_the_model_wrote() {
    let server = Server::start(calling(), |_| {});
    let first = json!([{"role": "user", "content": "hi"}]);
    let body = ask(json!({"input": first, "tools": tools(),
                          "include": ["reasoning.encrypted_content"]}));
    let whole = server.post(RESPONSES, &body).json();
    server.stop();
    let next = |keep: &dyn Fn(Value) -> Value| {
        let mut input = first.as_array().unwrap().clone();
        input.extend(
            whole["output"]
                .as_array()
                .unwrap()
                .iter()
                .cloned()
                .map(keep),
        );
        for item in whole["output"].as_array().unwrap() {
            if item["type"] == "function_call" {
                input.push(
                    json!({"type": "function_call_output", "call_id": item["call_id"],
                                  "output": "ok"}),
                );
            }
        }
        json!({"input": input, "tools": tools()})
    };
    let app = app();
    let before = rendered(&app, &body);
    let all = rendered(&app, &next(&|item| item));
    // The template takes the blanks before a call away, as in chat.
    let written = CALLS
        .replace("On it.\n\n", "On it.")
        .replace("</tool_call>\n", "</tool_call>");
    assert!(
        all.starts_with(&(before + &written + "<|im_end|>\n")),
        "{all}"
    );
    // Without its text nothing is left, and that is no error.
    let nothing = next(&|mut item| {
        if item["type"] == "reasoning" {
            item = json!({"type": "reasoning", "summary": [], "encrypted_content": null});
        }
        item
    });
    assert!(rendered(&app, &nothing).contains("<think></think>On it."));
    let summary = next(&|mut item| {
        if item["type"] == "reasoning" {
            item = json!({"type": "reasoning", "summary": [
                {"type": "summary_text", "text": "One."}, {"type": "summary_text", "text": "Two."}]});
        }
        item
    });
    assert!(rendered(&app, &summary).contains("<think>One.\n\nTwo.</think>On it."));
}

/// Where vLLM's own reading decides the tokens of the prompt.
#[test]
fn small_forms_give_the_tokens_of_vllm() {
    let app = app();
    // An empty namespace is none.
    let call = |more: Value| {
        let call = json!({"type": "function_call", "call_id": "a", "name": "f", "arguments": "{}"});
        rendered(&app, &json!({"input": [with(call, more)]}))
    };
    assert!(call(json!({"namespace": ""})).contains("<function=f>"));
    assert_eq!(call(json!({"namespace": ""})), call(json!({})));
    assert!(call(json!({"namespace": "n"})).contains("<function=n__f>"));

    // A tool that lacks something shows so, and the calls of it are read.
    let bare = json!([{"type": "function", "name": "f"},
        {"type": "namespace", "name": "n", "tools": [{"type": "function", "name": "g",
            "description": null, "parameters": null, "strict": null}]}]);
    let shown = "<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"f\", \
                 \"description\": null, \"parameters\": null}}\n{\"type\": \"function\", \
                 \"function\": {\"name\": \"n__g\", \"description\": null, \"parameters\": \
                 null}}\n</tools>";
    let text = rendered(&app, &json!({"input": "hi", "tools": bare}));
    assert!(text.contains(shown), "{text}");
    let setup = Setup {
        answer: "</think><tool_call>\n<function=n__g>\n<parameter=a>\nb\n</parameter>\n\
                 </function>\n</tool_call>",
        ..Setup::default()
    };
    let server = Server::start(setup, |_| {});
    let whole = server.post(RESPONSES, &ask(json!({"tools": bare}))).json();
    server.stop();
    let made = &whole["output"][0];
    assert_eq!(
        (&made["name"], &made["namespace"]),
        (&json!("g"), &json!("n"))
    );
    assert_eq!(made["arguments"], "{\"a\": \"b\"}");

    // The texts of a message between agents are one, so that no token ends at their seam; an image
    // still parts them. The tokenizer of the tests has only bytes, so the parts are looked at.
    let texts = |content: Value| {
        let input = json!([{"type": "agent_message", "author": "/a", "recipient": "/",
                            "content": content}]);
        responses::messages(input, None).unwrap()[0]["content"].clone()
    };
    let text = |text: &str| json!({"type": "input_text", "text": text});
    let secret = |text: &str| json!({"type": "encrypted_content", "encrypted_content": text});
    let chat = |text: &str| json!({"type": "text", "text": text});
    let image = json!({"type": "input_image", "image_url": "data:,"});
    assert_eq!(
        texts(json!([text("Payload:\n"), secret("\nDo"), text("ne.")])),
        json!([chat("Payload:\n\nDone.")])
    );
    assert_eq!(
        texts(json!([text("a"), text("b"), image, text("c"), secret("d")])),
        json!([chat("ab"), {"type": "image_url", "image_url": {"url": "data:,"}}, chat("cd")])
    );
}

#[test]
fn effort_is_read_as_in_chat() {
    let app = app();
    let told = |more: Value| {
        let text = rendered(&app, &with(json!({"input": "hi"}), more));
        let effort = text.split_once("effort is set to ").unwrap().1;
        let effort = effort.split_once('.').unwrap().0.to_string();
        assert_eq!(effort == "off", text.ends_with("<think></think>"));
        effort
    };
    for (more, wanted) in [
        (json!({}), "high"),
        (json!({"reasoning": null}), "high"),
        // What Codex sends for a model it does not know.
        (json!({"reasoning": {"summary": "auto"}}), "high"),
        (json!({"reasoning": {"effort": null}}), "high"),
        (json!({"reasoning": {"effort": "none"}}), "off"),
        (
            json!({"reasoning": {"effort": "low", "context": "all_turns"}}),
            "low",
        ),
        (json!({"reasoning": {"effort": "high"}}), "high"),
        (json!({"reasoning": {"effort": "xhigh"}}), "xhigh"),
        (
            json!({"chat_template_kwargs": {"enable_thinking": false}}),
            "off",
        ),
    ] {
        assert_eq!(told(more.clone()), wanted, "{more}");
    }
    let server = Server::start(Setup::default(), |_| {});
    for (effort, words) in [
        ("minimal", "unsupported reasoning_effort value: 'minimal'"),
        ("medium", "unsupported reasoning_effort value: 'medium'"),
        ("max", "unsupported reasoning_effort value: 'max'"),
        ("off", "Input should be 'none', 'minimal'"),
        ("ultra", "Input should be 'none', 'minimal'"),
    ] {
        let reply = server.post(RESPONSES, &ask(json!({"reasoning": {"effort": effort}})));
        let message = reply.json()["error"]["message"].clone();
        assert_eq!(reply.status, 400, "{effort}");
        assert!(message.as_str().unwrap().contains(words), "{message}");
        // The same words as in chat.
        let chat = json!({"messages": [{"role": "user", "content": "hi"}],
                          "reasoning_effort": effort});
        let chat = server.post(CHAT, &chat);
        assert_eq!(chat.status, 400);
        if words.starts_with("unsupported") {
            assert_eq!(chat.json()["error"]["message"], message);
        }
    }
    server.stop();
}

#[test]
fn what_is_not_supported_is_refused_by_its_name() {
    let server = Server::start(Setup::default(), |_| {});
    let user = json!({"role": "user", "content": "hi"});
    let item = |item: Value| json!({"input": [user, item]});
    let part = |part: Value| json!({"input": [{"role": "user", "content": [part]}]});
    let tool = |tool: Value| json!({"tools": [tools()[0], tool]});
    for (more, param, words) in [
        // Something kept on the server.
        (
            json!({"previous_response_id": "resp_1"}),
            "previous_response_id",
            "keeps nothing",
        ),
        (
            json!({"conversation": {"id": "conv_1"}}),
            "conversation",
            "keeps nothing",
        ),
        (
            json!({"prompt": {"id": "pmpt_1"}}),
            "prompt",
            "keeps nothing",
        ),
        (json!({"background": true}), "background", "`background`"),
        (
            item(json!({"type": "item_reference", "id": "msg_1"})),
            "input.1",
            "`item_reference`",
        ),
        // What would change the answer.
        (
            json!({"tool_choice": "required", "tools": tools()}),
            "tool_choice",
            "`tool_choice`",
        ),
        (
            json!({"tool_choice": {"type": "function", "name": "exec_command"}, "tools": tools()}),
            "tool_choice",
            "`tool_choice`",
        ),
        (
            json!({"text": {"format": {"type": "json_object"}}}),
            "text.format",
            "`text.format`",
        ),
        (
            json!({"text": {"format": {"type": "json_schema", "name": "a", "schema": {}}}}),
            "text.format",
            "`text.format`",
        ),
        (
            json!({"text": {"format": "text"}}),
            "text.format",
            "`text.format`",
        ),
        (
            json!({"include": ["message.output_text.logprobs"]}),
            "include",
            "logprobs",
        ),
        (json!({"top_logprobs": 2}), "top_logprobs", "`top_logprobs`"),
        (
            json!({"presence_penalty": 0.5}),
            "presence_penalty",
            "`presence_penalty`",
        ),
        // Tools that this server cannot run or call.
        (
            tool(json!({"type": "custom", "name": "apply_patch", "format": {"type": "grammar"}})),
            "tools.1",
            "`custom`",
        ),
        (
            tool(json!({"type": "tool_search", "execution": "client"})),
            "tools.1",
            "`tool_search`",
        ),
        (
            tool(json!({"type": "file_search", "vector_store_ids": []})),
            "tools.1",
            "`file_search`",
        ),
        (
            tool(json!({"type": "mcp", "server_label": "a"})),
            "tools.1",
            "`mcp`",
        ),
        (
            tool(json!({"type": "image_generation"})),
            "tools.1",
            "`image_generation`",
        ),
        (
            tool(
                json!({"type": "namespace", "name": "a", "tools": [{"type": "custom", "name": "b"}]}),
            ),
            "tools.1.tools.0",
            "`custom`",
        ),
        (
            json!({"tools": [{"type": "function", "name": "a__b"},
            {"type": "namespace", "name": "a", "tools": [{"type": "function", "name": "b"}]}]}),
            "tools",
            "`a__b`",
        ),
        // Items and parts.
        (
            item(json!({"type": "custom_tool_call", "call_id": "a", "name": "b", "input": ""})),
            "input.1",
            "`custom_tool_call`",
        ),
        (
            item(json!({"type": "web_search_call", "status": "completed"})),
            "input.1",
            "`web_search_call`",
        ),
        (
            item(json!({"type": "additional_tools", "role": "developer", "tools": []})),
            "input.1",
            "`additional_tools`",
        ),
        (
            item(json!({"type": "reasoning", "summary": [], "encrypted_content": "gAAAAAB"})),
            "input.1.encrypted_content",
            "cannot read encrypted",
        ),
        (
            item(
                json!({"type": "message", "role": "assistant", "status": "incomplete",
            "content": [{"type": "output_text", "text": "On"}]}),
            ),
            "input.1",
            "unfinished",
        ),
        (
            item(
                json!({"type": "reasoning", "status": "in_progress", "summary": [],
                "content": [{"type": "reasoning_text", "text": "Hal"}]}),
            ),
            "input.1",
            "unfinished",
        ),
        (
            item(json!({"type": "reasoning", "status": "incomplete", "summary": []})),
            "input.1",
            "unfinished",
        ),
        (
            part(json!({"type": "input_file", "file_id": "a"})),
            "input.0.content.0",
            "`input_file`",
        ),
        (
            part(json!({"type": "input_audio", "audio_url": "a"})),
            "input.0.content.0",
            "`input_audio`",
        ),
        (
            part(json!({"type": "input_image", "file_id": "a"})),
            "input.0.content.0",
            "`image_url`",
        ),
        (json!({"input": []}), "input", "non-empty"),
        (
            json!({"max_output_tokens": 0}),
            "max_output_tokens",
            "at least 1",
        ),
    ] {
        for stream in [false, true] {
            let body = with(ask(more.clone()), json!({"stream": stream}));
            let reply = server.post(RESPONSES, &body);
            let error = reply.json()["error"].clone();
            assert_eq!((reply.status, &error["code"]), (400, &json!(400)), "{more}");
            assert_eq!(
                (&error["type"], &error["param"]),
                (&json!("BadRequestError"), &json!(param)),
                "{more}"
            );
            assert!(
                error["message"].as_str().unwrap().contains(words),
                "{error}"
            );
        }
    }
    // A wrong form, which is found first.
    for (more, param) in [
        (json!({"input": null}), "body.input"),
        (json!({"input": 5}), "body.input"),
        (json!({"input": ["hi"]}), "body.input.0"),
        (json!({"input": [{"type": 5}]}), "body.input.0.type"),
        (
            json!({"input": [{"role": "robot", "content": "hi"}]}),
            "body.input.0.role",
        ),
        (json!({"input": [{"content": "hi"}]}), "body.input.0.role"),
        (json!({"input": [{"role": "user"}]}), "body.input.0.content"),
        (
            json!({"input": [{"role": "user", "content": 5}]}),
            "body.input.0.content",
        ),
        (
            json!({"input": [{"role": "user", "content": ["hi"]}]}),
            "body.input.0.content.0.type",
        ),
        (
            json!({"input": [{"role": "user", "content": [{"type": "input_text"}]}]}),
            "body.input.0.content.0.text",
        ),
        (
            json!({"input": [{"type": "function_call", "call_id": "a", "name": "b"}]}),
            "body.input.0.arguments",
        ),
        (
            json!({"input": [{"type": "function_call", "call_id": "a", "name": "b", "arguments": {}}]}),
            "body.input.0.arguments",
        ),
        (
            json!({"input": [{"type": "function_call_output", "call_id": 5, "output": "a"}]}),
            "body.input.0.call_id",
        ),
        (
            json!({"input": [{"type": "function_call_output", "call_id": "a"}]}),
            "body.input.0.output",
        ),
        (
            json!({"input": [{"type": "reasoning", "content": "a"}]}),
            "body.input.0.content",
        ),
        (
            json!({"input": [{"type": "reasoning", "summary": ["a"]}]}),
            "body.input.0.summary.0.text",
        ),
        (
            json!({"input": [{"type": "reasoning", "encrypted_content": 5}]}),
            "body.input.0.encrypted_content",
        ),
        (json!({"instructions": 5}), "body.instructions"),
        (json!({"max_output_tokens": -1}), "body.max_output_tokens"),
        (json!({"temperature": "hot"}), "body.temperature"),
        (json!({"stream": "yes"}), "body.stream"),
        (json!({"store": "yes"}), "body.store"),
        (json!({"metadata": []}), "body.metadata"),
        (json!({"truncation": "middle"}), "body.truncation"),
        (json!({"include": ["everything"]}), "body.include"),
        (json!({"reasoning": "high"}), "body.reasoning"),
        (
            json!({"reasoning": {"effort": "extreme"}}),
            "body.reasoning.effort",
        ),
        (json!({"text": []}), "body.text"),
        (json!({"tools": {}}), "body.tools"),
        (json!({"tools": ["a"]}), "body.tools.0.type"),
        // The form of chat, where the function is an object of its own.
        (
            json!({"tools": [{"type": "function", "function": {"name": "a"}}]}),
            "body.tools.0.name",
        ),
        (
            json!({"tools": [{"type": "function", "name": "a", "parameters": 5}]}),
            "body.tools.0.parameters",
        ),
        (
            json!({"tools": [{"type": "namespace", "name": "a"}]}),
            "body.tools.0.tools",
        ),
    ] {
        let reply = server.post(RESPONSES, &ask(more.clone()));
        let error = reply.json()["error"].clone();
        assert_eq!(reply.status, 400, "{more}");
        assert_eq!(
            (&error["type"], &error["param"]),
            (&json!("Bad Request"), &json!(param)),
            "{more}"
        );
    }
    let reply = server.post(RESPONSES, &ask(json!({"model": "gpt-5"})));
    assert_eq!(
        (reply.status, &reply.json()["error"]["type"]),
        (404, &json!("NotFoundError"))
    );
    server.stop();
}

/// A server that can force the form of an answer and takes the fields that `--no-extras` refuses.
fn steering(answer: &'static str) -> Setup {
    Setup {
        answer,
        constrain: true,
        extras: Some(2),
        ..Setup::default()
    }
}
/// The answer to `body`, whole or in a stream, which must have ended.
fn whole(server: &Server, body: &Value, stream: bool) -> Value {
    let reply = server.post(RESPONSES, &with(body.clone(), json!({"stream": stream})));
    assert_eq!(reply.status, 200, "{}", reply.body);
    match stream {
        true => assemble(&events(&reply.body)),
        false => reply.json(),
    }
}

/// `text.format`: the model draws at random what the form lets through.
#[test]
fn an_answer_has_the_form_of_its_text_format() {
    let server = Server::start(steering("Hm.</think>No JSON at all."), |_| {});
    let schema = json!({"type": "object", "required": ["kind", "count"], "additionalProperties": false,
        "properties": {"kind": {"enum": ["a", "ộ"]}, "count": {"type": "integer"}}});
    let format = json!({"type": "json_schema", "name": "answer", "strict": true,
                        "schema": schema});
    for seed in 0..30 {
        for stream in [false, true] {
            let more = json!({"text": {"format": format}, "seed": seed,
                              "max_output_tokens": 3000});
            let said = whole(&server, &ask(more), stream);
            assert_eq!(said["status"], "completed");
            assert_eq!(said["text"], json!({"format": format}));
            let output = said["output"].as_array().unwrap();
            let kinds: Vec<_> = output.iter().map(|item| &item["type"]).collect();
            assert_eq!(kinds, ["reasoning", "message"]);
            let text = output[1]["content"][0]["text"].as_str().unwrap();
            let value: Value = serde_json::from_str(text).unwrap();
            assert_eq!(value.as_object().unwrap().len(), 2, "{text}");
            assert!(value["kind"] == "a" || value["kind"] == "ộ", "{text}");
            assert!(value["count"].is_number(), "{text}");
        }
    }
    let object = json!({"text": {"format": {"type": "json_object"}}, "seed": 1,
                        "tools": tools(), "tool_choice": "none", "max_output_tokens": 3000});
    let said = whole(&server, &ask(object), false);
    if said["status"] == "completed" {
        let text = said["output"][1]["content"][0]["text"].as_str().unwrap();
        assert!(serde_json::from_str::<Value>(text).unwrap().is_object());
    }
    assert_eq!(server.metric("rllm:formed_requests_total"), 61);
    server.stop();
}

/// With tools beside the format the words before the JSON are reasoning, and count as such. Those
/// before a call are a message.
#[test]
fn with_tools_the_words_before_the_json_are_reasoning() {
    let format = json!({"type": "json_schema", "name": "answer", "schema": {"type": "object",
        "required": ["n"], "additionalProperties": false, "properties": {"n": {"type": "integer"}}}});
    let call = "<tool_call>\n<function=exec_command>\n<parameter=cmd>\nls\n</parameter>\n</function>\n</tool_call>";
    for (says, kinds) in [
        ("\n\nIt is 5.", &["reasoning", "message"][..]),
        (
            &format!("\n\nI look.\n\n{call}"),
            &["reasoning", "message", "function_call"],
        ),
        (&format!("\n\n{call}"), &["reasoning", "function_call"]),
    ] {
        let server = Server::start(steering(format!("Hm.</think>{says}").leak()), |_| {});
        for seed in 0..10 {
            for stream in [false, true] {
                let more = json!({"text": {"format": format}, "seed": seed, "tools": tools(),
                    "max_output_tokens": 3000, "include": ["message.output_text.logprobs"]});
                let said = whole(&server, &ask(more), stream);
                assert_eq!(said["status"], "completed", "{said}");
                let output = said["output"].as_array().unwrap();
                let made: Vec<_> = output.iter().map(|item| &item["type"]).collect();
                assert_eq!(made, kinds, "{said}");
                let thought = &output[0]["content"][0]["text"];
                let tokens = &said["usage"]["output_tokens_details"]["reasoning_tokens"];
                if kinds.len() == 2 && kinds[1] == "message" {
                    assert_eq!(thought, "Hm.\n\nIt is 5.");
                    // One token for each byte, those of the note with the schema too.
                    let note = format!(
                        "\n\nThe answer as JSON that follows this JSON Schema:\n{}\n\n",
                        format["schema"]
                    );
                    assert_eq!(tokens, 13 + note.len());
                    let text = output[1]["content"][0]["text"].as_str().unwrap();
                    let value: Value = serde_json::from_str(text).unwrap();
                    assert!(value["n"].is_number(), "{text}");
                    let scored = output[1]["content"][0]["logprobs"].as_array().unwrap();
                    let scored = scored.iter().map(|one| one["token"].as_str().unwrap());
                    assert_eq!(scored.collect::<String>(), text);
                } else {
                    assert_eq!((thought, tokens), (&json!("Hm."), &json!(3)));
                }
            }
        }
        server.stop();
    }
}

/// A forced `tool_choice`. A tool of a namespace may be named as the client knows it.
#[test]
fn a_call_that_is_asked_for_is_made() {
    let server = Server::start(steering("Hm.</think>No call at all."), |_| {});
    let named = |name: &str| json!({"type": "function", "name": name});
    for (choice, shown, wanted) in [
        (json!("required"), json!("required"), None),
        (
            named("exec_command"),
            named("exec_command"),
            Some(("exec_command", None)),
        ),
        (
            named("mcp__docs__find"),
            named("mcp__docs__find"),
            Some(("find", Some("mcp__docs"))),
        ),
        (
            named("find"),
            named("mcp__docs__find"),
            Some(("find", Some("mcp__docs"))),
        ),
    ] {
        let mut ended = 0;
        for seed in 0..12 {
            let body = ask(
                json!({"tools": tools(), "tool_choice": choice, "seed": seed,
                "max_output_tokens": 3000, "parallel_tool_calls": false}),
            );
            let said = whole(&server, &body, seed % 2 == 1);
            assert_eq!(said["tool_choice"], shown);
            if said["status"] == "incomplete" {
                continue;
            }
            ended += 1;
            let output = said["output"].as_array().unwrap();
            assert_eq!(output.len(), 2, "{said}");
            let call = &output[1];
            assert_eq!(
                (&output[0]["type"], &call["type"]),
                (&json!("reasoning"), &json!("function_call"))
            );
            let arguments = call["arguments"].as_str().unwrap();
            let arguments: Value = serde_json::from_str(arguments).unwrap();
            for (name, value) in arguments.as_object().unwrap() {
                match name.as_str() {
                    "yield" => assert!(value.is_number()),
                    "cmd" | "q" => assert!(value.is_string()),
                    other => panic!("{other}"),
                }
            }
            if let Some((name, namespace)) = wanted {
                assert_eq!(call["name"], name);
                assert_eq!(call.get("namespace").and_then(Value::as_str), namespace);
            }
        }
        assert!(ended >= 6, "{choice}: {ended}");
    }
    // A tool without parameters may be called too.
    let bare = json!({"tools": [{"type": "function", "name": "now"}], "tool_choice": "required",
                      "parallel_tool_calls": false, "max_output_tokens": 3000});
    let said = whole(&server, &ask(bare), false);
    assert_eq!(said["output"][1]["name"], "now", "{said}");
    server.stop();
}

/// The logprobs of a message are those of its text, whole and in a stream, beside reasoning and
/// calls, which have none.
#[test]
fn a_message_has_the_logprobs_of_its_tokens() {
    let wants = json!({"include": ["message.output_text.logprobs"], "top_logprobs": 2,
                       "temperature": 0});
    // Without a stop string the text of a token is told at once. Each of these others begins in
    // the texts and does not go on so: the text waits, and is told with that of later tokens.
    for stop in [json!([]), json!(["n i!", ".\n\n!", "n chào!", "🙂!"])] {
        let wants = with(wants.clone(), json!({"stop": stop}));
        let server = Server::start(steering(CALLS), move |m| {
            m.then(&tokenizer(), "Let me see.</think>Xin chào, ệ và 🙂.");
            m.then(&tokenizer(), CALLS);
            m.then(&tokenizer(), "Let me see.</think>Xin chào, ệ và 🙂.");
        });
        for stream in [false, true] {
            for (text, more) in [("On it.", json!({"tools": tools()})), (CONTENT, json!({}))] {
                let said = whole(&server, &with(ask(wants.clone()), more), stream);
                assert_eq!(said["top_logprobs"], 2);
                let output = said["output"].as_array().unwrap();
                let part = &output[1]["content"][0];
                assert_eq!(part["text"], text);
                assert!(output[0]["content"][0].get("logprobs").is_none());
                let all = part["logprobs"].as_array().unwrap();
                let tokens = all.iter().map(|one| one["token"].as_str().unwrap());
                assert_eq!(tokens.collect::<String>(), text);
                // One for each token, which here is a byte.
                assert_eq!(all.len(), text.len());
                for one in all {
                    let keys: Vec<_> = one.as_object().unwrap().keys().collect();
                    assert_eq!(keys, ["token", "logprob", "bytes", "top_logprobs"]);
                    assert_eq!(one["top_logprobs"].as_array().unwrap().len(), 2);
                    assert!(one["logprob"].as_f64().unwrap() < 0.);
                }
            }
        }
        // Without them all is as before.
        let said = whole(&server, &ask(json!({})), true);
        assert_eq!(said["output"][1]["content"][0]["logprobs"], json!([]));
        assert!(said.get("top_logprobs").is_none());
        assert_eq!(server.metric("rllm:extras_requests_total"), 4);
        server.stop();
    }
}

/// What the messages of an answer say, and the tokens of their logprobs.
fn messages(said: &Value) -> Vec<(String, Vec<String>)> {
    let items = said["output"].as_array().unwrap().iter();
    let texts = items.filter(|item| item["type"] == "message").map(|item| {
        let part = &item["content"][0];
        let tokens = part["logprobs"].as_array().unwrap().iter();
        let tokens = tokens.map(|one| one["token"].as_str().unwrap().into());
        (part["text"].as_str().unwrap().into(), tokens.collect())
    });
    texts.collect()
}

/// A value of a call may hold the control tokens as text, and does not begin a message.
#[test]
fn a_mark_in_a_value_of_a_call_begins_no_message() {
    let wants = json!({"include": ["message.output_text.logprobs"], "temperature": 0,
                       "tools": [{"type": "function", "name": "now"}]});
    for mark in ["</think>", "</tool_call>", "<tool_call>", "<think>"] {
        let answer = format!(
            "Hm.</think>One<tool_call>\n<function=now>\n<parameter=q>\nx{mark}SECRET\n\
             </parameter>\n</function>\n</tool_call>\n\nTwo"
        );
        let server = Server::start(steering(Box::leak(answer.into_boxed_str())), |_| {});
        for stream in [false, true] {
            let said = whole(&server, &ask(wants.clone()), stream);
            let all: Vec<_> = messages(&said)
                .into_iter()
                .map(|(text, tokens)| (text, tokens.concat()))
                .collect();
            let same = |text: &str| (text.to_string(), text.to_string());
            assert_eq!(all, [same("One"), same("\n\nTwo")], "{mark}");
        }
        server.stop();
    }
}

/// The tokens of a stop string are not in the message, also after a blank that waited for them.
#[test]
fn a_stop_string_has_no_logprobs_in_a_message() {
    let server = Server::start(steering("Hm.</think>One STOP two."), |_| {});
    for (stop, text) in [("STOP", "One "), (" STOP", "One"), ("O", ""), ("ne S", "O")] {
        for stream in [false, true] {
            let wants = json!({"include": ["message.output_text.logprobs"], "temperature": 0,
                               "stop": stop});
            let all = messages(&whole(&server, &ask(wants), stream));
            let all: Vec<_> = all.iter().map(|(t, all)| (&**t, all.concat())).collect();
            match text {
                "" => assert_eq!(all, []),
                text => assert_eq!(all, [(text, text.to_string())], "{stop:?}"),
            }
        }
    }
    server.stop();
}

/// Answers at random, of texts, blanks, characters of several tokens, control tokens where they
/// belong and where not, calls and stop strings. The tokens of a message are its text: exactly
/// with a token for each byte, and with the real ones but for what the first and the last of them
/// say outside of it.
#[test]
fn the_logprobs_of_a_message_are_those_of_its_text() {
    let mut random = 1u64;
    let mut draw = move |n: usize| {
        random ^= random << 13;
        random ^= random >> 7;
        random ^= random << 17;
        (random % n as u64) as usize
    };
    let words = [
        "One",
        " two",
        " ",
        "\n\n",
        "ệ",
        "🙂",
        ".",
        " STOP",
        "ST",
        "Xin chào",
        "</think>",
        "<think>",
        "</tool_call>",
        "\n",
        "<",
        "a.\n\n",
    ];
    let mut scripts = Vec::new();
    for _ in 0..150 {
        let mut script = String::new();
        let mut some = |script: &mut String, most: usize| {
            for _ in 0..draw(most) {
                *script += words[draw(words.len())];
            }
            draw(2) == 0
        };
        some(&mut script, 4);
        script = script.replace("</think>", "") + "</think>";
        for _ in 0..3 {
            if some(&mut script, 7) {
                script += "<tool_call>\n<function=now>\n<parameter=q>\n";
                some(&mut script, 6);
                script += "\n</parameter>\n</function>\n</tool_call>";
            }
        }
        scripts.push(script);
    }
    let setup = || steering("</think>");
    let bytes = Some(tokenizer());
    for (exact, tokenizer) in [(true, bytes), (false, real_tokenizer())] {
        let Some(tokenizer) = tokenizer else { continue };
        let (said, all) = (tokenizer.clone(), scripts.clone());
        let server = server_with(setup(), tokenizer, move |m| {
            // Each is said twice, whole and in a stream.
            for script in all.iter().flat_map(|script| [script; 2]) {
                m.then(&said, script);
            }
        });
        whole(&server, &ask(json!({})), false);
        let (mut seen, mut calls) = (0, 0);
        for (i, script) in scripts.iter().enumerate() {
            let mut body = ask(json!({"include": ["message.output_text.logprobs"],
                "temperature": 0, "tools": [{"type": "function", "name": "now"}]}));
            if i % 2 == 0 {
                body["stop"] = json!(["STOP", "\n\n\n"]);
            }
            for stream in [false, true] {
                let reply = server.post(RESPONSES, &with(body.clone(), json!({"stream": stream})));
                if reply.status != 200 || reply.body.contains("event: response.failed") {
                    // A call that the model broke off.
                    continue;
                }
                let answer = match stream {
                    true => assemble(&events(&reply.body)),
                    false => reply.json(),
                };
                let kinds = answer["output"].as_array().unwrap().iter();
                calls += kinds.filter(|item| item["type"] == "function_call").count();
                for (text, tokens) in messages(&answer) {
                    seen += 1;
                    let joined = tokens.concat();
                    if exact {
                        assert_eq!(joined, text, "{script:?}");
                        continue;
                    }
                    let at = joined.find(&text);
                    let at = at.unwrap_or_else(|| panic!("{text:?} not in {tokens:?}: {script:?}"));
                    let after = joined.len() - at - text.len();
                    // Tokens without a text are parts of a character that another completes.
                    let mut whole = tokens.iter().filter(|token| !token.is_empty());
                    let first = whole.next().unwrap();
                    let last = whole.next_back().unwrap_or(first);
                    assert!(at < first.len(), "{text:?} in {tokens:?}: {script:?}");
                    assert!(after < last.len(), "{text:?} in {tokens:?}: {script:?}");
                }
            }
        }
        println!("LOGPROBS exact={exact}: {seen} messages beside {calls} calls");
        assert!(seen > 200 && calls > 50, "{seen} {calls}");
        server.stop();
    }
}

/// The forms of this interface hang on the flag of the forms, and not on that of the fields
/// beside them: without the latter alone they are still taken.
#[test]
fn forms_do_not_hang_on_the_flag_of_the_other_fields() {
    let forced = json!({"tools": [{"type": "function", "name": "now"}],
                        "tool_choice": "required", "max_output_tokens": 50});
    let object = json!({"text": {"format": {"type": "json_object"}}, "max_output_tokens": 50});
    let scores = json!({"include": ["message.output_text.logprobs"]});
    for (constrain, extras) in [(true, None), (false, Some(2)), (false, None)] {
        let setup = Setup {
            constrain,
            extras,
            ..steering("Hm.</think>One")
        };
        let server = Server::start(setup, |_| {});
        for (body, taken) in [
            (&forced, constrain),
            (&object, constrain),
            (&scores, extras.is_some()),
        ] {
            let status = server.post(RESPONSES, &ask(body.clone())).status;
            assert_eq!(status, if taken { 200 } else { 400 }, "{body}");
        }
        server.stop();
    }
}

/// Penalties and the limit of the reasoning do here what they do in chat.
#[test]
fn penalties_and_a_limit_of_the_reasoning_are_heeded() {
    let server = Server::start(steering("xxxxxxxx</think>aaaaaa"), |_| {});
    let said = |more: Value| {
        let said = whole(&server, &ask(with(json!({"temperature": 0}), more)), false);
        let text = |i: usize| said["output"][i]["content"][0]["text"].clone();
        (text(0), text(1), said)
    };
    let (reasoning, text, whole) = said(json!({}));
    assert_eq!((reasoning, text), (json!("xxxxxxxx"), json!("aaaaaa")));
    assert!(whole.get("presence_penalty").is_none());
    let (reasoning, text, whole) = said(json!({"thinking_token_budget": 3}));
    assert_eq!((reasoning, text), (json!("xxx"), json!("aaaaaa")));
    assert_eq!(
        whole["usage"]["output_tokens_details"]["reasoning_tokens"],
        3
    );
    let (_, text, whole) = said(json!({"frequency_penalty": 0.3, "thinking_token_budget": 0,
                                       "reasoning": {"effort": "none"}}));
    assert_ne!(text, "aaaaaa");
    assert_eq!(
        (&whole["presence_penalty"], &whole["frequency_penalty"]),
        (&json!(0.0), &json!(0.3))
    );
    server.stop();
}

/// What still cannot be taken where the fields are, by its name.
#[test]
fn what_cannot_be_steered_is_refused_by_its_name() {
    let server = Server::start(steering("Hm.</think>Hi."), |_| {});
    let format = |format: Value| json!({"text": {"format": format}});
    let schema =
        |schema: Value| format(json!({"type": "json_schema", "name": "a", "schema": schema}));
    let named = |name: &str| json!({"type": "function", "name": name});
    let same = |namespace: &str| {
        json!({"type": "namespace", "name": namespace,
               "tools": [{"type": "function", "name": "find"}]})
    };
    for (more, param, words) in [
        (
            schema(json!({"type": "integer", "multipleOf": 3})),
            "text.format",
            "`text.format.schema` is not supported",
        ),
        (
            format(json!({"type": "json_schema", "name": "a"})),
            "body.text.format.schema",
            "Field required",
        ),
        (
            format(json!({"type": "json_schema", "schema": {}})),
            "body.text.format.name",
            "Field required",
        ),
        (
            format(json!({"type": "grammar"})),
            "text.format",
            "\"grammar\"",
        ),
        (format(json!("text")), "text.format", "`text.format`"),
        (
            json!({"tool_choice": "required"}),
            "tool_choice",
            "`tools` must be set",
        ),
        (
            json!({"tool_choice": named("other"), "tools": tools()}),
            "tool_choice",
            "`other`",
        ),
        (
            json!({"tool_choice": named("find"), "tools": [same("a"), same("b")]}),
            "tool_choice",
            "a__find, b__find",
        ),
        (
            json!({"tool_choice": {"type": "allowed_tools", "mode": "auto", "tools": []},
                   "tools": tools()}),
            "tool_choice",
            "`tool_choice` may be",
        ),
        (
            // What is wrong with a schema is wrong also beside a call that is asked for.
            with(
                schema(json!({"not": {}})),
                json!({"tool_choice": "required", "tools": tools()}),
            ),
            "text.format",
            "`text.format.schema`",
        ),
        (json!({"top_logprobs": 2}), "top_logprobs", "`include`"),
        (
            json!({"include": ["message.output_text.logprobs"], "top_logprobs": 21}),
            "logprobs",
            "max allowed: 20",
        ),
        (
            json!({"thinking_token_budget": -2}),
            "thinking_token_budget",
            "non-negative",
        ),
    ] {
        let reply = server.post(RESPONSES, &ask(more.clone()));
        let error = reply.json()["error"].clone();
        assert_eq!(reply.status, 400, "{more}: {}", reply.body);
        assert_eq!(error["param"], param, "{more}: {error}");
        let message = error["message"].as_str().unwrap();
        assert!(message.contains(words), "{more}: {message}");
    }
    for more in [
        json!({"presence_penalty": 3}),
        json!({"repetition_penalty": 0}),
        json!({"n": 2}),
    ] {
        let reply = server.post(RESPONSES, &ask(more.clone()));
        assert_eq!(reply.status, 400, "{more}");
        let name = more.as_object().unwrap().keys().next().unwrap();
        assert!(
            reply.json()["error"]["message"]
                .as_str()
                .unwrap()
                .contains(&**name),
            "{more}"
        );
    }
    server.stop();
}

#[test]
fn what_changes_nothing_is_taken() {
    let server = Server::start(Setup::default(), |_| {});
    let plain = masked(&server.post(RESPONSES, &ask(json!({}))).json());
    for (more, counted) in [
        (json!({"store": true}), 0),
        (
            json!({"store": false, "background": false, "previous_response_id": null}),
            0,
        ),
        (json!({"stream_options": {"include_obfuscation": false}}), 0),
        (json!({"text": {"format": {"type": "text"}}}), 0),
        (json!({"text": {"verbosity": "low"}}), 1),
        (json!({"truncation": "auto"}), 0),
        (json!({"include": ["web_search_call.results"]}), 0),
        (json!({"top_logprobs": 0}), 0),
        (
            json!({"prompt_cache_key": "a", "client_metadata": {"a": "b"}, "service_tier": "auto",
                "safety_identifier": "a", "user": "a", "max_tool_calls": 5}),
            6,
        ),
        (
            json!({"prompt_cache_options": {"ttl": "30m"}, "prompt_cache_retention": "24h",
                "who_knows": 1}),
            3,
        ),
        (json!({"tools": [{"type": "web_search_preview"}]}), 1),
    ] {
        let before = server.metric("rllm:ignored_fields_total");
        let reply = server.post(RESPONSES, &ask(more.clone()));
        assert_eq!(reply.status, 200, "{more}: {}", reply.body);
        assert_eq!(masked(&reply.json()), plain, "{more}");
        assert_eq!(
            server.metric("rllm:ignored_fields_total") - before,
            counted,
            "{more}"
        );
    }
    assert_eq!(plain["store"], false);
    // What the answer repeats.
    let more = json!({"metadata": {"a": "b"}, "temperature": 0.7, "top_p": 0.5,
        "max_output_tokens": 50, "instructions": "Be brief.", "parallel_tool_calls": false,
        "reasoning": {"effort": "low"}});
    let whole = server.post(RESPONSES, &ask(more.clone())).json();
    for (name, value) in more.as_object().unwrap() {
        match name.as_str() {
            "reasoning" => assert_eq!(whole[name], json!({"effort": "low", "summary": null})),
            _ => assert_eq!(whole[name], *value),
        }
    }
    server.stop();
}

/// Codex knows a prompt that is too long only by the code that OpenAI gives.
#[test]
fn a_prompt_that_is_too_long_has_the_code_of_openai() {
    let setup = Setup {
        context: 200,
        ..Setup::default()
    };
    let server = Server::start(setup, |_| {});
    for truncation in ["disabled", "auto"] {
        let body = ask(json!({"input": "a".repeat(300), "truncation": truncation, "stream": true}));
        let reply = server.post(RESPONSES, &body);
        let error = reply.json()["error"].clone();
        assert_eq!(reply.status, 400);
        assert_eq!(
            (&error["code"], &error["param"]),
            (&json!("context_length_exceeded"), &json!("input"))
        );
        let words = "maximum context length is 200 tokens";
        assert!(error["message"].as_str().unwrap().contains(words));
    }
    server.stop();
}

#[test]
fn an_answer_that_reaches_its_limit_is_incomplete() {
    let server = Server::start(calling(), |_| {});
    let mut seen = HashMap::new();
    for limit in 1.. {
        let body = ask(json!({"tools": tools(), "max_output_tokens": limit}));
        let whole = server.post(RESPONSES, &body).json();
        let stream = server.post(RESPONSES, &with(body, json!({"stream": true})));
        let events = events(&stream.body);
        assert_eq!(masked(&assemble(&events)), masked(&whole));
        if whole["status"] == "completed" {
            break;
        }
        assert_eq!(whole["status"], "incomplete");
        assert_eq!(
            whole["incomplete_details"],
            json!({"reason": "max_output_tokens"})
        );
        assert_eq!(whole["usage"]["output_tokens"], limit);
        let output = whole["output"].as_array().unwrap();
        // Half a call is not there, and those that are there are whole.
        for call in output.iter().filter(|item| item["type"] == "function_call") {
            assert_eq!(call["status"], "completed");
            let arguments: Value =
                serde_json::from_str(call["arguments"].as_str().unwrap()).unwrap();
            assert!(self::arguments().contains(&arguments));
        }
        // Only the last item may be unfinished.
        for item in output.iter().rev().skip(1) {
            assert_eq!(item["status"], "completed", "{limit}: {whole}");
        }
        *seen.entry(output.len()).or_insert(0) += 1;
    }
    assert!((1..=4).all(|items| seen[&items] > 0), "{seen:?}");
    // In the reasoning.
    let whole = server
        .post(RESPONSES, &ask(json!({"max_output_tokens": 3})))
        .json();
    assert_eq!(whole["output"][0]["content"][0]["text"], "I l");
    assert_eq!(whole["output"][0]["status"], "incomplete");
    server.stop();
}

#[test]
fn a_call_the_model_left_unfinished_is_a_failure() {
    const WHOLE: &str = "<tool_call>\n<function=exec_command>\n<parameter=cmd>\nls /\n</parameter>\n\
                         </function>\n</tool_call>";
    const HALF: &str = "<tool_call>\n<function=exec_command>\n<parameter=cmd>\nrm -rf /";
    let message = "the model ended its answer in the middle of a tool call";
    for answer in [HALF.to_string(), format!("On it.{WHOLE}\n{HALF}")] {
        for slice in [1, 4, 500] {
            let setup = Setup {
                answer: format!("</think>{answer}").leak(),
                ..Setup::default()
            };
            let server = Server::start(setup, move |m| m.slice = slice);
            let body = ask(json!({"tools": tools()}));
            let whole = server.post(RESPONSES, &body);
            assert_eq!(
                (whole.status, &whole.json()["error"]["message"]),
                (500, &json!(message))
            );
            let reply = server.post(RESPONSES, &with(body, json!({"stream": true})));
            let whole = assemble(&events(&reply.body));
            assert_eq!(whole["status"], "failed");
            assert_eq!(
                whole["error"],
                json!({"code": "server_error", "message": message})
            );
            assert!(!reply.body.contains("rm -rf"));
            server.stop();
        }
    }
}

#[test]
fn failures_of_the_engine_end_the_stream() {
    // In the reasoning, and in the text.
    for (fail_at, kind) in [(4, "reasoning"), (20, "message")] {
        let server = Server::start(Setup::default(), move |m| m.fail_at = Some(fail_at));
        let whole = server.post(RESPONSES, &ask(json!({})));
        assert_eq!(
            (whole.status, &whole.json()["error"]["code"]),
            (500, &json!(500))
        );
        let reply = server.post(RESPONSES, &ask(json!({"stream": true})));
        assert_eq!(reply.status, 200);
        let events = events(&reply.body);
        let whole = assemble(&events);
        assert_eq!(
            (&whole["status"], &whole["usage"]),
            (&json!("failed"), &Value::Null)
        );
        assert_eq!(whole["error"]["code"], "server_error");
        // The item that was cut off does not look whole.
        let open = events
            .iter()
            .rfind(|e| e["type"] == "response.output_item.added");
        assert_eq!(open.unwrap()["item"]["type"], kind);
        let done = events
            .iter()
            .filter(|e| e["type"] == "response.output_item.done");
        assert_eq!(done.count(), whole["output"].as_array().unwrap().len());
        server.stop();
    }
}

#[test]
fn a_full_queue_answers_429() {
    let setup = Setup {
        sessions: 1,
        queue: 1,
        ..Setup::default()
    };
    let server = Server::start(setup, |m| m.draw_time = Duration::from_millis(5));
    let long = ask(json!({"min_tokens": 2000, "max_output_tokens": 3000}));
    let first = server.open(RESPONSES, &long);
    server.wait("running", |s| s.running() == 1);
    let second = server.open(RESPONSES, &long);
    server.wait("waiting", |s| s.waiting() == 1);
    let reply = server.post(RESPONSES, &ask(json!({"stream": true})));
    assert_eq!(
        (reply.status, &reply.json()["error"]["type"]),
        (429, &json!("RateLimitError"))
    );
    assert!(reply.head.contains("retry-after: "));
    drop((first, second));
    server.stop();
}

#[test]
fn a_silent_stream_says_that_it_lives() {
    let setup = Setup {
        sessions: 1,
        ping: Duration::from_millis(50),
        ..calling()
    };
    let server = Server::start(setup, |m| {
        m.chunk = 8;
        m.read_time = Duration::from_millis(20);
        m.draw_time = Duration::from_millis(5);
    });
    let long = ask(json!({"min_tokens": 2000, "max_output_tokens": 3000}));
    let first = server.open(RESPONSES, &long);
    server.wait("running", |s| s.running() == 1);
    let mut second = server.open(RESPONSES, &ask(json!({"tools": tools(), "stream": true})));
    server.wait("waiting", |s| s.waiting() == 1);
    // It begins while it still waits.
    let mut line = String::new();
    while !line.contains("response.created") {
        line.clear();
        assert!(second.read_line(&mut line).unwrap() > 0);
    }
    assert_eq!(server.waiting(), 1);
    std::thread::sleep(Duration::from_millis(300));
    drop(first);
    let mut rest = String::new();
    while !rest.contains("event: response.completed") {
        rest.clear();
        assert!(second.read_line(&mut rest).unwrap() > 0, "no end");
        line += &rest;
    }
    let kinds: Vec<_> = line
        .lines()
        .filter_map(|line| line.strip_prefix("event: response."))
        .collect();
    let (waiting, writing) = kinds.split_at(
        kinds
            .iter()
            .position(|k| *k == "output_item.added")
            .unwrap(),
    );
    let alive = |kinds: &[&str]| kinds.iter().filter(|k| **k == "in_progress").count();
    assert!(
        alive(waiting) > 4,
        "in the queue and while it reads: {kinds:?}"
    );
    assert!(alive(writing) > 0, "while it writes a call: {kinds:?}");
    server.stop();

    // Text that comes is sign enough: two events with the answer object at the start, one at the end.
    let setup = Setup {
        ping: Duration::from_secs(1),
        ..Setup::default()
    };
    let server = Server::start(setup, |m| m.draw_time = Duration::from_millis(30));
    let since = Instant::now();
    let reply = server.post(RESPONSES, &ask(json!({"stream": true})));
    assert!(since.elapsed() > Duration::from_secs(1));
    assert_eq!(reply.body.matches("\"response\":").count(), 3);
    server.stop();
}

#[test]
fn a_client_that_leaves_cancels_its_request() {
    let server = Server::start(Setup::default(), |m| {
        m.draw_time = Duration::from_millis(10);
    });
    for stream in [true, false] {
        let more = json!({"stream": stream, "min_tokens": 2000, "max_output_tokens": 3000});
        let mut open = server.open(RESPONSES, &ask(more));
        server.wait("running", |s| s.running() == 1);
        if stream {
            let mut line = String::new();
            while !line.contains("reasoning_text.delta") {
                line.clear();
                open.read_line(&mut line).unwrap();
            }
        }
        let left = Instant::now();
        drop(open);
        server.wait("idle", |s| s.running() == 0);
        assert!(left.elapsed() < Duration::from_secs(1));
    }
    assert_eq!(server.metric("rllm:requests_cancelled_total"), 2);
    server.stop();
}

/// A PNG of one colour, 256 pixels wide and high.
fn png() -> String {
    use base64::{Engine, prelude::BASE64_STANDARD};
    let crc = |bytes: &[u8]| {
        !bytes.iter().fold(!0u32, |crc, byte| {
            (0..8).fold(crc ^ u32::from(*byte), |crc, _| {
                (crc >> 1) ^ (0xEDB8_8320 * (crc & 1))
            })
        })
    };
    let chunk = |kind: &[u8], data: &[u8]| {
        let body = [kind, data].concat();
        let length = (data.len() as u32).to_be_bytes();
        [&length[..], &body, &crc(&body).to_be_bytes()].concat()
    };
    let size = 256u32.to_be_bytes();
    let head = [&size[..], &size, &[8, 2, 0, 0, 0]].concat();
    let row = [&[0][..], &[90; 768]].concat();
    let data = miniz_oxide::deflate::compress_to_vec_zlib(&row.repeat(256), 6);
    let file = [
        b"\x89PNG\r\n\x1a\n".to_vec(),
        chunk(b"IHDR", &head),
        chunk(b"IDAT", &data),
        chunk(b"IEND", &[]),
    ];
    format!(
        "data:image/png;base64,{}",
        BASE64_STANDARD.encode(file.concat())
    )
}

#[test]
fn images_come_in_messages_and_in_results_of_tools() {
    let image = |more: Value| with(json!({"type": "input_image", "image_url": png()}), more);
    let text = |text: &str| json!({"type": "input_text", "text": text});
    let call =
        json!({"type": "function_call", "call_id": "a", "name": "view_image", "arguments": "{}"});
    let bodies = [
        ask(
            json!({"input": [{"role": "user", "content": [text("What?"), image(json!({"detail": "high"}))]}]}),
        ),
        ask(json!({"input": [{"role": "user", "content": "Look."}, call,
            {"type": "function_call_output", "call_id": "a", "output": [text("here:"), image(json!({}))]}]})),
    ];
    let seen = Arc::default();
    let kept = Arc::clone(&seen);
    let setup = Setup {
        encoder: Some(FakeEncoder::default()),
        ..Setup::default()
    };
    let server = Server::start(setup, move |m| m.with_images = kept);
    for body in &bodies {
        let reply = server.post(RESPONSES, body);
        assert_eq!(reply.status, 200, "{}", reply.body);
    }
    let odd =
        ask(json!({"input": [{"role": "user", "content": [image(json!({"detail": "sharp"}))]}]}));
    assert_eq!(server.post(RESPONSES, &odd).status, 400);
    let far = image(json!({"image_url": "https://example.com/a.png"}));
    let far = ask(json!({"input": [{"role": "user", "content": [far]}]}));
    let reply = server.post(RESPONSES, &far);
    assert_eq!(reply.status, 400);
    assert!(reply.body.contains("does not fetch images"));
    server.stop();
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 2);
    for ((prompt, images), before) in seen.iter().zip(["What?", "here:"]) {
        assert_eq!(images.len(), 1);
        let text = tokenizer().decode(prompt).unwrap();
        assert!(text.contains(&format!("{before}<|vision_start|><|image_pad|>")));
    }

    // Without an encoder, the words of chat.
    let server = Server::start(Setup::default(), |_| {});
    let reply = server.post(RESPONSES, &bodies[0]);
    assert_eq!(reply.status, 400);
    assert!(
        reply
            .body
            .contains("unsupported content part type: 'image_url'")
    );
    server.stop();
}

/// Nothing is kept, so there is nothing to ask for. And without the interface its path is none.
#[test]
fn an_answer_cannot_be_asked_for_and_the_interface_can_be_turned_off() {
    let server = Server::start(Setup::default(), |_| {});
    let id = server.post(RESPONSES, &ask(json!({"store": true}))).json()["id"].clone();
    let path = format!("{RESPONSES}/{}", id.as_str().unwrap());
    assert_eq!(server.get(&path).status, 404);
    assert_eq!(
        server.post(&format!("{path}/cancel"), &json!({})).status,
        404
    );
    assert_eq!(server.get(RESPONSES).status, 405);
    let unknown = server.post("/v1/what", &json!({}));
    server.stop();
    let setup = Setup {
        responses: false,
        ..Setup::default()
    };
    let server = Server::start(setup, |_| {});
    let off = server.post(RESPONSES, &ask(json!({})));
    assert_eq!((off.status, off.body), (404, unknown.body));
    let chat = json!({"messages": [{"role": "user", "content": "hi"}]});
    assert_eq!(server.post(CHAT, &chat).status, 200);
    server.stop();
}

/// The coding agent Pi, a real client of this interface. `RLLM_PI` names its `cli.js` (package
/// `@earendil-works/pi-coding-agent`, tried with 1.11.0). It gets a home, a configuration and a key
/// of its own, and talks to nobody but the server here.
#[test]
fn pi_runs_calls_sees_images_and_goes_on_with_a_session() {
    use base64::{Engine, prelude::BASE64_STANDARD};
    let Some(pi) = std::env::var_os("RLLM_PI") else {
        eprintln!("skipped: RLLM_PI is not set, the cli.js of Pi");
        return;
    };
    const CALLS: &str = "I make it.</think>On it.\n\n<tool_call>\n<function=write>\n\
                         <parameter=path>\nmade-here\n</parameter>\n<parameter=content>\nhello\n\
                         </parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=read>\n\
                         <parameter=path>\na.png\n</parameter>\n</function>\n</tool_call>";
    let half = CALLS.find("hello").unwrap();
    for (limit, made) in [(30_000, true), (half, false)] {
        let seen = Arc::default();
        let kept = Arc::clone(&seen);
        let setup = Setup {
            answer: CALLS,
            context: 200_000,
            key: Some("not-a-key"),
            encoder: Some(FakeEncoder::default()),
            ..Setup::default()
        };
        let server = Server::start(setup, move |m| {
            m.with_images = kept;
            if made {
                m.then(&tokenizer(), "Seen.</think>That is all.");
            }
            m.then(&tokenizer(), "Again.</think>Nothing more.");
        });
        let place = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("pi-{made}"));
        let _ = std::fs::remove_dir_all(&place);
        let [home, agent, work] = ["home", "agent", "work"].map(|name| place.join(name));
        for dir in [&home, &agent, &work] {
            std::fs::create_dir_all(dir).unwrap();
        }
        let image = png();
        let image = image.split_once(',').unwrap().1;
        std::fs::write(work.join("a.png"), BASE64_STANDARD.decode(image).unwrap()).unwrap();
        // As a user of Pi would name this server.
        let models = json!({"providers": {"rllm": {
            "baseUrl": format!("http://{}/v1", server.at), "api": "openai-responses",
            "apiKey": "$NINFER_KEY", "models": [{"id": MODEL, "reasoning": true,
                "input": ["text", "image"], "contextWindow": 200_000, "maxTokens": limit,
                "thinkingLevelMap": {"minimal": null, "medium": null, "xhigh": "xhigh"}}]}}});
        std::fs::write(agent.join("models.json"), models.to_string()).unwrap();
        let run = |more: &[&str]| {
            let mut command = std::process::Command::new("node");
            for (name, _) in std::env::vars_os() {
                let text = name.to_string_lossy().to_uppercase();
                if ["PI_", "OPENAI", "ANTHROPIC"]
                    .iter()
                    .any(|own| text.starts_with(own))
                {
                    command.env_remove(&name);
                }
            }
            command
                .current_dir(&work)
                .env("HOME", &home)
                .env("USERPROFILE", &home)
                .env("NINFER_KEY", "not-a-key")
                .arg(&pi)
                .arg("--agent-dir")
                .arg(&agent)
                .args([
                    "--offline",
                    "--no-extensions",
                    "--no-skills",
                    "--no-context-files",
                ])
                .args([
                    "--no-approve",
                    "--model",
                    &format!("rllm/{MODEL}"),
                    "--print",
                ])
                .args(more);
            let out = command.stdin(std::process::Stdio::null()).output().unwrap();
            let said = String::from_utf8_lossy(&out.stdout).trim().to_string();
            let errors = String::from_utf8_lossy(&out.stderr).to_string();
            println!("{more:?}: {said:?} {errors:?}");
            (out.status.success(), said)
        };
        let first = run(&["@a.png", "Make a file."]);
        if made {
            assert_eq!(first, (true, "That is all.".into()));
        }
        assert_eq!(work.join("made-here").exists(), made);
        assert_eq!(
            run(&["--continue", "More?"]),
            (true, "Nothing more.".into())
        );
        // The levels of Pi, and the efforts that the map makes of them.
        const LEVELS: [[&str; 2]; 6] = [
            ["off", "off"],
            ["minimal", "low"],
            ["low", "low"],
            ["medium", "high"],
            ["xhigh", "xhigh"],
            ["max", "xhigh"],
        ];
        for [level, _] in LEVELS.iter().filter(|_| made) {
            let said = run(&["--no-session", "--thinking", level, "@a.png", "What?"]);
            assert_eq!(said, (true, "Nothing more.".into()), "{level}");
        }
        server.stop();

        let seen = seen.lock().unwrap();
        let prompts: Vec<_> = seen
            .iter()
            .map(|(prompt, images)| (tokenizer().decode(prompt).unwrap(), images.len()))
            .collect();
        let count: Vec<_> = prompts.iter().map(|(_, images)| *images).collect();
        // What the model wrote is in the next prompt as it was, but for the blanks before a call,
        // and so are the results of its calls.
        if made {
            assert_eq!(count, [1, 2, 2, 1, 1, 1, 1, 1, 1]);
            for ([level, effort], (prompt, _)) in LEVELS.iter().zip(&prompts[3..]) {
                let told = format!("effort is set to {effort}.");
                assert!(prompt.contains(&told), "{level}: {prompt}");
            }
            let written = CALLS
                .replace("it.\n\n", "it.")
                .replace("</tool_call>\n", "</tool_call>");
            for (prompt, _) in &prompts[1..3] {
                assert!(
                    prompt.starts_with(&(prompts[0].0.clone() + &written)),
                    "{prompt}"
                );
                assert!(prompt.contains("made-here\n<|im_end|>"), "{prompt}");
            }
            let last = &prompts[2].0;
            assert!(
                last.contains(
                    "<think>Seen.</think>That is all.<|im_end|>\n<|im_start|>user\nMore?"
                )
            );
            // Its default level is medium, which the map turns into high.
            assert!(last.contains("effort is set to high."), "{last}");
        } else {
            // Half a call was neither run nor given back.
            assert_eq!(count, [1, 1]);
            assert!(
                !prompts[1].0.contains("<parameter=path>"),
                "{}",
                prompts[1].0
            );
            assert!(
                prompts[1]
                    .0
                    .contains("<think>I make it.</think>On it.<|im_end|>")
            );
        }
    }
}

/// The checks of `tools/api/responses_check.py`, which are for a live server, and the official
/// `openai` package as a reader. `RLLM_OPENAI_PYTHON` names a Python that has that package.
#[test]
fn the_check_script_and_the_sdk_of_openai_read_the_answers() {
    let Some(python) = std::env::var_os("RLLM_OPENAI_PYTHON") else {
        eprintln!("skipped: RLLM_OPENAI_PYTHON is not set, a Python with the package `openai`");
        return;
    };
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/api/responses_check.py");
    let setup = Setup {
        context: 100_000,
        key: Some("not-a-key"),
        ..steering(CALLS)
    };
    let server = Server::start(setup, |m| m.slice = 3);
    let mut command = std::process::Command::new(python);
    command
        .arg(script)
        .args([
            "--url",
            &format!("http://{}", server.at),
            "--scripted",
            "--sdk",
        ])
        .env("NINFER_KEY", "not-a-key")
        .env("PYTHONDONTWRITEBYTECODE", "1");
    let out = command.output().unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    println!("{text}");
    assert!(
        out.status.success(),
        "{text}{}",
        String::from_utf8_lossy(&out.stderr)
    );
    server.stop();
}
