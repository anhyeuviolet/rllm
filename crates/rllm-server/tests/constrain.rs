//! Answers in a form, over HTTP. The model is the scripted one, which draws at random from the
//! tokens that may come: whatever the masks let through has to be right.
#[path = "../../rllm-text/src/constrain/check.rs"]
mod check;
#[allow(dead_code)]
mod common;

use common::*;
use rllm_server::scripted::Scripted;
use serde_json::{Value, json};
use std::{
    io::BufRead,
    sync::{Arc, atomic::Ordering::Relaxed},
    time::{Duration, Instant},
};

const MESSAGES: &str = "/v1/messages";

fn setup() -> Setup {
    Setup {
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
fn messages(more: Value) -> Value {
    with(chat(json!({"max_tokens": 3000})), more)
}
fn format_of(schema: &Value) -> Value {
    json!({"type": "json_schema", "json_schema": {"name": "answer", "strict": true, "schema": schema}})
}

/// The one pattern of these schemas, by hand.
fn matches(pattern: &str, text: &str) -> bool {
    assert_eq!(pattern, "^[A-Z]{3}-[0-9]{2,4}$");
    let Some((word, digits)) = text.split_once('-') else {
        return false;
    };
    word.len() == 3
        && word.bytes().all(|b| b.is_ascii_uppercase())
        && (2..=4).contains(&digits.len())
        && digits.bytes().all(|b| b.is_ascii_digit())
}
fn fits(schema: &Value, value: &Value) {
    let misfit = check::misfit(schema, schema, value, &matches);
    assert_eq!(misfit, None);
}

fn schemas() -> Vec<Value> {
    let person = json!({"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer",
        "minimum": 0, "maximum": 150}, "email": {"type": ["string", "null"]}},
        "required": ["name", "age", "email"], "additionalProperties": false});
    vec![
        person.clone(),
        json!({"type": "array", "items": person, "minItems": 1, "maxItems": 3}),
        json!({"type": "object", "properties": {"color": {"enum": ["đỏ", "xanh", "vàng"]}, "n": {"const": 5}},
            "required": ["color"]}),
        json!({"type": "object", "properties": {"score": {"type": "number", "minimum": 0, "maximum": 1},
            "why": {"type": "string", "minLength": 5, "maxLength": 40}}, "required": ["score", "why"]}),
        json!({"$defs": {"node": {"type": "object", "properties": {"v": {"type": "integer"}, "kids": {"type": "array",
            "items": {"$ref": "#/$defs/node"}}}, "required": ["v", "kids"]}}, "$ref": "#/$defs/node"}),
        json!({"type": "object", "properties": {"step": {"anyOf": [
            {"type": "object", "properties": {"say": {"type": "string"}}, "required": ["say"]},
            {"type": "object", "properties": {"wait": {"type": "integer"}}, "required": ["wait"]}]}},
            "required": ["step"]}),
        json!({"type": "object", "additionalProperties": {"type": "integer"}}),
        json!({"type": "object", "properties": {"code": {"type": "string", "pattern": "^[A-Z]{3}-[0-9]{2,4}$"}},
            "required": ["code"], "additionalProperties": {"type": "boolean"}}),
        json!({"type": "array", "prefixItems": [{"type": "string"}, {"type": "number"}], "minItems": 2, "items": false}),
        json!({"type": "object", "properties": {"a": {"type": "object", "properties": {"b": {"type": "object",
            "properties": {"c": {"type": "array", "items": {"type": "boolean"}}}, "required": ["c"]}},
            "required": ["b"]}}, "required": ["a"]}),
        json!({"type": "integer", "exclusiveMinimum": 10}),
        json!({"type": "object", "properties": {"kind": {"oneOf": [{"const": "x"}, {"type": "null"}]},
            "any": {}}, "required": ["kind", "any"]}),
    ]
}

/// The content, the reasoning and the reason of an answer, streamed or not.
fn said_by(reply: &Response) -> (String, String, String) {
    let (all, _) = said(reply);
    let text = |names: [&str; 2]| {
        let find = |(path, value): (&String, &Value)| {
            let path = path.replace("[0]", "").replace(".0", "");
            let found = names.contains(&path.as_str());
            found.then(|| value.as_str().unwrap_or_default().to_string())
        };
        all.iter().find_map(find).unwrap_or_default()
    };
    (
        text([".choices.message.content", ".choices.delta.content"]),
        text([".choices.message.reasoning", ".choices.delta.reasoning"]),
        text([".choices.finish_reason", ".choices.finish_reason"]),
    )
}

/// 200 answers and more of every kind, each with another seed.
fn answers_fit(server: &Server, rounds: usize) {
    let mut asked = 0;
    for round in 0..rounds {
        for (i, schema) in schemas().iter().enumerate() {
            let seed = round * 100 + i;
            let thinks = seed % 2 == 0;
            let body = chat(
                json!({"response_format": format_of(schema), "seed": seed, "max_tokens": 3000,
                "stream": round % 3 == 1, "reasoning_effort": if thinks { "high" } else { "none" }}),
            );
            let (text, reasoning, reason) = said_by(&server.post(CHAT, &body));
            assert_eq!(reason, "stop", "{text}");
            assert_eq!(reasoning, if thinks { "Let me see." } else { "" });
            let value: Value =
                serde_json::from_str(&text).unwrap_or_else(|e| panic!("{e}: {text}"));
            fits(schema, &value);
            asked += 1;
        }
    }
    let mut objects = 0;
    for seed in 0..200 {
        let (path, body) = match seed % 4 {
            0 => (
                TEXT,
                json!({"model": MODEL, "prompt": "JSON:", "max_tokens": 3000}),
            ),
            _ => (
                CHAT,
                chat(json!({"max_tokens": 3000,
                    "chat_template_kwargs": {"enable_thinking": seed % 4 == 1}})),
            ),
        };
        let format = json!({"response_format": {"type": "json_object"}, "seed": seed});
        let reply = server.post(path, &with(body, format));
        assert_eq!(reply.status, 200, "{}", reply.body);
        let choice = &reply.json()["choices"][0];
        let text = match path {
            TEXT => choice["text"].clone(),
            _ => choice["message"]["content"].clone(),
        };
        let value: Value = serde_json::from_str(text.as_str().unwrap()).unwrap();
        assert!(value.is_object(), "{text}");
        assert_eq!(choice["finish_reason"], "stop");
        objects += 1;
    }
    println!(
        "{asked} answers fit {} schemas, {objects} are JSON objects",
        schemas().len()
    );
}

#[test]
fn answers_fit_their_schema_with_a_token_for_each_byte() {
    let server = Server::start(setup(), |_| {});
    answers_fit(&server, 17);
    assert!(server.metric("rllm:formed_requests_total") >= 400);
    server.stop();
}

#[test]
fn answers_fit_their_schema_with_the_real_tokens() {
    let Some(tokenizer) = real_tokenizer() else {
        return;
    };
    let server = server_with(setup(), tokenizer, |_| {});
    answers_fit(&server, 17);
    server.stop();
}

/// Tools in the OpenAI form, whose parameters need every way that a call can write a value.
fn tools() -> Vec<Value> {
    let tool = |name: &str, parameters: Value| json!({"type": "function", "function": {"name": name, "parameters": parameters}});
    vec![
        tool(
            "write",
            json!({"type": "object", "properties": {"path": {"type": "string"}, "text": {"type": "string",
                "minLength": 3}, "mode": {"enum": ["w", "a"]}, "times": {"type": "integer", "minimum": 1}},
                "required": ["path", "text"], "additionalProperties": false}),
        ),
        tool(
            "search",
            json!({"$defs": {"range": {"type": "object", "properties": {"from": {"type": "integer"},
                "to": {"type": "integer"}}, "required": ["from", "to"]}},
                "type": "object", "properties": {
                    "query": {"anyOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]},
                    "range": {"$ref": "#/$defs/range"},
                    "limit": {"type": ["integer", "null"], "maximum": 50},
                    "ratio": {"type": "number"}, "deep": {"type": "boolean"},
                    "where": {"anyOf": [{"$ref": "#/$defs/range"}, {"type": "string"}]}},
                "required": ["query", "range", "where"]}),
        ),
        tool("now", json!({"type": "object", "properties": {}})),
    ]
}

fn right_call(name: &str, arguments: &Value) {
    let tools = tools();
    let tool = tools.iter().find(|tool| tool["function"]["name"] == name);
    let tool = tool.unwrap_or_else(|| panic!("no tool {name}"));
    fits(&tool["function"]["parameters"], arguments);
}

fn calls_are_right(server: &Server) {
    let mut calls = 0;
    let mut names = std::collections::BTreeSet::new();
    for seed in 0..200 {
        let named = ["write", "search", "now"][seed % 3];
        let (choice, forced) = match seed % 2 {
            0 => (json!("required"), None),
            _ => (
                json!({"type": "function", "function": {"name": named}}),
                Some(named),
            ),
        };
        let one = seed % 4 == 0;
        let body = chat(
            json!({"tools": tools(), "tool_choice": choice, "seed": seed, "max_tokens": 3000,
            "parallel_tool_calls": !one, "reasoning_effort": if seed % 5 < 3 { "high" } else { "none" }}),
        );
        let reply = server.post(CHAT, &body);
        assert_eq!(reply.status, 200, "{}", reply.body);
        let choice = &reply.json()["choices"][0];
        let made = choice["message"]["tool_calls"].as_array().unwrap().clone();
        assert!(!made.is_empty() && (made.len() == 1 || !one && forced.is_none()));
        // As OpenAI and vLLM: `stop` for a tool that the request names.
        let reason = if forced.is_some() {
            "stop"
        } else {
            "tool_calls"
        };
        assert_eq!(
            (&choice["finish_reason"], &choice["message"]["content"]),
            (&json!(reason), &json!(""))
        );
        for call in &made {
            let function = &call["function"];
            let name = function["name"].as_str().unwrap();
            assert!(forced.is_none_or(|forced| forced == name));
            let arguments = function["arguments"].as_str().unwrap();
            right_call(name, &serde_json::from_str(arguments).unwrap());
            names.insert(name.to_string());
            calls += 1;
        }
    }
    let of = |tool: &Value| {
        let function = &tool["function"];
        json!({"name": function["name"], "input_schema": function["parameters"]})
    };
    let anthropic: Vec<Value> = tools().iter().map(of).collect();
    for seed in 0..200 {
        let named = ["write", "search", "now"][seed % 3];
        let choice = match seed % 2 {
            0 => json!({"type": "any", "disable_parallel_tool_use": seed % 4 == 0}),
            _ => json!({"type": "tool", "name": named}),
        };
        let mut body = messages(json!({"tools": anthropic, "tool_choice": choice, "seed": seed}));
        if seed % 5 < 2 {
            body["thinking"] = json!({"type": "disabled"});
        }
        let reply = server.post(MESSAGES, &body);
        assert_eq!(reply.status, 200, "{}", reply.body);
        let reply = reply.json();
        assert_eq!(reply["stop_reason"], "tool_use");
        let blocks = reply["content"].as_array().unwrap();
        let uses: Vec<_> = blocks.iter().filter(|b| b["type"] == "tool_use").collect();
        let thought = blocks.iter().filter(|b| b["type"] == "thinking").count();
        assert_eq!(thought, usize::from(seed % 5 >= 2));
        assert_eq!(blocks.len(), uses.len() + thought, "{reply}");
        assert!(
            uses.len() == 1 || seed % 4 == 2 && !uses.is_empty(),
            "{reply}"
        );
        for block in uses {
            let name = block["name"].as_str().unwrap();
            assert!(seed % 2 == 0 || name == named);
            right_call(name, &block["input"]);
            calls += 1;
        }
    }
    assert_eq!(names.len(), 3, "{names:?}");
    println!("400 requests that ask for a call got {calls} calls, all right");
}

#[test]
fn a_call_that_is_asked_for_is_made_and_fits_its_parameters() {
    let server = Server::start(setup(), |_| {});
    calls_are_right(&server);
    server.stop();
}

#[test]
fn a_call_that_is_asked_for_is_made_with_the_real_tokens() {
    let Some(tokenizer) = real_tokenizer() else {
        return;
    };
    let server = server_with(setup(), tokenizer, |_| {});
    calls_are_right(&server);
    server.stop();
}

/// The model writes as it likes until it calls a tool or wants to end its answer. Then the words
/// were what it says before its call, or more of its reasoning before the JSON.
#[test]
fn with_tools_and_a_format_the_model_chooses_a_call_or_the_format() {
    let schema = &schemas()[0];
    // What the model would say, and of it the reasoning, the text before a call, and the tool.
    for (says, more, before, tool) in [
        ("\n\nIt is five.", "\n\nIt is five.", "", None),
        ("", "", "", None),
        // It would write JSON, right or wrong: it does so in the form.
        ("\n\n{\"x\": 1}", "", "", None),
        ("```json\n{\"x\": 1}\n```", "", "", None),
        (
            "\n\n<tool_call>\n<function=now>\n</function>\n</tool_call>",
            "",
            "",
            Some("now"),
        ),
        (
            "\n\nI look at the time.\n\n<tool_call>\n<function=now>\n</function>\n</tool_call>",
            "",
            "I look at the time.",
            Some("now"),
        ),
        // A call that is not right becomes one.
        (
            "I write.<tool_call>\n<function=write>\nHm",
            "",
            "I write.",
            Some("write"),
        ),
    ] {
        let setup = Setup {
            answer: format!("Let me see.</think>{says}").leak(),
            extras: Some(4),
            ..setup()
        };
        let server = Server::start(setup, |_| {});
        for seed in 0..24 {
            let (thinks, streams, scores) = (seed % 2 == 0, seed % 4 < 2, seed % 3 == 0);
            let body = chat(
                json!({"tools": tools(), "response_format": format_of(schema), "seed": seed,
                "max_tokens": 3000, "stream": streams, "logprobs": scores,
                "reasoning_effort": if thinks { "high" } else { "none" }}),
            );
            let reply = server.post(CHAT, &body);
            assert_eq!(reply.status, 200, "{}", reply.body);
            let (text, reasoning, reason) = said_by(&reply);
            let thought = if thinks { "Let me see." } else { "" };
            assert_eq!(reasoning, format!("{thought}{more}"), "{says:?} {seed}");
            let Some(tool) = tool else {
                assert_eq!(reason, "stop");
                let value = serde_json::from_str(&text);
                fits(schema, &value.unwrap_or_else(|e| panic!("{e}: {text:?}")));
                if scores && !streams {
                    // Those of the answer and its words, and none of the schema.
                    let reply = reply.json();
                    let all = reply["choices"][0]["logprobs"]["content"].as_array();
                    let all = all
                        .unwrap()
                        .iter()
                        .map(|one| one["token"].as_str().unwrap());
                    let all = all.collect::<String>();
                    assert!(!all.contains("JSON Schema"), "{all}");
                    assert!(all.contains(more) && all.contains(&text[..1]), "{all}");
                }
                continue;
            };
            assert_eq!((text.trim(), reason.as_str()), (before, "tool_calls"));
            if !streams {
                let choice = &reply.json()["choices"][0];
                let made = choice["message"]["tool_calls"].as_array().unwrap();
                assert_eq!(made[0]["function"]["name"], tool);
                for call in made {
                    let arguments = call["function"]["arguments"].as_str().unwrap();
                    let name = call["function"]["name"].as_str().unwrap();
                    right_call(name, &serde_json::from_str(arguments).unwrap());
                }
            }
        }
        server.stop();
    }

    // A stop string ends the answer, and not the words before it.
    let setup_of = |answer: &str| Setup {
        answer: answer.to_string().leak(),
        extras: Some(2),
        ..setup()
    };
    let server = Server::start(setup_of("Let me see.</think>\n\nIt is\n\nfive."), |_| {});
    for (stop, whole) in [("\n\n", true), ("{", false)] {
        for effort in ["high", "none"] {
            let body = chat(
                json!({"tools": tools(), "response_format": format_of(schema), "seed": 3,
                "max_tokens": 3000, "stop": [stop], "reasoning_effort": effort}),
            );
            let (text, reasoning, reason) = said_by(&server.post(CHAT, &body));
            assert!(
                reason == "stop" && reasoning.ends_with("\n\nIt is\n\nfive."),
                "{reasoning}"
            );
            match whole {
                true => fits(schema, &serde_json::from_str(&text).unwrap()),
                false => assert_eq!(text, ""),
            }
        }
    }
    // A schema that is too long to be told holds as well.
    let mut long = schema.clone();
    long["description"] = json!("é\"{".repeat(600));
    for (told, penalty) in [(schema, 0.), (&long, 0.), (schema, 1.5)] {
        let body = chat(
            json!({"tools": tools(), "response_format": format_of(told), "seed": 5,
            "max_tokens": 3000, "frequency_penalty": penalty}),
        );
        let (text, reasoning, _) = said_by(&server.post(CHAT, &body));
        fits(schema, &serde_json::from_str(&text).unwrap());
        // With a penalty the model writes other letters than those of its script.
        assert!(penalty > 0. || reasoning.ends_with("five."), "{reasoning}");
    }
    // It is told only where that leaves the most of `max_tokens` to the answer. One token for each
    // byte here.
    let words = "\n\nIt is\n\nfive.".len();
    let note = format!("\n\nThe answer as JSON that follows this JSON Schema:\n{schema}\n\n").len();
    for (max_tokens, told) in [(4 * note, note), (4 * note - 1, 0)] {
        let body = chat(
            json!({"tools": tools(), "response_format": format_of(schema), "seed": 5,
            "max_tokens": max_tokens, "reasoning_effort": "none"}),
        );
        let usage = &server.post(CHAT, &body).json()["usage"];
        let thought = &usage["completion_tokens_details"]["reasoning_tokens"];
        assert_eq!(thought, &json!(words + told), "{usage}");
    }
    for effort in ["high", "none"] {
        let body = chat(
            json!({"tools": tools(), "response_format": format_of(schema), "stop": "",
            "reasoning_effort": effort}),
        );
        assert_eq!(server.post(CHAT, &body).status, 400);
    }
    // The end of the tokens comes first: what there is, and why.
    let body = chat(
        json!({"tools": tools(), "response_format": format_of(schema), "max_tokens": 5,
        "reasoning_effort": "none"}),
    );
    let (text, reasoning, reason) = said_by(&server.post(CHAT, &body));
    assert_eq!(
        (text.trim(), reasoning.as_str(), reason.as_str()),
        ("It", "", "length")
    );
    // Also in the middle of the schema, of which nothing is said.
    let long = "five ".repeat((4 * note - note / 2) / 5);
    let talks = Server::start(setup_of(&format!("Let me see.</think>{long}")), |_| {});
    let body = chat(
        json!({"tools": tools(), "response_format": format_of(schema), "max_tokens": 4 * note,
        "reasoning_effort": "none"}),
    );
    let (text, reasoning, reason) = said_by(&talks.post(CHAT, &body));
    assert_eq!((text.as_str(), reason.as_str()), ("", "length"));
    assert_eq!(reasoning.trim_end(), long.trim_end());
    talks.stop();
    // A schema that nothing fits is refused with tools as it is without them.
    let never = json!({"type": "object", "properties": {"a": false}, "required": ["a"]});
    for tools in [json!([]), json!(tools())] {
        let body = chat(json!({"tools": tools, "response_format": format_of(&never)}));
        let reply = server.post(CHAT, &body);
        assert!(
            reply.status == 400 && reply.body.contains("no value fits"),
            "{}",
            reply.body
        );
    }
    server.stop();

    let server = Server::start(setup(), |_| {});
    // No tools, or none wanted: the format alone. A forced call: no text that it could hold for.
    for (more, call) in [
        (json!({"tools": []}), false),
        (json!({"tool_choice": "none", "tools": tools()}), false),
        (json!({"tool_choice": "required", "tools": tools()}), true),
    ] {
        let body = with(
            chat(json!({"response_format": format_of(schema), "max_tokens": 3000})),
            more,
        );
        let choice = server.post(CHAT, &body).json()["choices"][0].clone();
        assert_eq!(choice["message"]["tool_calls"].is_array(), call, "{choice}");
        if !call {
            let text = choice["message"]["content"].as_str().unwrap();
            fits(schema, &serde_json::from_str(text).unwrap());
        }
    }
    server.stop();
}

/// The calls of a stream are those of the whole answer with the same seed, and it ends as that.
#[test]
fn a_call_that_is_asked_for_streams_as_the_whole_answer() {
    let server = Server::start(setup(), |_| {});
    let text = |value: &Value| value.as_str().unwrap_or_default().to_string();
    for seed in 0..40 {
        let name = ["write", "search"][seed % 2];
        let named = json!({"type": "function", "function": {"name": name}});
        for (choice, reason) in [(json!("required"), "tool_calls"), (named, "stop")] {
            let body = chat(
                json!({"tools": tools(), "tool_choice": choice, "seed": seed,
                "max_tokens": 3000, "reasoning_effort": if seed % 4 < 2 { "high" } else { "none" }}),
            );
            let whole = server.post(CHAT, &body).json()["choices"][0]["message"].clone();
            let events = server
                .post(CHAT, &with(body, json!({"stream": true})))
                .events();
            let mut calls: Vec<(String, String)> = Vec::new();
            let mut reasons = Vec::new();
            for choice in events.iter().filter_map(|e| e["choices"].get(0)) {
                assert_eq!(text(&choice["delta"]["content"]), "", "{choice}");
                for call in choice["delta"]["tool_calls"]
                    .as_array()
                    .into_iter()
                    .flatten()
                {
                    let at = call["index"].as_u64().unwrap() as usize;
                    if at == calls.len() {
                        calls.push(Default::default());
                    }
                    calls[at].0 += &text(&call["function"]["name"]);
                    calls[at].1 += &text(&call["function"]["arguments"]);
                }
                reasons.extend(choice["finish_reason"].as_str());
            }
            assert_eq!(reasons, [reason]);
            let wanted = whole["tool_calls"].as_array().unwrap().iter();
            let wanted: Vec<_> = wanted
                .map(|c| {
                    (
                        text(&c["function"]["name"]),
                        text(&c["function"]["arguments"]),
                    )
                })
                .collect();
            assert_eq!(calls, wanted);
            for (name, arguments) in &calls {
                right_call(name, &serde_json::from_str(arguments).unwrap());
            }
        }
        let of = |tool: &Value| {
            let function = &tool["function"];
            json!({"name": function["name"], "input_schema": function["parameters"]})
        };
        let anthropic: Vec<Value> = tools().iter().map(of).collect();
        for choice in [
            json!({"type": "any"}),
            json!({"type": "tool", "name": name}),
        ] {
            let body = messages(json!({"tools": anthropic, "tool_choice": choice, "seed": seed}));
            let whole = server.post(MESSAGES, &body).json();
            let reply = server.post(MESSAGES, &with(body, json!({"stream": true})));
            let events = reply.body.lines().filter_map(|l| l.strip_prefix("data: "));
            let (mut uses, mut reason) = (Vec::new(), Value::Null);
            for event in events.map(|e| serde_json::from_str::<Value>(e).unwrap()) {
                let block = &event["content_block"];
                if block["type"] == "tool_use" {
                    uses.push((text(&block["name"]), String::new()));
                }
                assert_ne!(block["type"], "text");
                if event["delta"]["type"] == "input_json_delta" {
                    uses.last_mut().unwrap().1 += &text(&event["delta"]["partial_json"]);
                }
                if event["type"] == "message_delta" {
                    reason = event["delta"]["stop_reason"].clone();
                }
            }
            assert_eq!(reason, "tool_use");
            let blocks = whole["content"].as_array().unwrap().iter();
            let wanted: Vec<_> = blocks.filter(|b| b["type"] == "tool_use").collect();
            assert_eq!(uses.len(), wanted.len());
            for ((name, input), wanted) in uses.iter().zip(wanted) {
                assert_eq!(json!(name), wanted["name"]);
                let input: Value = match input.as_str() {
                    "" => json!({}),
                    text => serde_json::from_str(text).unwrap(),
                };
                assert_eq!(input, wanted["input"]);
                right_call(name, &input);
            }
        }
    }
    server.stop();
}

#[test]
fn an_answer_cut_short_says_so() {
    let server = Server::start(setup(), |_| {});
    let long = json!({"type": "object", "properties": {"a": {"type": "string", "minLength": 200}},
        "required": ["a"]});
    let body = chat(
        json!({"response_format": format_of(&long), "max_tokens": 50, "reasoning_effort": "none"}),
    );
    let choice = server.post(CHAT, &body).json()["choices"][0].clone();
    assert_eq!(choice["finish_reason"], "length");
    let text = choice["message"]["content"].as_str().unwrap();
    assert!(text.starts_with('{') && serde_json::from_str::<Value>(text).is_err());
    // In the middle of a call there is no call, and in the reasoning nothing at all.
    let tool = json!([{"type": "function", "function": {"name": "f", "parameters": long}}]);
    for (max_tokens, effort) in [(90, "none"), (5, "high")] {
        let body = chat(
            json!({"tools": tool, "tool_choice": "required", "max_tokens": max_tokens,
            "reasoning_effort": effort}),
        );
        let choice = server.post(CHAT, &body).json()["choices"][0].clone();
        assert_eq!(choice["finish_reason"], "length");
        assert!(choice["message"].get("tool_calls").is_none(), "{choice}");
    }
    // A stop string ends it as any other.
    let body = json!({"model": MODEL, "prompt": "a", "max_tokens": 500, "stop": "{",
        "response_format": {"type": "json_object"}});
    let choice = server.post(TEXT, &body).json()["choices"][0].clone();
    assert_eq!(
        (&choice["text"], &choice["stop_reason"]),
        (&json!(""), &json!("{"))
    );
    // With `ignore_eos` too the form has nothing to go on with after its end.
    let body = json!({"model": MODEL, "prompt": "a", "max_tokens": 200, "ignore_eos": true,
        "response_format": format_of(&json!({"type": "boolean"}))});
    let choice = server.post(TEXT, &body).json()["choices"][0].clone();
    assert!(["true", "false"].contains(&choice["text"].as_str().unwrap()));
    assert_eq!(choice["finish_reason"], "length");
    // End tokens that do not count yet come after the text, and it stays whole.
    let body = json!({"model": MODEL, "prompt": "a", "max_tokens": 900, "min_tokens": 800,
        "response_format": format_of(&json!({"type": "boolean"}))});
    let reply = server.post(TEXT, &body).json();
    assert!(["true", "false"].contains(&reply["choices"][0]["text"].as_str().unwrap()));
    assert_eq!(reply["usage"]["completion_tokens"], 801);
    server.stop();
}

#[test]
fn what_cannot_be_held_is_refused_and_named() {
    let server = Server::start(setup(), |_| {});
    let refused = |path: &str, body: Value, param: Value, parts: &[&str]| {
        let reply = server.post(path, &body);
        assert_eq!(reply.status, 400, "{body}: {}", reply.body);
        let error = reply.json()["error"].clone();
        assert_eq!(error["param"], param, "{error}");
        let message = error["message"].as_str().unwrap();
        for part in parts {
            assert!(message.contains(part), "{message}");
        }
    };
    let schema = |schema: Value| chat(json!({"response_format": format_of(&schema)}));
    for (bad, parts) in [
        (
            json!({"type": "object", "properties": {"a": {"type": "integer", "multipleOf": 5}}}),
            vec!["#/properties/a", "`multipleOf`"],
        ),
        (json!({"type": "string", "pattern": "\\bx"}), vec!["`\\b`"]),
        (json!({"$ref": "#"}), vec!["leads back"]),
        (json!([]), vec!["must be an object"]),
        (
            json!({"type": "object", "properties": {"a": {"$ref": "#"}}, "required": ["a"]}),
            vec!["never ends"],
        ),
    ] {
        refused(CHAT, schema(bad.clone()), json!("response_format"), &parts);
        let text = json!({"model": MODEL, "prompt": "a", "response_format": format_of(&bad)});
        refused(TEXT, text, json!("response_format"), &parts);
        // Also where a forced call leaves nothing for it to hold for.
        let forced = with(
            schema(bad),
            json!({"tools": tools(), "tool_choice": "required"}),
        );
        refused(CHAT, forced, json!("response_format"), &parts);
    }
    for (format, param) in [
        (json!({"type": "structural_tag"}), "response_format"),
        (json!({}), "body.response_format.type"),
        (json!("json"), "body.response_format"),
        (
            json!({"type": "json_schema"}),
            "body.response_format.json_schema",
        ),
        (
            json!({"type": "json_schema", "json_schema": {"name": "a"}}),
            "body.response_format.json_schema.schema",
        ),
        (
            json!({"type": "json_schema", "json_schema": {"schema": {}}}),
            "body.response_format.json_schema.name",
        ),
    ] {
        refused(
            CHAT,
            chat(json!({"response_format": format})),
            json!(param),
            &[],
        );
    }
    let forced = |tools: Value, choice: Value| chat(json!({"tools": tools, "tool_choice": choice}));
    let named = json!({"type": "function", "function": {"name": "nobody"}});
    for (body, param, part) in [
        (
            forced(json!([]), json!("required")),
            "tool_choice",
            "`tools` must be set",
        ),
        (
            forced(json!(tools()), named),
            "tool_choice",
            "The tool `nobody`",
        ),
        (
            forced(json!(tools()), json!("any")),
            "tool_choice",
            "\"required\"",
        ),
        (
            forced(json!(tools()), json!({"type": "function"})),
            "tool_choice",
            "my_function",
        ),
        (
            forced(
                json!([{"type": "function", "function": {"name": "f", "parameters": {"type": "object",
                    "properties": {"a": {"not": {}}}}}}]),
                json!("required"),
            ),
            "tools",
            "tools[0].function.parameters#/properties/a: `not`",
        ),
    ] {
        refused(CHAT, body, json!(param), &[part]);
    }
    // The other tools do not matter where one is named.
    let bad = json!({"type": "function", "function": {"name": "bad", "parameters": {"type": "object",
        "properties": {"a": {"not": {}}}}}});
    let mut some = tools();
    some.push(bad);
    let choice = json!({"type": "function", "function": {"name": "now"}});
    let body = chat(json!({"tools": some, "tool_choice": choice, "max_tokens": 2000}));
    assert_eq!(server.post(CHAT, &body).status, 200);
    let body = messages(
        json!({"tools": [{"name": "a", "input_schema": {}}], "tool_choice": {"type": "tool"}}),
    );
    let reply = server.post(MESSAGES, &body);
    assert!(reply.status == 400 && reply.body.contains("tool_choice.name is required"));
    let body = messages(json!({"tool_choice": {"type": "any"}}));
    let reply = server.post(MESSAGES, &body);
    assert!(reply.status == 400 && reply.body.contains("`tools` must be set"));
    assert_eq!(server.metric("rllm:requests_failed_total"), 0);
    server.stop();
}

/// Patterns whose groups are nothing, many times over: with one for each of the places to read a
/// body, everybody else waited for ever while `/health` said 200.
#[test]
fn patterns_of_nothing_stop_nobody() {
    let server = Server::start(setup(), |_| {});
    for pattern in [
        "((((){10000}){10000}){10000}){10000}",
        "((((a{0,1}){10000}){10000}){10000}){10000}",
        "((((^|$|){10000}){10000}){10000}){10000}",
    ] {
        let format = format_of(&json!({"type": "string", "pattern": pattern}));
        let body = chat(json!({"max_tokens": 5, "response_format": format})).to_string();
        // The clients leave at once.
        let held: Vec<_> = (0..4)
            .map(|_| send(server.at, "POST", CHAT, &[], &body))
            .collect();
        std::thread::sleep(Duration::from_millis(100));
        drop(held);
        let begun = Instant::now();
        let text = json!({"prompt": "a"});
        for (path, body) in [
            (CHAT, chat(json!({"max_tokens": 5}))),
            (MESSAGES, messages(json!({}))),
            ("/tokenize", text),
        ] {
            let mut stream = send(server.at, "POST", path, &[], &body.to_string());
            let socket = stream.get_ref();
            let wait = Some(Duration::from_secs(20));
            socket.set_read_timeout(wait).unwrap();
            let mut line = String::new();
            stream.read_line(&mut line).expect("an answer");
            assert!(line.contains("200"), "{pattern} {path}: {line}");
        }
        assert!(begun.elapsed() < Duration::from_secs(15), "{pattern}");
    }
    server.stop();
}

/// What is wrong with the tools or the schema as a whole names the field too, whether or not there
/// is the other.
#[test]
fn a_refusal_of_the_whole_names_its_field() {
    let setup = Setup {
        context: 100_000,
        ..setup()
    };
    let server = Server::start(setup, |_| {});
    let alike = |i: usize| {
        json!({"type": "object", "required": ["a", format!("b{i}")], "properties": {
            "a": {"type": "integer"}, "c": {"type": "integer"}, "d": {"type": "integer"},
            (format!("b{i}")): {"type": "integer"}}})
    };
    let crowd = json!({ "anyOf": (0..500).map(alike).collect::<Vec<_>>() });
    let tool = |parameter: Value| {
        json!([{"type": "function", "function": {"name": "now", "parameters": {
            "type": "object", "properties": {"p": parameter}, "required": ["p"]}}}])
    };
    let plain = json!({"type": "integer"});
    let forced = json!({"tools": tool(crowd.clone()), "tool_choice": "required"});
    let format = json!({"response_format": format_of(&crowd)});
    let both = json!({"tools": tool(plain.clone()), "tool_choice": "required",
                      "response_format": format_of(&crowd)});
    let auto = json!({"tools": tool(plain.clone()), "response_format": format_of(&crowd)});
    let tools = json!({"tools": tool(crowd.clone()), "response_format": format_of(&plain)});
    for (body, wanted) in [
        (auto, "response_format"),
        (tools, "tools"),
        (forced, "tools"),
        (format, "response_format"),
        (both, "response_format"),
    ] {
        let mut body = chat(body);
        body["max_tokens"] = json!(5);
        let reply = server.post(CHAT, &body);
        let error = reply.json()["error"].clone();
        assert_eq!(
            (reply.status, &error["param"]),
            (400, &json!(wanted)),
            "{error}"
        );
        let message = error["message"].as_str().unwrap();
        assert!(
            message.contains("begin alike") && !message.contains("``"),
            "{message}"
        );
    }
    server.stop();
}

/// A schema that is too large by itself is named, and one that is only too large together with the
/// tools is not.
#[test]
fn what_is_too_large_is_named() {
    // The prompt has the tools, a token for each byte here, and its length is judged first.
    let setup = Setup {
        context: 10_000_000,
        ..setup()
    };
    let server = Server::start(setup, |_| {});
    let long = |n: usize| -> Value {
        let all = (0..n).map(|i| "x".repeat(60_000) + &i.to_string());
        json!({"enum": all.collect::<Vec<_>>()})
    };
    let tool = |parameters: Value| json!([{"type": "function", "function": {"name": "now", "parameters": parameters}}]);
    let large = |n: usize| tool(json!({"type": "object", "properties": {"a": long(n)}}));
    for choice in ["auto", "required"] {
        for (schema, tools, wanted) in [
            (80, tool(json!({"type": "object"})), "response_format"),
            (80, large(80), "response_format"),
            (1, large(80), "tools"),
            (40, large(40), "tools"),
        ] {
            let body = json!({"tools": tools, "tool_choice": choice,
                              "response_format": format_of(&long(schema))});
            let reply = server.post(CHAT, &chat(body));
            let error = reply.json()["error"].clone();
            assert_eq!(
                (reply.status, &error["param"]),
                (400, &json!(wanted)),
                "{error}"
            );
        }
    }
    server.stop();
}

/// Schemas that take most of a second each, far more than there are places to make them: requests
/// without one are read beside them as ever.
#[test]
fn slow_schemas_wait_for_each_other_and_nobody_else_does() {
    let server = Server::start(setup(), |_| {});
    let slow: Vec<_> = (0..200)
        .map(|i| json!({"type": "string", "pattern": format!("^(a|b)*a(a|b){{12}}{i}$")}))
        .collect();
    let body = |seed: usize| {
        let format = format_of(&json!({ "anyOf": slow }));
        chat(json!({"max_tokens": 5, "response_format": format, "seed": seed})).to_string()
    };
    let begun = Instant::now();
    let one = receive(send(server.at, "POST", CHAT, &[], &body(0)));
    let alone = begun.elapsed();
    assert_eq!(one.status, 400, "{}", one.body);
    let held: Vec<_> = (1..=16)
        .map(|seed| send(server.at, "POST", CHAT, &[], &body(seed)))
        .collect();
    std::thread::sleep(Duration::from_millis(100));
    let mut longest = Duration::ZERO;
    for _ in 0..5 {
        for (path, body) in [
            (CHAT, chat(json!({"max_tokens": 5}))),
            (MESSAGES, messages(json!({}))),
            ("/tokenize", json!({"prompt": "a"})),
        ] {
            let begun = Instant::now();
            assert_eq!(server.post(path, &body).status, 200, "{path}");
            longest = longest.max(begun.elapsed());
        }
    }
    println!("SLOW one alone {alone:?}, an ordinary request beside 16 of them {longest:?}");
    // Two at a time, so the last of them waits for seven others.
    assert!(
        longest < alone + Duration::from_millis(300),
        "{longest:?} beside {alone:?}"
    );
    // They are all answered in the end.
    for stream in held {
        assert_eq!(receive(stream).status, 400);
    }
    server.stop();
}

/// The reader of a call ends a value at a mark, also inside a string of JSON: the model may want
/// to write one there, and the client still gets arguments that fit.
#[test]
fn a_mark_that_the_model_wants_in_the_json_of_a_call_does_not_end_it() {
    let Some(tokenizer) = real_tokenizer() else {
        return;
    };
    let items = json!({"type": "object", "properties": {"old": {"type": "string", "maxLength": 60},
        "new": {"type": "string", "maxLength": 9}}, "required": ["old", "new"], "additionalProperties": false});
    let parameters = json!({"type": "object", "required": ["edits"], "properties": {
        "edits": {"type": "array", "items": items, "maxItems": 3}}});
    let tool = json!({"type": "function", "function": {"name": "edit", "parameters": parameters}});
    for mark in [
        "<parameter=x>",
        "</parameter>",
        "</function>",
        "<function=edit>",
    ] {
        let script = format!(
            "<tool_call>\n<function=edit>\n<parameter=edits>\n[{{\"old\": \"{mark}\\n</parameter>\", \
             \"new\": \"\"}}]\n</parameter>\n\
             </function>\n</tool_call>"
        );
        let words = tokenizer.clone();
        let setup = setup();
        let tokens = 2 * setup.context;
        let engines = engine_over(&setup, tokenizer.clone(), move |worker, left| {
            let mut model = Scripted::new(&words, &script, 2, tokens);
            let ended = worker.run(&mut model);
            let _ = left.send((model.open, model.reserved));
            ended
        });
        let server = Server::over(setup, tokenizer.clone(), engines);
        server.wait("ready", |s| s.get("/health").status == 200);
        let mut seen = 0;
        for seed in 0..20 {
            let body = json!({"tools": [tool], "tool_choice": "required", "seed": seed,
                "reasoning_effort": "none", "max_tokens": 3000});
            let reply = server.post(CHAT, &chat(body));
            let choice = &reply.json()["choices"][0];
            // After the mark that it does not get the model draws at random, some for too long.
            let calls = choice["message"]["tool_calls"].as_array();
            assert!(calls.is_some() || choice["finish_reason"] == "length");
            for call in calls.into_iter().flatten() {
                seen += 1;
                let arguments = call["function"]["arguments"].as_str().unwrap();
                let value: Value = serde_json::from_str(arguments).unwrap();
                let misfit = check::misfit(&parameters, &parameters, &value, &matches);
                assert_eq!(misfit, None, "{mark} {seed}: {arguments}");
                for name in value.as_object().unwrap().keys() {
                    assert_eq!(name, "edits", "{arguments}");
                }
            }
        }
        println!("{mark}: {seen} calls");
        assert!(seen > 5, "{mark}: {seen} calls");
        server.stop();
    }
}

/// A card that cannot take the small kernel of the masks: what needs it is refused, and nothing
/// else.
#[test]
fn without_the_kernel_of_the_masks_only_forms_are_refused() {
    let setup = setup();
    let tokens = 2 * setup.context;
    let engines = engine_over(&setup, tokenizer(), move |worker, left| {
        let mut model = Scripted::new(&tokenizer(), "Let me see.</think>Hi.", 2, tokens);
        let ended = worker.run(&mut model);
        let _ = left.send((model.open, model.reserved));
        ended
    });
    rllm_server::constrain::prepared(&engines.metrics, Ok(()));
    assert!(engines.metrics.unsteered.get().is_none());
    let failed = rllm_runtime::RuntimeError::Invalid("no kernel".into());
    rllm_server::constrain::prepared(&engines.metrics, Err(failed));
    let server = Server::over(setup, tokenizer(), engines);
    server.wait("ready", |s| s.get("/health").status == 200);
    let object = json!({"response_format": {"type": "json_object"}});
    let forced = json!({"tools": tools(), "tool_choice": "required"});
    let text = json!({"model": MODEL, "prompt": "a"});
    for (path, body) in [
        (CHAT, chat(object.clone())),
        (CHAT, chat(forced)),
        (TEXT, with(text, object)),
        (
            MESSAGES,
            messages(json!({"tool_choice": {"type": "any"}, "tools": [
            {"name": "now", "input_schema": {"type": "object", "properties": {}}}]})),
        ),
    ] {
        let reply = server.post(path, &body);
        assert_eq!(reply.status, 503, "{path}: {}", reply.body);
        assert!(reply.body.contains("cannot steer"), "{}", reply.body);
    }
    let plain = json!({"tools": tools(), "tool_choice": "auto",
        "response_format": {"type": "text"}});
    assert_eq!(server.post(CHAT, &chat(plain)).status, 200);
    server.stop();
}

/// The flag off is the server of before: the same words, and nothing of it in `/metrics`. The
/// tests of the other files run with it off too.
#[test]
fn without_the_flag_the_fields_are_refused_as_before() {
    let server = Server::start(Setup::default(), |_| {});
    let error = |path: &str, body: Value| {
        let reply = server.post(path, &body);
        assert_eq!(reply.status, 400);
        let error = reply.json()["error"].clone();
        (
            error["param"].clone(),
            error["message"].as_str().unwrap().to_string(),
        )
    };
    let format = json!({"response_format": {"type": "json_object"}});
    let text = json!({"model": MODEL, "prompt": "a"});
    for (path, body) in [(CHAT, chat(format.clone())), (TEXT, with(text, format))] {
        let wanted = "`response_format` is not supported with this value";
        assert_eq!(error(path, body), (json!("response_format"), wanted.into()));
    }
    let wanted = "`tool_choice` may only be \"auto\" or \"none\"";
    for choice in [
        json!("required"),
        json!({"type": "function", "function": {"name": "now"}}),
    ] {
        let body = chat(json!({"tools": tools(), "tool_choice": choice}));
        assert_eq!(error(CHAT, body), (json!("tool_choice"), wanted.into()));
    }
    let body = messages(json!({"tool_choice": {"type": "any"}}));
    assert!(
        error(MESSAGES, body)
            .1
            .contains("`tool_choice.type` may only be")
    );
    let plain = chat(json!({"response_format": {"type": "text"}, "tool_choice": "auto"}));
    assert_eq!(server.post(CHAT, &plain).status, 200);
    assert!(!server.get("/metrics").body.contains("formed"));
    server.stop();
}

#[test]
fn an_answer_in_a_form_has_no_drafts_and_leaves_the_others_alone() {
    let without = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let seen = without.clone();
    let server = Server::start(setup(), move |m| {
        m.without_drafts = seen;
        m.slice = 3;
    });
    let plain = server.post(CHAT, &chat(json!({})));
    let form = chat(json!({"response_format": {"type": "json_object"}, "max_tokens": 2000}));
    // Side by side: a stream of one while the other answers.
    let mut stream = server.open(CHAT, &with(form.clone(), json!({"stream": true})));
    let beside = server.post(CHAT, &chat(json!({})));
    assert_eq!(said(&beside).0, said(&plain).0);
    let mut line = String::new();
    while !line.contains("[DONE]") {
        line.clear();
        assert!(stream.read_line(&mut line).unwrap() > 0);
    }
    assert_eq!(without.load(Relaxed), 1);
    // The metric of the header counts the header alone, and only a server with the layer has it.
    assert_eq!(server.metric("rllm:formed_requests_total"), 1);
    server.stop();
}

/// Schemas that are made to take long, while another answer streams: how long its longest pause is.
/// The time of each token of the scripted model is 2 ms.
#[test]
fn a_hostile_schema_does_not_hold_the_others_up() {
    let Some(tokenizer) = real_tokenizer() else {
        return;
    };
    let words = tokenizer.clone();
    let setup = Setup {
        sessions: 4,
        context: 16384,
        ..setup()
    };
    let engines = engine_over(&setup, tokenizer.clone(), move |worker, left| {
        let long = "một hai ba bốn ".repeat(3000);
        let mut model = Scripted::new(&words, &long, 4, 4 * 16384);
        model.draw_time = Duration::from_millis(2);
        let ended = worker.run(&mut model);
        let _ = left.send((model.open, model.reserved));
        ended
    });
    let server = Server::over(setup, tokenizer, engines);
    server.wait("ready", |s| s.get("/health").status == 200);
    let wide: Vec<_> = (0..60)
        .map(|i| json!({"type": "string", "pattern": format!("^[^{i}]*[^a]b{{{}}}$", i + 1)}))
        .collect();
    let fields: serde_json::Map<_, _> = (0..500)
        .map(|i| {
            (
                format!("field_{i}"),
                json!({"type": "string", "pattern": "a.*b"}),
            )
        })
        .collect();
    let alive: Vec<_> = (0..500)
        .map(|i| json!({"type": "string", "pattern": format!("^.*x{i}$")}))
        .collect();
    let lists: Vec<_> = (0..500)
        .map(|i| json!({"type": "array", "maxItems": 10_000_000 + i, "items": {"type": "integer"}}))
        .collect();
    let strings: Vec<_> = (0..500)
        .map(|i| json!({"type": "string", "maxLength": 100_000 + i}))
        .collect();
    let hostile = [
        json!({"anyOf": lists}),
        json!({"anyOf": strings}),
        json!({"anyOf": alive}),
        json!({"anyOf": wide}),
        json!({"type": "object", "properties": fields}),
        json!({"type": "string", "pattern": "(a|b)*a(a|b){18}"}),
        json!({"enum": (0..100_000).map(|i| format!("word {i}")).collect::<Vec<_>>()}),
        json!({"type": "array", "items": {"anyOf": vec![json!({"$ref": "#"}); 8]}}),
        json!({"$ref": "#"}),
    ];
    let mut stream = server.open(
        CHAT,
        &chat(json!({"stream": true, "max_tokens": 8000, "reasoning_effort": "none"})),
    );
    let longest = std::thread::scope(|scope| {
        let reader = scope.spawn(move || {
            let (mut longest, mut last, mut line) =
                (Duration::ZERO, None::<Instant>, String::new());
            let mut events = 0;
            while !line.contains("[DONE]") {
                line.clear();
                if stream.read_line(&mut line).unwrap() == 0 {
                    break;
                }
                if line.contains("data: ") {
                    let now = Instant::now();
                    longest = longest.max(last.map_or(Duration::ZERO, |last| now - last));
                    (last, events) = (Some(now), events + 1);
                }
            }
            assert!(events > 5000, "{events} events");
            longest
        });
        for (i, schema) in hostile.iter().enumerate() {
            // Three at once, as many as run beside the stream: what they cost adds up in a step.
            let at = server.at;
            let asked = [0, 1, 2].map(|seed| {
                scope.spawn(move || {
                    let begun = Instant::now();
                    let body = chat(json!({"response_format": format_of(schema), "seed": seed,
                        "max_tokens": 60, "reasoning_effort": "none"}));
                    let status = receive(send(at, "POST", CHAT, &[], &body.to_string())).status;
                    assert!([200, 400].contains(&status), "{status}");
                    (status, begun.elapsed().as_millis())
                })
            });
            let asked = asked.map(|a| a.join().unwrap());
            println!("HOSTILE {i} (status, ms)={asked:?}");
        }
        reader.join().unwrap()
    });
    println!(
        "HOSTILE longest_pause_ms={:.1}",
        longest.as_secs_f64() * 1e3
    );
    // 50 ms is the limit on a machine of its own; a busy one stops everything for longer.
    assert!(longest < Duration::from_millis(500), "{longest:?}");
    server.stop();
}
