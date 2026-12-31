use super::qwen4::{Ids, Qwen4};
use super::*;
use rllm_text::stream::TextStream;
use serde_json::{Value, json};
use std::{collections::HashMap, path::Path};

const THINK: u32 = 1;
const END_THINK: u32 = 2;
const CALL: u32 = 3;
const END_CALL: u32 = 4;
const OTHER: u32 = 5;
const NAMES: [(&str, u32); 5] = [
    ("<think>", THINK),
    ("</think>", END_THINK),
    ("<tool_call>", CALL),
    ("</tool_call>", END_CALL),
    ("<|im_end|>", OTHER),
];

fn tools() -> Vec<Value> {
    vec![
        json!({"type": "function", "function": {
            "name": "tra_ton_kho",
            "description": "Tra số lượng tồn kho của một mã hàng",
            "parameters": {"type": "object", "properties": {
                "ma_hang": {"type": "string"}, "kho": {"type": "string"}
            }, "required": ["ma_hang"]}
        }}),
        json!({"type": "function", "function": {"name": "demo", "parameters": {
            "type": "object",
            "properties": {
                "s": {"type": "string"},
                "i": {"type": "integer"},
                "n": {"type": "number"},
                "b": {"type": "boolean"},
                "o": {"type": "object"},
                "a": {"type": "array"},
                "z": {"type": "null"},
                "u": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                "l": {"type": ["integer", "null"]},
                "e": {"enum": [1, 2]},
                "d": {"description": "no type"},
                "m": {"type": ["string", "integer"]}
            }
        }}}),
    ]
}

/// Text with the names of control tokens in it, as pieces.
fn pieces(text: &str) -> Vec<Piece> {
    let mut out = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        let next = NAMES
            .iter()
            .filter_map(|(name, id)| rest.find(name).map(|at| (at, name.len(), *id)))
            .min();
        let Some((at, len, id)) = next else {
            out.push(Piece::Text(rest.into()));
            break;
        };
        if at > 0 {
            out.push(Piece::Text(rest[..at].into()));
        }
        out.push(Piece::Special(id));
        rest = &rest[at + len..];
    }
    out
}

fn make(thinking: bool, tools: &[Value]) -> Qwen4 {
    Qwen4::new(Ids::new(THINK, END_THINK, CALL, END_CALL), thinking, tools)
}

/// Joins neighbours of one kind.
fn merge(parts: Vec<Part>) -> Vec<Part> {
    let mut out: Vec<Part> = Vec::new();
    for part in parts {
        match (out.last_mut(), &part) {
            (Some(Part::Reasoning(a)), Part::Reasoning(b))
            | (Some(Part::Content(a)), Part::Content(b)) => a.push_str(b),
            (Some(Part::ToolArgs { index: i, text: a }), Part::ToolArgs { index: j, text: b })
                if i == j =>
            {
                a.push_str(b)
            }
            _ => out.push(part),
        }
    }
    out
}

/// Feeds the pieces and the end. Checks what every answer must keep: calls come in order, each
/// has its parts in order, and its arguments read as a JSON object.
///
/// Also that every stretch of content is found where the parser says it came from.
fn run(mut parser: impl ModelParser, pieces: Vec<Piece>) -> Vec<Part> {
    // What it was given, with one byte for each control token, and the names of those by place.
    let (mut given, mut names) = (String::new(), HashMap::new());
    let (mut parts, mut behind) = (Vec::new(), 0);
    parser.note_sources();
    let count = pieces.len();
    let last = std::iter::once(None);
    for (i, piece) in pieces.into_iter().map(Some).chain(last).enumerate() {
        match &piece {
            Some(Piece::Text(text)) => given += text,
            Some(Piece::Special(id)) => {
                names.insert(given.len(), *id);
                given.push('\0');
            }
            None => assert_eq!(i, count),
        }
        let new = match piece {
            Some(piece) => parser.push(piece),
            None => parser.finish(),
        };
        let told = new.iter().filter_map(|part| match part {
            Part::Content(text) => Some(text.as_str()),
            _ => None,
        });
        let told: String = told.collect();
        let sources = parser.sources();
        let mut found = String::new();
        for source in sources.all {
            assert!(source.from.start >= behind, "{source:?} after {behind}");
            behind = source.from.end;
            match names.contains_key(&source.from.start) {
                // The name of a control token that is text, whatever its number is here.
                true => {
                    assert_eq!(source.from.len(), 1);
                    let name = &told[found.len()..][..source.len];
                    assert!(NAMES.iter().any(|(known, _)| *known == name), "{name}");
                    found += name;
                }
                false => {
                    assert_eq!(source.from.len(), source.len);
                    found += &given[source.from];
                }
            }
        }
        assert_eq!(found, told);
        assert!(sources.behind >= behind && sources.behind <= given.len());
        behind = sources.behind;
        parts.extend(new);
    }
    let parts = merge(parts);
    // What the parser says of unfinished calls fits the parts. It may know of one without a name.
    let ended = |i| parts.contains(&Part::ToolEnd { index: i });
    let mut starts = parts.iter().filter_map(|part| match part {
        Part::ToolStart { index, .. } => Some(*index),
        _ => None,
    });
    if let Some(i) = starts.find(|&i| !ended(i)) {
        assert!(parser.cut().is_some_and(|said| said <= i), "{parts:?}");
    }
    let (mut next, mut open, mut args) = (0, None, String::new());
    // A call without `ToolEnd` is cut: what it has is the start of an object, never a whole one.
    let cut = |open: Option<usize>, args: &str| {
        assert!(
            open.is_none() || serde_json::from_str::<Value>(args).is_err(),
            "{args:?}"
        );
    };
    for part in &parts {
        match part {
            Part::ToolStart { index, .. } => {
                cut(open, &args);
                assert!(*index == next, "{parts:?}");
                (open, next, args) = (Some(*index), next + 1, String::new());
            }
            Part::ToolArgs { index, text } => {
                assert_eq!(open, Some(*index), "{parts:?}");
                args += text;
            }
            Part::ToolEnd { index } => {
                assert_eq!(open.take(), Some(*index), "{parts:?}");
                let value: Value = serde_json::from_str(&args).unwrap_or_else(|e| {
                    panic!("{args:?} is not JSON ({e}) in {parts:?}");
                });
                assert!(value.is_object(), "{args:?}");
            }
            _ => {}
        }
    }
    cut(open, &args);
    parts
}

#[derive(Debug, PartialEq)]
struct Out {
    reasoning: String,
    content: String,
    calls: Vec<(String, String)>,
    /// Indices of the calls that have no `ToolEnd`.
    cut: Vec<usize>,
}

fn summary(parts: &[Part]) -> Out {
    let mut out = Out {
        reasoning: String::new(),
        content: String::new(),
        calls: Vec::new(),
        cut: Vec::new(),
    };
    let ended: Vec<usize> = parts
        .iter()
        .filter_map(|p| match p {
            Part::ToolEnd { index } => Some(*index),
            _ => None,
        })
        .collect();
    out.cut = (0..parts
        .iter()
        .filter(|p| matches!(p, Part::ToolStart { .. }))
        .count())
        .filter(|i| !ended.contains(i))
        .collect();
    for part in parts {
        match part {
            Part::Reasoning(t) => out.reasoning += t,
            Part::Content(t) => out.content += t,
            Part::ToolStart { name, .. } => out.calls.push((name.clone(), String::new())),
            Part::ToolArgs { text, .. } => out.calls.last_mut().unwrap().1 += text,
            Part::ToolEnd { .. } => {}
        }
    }
    out
}

fn go_with(thinking: bool, tools: &[Value], text: &str) -> Out {
    summary(&run(make(thinking, tools), pieces(text)))
}

fn go(thinking: bool, text: &str) -> Out {
    go_with(thinking, &tools(), text)
}

/// The text of one call, as the chat template writes it.
fn call(name: &str, params: &[(&str, &str)]) -> String {
    let mut text = format!("<tool_call>\n<function={name}>\n");
    for (key, value) in params {
        text += &format!("<parameter={key}>\n{value}\n</parameter>\n");
    }
    text + "</function>\n</tool_call>"
}

fn calls(out: &Out) -> Vec<(&str, &str)> {
    out.calls
        .iter()
        .map(|(n, a)| (n.as_str(), a.as_str()))
        .collect()
}

fn text(s: &str) -> Piece {
    Piece::Text(s.into())
}

#[test]
fn a_call_after_the_reasoning() {
    let answer = format!(
        "The user asks.</think>{}<|im_end|>",
        call("tra_ton_kho", &[("ma_hang", "ABC-200"), ("kho", "HN")])
    );
    let parts = run(make(true, &tools()), pieces(&answer));
    assert_eq!(
        parts,
        [
            Part::Reasoning("The user asks.".into()),
            Part::ToolStart {
                index: 0,
                name: "tra_ton_kho".into()
            },
            Part::ToolArgs {
                index: 0,
                text: r#"{"ma_hang": "ABC-200", "kho": "HN"}"#.into()
            },
            Part::ToolEnd { index: 0 },
        ]
    );
    // Blanks between the end of the reasoning and the call are not an answer.
    let out = go(true, &format!("hm</think>\n\n{}", call("demo", &[])));
    assert_eq!(
        (out.content.as_str(), calls(&out)),
        ("", vec![("demo", "{}")])
    );
}

#[test]
fn vietnamese_stays_as_it_is() {
    let out = go(
        false,
        &call("tra_ton_kho", &[("ma_hang", "Sơn chống thấm – Hà Nội ệ🙂")]),
    );
    assert_eq!(
        calls(&out),
        [(
            "tra_ton_kho",
            r#"{"ma_hang": "Sơn chống thấm – Hà Nội ệ🙂"}"#
        )]
    );
}

#[test]
fn several_calls_in_one_answer() {
    let one_block = "<tool_call>\n<function=demo>\n<parameter=s>\n1\n</parameter>\n</function>\n\
                     <function=tra_ton_kho>\n</function>\n</tool_call>";
    let answer = format!(
        "</think>Để xem.{one_block}\n{}",
        call("demo", &[("i", "7")])
    );
    let out = go(true, &answer);
    assert_eq!(
        calls(&out),
        [
            ("demo", r#"{"s": "1"}"#),
            ("tra_ton_kho", "{}"),
            ("demo", r#"{"i": 7}"#)
        ]
    );
    // Text that follows non-blank text is kept, like in the stream of vLLM.
    assert_eq!(out.content, "Để xem.\n");
    // A call that is not closed before the next one.
    let out = go(
        false,
        "<tool_call>\n<function=demo>\n<tool_call>\n<function=demo>\n",
    );
    // The first is whole, the second has no end.
    assert_eq!(calls(&out), [("demo", "{}"), ("demo", "{")]);
    assert_eq!(out.cut, [1]);
}

#[test]
fn a_call_token_in_the_reasoning_starts_a_call_but_its_text_does_not() {
    // vLLM: `<tool_call>` ends the reasoning.
    let out = go(true, &format!("hmm {}", call("demo", &[("s", "x")])));
    assert_eq!(out.reasoning, "hmm ");
    assert_eq!(calls(&out), [("demo", r#"{"s": "x"}"#)]);
    // The same characters as text are only text, in the reasoning and in the answer.
    let spelled = "a <tool_call>\n<function=demo>\n</function> b";
    let mut p = make(true, &tools());
    assert_eq!(p.push(text(spelled)), [Part::Reasoning(spelled.into())]);
    let out = summary(&run(make(false, &tools()), vec![text(spelled)]));
    assert_eq!((out.content.as_str(), out.calls.len()), (spelled, 0));
    // A bare `<function=` is content, as in qwen4 (qwen3 would start a call).
    let bare = "<function=demo>\n</function>";
    assert_eq!(go(false, bare).content, bare);
    // An end token that closes nothing is text, in the reasoning and in the answer.
    assert_eq!(go(true, "a</tool_call>b").reasoning, "a</tool_call>b");
    assert_eq!(go(false, "a</tool_call>b").content, "a</tool_call>b");
}

#[test]
fn the_answer_may_end_in_the_middle_of_a_call() {
    let head = "<tool_call>\n<function=demo>\n";
    let cases = [
        ("<tool_call>", vec![]),
        ("<tool_call>\n<function=dem", vec![]),
        ("<tool_call>\n<function=demo>", vec![("demo", "{")]),
        // What was sent stays as it is: no quote, no brace, no end.
        ("<parameter=s>\nABC-2", vec![("demo", r#"{"s": "ABC-2"#)]),
        ("<parameter=s>\nabc\n", vec![("demo", r#"{"s": "abc"#)]),
        (
            "<parameter=s>\nabc\n</para",
            vec![("demo", r#"{"s": "abc\n</para"#)],
        ),
        // Another type is not sent before it is whole.
        ("<parameter=i>\n12", vec![("demo", "{")]),
        (
            "<parameter=s>\na\n</parameter>\n<parameter=i>\n12\n</function>",
            vec![("demo", r#"{"s": "a""#)],
        ),
        (
            "<parameter=s>\na\n</parameter>\n",
            vec![("demo", r#"{"s": "a""#)],
        ),
        (
            "<parameter=s>\na\n</parameter>\n</func",
            vec![("demo", r#"{"s": "a""#)],
        ),
        (
            "<parameter=s>\na\n</parameter>\n<param",
            vec![("demo", r#"{"s": "a""#)],
        ),
        (
            "<parameter=s>\na\n</parameter>\n<parameter=i",
            vec![("demo", r#"{"s": "a""#)],
        ),
        // A tag that ends the call in a value without `</parameter>`.
        (
            "<parameter=s>\nabc\n</function>",
            vec![("demo", r#"{"s": "abc"#)],
        ),
    ];
    for (tail, want) in cases {
        let text = if tail.starts_with("<tool_call>") {
            tail.to_string()
        } else {
            format!("{head}{tail}")
        };
        let out = go(false, &text);
        assert_eq!(calls(&out), want, "{text:?}");
        assert_eq!(out.cut.len(), want.len(), "{text:?}");
    }
    // A token that ends the call between parameters makes it whole, one in a value does not.
    let whole = "<tool_call>\n<function=demo>\n<parameter=s>\na\n</parameter>\n";
    let out = go(false, &format!("{whole}</tool_call>"));
    assert_eq!(
        (calls(&out), out.cut.clone()),
        (vec![("demo", r#"{"s": "a"}"#)], vec![])
    );
    let out = go(
        false,
        "<tool_call>\n<function=demo>\n<parameter=s>\na</tool_call>",
    );
    // In a value the token is text, so the call goes on to the end of the answer.
    assert_eq!(
        (calls(&out), out.cut.clone()),
        (vec![("demo", r#"{"s": "a</tool_call>"#)], vec![0])
    );
    let out = go(
        false,
        "<tool_call>\n<function=demo>\n<parameter=i>\n1</tool_call>",
    );
    assert_eq!(
        (calls(&out), out.cut.clone()),
        (vec![("demo", "{")], vec![0])
    );
    // A key that no `>` ends is cut by `</function>` and by `<function=`.
    let out = go(
        false,
        "<tool_call>\n<function=demo>\n<parameter=s>\n1\n</parameter>\n<parameter=ke</function>\n\
         <function=tra_ton_kho>\n</function>",
    );
    assert_eq!(
        (calls(&out), out.cut.clone()),
        (
            vec![("demo", r#"{"s": "1""#), ("tra_ton_kho", "{}")],
            vec![0]
        )
    );
    let out = go(
        false,
        "<tool_call>\n<function=demo>\n<parameter=ke<function=tra_ton_kho>\n</function>",
    );
    assert_eq!(
        (calls(&out), out.cut.clone()),
        (vec![("demo", "{"), ("tra_ton_kho", "{}")], vec![0])
    );
    // Control tokens in a value are its text: the call is whole and the value is complete.
    let answer = "<tool_call>\n<function=demo>\n<parameter=s>\nToken [</tool_call>] đóng và [<tool_call>] mở.\nDòng 2\n</parameter>\n</function>\n</tool_call>";
    let out = go(false, answer);
    assert_eq!(
        (calls(&out), out.cut.clone()),
        (
            vec![(
                "demo",
                r#"{"s": "Token [</tool_call>] đóng và [<tool_call>] mở.\nDòng 2"}"#
            )],
            vec![]
        )
    );
    // A call that lacks `</parameter>` and `</function>`, and a good one after it.
    let answer = "<tool_call>\n<function=demo>\n<parameter=s>\nabc\n</tool_call>\n<tool_call>\n<function=tra_ton_kho>\n<parameter=ma_hang>\nX\n</parameter>\n</function>\n</tool_call>";
    let out = go(false, answer);
    assert_eq!(out.cut, [0]);
    assert_eq!(
        out.calls[1],
        ("tra_ton_kho".into(), r#"{"ma_hang": "X"}"#.into())
    );
    assert!(out.calls[0].1.starts_with(r#"{"s": "abc"#));
    // The limit of tokens in the reasoning, or in the answer.
    assert_eq!(go(true, "still thinking").reasoning, "still thinking");
    assert_eq!(go(false, "Hà N").content, "Hà N");
}

#[test]
fn every_unfinished_call_is_known_also_without_a_name() {
    let one = call("demo", &[("s", "a")]);
    let cut = |text: &str| {
        let mut parser = make(false, &tools());
        pieces(text).into_iter().for_each(|piece| {
            parser.push(piece);
        });
        let before = parser.cut();
        parser.finish();
        (before, parser.cut())
    };
    for (text, want) in [
        ("Hi", (None, None)),
        (&one, (None, None)),
        ("<tool_call>\n<function=demo>\n</function>", (None, None)),
        ("<tool_call>\n<function=demo>\n</tool_call>", (None, None)),
        (
            &format!("The tag <tool_call> is next.\n{one}"),
            (None, None),
        ),
        // The answer ends in it.
        ("<tool_call>", (None, Some(0))),
        ("<tool_call>\n<function=de", (None, Some(0))),
        ("<tool_call>\n<function=demo>", (None, Some(0))),
        (
            "<tool_call>\n<function=demo>\n<parameter=s",
            (None, Some(0)),
        ),
        (
            "<tool_call>\n<function=demo>\n<parameter=s>\na",
            (None, Some(0)),
        ),
        (
            &format!("{one}\n<tool_call>\n<function=de"),
            (None, Some(1)),
        ),
        // The answer goes on after it.
        (
            "<tool_call>\n{\"name\": \"demo\"}\n</tool_call>",
            (Some(0), Some(0)),
        ),
        (
            "<tool_call>\n<function=>\n</function>\n</tool_call>",
            (Some(0), Some(0)),
        ),
        (
            "<tool_call>\n<function=demo>\n<parameter=s>\na\n</function>\n</tool_call>Hi",
            (Some(0), Some(0)),
        ),
        (
            &format!("{one}<tool_call>\n<function=demo>\n<parameter=s>\na</function>{one}"),
            (Some(1), Some(1)),
        ),
    ] {
        assert_eq!(cut(text), want, "{text:?}");
    }
}

#[test]
fn a_stop_string_cuts_a_call_like_the_end_of_the_answer() {
    // The engine drops the text from the stop string on and ends the answer.
    let out = go(false, "<tool_call>\n<function=demo>\n<parameter=s>\nabc");
    assert_eq!(calls(&out), [("demo", r#"{"s": "abc"#)]);
    assert_eq!(out.cut, [0]);
}

#[test]
fn a_call_cut_at_any_place_is_never_whole_unless_it_is_all_there() {
    // `rm -rf /tmp/x` must never come out as `rm -rf /`.
    let tools = tools();
    for params in [
        vec![("s", "rm -rf /tmp/x")],
        vec![("s", "rm -rf /tmp/x"), ("i", "30")],
        vec![("i", "30"), ("s", "rm -rf /tmp/x"), ("b", "true")],
    ] {
        let answer = call("demo", &params);
        let whole = go(false, &answer);
        assert_eq!(whole.cut, Vec::<usize>::new());
        // The items are characters and control tokens, and the answer is cut after each one.
        let items: Vec<Result<char, u32>> = pieces(&answer)
            .iter()
            .flat_map(|p| match p {
                Piece::Text(t) => t.chars().map(Ok).collect(),
                Piece::Special(id) => vec![Err(*id)],
            })
            .collect();
        for keep in 0..items.len() {
            let mut kept = Vec::new();
            for item in &items[..keep] {
                match (item, kept.last_mut()) {
                    (Ok(c), Some(Piece::Text(t))) => t.push(*c),
                    (Ok(c), _) => kept.push(Piece::Text(c.to_string())),
                    (Err(id), _) => kept.push(Piece::Special(*id)),
                }
            }
            let out = summary(&run(make(false, &tools), kept));
            for (i, (_, args)) in out.calls.iter().enumerate() {
                if !out.cut.contains(&i) {
                    assert_eq!(args, &whole.calls[0].1, "cut after {keep} of {answer:?}");
                }
            }
        }
    }
}

#[test]
fn the_first_closing_tag_ends_a_value() {
    // vLLM ends a value at the first `</parameter>`; what follows is outside any parameter.
    let body = "<parameter=s>\nvor</parameter>nach\n</parameter>\n<parameter=d>\nx\n</parameter>\n";
    let out = go(
        false,
        &format!("<tool_call>\n<function=demo>\n{body}</function>"),
    );
    assert_eq!(calls(&out), [("demo", r#"{"s": "vor", "d": "x"}"#)]);
    // `</function>` ends the call in the middle of a value.
    let out = go(
        false,
        "<tool_call>\n<function=demo>\n<parameter=s>\na</function>b\n</parameter>\n</function>\n</tool_call>",
    );
    // The call is left as it was: no quote, no brace, no end.
    assert_eq!(
        (calls(&out), out.cut.clone()),
        (vec![("demo", r#"{"s": "a"#)], vec![0])
    );
    // `<parameter=` ends a value, and closes it.
    let out = go(
        false,
        "<tool_call>\n<function=demo>\n<parameter=s>\na<parameter=d>\nx\n</parameter>\n</function>",
    );
    assert_eq!(calls(&out), [("demo", r#"{"s": "a", "d": "x"}"#)]);
    // `<function=` starts the next call.
    let out = go(
        false,
        "<tool_call>\n<function=demo>\n<parameter=s>\na<function=tra_ton_kho>\n</function>",
    );
    assert_eq!(
        calls(&out),
        [("demo", r#"{"s": "a"#), ("tra_ton_kho", "{}")]
    );
    assert_eq!(out.cut, [0]);
    // The first of a repeated key stays.
    let out = go(false, &call("demo", &[("s", "1"), ("s", "2"), ("d", "3")]));
    assert_eq!(calls(&out), [("demo", r#"{"s": "1", "d": "3"}"#)]);
}

#[test]
fn newlines_in_values() {
    let one = |value: &str| {
        let text = format!(
            "<tool_call>\n<function=demo>\n<parameter=s>{value}</parameter>\n</function>\n</tool_call>"
        );
        go(false, &text).calls.remove(0).1
    };
    // One newline at each end is the template. Others and the ones inside are the value.
    assert_eq!(
        one("\nline 1\nline 2\n\nline 4  \n"),
        r#"{"s": "line 1\nline 2\n\nline 4  "}"#
    );
    assert_eq!(one("\n\nx\n\n"), r#"{"s": "\nx\n"}"#);
    assert_eq!(one("x"), r#"{"s": "x"}"#);
    assert_eq!(one(""), r#"{"s": ""}"#);
    assert_eq!(one("\n"), r#"{"s": ""}"#);
    assert_eq!(one("\n\n"), r#"{"s": ""}"#);
    assert_eq!(one("\n\n\n"), r#"{"s": "\n"}"#);
    assert_eq!(one("\n a \n"), r#"{"s": " a "}"#);
    assert_eq!(one("\n\"q\" \\ \t\u{1}\n"), r#"{"s": "\"q\" \\ \t\u0001"}"#);
}

#[test]
fn an_unknown_function_keeps_its_arguments_as_text() {
    let out = go(false, &call("bay_gio", &[("n", "5"), ("t", "true")]));
    assert_eq!(calls(&out), [("bay_gio", r#"{"n": "5", "t": "true"}"#)]);
    // A known function, a key its schema does not know.
    let out = go(false, &call("demo", &[("zzz", "5")]));
    assert_eq!(calls(&out), [("demo", r#"{"zzz": "5"}"#)]);
    // A name has its blanks cut, and a call without name is dropped.
    let out = go(
        false,
        "<tool_call>\n<function= demo >\n</function>\n<function=>\n</function>",
    );
    assert_eq!(calls(&out), [("demo", "{}")]);
    // No tools in the request: the calls are still read, and every value is text.
    let out = go_with(false, &[], &format!("Hi{}", call("demo", &[("i", "1")])));
    assert_eq!(
        (out.content.as_str(), calls(&out)),
        ("Hi", vec![("demo", r#"{"i": "1"}"#)])
    );
    // A name that no `>` ends makes a call without arguments (vLLM does so), but not at the
    // end of the answer.
    let ends = [
        "<tool_call>\n<function=demo</function>\n</tool_call>",
        "<tool_call>\n<function=demo<function=tra_ton_kho>\n</function>",
        "<tool_call>\n<function=demo<tool_call>\n<function=tra_ton_kho>\n</function>",
        "<tool_call>\n<function=demo</tool_call>\n<tool_call>\n<function=tra_ton_kho>\n</function>",
    ];
    for text in ends {
        let out = go(false, text);
        let want = if text.contains("kho") {
            vec![("demo", "{}"), ("tra_ton_kho", "{}")]
        } else {
            vec![("demo", "{}")]
        };
        assert_eq!(calls(&out), want, "{text:?}");
    }
    // Tools in the shape of Anthropic or without the `function` level.
    let bare = [json!({"name": "x", "input_schema": {"properties": {"i": {"type": "integer"}}}})];
    let out = go_with(false, &bare, &call("x", &[("i", "5")]));
    assert_eq!(calls(&out), [("x", r#"{"i": 5}"#)]);
}

#[test]
fn values_take_the_type_of_their_schema() {
    let table = [
        ("s", "007", r#""007""#),
        ("s", "null", r#""null""#),
        ("s", "a \"q\"\nb\\", r#""a \"q\"\nb\\""#),
        ("i", "42", "42"),
        ("i", " +007 ", "7"),
        ("i", "-0", "0"),
        (
            "i",
            "123456789012345678901234567890",
            "123456789012345678901234567890",
        ),
        // Not an integer: any JSON that reads, else the text.
        ("i", "4.5", "4.5"),
        ("i", "abc", r#""abc""#),
        ("n", "3", "3"),
        ("n", "2.50", "2.5"),
        ("n", "1e3", "1000"),
        ("n", "-0.0", "0"),
        ("n", "1e-5", "1e-05"),
        ("n", "1.5e-300", "1.5e-300"),
        // A float without fraction is an integer, however big.
        ("n", "1e22", "10000000000000000000000"),
        ("n", "nan", r#""nan""#),
        ("n", "1e400", r#""1e400""#),
        ("b", "True", "true"),
        ("b", " 0 ", "false"),
        ("b", "1", "true"),
        ("b", "yes", r#""yes""#),
        (
            "o",
            r#"{"b":1,"a":[1,2.5,null,true],"c":{"é":"é"}}"#,
            r#"{"b": 1, "a": [1, 2.5, null, true], "c": {"é": "é"}}"#,
        ),
        ("o", r#"{"x": 1.0, "x": 2}"#, r#"{"x": 2}"#),
        // JSON that does not read stays text.
        ("o", "{not json", r#""{not json""#),
        ("o", r#"{"a": 1,}"#, r#""{\"a\": 1,}""#),
        ("o", "5", "5"),
        ("a", "[1,2]", "[1, 2]"),
        ("a", "[1e2, \"x\"]", r#"[100.0, "x"]"#),
        ("a", "[1,2", r#""[1,2""#),
        ("a", "[1e999]", r#""[1e999]""#),
        ("z", "null", "null"),
        ("z", "NULL", "null"),
        ("z", "nil", r#""nil""#),
        ("u", "null", "null"),
        ("u", "5", "5"),
        ("u", "x", r#""x""#),
        ("l", "7", "7"),
        ("l", "Null", "null"),
        // Values of `enum` give the types.
        ("e", "2", "2"),
        // No type at all, and a list that has `string`: integer comes before string.
        ("d", "5", r#""5""#),
        ("m", "5", "5"),
        ("m", "five", r#""five""#),
    ];
    for (key, raw, want) in table {
        let out = go(false, &call("demo", &[(key, raw)]));
        assert_eq!(
            calls(&out),
            [("demo", format!(r#"{{"{key}": {want}}}"#).as_str())],
            "{key} = {raw:?}"
        );
    }
    // Together, in the order of the call.
    let out = go(
        false,
        &call(
            "demo",
            &[("i", "1"), ("s", "é"), ("b", "false"), ("o", "{}")],
        ),
    );
    assert_eq!(
        calls(&out),
        [("demo", r#"{"i": 1, "s": "é", "b": false, "o": {}}"#)]
    );
}

#[test]
fn object_keys_keep_the_order_of_the_model() {
    // Needs `preserve_order` of `serde_json`, which this build gets from `rllm-text`.
    let out = go(
        false,
        &call(
            "demo",
            &[("o", r#"{"z":1,"a":{"y":2,"b":3},"m":[{"q":0,"c":1}]}"#)],
        ),
    );
    assert_eq!(
        calls(&out),
        [(
            "demo",
            r#"{"o": {"z": 1, "a": {"y": 2, "b": 3}, "m": [{"q": 0, "c": 1}]}}"#
        )]
    );
}

#[test]
fn reasoning_and_the_answer_without_calls() {
    let out = go(true, "<think>Hmm.</think>Hà Nội<|im_end|>");
    assert_eq!(
        (out.reasoning.as_str(), out.content.as_str()),
        ("Hmm.", "Hà Nội")
    );
    // The reasoning keeps all its blanks.
    assert_eq!(go(true, " a \n</think>b").reasoning, " a \n");
    // Without thinking the answer starts as an answer, and a stray end of reasoning is dropped.
    let out = go(false, "Hà Nội</think> nữa<think>");
    assert_eq!(
        (out.reasoning.as_str(), out.content.as_str()),
        ("", "Hà Nội nữa<think>")
    );
    // Other control tokens are dropped wherever they are.
    let parts = run(
        make(true, &tools()),
        vec![
            text("a"),
            Piece::Special(99),
            Piece::Special(END_THINK),
            Piece::Special(99),
            text("b"),
        ],
    );
    assert_eq!(
        parts,
        [Part::Reasoning("a".into()), Part::Content("b".into())]
    );
}

#[test]
fn a_dropped_control_token_cuts_a_tag_and_an_empty_piece_is_nothing() {
    // vLLM flushes its lexer before each control token, so the half tag is text there too, but
    // then it gives broken JSON for this case. Here the value is whole.
    let parts = run(
        make(false, &tools()),
        vec![
            Piece::Special(CALL),
            text("<function=demo>\n<parameter=s>\nab</paramete"),
            Piece::Special(OTHER),
            text("r>\n</parameter>\n</function>"),
        ],
    );
    let out = summary(&parts);
    assert_eq!(calls(&out), [("demo", r#"{"s": "ab</parameter>"}"#)]);
    // Empty text gives no part, in any state.
    let mut p = make(true, &tools());
    for piece in [
        text(""),
        text("a"),
        Piece::Special(END_THINK),
        text(""),
        text("b"),
        text(""),
        Piece::Special(CALL),
        text(""),
        text("<function=demo>"),
        text(""),
        text("<parameter=s>"),
        text(""),
    ] {
        let empty = piece == text("");
        let parts = p.push(piece);
        assert!(!empty || parts.is_empty(), "{parts:?}");
    }
}

#[test]
fn blank_content_waits_for_text_or_is_dropped_before_a_call() {
    let blank_call = format!("\n\n{}", call("demo", &[]));
    assert_eq!(go(false, &blank_call).content, "");
    // Blanks that lead text stay.
    assert_eq!(go(false, "\n\nHello").content, "\n\nHello");
    // Blanks only, and no call: they come out at the end.
    assert_eq!(go(false, "  ").content, "  ");
    // After a call, blanks before the first text go.
    assert_eq!(
        go(false, &format!("{}\nDone ", call("demo", &[]))).content,
        "Done "
    );
    assert_eq!(
        go(false, &format!("Text{}\n", call("demo", &[]))).content,
        "Text\n"
    );
    let mut p = make(false, &tools());
    assert_eq!(p.push(text("\n")), []);
    assert_eq!(p.push(text(" ")), []);
    assert_eq!(p.push(text("x")), [Part::Content("\n x".into())]);
}

#[test]
fn held_words_are_content_before_a_call_and_reasoning_before_the_end_of_them() {
    let demo = call("demo", &[]);
    // The text, its reasoning, its content and its calls.
    for (thinking, given, reasoning, content, calls) in [
        (
            true,
            "Hm.</think>\n\nIt is 5.\n</think>{}",
            "Hm.\n\nIt is 5.",
            "{}",
            0,
        ),
        (false, "It is 5.</think>{}", "It is 5.", "{}", 0),
        // No words, or the start of the JSON that comes again.
        (true, "Hm.</think>\n\n</think>{}", "Hm.", "{}", 0),
        (true, "Hm.</think>\n\n{\"</think>{}", "Hm.", "{}", 0),
        (false, "```</think>[1]", "", "[1]", 0),
        (
            true,
            &format!("Hm.</think>\n\nI look.\n\n{demo}"),
            "Hm.",
            "\n\nI look.\n\n",
            1,
        ),
        (
            true,
            &format!("Hm.</think>\n\n{demo}\n{demo}"),
            "Hm.",
            "",
            2,
        ),
        // It ends before either.
        (true, "Hm.</think>\n\nI lo", "Hm.", "\n\nI lo", 0),
        (true, "Hm.", "Hm.", "", 0),
    ] {
        for size in 1..=5 {
            let mut parser = make(thinking, &tools());
            parser.hold(0);
            let out = summary(&merge(run(parser, cut(&pieces(given), size))));
            assert_eq!(
                (out.reasoning.as_str(), out.content.as_str()),
                (reasoning, content),
                "{given:?} by {size}"
            );
            assert_eq!(out.calls.len(), calls, "{given:?} by {size}");
        }
        // The same with a note before the JSON, also where it is cut off.
        let note = "\n\nJSON của câu trả lời:\n{}\n\n";
        let given = given.replace("</think>{", &format!("</think>{note}{{"));
        let given = given.replace("</think>[", &format!("</think>{note}["));
        for size in 1..=5 {
            let mut parser = make(thinking, &tools());
            parser.hold(note.len());
            let out = summary(&merge(run(parser, cut(&pieces(&given), size))));
            assert_eq!(
                (out.reasoning.as_str(), out.content.as_str()),
                (reasoning, content),
                "{given:?} by {size}"
            );
        }
    }
    // Nothing of them comes out before it is clear what they are, and all else does at once.
    let mut p = make(true, &tools());
    p.hold(0);
    assert_eq!(p.push(text("a")), [Part::Reasoning("a".into())]);
    for piece in [Piece::Special(END_THINK), text("b"), text(" c")] {
        assert_eq!(p.push(piece), []);
    }
    assert_eq!(
        p.push(Piece::Special(END_THINK)),
        [Part::Reasoning("b c".into())]
    );
    assert_eq!(p.push(text("{")), [Part::Content("{".into())]);
}

#[test]
fn nothing_is_held_longer_than_a_tag_needs() {
    let mut p = make(true, &tools());
    // Text that looks like tags is not looked at in reasoning and content.
    assert_eq!(
        p.push(text("a </think><")),
        [Part::Reasoning("a </think><".into())]
    );
    assert_eq!(p.push(Piece::Special(END_THINK)), []);
    assert_eq!(
        p.push(text("b <tool_call> <")),
        [Part::Content("b <tool_call> <".into())]
    );
    assert_eq!(p.push(Piece::Special(CALL)), []);
    // In a call, only the name and the start of a tag wait.
    assert_eq!(p.push(text("\n<function=demo")), []);
    let start = Part::ToolStart {
        index: 0,
        name: "demo".into(),
    };
    let args = |text: &str| Part::ToolArgs {
        index: 0,
        text: text.into(),
    };
    assert_eq!(
        p.push(text(">\n<parameter=s>\nhel")),
        [start, args(r#"{"s": "hel"#)]
    );
    // The last newline waits: it may be the one before `</parameter>`.
    assert_eq!(p.push(text("lo\n")), [args("lo")]);
    assert_eq!(p.push(text("wor</par")), [args("\\nwor")]);
    assert_eq!(p.push(text("t")), [args("</part")]);
    assert_eq!(p.push(text("\n</parameter>")), [args("\"")]);
    assert_eq!(p.push(text("\n<parameter=i>\n1")), []);
    assert_eq!(p.push(text("2\n</param")), []);
    assert_eq!(
        p.push(text("eter>\n</function>")),
        [args(r#", "i": 12}"#), Part::ToolEnd { index: 0 }]
    );
    assert_eq!(p.push(Piece::Special(END_CALL)), []);
    assert_eq!(p.finish(), []);
}

/// Texts that cover the grammar, with the reasoning on or off.
fn fixtures() -> Vec<(bool, String)> {
    let mut texts: Vec<(bool, String)> = vec![
        (true, format!("Hmm, a Hà Nội.</think>Xin chào {}<|im_end|>", call("tra_ton_kho", &[("ma_hang", "ABC-200"), ("kho", "HN")]))),
        (true, format!("a<think>b<tool_call>c</think>d\n\n{}\n{}", call("demo", &[("s", "ệ🙂\n\n\"x\" <b>")]), call("demo", &[("i", "1"), ("d", "2")]))),
        (false, "<tool_call>\n<function=demo>\n<parameter=s>\nvor</parameter>nach</parameter>\n<parameter=d>\nx<parameter=s>\ny\n</parameter>\n</function>\n<function=tra_ton_kho>\n</function>\n</tool_call>tail".into()),
        (false, "\n \nText <function=demo> </function></tool_call> <think>\n\n".into()),
        (false, "<tool_call>\n<function=demo>\n<parameter=s>\nab</function>cd</parameter></function><function=demo>\n<tool_call><function=x>".into()),
        (false, "<tool_call>\n<function=demo>\n<parameter=s>\nab\n</para".into()),
        (false, "<tool_call>\n<function=demo>\n<parameter=i>\n12\n</param".into()),
        (false, "<tool_call>\n<function=dem".into()),
        (false, "<tool_call><function=demo><parameter=s>\n\n\n</parameter><parameter=s>\nz</parameter>".into()),
        (true, "x<tool_call></tool_call><tool_call>\n</tool_call>\n\n<tool_call>\n<function=demo></function>".into()),
    ];
    let typed = [
        ("s", "x\ny"),
        ("i", "42"),
        ("n", "1e-5"),
        ("b", "true"),
        ("o", r#"{"a":[1,{"é":null}]}"#),
        ("a", "[1,"),
        ("z", "null"),
        ("u", "x"),
        ("m", "5"),
    ];
    texts.extend(typed.map(|(key, value)| (false, call("demo", &[(key, value)]))));
    texts
}

/// The pieces cut into parts of `size` characters.
fn cut(pieces: &[Piece], size: usize) -> Vec<Piece> {
    let mut out = Vec::new();
    for piece in pieces {
        match piece {
            Piece::Text(t) => {
                let chars: Vec<char> = t.chars().collect();
                out.extend(chars.chunks(size).map(|c| Piece::Text(c.iter().collect())));
            }
            special => out.push(special.clone()),
        }
    }
    out
}

#[test]
fn any_cut_of_the_input_gives_the_same_parts() {
    let tools = tools();
    for (thinking, answer) in fixtures() {
        let whole = pieces(&answer);
        let want = run(make(thinking, &tools), whole.clone());
        let longest = answer.chars().count();
        for size in 1..=longest {
            let got = run(make(thinking, &tools), cut(&whole, size));
            assert_eq!(got, want, "{answer:?} cut by {size}");
        }
    }
}

/// The real tokenizer, from the folder that `RLLM_TOKENIZER` names. None without.
fn tokenizer() -> Option<Tokenizer> {
    let found = std::env::var_os("RLLM_TOKENIZER");
    if found.is_none() {
        eprintln!("skipped: RLLM_TOKENIZER is not set, tests with the real tokenizer");
    }
    found.map(|dir| Tokenizer::load(Path::new(&dir)).unwrap())
}

/// Token IDs as the engine hands them over: `size` tokens at a time, text without half
/// characters, control tokens apart.
fn by_tokens(tokenizer: &Tokenizer, ids: &[u32], size: usize, stop: &[&str]) -> Vec<Piece> {
    let kept: Vec<u32> = [
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<|im_end|>",
    ]
    .iter()
    .map(|name| tokenizer.special(name).unwrap())
    .collect();
    let mut stream = TextStream::new(stop.iter().map(|s| s.to_string()).collect()).unwrap();
    let mut out = Vec::new();
    for slice in ids.chunks(size) {
        let mut text = String::new();
        for &id in slice {
            if kept.contains(&id) {
                if !text.is_empty() {
                    out.push(Piece::Text(std::mem::take(&mut text)));
                }
                out.push(Piece::Special(id));
            } else {
                text += &stream.push(tokenizer, id).unwrap();
            }
        }
        if !text.is_empty() {
            out.push(Piece::Text(text));
        }
        if stream.stopped() {
            break;
        }
    }
    let rest = stream.finish();
    if !rest.is_empty() {
        out.push(Piece::Text(rest));
    }
    out
}

#[test]
fn the_real_tokenizer_gives_the_same_parts_for_every_slice() {
    let Some(tokenizer) = tokenizer() else { return };
    // The numbers that the parser reads from the tokenizer.
    for (name, id) in [
        ("<think>", 248068),
        ("</think>", 248069),
        ("<tool_call>", 248058),
        ("</tool_call>", 248059),
        ("<|im_end|>", 248046),
    ] {
        assert_eq!(tokenizer.special(name), Some(id), "{name}");
    }
    let tools = tools();
    let parser = |thinking| parser(&tokenizer, thinking, &tools).unwrap();
    for (thinking, answer) in fixtures() {
        let encoded = tokenizer.encode(&answer, true).unwrap();
        // The same as the text cut by characters, whose control tokens have made-up IDs.
        let want = run(make(thinking, &tools), pieces(&answer));
        for size in 1..=4 {
            let got = run_dyn(parser(thinking), by_tokens(&tokenizer, &encoded, size, &[]));
            assert_eq!(got, want, "{answer:?} in slices of {size}");
        }
    }
}

fn run_dyn(parser: Box<dyn ModelParser>, pieces: Vec<Piece>) -> Vec<Part> {
    struct Boxed(Box<dyn ModelParser>);
    impl ModelParser for Boxed {
        fn push(&mut self, piece: Piece) -> Vec<Part> {
            self.0.push(piece)
        }
        fn hold(&mut self, note: usize) {
            self.0.hold(note)
        }
        fn note_sources(&mut self) {
            self.0.note_sources()
        }
        fn sources(&mut self) -> Sources {
            self.0.sources()
        }
        fn finish(&mut self) -> Vec<Part> {
            self.0.finish()
        }
        fn cut(&self) -> Option<usize> {
            self.0.cut()
        }
    }
    run(Boxed(parser), pieces)
}

#[test]
fn a_stop_string_in_a_call_ends_it_with_the_real_tokenizer() {
    let Some(tokenizer) = tokenizer() else { return };
    let tools = tools();
    let answer = format!("Xin {}", call("demo", &[("s", "abc STOP def"), ("i", "1")]));
    let encoded = tokenizer.encode(&answer, true).unwrap();
    for size in 1..=4 {
        let pieces = by_tokens(&tokenizer, &encoded, size, &["STOP"]);
        let p = parser(&tokenizer, false, &tools).unwrap();
        let out = summary(&run_dyn(p, pieces));
        assert_eq!(out.content, "Xin ", "size {size}");
        assert_eq!(calls(&out), [("demo", r#"{"s": "abc "#)], "size {size}");
        assert_eq!(out.cut, [0], "size {size}");
    }
}

#[test]
fn the_real_tokenizer_has_a_parser() {
    let Some(tokenizer) = tokenizer() else { return };
    assert!(parser(&tokenizer, true, &[]).is_ok());
}

/// The parser is the checkpoint's, not the served name's: a tokenizer without the control tokens
/// is the one thing that refuses, and it says which token is missing.
#[test]
fn a_tokenizer_without_the_control_tokens_has_no_parser() {
    use base64::{Engine, prelude::BASE64_STANDARD};
    let dir = std::env::temp_dir().join(format!("rllm-parser-bare-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let bytes: String = (0..=255u8)
        .map(|b| format!("{} {b}\n", BASE64_STANDARD.encode([b])))
        .collect();
    std::fs::write(dir.join("tiktoken.model"), bytes).unwrap();
    std::fs::write(
        dir.join("tokenizer_config.json"),
        r#"{"added_tokens_decoder": {}}"#,
    )
    .unwrap();
    let bare = Tokenizer::load(&dir).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(
        parser(&bare, true, &[]).err(),
        Some(ParserError::MissingToken("<think>"))
    );
}
