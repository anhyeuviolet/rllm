//! Grammars against a naive check of every token of the real tokenizer, against documents that
//! fit, and against a check of the schema that shares nothing with them.
use super::*;
use crate::{
    mask::TokenMask,
    sampler::Random,
    tokenizer::{Tokenizer, tests::tiny},
};
use serde_json::{Value, json};
use std::{
    path::Path,
    sync::{Arc, OnceLock},
    time::Instant,
};

#[path = "check.rs"]
mod check;

/// The real tokenizer, from the folder that `RLLM_TOKENIZER` names. Without, a small one, which
/// says nothing about tokens of many bytes.
fn tokenizer() -> &'static Tokenizer {
    static REAL: OnceLock<Tokenizer> = OnceLock::new();
    REAL.get_or_init(|| match std::env::var_os("RLLM_TOKENIZER") {
        Some(dir) => Tokenizer::load(Path::new(&dir)).unwrap(),
        None => {
            eprintln!("RLLM_TOKENIZER is not set: tested with 262 tokens only");
            tiny()
        }
    })
}

/// Whether it is the real one.
fn real() -> bool {
    tokenizer().ordinary().count() > 1000
}

fn end() -> u32 {
    tokenizer().special("<|im_end|>").unwrap()
}
fn matcher(grammar: Grammar) -> Matcher {
    let ends = vec![end()].into();
    Matcher::new(Arc::new(grammar), tokenizer().vocabulary().clone(), ends)
}

fn schemas() -> Vec<(&'static str, Value)> {
    vec![
        ("any object", json!({"type": "object"})),
        (
            "flat",
            json!({"type": "object", "properties": {"name": {"type": "string"},
                "age": {"type": "integer", "minimum": 0, "maximum": 150},
                "score": {"type": "number"}, "ok": {"type": "boolean"}, "none": {"type": "null"}},
                "required": ["name", "ok"], "additionalProperties": false}),
        ),
        (
            "all optional",
            json!({"type": "object", "properties": {"a": {"type": "integer"}, "ab": {"type": "string"},
                "abc": {"type": "boolean"}, "ệ \"x\"": {"type": "number"}}}),
        ),
        (
            "others",
            json!({"type": "object", "properties": {"id": {"type": "integer"}, "i\"d": {"const": 1}},
                "required": ["id"], "additionalProperties": {"type": "string", "maxLength": 3}}),
        ),
        (
            "map",
            json!({"type": "object", "propertyNames": {"type": "string"},
                "additionalProperties": {"type": "array", "items": {"type": "integer"}}}),
        ),
        (
            "arrays",
            json!({"type": "array", "minItems": 2, "maxItems": 4,
                "items": {"type": "array", "items": {"enum": ["đỏ", "xanh", 1, 2.5, null, {"a": [1]}]},
                    "minItems": 1}}),
        ),
        (
            "tuple",
            json!({"type": "array", "prefixItems": [{"type": "string"}, {"type": "integer"},
                {"type": "boolean"}], "minItems": 1, "items": false}),
        ),
        (
            "lengths",
            json!({"type": "object", "properties": {"s": {"type": "string", "minLength": 3, "maxLength": 12},
                "t": {"type": "string", "minLength": 5}, "u": {"type": "string", "maxLength": 200}},
                "required": ["s", "t", "u"]}),
        ),
        (
            "patterns",
            json!({"type": "object", "properties": {"code": {"type": "string", "pattern": "^[A-Z]{3}-\\d{2,4}$"},
                "has": {"type": "string", "pattern": "^[a-z\"]{2,5}$"}, "day": {"type": "string", "format": "date"},
                "free": {"type": "string", "pattern": "[^a]b$", "minLength": 4, "maxLength": 9}},
                "required": ["code", "has", "day", "free"]}),
        ),
        (
            "numbers",
            json!({"type": "array", "minItems": 3, "items": {"anyOf": [
                {"type": "number", "minimum": 0, "maximum": 1}, {"type": "integer", "exclusiveMinimum": 9},
                {"type": "number", "exclusiveMaximum": -2.5}]}}),
        ),
        (
            "tree",
            json!({"$defs": {"node": {"type": "object", "properties": {"value": {"type": "integer"},
                "children": {"type": "array", "items": {"$ref": "#/$defs/node"}}},
                "required": ["value", "children"]}}, "$ref": "#/$defs/node"}),
        ),
        (
            "union",
            json!({"type": "object", "properties": {"shape": {"oneOf": [
                {"type": "object", "properties": {"kind": {"const": "circle"}, "r": {"type": "number"}},
                    "required": ["kind", "r"]},
                {"type": "object", "properties": {"kind": {"const": "square"}, "side": {"type": "number"}},
                    "required": ["kind", "side"]}]},
                "note": {"type": ["string", "null"], "maxLength": 20}},
                "required": ["shape", "note"]}),
        ),
        (
            "recursive root",
            json!({"type": "object", "properties": {"left": {"anyOf": [{"$ref": "#"}, {"type": "null"}]},
                "right": {"anyOf": [{"$ref": "#"}, {"type": "null"}]}}, "required": ["left", "right"],
                "additionalProperties": false}),
        ),
        ("a number", json!({"type": "number"})),
        ("a string", json!({"type": "string", "minLength": 1})),
    ]
}

fn matches(pattern: &str, text: &str) -> bool {
    fancy_regex::Regex::new(pattern)
        .unwrap()
        .is_match(text)
        .unwrap()
}
fn misfit(schema: &Value, text: &str) -> Option<String> {
    match serde_json::from_str(text) {
        Ok(value) => check::misfit(schema, schema, &value, &matches),
        Err(e) => Some(format!("no JSON: {e}")),
    }
}

/// Draws an answer at random from the masks, more and more often a token that closes something.
struct Walk {
    random: Random,
    ids: Vec<u32>,
    text: Vec<u8>,
    /// The work that each of its masks may take.
    work: usize,
}
impl Walk {
    fn new(seed: u64) -> Self {
        Self {
            random: Random::new(seed),
            ids: Vec::new(),
            text: Vec::new(),
            work: MAX_WORK,
        }
    }
    fn below(&mut self, n: usize) -> usize {
        (self.random.unit() * n as f64) as usize
    }
    fn draw(&mut self, mask: &TokenMask) -> u32 {
        let close = self.random.unit() < self.ids.len() as f64 / 60.;
        let text = String::from_utf8_lossy(&self.text).into_owned();
        assert!(!mask.is_empty(), "a dead end after {text:?}");
        // Whether it stands inside a string of JSON.
        let quotes = text.replace("\\\\", "").replace("\\\"", "");
        let inside = quotes.matches('"').count() % 2 == 1;
        let byte = |bytes: &[u8]| {
            let id = tokenizer()
                .encode(std::str::from_utf8(bytes).unwrap(), false)
                .unwrap()[0];
            mask.allows(id).then_some(id)
        };
        let mut closing = || {
            if mask.allows(end()) {
                return Some(end());
            }
            const LAST: &[u8] = b"\n</parameter>";
            let part = (1..LAST.len())
                .rev()
                .find(|&n| self.text.ends_with(&LAST[..n]));
            let next = part.map_or(&LAST[..1], |n| &LAST[n..=n]);
            // With one byte a token a value is as often an object as it is null, and a schema that
            // refers to itself twice would go on for thousands of tokens.
            let marks: &[&[u8]] = match (inside, real()) {
                (true, _) => &[b"\"", b"}", b"]"],
                (false, true) => &[b"}", b"]", b"\""],
                (false, false) => &[b"}", b"]", b"\"", b"n"],
            };
            byte(next).or_else(|| marks.iter().find_map(|b| byte(b)))
        };
        let id = close.then(&mut closing).flatten();
        let id = id.unwrap_or_else(|| {
            let nth = self.below(mask.count());
            mask.ids().nth(nth).unwrap()
        });
        self.ids.push(id);
        if (id as usize) < tokenizer().ordinary().count() {
            self.text
                .extend_from_slice(tokenizer().token_bytes(id).unwrap());
        }
        id
    }
    /// Until the answer ends.
    fn finish(&mut self, m: &mut Matcher) -> String {
        loop {
            assert!(
                self.ids.len() < 5000,
                "{}",
                String::from_utf8_lossy(&self.text)
            );
            let mask = m.mask(&mut self.work.clone());
            assert!(
                !mask.is_empty(),
                "a dead end: {}",
                String::from_utf8_lossy(&self.text)
            );
            let id = self.draw(&mask);
            let bytes = tokenizer().token_bytes(id).unwrap();
            m.push(id, bytes).unwrap();
            if id == end() {
                assert!(m.complete());
                return String::from_utf8(self.text.clone()).unwrap();
            }
        }
    }
}

#[test]
fn every_walk_ends_in_json_that_fits() {
    for (name, schema) in schemas() {
        let (mut cut, mut steps) = (0, 0);
        for seed in 0..60 {
            let mut m = matcher(Grammar::json_schema(&schema).unwrap());
            let mut walk = Walk::new(seed);
            let text = walk.finish(&mut m);
            assert_eq!(misfit(&schema, &text), None, "{name} {seed}: {text}");
            (cut, steps) = (cut + m.cut(), steps + walk.ids.len());
        }
        // Only a pattern that lets nearly every token pass takes more than one step may, and its
        // mask is whole a step later.
        match name {
            "patterns" => assert!(cut < steps as u64 / 20, "{cut} of {steps} masks"),
            _ => assert_eq!(cut, 0, "{name}"),
        }
    }
    println!("{} schemas, 60 walks each", schemas().len());
}

/// A mask that is found in several steps is the one that is found at once.
#[test]
fn a_mask_goes_on_where_it_stopped() {
    let schema = json!({"type": "string", "pattern": "foo.*bar"});
    let grammar = Arc::new(Grammar::json_schema(&schema).unwrap());
    let new = || {
        let vocabulary = tokenizer().vocabulary().clone();
        let mut m = Matcher::new(grammar.clone(), vocabulary, vec![end()].into());
        let id = tokenizer().encode("\"", false).unwrap()[0];
        m.push(id, b"\"").unwrap();
        m
    };
    let mut left = 100 * MAX_WORK;
    let whole = new().mask(&mut left);
    // Less than it takes, also with the few tokens of the small tokenizer.
    let part = (MAX_WORK / 2).min((100 * MAX_WORK - left) / 4);
    let mut m = new();
    let mut counts = Vec::new();
    // Until it is known to be whole. It may hold all of it before.
    loop {
        assert!(counts.len() < 100, "{counts:?}");
        let cut = m.cut();
        counts.push(m.mask(&mut part.clone()).count());
        if m.cut() == cut {
            break;
        }
    }
    assert!(counts.len() > 1 && counts.is_sorted(), "{counts:?}");
    assert!(*m.mask(&mut 0) == *whole);
    let cut = m.cut();
    m.mask(&mut 0);
    assert_eq!(m.cut(), cut, "it is kept");
}

/// Beside answers that take all the work of a step, one still gets to a right end.
#[test]
fn with_little_work_or_none_a_walk_still_ends_in_json_that_fits() {
    let mut cut = 0;
    for (name, schema) in schemas() {
        for (seed, work) in [0, 0, 1, 300, 5_000, 50_000].into_iter().enumerate() {
            let mut m = matcher(Grammar::json_schema(&schema).unwrap());
            let mut walk = Walk::new(seed as u64);
            walk.work = work;
            let text = walk.finish(&mut m);
            assert_eq!(misfit(&schema, &text), None, "{name} {work}: {text}");
            cut += m.cut();
        }
    }
    assert!(cut > 0);
}

/// What it takes off is what it took, and following a token counts too.
#[test]
fn a_mask_takes_its_work_off_what_there_is() {
    let schema = json!({"type": "string", "pattern": "^a.*b$"});
    let mut m = matcher(Grammar::json_schema(&schema).unwrap());
    let mut left = MAX_WORK;
    m.mask(&mut left);
    let first = MAX_WORK - left;
    assert!(first > 0);
    // Found already, so for nothing.
    left = MAX_WORK;
    m.mask(&mut left);
    assert_eq!(left, MAX_WORK);
    let id = tokenizer().encode("\"a", false).unwrap()[0];
    m.push(id, tokenizer().token_bytes(id).unwrap()).unwrap();
    let mut none = 0;
    assert!(!m.mask(&mut none).is_empty());
    assert_eq!((none, m.cut()), (0, 1));
}

#[test]
fn a_mask_holds_what_a_check_of_every_token_finds() {
    let tokens: Vec<&[u8]> = tokenizer().ordinary().collect();
    let mut compared = 0;
    let mut compare = |m: &mut Matcher, walk: &Walk, name: &str| {
        let (fast, slow) = (m.mask(&mut (100 * MAX_WORK)), m.slow_mask(&tokens));
        if *fast != slow {
            let differ = (0..fast.tokens() as u32).filter(|&id| fast.allows(id) != slow.allows(id));
            let differ: Vec<_> = differ
                .take(5)
                .map(|id| {
                    (
                        String::from_utf8_lossy(tokenizer().token_bytes(id).unwrap()),
                        fast.allows(id),
                    )
                })
                .collect();
            let text = String::from_utf8_lossy(&walk.text);
            panic!("{name} after {text:?}: {differ:?}");
        }
        compared += 1;
    };
    let mut both = |name: &str, seed: u64, m: &mut Matcher| {
        let mut walk = Walk::new(seed);
        for step in 0..40 {
            // Every place of the first answer, then some.
            if seed == 0 || step % 5 == seed as usize % 5 {
                compare(m, &walk, name);
            }
            let id = walk.draw(&m.mask(&mut MAX_WORK.clone()));
            m.push(id, tokenizer().token_bytes(id).unwrap()).unwrap();
            if id == end() {
                break;
            }
        }
    };
    for (name, schema) in schemas() {
        for seed in 0..4 {
            both(
                name,
                seed,
                &mut matcher(Grammar::json_schema(&schema).unwrap()),
            );
        }
    }
    let tools = tools();
    for seed in 0..8 {
        let (grammar, _) = calls(&tools, None, true).grammar(None).unwrap();
        both("calls", seed, &mut matcher(grammar));
    }
    println!("{compared} masks compared, {} tokens each", tokens.len());
}

fn tools() -> Vec<Value> {
    let tool = |name: &str, parameters: Value| json!({"type": "function", "function": {"name": name, "parameters": parameters}});
    vec![
        tool(
            "write_file",
            json!({"type": "object", "properties": {"path": {"type": "string"},
                "content": {"type": "string"}, "mode": {"type": "string", "enum": ["w", "a", "</p"]},
                "lines": {"type": "integer", "minimum": 1}}, "required": ["path", "content"]}),
        ),
        tool(
            "search",
            json!({"type": "object", "properties": {"query": {"anyOf": [{"type": "string"},
                {"type": "array", "items": {"type": "string"}}]},
                "limit": {"type": ["integer", "null"]}, "short": {"type": "string", "maxLength": 9},
                "where": {"$ref": "#/$defs/place"}}, "required": ["query", "where"],
                "$defs": {"place": {"type": "object", "properties": {"x": {"type": "number"}},
                    "required": ["x"]}}}),
        ),
        tool("now", json!({"type": "object", "properties": {}})),
        json!({"type": "function", "function": {"name": "nothing"}}),
        tool("free", json!({"type": "object"})),
    ]
}

fn calls<'a>(tools: &'a [Value], only: Option<&'a str>, many: bool) -> Calls<'a> {
    // Control tokens of the vocabulary, whatever it is.
    let first = tokenizer().ordinary().count() as u32;
    let special = |name: &str, other: u32| tokenizer().special(name).unwrap_or(first + other);
    Calls {
        tools,
        only,
        many,
        tokens: CallTokens {
            open: special("<tool_call>", 7),
            close: special("</tool_call>", 8),
        },
        beside: None,
    }
}

/// Whether the grammar takes `text`, token by token as the tokenizer cuts it, and may end there.
fn takes(grammar: Grammar, text: &str) -> Result<(), String> {
    let mut m = matcher(grammar);
    let ids = tokenizer().encode(text, true).unwrap();
    for (i, &id) in ids.iter().enumerate() {
        if !m.mask(&mut MAX_WORK.clone()).allows(id) {
            let before = tokenizer().decode(&ids[..i]).unwrap();
            let token = tokenizer().decode(&[id]).unwrap();
            assert!(m.push(id, tokenizer().token_bytes(id).unwrap()).is_err());
            return Err(format!("{token:?} after {before:?}"));
        }
        m.push(id, tokenizer().token_bytes(id).unwrap()).unwrap();
    }
    match m.mask(&mut MAX_WORK.clone()).allows(end()) {
        true => Ok(()),
        false => Err(format!("the end after {text:?}")),
    }
}

#[test]
fn what_fits_is_taken_however_it_is_written() {
    let person = json!({"type": "object", "properties": {"name": {"type": "string"}, "tags": {"type": "array",
        "items": {"type": "string"}}, "at": {"type": "object", "properties": {"x": {"type": "number"},
        "y": {"type": "number"}}, "required": ["x"]}}, "required": ["name"]});
    let good = [
        r#"{"name": "Nguyễn Văn A", "tags": ["a", "漢字", "🙂"], "at": {"x": -1.5e3, "y": 0}}"#,
        r#"{"name":"a","tags":[]}"#,
        r#"{ "name": "a \"b\" \\ \n \u00e9 \/ </parameter>" }"#,
        "{\n  \"name\": \"a\",\n  \"tags\": [\n    \"b\",\n    \"c\"\n  ],\n  \"at\": {\n    \"x\": 1\n  }\n}",
        "{\n\t\"name\": \"a\",\n\t\"at\": {\n\t\t\"x\": 1\n\t}\n}",
        r#"{"name": "", "at": {"x": 0}}"#,
    ];
    for text in good {
        assert_eq!(misfit(&person, text), None);
        assert_eq!(takes(Grammar::json_schema(&person).unwrap(), text), Ok(()));
        assert_eq!(takes(Grammar::json_object(), text), Ok(()));
    }
    for text in [
        r#"{"tags": []}"#,
        r#"{"name": "a", "other": 1}"#,
        r#"{"name": "a", "name": "b"}"#,
        r#"{"name": 1}"#,
        r#"{"name": "a",}"#,
        r#"{"name": "a"} "#,
        r#"{"name": "\ud83d\ude42"}"#,
        "{\"name\": \"a\nb\"}",
        "[]",
        "```json",
    ] {
        assert!(
            takes(Grammar::json_schema(&person).unwrap(), text).is_err(),
            "{text}"
        );
    }
    // The name of a field that is listed does not come a second time, in no spelling.
    let others = &schemas()[3].1;
    let of = |text| takes(Grammar::json_schema(others).unwrap(), text);
    assert_eq!(
        of(r#"{"id": 1, "i\"d": 1, "ix": "ab", "ide": "", "é": "c"}"#),
        Ok(())
    );
    for text in [
        r#"{"id": 1, "id": "a"}"#,
        r#"{"id": 1, "\u0069d": "a"}"#,
        r#"{"id": 1, "i\u0064": "a"}"#,
        r#"{"id": 1, "i\"d": "a"}"#,
        r#"{"id": 1, "x": "abcd"}"#,
    ] {
        assert!(of(text).is_err(), "{text}");
    }
}

#[test]
fn calls_are_written_as_the_template_writes_them() {
    let tools = tools();
    let write = "<tool_call>\n<function=write_file>\n<parameter=path>\n/a b.html\n</parameter>\n\
                 <parameter=content>\n<p>\n\"a\" </param <function \n\n\n</parameter>\n\
                 <parameter=mode>\n</p\n</parameter>\n</function>\n</tool_call>";
    let search = |query: &str| {
        format!(
            "<tool_call>\n<function=search>\n<parameter=query>\n{query}\n</parameter>\n\
             <parameter=where>\n{{\"x\": 1.5}}\n</parameter>\n</function>\n</tool_call>"
        )
    };
    let now = "<tool_call>\n<function=now>\n</function>\n</tool_call>";
    let free = "<tool_call>\n<function=free>\n<parameter=a_b>\nx\n</parameter>\n<parameter=c>\n\n\
                </parameter>\n</function>\n</tool_call>";
    let of = |only, many, text: &str| {
        let (grammar, _) = calls(&tools, only, many).grammar(None).unwrap();
        takes(grammar, text)
    };
    if tokenizer().special("<tool_call>").is_none() {
        return;
    }
    let several = [write, now, &search("[\"a\", \"b\"]"), free].concat();
    assert_eq!(of(None, true, &several), Ok(()));
    for query in ["Hà Nội", "true story", "a [1]", "", "n"] {
        assert_eq!(of(None, false, &search(query)), Ok(()), "{query}");
    }
    assert!(of(None, false, &several).is_err(), "one call only");
    assert_eq!(of(Some("now"), false, now), Ok(()));
    assert!(of(Some("now"), false, write).is_err(), "another tool");
    for (from, to) in [
        ("<parameter=path>", "<parameter=file>"),
        ("/a b.html", "/a</function>"),
        ("\n</p\n", "\nx\n"),
        ("<tool_call>\n", "Text"),
        ("</tool_call>", ""),
    ] {
        assert!(
            of(None, true, &write.replacen(from, to, 1)).is_err(),
            "{to}"
        );
    }
    // These would read as a list of numbers, a number and null.
    for query in ["[1]", "5", "null"] {
        assert!(of(None, false, &search(query)).is_err(), "{query}");
    }
    // Calls or JSON.
    let schema =
        json!({"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]});
    for text in [r#"{"a": 1}"#, now] {
        let (grammar, _) = calls(&tools, None, true).grammar(Some(&schema)).unwrap();
        assert_eq!(takes(grammar, text), Ok(()));
    }
    // One of the two that nothing fits is not left out in silence.
    let never = json!({"type": "object", "properties": {"a": false}, "required": ["a"]});
    let endless = json!({"type": "object", "properties": {"a": {"$ref": "#"}}, "required": ["a"]});
    for none in [never, endless] {
        let refused = calls(&tools, None, true).grammar(Some(&none)).unwrap_err();
        assert!(
            refused.at == "#" && refused.why.contains("no value fits"),
            "{refused}"
        );
        let dead = [json!({"type": "function", "function": {"name": "dead", "parameters": none}})];
        let refused = calls(&dead, None, true).grammar(Some(&schema)).unwrap_err();
        assert!(
            refused.at == "tools" && refused.why.contains("no value fits"),
            "{refused}"
        );
        // Beside a tool that can be called it does no harm.
        let both = [dead[0].clone(), tools[0].clone()];
        assert!(calls(&both, None, true).grammar(Some(&schema)).is_ok());
    }
}

/// The reader of a call looks for the end of a value before it reads the JSON of it, so a mark
/// inside a string would end the value there.
#[test]
fn no_mark_is_written_inside_the_json_of_a_call() {
    use super::dfa::MARKS;
    if tokenizer().special("<tool_call>").is_none() {
        return;
    }
    let tool = json!({"type": "function", "function": {"name": "edit", "parameters": {
        "type": "object", "additionalProperties": false, "properties": {
            "edits": {"type": "array", "items": {"type": "object", "required": ["old"],
                "properties": {"old": {"type": "string"}, "a</function>b": {"type": "integer"},
                    "short": {"type": "string", "maxLength": 30},
                    "like": {"type": "string", "pattern": "^[^x]*$"}},
                "additionalProperties": {"type": "integer"}}},
            "any": {"type": "object"},
            "one": {"enum": [["</parameter>"], {"<function=": 1}, 7]}}}}});
    let tools = [tool];
    let of = |key: &str, value: &str| {
        let (grammar, _) = calls(&tools, None, false).grammar(None).unwrap();
        let text = format!(
            "<tool_call>\n<function=edit>\n<parameter={key}>\n{value}\n</parameter>\n\
             </function>\n</tool_call>"
        );
        takes(grammar, &text)
    };
    let places = [
        ("edits", "[{\"old\": \"a@b\"}]"),
        ("edits", "[{\"old\": \"\", \"short\": \"@\"}]"),
        ("edits", "[{\"old\": \"\", \"like\": \"a@\"}]"),
        ("edits", "[{\"old\": \"\", \"x@\": 1}]"),
        ("edits", "[{\"old\": \"\", \"@\": 1}]"),
        ("any", "{\"a\": [\"@\", {\"@\": \"\"}]}"),
        ("any", "{\"b@\": 1}"),
    ];
    for (key, place) in places {
        // So the place is right.
        for fine in [
            "",
            "a",
            "<",
            "</p",
            "<<function",
            "</parameters>",
            "</ parameter>",
        ] {
            assert_eq!(of(key, &place.replace('@', &format!("z{fine}"))), Ok(()));
        }
        for mark in MARKS {
            let error = of(key, &place.replace('@', &format!("z{mark}"))).unwrap_err();
            let last = &mark[mark.len() - 1..];
            assert!(
                error.contains(&mark[1..4]) || error.contains(last),
                "{error}"
            );
            assert!(of(key, &place.replace('@', &format!("z<{mark}"))).is_err());
            // With an escape it is no mark for the reader, and the same text for the client. The
            // names and strings with a pattern are written without `\u`.
            if !place.contains("x@") && !place.contains("like") && !place.contains("\"@\": 1") {
                let escaped = format!("z\\u003c{}", &mark[1..]);
                assert_eq!(of(key, &place.replace('@', &escaped)), Ok(()));
            }
        }
    }
    // What the schema itself writes is written with the escape.
    for (key, value, right) in [
        ("edits", r#"[{"old": "", "a\u003c/function>b": 1}]"#, true),
        ("edits", r#"[{"old": "", "a</function>b": 1}]"#, false),
        ("one", r#"["\u003c/parameter>"]"#, true),
        ("one", r#"{"\u003cfunction=":1}"#, true),
        ("one", "7", true),
    ] {
        assert_eq!(
            of(key, value).is_ok(),
            right,
            "{value}: {:?}",
            of(key, value)
        );
    }
    // Where there is no call there is no mark either.
    let schema = json!({"type": "array", "items": {"enum": ["</parameter>", "a"]}});
    let text = "[\"</parameter>\", \"a\"]";
    assert_eq!(takes(Grammar::json_schema(&schema).unwrap(), text), Ok(()));
    let any = json!({"type": "array"});
    let (grammar, _) = calls(&tools, None, false).grammar(Some(&any)).unwrap();
    assert_eq!(takes(grammar, text), Ok(()));
}

/// Every item of an array is a call of its own in each way to go on. Those that are over are
/// forgotten, or the answer would take more and more memory, and stop everybody while its table
/// grows.
#[test]
fn an_answer_holds_no_more_the_longer_it_gets() {
    let ways: Vec<_> = (0..500)
        .map(|i| json!({"type": "array", "maxItems": 10_000_000 + i, "items": {"type": "integer"}}))
        .collect();
    let mut m = matcher(Grammar::json_schema(&json!({ "anyOf": ways })).unwrap());
    let one = |s: &str| tokenizer().encode(s, false).unwrap()[0];
    let (open, digit, comma) = (one("["), one("1"), one(","));
    m.push(open, b"[").unwrap();
    let (mut most, mut longest) = (0, 0f64);
    for item in 0..3000 {
        let begun = Instant::now();
        m.push(digit, b"1").unwrap();
        m.push(comma, b",").unwrap();
        most = most.max(m.calls_held());
        longest = longest.max(begun.elapsed().as_secs_f64() * 1e3);
        // Forgetting changes no mask.
        if item % 500 == 0 {
            let mask = m.mask(&mut MAX_WORK.clone());
            assert!(mask.allows(digit) && !mask.allows(comma));
        }
    }
    println!("CALLS held at most {most}, longest two tokens {longest:.2} ms");
    // Two for each way at once, and as many again before it looks.
    assert!(most < 8_000, "{most} calls held");
    let close = one("]");
    m.push(digit, b"1").unwrap();
    m.push(close, b"]").unwrap();
    assert!(m.complete());
}

/// Values in values, each an own call: what is kept is what waits.
#[test]
fn what_waits_is_not_forgotten() {
    let mut defs = serde_json::Map::new();
    let kinds: Vec<_> = (0..40)
        .map(|i| {
            let list =
                json!({"type": "array", "maxItems": 100 + i, "items": {"$ref": "#/$defs/v"}});
            defs.insert(format!("l{i}"), list);
            json!({"$ref": format!("#/$defs/l{i}")})
        })
        .chain([json!({"type": "integer"})])
        .collect();
    defs.insert("v".into(), json!({ "anyOf": kinds }));
    let schema = json!({"$defs": defs, "$ref": "#/$defs/v"});
    let mut m = matcher(Grammar::json_schema(&schema).unwrap());
    let byte = |b: u8| tokenizer().ordinary().position(|t| t == [b]).unwrap() as u32;
    let mut text = Vec::new();
    // Up and down, with items on the way, so that it forgets at every depth. Each round leaves
    // one list open.
    for depth in [1, 5, 20, 50, 30, 50, 2] {
        text.extend(vec![b'['; depth]);
        text.extend(b"1,".repeat(90));
        text.push(b'1');
        text.extend(vec![b']'; depth - 1]);
        text.push(b',');
    }
    text.push(b'1');
    text.extend([b']'; 7]);
    let mut forgot = 0;
    for (at, &b) in text.iter().enumerate() {
        let mask = m.mask(&mut MAX_WORK.clone());
        assert!(mask.allows(byte(b)), "byte {at}: {}", b as char);
        let before = m.calls_held();
        m.push(byte(b), &[b]).unwrap();
        forgot += usize::from(m.calls_held() < before);
        assert!(m.calls_held() < 60_000, "{}", m.calls_held());
    }
    assert!(m.complete() && forgot > 0, "{forgot}");
}

/// A union whose members begin alike is taken as long as all of them can be followed until they
/// differ, and refused beyond. Never is one of them lost without a word.
#[test]
fn a_union_keeps_all_its_members_or_is_refused() {
    let member = |kind: &str, i: usize| {
        let (first, value) = match kind {
            "integers" => (json!({"type": "integer"}), "17"),
            "strings" => (json!({"type": "string"}), "\"abc\""),
            "patterns" => (
                json!({"type": "string", "pattern": "^[a-z]{2,5}$"}),
                "\"abc\"",
            ),
            "lists" => (
                json!({"type": "array", "items": {"type": "integer"}}),
                "[1, 2]",
            ),
            _ => (
                json!({"type": "object", "properties": {"x": {}}}),
                "{\"x\": 1}",
            ),
        };
        let name = format!("field_{i}");
        let schema = json!({"type": "object", "properties": {"first": first, "second": first,
            (name.clone()): {"type": "boolean"}}, "required": ["first", (name)]});
        let text = format!("{{\"first\": {value}, \"second\": {value}, \"field_{i}\": true}}");
        (schema, text)
    };
    for kind in ["integers", "strings", "patterns", "lists", "objects"] {
        let of = |n: usize| {
            let all: Vec<_> = (0..n).map(|i| member(kind, i).0).collect();
            Grammar::json_schema(&json!({ "anyOf": all }))
        };
        // The most that are taken.
        let (mut low, mut high) = (2, 512);
        while low + 1 < high {
            let middle = (low + high) / 2;
            match of(middle) {
                Ok(_) => low = middle,
                Err(e) => {
                    assert!(e.why.contains("begin alike"), "{kind} {middle}: {e}");
                    high = middle;
                }
            }
        }
        println!("UNION of objects that begin with two {kind}: at most {low}");
        assert!(
            low >= if kind == "objects" { 127 } else { 341 },
            "{kind}: {low}"
        );
        for i in [0, low / 2, low - 1] {
            let mut m = matcher(of(low).unwrap());
            for b in member(kind, i).1.bytes() {
                let id = tokenizer().ordinary().position(|t| t == [b]).unwrap() as u32;
                m.push(id, &[b]).unwrap();
            }
            assert!(m.complete(), "{kind} {i} of {low}");
            assert_eq!(m.lost(), 0, "{kind} {i} of {low}");
        }
    }
    // Values in values that begin alike, as trees of expressions whose operator comes after the
    // first operand, are taken: a deep one may lose ways, and says so.
    let one = |i: usize| {
        json!({"type": "object", "required": ["left", "op", "right"], "properties": {
            "left": {"$ref": "#/$defs/e"}, "op": {"const": format!("op{i}")},
            "right": {"$ref": "#/$defs/e"}}})
    };
    let mut kinds: Vec<_> = (0..6).map(one).collect();
    kinds.push(json!({"type": "integer"}));
    let tree = json!({"$defs": {"e": {"anyOf": kinds}}, "$ref": "#/$defs/e"});
    let of = |depth: usize| {
        let text = (0..depth).fold("1".to_string(), |left, _| {
            format!("{{\"left\": {left}, \"op\": \"op5\", \"right\": 2}}")
        });
        let mut m = matcher(Grammar::json_schema(&tree).unwrap());
        for b in text.bytes() {
            let id = tokenizer().ordinary().position(|t| t == [b]).unwrap() as u32;
            m.push(id, &[b]).map_err(|_| m.lost())?;
        }
        Ok(m.lost())
    };
    assert_eq!((of(1), of(2)), (Ok(0), Ok(0)));
    let (Ok(cut) | Err(cut)) = of(8);
    assert!(cut > 0, "a way that is lost is counted");
    // Hundreds of members that say at once which they are.
    let all: Vec<_> = (0..500)
        .map(|i| {
            json!({"type": "object", "required": ["kind"], "properties": {"kind": {"const": format!("k{i}")},
                "a": {"type": "integer"}, "b": {"type": "string"}}})
        })
        .collect();
    let union = Grammar::json_schema(&json!({ "anyOf": all[..340] }));
    assert!(union.is_ok(), "{:?}", union.err());
}

/// With more ways to go on than are followed, a token that the mask allows still gets there: it
/// may fit only one of those that are left out when all are followed together.
#[test]
fn what_a_mask_allows_can_be_followed() {
    for (name, schema, text) in busy() {
        let grammar = Grammar::json_schema(&schema).unwrap_or_else(|e| panic!("{name}: {e}"));
        // From the start, and from the end of the text, where two of them have lost ways for good.
        let start = matcher(grammar);
        let mut later = start.clone();
        for b in text.bytes() {
            let id = tokenizer().ordinary().position(|t| t == [b]).unwrap() as u32;
            later.push(id, &[b]).unwrap();
        }
        assert_eq!(later.lost() > 0, [UNSEEN, NESTED].contains(&name), "{name}");
        for seed in 0..8 {
            for work in [MAX_WORK, MAX_WORK / 4, 1000] {
                let mut m = [&start, &later][seed as usize % 2].clone();
                let mut walk = Walk::new(seed);
                for _ in 0..60 {
                    let mask = m.mask(&mut work.clone());
                    let id = walk.draw(&mask);
                    if let Err(e) = m.push(id, tokenizer().token_bytes(id).unwrap()) {
                        let text = String::from_utf8_lossy(&walk.text);
                        panic!("{name} {seed} {work}: {} after {text:?}", e.0);
                    }
                    if id == end() {
                        break;
                    }
                }
            }
        }
    }
}

#[test]
fn the_reader_gets_the_types_that_the_schema_means() {
    let tools = tools();
    let (_, types) = calls(&tools, Some("search"), false).grammar(None).unwrap();
    let wanted = json!([{"type": "function", "function": {"name": "search", "parameters": {"type": "object",
        "properties": {"query": {"type": ["string", "array"]}, "limit": {"type": ["integer", "null"]},
            "short": {"type": ["string"]}, "where": {"type": ["object"]}}}}}]);
    let sorted = |v: &Value| {
        v[0]["function"]["parameters"]["properties"]
            .as_object()
            .unwrap()
            .clone()
    };
    let (got, wanted) = (sorted(&json!(types)), sorted(&wanted));
    assert_eq!(got.len(), wanted.len());
    assert!(
        wanted.iter().all(|(name, types)| got[name] == *types),
        "{got:?}"
    );
}

#[test]
fn what_is_not_supported_is_refused_by_name_and_place() {
    for (schema, at, why) in [
        (json!(5), "#", "an object or a boolean"),
        (json!({"type": "text"}), "#", "`type` \"text\""),
        (
            json!({"type": "object", "properties": {"a": {"not": {}}}}),
            "#/properties/a",
            "`not`",
        ),
        (
            json!({"type": "object", "properties": {"a/b": {"type": "array", "uniqueItems": true}}}),
            "#/properties/a~1b",
            "`uniqueItems`",
        ),
        (
            json!({"type": "integer", "multipleOf": 5}),
            "#",
            "`multipleOf`",
        ),
        (
            json!({"type": "object", "patternProperties": {"^a": {}}}),
            "#",
            "`patternProperties`",
        ),
        (
            json!({"type": "object", "minProperties": 1}),
            "#",
            "`minProperties`",
        ),
        (json!({"if": {}, "then": {}}), "#", "`if`"),
        (
            json!({"type": "string", "surprise": 1}),
            "#",
            "`surprise` is not known",
        ),
        (
            json!({"type": "string", "pattern": "(?=a)"}),
            "#",
            "look ahead",
        ),
        (
            json!({"type": "string", "pattern": 5}),
            "#",
            "`pattern` must be",
        ),
        (
            json!({"type": "string", "format": "color"}),
            "#",
            "`format` \"color\"",
        ),
        (
            json!({"type": "string", "minLength": 5, "maxLength": 4}),
            "#",
            "more than",
        ),
        (
            json!({"type": "string", "minLength": -1}),
            "#",
            "whole number",
        ),
        (
            json!({"type": "integer", "minimum": 5, "maximum": 4}),
            "#",
            "no number",
        ),
        (
            json!({"type": "array", "items": {"enum": []}}),
            "#/items",
            "no value",
        ),
        (
            json!({"type": "array", "items": [{}]}),
            "#",
            "`prefixItems`",
        ),
        (
            json!({"type": "object", "properties": {"a": false}, "required": ["a"]}),
            "#",
            "no value fits",
        ),
        (
            json!({"type": "object", "properties": {}, "required": ["a"], "additionalProperties": false}),
            "#",
            "\"a\" is not allowed",
        ),
        (json!({"$ref": "#/$defs/x"}), "#", "points at nothing"),
        (
            json!({"$ref": "https://example.com/a.json"}),
            "#",
            "out of the schema",
        ),
        (json!({"$ref": "#"}), "#", "leads back"),
        (
            json!({"$defs": {"a": {"anyOf": [{"type": "null"}, {"$ref": "#/$defs/b"}]}, "b": {"$ref": "#/$defs/a"}},
                "$ref": "#/$defs/a"}),
            "#/$defs/",
            "leads back",
        ),
        // A value that never ends.
        (
            json!({"type": "object", "properties": {"a": {"$ref": "#"}}, "required": ["a"]}),
            "#",
            "never ends",
        ),
        (
            json!({"allOf": [{"type": "string"}, {"minLength": 2}]}),
            "#",
            "`allOf` of more",
        ),
        (
            json!({"type": "object", "anyOf": [{"required": ["a"]}]}),
            "#",
            "`anyOf` beside `type`",
        ),
        (
            json!({"$ref": "#/$defs/x", "minimum": 5, "$defs": {"x": {"type": "integer"}}}),
            "#",
            "`$ref` beside",
        ),
        (
            json!({"$defs": {"x": {"type": "array", "contains": {}}}, "type": "array", "items": {"$ref": "#/$defs/x"}}),
            "#/$defs/x",
            "`contains`",
        ),
    ] {
        let error = Grammar::json_schema(&schema).unwrap_err();
        assert!(
            error.at.starts_with(at) && error.why.contains(why),
            "{schema}: {error}"
        );
    }
    for (parameters, why) in [
        (json!({"type": "string"}), "must be an object"),
        (
            json!({"type": "object", "properties": {"a>b": {}}}),
            "cannot be written",
        ),
        (
            json!({"type": "object", "properties": {"a": {"enum": ["x</parameter>"]}}}),
            "cannot be written",
        ),
        (
            json!({"type": "object", "properties": {"a": {"enum": ["5", [1]]}}}),
            "does not tell the string",
        ),
        (
            json!({"type": "object", "additionalProperties": {"type": "integer"}}),
            "`additionalProperties`",
        ),
        (
            json!({"type": "object", "properties": {"a": {"anyOf": [{"type": "string", "maxLength": 5},
            {"type": "integer", "maximum": 5}]}}}),
            "does not tell them apart",
        ),
    ] {
        let tools =
            [json!({"type": "function", "function": {"name": "f", "parameters": parameters}})];
        let error = calls(&tools, None, false).grammar(None).unwrap_err();
        assert!(
            error.at.starts_with("tools[0].function.parameters#"),
            "{error}"
        );
        assert!(error.why.contains(why), "{parameters}: {error}");
    }
    let named = [json!({"type": "function", "function": {"name": "a<b"}})];
    assert!(
        calls(&named, None, false)
            .grammar(None)
            .unwrap_err()
            .why
            .contains("cannot be written")
    );
    assert!(calls(&[], None, false).grammar(None).is_err());
}

/// Schemas that are made to take long: they are refused or prepared in a bounded time, and no mask
/// of one that is taken costs more than its share of 50 ms.
fn hostile() -> Vec<(&'static str, Value)> {
    let nested = |depth: usize| {
        (0..depth).fold(
            json!({"type": "integer"}),
            |inner, _| json!({"type": "object", "properties": {"a": inner}, "required": ["a"]}),
        )
    };
    let fields = |n: usize, required: bool| {
        let all: serde_json::Map<_, _> = (0..n)
            .map(|i| (format!("field_{i}"), json!({"type": "string"})))
            .collect();
        let names: Vec<_> = all.keys().filter(|_| required).cloned().collect();
        json!({"type": "object", "properties": all, "required": names})
    };
    let patterns: Vec<_> = (0..500)
        .map(|i| json!({"type": "string", "pattern": format!("^(a|b)*{}(a|b){{6}}.*x{i}", "a")}))
        .collect();
    // Each of them has to look at nearly every token.
    let wide: Vec<_> = (0..60)
        .map(|i| json!({"type": "string", "pattern": format!("^[^{i}]*[^a]b{{{}}}$", i + 1)}))
        .collect();
    let words: Vec<_> = (0..200_000).map(|i| format!("word {i}")).collect();
    let ambiguous = (0..20).fold(json!({"type": "string"}), |inner, i| match i % 2 {
        0 => json!({"anyOf": [inner, inner]}),
        _ => json!({"type": "array", "items": inner}),
    });
    vec![
        ("nested 60", nested(60)),
        ("nested 100", nested(100)),
        ("500 optional fields", fields(500, false)),
        ("5000 optional fields", fields(5000, false)),
        ("5000 required fields", fields(5000, true)),
        ("100000 required fields", fields(100_000, true)),
        ("500 patterns", json!({"anyOf": patterns})),
        ("60 wide patterns", json!({"anyOf": wide})),
        ("200000 words", json!({"enum": words})),
        (
            "a pattern of many states",
            json!({"type": "string", "pattern": "(a|b)*a(a|b){18}"}),
        ),
        (
            "a long repeat",
            json!({"type": "string", "pattern": "^(.{1,1000}){1,1000}$"}),
        ),
        (
            "a pattern of 9000 states",
            json!({"type": "string", "pattern": "^.{1,9000}$"}),
        ),
        (
            "a pattern anywhere",
            json!({"type": "string", "pattern": "foo.*bar"}),
        ),
        ("ambiguous arrays", ambiguous),
        (
            "a loop of two",
            json!({"$defs": {"a": {"$ref": "#/$defs/b"}, "b": {"$ref": "#/$defs/a"}},
            "$ref": "#/$defs/a"}),
        ),
        (
            "a tree of eight ways",
            json!({"type": "array", "items": {"anyOf": vec![json!({"$ref": "#"}); 8]}}),
        ),
        (
            "a million items",
            json!({"type": "array", "minItems": 1_000_000, "items": {"type": "integer"}}),
        ),
        (
            "a long string",
            json!({"type": "string", "maxLength": 100_000}),
        ),
    ]
}

/// The longest and the mean time of a mask over a few walks, in ms.
fn mask_times(grammar: Grammar, walks: u64, steps: usize) -> (f64, f64, usize, u64) {
    let grammar = Arc::new(grammar);
    let (mut most, mut sum, mut n, mut cut) = (0f64, 0., 0, 0);
    for seed in 0..walks {
        let vocabulary = tokenizer().vocabulary().clone();
        let mut m = Matcher::new(grammar.clone(), vocabulary, vec![end()].into());
        let mut walk = Walk::new(seed);
        for _ in 0..steps {
            let begun = Instant::now();
            let mask = m.mask(&mut MAX_WORK.clone());
            let took = begun.elapsed().as_secs_f64() * 1e3;
            (most, sum, n) = (most.max(took), sum + took, n + 1);
            assert!(
                !mask.is_empty(),
                "a dead end after {:?}",
                String::from_utf8_lossy(&walk.text)
            );
            let id = walk.draw(&mask);
            let begun = Instant::now();
            m.push(id, tokenizer().token_bytes(id).unwrap()).unwrap();
            sum += begun.elapsed().as_secs_f64() * 1e3;
            if id == end() {
                break;
            }
        }
        cut += m.cut();
    }
    (most, sum / n as f64, n, cut)
}

/// What a mask costs.
#[test]
#[ignore = "measures"]
fn measure_grammars_and_masks() {
    let begun = Instant::now();
    let v = tokenizer().vocabulary();
    println!(
        "VOCABULARY tokens={} ms={:.1} mib={:.1}",
        v.ordinary(),
        begun.elapsed().as_secs_f64() * 1e3,
        v.bytes() as f64 / f64::from(1 << 20)
    );
    let usual = schemas().into_iter().map(|s| ("usual", s));
    for (kind, (name, schema)) in usual.chain(hostile().into_iter().map(|s| ("hostile", s))) {
        let begun = Instant::now();
        let made = Grammar::json_schema(&schema);
        let compile = begun.elapsed().as_secs_f64() * 1e3;
        match made {
            Err(e) => println!(
                "MASK {kind} {name:?} compile_ms={compile:.2} refused: {}",
                e.why
            ),
            Ok(grammar) => {
                let nodes = grammar.size();
                let (most, mean, n, cut) = mask_times(grammar, 6, 150);
                println!(
                    "MASK {kind} {name:?} compile_ms={compile:.2} nodes={nodes} masks={n} \
                     mean_ms={mean:.3} most_ms={most:.3} cut={cut}"
                );
            }
        }
    }
    let tools = tools();
    let begun = Instant::now();
    let (grammar, _) = calls(&tools, None, true).grammar(None).unwrap();
    let compile = begun.elapsed().as_secs_f64() * 1e3;
    let (most, mean, n, _) = mask_times(grammar, 20, 150);
    println!("MASK calls compile_ms={compile:.2} masks={n} mean_ms={mean:.3} most_ms={most:.3}");
}

mod unions;

const UNSEEN: &str = "500 objects that begin alike unseen";
const NESTED: &str = "lists of 15 kinds of lists";

/// Schemas that keep an answer busy at every token, and the text of one that does.
fn busy() -> Vec<(&'static str, Value, String)> {
    let any = |ways: Vec<Value>| json!({ "anyOf": ways });
    let words = "\"hello there, this is a text of some length, and then some more of it";
    let odd: String = (0x21u8..0x7f)
        .filter(|b| b % 2 == 1 && !b"\"\\]^-[/".contains(b))
        .map(char::from)
        .collect();
    let one_of_eight = any((0..8)
        .map(|k| json!({"type": "string", "maxLength": 100_000 + k}))
        .collect());
    let mut defs = serde_json::Map::new();
    let mut ways = vec![json!({"type": "null"})];
    for i in 0..15 {
        let list = json!({"type": "array", "items": {"$ref": "#/$defs/v"}});
        defs.insert(format!("l{i}"), list);
        ways.push(json!({"$ref": format!("#/$defs/l{i}")}));
    }
    defs.insert("v".into(), json!({ "anyOf": ways }));
    let lists = json!({"$defs": defs, "$ref": "#/$defs/v"});
    vec![
        (
            "500 strings",
            any((0..500)
                .map(|i| json!({"type": "string", "maxLength": 100_000 + i}))
                .collect()),
            words.into(),
        ),
        (
            "100 lists of 8 strings",
            any((0..100)
                .map(|i| json!({"type": "array", "maxItems": 1000 + i, "items": one_of_eight}))
                .collect()),
            format!("[{words}"),
        ),
        (
            "200 objects",
            any((0..200)
                .map(|i| {
                    json!({"type": "object", "properties": {"a": {"type": "integer"}},
                        "additionalProperties": {"type": "string", "maxLength": 1000 + i}})
                })
                .collect()),
            format!("{{{words}"),
        ),
        (
            // 25 take half a second alone, which is too near the limit beside other tests.
            "15 patterns with many edges",
            any((0..15)
                .map(|i| {
                    let pattern = format!("^.*[{odd}].{{2}}z{{{}}}$", i + 1);
                    json!({"type": "string", "pattern": pattern})
                })
                .collect()),
            words.into(),
        ),
        (
            "500 lists of numbers",
            any((0..500)
                .map(|i| {
                    json!({"type": "array", "maxItems": 10_000_000 + i,
                        "items": {"type": "integer"}})
                })
                .collect()),
            format!("[{}1]", "1,".repeat(40)),
        ),
        (
            NESTED,
            lists,
            format!("{}null{}", "[".repeat(40), "]".repeat(40)),
        ),
        // Those that are more ways at once than are followed, which nobody can see beforehand:
        // their first fields take the same text and are not the same.
        (
            UNSEEN,
            any((0..500)
                .map(|i| {
                    json!({"type": "object", "required": ["a"], "properties": {
                        "a": {"type": "string", "maxLength": 1000 + i},
                        "b": {"type": "string", "maxLength": 1000 + i}}})
                })
                .collect()),
            format!("{{\"a\": {words}\", \"b\": {words}"),
        ),
    ]
}

/// What a step of the engine takes beside answers that take as much as they may: the masks out of
/// one budget, as the engine shares it, and then the tokens.
#[test]
#[ignore = "measures"]
fn measure_steps_of_busy_answers() {
    for (name, schema, text) in busy() {
        let begun = Instant::now();
        let grammar =
            Arc::new(Grammar::json_schema(&schema).unwrap_or_else(|e| panic!("{name}: {e}")));
        let made = begun.elapsed().as_secs_f64() * 1e3;
        // As the model would write it, and byte by byte.
        let tokens = tokenizer().encode(&text, false).unwrap();
        let find = |b: u8| tokenizer().ordinary().position(|t| t == [b]).unwrap() as u32;
        let bytes: Vec<u32> = text.bytes().map(find).collect();
        for (how, ids) in [("tokens", tokens), ("bytes", bytes)] {
            for sessions in [1usize, 4] {
                let vocabulary = tokenizer().vocabulary().clone();
                let start = Matcher::ready(grammar.clone(), vocabulary);
                let mut all = vec![start.ending_with(vec![end()].into()); sessions];
                let (mut steps, mut pushes) = (Vec::new(), Vec::new());
                for &id in &ids {
                    let begun = Instant::now();
                    let (mut work, share) = (MAX_WORK, MAX_WORK / sessions);
                    for (i, m) in all.iter_mut().enumerate() {
                        let kept = (share * (sessions - 1 - i)).min(work);
                        let mut mine = work - kept;
                        assert!(!m.mask(&mut mine).is_empty());
                        work = kept + mine;
                    }
                    let masks = begun.elapsed().as_secs_f64() * 1e3;
                    for m in &mut all {
                        m.push(id, tokenizer().token_bytes(id).unwrap()).unwrap();
                    }
                    steps.push(begun.elapsed().as_secs_f64() * 1e3);
                    pushes.push(steps.last().unwrap() - masks);
                }
                steps.sort_by(f64::total_cmp);
                pushes.sort_by(f64::total_cmp);
                println!(
                    "STEP {name:?} {how} answers={sessions} made_ms={made:.0} \
                     median_ms={:.1} most_ms={:.1} push_ms={:.1} cut={} lost={}",
                    steps[steps.len() / 2],
                    steps[steps.len() - 1],
                    pushes[pushes.len() - 1],
                    all[0].cut(),
                    all[0].lost()
                );
            }
        }
    }
}

/// The most work that a mask of an ordinary schema takes, so what [`MAX_WORK`] may not go below.
#[test]
#[ignore = "measures"]
fn measure_the_work_of_usual_masks() {
    let tools = tools();
    let called = calls(&tools, None, true).grammar(None).unwrap().0;
    let grammars = schemas()
        .into_iter()
        .map(|(name, schema)| (name, Grammar::json_schema(&schema).unwrap()))
        .chain([("calls", called)]);
    for (name, grammar) in grammars {
        let (mut most, mut n) = (0, 0);
        let start = Matcher::ready(Arc::new(grammar), tokenizer().vocabulary().clone())
            .ending_with(vec![end()].into());
        for seed in 0..30 {
            let mut m = start.clone();
            let mut walk = Walk::new(seed);
            for _ in 0..500 {
                let mut left = usize::MAX / 2;
                let mask = m.mask(&mut left);
                (most, n) = (most.max(usize::MAX / 2 - left), n + 1);
                let id = walk.draw(&mask);
                m.push(id, tokenizer().token_bytes(id).unwrap()).unwrap();
                if id == end() {
                    break;
                }
            }
        }
        println!("WORK {name:?} masks={n} most={most}");
    }
}

#[test]
fn hostile_schemas_take_a_bounded_time_and_never_a_dead_end() {
    // Far above what a busy machine takes for them, far below what they would without limits.
    const COMPILE: f64 = 10_000.;
    for (name, schema) in hostile() {
        let begun = Instant::now();
        let made = Grammar::json_schema(&schema);
        let compile = begun.elapsed().as_secs_f64() * 1e3;
        assert!(compile < COMPILE, "{name}: {compile} ms");
        if let Ok(grammar) = made {
            let (most, ..) = mask_times(grammar, 2, 60);
            assert!(most < 500., "{name}: {most} ms");
        }
    }
}
