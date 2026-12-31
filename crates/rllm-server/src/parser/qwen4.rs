//! The `qwen4` parser of vLLM: `<think>` reasoning and `<tool_call>` calls written as
//! `<function=NAME>` and `<parameter=KEY>VALUE</parameter>` (`parser/qwen4.py` over `qwen3.py` and
//! `parser/engine/*` in the vLLM tree). Where this file differs from vLLM, the comment says `vLLM:`
//! and what vLLM does.
//!
//! Follows code of vLLM, Apache-2.0: see `THIRD_PARTY_NOTICES.md`.
use super::{ModelParser, ParserError, Part, Piece, Source, Sources};
use crate::constrain::JSON_BEGINS;
use rllm_text::tokenizer::Tokenizer;
use serde_json::Value;
use std::collections::HashMap;

const FUNC_OPEN: &str = "<function=";
const FUNC_CLOSE: &str = "</function>";
const PARAM_OPEN: &str = "<parameter=";
const PARAM_CLOSE: &str = "</parameter>";
/// What can end a value. The first two close it, the others cut it short.
const VALUE_ENDS: [&str; 4] = [PARAM_CLOSE, PARAM_OPEN, FUNC_CLOSE, FUNC_OPEN];

#[derive(Debug, Clone, Copy)]
pub(super) struct Ids {
    think: u32,
    end_think: u32,
    call: u32,
    end_call: u32,
}

impl Ids {
    pub(super) fn new(think: u32, end_think: u32, call: u32, end_call: u32) -> Self {
        Self {
            think,
            end_think,
            call,
            end_call,
        }
    }

    pub(super) fn read(tokenizer: &Tokenizer) -> Result<Self, ParserError> {
        let id = |name| {
            tokenizer
                .special(name)
                .ok_or(ParserError::MissingToken(name))
        };
        Ok(Self::new(
            id("<think>")?,
            id("</think>")?,
            id("<tool_call>")?,
            id("</tool_call>")?,
        ))
    }
}

#[derive(Clone, Copy, PartialEq)]
enum State {
    Reasoning,
    Content,
    /// Inside `<tool_call>`, before or after a function. Text here is dropped.
    Gap,
    /// After `<function=`, reading the name.
    Name,
    /// Inside a function, between parameters. Text here is dropped.
    Args,
    /// After `<parameter=`, reading the key.
    Key,
    Value,
}

/// Where the text of a value goes.
enum Sink {
    /// A string value: written as it comes, as part of a JSON string.
    Stream,
    /// Any other type: kept until the value is closed, then converted.
    Buffer(String),
    Discard,
}

pub(super) struct Qwen4 {
    ids: Ids,
    /// Tool name -> parameter -> the types its schema allows. Only tools with `properties`.
    schemas: HashMap<String, HashMap<String, Vec<String>>>,
    state: State,
    /// Text of a tag or name that is not complete yet.
    buf: String,
    out: Vec<Part>,
    // Content that is only blank is kept back until text follows, and dropped when a call
    // starts before that.
    seen_text: bool,
    blank: String,
    /// All content is kept back like that, blank or not ([`ModelParser::hold`]).
    hold: bool,
    /// The length of the note that comes where they end before JSON, and what is left of it.
    note: usize,
    drop: usize,
    /// Where the piece that is being read begins, and what it counts ([`Source`]).
    at: usize,
    size: usize,
    /// Whether to fill the next two.
    notes: bool,
    sources: Vec<Source>,
    /// Those of `blank`.
    blank_sources: Vec<Source>,
    started: bool,
    /// Since `<tool_call>` no function has come.
    empty: bool,
    /// The first call that was left unfinished.
    first_cut: Option<usize>,
    // The call being read.
    calls: usize,
    open: bool,
    name: String,
    keys: Vec<String>,
    wrote: bool,
    // The parameter being read.
    key: String,
    sink: Sink,
    lead: bool,
    newline: bool,
}

impl Qwen4 {
    pub(super) fn new(ids: Ids, thinking: bool, tools: &[Value]) -> Self {
        let mut schemas = HashMap::new();
        for tool in tools {
            let tool = tool.get("function").unwrap_or(tool);
            let (Some(name), schema) = (
                tool.get("name").and_then(Value::as_str),
                tool.get("parameters").or_else(|| tool.get("input_schema")),
            ) else {
                continue;
            };
            let params = match schema.and_then(|s| s.get("properties")) {
                Some(Value::Object(props)) => props
                    .iter()
                    .filter(|(_, schema)| schema.is_object())
                    .map(|(key, schema)| (key.clone(), types_of(schema)))
                    .collect(),
                _ => HashMap::new(),
            };
            // The first tool of a name counts.
            schemas.entry(name.to_string()).or_insert(params);
        }
        Self {
            ids,
            schemas,
            state: if thinking {
                State::Reasoning
            } else {
                State::Content
            },
            buf: String::new(),
            out: Vec::new(),
            seen_text: false,
            blank: String::new(),
            hold: false,
            note: 0,
            drop: 0,
            at: 0,
            size: 0,
            notes: false,
            sources: Vec::new(),
            blank_sources: Vec::new(),
            started: false,
            empty: false,
            first_cut: None,
            calls: 0,
            open: false,
            name: String::new(),
            keys: Vec::new(),
            wrote: false,
            key: String::new(),
            sink: Sink::Discard,
            lead: false,
            newline: false,
        }
    }

    /// Adds a part, joining it to the one before when they are of one kind.
    fn add(&mut self, part: Part) {
        match (self.out.last_mut(), &part) {
            (Some(Part::Reasoning(a)), Part::Reasoning(b))
            | (Some(Part::Content(a)), Part::Content(b)) => a.push_str(b),
            (Some(Part::ToolArgs { index: i, text: a }), Part::ToolArgs { index: j, text: b })
                if i == j =>
            {
                a.push_str(b)
            }
            _ => self.out.push(part),
        }
    }

    fn args(&mut self, text: &str) {
        if self.open && !text.is_empty() {
            let (index, text) = (self.calls - 1, text.to_string());
            self.add(Part::ToolArgs { index, text });
        }
    }

    fn text(&mut self, text: &str) {
        match self.state {
            State::Reasoning if !text.is_empty() => self.add(Part::Reasoning(text.into())),
            State::Reasoning => {}
            State::Content => self.content(text),
            _ => {
                self.buf.push_str(text);
                self.advance();
            }
        }
    }

    // vLLM: `_events_to_delta` holds content that is blank so far, and drops it when a call
    // comes. It looks at whole deltas, this looks at characters, so a blank prefix is also
    // dropped when text follows it in the same piece after a call.
    fn content(&mut self, text: &str) {
        // The note ends where a character does, and so does every text.
        let noted = self.drop.min(text.len());
        let text = &text[noted..];
        self.drop -= noted;
        self.at += noted;
        self.size -= noted.min(self.size);
        if text.is_empty() {
            return;
        }
        if self.hold {
            self.blank_sources.extend(self.source(text, 0));
            self.blank.push_str(text);
        } else if self.seen_text {
            self.sources.extend(self.source(text, 0));
            self.add(Part::Content(text.into()));
        } else if let Some(at) = text.find(|c| !is_space(c)) {
            self.seen_text = true;
            let skip = if self.started { at } else { 0 };
            self.sources.append(&mut self.blank_sources);
            self.sources.extend(self.source(text, skip));
            let all = std::mem::take(&mut self.blank) + &text[skip..];
            self.add(Part::Content(all));
        } else if !self.started {
            self.blank_sources.extend(self.source(text, 0));
            self.blank.push_str(text);
        }
    }

    /// The words that were held come before a call, or else before the JSON of the answer.
    fn let_go(&mut self, call: bool) {
        if !std::mem::take(&mut self.hold) {
            return;
        }
        let words = std::mem::take(&mut self.blank);
        let mut sources = std::mem::take(&mut self.blank_sources);
        let start = words.trim_start_matches(is_space);
        if call {
            if !start.is_empty() {
                self.seen_text = true;
                self.sources.append(&mut sources);
                self.add(Part::Content(words));
            }
            return;
        }
        self.drop = self.note;
        // The first letters of JSON are no reasoning: all of it comes again now.
        if !start.is_empty() && !JSON_BEGINS.iter().any(|begin| start.starts_with(begin)) {
            self.add(Part::Reasoning(words.trim_end_matches(is_space).into()));
        }
    }

    /// Where `text` came from without its first `skip` bytes: it is all of the piece that is
    /// being read, or the name of the control token that is. None if nobody wants to know.
    fn source(&self, text: &str, skip: usize) -> Option<Source> {
        self.notes.then(|| Source {
            len: text.len() - skip,
            from: self.at + skip..self.at + self.size,
        })
    }

    fn special(&mut self, id: u32) {
        let ids = self.ids;
        let tool = !matches!(self.state, State::Reasoning | State::Content);
        // The start of a tag that waits in `buf` is text now, as vLLM flushes its lexer before
        // every control token, those that are dropped too. (A name or key keeps it.)
        match self.state {
            State::Value => {
                let tail = std::mem::take(&mut self.buf);
                self.value(&tail);
            }
            State::Gap | State::Args => self.buf.clear(),
            _ => {}
        }
        if self.state == State::Value && (id == ids.call || id == ids.end_call) {
            // In a value these are text, as in vLLM.
            self.text(if id == ids.call {
                "<tool_call>"
            } else {
                "</tool_call>"
            });
        } else if id == ids.call {
            // vLLM: also inside reasoning, which it ends. Between parameters vLLM takes the
            // token as text and goes on; here it ends the call. One that had no function yet may
            // be a word in the reasoning, and no call is lost with it.
            if tool && !(self.state == State::Gap && self.empty) {
                self.abort(false);
            }
            self.let_go(true);
            self.state = State::Gap;
            self.empty = true;
            self.started = true;
            self.blank.clear();
            self.blank_sources.clear();
        } else if id == ids.end_call && tool {
            self.abort(false);
            self.state = State::Content;
        } else if id == ids.end_think && self.state == State::Reasoning {
            self.state = State::Content;
        } else if id == ids.end_think && self.state == State::Content {
            // Dropped.
            self.let_go(false);
        } else if id == ids.think && self.state == State::Reasoning {
            // Dropped.
        } else if id == ids.think {
            self.text("<think>");
        } else if id == ids.end_think {
            self.text("</think>");
        } else if id == ids.end_call {
            self.text("</tool_call>");
        }
        // Other control tokens, such as the end of the turn, are dropped.
    }

    /// The text of the call stops here, without `</function>`. `last`: the answer ended.
    /// Between parameters a token that ends or starts a call finishes it; the end of the answer
    /// does not. Inside a parameter the call is cut.
    fn abort(&mut self, last: bool) {
        match self.state {
            State::Value => {
                let tail = std::mem::take(&mut self.buf);
                self.value(&tail);
                self.cut_call();
            }
            State::Key => self.cut_call(),
            State::Args if last => self.cut_call(),
            // vLLM: also at the end of the answer. There a name may be half of another one,
            // such as `read` of `read_file`, and the call would run a different tool.
            State::Name if !last => {
                let name = std::mem::take(&mut self.buf);
                self.start_call(name.trim_matches(is_space));
            }
            State::Name => self.lost(),
            State::Gap if self.empty => self.lost(),
            _ => {}
        }
        self.end_call();
        self.buf.clear();
    }

    /// Moves through the text in `buf` as far as complete tags allow.
    fn advance(&mut self) {
        loop {
            let marks: &[&str] = match self.state {
                State::Gap => &[FUNC_OPEN],
                State::Args => &[PARAM_OPEN, FUNC_CLOSE, FUNC_OPEN],
                State::Name => &[">", FUNC_CLOSE, FUNC_OPEN],
                State::Key => &[">", FUNC_CLOSE, FUNC_OPEN],
                State::Value => &VALUE_ENDS,
                State::Reasoning | State::Content => return,
            };
            let Some((at, mark)) = find_mark(&self.buf, marks) else {
                // Text between tags is dropped. A name or key stays, and so does the start of
                // a tag that may still complete.
                let keep = held(&self.buf, marks);
                let cut = match self.state {
                    State::Name | State::Key => 0,
                    _ => self.buf.len() - keep,
                };
                let text: String = self.buf.drain(..cut).collect();
                if self.state == State::Value {
                    self.value(&text);
                }
                return;
            };
            let text: String = self.buf.drain(..at + marks[mark].len()).collect();
            let text = &text[..at];
            match (self.state, marks[mark]) {
                (State::Value, end) => {
                    self.value(text);
                    // `</function>` and `<function=` cut a value that has no `</parameter>`.
                    match end {
                        PARAM_CLOSE | PARAM_OPEN => self.close_value(),
                        _ => self.cut_call(),
                    }
                    match end {
                        PARAM_CLOSE => self.state = State::Args,
                        PARAM_OPEN => self.state = State::Key,
                        _ => self.leave(end),
                    }
                }
                (State::Name, ">") => {
                    self.start_call(text.trim_matches(is_space));
                    self.state = State::Args;
                }
                // A name that no `>` ends still makes a call, without arguments.
                (State::Name, end) => {
                    self.start_call(text.trim_matches(is_space));
                    self.leave(end);
                }
                (State::Key, ">") => {
                    // vLLM: the key keeps its blanks at the end.
                    self.open_param(text.trim_start_matches(is_space));
                    self.state = State::Value;
                }
                // A key that no `>` ends: the call stops there, unfinished.
                (State::Key, end) => {
                    self.cut_call();
                    self.leave(end);
                }
                (_, PARAM_OPEN) => self.state = State::Key,
                (_, end) => self.leave(end),
            }
        }
    }

    /// `</function>` or `<function=` ended the call.
    fn leave(&mut self, end: &str) {
        self.end_call();
        self.empty = false;
        self.state = if end == FUNC_OPEN {
            State::Name
        } else {
            State::Gap
        };
    }

    fn start_call(&mut self, name: &str) {
        self.keys.clear();
        self.wrote = false;
        self.open = !name.is_empty();
        if self.open {
            self.name = name.into();
            self.add(Part::ToolStart {
                index: self.calls,
                name: name.into(),
            });
            self.calls += 1;
            self.args("{");
        } else {
            self.lost();
        }
    }

    /// A call ended before it had a name.
    fn lost(&mut self) {
        self.first_cut.get_or_insert(self.calls);
    }

    fn end_call(&mut self) {
        if self.open {
            self.args("}");
            self.add(Part::ToolEnd {
                index: self.calls - 1,
            });
            self.open = false;
        }
    }

    fn types(&self, key: &str) -> Option<&Vec<String>> {
        self.schemas.get(&self.name)?.get(key)
    }

    fn open_param(&mut self, key: &str) {
        self.lead = true;
        self.newline = false;
        // vLLM: a key that comes again replaces the first value in the end, but not in what
        // was sent already, which leaves the JSON open. Here the first value stays.
        let again = self.keys.iter().any(|k| k == key);
        self.sink = if again || !self.open {
            Sink::Discard
        } else if self
            .types(key)
            .is_none_or(|t| t.len() == 1 && t[0] == "string")
        {
            Sink::Stream
        } else {
            Sink::Buffer(String::new())
        };
        self.key = key.into();
        self.keys.push(key.into());
        if matches!(self.sink, Sink::Stream) {
            let head = format!("{}{}: \"", self.separator(), quote(key));
            self.args(&head);
        }
    }

    fn separator(&mut self) -> &'static str {
        if std::mem::replace(&mut self.wrote, true) {
            ", "
        } else {
            ""
        }
    }

    /// Text of the value. One newline after `<parameter=KEY>` and one before `</parameter>`
    /// belong to the template. The last newline is kept back until more text shows it is not the
    /// last.
    fn value(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        let text = if std::mem::take(&mut self.lead) {
            text.strip_prefix('\n').unwrap_or(text)
        } else {
            text
        };
        if text.is_empty() {
            return;
        }
        let mut text = if std::mem::take(&mut self.newline) {
            format!("\n{text}")
        } else {
            text.to_string()
        };
        self.newline = text.ends_with('\n');
        if self.newline {
            text.pop();
        }
        match &mut self.sink {
            Sink::Stream => {
                let quoted = quote(&text);
                let inner = quoted[1..quoted.len() - 1].to_string();
                self.args(&inner);
            }
            Sink::Buffer(buffer) => buffer.push_str(&text),
            Sink::Discard => {}
        }
    }

    /// The value ended at `</parameter>` or the next `<parameter=`.
    fn close_value(&mut self) {
        self.newline = false;
        match std::mem::replace(&mut self.sink, Sink::Discard) {
            Sink::Stream => self.args("\""),
            Sink::Buffer(text) => {
                let types = self
                    .types(&self.key)
                    .map_or(&[] as &[String], Vec::as_slice);
                let json = coerce(&text, types);
                let line = format!("{}{}: {json}", self.separator(), quote(&self.key));
                self.args(&line);
            }
            Sink::Discard => {}
        }
    }

    /// The call ends inside a parameter, or before `</function>`: it is left unfinished, with no
    /// closing and no `ToolEnd`, so that no one runs it. What was sent stays. vLLM does the same
    /// for a string that went out; a value of another type it drops, and closes the JSON.
    fn cut_call(&mut self) {
        if self.open {
            self.first_cut.get_or_insert(self.calls - 1);
        }
        self.sink = Sink::Discard;
        self.newline = false;
        self.open = false;
    }
}

impl ModelParser for Qwen4 {
    fn push(&mut self, piece: Piece) -> Vec<Part> {
        match piece {
            Piece::Text(text) => {
                self.size = text.len();
                self.text(&text);
            }
            Piece::Special(id) => {
                self.size = 1;
                self.special(id);
            }
        }
        self.at += self.size;
        std::mem::take(&mut self.out)
    }

    fn hold(&mut self, note: usize) {
        self.hold = true;
        self.note = note;
    }

    fn note_sources(&mut self) {
        self.notes = true;
    }

    fn sources(&mut self) -> Sources {
        let waits = self.blank_sources.first();
        Sources {
            behind: waits.map_or(self.at, |blank| blank.from.start),
            all: std::mem::take(&mut self.sources),
        }
    }

    fn finish(&mut self) -> Vec<Part> {
        match self.state {
            State::Reasoning => {}
            State::Content => {
                let blank = std::mem::take(&mut self.blank);
                self.sources.append(&mut self.blank_sources);
                if !blank.is_empty() {
                    self.add(Part::Content(blank));
                }
            }
            _ => self.abort(true),
        }
        self.state = State::Content;
        std::mem::take(&mut self.out)
    }

    fn cut(&self) -> Option<usize> {
        self.first_cut
    }
}

/// The first of `marks` in `text`: where it starts, and which one it is.
fn find_mark(text: &str, marks: &[&str]) -> Option<(usize, usize)> {
    let at = |(i, mark): (usize, &&str)| text.find(mark).map(|at| (at, i));
    marks.iter().enumerate().filter_map(at).min()
}

/// The length of the end of `text` that is the start of a mark, but not all of it.
fn held(text: &str, marks: &[&str]) -> usize {
    let tail = |mark: &&str| (1..mark.len()).rev().find(|&n| text.ends_with(&mark[..n]));
    marks.iter().filter_map(tail).max().unwrap_or(0)
}

/// What `str.strip` removes: it also takes the four information separators.
pub(crate) fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

fn quote(text: &str) -> String {
    serde_json::to_string(text).unwrap_or_default()
}

/// The types a schema allows, as `extract_types_from_schema` of vLLM reads them: `type`, the
/// kinds of the `enum` values and, one level after another, `anyOf`, `oneOf` and `allOf`.
fn types_of(schema: &Value) -> Vec<String> {
    fn add(types: &mut Vec<String>, name: &str) {
        if !types.iter().any(|t| t == name) {
            types.push(name.into());
        }
    }
    let Value::Object(schema) = schema else {
        return vec!["string".into()];
    };
    let mut types = Vec::new();
    match schema.get("type") {
        Some(Value::String(name)) => add(&mut types, name),
        Some(Value::Array(names)) => names
            .iter()
            .filter_map(Value::as_str)
            .for_each(|name| add(&mut types, name)),
        _ => {}
    }
    if let Some(Value::Array(values)) = schema.get("enum") {
        for value in values {
            add(
                &mut types,
                match value {
                    Value::Null => "null",
                    Value::Bool(_) => "boolean",
                    Value::Number(n) if n.is_f64() => "number",
                    Value::Number(_) => "integer",
                    Value::String(_) => "string",
                    Value::Array(_) => "array",
                    Value::Object(_) => "object",
                },
            );
        }
    }
    for key in ["anyOf", "oneOf", "allOf"] {
        if let Some(Value::Array(choices)) = schema.get(key) {
            for name in choices.iter().flat_map(types_of) {
                add(&mut types, &name);
            }
        }
    }
    if types.is_empty() {
        types.push("string".into());
    }
    types
}

/// `repr(float)`: the shortest digits that read back, in exponent form below 1e-4 and from 1e16.
fn python_float(x: f64) -> String {
    let scientific = format!("{x:e}");
    let (digits, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i32 = exponent.parse().unwrap_or_default();
    if x != 0.0 && !(-4..16).contains(&exponent) {
        let sign = if exponent < 0 { '-' } else { '+' };
        return format!("{digits}e{sign}{:02}", exponent.abs());
    }
    let plain = format!("{x}");
    if plain.contains('.') {
        plain
    } else {
        plain + ".0"
    }
}

/// `json.dumps(value, ensure_ascii=False)`. Objects keep the order of their keys: this needs the
/// `preserve_order` feature of `serde_json`, which `rllm-text` turns on (a test checks it).
fn dump(value: &Value) -> String {
    match value {
        Value::Number(n) if n.is_f64() => python_float(n.as_f64().unwrap_or_default()),
        Value::Array(items) => {
            let items: Vec<_> = items.iter().map(dump).collect();
            format!("[{}]", items.join(", "))
        }
        Value::Object(fields) => {
            let field = |(k, v): (&String, &Value)| format!("{}: {}", quote(k), dump(v));
            let fields: Vec<_> = fields.iter().map(field).collect();
            format!("{{{}}}", fields.join(", "))
        }
        other => other.to_string(),
    }
}

/// Any JSON, as `dump` writes it.
fn parse(text: &str) -> Option<String> {
    serde_json::from_str(text).ok().as_ref().map(dump)
}

/// `int(text)`, for digits only. The result has no leading zeros.
fn python_int(text: &str) -> Option<String> {
    let text = text.trim_matches(is_space);
    let (negative, digits) = match text.as_bytes().first()? {
        b'-' => (true, &text[1..]),
        b'+' => (false, &text[1..]),
        _ => (false, text),
    };
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let digits = digits.trim_start_matches('0');
    Some(match (digits.is_empty(), negative) {
        (true, _) => "0".into(),
        (false, true) => format!("-{digits}"),
        (false, false) => digits.into(),
    })
}

/// `float(text)` that is finite, as an integer when it has no fraction.
fn python_number(text: &str) -> Option<String> {
    let x: f64 = text.trim_matches(is_space).parse().ok()?;
    if !x.is_finite() {
        return None;
    }
    Some(match x.fract() == 0.0 {
        true if x == 0.0 => "0".into(),
        true => format!("{x:.0}"),
        false => python_float(x),
    })
}

/// `coerce_to_schema_type` of vLLM: the first type that reads the text, in the order null,
/// integer, number, boolean, object, array, string. When none does, any JSON, else the text.
/// The result is JSON text.
fn coerce(text: &str, types: &[String]) -> String {
    let names: Vec<&str> = types
        .iter()
        .map(|t| alias(t.trim_matches(is_space)))
        .collect();
    for kind in [
        "null", "integer", "number", "boolean", "object", "array", "string",
    ] {
        if !names.iter().any(|n| n.eq_ignore_ascii_case(kind)) {
            continue;
        }
        let read = match kind {
            "null" => (text.to_lowercase() == "null").then(|| "null".into()),
            "string" => Some(quote(text)),
            "integer" => python_int(text),
            "number" => python_int(text).or_else(|| python_number(text)),
            "boolean" => match text.to_lowercase().trim_matches(is_space) {
                "true" | "1" => Some("true".into()),
                "false" | "0" => Some("false".into()),
                _ => None,
            },
            _ => parse(text),
        };
        if let Some(json) = read {
            return json;
        }
    }
    parse(text).unwrap_or_else(|| quote(text))
}

fn alias(name: &str) -> &str {
    match name.to_lowercase().as_str() {
        "str" | "text" | "varchar" | "char" | "enum" => "string",
        "int" | "int32" | "int64" | "uint" | "uint32" | "uint64" | "long" | "short"
        | "unsigned" => "integer",
        "float" | "float32" | "float64" | "double" => "number",
        "bool" => "boolean",
        "dict" => "object",
        "arr" | "list" | "sequence" => "array",
        _ => name,
    }
}
