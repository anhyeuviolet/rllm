//! From a JSON Schema to a program that writes JSON.
//!
//! Every keyword is read, is known to change nothing, or is refused by name.
use super::{
    Grammar, Refused,
    dfa::{Dfa, Form, NoDfa},
    limits::MAX_STATES,
    meter::{Meter, Spent},
    numbers::{self, Bound},
    program::{Bad, NO_LIMIT, Node, Program},
    regex,
};
use serde_json::{Map, Value};
use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    rc::Rc,
};

type Object = Map<String, Value>;
pub(super) type Made<T> = Result<T, Refused>;

/// Says something about a schema and asks nothing of a value.
const NOTES: [&str; 13] = [
    "$anchor",
    "$comment",
    "$defs",
    "$schema",
    "default",
    "definitions",
    "deprecated",
    "description",
    "example",
    "examples",
    "readOnly",
    "title",
    "writeOnly",
];
const OF_STRINGS: [&str; 4] = ["minLength", "maxLength", "pattern", "format"];
const OF_NUMBERS: [&str; 4] = ["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"];
const OF_OBJECTS: [&str; 4] = [
    "properties",
    "required",
    "additionalProperties",
    "propertyNames",
];
const OF_ARRAYS: [&str; 4] = ["items", "prefixItems", "minItems", "maxItems"];
/// Known, and not supported but for the value beside, which asks for nothing.
const REFUSED: [(&str, Option<Value>); 24] = [
    ("$dynamicAnchor", None),
    ("$dynamicRef", None),
    ("$id", None),
    ("$recursiveRef", None),
    ("additionalItems", None),
    ("contains", None),
    ("contentEncoding", None),
    ("contentMediaType", None),
    ("contentSchema", None),
    ("dependencies", None),
    ("dependentRequired", None),
    ("dependentSchemas", None),
    ("else", None),
    ("if", None),
    ("maxContains", None),
    ("maxProperties", None),
    ("minContains", None),
    ("minProperties", None),
    ("multipleOf", None),
    ("not", None),
    ("nullable", Some(Value::Bool(false))),
    ("patternProperties", None),
    ("then", None),
    ("uniqueItems", Some(Value::Bool(false))),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    Null,
    Boolean,
    Integer,
    Number,
    String,
    Array,
    Object,
}

impl Kind {
    const ALL: [(Self, &str); 7] = [
        (Self::Null, "null"),
        (Self::Boolean, "boolean"),
        (Self::Integer, "integer"),
        (Self::Number, "number"),
        (Self::String, "string"),
        (Self::Array, "array"),
        (Self::Object, "object"),
    ];
    pub fn name(self) -> &'static str {
        let found = Self::ALL.iter().find(|k| k.0 == self);
        found.expect("all are there").1
    }
    fn named(name: &str) -> Option<Self> {
        Self::ALL.iter().find(|k| k.1 == name).map(|k| k.0)
    }
    /// The kind of a value: a number without a fraction is an integer.
    pub fn of(value: &Value) -> Self {
        match value {
            Value::Null => Self::Null,
            Value::Bool(_) => Self::Boolean,
            Value::Number(n) if n.as_f64().is_some_and(|x| x.fract() == 0.) => Self::Integer,
            Value::Number(_) => Self::Number,
            Value::String(_) => Self::String,
            Value::Array(_) => Self::Array,
            Value::Object(_) => Self::Object,
        }
    }
    fn holds(self, value: &Value) -> bool {
        let of = Self::of(value);
        self == of || self == Self::Number && of == Self::Integer
    }
}

/// What a schema says, one level of it.
pub(super) enum Says<'a> {
    Anything,
    Nothing,
    /// `$ref`: the place it points at.
    Ref(&'a str),
    /// One of these, which stand below this keyword.
    Union(&'static str, &'a [Value]),
    /// One of these values.
    Values(Vec<&'a Value>),
    Kinds(Vec<Kind>, &'a Object),
}

/// The fields of an object: name, schema, and whether it must be there; and the schema of others.
pub(super) struct Fields<'a> {
    pub listed: Vec<(&'a str, &'a Value, bool)>,
    pub others: Option<&'a Value>,
}

pub(super) static ANY: Value = Value::Bool(true);

/// Whether a keyword of a schema with one type says more of a value than that type.
pub(super) fn asks(key: &str) -> bool {
    key != "type" && !NOTES.contains(&key) && !key.starts_with("x-")
}

pub(super) struct Compiler<'a> {
    pub program: Program,
    /// The schema that `$ref` points into, and where it stands in the request.
    root: &'a Value,
    place: String,
    /// Where in it the compiler is.
    pub path: Vec<String>,
    /// The rule of each place that a `$ref` points at, and those still to make.
    refs: HashMap<&'a str, u32>,
    left: Vec<(u32, &'a str, &'a Value)>,
    names: HashMap<u32, String>,
    /// How strings are written: as in any JSON, or as in a call.
    pub form: Form,
    /// The rule of any value, for each of the two forms.
    any: [Option<u32>; 2],
    numbers: [Option<u32>; 2],
    /// Where every rule ends.
    pub back: u32,
    pub end: u32,
    /// Asked before every loop and every table that a request can size.
    pub meter: Rc<Meter>,
}

/// The grammar of one value that fits `schema`.
pub(super) fn json(schema: &Value, meter: Rc<Meter>) -> Made<Grammar> {
    let mut c = Compiler::new(schema, "#", meter)?;
    let start = c.value(schema, c.end, 0)?;
    c.rest()?;
    c.finish(start)
}

impl<'a> Compiler<'a> {
    pub fn new(root: &'a Value, place: &str, meter: Rc<Meter>) -> Made<Self> {
        let mut program = Program::default();
        let made = |e| refused_whole(place, e);
        meter.read(root).map_err(|e| made(e.into()))?;
        let back = program.add(Node::Return).map_err(made)?;
        let end = program.add(Node::End).map_err(made)?;
        Ok(Self {
            program,
            root,
            place: place.into(),
            path: Vec::new(),
            refs: HashMap::new(),
            left: Vec::new(),
            names: HashMap::new(),
            form: Form::Json,
            any: [None; 2],
            numbers: [None; 2],
            back,
            end,
            meter,
        })
    }

    /// Goes on with another schema of its own. The one before must be done ([`Self::rest`]).
    pub fn turn_to(&mut self, root: &'a Value, place: String) -> Made<()> {
        debug_assert!(self.left.is_empty());
        self.root = root;
        self.place = place;
        self.path.clear();
        // Not cleared: that takes as long as the largest one so far.
        self.refs = HashMap::new();
        self.spend(self.meter.read(root))
    }

    pub fn finish(self, start: u32) -> Made<Grammar> {
        let names = self.names;
        let program = self.program.finish(start, &self.meter).map_err(|e| {
            if let Bad::Loop(rule) = e
                && let Some(name) = names.get(&rule)
            {
                return Refused::new(name, "`$ref` leads back here with nothing in between");
            }
            refused_whole(&self.place, e)
        })?;
        Ok(Grammar { program })
    }

    pub fn refuse<T>(&self, why: impl Into<String>) -> Made<T> {
        let at = self
            .path
            .iter()
            .fold(self.place.clone(), |at, p| at + "/" + p);
        Err(Refused::new(&at, &why.into()))
    }
    /// Refuses the schema where there is no more of something.
    pub fn spend<T>(&self, spent: Result<T, Spent>) -> Made<T> {
        spent.or_else(|e| self.refuse(e.why()))
    }
    pub fn ok<T>(&self, made: Result<T, Bad>) -> Made<T> {
        made.or_else(|e| self.refuse(refused_whole("", e).why))
    }
    fn dfa(&self, made: Result<Dfa, NoDfa>) -> Made<Dfa> {
        made.or_else(|e| match e {
            NoDfa::TooLarge => self.refuse("this part is too large"),
            NoDfa::Empty => self.refuse("no text fits it"),
            NoDfa::Spent(why) => self.refuse(why.why()),
        })
    }

    /// Does `part` one step further down.
    pub fn below<T>(
        &mut self,
        step: impl Into<String>,
        part: impl FnOnce(&mut Self) -> Made<T>,
    ) -> Made<T> {
        self.path.push(step.into());
        let made = part(self);
        self.path.pop();
        made
    }

    /// Makes the rules that `$ref` asked for.
    pub fn rest(&mut self) -> Made<()> {
        while let Some((rule, name, schema)) = self.left.pop() {
            let path = std::mem::take(&mut self.path);
            let steps = name.trim_start_matches('#').split('/').skip(1);
            self.path = steps.map(String::from).collect();
            let start = self.value(schema, self.back, 0)?;
            self.program.rules[rule as usize] = start;
            self.path = path;
        }
        Ok(())
    }

    /// Reads one level of a schema and checks its keywords.
    pub fn look(&self, schema: &'a Value) -> Made<Says<'a>> {
        self.spend(self.meter.work(8))?;
        let o = match schema {
            Value::Bool(true) => return Ok(Says::Anything),
            Value::Bool(false) => return Ok(Says::Nothing),
            Value::Object(o) => o,
            _ => return self.refuse("a schema must be an object or a boolean"),
        };
        // Each key is looked for in the lists above.
        self.spend(self.meter.work(8 * o.len()))?;
        let groups = [OF_STRINGS, OF_NUMBERS, OF_OBJECTS, OF_ARRAYS];
        let mut asks: Vec<&str> = Vec::new();
        for (key, value) in o {
            let key = key.as_str();
            let whole = ["type", "enum", "const", "$ref", "anyOf", "oneOf", "allOf"];
            if NOTES.contains(&key) || key.starts_with("x-") || key == "$id" && self.path.is_empty()
            {
                continue;
            }
            if let Some((_, nothing)) = REFUSED.iter().find(|r| r.0 == key) {
                match nothing.as_ref() == Some(value) {
                    true => continue,
                    false => return self.refuse(format!("`{key}` is not supported")),
                }
            }
            if !whole.contains(&key) && !groups.as_flattened().contains(&key) {
                return self.refuse(format!("the keyword `{key}` is not known"));
            }
            asks.push(key);
        }
        let alone = |key: &str, beside: &[&str]| -> Made<()> {
            match asks.iter().find(|k| **k != key && !beside.contains(k)) {
                Some(other) => self.refuse(format!("`{key}` beside `{other}` is not supported")),
                None => Ok(()),
            }
        };
        if let Some(to) = o.get("$ref") {
            alone("$ref", &[])?;
            return match to {
                Value::String(to) => Ok(Says::Ref(to)),
                _ => self.refuse("`$ref` must be a string"),
            };
        }
        for key in ["anyOf", "oneOf", "allOf"] {
            let Some(all) = o.get(key) else { continue };
            alone(key, &[])?;
            return match all {
                Value::Array(all) if all.is_empty() => self.refuse(format!("`{key}` is empty")),
                Value::Array(all) if key != "allOf" || all.len() == 1 => Ok(Says::Union(key, all)),
                Value::Array(_) => self.refuse("`allOf` of more than one schema is not supported"),
                _ => self.refuse(format!("`{key}` must be a list")),
            };
        }
        let kinds = match o.get("type") {
            None => None,
            Some(kinds) => {
                let names = match kinds {
                    Value::Array(names) => names.as_slice(),
                    one => std::slice::from_ref(one),
                };
                self.spend(self.meter.work(names.len()))?;
                let mut kinds = Vec::new();
                for name in names {
                    match name.as_str().and_then(Kind::named) {
                        Some(kind) if !kinds.contains(&kind) => kinds.push(kind),
                        Some(_) => {}
                        None => return self.refuse(format!("`type` {name} is not known")),
                    }
                }
                Some(kinds)
            }
        };
        let values = match (o.get("enum"), o.get("const")) {
            (None, None) => None,
            (Some(_), Some(_)) => return self.refuse("`enum` beside `const` is not supported"),
            (Some(Value::Array(values)), _) => {
                // A `$ref` may lead here again and again.
                self.spend(self.meter.work(4 * values.len()))?;
                Some(values.iter().collect::<Vec<_>>())
            }
            (Some(_), _) => return self.refuse("`enum` must be a list"),
            (_, Some(value)) => Some(vec![value]),
        };
        if let Some(mut values) = values {
            alone(
                if o.contains_key("enum") {
                    "enum"
                } else {
                    "const"
                },
                &["type"],
            )?;
            if let Some(kinds) = &kinds {
                values.retain(|value| kinds.iter().any(|kind| kind.holds(value)));
            }
            return match values.is_empty() {
                true => self.refuse("no value of `enum` has the `type`"),
                false => Ok(Says::Values(values)),
            };
        }
        // Without `type`, the keywords say what it is: only values that they are about are
        // written, though JSON Schema lets every other one pass.
        let kinds = kinds.unwrap_or_else(|| {
            let of = [Kind::String, Kind::Number, Kind::Object, Kind::Array];
            let said = |keys: &[&str; 4]| asks.iter().any(|k| keys.contains(k));
            let found = groups.iter().zip(of).filter(|(keys, _)| said(keys));
            found.map(|(_, kind)| kind).collect()
        });
        match (kinds.is_empty(), o.contains_key("type")) {
            (true, true) => self.refuse("`type` is empty"),
            (true, false) => Ok(Says::Anything),
            _ => Ok(Says::Kinds(kinds, o)),
        }
    }

    /// The nodes of a value that fits `schema`, then `next`. `level`: the objects and arrays of
    /// this rule around it.
    pub fn value(&mut self, schema: &'a Value, next: u32, level: u16) -> Made<u32> {
        match self.look(schema)? {
            Says::Anything => {
                let rule = self.anything()?;
                self.add(Node::Call { rule, level, next })
            }
            Says::Nothing => self.either(&[]),
            Says::Ref(to) => {
                let rule = self.target(to)?;
                self.add(Node::Call { rule, level, next })
            }
            Says::Union(key, all) => {
                let mut ways = Vec::new();
                for (i, one) in all.iter().enumerate() {
                    let way = |c: &mut Self| c.value(one, next, level);
                    ways.push(self.below(format!("{key}/{i}"), way)?);
                }
                self.either(&ways)
            }
            Says::Values(values) => {
                let form = self.form;
                self.texts(values.iter().map(|v| written(form, v)), next)
            }
            Says::Kinds(kinds, o) => {
                // An integer is a number.
                let number = kinds.contains(&Kind::Number);
                let mut ways = Vec::new();
                for kind in kinds {
                    if kind != Kind::Integer || !number {
                        ways.push(self.kind(kind, o, next, level)?);
                    }
                }
                self.either(&ways)
            }
        }
    }

    pub fn kind(&mut self, kind: Kind, o: &'a Object, next: u32, level: u16) -> Made<u32> {
        match kind {
            Kind::Null => self.text("null", next),
            Kind::Boolean => {
                let ways = [self.text("true", next)?, self.text("false", next)?];
                self.either(&ways)
            }
            Kind::Integer | Kind::Number => self.number(kind == Kind::Integer, o, next),
            Kind::String => {
                let inside = self.string(o, self.form, next)?;
                self.text("\"", inside)
            }
            Kind::Array => self.array(o, next, level),
            Kind::Object => {
                let fields = self.fields(o)?;
                self.object(fields, next, level)
            }
        }
    }

    pub fn text(&mut self, text: &str, next: u32) -> Made<u32> {
        let made = self.program.text(text, next);
        self.ok(made)
    }
    pub fn add(&mut self, node: Node) -> Made<u32> {
        let made = self.program.add(node);
        self.ok(made)
    }
    pub fn either(&mut self, all: &[u32]) -> Made<u32> {
        let made = self.program.either(all);
        self.ok(made)
    }
    /// One of `texts`, then `next`.
    pub fn texts(&mut self, texts: impl Iterator<Item = Vec<u8>>, next: u32) -> Made<u32> {
        let dfa = self.dfa(Dfa::of_texts(texts, MAX_STATES, &self.meter))?;
        self.automaton(dfa, next)
    }
    pub fn automaton(&mut self, dfa: Dfa, next: u32) -> Made<u32> {
        let made = self.program.dfa(dfa);
        let dfa = self.ok(made)?;
        self.add(Node::Dfa { dfa, next })
    }

    /// The rule of any JSON value.
    fn anything(&mut self) -> Made<u32> {
        let form = usize::from(self.form == Form::Call);
        if let Some(rule) = self.any[form] {
            return Ok(rule);
        }
        let rule = self.program.rule();
        self.any[form] = Some(rule);
        static EMPTY: std::sync::LazyLock<Object> = std::sync::LazyLock::new(Object::new);
        let mut ways = Vec::new();
        for (kind, _) in Kind::ALL {
            if kind != Kind::Integer {
                ways.push(self.kind(kind, &EMPTY, self.back, 0)?);
            }
        }
        let start = self.either(&ways)?;
        self.program.rules[rule as usize] = start;
        Ok(rule)
    }

    /// What a `$ref` points at.
    pub fn resolve(&self, to: &'a str) -> Made<&'a Value> {
        let Some(pointer) = to.strip_prefix('#') else {
            return self.refuse(format!("`$ref` {to:?} points out of the schema"));
        };
        self.spend(self.meter.work(to.len()))?;
        let place = pointer.replace("%25", "%").replace("%24", "$");
        let found =
            (pointer.is_empty() || pointer.starts_with('/')).then(|| self.root.pointer(&place));
        match found.flatten() {
            Some(schema) => Ok(schema),
            None => self.refuse(format!("`$ref` {to:?} points at nothing")),
        }
    }

    fn target(&mut self, to: &'a str) -> Made<u32> {
        if let Some(&rule) = self.refs.get(to) {
            return Ok(rule);
        }
        let schema = self.resolve(to)?;
        let rule = self.program.rule();
        self.refs.insert(to, rule);
        self.names
            .insert(rule, self.place.clone() + to.trim_start_matches('#'));
        self.left.push((rule, to, schema));
        Ok(rule)
    }

    /// A rule for the items of an array.
    fn item(&mut self, schema: &'a Value) -> Made<u32> {
        match self.look(schema)? {
            Says::Anything => self.anything(),
            Says::Ref(to) => self.target(to),
            _ => {
                let rule = self.program.rule();
                let start = self.value(schema, self.back, 0)?;
                self.program.rules[rule as usize] = start;
                Ok(rule)
            }
        }
    }

    /// A count such as `minItems`.
    fn count(&self, o: &Object, key: &str) -> Made<Option<u32>> {
        let Some(value) = o.get(key) else {
            return Ok(None);
        };
        let whole = value.as_f64().filter(|x| x.fract() == 0. && *x >= 0.);
        match whole {
            // Of more than a request may ever write, no one tells the difference.
            Some(n) => Ok(Some(n.min(f64::from(NO_LIMIT - 1)) as u32)),
            None => self.refuse(format!("`{key}` must be a whole number from 0 on")),
        }
    }

    /// The least and the most of a count.
    fn counts(&self, o: &Object, least: &str, most: &str) -> Made<(u32, Option<u32>)> {
        let (min, max) = (self.count(o, least)?.unwrap_or(0), self.count(o, most)?);
        match max {
            Some(max) if max < min => self.refuse(format!("`{least}` is more than `{most}`")),
            _ => Ok((min, max)),
        }
    }

    /// A string from its first character on, with what ends it: a quote, or a newline in the raw
    /// form.
    pub fn string(&mut self, o: &Object, form: Form, next: u32) -> Made<u32> {
        let (min, max) = self.counts(o, "minLength", "maxLength")?;
        let pattern = match (o.get("pattern"), o.get("format")) {
            (None, None) => {
                let max = max.unwrap_or(NO_LIMIT);
                return self.add(Node::Free {
                    form,
                    min,
                    max,
                    next,
                });
            }
            (Some(_), Some(_)) => return self.refuse("`pattern` beside `format` is not supported"),
            (Some(Value::String(pattern)), _) => Cow::from(pattern),
            (Some(_), _) => return self.refuse("`pattern` must be a string"),
            (_, Some(format)) => match format.as_str().and_then(format_pattern) {
                Some(pattern) => pattern.into(),
                None => return self.refuse(format!("`format` {format} is not supported")),
            },
        };
        let dfa = match regex::compile(&pattern, MAX_STATES, &self.meter) {
            Ok(dfa) => dfa,
            Err(why) => {
                return self.refuse(format!("`pattern` or `format` is not supported: {why}"));
            }
        };
        let dfa = self.dfa(dfa.written(form, min, max, MAX_STATES, &self.meter))?;
        let end = match form {
            Form::Json | Form::Call => "\"",
            Form::Raw => "\n",
        };
        let end = self.text(end, next)?;
        self.automaton(dfa, end)
    }

    fn number(&mut self, whole: bool, o: &Object, next: u32) -> Made<u32> {
        let mut bounds: [Option<(f64, Bound)>; 2] = [None, None];
        for (keys, bound) in [
            ["minimum", "exclusiveMinimum"],
            ["maximum", "exclusiveMaximum"],
        ]
        .iter()
        .zip(&mut bounds)
        {
            for (key, inside) in keys.iter().zip([true, false]) {
                let new = match o.get(*key) {
                    None => continue,
                    Some(Value::Number(n)) => (n.as_f64().unwrap_or(0.), Bound::new(n, inside)),
                    Some(_) => return self.refuse(format!("`{key}` must be a number")),
                };
                if bound.replace(new).is_some() {
                    let both = format!("`{}` beside `{}`", keys[0], keys[1]);
                    return self.refuse(both + " is not supported");
                }
            }
        }
        let [mut least, mut most] = bounds;
        if let Some(format) = o.get("format") {
            // The formats of OpenAPI, which are ranges.
            let range = match format.as_str() {
                Some("float" | "double") if !whole => None,
                Some("int8") => Some((i64::from(i8::MIN), i8::MAX as u64)),
                Some("int16") => Some((i64::from(i16::MIN), i16::MAX as u64)),
                Some("int32") => Some((i64::from(i32::MIN), i32::MAX as u64)),
                Some("int64" | "int") => Some((i64::MIN, i64::MAX as u64)),
                Some("uint8") => Some((0, u8::MAX.into())),
                Some("uint16") => Some((0, u16::MAX.into())),
                Some("uint32") => Some((0, u32::MAX.into())),
                Some("uint64" | "uint") => Some((0, u64::MAX)),
                _ => return self.refuse(format!("`format` {format} is not supported")),
            };
            if let Some((low, high)) = range.filter(|_| whole) {
                // The narrower of the two.
                if least.as_ref().is_none_or(|b| b.0 < low as f64) {
                    least = Some((0., Bound::new(&low.into(), true)));
                }
                if most.as_ref().is_none_or(|b| b.0 > high as f64) {
                    most = Some((0., Bound::new(&high.into(), true)));
                }
            } else if range.is_some() {
                return self.refuse(format!("`format` {format} needs the type integer"));
            }
        }
        let [least, most] = [least, most].map(|bound| bound.map(|b| b.1));
        let free = least.is_none() && most.is_none();
        let dfa = match self.numbers[usize::from(whole)].filter(|_| free) {
            Some(dfa) => dfa,
            None => {
                let range = numbers::range(
                    whole,
                    least.as_ref(),
                    most.as_ref(),
                    MAX_STATES,
                    &self.meter,
                );
                let dfa = range.or_else(|why| self.refuse(why))?;
                let made = self.program.dfa(dfa);
                self.ok(made)?
            }
        };
        if free {
            self.numbers[usize::from(whole)] = Some(dfa);
        }
        self.add(Node::Dfa { dfa, next })
    }

    fn array(&mut self, o: &'a Object, next: u32, level: u16) -> Made<u32> {
        let (min, max) = self.counts(o, "minItems", "maxItems")?;
        let inner = level + 1;
        let items = o.get("items");
        if items.is_some_and(Value::is_array) {
            return self.refuse("a list of `items` is not supported, only `prefixItems`");
        }
        if let Some(first) = o.get("prefixItems") {
            let Value::Array(first) = first else {
                return self.refuse("`prefixItems` must be a list");
            };
            if items.is_some_and(|items| items != &Value::Bool(false)) {
                return self.refuse("`items` beside `prefixItems` is only supported as false");
            }
            let max = max.map_or(first.len(), |max| first.len().min(max as usize));
            if min as usize > max {
                return self.refuse("`minItems` is more than `prefixItems` has");
            }
            let close = self.text("]", next)?;
            let end = self.add(Node::Blank { next: close })?;
            // What comes after so many items.
            let mut after = end;
            for (i, item) in first[..max].iter().enumerate().rev() {
                let value = |c: &mut Self| c.value(item, after, inner);
                let value = self.below(format!("prefixItems/{i}"), value)?;
                let blank = self.add(Node::Blank { next: value })?;
                let more = match i {
                    0 => blank,
                    _ => self.text(",", blank)?,
                };
                after = match i < min as usize {
                    true => more,
                    false => self.either(&[more, end])?,
                };
            }
            let made = self.program.bracket("[", inner, after);
            return self.ok(made);
        }
        let none = items == Some(&Value::Bool(false)) || max == Some(0);
        let list = if none {
            if min > 0 {
                return self.refuse("`minItems` asks for items that may not be");
            }
            let close = self.text("]", next)?;
            self.add(Node::Blank { next: close })?
        } else {
            let item = self.below("items", |c| c.item(items.unwrap_or(&ANY)))?;
            self.add(Node::List {
                item,
                min,
                max: max.unwrap_or(NO_LIMIT),
                level: inner,
                next,
            })?
        };
        let made = self.program.bracket("[", inner, list);
        self.ok(made)
    }

    pub fn fields(&self, o: &'a Object) -> Made<Fields<'a>> {
        let mut required: Vec<&str> = Vec::new();
        match o.get("required") {
            None => {}
            Some(Value::Array(names)) if names.iter().all(Value::is_string) => {
                required = names.iter().filter_map(Value::as_str).collect();
            }
            Some(_) => return self.refuse("`required` must be a list of names"),
        }
        let known = o.get("properties").and_then(Value::as_object);
        let names = required.len() + known.map_or(0, Map::len);
        self.spend(self.meter.work(8 * names))?;
        // Objects of hundreds of fields are fine, and so must be the time to read them.
        let must: HashSet<&str> = required.iter().copied().collect();
        let mut listed = Vec::new();
        match o.get("properties") {
            None => {}
            Some(Value::Object(fields)) => {
                let field = |(name, schema): (&'a String, &'a Value)| {
                    (name.as_str(), schema, must.contains(name.as_str()))
                };
                listed = fields.iter().map(field).collect();
            }
            Some(_) => return self.refuse("`properties` must be an object"),
        }
        let others = match o.get("additionalProperties") {
            Some(Value::Bool(false)) => None,
            Some(schema @ (Value::Bool(true) | Value::Object(_))) => Some(schema),
            Some(_) => return self.refuse("`additionalProperties` must be a schema"),
            // An object that says nothing of its fields may have any. One that lists them gets
            // no others: they could not be told from mistakes.
            None => (!o.contains_key("properties")).then_some(&ANY),
        };
        let mut known: HashSet<&str> = listed.iter().map(|f| f.0).collect();
        for name in required {
            if known.insert(name) {
                match (others, o.get("additionalProperties")) {
                    (Some(schema), _) => listed.push((name, schema, true)),
                    (None, None) => listed.push((name, &ANY, true)),
                    _ => return self.refuse(format!("the required field {name:?} is not allowed")),
                }
            }
        }
        if let Some(names) = o.get("propertyNames") {
            let plain = match names {
                Value::Bool(allowed) => *allowed,
                Value::Object(o) => o.iter().all(|(key, value)| {
                    NOTES.contains(&key.as_str()) || key == "type" && value == "string"
                }),
                _ => false,
            };
            if !plain {
                return self.refuse("`propertyNames` is only supported as {\"type\": \"string\"}");
            }
        }
        Ok(Fields { listed, others })
    }

    fn object(&mut self, fields: Fields<'a>, next: u32, level: u16) -> Made<u32> {
        let inner = level + 1;
        let Fields { listed, others } = fields;
        let close = self.text("}", next)?;
        let end = self.add(Node::Blank { next: close })?;
        // Where the names of the fields from here on begin, and what comes after the value
        // before them.
        let (mut name, mut after) = (None, end);
        if let Some(schema) = others {
            // After another field: one more, or the end. Filled in below.
            let made = self.program.hole();
            let again = self.ok(made)?;
            let step = "additionalProperties";
            let value = self.below(step, |c| c.value(schema, again, inner))?;
            let blank = self.add(Node::Blank { next: value })?;
            let colon = self.text(":", blank)?;
            let rest = self.add(Node::Free {
                form: self.form,
                min: 0,
                max: NO_LIMIT,
                next: colon,
            })?;
            let key = match listed.is_empty() {
                true => rest,
                false => {
                    // A name that is listed may not come twice: the last one would count.
                    let names = listed.iter().map(|f| f.0.as_bytes().to_vec());
                    let names = self.dfa(Dfa::of_texts(names, MAX_STATES, &self.meter))?;
                    let made = self.program.dfa(names);
                    self.add(Node::Name {
                        names: self.ok(made)?,
                        other: rest,
                        next: colon,
                    })?
                }
            };
            let first = self.text("\"", key)?;
            let blank = self.add(Node::Blank { next: first })?;
            let comma = self.text(",", blank)?;
            self.program.fill(again, [comma, end]);
            (name, after) = (Some(first), again);
        }
        let mut must = false;
        for (field, schema, required) in listed.into_iter().rev() {
            let step = format!("properties/{}", field.replace('~', "~0").replace('/', "~1"));
            let value = self.below(step, |c| c.value(schema, after, inner))?;
            let blank = self.add(Node::Blank { next: value })?;
            let key = self.form.fixed(Value::from(field).to_string()) + ":";
            let this = self.text(&key, blank)?;
            must |= required;
            let first = match name.filter(|_| !required) {
                Some(others) => self.either(&[this, others])?,
                None => this,
            };
            let blank = self.add(Node::Blank { next: first })?;
            let comma = self.text(",", blank)?;
            after = match must {
                true => comma,
                false => self.either(&[comma, end])?,
            };
            name = Some(first);
        }
        let first = match name {
            None => end,
            Some(name) => {
                let blank = self.add(Node::Blank { next: name })?;
                match must {
                    true => blank,
                    false => self.either(&[blank, end])?,
                }
            }
        };
        let made = self.program.bracket("{", inner, first);
        self.ok(made)
    }
}

/// A value of the schema as JSON.
pub(super) fn written(form: Form, value: &Value) -> Vec<u8> {
    form.fixed(value.to_string()).into_bytes()
}

pub(super) fn refused_whole(at: &str, bad: Bad) -> Refused {
    let why = match bad {
        Bad::TooLarge => "the schema is too large",
        Bad::TooWide => "too many ways to go on at one place, such as optional fields in a row",
        Bad::Crowded => {
            "too many ways that begin alike, such as a union of hundreds of objects with the same \
             first fields: put the field that tells them apart first"
        }
        Bad::Empty => "no value fits it, or only one that never ends or is too deep",
        Bad::Loop(_) => "`$ref` leads back to itself with nothing in between",
        Bad::Spent(why) => why.why(),
    };
    Refused::new(at, why)
}

/// The texts of a `format` of strings. Where a format allows many ways to write the same, these
/// are the usual ones.
fn format_pattern(name: &str) -> Option<String> {
    let year = r"\d{4}";
    // A year whose February has 29 days.
    let leap = r"(?:\d\d(?:0[48]|[2468][048]|[13579][26])|(?:[02468][048]|[13579][26])00)";
    let day = format!(
        "(?:{year}-(?:(?:0[13578]|1[02])-(?:0[1-9]|[12][0-9]|3[01])|(?:0[469]|11)-(?:0[1-9]|[12][0-9]|30)\
         |02-(?:0[1-9]|1[0-9]|2[0-8]))|{leap}-02-29)"
    );
    let time =
        r"(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d(?:\.\d{1,9})?(?:Z|[+-](?:[01]\d|2[0-3]):[0-5]\d)";
    let byte = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)";
    let label = "[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?";
    let host = format!(r"{label}(?:\.{label}){{0,3}}");
    let v4 = format!(r"{byte}(?:\.{byte}){{3}}");
    let hex = "[0-9A-Fa-f]{1,4}";
    let pattern = match name {
        "date" => day,
        "time" => time.into(),
        "date-time" => format!("{day}T{time}"),
        "duration" => {
            r"P(?:\d{1,9}W|\d{1,9}D(?:T\d{1,9}H)?|T(?:\d{1,9}H(?:\d{1,9}M(?:\d{1,9}S)?)?|\d{1,9}M(?:\d{1,9}S)?|\d{1,9}S)|\d{1,9}Y(?:\d{1,9}M(?:\d{1,9}D)?)?|\d{1,9}M(?:\d{1,9}D)?)".into()
        }
        "email" => {
            let word = "[A-Za-z0-9_+-]+";
            format!(r"{word}(?:\.{word})*@{host}")
        }
        "hostname" => host,
        "ipv4" => v4,
        "ipv6" => {
            // All eight groups, or `::` in place of those that are zero.
            let mut ways = vec![format!("(?:{hex}:){{7}}{hex}")];
            for left in 0..=6 {
                let start = match left {
                    0 => String::new(),
                    n => format!("{hex}(?::{hex}){{{}}}", n - 1),
                };
                let rest = 6 - left;
                ways.push(match rest {
                    0 => format!("{start}::(?:{hex})?"),
                    n => format!("{start}::(?:{hex}(?::{hex}){{0,{n}}})?"),
                });
            }
            ways.join("|")
        }
        "uuid" => "[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}".into(),
        "uri" => {
            let part = r"(?:[A-Za-z0-9._~!$&'()*+,;=:@/-]|%[0-9A-Fa-f]{2})*";
            format!(r"[A-Za-z][A-Za-z0-9+.-]*://{host}(?::\d{{1,5}})?(?:/{part}(?:\?{part})?(?:#{part})?)?")
        }
        _ => return None,
    };
    Some(format!("^(?:{pattern})$"))
}
