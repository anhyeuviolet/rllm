//! The calls of tools as Qwen4 writes them, as a program:
//!
//! ```text
//! <tool_call>
//! <function=NAME>
//! <parameter=KEY>
//! VALUE
//! </parameter>
//! </function>
//! </tool_call>
//! ```
//!
//! `<tool_call>` and `</tool_call>` are control tokens. A value is no JSON where it is a string:
//! it stands there as it is, and the reader of the calls (`parser/qwen4.rs` of the server, as
//! `coerce_to_schema_type` of vLLM) finds out from the types of the parameter what it is. So a
//! parameter that may be a string or something else must not be written in a way that reads as a
//! value of the other kind that the schema does not allow.
use super::{
    Grammar, Refused,
    dfa::{Dfa, Form, MARKS, NoDfa},
    limits::{MAX_DEPTH, MAX_STATES, MAX_WIDTH},
    meter::Meter,
    program::{Bad, NO_LIMIT, Node},
    schema::{self, ANY, Compiler, Kind, Made, Says, asks, written},
};
use serde_json::{Map, Value, json};
use std::{collections::HashSet, rc::Rc, sync::OnceLock};

/// The control tokens around a call.
#[derive(Debug, Clone, Copy)]
pub struct CallTokens {
    pub open: u32,
    pub close: u32,
}

/// The calls that an answer has to be.
pub struct Calls<'a> {
    /// In the OpenAI form. The first tool of a name counts, as it does for the reader.
    pub tools: &'a [Value],
    /// Only this one.
    pub only: Option<&'a str>,
    /// More than one call may come, one after the other.
    pub many: bool,
    pub tokens: CallTokens,
    /// A schema of the request that the answer does not follow, but that has to be right. All of
    /// a request is made within the limits of one grammar.
    pub beside: Option<&'a Value>,
}

const MAX_REFS: usize = 32;

impl<'a> Calls<'a> {
    /// The grammar of these calls, and what the reader needs to know of the tools to give every
    /// value the type that the schema means: a list like `tools`, with plain types. `or`: the
    /// answer may instead be JSON that fits this schema. Both have to be possible then: which of
    /// them it is, is not decided here.
    pub fn grammar(&self, or: Option<&'a Value>) -> Result<(Grammar, Vec<Value>), Refused> {
        let meter = Rc::new(Meter::new());
        if let Some(schema) = self.beside {
            schema::json(schema, meter.clone())?;
        }
        let mut c = Compiler::new(or.unwrap_or(&ANY), "#", meter)?;
        let mut starts = Vec::new();
        if let Some(schema) = or {
            starts.push(c.value(schema, c.end, 0)?);
            c.rest()?;
        }
        // From here on JSON is the value of a parameter.
        c.form = Form::Call;
        let again = c.program.hole();
        let again = c.ok(again)?;
        let close = |next| Node::Token {
            id: self.tokens.close,
            next,
        };
        let close = match self.many {
            true => c.add(close(again))?,
            false => c.add(close(c.end))?,
        };
        let close = c.text("</function>\n", close)?;
        let mut names: HashSet<&str> = HashSet::new();
        let (mut ways, mut types) = (Vec::new(), Vec::new());
        for (i, tool) in self.tools.iter().enumerate() {
            let place = format!("tools[{i}]");
            let function = tool.get("function").unwrap_or(tool);
            let name = function.get("name").and_then(Value::as_str);
            let Some(name) = name else {
                return refuse(&place, "a tool needs a name");
            };
            if self.only.is_some_and(|only| only != name) || !names.insert(name) {
                continue;
            }
            if names.len() > MAX_WIDTH {
                return refuse("tools", format!("more than {MAX_WIDTH} tools to call"));
            }
            if !plain(name) {
                return refuse(
                    &place,
                    format!("the name {name:?} cannot be written in a call"),
                );
            }
            let schema = function.get("parameters").filter(|p| !p.is_null());
            let schema = schema.unwrap_or(&NOTHING);
            c.turn_to(schema, format!("tools[{i}].function.parameters#"))?;
            let mut of = Map::new();
            let fields = c.parameters(schema, close, &mut of)?;
            c.rest()?;
            ways.push(c.text(&format!("{name}>\n"), fields)?);
            types.push(json!({"type": "function", "function": {"name": name,
                "parameters": {"type": "object", "properties": of}}}));
        }
        if ways.is_empty() {
            return refuse("tools", "there is no tool to call");
        }
        let ways = c.either(&ways)?;
        let function = c.text("\n<function=", ways)?;
        let open = c.add(Node::Token {
            id: self.tokens.open,
            next: function,
        })?;
        c.program.fill(again, [open, c.end]);
        starts.push(open);
        let start = c.either(&starts)?;
        let grammar = c.finish(start)?;
        if or.is_some() {
            // What nothing fits is left out of a choice without a word.
            for (&one, place) in starts.iter().zip(["#", "tools"]) {
                if grammar.program.need[one as usize] > MAX_DEPTH {
                    return Err(schema::refused_whole(place, Bad::Empty));
                }
            }
        }
        Ok((grammar, types))
    }
}

static NOTHING: Value = Value::Null;

fn refuse<T>(at: &str, why: impl Into<String>) -> Made<T> {
    Err(Refused::new(at, &why.into()))
}

/// Whether the name of a tool or a parameter reads back as itself.
fn plain(name: &str) -> bool {
    let trimmed = name.trim_matches(|c: char| c.is_whitespace() || c.is_control());
    !name.is_empty() && trimmed == name && !name.contains(['<', '>', '\n'])
}

/// One kind of value that a parameter may have.
struct Leaf<'a> {
    kind: Kind,
    what: What<'a>,
}
enum What<'a> {
    Free,
    Object(&'a Map<String, Value>),
    Values(Vec<&'a Value>),
}

impl Leaf<'_> {
    /// Whether every value of its kind fits.
    fn free(&self) -> bool {
        match &self.what {
            What::Free => true,
            What::Object(_) if matches!(self.kind, Kind::Null | Kind::Boolean) => true,
            What::Object(o) => !o.keys().any(|key| asks(key)),
            What::Values(_) => false,
        }
    }
}

impl<'a> Compiler<'a> {
    /// The parameters of a tool from `<parameter=` to before `</function>`, then `next`. `types`
    /// gets the types of each.
    fn parameters(
        &mut self,
        schema: &'a Value,
        next: u32,
        types: &mut Map<String, Value>,
    ) -> Made<u32> {
        if schema.is_null() || schema.as_object().is_some_and(Map::is_empty) {
            return Ok(next);
        }
        let mut schema = schema;
        let mut says = self.look(schema)?;
        for _ in 0..MAX_REFS {
            let Says::Ref(to) = says else { break };
            schema = self.resolve(to)?;
            says = self.look(schema)?;
        }
        let o = match says {
            Says::Kinds(kinds, o) if kinds[..] == [Kind::Object] => o,
            _ => return self.refuse("the parameters of a tool must be an object"),
        };
        let fields = self.fields(o)?;
        let mut after = next;
        if let Some(others) = fields.others {
            let string = match self.look(others)? {
                Says::Anything => true,
                Says::Kinds(kinds, o) => {
                    let what = What::Object(o);
                    let kind = Kind::String;
                    kinds[..] == [kind] && Leaf { kind, what }.free()
                }
                _ => false,
            };
            if !string {
                let why = "`additionalProperties` of a tool may only be false, true or free strings: \
                           the reader of a call takes a parameter it does not know for a string";
                return self.refuse(why);
            }
            after = self.other_parameters(&fields.listed, next)?;
        }
        for (name, schema, required) in fields.listed.into_iter().rev() {
            if !plain(name) {
                return self.refuse(format!("the name {name:?} cannot be written in a call"));
            }
            let step = format!("properties/{}", name.replace('~', "~0").replace('/', "~1"));
            let this = self.below(step, |c| {
                let mut leaves = Vec::new();
                c.leaves(schema, &mut leaves, 0)?;
                let values = leaves.iter().map(|leaf| match &leaf.what {
                    What::Values(values) => values.len(),
                    _ => 0,
                });
                let held = values.sum::<usize>() * size_of::<&Value>();
                let mut names: Vec<&str> = Vec::new();
                for leaf in &leaves {
                    if !names.contains(&leaf.kind.name()) {
                        names.push(leaf.kind.name());
                    }
                }
                types.insert(name.into(), json!({"type": names}));
                let made = c.parameter(leaves, after);
                c.meter.free(held);
                made
            })?;
            let this = self.text(&format!("<parameter={name}>\n"), this)?;
            after = match required {
                true => this,
                false => self.either(&[this, after])?,
            };
        }
        Ok(after)
    }

    /// Parameters that are not listed: any more of them, each a string, then `next`.
    fn other_parameters(&mut self, listed: &[(&str, &Value, bool)], next: u32) -> Made<u32> {
        const LONGEST: usize = 64;
        let made = self.program.hole();
        let again = self.ok(made)?;
        let value = self.raw(&Map::new(), again)?;
        let mut names: Vec<&[u8]> = listed.iter().map(|f| f.0.as_bytes()).collect();
        self.spend(self.meter.work(16 * names.len()))?;
        names.sort_unstable();
        // The name so far as a range of those listed that begin so, none once it differs.
        let key = Dfa::explore(
            (0, names.len(), 0),
            MAX_STATES,
            &self.meter,
            |_| 0,
            |&(from, to, depth), out| {
                // Two searches for each byte.
                self.meter.work(1000)?;
                let taken = from < to && names[from].len() == depth;
                let from = from + usize::from(taken);
                for byte in (0..128u8).filter(|b| b.is_ascii_alphanumeric() || b"_.-".contains(b)) {
                    if depth < LONGEST {
                        let low = names[from..to].partition_point(|n| n[depth] < byte);
                        let high = names[from..to].partition_point(|n| n[depth] <= byte);
                        let same = match low < high {
                            true => (from + low, from + high),
                            false => (0, 0),
                        };
                        out.push((byte, byte, (same.0, same.1, depth + 1)));
                    }
                }
                Ok(depth > 0 && !taken)
            },
        );
        let end = self.text(">\n", value)?;
        let key = match key {
            Ok(key) => self.automaton(key, end)?,
            Err(_) => return self.refuse("too many parameters"),
        };
        let this = self.text("<parameter=", key)?;
        self.program.fill(again, [this, next]);
        Ok(again)
    }

    /// The kinds of value that `schema` allows, in its order. What says nothing is a string, as
    /// it is for the reader.
    fn leaves(&mut self, schema: &'a Value, out: &mut Vec<Leaf<'a>>, depth: usize) -> Made<()> {
        if depth > MAX_REFS {
            return self.refuse("too many steps of `$ref`, `anyOf` or `oneOf` to a type");
        }
        // The same schema may be named again and again, so they are counted and not only the
        // schemas. More of them would be too many ways to go on.
        if out.len() > MAX_WIDTH {
            return self.refuse(format!("more than {MAX_WIDTH} kinds of value"));
        }
        match self.look(schema)? {
            Says::Anything => out.push(Leaf {
                kind: Kind::String,
                what: What::Free,
            }),
            Says::Nothing => {}
            Says::Ref(to) => self.leaves(self.resolve(to)?, out, depth + 1)?,
            Says::Union(key, all) => {
                for (i, one) in all.iter().enumerate() {
                    self.below(format!("{key}/{i}"), |c| c.leaves(one, out, depth + 1))?;
                }
            }
            Says::Values(values) => {
                self.spend(self.meter.hold(size_of_val(&values[..])))?;
                // Where the values of a kind are, looked for once and not for each of them.
                let mut places: Vec<(Kind, usize)> = Vec::new();
                for (at, leaf) in out.iter().enumerate() {
                    if matches!(leaf.what, What::Values(_)) {
                        places.push((leaf.kind, at));
                    }
                }
                for value in values {
                    let kind = Kind::of(value);
                    let at = match places.iter().find(|place| place.0 == kind) {
                        Some(&(_, at)) => at,
                        None => {
                            places.push((kind, out.len()));
                            let what = What::Values(Vec::new());
                            out.push(Leaf { kind, what });
                            out.len() - 1
                        }
                    };
                    if let What::Values(all) = &mut out[at].what {
                        all.push(value);
                    }
                }
            }
            Says::Kinds(kinds, o) => out.extend(kinds.into_iter().map(|kind| Leaf {
                kind,
                what: What::Object(o),
            })),
        }
        Ok(())
    }

    /// The value of a parameter with its `</parameter>`, then `next`.
    fn parameter(&mut self, leaves: Vec<Leaf<'a>>, next: u32) -> Made<u32> {
        let string = |leaf: &&Leaf| leaf.kind == Kind::String;
        let others = || leaves.iter().filter(|leaf| !string(leaf));
        // Then the text of a string could read as a value that does not fit.
        let nested = |leaf: &Leaf| matches!(leaf.kind, Kind::Array | Kind::Object);
        let guarded = others().any(|leaf| nested(leaf) || !leaf.free());
        let mut ways = Vec::new();
        let end = "\n</parameter>\n";
        for leaf in &leaves {
            let way = match (&leaf.what, leaf.kind) {
                (What::Free, _) if guarded => self.guarded(next)?,
                (What::Free, _) => self.raw(&Map::new(), next)?,
                (What::Object(o), Kind::String) if guarded => {
                    if !leaf.free() {
                        let why = "a string with a limit beside another kind of value with one: \
                                   a call does not tell them apart";
                        return self.refuse(why);
                    }
                    self.guarded(next)?
                }
                (What::Object(o), Kind::String) => self.raw(o, next)?,
                (What::Values(values), Kind::String) => {
                    let texts = || values.iter().filter_map(|v| v.as_str());
                    for text in texts() {
                        self.spend(self.meter.work(1 + text.len()))?;
                        if MARKS.iter().any(|mark| text.contains(mark)) {
                            return self.refuse(format!("{text:?} cannot be written in a call"));
                        }
                        if guarded && reads_as_json(text) {
                            return self.refuse(format!(
                                "a call does not tell the string {text:?} from another value"
                            ));
                        }
                    }
                    let texts = texts().map(|text| text.as_bytes().to_vec());
                    let end = self.text(end, next)?;
                    self.texts(texts, end)?
                }
                (What::Object(o), kind) => {
                    let end = self.text(end, next)?;
                    self.kind(kind, o, end, 0)?
                }
                (What::Values(values), _) => {
                    let form = self.form;
                    let texts = values.iter().map(|v| written(form, v));
                    let end = self.text(end, next)?;
                    self.texts(texts, end)?
                }
            };
            ways.push(way);
        }
        self.either(&ways)
    }

    /// A string as it is.
    fn raw(&mut self, o: &Map<String, Value>, next: u32) -> Made<u32> {
        // The newline before the mark is the string's to write.
        let end = self.text("</parameter>\n", next)?;
        self.string(o, Form::Raw, end)
    }

    /// Any string that the reader cannot take for another value: it begins like none, and is not
    /// one of the three words.
    fn guarded(&mut self, next: u32) -> Made<u32> {
        let end = self.text("</parameter>\n", next)?;
        let rest = self.add(Node::Free {
            form: Form::Raw,
            min: 0,
            max: NO_LIMIT,
            next: end,
        })?;
        // The same for every parameter.
        static GUARDS: OnceLock<[Dfa; 2]> = OnceLock::new();
        let made = GUARDS.get_or_init(|| guards().expect("they are a few states"));
        let [shown, short] = made.clone();
        let shown = self.automaton(shown, rest)?;
        let end = self.text("\n</parameter>\n", next)?;
        let short = self.automaton(short, end)?;
        self.either(&[shown, short])
    }
}

const WORDS: [&str; 3] = ["true", "false", "null"];

/// Whether the reader could take `text` for JSON or for a number.
fn reads_as_json(text: &str) -> bool {
    let text = text.trim();
    let first = text.chars().next();
    first.is_some_and(|c| c.is_ascii_digit() || "[{\"+-.".contains(c))
        || WORDS.iter().any(|word| text.eq_ignore_ascii_case(word))
}

/// Two parts of the texts that are no JSON and no number. The first: the start of one up to the
/// character that shows it. The second: those that end before, a letter or two of a word. In any
/// case of the letters: the reader takes `True` for true.
fn guards() -> Result<[Dfa; 2], NoDfa> {
    #[derive(Clone, PartialEq, Eq, Hash)]
    enum So {
        /// The words of which it is so many letters: 0 to 2 in [`WORDS`].
        Of(Vec<usize>, usize),
        Shown,
        /// The first bytes of a character that shows it: the range of the next one, and how many
        /// come after that.
        Within(u8, u8, u8),
    }
    let (start, meter) = (So::Of((0..WORDS.len()).collect(), 0), &Meter::new());
    let letters = |words: &[usize], depth: usize, byte: u8| -> Vec<usize> {
        let byte = Some(byte.to_ascii_lowercase());
        let is = |&word: &usize| WORDS[word].as_bytes().get(depth).copied() == byte;
        words.iter().copied().filter(is).collect()
    };
    let whole = |words: &[usize], depth: usize| words.iter().any(|&w| WORDS[w].len() == depth);
    let shown = Dfa::explore(
        start.clone(),
        100,
        meter,
        |_| 0,
        |so, out| {
            let (words, depth) = match so {
                So::Shown => return Ok(true),
                So::Within(low, high, more) => {
                    let next = match more {
                        0 => So::Shown,
                        more => So::Within(0x80, 0xbf, more - 1),
                    };
                    out.push((*low, *high, next));
                    return Ok(false);
                }
                So::Of(words, depth) => (words, *depth),
            };
            // `<` could begin a mark.
            for byte in (0..0x7f_u8).filter(|&b| b != b'<') {
                let of = letters(words, depth, byte);
                let blank = byte <= b' ';
                let never = depth == 0 && (byte.is_ascii_digit() || b"[{\"+-.".contains(&byte));
                if !of.is_empty() {
                    out.push((byte, byte, So::Of(of, depth + 1)));
                } else if blank && whole(words, depth) {
                    // The reader trims it: still the word.
                    out.push((byte, byte, so.clone()));
                } else if !never && !(blank && depth == 0) {
                    out.push((byte, byte, So::Shown));
                }
            }
            // Characters outside ASCII but for the blanks, which are in C2, E1 9A, E2 80, E2 81 and
            // E3 80.
            for (first, last, low, high, more) in [
                (0xc3, 0xdf, 0x80, 0xbf, 0),
                (0xe1, 0xe1, 0xb8, 0xbf, 1),
                (0xe2, 0xe2, 0x82, 0xbf, 1),
                (0xe3, 0xe3, 0x81, 0xbf, 1),
                (0xe4, 0xec, 0x80, 0xbf, 1),
                (0xf0, 0xf0, 0x90, 0xbf, 2),
                (0xf1, 0xf3, 0x80, 0xbf, 2),
            ] {
                out.push((first, last, So::Within(low, high, more)));
            }
            Ok(false)
        },
    )?;
    let short = Dfa::explore(
        start,
        100,
        meter,
        |_| 0,
        |so, out| {
            let So::Of(words, depth) = so else {
                unreachable!("only words follow")
            };
            for byte in b'A'..=b'z' {
                let of = letters(words, *depth, byte);
                if !of.is_empty() {
                    out.push((byte, byte, So::Of(of, depth + 1)));
                }
            }
            Ok(!whole(words, *depth))
        },
    )?;
    Ok([shown, short])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_guarded_string_reads_as_no_other_value() {
        let [shown, short] = guards().unwrap();
        let fits = |text: &str| {
            let end = |dfa: &Dfa| text.bytes().try_fold(0, |s, b| dfa.step(s, b));
            // After what shows it anything may come.
            let mut state = Some(0);
            let shows = text.bytes().any(|b| {
                state = state.and_then(|s| shown.step(s, b));
                state.is_some_and(|s| shown.accepts(s))
            });
            shows || end(&short).is_some_and(|s| short.accepts(s))
        };
        for text in [
            "a",
            "",
            "n",
            "F",
            "nul",
            "nulls",
            "truex",
            "Hà Nội",
            "ệ",
            "🙂",
            "n x",
            "t\n",
            "€5",
            "あ",
            "/a/b",
            "(1)",
            "*.rs",
            "漢",
            "no",
            "Trước",
            "=1",
        ] {
            assert!(fits(text), "{text:?}");
            assert!(!reads_as_json(text), "{text:?}");
        }
        for text in [
            "true", "True", "null", "null ", "5", "-1", "+1", ".5", "[1]", "{}", "\"a\"", " 5",
            "\u{a0}5",
        ] {
            assert!(!fits(text), "{text:?}");
        }
    }
}
