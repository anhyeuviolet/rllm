//! Answers that a request wants in a form: `response_format`, and a `tool_choice` that asks for a
//! call.
//!
//! Everything that takes time happens while the request is read, beside the HTTP threads: the
//! grammar is made there, or refused. The engine thread only asks a [`Follow`] for the next mask.
use crate::{
    App,
    error::ApiError,
    metrics::Metrics,
    parser::is_space,
    policy,
    request::{Fields, building},
};
use rllm_runtime::{Result, RuntimeError};
use rllm_text::{
    constrain::{CallTokens, Calls, Grammar, Matcher, Refused, small},
    mask::TokenMask,
    tokenizer::Tokenizer,
};
use serde_json::{Map, Value};
use std::{
    sync::{Arc, atomic::Ordering::Relaxed},
    time::Instant,
};

/// The form that an answer has to have.
#[derive(Clone)]
pub struct Form {
    /// At the start of an answer, with its first mask found.
    start: Matcher,
    /// Where the answer is calls or JSON, whichever the model wants.
    either: Option<Either>,
}

/// What [`Words`] needs to know.
#[derive(Clone)]
struct Either {
    /// `<tool_call>`.
    call: u32,
    note: Note,
}

/// What the model gets to read once it has chosen JSON: the schema. Nothing else tells it what the
/// JSON has to say, and an answer that only fits is right less often.
///
/// Not in the prompt: a model that knows there that JSON is wanted calls tools for no reason. Its
/// tokens take a step of the engine each, and count for `max_tokens`. So it is empty where it would
/// be long, or more than a small part of what the answer may take.
#[derive(Clone, Default)]
pub struct Note {
    pub tokens: Arc<[u32]>,
    /// The length of its text.
    pub bytes: usize,
}

impl Note {
    const LONGEST: usize = 1000;
    /// The part of `max_tokens`: one in so many.
    const PART: usize = 4;

    fn new(tokenizer: &Tokenizer, schema: &Value, max_tokens: usize) -> Self {
        let longest = Self::LONGEST.min(max_tokens / Self::PART);
        let text = format!("\n\nThe answer as JSON that follows this JSON Schema:\n{schema}\n\n");
        // So long that it cannot be few enough tokens.
        if text.len() > 16 * Self::LONGEST || longest == 0 {
            return Self::default();
        }
        match tokenizer.encode(&text, false) {
            Ok(tokens) if tokens.len() <= longest => Self {
                tokens: tokens.into(),
                bytes: text.len(),
            },
            _ => Self::default(),
        }
    }
}

/// What `response_format` and its like ask for, but for `text`, which asks for nothing.
pub enum Format {
    Object,
    /// And the field that holds the schema, for what is said of it.
    Schema(Value, &'static str),
}

impl Format {
    /// What is wrong with its schema.
    fn refused(at: &str, refused: &Refused) -> ApiError {
        let field = at.trim_end_matches(".schema");
        let field = field.trim_end_matches(".json_schema");
        ApiError::bad_request(format!("`{at}` is not supported {refused}")).at(field)
    }
}

/// `tool_choice`, in every interface.
#[derive(Debug, Clone, PartialEq)]
pub enum Choice {
    Auto,
    None,
    /// At least one call, of any tool.
    Required,
    /// One call of this tool.
    Named(String),
}

impl Choice {
    /// Whether the answer has to be a call.
    pub fn forces(&self) -> bool {
        matches!(self, Self::Required | Self::Named(_))
    }

    /// Calls that the client gets. `parallel`: whether it takes several.
    pub fn most_calls(&self, tools: &[Value], parallel: bool) -> usize {
        match self {
            // As in vLLM, the model sees the tools also with "none", but a call it makes is
            // dropped.
            _ if tools.is_empty() => 0,
            Self::None => 0,
            Self::Named(_) => 1,
            _ if parallel => usize::MAX,
            _ => 1,
        }
    }

    /// Fails where no such call can be made, with the words of vLLM.
    pub fn check(&self, tools: &[Value]) -> std::result::Result<(), ApiError> {
        let refuse = |message: String| Err(ApiError::bad_request(message).at("tool_choice"));
        if self.forces() && tools.is_empty() {
            return refuse("When using `tool_choice`, `tools` must be set.".into());
        }
        if let Self::Named(name) = self
            && !tools.iter().any(|tool| name_of(tool) == Some(name))
        {
            return refuse(format!(
                "The tool `{name}` specified in `tool_choice` does not match any of the specified \
                 `tools`"
            ));
        }
        Ok(())
    }

    /// `tool_choice` of the OpenAI interfaces.
    pub fn openai(value: Option<Value>, on: bool) -> std::result::Result<Self, ApiError> {
        let refuse = |message: &str| Err(ApiError::bad_request(message).at("tool_choice"));
        let value = match value {
            None => return Ok(Self::Auto),
            Some(value) => value,
        };
        match value.as_str() {
            Some("auto") => return Ok(Self::Auto),
            Some("none") => return Ok(Self::None),
            _ if !on => return refuse("`tool_choice` may only be \"auto\" or \"none\""),
            Some("required") => return Ok(Self::Required),
            _ => {}
        }
        let name = value["function"]["name"].as_str();
        match name.filter(|name| !name.is_empty() && value["type"] == "function") {
            Some(name) => Ok(Self::Named(name.into())),
            None => refuse(
                "`tool_choice` may be \"auto\", \"none\", \"required\" or \
                 {\"type\": \"function\", \"function\": {\"name\": \"my_function\"}}",
            ),
        }
    }
}

/// Says whether the model has what it takes to steer its draws. If not, requests that ask for a
/// form or for [`crate::extras::Extras`] are refused from now on, and all others are served.
pub fn prepared(metrics: &Metrics, made: Result<()>) {
    if let Err(why) = made {
        eprintln!(
            "answers in a form and the like: refused with a 503, everything else is served: {why}"
        );
        let _ = metrics.unsteered.set(());
    }
}

/// Fails where [`prepared`] did.
pub(crate) fn available(app: &App) -> std::result::Result<(), ApiError> {
    match app.metrics.unsteered.get() {
        None => Ok(()),
        Some(()) => Err(ApiError::unavailable(
            "this server cannot steer what the model writes (`response_format`, a `tool_choice` \
             that asks for a call, `logprobs`, penalties, a limit of the reasoning): it could not \
             prepare the card for it, its log says why. Requests without them are served",
        )),
    }
}

/// The name of a tool in the OpenAI form.
fn name_of(tool: &Value) -> Option<&str> {
    tool.get("function").unwrap_or(tool).get("name")?.as_str()
}

/// Takes `response_format`. Without `on` it is left where it is, for [`crate::policy::leftover`]
/// to refuse as before.
pub fn response_format(
    app: &App,
    fields: &mut Fields,
) -> std::result::Result<Option<Format>, ApiError> {
    if !app.config.constrain {
        return Ok(None);
    }
    const AT: &str = "response_format";
    let Some(format) = fields.take::<Map<String, Value>>(AT)? else {
        return Ok(None);
    };
    let mut format = Fields::of(format, AT);
    let found = match format.require::<String>("type")?.as_str() {
        "text" => None,
        "json_object" => Some(Format::Object),
        "json_schema" => {
            let inner = format.require::<Map<String, Value>>("json_schema")?;
            let mut inner = Fields::of(inner, "response_format.json_schema");
            // Only names for the model, which does not see them.
            inner.require::<String>("name")?;
            inner.take::<String>("description")?;
            // The answer fits the schema with and without it, as in vLLM.
            inner.take::<bool>("strict")?;
            let schema = inner.require::<Value>("schema")?;
            inner.finish(app)?;
            Some(Format::Schema(schema, "response_format.json_schema.schema"))
        }
        other => {
            let message = format!(
                "`response_format.type` {other:?} is not supported, only \"text\", \
                 \"json_object\" and \"json_schema\""
            );
            return Err(ApiError::bad_request(message).at(AT));
        }
    };
    format.take::<Value>("json_schema")?;
    format.finish(app)?;
    Ok(found)
}

/// Judges `text.format` of `/v1/responses`, which has the fields of the schema in one object with
/// its type. Without [`crate::Config::constrain`] only text is taken, as before.
pub fn text_format(
    app: &App,
    format: Option<Value>,
) -> std::result::Result<Option<Format>, ApiError> {
    const AT: &str = "text.format";
    let format = match format {
        None => return Ok(None),
        Some(format) if format["type"] == "text" => return Ok(None),
        Some(Value::Object(format)) if app.config.constrain => format,
        Some(_) => {
            let types = match app.config.constrain {
                true => "the types \"text\", \"json_object\" and \"json_schema\"",
                false => "the type \"text\"",
            };
            let message = format!("`text.format` may only have {types}");
            return Err(ApiError::bad_request(message).at(AT));
        }
    };
    let mut format = Fields::of(format, AT);
    let found = match format.require::<String>("type")?.as_str() {
        "json_object" => Format::Object,
        "json_schema" => {
            // As in `response_format`.
            format.require::<String>("name")?;
            format.take::<String>("description")?;
            format.take::<bool>("strict")?;
            Format::Schema(format.require::<Value>("schema")?, "text.format.schema")
        }
        other => {
            let message = format!(
                "`text.format.type` {other:?} is not supported, only \"text\", \"json_object\" \
                 and \"json_schema\""
            );
            return Err(ApiError::bad_request(message).at(AT));
        }
    };
    format.finish(app)?;
    Ok(Some(found))
}

impl Form {
    fn new(app: &App, grammar: Grammar, either: Option<Either>) -> Self {
        Self {
            start: Matcher::ready(Arc::new(grammar), app.tokenizer.vocabulary().clone()),
            either,
        }
    }

    /// Set where the answer is calls or JSON, whichever the model wants. It writes words before
    /// either then, which the reader of the answer has to hold
    /// ([`crate::parser::ModelParser::hold`]), and this note is between the words and the JSON.
    pub fn either(&self) -> Option<&Note> {
        self.either.as_ref().map(|either| &either.note)
    }

    /// The form of an answer without tools.
    pub fn of_format(
        app: &App,
        format: Option<Format>,
    ) -> std::result::Result<Option<Self>, ApiError> {
        let Some(format) = format else {
            return Ok(None);
        };
        available(app)?;
        if let Format::Schema(schema, at) = &format {
            small([schema]).map_err(|e| Format::refused(at, &e))?;
        }
        building(|| {
            let grammar = match format {
                Format::Object => Grammar::json_object(),
                Format::Schema(schema, at) => {
                    Grammar::json_schema(&schema).map_err(|e| Format::refused(at, &e))?
                }
            };
            Ok(Some(Self::new(app, grammar, None)))
        })
    }

    /// The form of an answer that may have calls. `tools` in the OpenAI form; the reader of the
    /// answer has to take them as they are afterwards ([`Calls::grammar`]).
    ///
    /// With a `choice` that asks for a call the answer is only calls, and `format` holds for a
    /// text that is not there, as in vLLM. With tools and "auto" it is calls or what `format` asks,
    /// see [`Words`].
    pub fn of_answer(
        app: &App,
        format: Option<Format>,
        choice: &Choice,
        tools: &mut Vec<Value>,
        parallel: bool,
        max_tokens: usize,
    ) -> std::result::Result<Option<Self>, ApiError> {
        choice.check(tools)?;
        let calls = choice.forces() || *choice == Choice::Auto && !tools.is_empty();
        if !calls || format.is_none() && !choice.forces() {
            return Self::of_format(app, format);
        }
        available(app)?;
        let special = |name| {
            let id = app.tokenizer.special(name);
            id.ok_or_else(|| ApiError::internal(format!("the tokenizer has no token {name}")))
        };
        let (schema, at) = match format {
            None => (None, ""),
            Some(Format::Object) => (Some(serde_json::json!({"type": "object"})), ""),
            Some(Format::Schema(schema, at)) => (Some(schema), at),
        };
        // Also where it does not matter: what is wrong with it is wrong.
        let (or, beside) = match choice.forces() {
            true => (None, schema.as_ref()),
            false => (schema.as_ref(), None),
        };
        let of_tools = |e: &Refused| {
            let message = format!("the tools cannot be held to their parameters: {e}");
            ApiError::bad_request(message).at("tools")
        };
        // The schema first and alone, as it is read first below: what is too large by itself is
        // not a fault of the tools.
        small(&schema).map_err(|e| Format::refused(at, &e))?;
        small(schema.iter().chain(tools.iter())).map_err(|e| of_tools(&e))?;
        let calls = Calls {
            beside,
            tools,
            only: match choice {
                Choice::Named(name) => Some(name),
                _ => None,
            },
            many: choice.most_calls(tools, parallel) > 1,
            tokens: CallTokens {
                open: special("<tool_call>")?,
                close: special("</tool_call>")?,
            },
        };
        let (form, types) = building(|| {
            let begun = Instant::now();
            let (grammar, types) = calls.grammar(or).map_err(|e| {
                // Places in the tools begin with their name, those in the schema with a `#`.
                if e.at.starts_with('#') {
                    return Format::refused(at, &e);
                }
                // Where all of it together is refused, that is said of the last tool. It may be
                // the schema alone. Looked at only if both tries are within the time of one.
                if let Some(schema) = or
                    && e.at.ends_with('#')
                    && begun.elapsed() < policy::BUILD_AGAIN
                    && let Err(own) = Grammar::json_schema(schema)
                {
                    return Format::refused(at, &own);
                }
                of_tools(&e)
            })?;
            let either = or.map(|schema| Either {
                call: calls.tokens.open,
                note: Note::new(&app.tokenizer, schema, max_tokens),
            });
            Ok((Self::new(app, grammar, either), types))
        })?;
        *tools = types;
        Ok(Some(form))
    }

    /// Follows an answer of this form. `thinking`: it starts inside the reasoning, which has none.
    pub(crate) fn follow(
        &self,
        tokenizer: &Arc<Tokenizer>,
        ends: &Arc<[u32]>,
        thinking: bool,
        metrics: &Arc<Metrics>,
    ) -> Follow {
        let think_end = tokenizer.special("</think>");
        let v = tokenizer.vocabulary();
        let words = self.either.as_ref().zip(think_end).map(|(either, turn)| {
            let call = either.call;
            let mut mask = TokenMask::before(v.ordinary(), v.size());
            ends.iter().chain([&call]).for_each(|&id| mask.allow(id));
            let mut only = TokenMask::none(v.size());
            only.allow(turn);
            Words {
                call,
                turn,
                ends: ends.clone(),
                note: either.note.tokens.clone(),
                mask: Arc::new(mask),
                only: Arc::new(only),
                first: Some(Vec::new()),
                over: false,
            }
        });
        Follow {
            matcher: self.start.clone().ending_with(ends.clone()),
            tokenizer: tokenizer.clone(),
            metrics: metrics.clone(),
            drawn: None,
            words,
            note: None,
            no_call: None,
            thinking: think_end.filter(|_| thinking).map(|end| {
                // Nothing but its end leads out of the reasoning: a token that ends the answer
                // would leave it without its form, and `<tool_call>` begins a call that nothing
                // holds to one.
                let mut mask = TokenMask::before(v.ordinary(), v.size());
                mask.allow(end);
                (end, Arc::new(mask))
            }),
        }
    }
}

/// The words before calls or JSON.
///
/// Which of the two an answer is only the model knows, and it shows late: it likes to say what it
/// is about to do before it calls a tool, and an answer begins with words too. A form right after
/// the reasoning would let neither come, and what is left to the model there is mostly a call, also
/// where it has nothing left to look up. So it writes as it likes, until
///
/// - `<tool_call>`: the words are what it says before the call, and the calls follow their form.
/// - the end of its answer. That is not taken: a `</think>` comes
///   [instead](rllm_runtime::steer::Steer::instead), so that the words read as reasoning, to the
///   model and to the client, then a [`Note`], and then the JSON.
/// - the first letters of JSON ([`JSON_BEGINS`]): it would only write it twice, so `</think>` is
///   next, and the letters are dropped.
///
/// A limit of the reasoning (`thinking_token_budget`) does not count these words: it ends what the
/// model thinks before them, and they are as long as an answer is.
struct Words {
    /// `<tool_call>` and `</think>`.
    call: u32,
    turn: u32,
    ends: Arc<[u32]>,
    note: Arc<[u32]>,
    /// Ordinary tokens, `call` and `ends`.
    mask: Arc<TokenMask>,
    /// `turn` alone.
    only: Arc<TokenMask>,
    /// Their first bytes after the blanks, as long as they may still be how JSON begins.
    first: Option<Vec<u8>>,
    /// They began as JSON does: `turn` is next.
    over: bool,
}

/// How the JSON of an answer begins that nothing holds to a form, perhaps in a block of code. Not
/// `[` or `"`, with which words begin too: such JSON is written twice, the first one as reasoning.
pub(crate) const JSON_BEGINS: [&str; 2] = ["{", "```"];

/// One answer on its way through its form, on the engine thread.
pub(crate) struct Follow {
    matcher: Matcher,
    tokenizer: Arc<Tokenizer>,
    /// While the answer reasons: the token that ends it, and what may come before.
    thinking: Option<(u32, Arc<TokenMask>)>,
    /// After that, until the model has chosen between calls and JSON.
    words: Option<Words>,
    /// The model chose JSON: the tokens of the [`Note`] and how many of them came, until all have.
    note: Option<(Arc<[u32]>, usize)>,
    /// The model chose JSON: this `<tool_call>` may not come first any more.
    no_call: Option<u32>,
    /// The last token, until it is followed.
    drawn: Option<u32>,
    metrics: Arc<Metrics>,
}

impl Drop for Follow {
    fn drop(&mut self) {
        self.metrics
            .form_cuts
            .fetch_add(self.matcher.cut(), Relaxed);
        self.metrics
            .form_lost
            .fetch_add(self.matcher.lost(), Relaxed);
    }
}

/// The part of [`crate::extras::Steering`], the guide of the answer, that is its form.
impl Follow {
    /// The tokens that may come next. `work` as in [`rllm_runtime::steer::Guide::steer`].
    ///
    /// The last token is followed here and not where it is [`drawn`](Self::drawn), so that it
    /// comes out of the work that all answers of a step share, as the masks do.
    pub fn allowed(&mut self, work: &mut usize) -> Result<Arc<TokenMask>> {
        if let Some((_, mask)) = &self.thinking {
            return Ok(mask.clone());
        }
        if let Some(words) = &self.words {
            return Ok(match words.over {
                true => words.only.clone(),
                false => words.mask.clone(),
            });
        }
        if let Some((note, at)) = &self.note {
            let mut only = TokenMask::none(self.tokenizer.vocab_size());
            only.allow(note[*at]);
            return Ok(Arc::new(only));
        }
        if let Some(id) = self.drawn.take() {
            let invalid = |e: rllm_text::Error| RuntimeError::Invalid(e.0);
            let bytes = self.tokenizer.token_bytes(id).map_err(invalid)?;
            self.matcher.follow(id, bytes, work).map_err(invalid)?;
        }
        let mask = self.matcher.mask(work);
        Ok(match self.no_call.take() {
            None => mask,
            Some(call) => {
                let mut mask = Arc::unwrap_or_clone(mask);
                mask.forbid(call);
                Arc::new(mask)
            }
        })
    }

    /// [`rllm_runtime::steer::Steer::instead`] of the draw that [`Self::allowed`] is for.
    pub fn instead(&self) -> Option<(Arc<[u32]>, u32)> {
        let words = self.words.as_ref().filter(|_| self.thinking.is_none())?;
        Some((words.ends.clone(), words.turn))
    }

    /// Whether [`Self::allowed`] has to look for its mask.
    pub fn works(&self) -> bool {
        self.thinking.is_none() && self.words.is_none() && self.note.is_none()
    }

    /// Whether the next token is one of the [`Note`], which the model has no say in.
    pub fn notes(&self) -> bool {
        self.note.is_some()
    }

    /// The token that was drawn, one after each [`Self::allowed`].
    pub fn drawn(&mut self, id: u32) {
        match self.thinking {
            Some((end, _)) if id == end => self.thinking = None,
            Some(_) => {}
            None if self.words.as_ref().is_some_and(|words| id == words.turn) => {
                if let Some(words) = self.words.take() {
                    self.no_call = Some(words.call);
                    self.note = Some((words.note, 0)).filter(|(note, _)| !note.is_empty());
                }
            }
            None if self.words.as_ref().is_some_and(|words| id != words.call) => {
                let text = self.tokenizer.token_bytes(id).unwrap_or_default();
                if let Some(words) = &mut self.words
                    && let Some(first) = &mut words.first
                {
                    first.extend_from_slice(text);
                    let start = String::from_utf8_lossy(first);
                    let start = start.trim_start_matches(is_space);
                    words.over = JSON_BEGINS.iter().any(|begin| start.starts_with(begin));
                    if words.over || !JSON_BEGINS.iter().any(|begin| begin.starts_with(start)) {
                        words.first = None;
                    }
                }
            }
            None if self.note.is_some() => {
                self.note = self.note.take().map(|(note, at)| (note, at + 1));
                self.note = self.note.take().filter(|(note, at)| *at < note.len());
            }
            None => {
                self.words = None;
                let before = self.drawn.replace(id);
                debug_assert!(before.is_none(), "a token was drawn without a mask");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::extras::{Extras, Steering};
    use rllm_runtime::steer::{Guide, WORK};
    use rllm_text::scores::{Penalties, Penalty};
    use serde_json::json;
    use std::path::Path;

    /// What the engine reads of the guide of each kind of request: whether it needs a share of the
    /// work of the masks, where its steps are cut, and how long they may be.
    #[test]
    fn a_guide_says_what_it_needs() {
        let Some(dir) = std::env::var_os("RLLM_TOKENIZER") else {
            eprintln!("skipped: RLLM_TOKENIZER is not set");
            return;
        };
        let tokenizer = Arc::new(Tokenizer::load(Path::new(&dir)).unwrap());
        let think = tokenizer.special("<think>").unwrap();
        let close = tokenizer.special("</think>").unwrap();
        let grammar = Grammar::json_schema(&json!({"type": "integer"})).unwrap();
        let form = Form {
            start: Matcher::ready(Arc::new(grammar), tokenizer.vocabulary().clone()),
            either: None,
        };
        let guide = |inside: Option<bool>, logprobs: Option<usize>, thinking: Option<usize>| {
            let ends: Arc<[u32]> = Arc::new([]);
            let metrics = Arc::new(Metrics::default());
            let form = inside.map(|inside| form.follow(&tokenizer, &ends, inside, &metrics));
            let extras = Extras {
                logprobs,
                thinking,
                ..Extras::default()
            };
            Steering::new(form, None, extras, &[think], &tokenizer).unwrap()
        };

        let mut limit = guide(None, None, Some(0));
        assert_eq!((limit.works(), limit.cut()), (false, Some(think)));
        assert_eq!(limit.room(), 1);
        limit.drawn(close).unwrap();
        // Over: nothing counts, however small it is.
        assert_eq!(limit.room(), usize::MAX);
        limit.drawn(think).unwrap();
        assert_eq!(limit.room(), 1);

        let scores = guide(None, Some(3), None);
        assert_eq!((scores.works(), scores.cut()), (false, None));

        let mut inside = guide(Some(true), None, Some(9));
        assert_eq!((inside.works(), inside.room()), (false, 1));
        inside.drawn(close).unwrap();
        assert!(inside.works());
        assert!(guide(Some(false), Some(3), None).works());
    }

    /// Calls or JSON: the model writes until it calls or wants to end, and only then has a form.
    #[test]
    fn with_calls_and_json_the_model_writes_until_it_chooses() {
        let Some(dir) = std::env::var_os("RLLM_TOKENIZER") else {
            eprintln!("skipped: RLLM_TOKENIZER is not set");
            return;
        };
        let tokenizer = Arc::new(Tokenizer::load(Path::new(&dir)).unwrap());
        let special = |name| tokenizer.special(name).unwrap();
        let (close, call) = (special("</think>"), special("<tool_call>"));
        let ends: Arc<[u32]> = [special("<|im_end|>"), special("<|endoftext|>")].into();
        let tools = [json!({"type": "function", "function": {"name": "now"}})];
        let calls = Calls {
            tools: &tools,
            only: None,
            many: true,
            tokens: CallTokens {
                open: call,
                close: special("</tool_call>"),
            },
            beside: None,
        };
        let schema = json!({"type": "object", "required": ["a"], "additionalProperties": false,
            "properties": {"a": {"type": "integer"}}});
        let (grammar, _) = calls.grammar(Some(&schema)).unwrap();
        let form = Form {
            start: Matcher::ready(Arc::new(grammar), tokenizer.vocabulary().clone()),
            either: Some(Either {
                call,
                note: Note::new(&tokenizer, &schema, 3000),
            }),
        };
        let note = form.either().unwrap().clone();
        let text = tokenizer.decode(&note.tokens).unwrap();
        assert!(text.contains(&schema.to_string()) && text.len() == note.bytes);
        // The schema comes after the choice, and nothing else can.
        let read = |follow: &mut Follow| {
            for &id in &*note.tokens {
                assert!(follow.notes() && !follow.works() && follow.instead().is_none());
                assert_eq!(
                    follow
                        .allowed(&mut WORK.clone())
                        .unwrap()
                        .ids()
                        .collect::<Vec<_>>(),
                    [id]
                );
                follow.drawn(id);
            }
            assert!(!follow.notes());
        };
        let long = json!({"type": "object", "description": "a b ".repeat(2000)});
        assert_eq!(Note::new(&tokenizer, &long, 1 << 20).tokens.len(), 0);
        let most = 4 * note.tokens.len();
        for (max_tokens, len) in [(most, note.tokens.len()), (most - 1, 0), (1, 0)] {
            assert_eq!(Note::new(&tokenizer, &schema, max_tokens).tokens.len(), len);
        }
        let metrics = Arc::new(Metrics::default());
        // What the model did not write is not held against it when it does.
        let penalty = Penalty {
            frequency: 1.,
            ..Penalty::NONE
        };
        let size = tokenizer.vocab_size();
        let follow = form.follow(&tokenizer, &ends, false, &metrics);
        let penalties = Penalties::new(penalty, &[], size);
        let extras = Extras::default();
        let mut guide =
            Steering::new(Some(follow), Some(penalties), extras, &[], &tokenizer).unwrap();
        let written = tokenizer.encode("{\"a\": 5}", false).unwrap();
        for &id in [close].iter().chain(&*note.tokens).chain(&written) {
            let steer = guide.steer(&mut WORK.clone()).unwrap();
            assert!(id == close || steer.allowed.unwrap().allows(id));
            guide.drawn(id).unwrap();
        }
        let mut row = vec![0.; size];
        let steer = guide.steer(&mut WORK.clone()).unwrap();
        steer.penalties.unwrap().borrow().apply(&mut row);
        let mut came: Vec<u32> = written.iter().copied().chain([close]).collect();
        came.sort_unstable();
        came.dedup();
        let counted = (0..size as u32).filter(|&id| row[id as usize] != 0.);
        assert_eq!(counted.collect::<Vec<_>>(), came);
        let mask = |follow: &mut Follow| follow.allowed(&mut WORK.clone()).unwrap();
        let write = |follow: &mut Follow, text: &str| {
            for id in tokenizer.encode(text, false).unwrap() {
                assert!(mask(follow).allows(id), "{text:?}");
                follow.drawn(id);
            }
        };
        let begun = |thinking: bool, text: &str| {
            let mut follow = form.follow(&tokenizer, &ends, thinking, &metrics);
            if thinking {
                write(&mut follow, "Hm.");
                let now = mask(&mut follow);
                assert!(now.allows(close) && !now.allows(call) && !now.allows(ends[0]));
                assert_eq!(follow.instead(), None);
                follow.drawn(close);
            }
            write(&mut follow, text);
            follow
        };
        for thinking in [true, false] {
            for text in ["", "\n\n", "\n\nI look at {it}.\n\n"] {
                // It calls: from there on the form of a call, and the end is the end.
                let mut follow = begun(thinking, text);
                let now = mask(&mut follow);
                assert!(now.allows(call) && now.allows(ends[0]) && now.allows(ends[1]));
                assert!(!now.allows(close) && !follow.works());
                assert_eq!(follow.instead(), Some((ends.clone(), close)));
                follow.drawn(call);
                assert!(follow.works() && follow.instead().is_none());
                write(&mut follow, "\n<function=now>\n</function>\n");
                assert_eq!(
                    mask(&mut follow).ids().collect::<Vec<_>>(),
                    [special("</tool_call>")]
                );
                follow.drawn(special("</tool_call>"));
                assert!(mask(&mut follow).allows(call) && mask(&mut follow).allows(ends[0]));

                // It wants to end: the JSON, and no call any more.
                let mut follow = begun(thinking, text);
                follow.drawn(close);
                read(&mut follow);
                assert!(follow.works() && follow.instead().is_none());
                let first = mask(&mut follow);
                assert!(!first.is_empty() && !first.allows(call) && !first.allows(ends[0]));
                write(&mut follow, "{\"a\": 5}");
                assert!(mask(&mut follow).allows(ends[0]) && !mask(&mut follow).allows(call));
            }
            // The JSON as the model writes it without a form is not written to its end.
            for text in ["{", "\n\n```", "\u{3000}```", "\n`", "\n\n[1]"] {
                let mut follow = begun(thinking, text);
                if text.ends_with(['`', ']']) && !text.ends_with("```") {
                    // Not yet, or never.
                    assert!(mask(&mut follow).allows(call), "{text:?}");
                    continue;
                }
                assert_eq!(mask(&mut follow).ids().collect::<Vec<_>>(), [close]);
                follow.drawn(close);
                read(&mut follow);
                write(&mut follow, "{\"a\": 5}");
            }
        }
    }
}
