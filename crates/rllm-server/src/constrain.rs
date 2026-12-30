//! Answers that a request wants in a form: `response_format`, and a `tool_choice` that asks for a
//! call.
//!
//! Everything that takes time happens while the request is read, beside the HTTP threads: the
//! grammar is made there, or refused. The engine thread only asks a [`Follow`] for the next mask.
use crate::{
    App,
    error::ApiError,
    metrics::Metrics,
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
    fn new(app: &App, grammar: Grammar) -> Self {
        Self {
            start: Matcher::ready(Arc::new(grammar), app.tokenizer.vocabulary().clone()),
        }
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
            Ok(Some(Self::new(app, grammar)))
        })
    }

    /// The form of an answer that may have calls. `tools` in the OpenAI form; the reader of the
    /// answer has to take them as they are afterwards ([`Calls::grammar`]).
    ///
    /// With a `choice` that asks for a call the answer is only calls, and `format` holds for a
    /// text that is not there, as in vLLM. With tools and "auto" it is calls or what `format` asks.
    pub fn of_answer(
        app: &App,
        format: Option<Format>,
        choice: &Choice,
        tools: &mut Vec<Value>,
        parallel: bool,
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
            Ok((Self::new(app, grammar), types))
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
        Follow {
            matcher: self.start.clone().ending_with(ends.clone()),
            tokenizer: tokenizer.clone(),
            metrics: metrics.clone(),
            drawn: None,
            thinking: think_end.filter(|_| thinking).map(|end| {
                // Nothing but its end leads out of the reasoning: a token that ends the answer
                // would leave it without its form, and `<tool_call>` begins a call that nothing
                // holds to one.
                let v = tokenizer.vocabulary();
                let mut mask = TokenMask::before(v.ordinary(), v.size());
                mask.allow(end);
                (end, Arc::new(mask))
            }),
        }
    }
}

/// One answer on its way through its form, on the engine thread.
pub(crate) struct Follow {
    matcher: Matcher,
    tokenizer: Arc<Tokenizer>,
    /// While the answer reasons: the token that ends it, and what may come before.
    thinking: Option<(u32, Arc<TokenMask>)>,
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
        if let Some(id) = self.drawn.take() {
            let invalid = |e: rllm_text::Error| RuntimeError::Invalid(e.0);
            let bytes = self.tokenizer.token_bytes(id).map_err(invalid)?;
            self.matcher.follow(id, bytes, work).map_err(invalid)?;
        }
        Ok(self.matcher.mask(work))
    }

    /// Whether [`Self::allowed`] has to look for its mask.
    pub fn works(&self) -> bool {
        self.thinking.is_none()
    }

    /// The token that was drawn, one after each [`Self::allowed`].
    pub fn drawn(&mut self, id: u32) {
        match self.thinking {
            Some((end, _)) if id == end => self.thinking = None,
            Some(_) => {}
            None => {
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
    use rllm_runtime::steer::Guide;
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
}
