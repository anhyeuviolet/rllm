//! From the body of a request to what the engine needs. Shared by all interfaces.
use crate::{
    App,
    constrain::Form,
    error::ApiError,
    extras::Extras,
    policy,
    vision::{
        Picture,
        budget::Hold,
        source::{self, Use},
    },
};
use axum::{
    body::Bytes,
    extract::{FromRequest, FromRequestParts},
    http::{header::CONTENT_TYPE, request::Parts},
};
use rllm_runtime::engine::RequestFlags;
#[cfg(feature = "testing")]
use rllm_runtime::{engine::RequestPoke, model::DraftStage};
use rllm_text::{
    chat::{self, Options},
    sampler::Sampling,
    scores::Penalties,
    tokenizer::Tokenizer,
};
use serde::de::DeserializeOwned;
use serde_json::{Map, Number, Value};
use std::{
    cell::Cell,
    future::poll_fn,
    pin::{Pin, pin},
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
    task::{Context, Poll, Waker},
    time::{Duration, Instant},
};
use tokio::{
    runtime::Handle,
    sync::{Semaphore, SemaphorePermit, oneshot},
};

/// The header that turns the front off for one request.
pub const FRONT_HEADER: &str = "x-rllm-front";
/// The header that keeps one request away from the kept prefixes.
pub const PREFIX_HEADER: &str = "x-rllm-prefix";
/// The header that draws one answer one token a step, without the drafts of the MTP layer. A server
/// without `--mtp` takes it and has nothing to turn off.
pub const MTP_HEADER: &str = "x-rllm-mtp";
/// The header of the faults of tests. Only a build with the feature `testing` reads it; any other
/// build leaves it as it would any header it does not know.
pub const POKE_HEADER: &str = "x-rllm-poke";

/// The value of a header: None without it, Err when it is not text.
type Header = Option<Result<String, ()>>;

/// When the head of a request came, and what it says of how it is read. Taken before the body,
/// so that the time to read the body counts.
pub struct Arrival {
    pub at: Instant,
    /// The value of [`FRONT_HEADER`], if any.
    front: Header,
    prefix: Header,
    mtp: Header,
    #[cfg(feature = "testing")]
    poke: Header,
}

impl<S: Send + Sync> FromRequestParts<S> for Arrival {
    type Rejection = std::convert::Infallible;
    async fn from_request_parts(parts: &mut Parts, _: &S) -> Result<Self, Self::Rejection> {
        let header = |name: &str| {
            let value = parts.headers.get(name);
            value.map(|v| v.to_str().map(str::to_owned).map_err(|_| ()))
        };
        Ok(Self {
            at: Instant::now(),
            front: header(FRONT_HEADER),
            prefix: header(PREFIX_HEADER),
            mtp: header(MTP_HEADER),
            #[cfg(feature = "testing")]
            poke: header(POKE_HEADER),
        })
    }
}

/// `off` is true, `on` and no header false. Anything else is refused, so that a test that means
/// to turn something off does not measure it on.
fn off(header: &Header, name: &str) -> Result<bool, ApiError> {
    match header {
        None => Ok(false),
        Some(Ok(value)) if value.trim().eq_ignore_ascii_case("off") => Ok(true),
        Some(Ok(value)) if value.trim().eq_ignore_ascii_case("on") => Ok(false),
        Some(_) => Err(ApiError::bad_request(format!(
            "the header {name} may only be \"off\" or \"on\""
        ))),
    }
}

impl Arrival {
    /// Whether the request reads its prompt on one card: `off`.
    pub fn one_card(&self) -> Result<bool, ApiError> {
        off(&self.front, FRONT_HEADER)
    }

    /// What the headers ask of how the request is read.
    pub fn flags(&self) -> Result<RequestFlags, ApiError> {
        // `poke` is there whenever the runtime is built with `testing`, as for the tests of this
        // crate, also where this crate is not.
        #[allow(unused_mut, clippy::needless_update)]
        let mut flags = RequestFlags {
            one_card: self.one_card()?,
            no_prefix: off(&self.prefix, PREFIX_HEADER)?,
            no_drafts: off(&self.mtp, MTP_HEADER)?,
            ..RequestFlags::default()
        };
        #[cfg(feature = "testing")]
        if let Some(value) = &self.poke {
            let poke = value.as_deref().ok().and_then(poke);
            flags.poke = Some(poke.ok_or_else(|| {
                ApiError::bad_request(format!(
                    "the header {POKE_HEADER} may only be kill:<chunk>, hang:<ms>, \
                     cancel:<chunks>, cancel:seed, revive-load-fails, revive-warm-up-fails or \
                     mtp:<open|read|save|restore|round>"
                ))
            })?);
        }
        Ok(flags)
    }
}

/// A value of [`POKE_HEADER`].
#[cfg(feature = "testing")]
fn poke(value: &str) -> Option<RequestPoke> {
    let value = value.trim().to_ascii_lowercase();
    let number = |n: &str| n.trim().parse::<usize>().ok();
    match value.split_once(':') {
        Some(("kill", n)) => number(n).map(RequestPoke::Kill),
        Some(("hang", ms)) => number(ms)
            .filter(|&ms| ms > 0)
            .map(|ms| RequestPoke::Hang(Duration::from_millis(ms as u64))),
        Some(("cancel", "seed")) => Some(RequestPoke::CancelSeed),
        Some(("cancel", n)) => number(n).map(RequestPoke::Cancel),
        Some(("mtp", stage)) => DraftStage::ALL
            .into_iter()
            .find(|at| at.name() == stage.trim())
            .map(RequestPoke::Drafts),
        Some(_) => None,
        None => match value.as_str() {
            "revive-load-fails" => Some(RequestPoke::ReviveLoadFails),
            "revive-warm-up-fails" => Some(RequestPoke::ReviveWarmUpFails),
            _ => None,
        },
    }
}

/// The body of a request that says it is JSON. Every interface takes its body as this.
pub struct Body(pub Bytes);

impl<S: Send + Sync> FromRequest<S> for Body {
    type Rejection = ApiError;
    async fn from_request(request: axum::extract::Request, state: &S) -> Result<Self, ApiError> {
        let kind = request.headers().get(CONTENT_TYPE);
        let kind = kind.and_then(|kind| kind.to_str().ok()).unwrap_or_default();
        let kind = kind.split(';').next().unwrap_or_default();
        if !kind.eq_ignore_ascii_case("application/json") {
            return Err(ApiError::media_type());
        }
        Ok(Self(Bytes::from_request(request, state).await?))
    }
}

/// The whole number that a value stands for in pydantic's lax mode, as in vLLM: a float with no
/// fraction, or a text of an integer, which may have spaces around, a sign, and a fraction of
/// zeros only. Not `"1e3"`, `"8."`, `"1_000"`, and not what is no number or no integer.
fn as_integer(value: &Value) -> Option<Number> {
    match value {
        Value::Number(number) if number.is_f64() => {
            let float = number.as_f64()?;
            // `i64::MAX as f64` is 2^63, which is already too much for an i64.
            let range = i64::MIN as f64..i64::MAX as f64;
            let fits = float.fract() == 0.0 && range.contains(&float);
            fits.then(|| Number::from(float as i64))
        }
        Value::String(text) => {
            let text = text.trim();
            let (whole, fraction) = text.split_once('.').unwrap_or((text, "0"));
            let zeros = !fraction.is_empty() && fraction.bytes().all(|b| b == b'0');
            let digits = whole.trim_start_matches(['+', '-']);
            // What is left of the sign must be digits; `parse` then refuses a second sign.
            if !zeros || !digits.bytes().all(|b| b.is_ascii_digit()) || digits.is_empty() {
                return None;
            }
            whole
                .parse::<i64>()
                .map(Number::from)
                .or_else(|_| whole.parse::<u64>().map(Number::from))
                .ok()
        }
        _ => None,
    }
}

/// The real number that a text stands for: `"0.5"`, `"1e-2"`, `" 3 "`. Not NaN or infinity, which
/// no JSON number is.
fn as_float(value: &Value) -> Option<Number> {
    match value {
        Value::String(text) => Number::from_f64(text.trim().parse::<f64>().ok()?),
        _ => None,
    }
}

/// The fields of a JSON object. Reading one takes it out, so what remains was not understood.
pub struct Fields {
    map: Map<String, Value>,
    /// Where the object is, for error messages.
    at: &'static str,
}

impl Fields {
    /// Those of an object inside the body, at `at`.
    pub fn of(map: Map<String, Value>, at: &'static str) -> Self {
        Self { map, at }
    }

    pub fn parse(body: &[u8]) -> Result<Self, ApiError> {
        match serde_json::from_slice(body) {
            Ok(Value::Object(map)) => Ok(Self { map, at: "body" }),
            Ok(_) => Err(ApiError::field("body", "dict_type", "expected an object")),
            Err(e) => Err(ApiError::field(
                "body",
                "json_invalid",
                &format!("JSON decode error: {e}"),
            )),
        }
    }

    /// Forgets a field with this value, which asks for nothing and is not of its type.
    pub fn forget(&mut self, name: &str, value: &Value) {
        if self.map.get(name) == Some(value) {
            self.map.remove(name);
        }
    }

    /// `None` when the field is absent or null.
    pub fn take<T: DeserializeOwned>(&mut self, name: &str) -> Result<Option<T>, ApiError> {
        match self.map.remove(name) {
            None | Some(Value::Null) => Ok(None),
            Some(value) => serde_json::from_value(value)
                .map(Some)
                .map_err(|e| self.wrong(name, "type_error", &e.to_string())),
        }
    }

    /// Like [`Self::take`] for a field whose type is a whole number, with what pydantic reads
    /// as one in lax mode, as vLLM does: a float without a fraction (`8.0`) and a text that
    /// holds an integer (`"8"`, `" 8 "`, `"+8"`, `"8.0"`). Booleans, other texts and NaN stay
    /// refused, with the error of [`Self::take`]. A number out of range for `T` is refused as if
    /// it had come as a number.
    pub fn take_int<T: DeserializeOwned>(&mut self, name: &str) -> Result<Option<T>, ApiError> {
        self.take_as(name, as_integer)
    }

    /// [`Self::take_int`] for a field that must be there.
    pub fn require_int<T: DeserializeOwned>(&mut self, name: &str) -> Result<T, ApiError> {
        self.take_int(name)?
            .ok_or_else(|| self.wrong(name, "missing", "Field required"))
    }

    /// Like [`Self::take`] for a field whose type is a real number: also a text that holds one
    /// (`"0"`, `"0.5"`, `"1e-2"`). Booleans, other texts, NaN and infinity stay refused, with the
    /// error of [`Self::take`].
    pub fn take_float<T: DeserializeOwned>(&mut self, name: &str) -> Result<Option<T>, ApiError> {
        self.take_as(name, as_float)
    }

    /// Reads the field as it came. Only when that fails, `lax` may offer a number in its place
    /// (None: nothing to offer), and only that number is tried then. Where it is no better, the
    /// error is the first one.
    fn take_as<T: DeserializeOwned>(
        &mut self,
        name: &str,
        lax: fn(&Value) -> Option<Number>,
    ) -> Result<Option<T>, ApiError> {
        let value = match self.map.remove(name) {
            None | Some(Value::Null) => return Ok(None),
            Some(value) => value,
        };
        let error = match T::deserialize(&value) {
            Ok(done) => return Ok(Some(done)),
            Err(error) => error,
        };
        let error = match lax(&value) {
            Some(number) => match T::deserialize(Value::Number(number)) {
                Ok(done) => return Ok(Some(done)),
                // What it holds is a number as far as the type goes, and so its error is the one
                // of that number: `"-1"` fails as `-1` does.
                Err(error) => error,
            },
            None => error,
        };
        Err(self.wrong(name, "type_error", &error.to_string()))
    }

    /// The field as it came, without the copy that [`Self::require`] makes of a `Value` through
    /// serde: 3.5 ms for 88K token IDs. Missing or null is an error, as there.
    pub fn require_value(&mut self, name: &str) -> Result<Value, ApiError> {
        match self.map.remove(name) {
            None | Some(Value::Null) => Err(self.wrong(name, "missing", "Field required")),
            Some(value) => Ok(value),
        }
    }

    pub fn require<T: DeserializeOwned>(&mut self, name: &str) -> Result<T, ApiError> {
        self.take(name)?
            .ok_or_else(|| self.wrong(name, "missing", "Field required"))
    }

    pub fn take_object(&mut self, name: &'static str) -> Result<Fields, ApiError> {
        let map = self.take(name)?.unwrap_or_default();
        Ok(Fields { map, at: name })
    }

    pub fn wrong(&self, name: &str, kind: &str, message: &str) -> ApiError {
        let at = match self.at {
            "body" => format!("body.{name}"),
            inner => format!("body.{inner}.{name}"),
        };
        ApiError::field(&at, kind, message)
    }

    /// Call once every supported field is taken.
    pub fn finish(self, app: &App) -> Result<(), ApiError> {
        policy::leftover(&self.map, &app.metrics)
    }

    /// Takes `model`. Clients may leave it out, and an empty one is as none, as in vLLM.
    pub fn model(&mut self, app: &App) -> Result<(), ApiError> {
        let served = &app.config.model;
        match self.take::<String>("model")? {
            Some(model) if !model.is_empty() && model != *served => Err(ApiError::not_found(
                format!("The model `{model}` does not exist. Valid aliases: {served}."),
            )
            .at("model")),
            _ => Ok(()),
        }
    }

    /// Takes how hard to think: `reasoning_effort` and `chat_template_kwargs`.
    pub fn thinking(&mut self, app: &App) -> Result<Thinking, ApiError> {
        let levels = ["none", "minimal", "low", "medium", "high", "xhigh", "max"];
        let effort = self.take::<String>("reasoning_effort")?;
        if effort.as_deref().is_some_and(|e| !levels.contains(&e)) {
            let message =
                "Input should be 'none', 'minimal', 'low', 'medium', 'high', 'xhigh' or 'max'";
            return Err(self.wrong("reasoning_effort", "literal_error", message));
        }
        let mut inner = self.take_object("chat_template_kwargs")?;
        let inner_effort = inner.take("reasoning_effort")?;
        // As in vLLM, `thinking` goes before `enable_thinking`.
        let enable = inner.take("enable_thinking")?;
        let thinking = Thinking {
            enable: inner.take("thinking")?.or(enable),
            effort: effort
                .or(inner_effort)
                .map(|e| if e == "none" { "off".into() } else { e }),
            preserve: inner.take("preserve_thinking")?.unwrap_or(true),
        };
        inner.finish(app)?;
        Ok(thinking)
    }

    /// Refuses more strings than vLLM takes, with the type and the field that it gives.
    pub fn few_stops(&self, name: &str, stops: &[String]) -> Result<(), ApiError> {
        let (most, given) = (policy::MAX_STOPS, stops.len());
        if given <= most {
            return Ok(());
        }
        let message =
            format!("List should have at most {most} items after validation, not {given}");
        Err(self.wrong(name, "too_long", &message))
    }

    /// Takes the sampling fields and what else steers the drawing of tokens. Whether `stop` may
    /// have so many strings is for the interface to say ([`Self::few_stops`]).
    pub fn settings(&mut self) -> Result<Settings, ApiError> {
        let default = Sampling::default();
        let top_k = match self.take_int::<i64>("top_k")? {
            None => default.top_k,
            Some(-1) => 0,
            Some(k) => usize::try_from(k)
                .map_err(|_| self.wrong("top_k", "value_error", "must be -1, 0 or more"))?,
        };
        let sampling = Sampling {
            temperature: self
                .take_float("temperature")?
                .unwrap_or(default.temperature),
            top_k,
            top_p: self.take_float("top_p")?.unwrap_or(default.top_p),
            min_p: self.take_float("min_p")?.unwrap_or(default.min_p),
        };
        let stop = match self.take("stop")? {
            Some(Value::String(one)) => vec![one],
            Some(list) => serde_json::from_value(list)
                .map_err(|e| self.wrong("stop", "type_error", &e.to_string()))?,
            None => Vec::new(),
        };
        Ok(Settings {
            sampling,
            seed: self
                .take_int::<i64>("seed")?
                .map_or_else(crate::random, |seed| seed as u64),
            stop,
            ignore_eos: self.take("ignore_eos")?.unwrap_or(false),
            min_tokens: self.take_int("min_tokens")?.unwrap_or(0),
        })
    }
}

pub struct Thinking {
    pub enable: Option<bool>,
    /// A level of the template, where `off` turns it off.
    pub effort: Option<String>,
    /// False drops the reasoning of turns before the last user message.
    pub preserve: bool,
}

pub struct Settings {
    pub sampling: Sampling,
    pub seed: u64,
    pub stop: Vec<String>,
    pub ignore_eos: bool,
    /// End tokens before this many others do not end the answer.
    pub min_tokens: usize,
}

pub struct Prompt {
    pub tokens: Vec<u32>,
    /// Tokens at the start that other requests may share: the system text and the tools.
    pub shared: Option<usize>,
    /// The answer starts inside the reasoning.
    pub thinking: bool,
    /// What the client asked of how it is read: on the main card alone, without the kept
    /// prefixes.
    pub flags: RequestFlags,
    pub timing: Timing,
    /// The images, in the order of their tokens. Their vectors join `flags` on the engine thread.
    pub images: Vec<Picture>,
    /// The share of the memory of images that its vectors hold, given back when it ends
    /// ([`crate::vision::budget`]).
    pub holds: Vec<Hold>,
    /// The place in the queue that a request with images took before decoding them, which the
    /// engine thread gives back once it counts the request itself ([`crate::vision::Place`]).
    pub place: Option<crate::vision::Place>,
}

impl Prompt {
    /// The same for every interface that has messages, and for counting tokens. `generation`:
    /// whether the start of the answer is added. Images are refused, as by a server without an
    /// encoder.
    pub fn chat(
        tokenizer: &Tokenizer,
        messages: Vec<Value>,
        tools: &[Value],
        thinking: &Thinking,
        generation: bool,
    ) -> Result<Self, ApiError> {
        Self::chat_with(
            tokenizer,
            messages,
            tools,
            thinking,
            generation,
            Use::Refuse,
        )
    }

    /// As [`Self::chat`], with images as `images` says. Each image is `<|vision_start|>`, its
    /// `rows * cols` tokens `<|image_pad|>`, and `<|vision_end|>`, as vLLM gives the model the one
    /// `<|image_pad|>` of the template widened.
    pub fn chat_with(
        tokenizer: &Tokenizer,
        mut messages: Vec<Value>,
        tools: &[Value],
        thinking: &Thinking,
        generation: bool,
        images: Use,
    ) -> Result<Self, ApiError> {
        let started = Instant::now();
        policy::clean_history(&mut messages);
        let options = Options {
            add_generation_prompt: generation,
            enable_thinking: thinking.enable,
            reasoning_effort: thinking.effort.as_deref(),
            preserve_thinking: thinking.preserve,
        };
        let mut pictures = match images {
            Use::Refuse => None,
            images => Some(source::take(&mut messages, images)?),
        };
        // The images in the order the template renders them, which is not that of the request where
        // tool results are sorted.
        let mut order = Vec::new();
        let segments = match &pictures {
            None => chat::encode(&messages, tools, &options)?,
            Some(_) => {
                let mut seen = |part: &Value| {
                    order.push(source::marker(part)?);
                    Ok(())
                };
                chat::encode_with_images(&messages, tools, &options, &mut seen)?
            }
        };
        let system = messages
            .iter()
            .take_while(|m| m["role"] == "system" || m["role"] == "developer")
            .count();
        let start = Options {
            add_generation_prompt: false,
            ..options
        };
        let start = match &pictures {
            None => chat::encode(&messages[..system], tools, &start)?,
            Some(_) => {
                let mut ignore = |_: &Value| Ok(());
                chat::encode_with_images(&messages[..system], tools, &start, &mut ignore)?
            }
        };
        let pad = match &pictures {
            Some(_) => tokenizer.special(chat::IMAGE_PAD),
            None => None,
        };
        let mut tokens = Vec::new();
        let mut shared = None;
        let mut placed = Vec::with_capacity(order.len());
        let mut next = order.iter();
        for (i, segment) in segments.iter().enumerate() {
            if i == start.len() {
                shared = Some(tokens.len());
            }
            let ids = tokenizer.encode(&segment.text, segment.control)?;
            let Some(pictures) = pictures.as_mut().filter(|_| segment.control) else {
                tokens.extend(ids);
                continue;
            };
            for id in ids {
                if Some(id) != pad {
                    tokens.push(id);
                    continue;
                }
                let picture = next
                    .next()
                    .and_then(|&n| pictures.get_mut(n))
                    .ok_or_else(|| ApiError::internal("an image token without its image"))?;
                picture.start = tokens.len();
                tokens.resize(tokens.len() + picture.tokens(), id);
                placed.push(picture.clone());
            }
        }
        if let Some(pictures) = &pictures
            && (placed.len() != pictures.len() || next.next().is_some())
        {
            return Err(ApiError::internal(format!(
                "{} images in the request, {} in the prompt",
                pictures.len(),
                placed.len()
            )));
        }
        Ok(Self {
            thinking: tokens.last().copied() == tokenizer.special("<think>"),
            tokens,
            shared,
            flags: RequestFlags::default(),
            timing: Timing::template(started),
            images: placed,
            holds: Vec::new(),
            place: None,
        })
    }

    /// Tokens of the prompt that stand for images, for `multimodal_tokens`.
    pub fn image_tokens(&self) -> usize {
        self.images.iter().map(Picture::tokens).sum()
    }

    /// Token IDs from a client. One outside the vocabulary would read past the embeddings, and
    /// none at all gives the engine nothing to read.
    pub fn ids(tokenizer: &Tokenizer, tokens: Vec<u32>) -> Result<Self, ApiError> {
        if tokens.is_empty() {
            let message = "Either prompt or prompt_embeds must be provided and non-empty.";
            return Err(ApiError::bad_request(message).at("prompt"));
        }
        let size = tokenizer.vocab_size();
        if let Some(id) = tokens.iter().find(|&&id| id as usize >= size) {
            return Err(
                ApiError::bad_request(format!("Token id {id} is out of vocabulary")).at("prompt"),
            );
        }
        Ok(Self {
            tokens,
            shared: None,
            thinking: false,
            flags: RequestFlags::default(),
            timing: Timing::default(),
            images: Vec::new(),
            holds: Vec::new(),
            place: None,
        })
    }
}

/// The stages of a request before it reaches the engine thread, for [`crate::metrics::Stage`].
#[derive(Debug, Clone, Copy, Default)]
pub struct Timing {
    /// None until [`Request::arrived`]: a request from elsewhere than HTTP.
    pub arrived: Option<Instant>,
    pub parse: Duration,
    /// The chat template and the tokenizer, or the tokenizer alone for a text.
    pub template: Duration,
}

impl Timing {
    /// The template took the time since `started`.
    pub fn template(started: Instant) -> Self {
        Self {
            template: started.elapsed(),
            ..Self::default()
        }
    }
}

/// Everything the engine thread needs to answer.
pub struct Request {
    pub prompt: Prompt,
    pub max_tokens: usize,
    pub sampling: Sampling,
    pub seed: u64,
    pub stop: Vec<String>,
    pub ignore_eos: bool,
    pub min_tokens: usize,
    /// The form that the answer has to have, if any.
    pub form: Option<Form>,
    /// The answer ends once its first tool call is whole: the client takes no other, and the model
    /// would write them for nobody. [`crate::reply::Reply::start`] says so.
    pub one_call: bool,
    /// What else its draws have to heed ([`Self::with`]).
    pub extras: Extras,
    /// The penalties, which have seen the prompt.
    pub penalties: Option<Penalties>,
}

impl Request {
    /// Counts the prompt for the penalties here, beside the HTTP threads and not on the thread of
    /// the engine.
    pub fn with(mut self, app: &App, extras: Extras) -> Result<Self, ApiError> {
        if extras.any() {
            crate::constrain::available(app)?;
        }
        let penalties =
            |penalty| Penalties::new(penalty, &self.prompt.tokens, app.tokenizer.vocab_size());
        self.penalties = extras.penalty.map(penalties);
        self.extras = extras;
        Ok(self)
    }

    /// One request for each of `n` answers. As in vLLM (`ParentRequest`) the seeds go up by one.
    /// The first reads the prompt, and the others find what the engine keeps of it.
    pub fn times(self, n: usize) -> Result<Vec<Self>, ApiError> {
        if n == 1 {
            return Ok(vec![self]);
        }
        if !self.prompt.images.is_empty() {
            let message = "`n` above 1 is not supported for a request with images";
            return Err(ApiError::bad_request(message).at("n"));
        }
        let one = |i: usize| Self {
            prompt: Prompt {
                tokens: self.prompt.tokens.clone(),
                shared: self.prompt.shared,
                thinking: self.prompt.thinking,
                flags: self.prompt.flags.clone(),
                timing: self.prompt.timing,
                images: Vec::new(),
                holds: Vec::new(),
                place: None,
            },
            max_tokens: self.max_tokens,
            sampling: self.sampling.clone(),
            seed: self.seed.wrapping_add(i as u64),
            stop: self.stop.clone(),
            ignore_eos: self.ignore_eos,
            min_tokens: self.min_tokens,
            form: self.form.clone(),
            one_call: self.one_call,
            extras: self.extras,
            penalties: self.penalties.clone(),
        };
        Ok((0..n).map(one).collect())
    }

    /// Notes when the request came and what its head says. `begun`: when its body began to be
    /// read, which took all the time since but the template.
    pub fn arrived(&mut self, arrival: &Arrival, begun: Instant) -> Result<(), ApiError> {
        let prompt = &mut self.prompt;
        prompt.flags = arrival.flags()?;
        let timing = &mut prompt.timing;
        timing.arrived = Some(arrival.at);
        timing.parse = begun.elapsed().saturating_sub(timing.template);
        Ok(())
    }

    /// `max_tokens` with the name of its field. The answer ends where the context does, so
    /// without one, or with more than the prompt leaves, it may fill the rest. vLLM answered 200
    /// where the sum was too long. That it lowers the limit, and refuses a prompt that leaves no
    /// room, was not recorded: the code of a later version does so. The words for that are ours.
    pub fn new(
        app: &App,
        prompt: Prompt,
        max_tokens: Option<(&str, usize)>,
        settings: Settings,
    ) -> Result<Self, ApiError> {
        let context = app.config.context;
        let read = prompt.tokens.len();
        let max_tokens = match max_tokens {
            Some((name, 0)) => {
                let message = format!("{name} must be at least 1, got 0.");
                return Err(ApiError::bad_request(message).at(name));
            }
            Some((name, n)) if n > context => {
                return Err(ApiError::bad_request(format!(
                    "{name}={n} cannot be greater than max_model_len={context}. Please request \
                     fewer output tokens. (parameter={name}, value={n})"
                ))
                .at(name));
            }
            Some((_, n)) => Some(n),
            None => app.config.max_tokens,
        };
        if read >= context {
            return Err(ApiError::bad_request(format!(
                "This model's maximum context length is {context} tokens. However, your prompt \
                 contains {read} input tokens, which leaves no room for an answer. Please reduce \
                 the length of the input prompt."
            ))
            .at("input_tokens"));
        }
        let rest = context - read;
        let max_tokens = max_tokens.filter(|&n| n <= rest).unwrap_or_else(|| {
            // The engine sets memory aside for all of them, and other requests may wait.
            eprintln!("a request that may fill the context reserves {rest} tokens for its answer");
            rest
        });
        // As the sampling parameters of vLLM do, without a name for the field.
        if settings.min_tokens > max_tokens {
            let message = format!(
                "min_tokens must be less than or equal to max_tokens={max_tokens}, got {}.",
                settings.min_tokens
            );
            return Err(ApiError::bad_request(message));
        }
        Ok(Self {
            prompt,
            max_tokens,
            sampling: settings.sampling,
            seed: settings.seed,
            stop: settings.stop,
            ignore_eos: settings.ignore_eos,
            min_tokens: settings.min_tokens,
            form: None,
            one_call: false,
            extras: Extras::default(),
            penalties: None,
        })
    }
}

/// The places to read a body at once. Public so that a test can hold them all and see that an
/// interface waits for one.
pub static READERS: Semaphore = Semaphore::const_new(policy::READERS);

/// Reads a body beside the HTTP threads, since a long prompt takes a while. Only
/// [`policy::READERS`] of them at once: every body has to be parsed through here.
pub async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> Result<T, ApiError> + Send + 'static,
) -> Result<T, ApiError> {
    let reader = READERS.acquire().await.ok();
    // Nothing is ever sent: it is dropped with this future, and so when the client leaves.
    let (client, left) = oneshot::channel();
    // The work goes on when its client leaves, and so it keeps its place until it is done. Only
    // `building` looks whether anybody waits for it.
    let work = move || {
        READER.set(reader);
        CLIENT.set(Some(left));
        // Also after a panic: the thread goes on to other work.
        struct Leaves;
        impl Drop for Leaves {
            fn drop(&mut self) {
                READER.take();
                CLIENT.take();
            }
        }
        let _leaves = Leaves;
        work()
    };
    let done = tokio::task::spawn_blocking(work).await;
    drop(client);
    done.unwrap_or_else(|_| Err(ApiError::internal("reading the request failed")))
}

thread_local! {
    /// The place of [`READERS`] that the work on this thread has.
    static READER: Cell<Option<SemaphorePermit<'static>>> = const { Cell::new(None) };
    /// Is done once the client that this work is for has left.
    static CLIENT: Cell<Option<oneshot::Receiver<()>>> = const { Cell::new(None) };
}

/// The places to make a grammar, which may take a second where a schema is made for it. Apart from
/// those of [`READERS`], so that a request without one never waits behind those with one. Public as
/// [`READERS`] is.
pub static BUILDERS: Semaphore = Semaphore::const_new(policy::BUILDERS);

/// Does `work` in one of the places of [`BUILDERS`], for the work of [`blocking`]. Its place there
/// is given up for good, so little may be left to do after it. A client that leaves meanwhile takes
/// its work with it, unless that has begun.
pub fn building<T>(work: impl FnOnce() -> Result<T, ApiError>) -> Result<T, ApiError> {
    static WAITING: AtomicUsize = AtomicUsize::new(0);
    READER.take();
    let mut client = CLIENT.take();
    // Which of both comes first. The client before the place, so that nothing begins for nobody.
    let mut place = pin!(BUILDERS.acquire());
    let mut next = |context: &mut Context<'_>| {
        let left = client.as_mut().map(|left| Pin::new(left).poll(context));
        if left.is_some_and(|left| left.is_ready()) {
            // Nobody reads this.
            return Poll::Ready(Err(ApiError::internal("the client left")));
        }
        let place = place.as_mut().poll(context);
        place.map(|place| Ok(place.expect("never closed")))
    };
    let _place = match next(&mut Context::from_waker(Waker::noop())) {
        Poll::Ready(place) => place?,
        Poll::Pending => {
            // Each of them holds a thread and what it has read: a prompt that fits the context,
            // and what `rllm_text::constrain::small` lets through.
            let waiting = WAITING.fetch_add(1, Relaxed);
            let place = match waiting < policy::QUEUE {
                true => Handle::current().block_on(poll_fn(next)),
                false => Err(ApiError::busy("too many schemas wait to be prepared")),
            };
            WAITING.fetch_sub(1, Relaxed);
            place?
        }
    };
    work()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        sync::atomic::{AtomicUsize, Ordering::SeqCst},
        time::Duration,
    };

    #[test]
    fn only_some_bodies_are_read_at_once() {
        static NOW: AtomicUsize = AtomicUsize::new(0);
        static MOST: AtomicUsize = AtomicUsize::new(0);
        static DONE: AtomicUsize = AtomicUsize::new(0);
        let work = || {
            MOST.fetch_max(NOW.fetch_add(1, SeqCst) + 1, SeqCst);
            std::thread::sleep(Duration::from_millis(20));
            NOW.fetch_sub(1, SeqCst);
            DONE.fetch_add(1, SeqCst);
            Ok(())
        };
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let readers: Vec<_> = (0..24).map(|_| tokio::spawn(blocking(work))).collect();
            tokio::time::sleep(Duration::from_millis(5)).await;
            // Clients that leave while their bodies are read do not make room for more.
            readers.iter().take(2).for_each(|reader| reader.abort());
            for reader in readers {
                let _ = reader.await;
            }
        });
        drop(runtime);
        assert_eq!(MOST.load(SeqCst), policy::READERS);
        assert!(DONE.load(SeqCst) >= 22);
    }

    fn one(value: Value) -> Fields {
        Fields {
            map: Map::from_iter([("n".to_string(), value)]),
            at: "body",
        }
    }

    /// What `take` said before the lax numbers: the error of serde for the value as it came.
    fn old_error<T: DeserializeOwned + std::fmt::Debug>(value: &Value) -> Value {
        let error = serde_json::from_value::<T>(value.clone()).unwrap_err();
        ApiError::field("body.n", "type_error", &error.to_string()).body()
    }

    #[test]
    fn whole_numbers_come_as_numbers_and_as_text() {
        use serde_json::json;
        let int = |value: Value| one(value).take_int::<usize>("n").map_err(|e| e.body());
        for (given, wanted) in [
            (json!(8), 8),
            (json!(8.0), 8),
            (json!(1e2), 100),
            (json!("8"), 8),
            (json!(" 8 "), 8),
            (json!("\t8\n"), 8),
            (json!("+8"), 8),
            (json!("08"), 8),
            (json!("8.0"), 8),
            (json!("8.000"), 8),
            (json!("+8.0"), 8),
            (json!("-0"), 0),
            (json!("-0.0"), 0),
            (json!(-0.0), 0),
        ] {
            assert_eq!(int(given.clone()), Ok(Some(wanted)), "{given}");
        }
        assert_eq!(int(Value::Null), Ok(None));
        let big = one(json!("18446744073709551615")).take_int::<u64>("n");
        assert_eq!(big.map_err(|e| e.body()), Ok(Some(u64::MAX)));
        // The same as for a number: it is the range of the type that refuses.
        let minus_one = int(json!(-1)).unwrap_err();
        assert_eq!(minus_one, old_error::<usize>(&json!(-1)));
        for given in [json!("-1"), json!("-1.0"), json!(" -1 "), json!(-1.0)] {
            assert_eq!(int(given.clone()).unwrap_err(), minus_one, "{given}");
        }
        assert_eq!(
            int(json!("99999999999999999999")).unwrap_err()["error"]["message"],
            old_error::<usize>(&json!("99999999999999999999"))["error"]["message"]
        );
    }

    #[test]
    fn what_is_no_whole_number_is_refused_as_before() {
        use serde_json::json;
        for refused in [
            json!("abc"),
            json!(""),
            json!(" "),
            json!("8.5"),
            json!("8."),
            json!(".5"),
            json!("."),
            json!("1e3"),
            json!("1_000"),
            json!("0x10"),
            json!("+-8"),
            json!("- 8"),
            json!("8 .0"),
            json!("8.0.0"),
            json!("8,0"),
            json!("nan"),
            json!("inf"),
            json!("-inf"),
            json!("１２"),
            json!(8.5),
            json!(-0.5),
            json!(1e30),
            json!(true),
            json!(false),
            json!([8]),
            json!({"a": 8}),
        ] {
            let error = one(refused.clone()).take_int::<usize>("n").unwrap_err();
            assert_eq!(error.body(), old_error::<usize>(&refused), "{refused}");
            let error = one(refused.clone()).require_int::<i64>("n").unwrap_err();
            assert_eq!(error.body(), old_error::<i64>(&refused), "{refused}");
        }
        // Without one, `require_int` says so as `require` does.
        let mut empty = one(Value::Null);
        assert_eq!(
            empty.require_int::<i64>("n").unwrap_err().body(),
            one(Value::Null).require::<i64>("n").unwrap_err().body()
        );
    }

    #[test]
    fn real_numbers_come_as_numbers_and_as_text() {
        use serde_json::json;
        let float = |value: Value| one(value).take_float::<f32>("n").map_err(|e| e.body());
        for (given, wanted) in [
            (json!(0), 0.0),
            (json!(0.5), 0.5),
            (json!("0"), 0.0),
            (json!("0.5"), 0.5),
            (json!(" 0.5 "), 0.5),
            (json!("+1"), 1.0),
            (json!("1e-2"), 0.01),
            (json!("1E2"), 100.0),
            (json!(".5"), 0.5),
            (json!("8."), 8.0),
            (json!("-1"), -1.0),
        ] {
            assert_eq!(float(given.clone()), Ok(Some(wanted)), "{given}");
        }
        for refused in [
            json!("abc"),
            json!(""),
            json!("nan"),
            json!("NaN"),
            json!("inf"),
            json!("-inf"),
            json!("infinity"),
            json!("1e999"),
            json!("0,5"),
            json!("1_0"),
            json!("0x10"),
            json!(true),
            json!([0.5]),
        ] {
            let error = float(refused.clone()).unwrap_err();
            assert_eq!(error, old_error::<f32>(&refused), "{refused}");
        }
    }

    /// The scripted model does not look at the sampling, so here it is seen what the engine gets.
    #[test]
    fn loose_numbers_become_the_same_settings_as_plain_ones() {
        use serde_json::json;
        let read = |body: Value| {
            let mut fields = Fields::parse(body.to_string().as_bytes()).ok().unwrap();
            let settings = fields.settings().map_err(|e| e.body()).unwrap();
            (
                settings.sampling,
                settings.seed,
                settings.min_tokens,
                fields.map.len(),
            )
        };
        let plain = json!({"temperature": 0, "top_p": 0.5, "min_p": 0.25, "top_k": 3, "seed": 7,
                           "min_tokens": 2});
        let loose = json!({"temperature": "0", "top_p": "0.5", "min_p": " 0.25 ", "top_k": "3.0",
                           "seed": "+7", "min_tokens": 2.0});
        let (sampling, seed, min_tokens, left) = read(plain.clone());
        assert_eq!((sampling.temperature, sampling.top_k), (0.0, 3));
        assert_eq!((sampling.top_p, sampling.min_p), (0.5, 0.25));
        assert_eq!((seed, min_tokens, left), (7, 2, 0));
        assert_eq!(read(loose), read(plain));
        // `-1` is no limit of the top-k, as text too.
        assert_eq!(read(json!({"top_k": "-1"})).0.top_k, 0);
        assert_eq!(read(json!({"top_k": -1})).0.top_k, 0);
    }

    #[test]
    fn the_plain_take_does_not_read_numbers_in_text() {
        use serde_json::json;
        for (given, error) in [(json!("8"), "usize"), (json!(8.0), "usize")] {
            let wrong = one(given.clone()).take::<usize>("n").unwrap_err();
            assert_eq!(wrong.body(), old_error::<usize>(&given), "{error}");
        }
        for given in [json!(5), json!(8.0), json!(true)] {
            let wrong = one(given.clone()).take::<String>("n").unwrap_err();
            assert_eq!(wrong.body(), old_error::<String>(&given));
        }
        for given in [json!("true"), json!(1), json!("1")] {
            let wrong = one(given.clone()).take::<bool>("n").unwrap_err();
            assert_eq!(wrong.body(), old_error::<bool>(&given));
        }
    }

    /// The real tokenizer, from the folder that `RLLM_TOKENIZER` names, and text of this
    /// repository: Markdown and Rust. None without.
    fn real() -> Option<(Tokenizer, String)> {
        let dir = std::env::var_os("RLLM_TOKENIZER")?;
        let here = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let root = here.ancestors().find(|dir| dir.join("docs").is_dir())?;
        let mut text = String::new();
        let mut add = |dir: &std::path::Path, ext: &str| {
            let mut files: Vec<_> = std::fs::read_dir(dir)
                .unwrap()
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().is_some_and(|e| e == ext))
                .collect();
            files.sort();
            for file in files {
                text += &std::fs::read_to_string(file).unwrap_or_default();
            }
        };
        add(&root.join("docs"), "md");
        add(&root.join("crates/rllm-runtime/src"), "rs");
        add(&root.join("crates/rllm-server/src"), "rs");
        let tokenizer = Tokenizer::load(std::path::Path::new(&dir)).unwrap();
        Some((tokenizer, text))
    }

    /// What the parse stage of token IDs is made of, in ms.
    #[test]
    #[ignore = "measures"]
    fn measure_the_parse_of_token_ids() {
        for n in [88_000u32, 255_000] {
            let ids: Vec<u32> = (0..n).map(|i| 1000 + i * 7919 % 140_000).collect();
            let body = serde_json::json!({"prompt": ids, "max_tokens": 1}).to_string();
            let time = |f: &mut dyn FnMut()| {
                let mut t: Vec<f64> = (0..7)
                    .map(|_| {
                        let s = Instant::now();
                        f();
                        s.elapsed().as_secs_f64() * 1e3
                    })
                    .collect();
                t.sort_by(f64::total_cmp);
                t[3]
            };
            let parse = time(&mut || {
                std::hint::black_box(Fields::parse(body.as_bytes()).unwrap());
            });
            let fields = Fields::parse(body.as_bytes()).unwrap();
            let value = fields.map["prompt"].clone();
            let take = time(&mut || {
                let mut f = Fields {
                    map: fields.map.clone(),
                    at: "body",
                };
                std::hint::black_box(f.require::<Value>("prompt").unwrap());
            });
            let clone = time(&mut || {
                std::hint::black_box(fields.map.clone());
            });
            let ids = time(&mut || {
                let v: Vec<u32> = serde_json::from_value(value.clone()).unwrap();
                std::hint::black_box(v);
            });
            let drop_value = time(&mut || drop(value.clone()));
            println!(
                "PARSE ids={n} from_slice_ms={parse:.2} take_value_ms={take:.2} \
                 (of which clone {clone:.2}) value_to_ids_ms={ids:.2} \
                 (of which clone+drop {drop_value:.2})"
            );
        }
    }

    /// A conversation of one long message, as the system part or as the user's.
    fn talk(text: &str, system: bool) -> Vec<Value> {
        let long = serde_json::json!({"role": if system { "system" } else { "user" },
                                      "content": text});
        let short = serde_json::json!({"role": if system { "user" } else { "system" },
                                       "content": "Trả lời ngắn gọn."});
        if system {
            vec![long, short]
        } else {
            vec![short, long]
        }
    }

    /// What the template stage is made of, in ms, at about 88K and 255K tokens. Prints, checks
    /// nothing.
    #[test]
    #[ignore = "measures; needs RLLM_TOKENIZER"]
    fn measure_the_template_stage() {
        let Some((tokenizer, corpus)) = real() else {
            return;
        };
        let thinking = Thinking {
            enable: None,
            effort: None,
            preserve: true,
        };
        let options = Options {
            add_generation_prompt: true,
            enable_thinking: None,
            reasoning_effort: None,
            preserve_thinking: true,
        };
        let median = |mut f: Box<dyn FnMut() -> usize + '_>| {
            let mut times: Vec<f64> = (0..7)
                .map(|_| {
                    let started = Instant::now();
                    std::hint::black_box(f());
                    started.elapsed().as_secs_f64() * 1e3
                })
                .collect();
            times.sort_by(f64::total_cmp);
            times[3]
        };
        for want in [88_000usize, 255_000] {
            for system in [false, true] {
                let count = |chars: usize| {
                    let text: String = corpus.chars().cycle().take(chars).collect();
                    let n = Prompt::chat(&tokenizer, talk(&text, system), &[], &thinking, true)
                        .unwrap()
                        .tokens
                        .len();
                    (text, n)
                };
                // The very text that went over HTTP, where a client left it.
                let shape = if system { "system" } else { "user" };
                let given = std::env::var("RLLM_TEMPLATE_PIECES").ok().and_then(|dir| {
                    let file = std::path::Path::new(&dir).join(format!("piece-{want}-{shape}.txt"));
                    std::fs::read_to_string(file).ok()
                });
                let (text, n) = match given {
                    Some(text) => {
                        let prompt =
                            Prompt::chat(&tokenizer, talk(&text, system), &[], &thinking, true);
                        let n = prompt.unwrap().tokens.len();
                        (text, n)
                    }
                    None => {
                        let (mut text, mut n) = count(300_000);
                        for _ in 0..4 {
                            (text, n) = count(text.chars().count() * want / n);
                        }
                        (text, n)
                    }
                };
                let messages = talk(&text, system);
                let firsts = if system { 1 } else { 0 };
                let whole = median(Box::new(|| {
                    chat::encode(&messages, &[], &options).unwrap().len()
                }));
                let start = Options {
                    add_generation_prompt: false,
                    ..options
                };
                let part = median(Box::new(|| {
                    chat::encode(&messages[..firsts], &[], &start)
                        .unwrap()
                        .len()
                }));
                let segments = chat::encode(&messages, &[], &options).unwrap();
                let encode = median(Box::new(|| {
                    let ids = segments
                        .iter()
                        .map(|s| tokenizer.encode(&s.text, s.control).unwrap().len());
                    ids.sum()
                }));
                let all = median(Box::new(|| {
                    let prompt = Prompt::chat(&tokenizer, messages.clone(), &[], &thinking, true);
                    prompt.unwrap().tokens.len()
                }));
                let clone = median(Box::new(|| messages.clone().len()));
                println!(
                    "TEMPLATE tokens={n} shape={} render_ms={whole:.2} system_render_ms={part:.2} \
                     tokenise_ms={encode:.2} chat_ms={all:.2} clone_messages_ms={clone:.2}",
                    if system { "system" } else { "user" }
                );
            }
        }
    }
}
