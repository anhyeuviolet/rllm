//! What a request may ask of the draws beside a form: `logprobs`, the three penalties, `n` answers,
//! and a limit of the reasoning. And [`Steering`], which joins them with the form of
//! [`crate::constrain`] into the one [`Guide`] of an answer.
//!
//! The words of the errors are those of vLLM `3c944dca` (2026-12-03), `vllm/sampling_params.py`
//! and the `protocol.py` of each interface.
use crate::{App, constrain::Follow, error::ApiError, request::Fields};
use rllm_runtime::{
    Result,
    steer::{Guide, Steer, ThinkingLimit, Wanted},
};
use rllm_text::{
    sampler::Sampling,
    scores::{MOST_TOP, Penalties, Penalty, Scores},
    tokenizer::Tokenizer,
};
use serde_json::Value;
use std::{cell::RefCell, collections::VecDeque, rc::Rc};

/// What the fields ask for. The default: nothing.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Extras {
    pub penalty: Option<Penalty>,
    /// The log probability of every token, and of so many of the likeliest beside it.
    pub logprobs: Option<usize>,
    /// The most tokens of the reasoning.
    pub thinking: Option<usize>,
}

impl Extras {
    /// Of `/v1/chat/completions`. Without [`crate::Config::extras`] the fields are left where they
    /// are, for [`crate::policy::leftover`] to refuse as before.
    pub fn chat(app: &App, fields: &mut Fields) -> std::result::Result<Self, ApiError> {
        if app.config.extras.is_none() {
            return Ok(Self::default());
        }
        let on = fields.take::<bool>("logprobs")?.unwrap_or(false);
        const TOP: &str = "top_logprobs";
        let top = fields.take_int::<i64>(TOP)?.unwrap_or(0);
        if top < -1 {
            let message = "`top_logprobs` must be a positive value or -1.";
            return Err(ApiError::bad_request(message).at(TOP));
        }
        if top != 0 && !on {
            let message = "when using `top_logprobs`, `logprobs` must be set to true.";
            return Err(ApiError::bad_request(message).at(TOP));
        }
        Ok(Self {
            logprobs: on.then(|| most_top(app, top)).transpose()?,
            ..Self::shared(fields)?
        })
    }

    /// Of `/v1/completions`, where `logprobs` is the number.
    pub fn text(app: &App, fields: &mut Fields) -> std::result::Result<Self, ApiError> {
        if app.config.extras.is_none() {
            return Ok(Self::default());
        }
        const AT: &str = "logprobs";
        // As in chat, where it is the way to say none, and as before this server had the field.
        // vLLM takes it for 0.
        fields.forget(AT, &Value::Bool(false));
        let top = fields.take_int::<i64>(AT)?;
        if top.is_some_and(|top| top < -1) {
            let message = "`logprobs` must be a positive value or -1.";
            return Err(ApiError::bad_request(message).at(AT));
        }
        Ok(Self {
            logprobs: top.map(|top| most_top(app, top)).transpose()?,
            ..Self::shared(fields)?
        })
    }

    /// Of `/v1/responses`. `logprobs`: `include` asks for them.
    pub fn responses(
        app: &App,
        fields: &mut Fields,
        logprobs: bool,
    ) -> std::result::Result<Self, ApiError> {
        if app.config.extras.is_none() {
            return Ok(Self::default());
        }
        const TOP: &str = "top_logprobs";
        let top = fields.take_int::<i64>(TOP)?.unwrap_or(0);
        if top < -1 {
            let message = "`top_logprobs` must be a positive value or -1.";
            return Err(ApiError::bad_request(message).at(TOP));
        }
        // vLLM drops it without a word.
        if top != 0 && !logprobs {
            let message = "`top_logprobs` needs \"message.output_text.logprobs\" in `include`";
            return Err(ApiError::bad_request(message).at(TOP));
        }
        Ok(Self {
            logprobs: logprobs.then(|| most_top(app, top)).transpose()?,
            ..Self::shared(fields)?
        })
    }

    fn shared(fields: &mut Fields) -> std::result::Result<Self, ApiError> {
        let mut take = |name: &str| fields.take_float::<f64>(name);
        let presence = take("presence_penalty")?.unwrap_or(0.);
        let frequency = take("frequency_penalty")?.unwrap_or(0.);
        let repetition = take("repetition_penalty")?.unwrap_or(1.);
        for (name, x) in [
            ("presence_penalty", presence),
            ("frequency_penalty", frequency),
        ] {
            if !(-2. ..=2.).contains(&x) {
                let message = format!("{name} must be in [-2, 2], got {x:?}.");
                return Err(ApiError::bad_request(message));
            }
        }
        if repetition <= 0. {
            let message =
                format!("repetition_penalty must be greater than zero, got {repetition:?}.");
            return Err(ApiError::bad_request(message));
        }
        let penalty = Penalty {
            presence: presence as f32,
            frequency: frequency as f32,
            // Single precision holds neither end of what a double can be: the nearest it has.
            repetition: (repetition as f32).clamp(f32::MIN_POSITIVE, f32::MAX),
        };
        const BUDGET: &str = "thinking_token_budget";
        let thinking = match fields.take::<Value>(BUDGET)? {
            None => None,
            Some(value) if value == -1 => None,
            Some(value) => {
                let most = value.as_u64().ok_or_else(|| {
                    let message = "`thinking_token_budget` must be a non-negative integer or -1 \
                                   for unlimited.";
                    ApiError::bad_request(message).at(BUDGET)
                })?;
                Some(usize::try_from(most).unwrap_or(usize::MAX))
            }
        };
        Ok(Self {
            penalty: (!penalty.is_none()).then_some(penalty),
            logprobs: None,
            thinking,
        })
    }

    /// Whether a request asks for any of it.
    pub fn any(&self) -> bool {
        *self != Self::default()
    }
}

/// The least `thinking.budget_tokens` of `/v1/messages`.
pub const LEAST_BUDGET: i64 = 1024;

/// How many of the likeliest tokens to give: at most those that vLLM gives by default. -1 is all.
fn most_top(app: &App, top: i64) -> std::result::Result<usize, ApiError> {
    let top = match top {
        -1 => app.tokenizer.vocab_size(),
        top => usize::try_from(top).unwrap_or(usize::MAX),
    };
    if top > MOST_TOP {
        let message = format!(
            "Requested sample logprobs of {top}, which is greater than max allowed: {MOST_TOP}"
        );
        return Err(ApiError::bad_request(message).at("logprobs"));
    }
    Ok(top)
}

/// Takes `n`, the number of answers.
///
/// At most as many as the engine runs at once ([`crate::Config::extras`]). They would else wait
/// for one another in the queue, and a stream of them all would stand still in the middle.
pub fn answers(
    app: &App,
    fields: &mut Fields,
    sampling: &Sampling,
) -> std::result::Result<usize, ApiError> {
    let Some(most) = app.config.extras else {
        return Ok(1);
    };
    let n = fields.take_int::<i64>("n")?.unwrap_or(1);
    let message = match usize::try_from(n) {
        Ok(1) => return Ok(1),
        Err(_) | Ok(0) => format!("n must be at least 1, got {n}."),
        Ok(n) if n > most => format!("n must be at most {most}, got {n}."),
        // They would all be the same.
        Ok(n) if sampling.temperature == 0. => {
            format!("n must be 1 when using greedy sampling, got {n}.")
        }
        Ok(n) => return Ok(n),
    };
    Err(ApiError::bad_request(message))
}

/// Where the scores of the drawn tokens wait for the text of their tokens.
pub(crate) type Scored = Rc<RefCell<VecDeque<Scores>>>;

/// All that one answer has to heed, on the engine thread.
pub(crate) struct Steering {
    form: Option<Follow>,
    penalties: Option<Rc<RefCell<Penalties>>>,
    limit: Option<ThinkingLimit>,
    wanted: Option<Wanted>,
}

impl Steering {
    /// None for an answer that is drawn as it comes. `penalties` have seen the `prompt` already.
    pub fn new(
        form: Option<Follow>,
        penalties: Option<Penalties>,
        extras: Extras,
        prompt: &[u32],
        tokenizer: &Tokenizer,
    ) -> Option<Self> {
        let marks = || {
            Some((
                tokenizer.special("<think>")?,
                tokenizer.special("</think>")?,
            ))
        };
        let limit = extras
            .thinking
            .and_then(|most| Some(ThinkingLimit::new(most, marks()?, prompt)));
        let wanted = extras.logprobs.map(|top| Wanted {
            top,
            ..Wanted::default()
        });
        let any = form.is_some() || penalties.is_some() || limit.is_some() || wanted.is_some();
        any.then(|| Self {
            form,
            penalties: penalties.map(|p| Rc::new(RefCell::new(p))),
            limit,
            wanted,
        })
    }

    /// Where the scores go, if it asks for them.
    pub fn scored(&self) -> Option<Scored> {
        self.wanted.as_ref().map(|wanted| wanted.to.clone())
    }
}

impl Guide for Steering {
    fn steer(&mut self, work: &mut usize) -> Result<Steer> {
        Ok(Steer {
            allowed: (self.form.as_mut().map(|form| form.allowed(work))).transpose()?,
            penalties: self.penalties.clone(),
            force: self.limit.as_ref().and_then(ThinkingLimit::forced),
            scores: self.wanted.clone(),
            instead: self.form.as_ref().and_then(Follow::instead),
        })
    }

    fn room(&self) -> usize {
        match &self.limit {
            Some(limit) if self.keeps_drafts() => limit.room(),
            _ => 1,
        }
    }

    /// A limit alone changes no draw before the one that it forces.
    fn keeps_drafts(&self) -> bool {
        self.form.is_none() && self.penalties.is_none() && self.wanted.is_none()
    }

    fn cut(&self) -> Option<u32> {
        self.limit.as_ref().map(ThinkingLimit::cut)
    }

    /// Only a form has masks to find, and none while the answer reasons.
    fn works(&self) -> bool {
        self.form.as_ref().is_some_and(Follow::works)
    }

    fn drawn(&mut self, id: u32) -> Result<()> {
        if let Some(limit) = &mut self.limit {
            limit.drawn(id);
        }
        // What the model did not write is not repeated where it writes it.
        let own = !self.form.as_ref().is_some_and(Follow::notes);
        if let Some(penalties) = self.penalties.as_ref().filter(|_| own) {
            penalties.borrow_mut().drawn(id);
        }
        if let Some(form) = &mut self.form {
            form.drawn(id);
        }
        Ok(())
    }
}
