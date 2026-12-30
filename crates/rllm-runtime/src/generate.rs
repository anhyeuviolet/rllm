//! From prompt tokens to text: read the prompt in chunks, then draw one token at a time.
use crate::{Result, RuntimeError, model::Model};
use rllm_text::{
    sampler::{Random, Sampling},
    stream::{Finish, Progress},
    tokenizer::Tokenizer,
};
use serde::Deserialize;
use std::{path::Path, time::Instant};

#[derive(Debug, Clone)]
pub struct Request {
    pub prompt: Vec<u32>,
    pub max_tokens: usize,
    pub sampling: Sampling,
    pub seed: u64,
    /// Text that ends the answer and is not part of it.
    pub stop: Vec<String>,
}

#[derive(Debug)]
pub struct Answer {
    /// Every drawn token, the end token included.
    pub tokens: Vec<u32>,
    pub finish: Finish,
    pub prompt_seconds: f64,
    /// From the start of cache setup to the first sampled token.
    pub ttft_seconds: f64,
    pub decode_seconds: f64,
}

/// The end tokens of `generation_config.json`.
pub fn end_tokens(checkpoint: &Path) -> Result<Vec<u32>> {
    #[derive(Deserialize)]
    struct Config {
        eos_token_id: Vec<u32>,
    }
    let bytes = std::fs::read(checkpoint.join("generation_config.json"))?;
    Ok(serde_json::from_slice::<Config>(&bytes)?.eos_token_id)
}

fn text_error(e: rllm_text::Error) -> RuntimeError {
    RuntimeError::Invalid(e.0)
}

/// Generates one answer. `on_text` gets each piece of text once, in order.
pub fn generate(
    model: &mut Model<'_>,
    tokenizer: &Tokenizer,
    end: &[u32],
    request: &Request,
    mut on_text: impl FnMut(&str) -> Result<()>,
) -> Result<Answer> {
    request.sampling.check().map_err(text_error)?;
    if request.prompt.is_empty() || request.max_tokens == 0 {
        return Err(RuntimeError::Invalid(
            "the prompt and max_tokens must not be empty".into(),
        ));
    }
    let mut progress =
        Progress::new(end, request.max_tokens, request.stop.clone()).map_err(text_error)?;
    let mut random = Random::new(request.seed);
    let started = Instant::now();
    // The last token of an answer is never fed back.
    let capacity = request.prompt.len().saturating_add(request.max_tokens - 1);
    let mut session = model.session(capacity)?;
    let mut id = model.prefill_and_draw(
        &request.prompt,
        &mut session,
        &request.sampling,
        &mut random,
    )?;
    let prompt_seconds = started.elapsed().as_secs_f64();
    let ttft_seconds = prompt_seconds;
    let decode_start = Instant::now();
    loop {
        let (text, finish) = progress.push(tokenizer, id).map_err(text_error)?;
        if !text.is_empty() {
            on_text(&text)?;
        }
        if let Some(finish) = finish {
            return Ok(Answer {
                tokens: progress.tokens,
                finish,
                prompt_seconds,
                ttft_seconds,
                decode_seconds: decode_start.elapsed().as_secs_f64(),
            });
        }
        id = model.forward_draw(
            &[i64::from(id)],
            &mut session,
            &request.sampling,
            &mut random,
        )?;
    }
}
