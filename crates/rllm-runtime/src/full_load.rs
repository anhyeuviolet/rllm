//! As many long sessions at once as the card has to hold, so that its memory can be measured from
//! outside. Sessions of the same length get the same prompt. They lie in other pages and in other
//! rows of a step, and still have to end in the same state with the same tokens.
use crate::{
    Result, RuntimeError,
    engine::Opened,
    model::{Feed, Model, Progress, Session},
};
use rllm_text::sampler::{Random, Sampling};
use std::time::Instant;

/// Tokens each session draws, the last ones of its length.
pub const TOKENS: usize = 64;

struct Run<'t> {
    prompt: &'t [u32],
    session: Session,
    random: Random,
    tokens: Vec<u32>,
}

/// Each load is the lengths of sessions that are there together, prompt and answer.
pub fn run(model: &mut Model<'_>, text: &[u32], loads: &[&[usize]]) -> Result<()> {
    let wrong = |what: String| Err(RuntimeError::Verification(what));
    for (i, load) in loads.iter().enumerate() {
        println!("LOAD {i} tokens={} of {load:?}", load.iter().sum::<usize>());
        // As the server runs, and empty, so that every prompt is read.
        model.keep_prefixes(None)?;
        let mut runs = Vec::new();
        for &length in *load {
            let prompt = (length.checked_sub(TOKENS).and_then(|n| text.get(..n)))
                .filter(|p| !p.is_empty())
                .ok_or_else(|| RuntimeError::Invalid(format!("no prompt for {length} tokens")))?;
            let Opened { session, cached } = model.open_prompt(prompt, None, length)?;
            if cached != 0 {
                return wrong(format!("{cached} tokens come from an empty store"));
            }
            runs.push(Run {
                prompt,
                session,
                random: Random::new(0),
                tokens: Vec::new(),
            });
        }
        let sampling = Sampling::default();
        let started = Instant::now();
        // One after the other, as the engine does.
        for r in &mut runs {
            while r.tokens.is_empty() {
                let rest = &r.prompt[r.session.len()..];
                let read = model.read(rest, &mut r.session, &sampling, &mut r.random)?;
                if let Progress::Drawn(token) = read {
                    r.tokens.push(token);
                }
            }
        }
        let read = started.elapsed().as_secs_f64();
        let started = Instant::now();
        // The last token is drawn and never fed back, and has its place all the same.
        for _ in 1..TOKENS {
            let last: Vec<[u32; 1]> = (runs.iter())
                .filter_map(|r| r.tokens.last().map(|&t| [t]))
                .collect();
            let mut feeds: Vec<Feed<'_>> = (runs.iter_mut().zip(&last))
                .map(|(r, last)| Feed {
                    session: &mut r.session,
                    tokens: last,
                    sampling: &sampling,
                    random: &mut r.random,
                })
                .collect();
            let drawn = model.step(&mut feeds);
            drop(feeds);
            for (r, drawn) in runs.iter_mut().zip(drawn) {
                r.tokens.push(drawn?[0]);
            }
        }
        println!(
            "TIME {i} read_seconds={read:.1} step_ms={:.2}",
            started.elapsed().as_secs_f64() * 1e3 / (TOKENS - 1) as f64
        );
        println!(
            "KV PAGES {:?} PEAK workspace,state,kv={:?}",
            model.kv_pages(),
            model.peak_bytes()
        );
        let mut ends: Vec<(usize, String, Vec<u32>)> = Vec::new();
        for r in &runs {
            let state = model.digest(&r.session)?;
            let length = r.prompt.len() + TOKENS;
            println!("STATE {state} {i}.{length} tokens={:?}", r.tokens);
            if let Some(other) = ends.iter().find(|e| e.0 == length)
                && (&other.1, &other.2) != (&state, &r.tokens)
            {
                return wrong(format!("two sessions of {length} tokens differ"));
            }
            ends.push((length, state, r.tokens.clone()));
        }
        for r in runs {
            model.close(r.session);
        }
        if model.kv_pages()[..2] != [0, 0] {
            return wrong(format!("KV pages are left: {:?}", model.kv_pages()));
        }
    }
    Ok(())
}
