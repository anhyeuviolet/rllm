//! Speed of decode steps with several rows, and of several sessions side by side.
//!
//! The cases come from `tools/target/ref/batch_speed.py`, which gives the same token IDs to
//! vLLM and reads the output of both. Every answer is saved as `ANSWERS_DIR/NAME-SESSIONSx-SEED.txt`.
use rllm_runtime::{
    Result, RuntimeError,
    engine::{Engine, Event, Job, Taken},
    kv,
    kv_format::KvFormat,
    model::{Feed, KvOptions, Model, limits_for},
};
use rllm_text::{
    sampler::{Random, Sampling},
    tokenizer::Tokenizer,
};
use serde::Deserialize;
use serde_json::json;
use std::{
    cell::RefCell,
    path::{Path, PathBuf},
    rc::Rc,
    time::Instant,
};

#[derive(Deserialize)]
struct Case {
    name: String,
    max_tokens: usize,
    /// One prompt per session, all different.
    prompts: Vec<Vec<u32>>,
}

/// Sessions, then consecutive tokens of each.
const SHAPES: [(usize, usize); 8] = [
    (1, 1),
    (2, 1),
    (4, 1),
    (8, 1),
    (16, 1),
    (1, 4),
    (2, 4),
    (4, 4),
];
const STEPS: usize = 64;

fn median(mut x: Vec<f64>) -> f64 {
    x.sort_by(f64::total_cmp);
    x[x.len() / 2]
}

/// Milliseconds of one step for every shape, with `past` tokens read in every session.
fn steps(model: &mut Model<'_>, prompts: &[Vec<u32>], past: usize) -> Result<()> {
    let sampling = Sampling::default();
    for (sessions, tokens) in SHAPES {
        let mut open = Vec::new();
        for i in 0..sessions {
            // Other text for every session, so that they route to other experts.
            let prompt = &prompts[i % prompts.len()][i * 1000..][..past];
            let mut session = model.session(past + (STEPS + 2) * tokens)?;
            let mut random = Random::new(i as u64);
            let first = model.prefill_and_draw(prompt, &mut session, &sampling, &mut random)?;
            open.push((session, random, vec![first; tokens]));
        }
        let mut times = Vec::new();
        for _ in 0..STEPS + 2 {
            let start = Instant::now();
            let mut feeds: Vec<_> = open
                .iter_mut()
                .map(|(session, random, tokens)| Feed {
                    session,
                    tokens,
                    sampling: &sampling,
                    random,
                })
                .collect();
            let drawn = model.step(&mut feeds);
            times.push(start.elapsed().as_secs_f64() * 1e3);
            for ((_, _, tokens), drawn) in open.iter_mut().zip(drawn) {
                *tokens = drawn?;
            }
        }
        // The first step of a new number of rows records its graph. Shapes of several tokens
        // come after those of as many sessions, so they find it recorded.
        let record = (tokens == 1).then_some(times[0]);
        println!(
            "STEP {}",
            json!({"past": past, "sessions": sessions, "tokens": tokens,
                   "ms": median(times.split_off(2)), "record_ms": record})
        );
    }
    Ok(())
}

/// Runs the first `k` prompts of a case at once.
fn side_by_side(
    model: &mut Model<'_>,
    case: &Case,
    k: usize,
    tokenizer: &Tokenizer,
    answers: &Path,
) -> Result<()> {
    let mut engine = Engine::new(&mut *model, k);
    let start = Instant::now();
    let mut stamps = Vec::new();
    for (seed, prompt) in case.prompts[..k].iter().enumerate() {
        let mine = Rc::new(RefCell::new(Vec::new()));
        let to = mine.clone();
        let job = Job {
            prompt: prompt.clone(),
            shared: None,
            max_tokens: case.max_tokens,
            end: Vec::new(),
            sampling: Sampling::default(),
            seed: seed as u64,
            // End tokens are ignored, here and in vLLM.
            on_token: Box::new(move |slice| {
                let now = start.elapsed().as_secs_f64();
                to.borrow_mut().extend(slice.iter().map(|&id| (now, id)));
                Ok(Taken {
                    used: slice.len(),
                    finish: None,
                })
            }),
        };
        engine
            .submit(job)
            .map_err(|e| RuntimeError::Invalid(format!("rejected: {e:?}")))?;
        stamps.push(mine);
    }
    while !engine.idle() {
        for event in engine.step() {
            if let Event::Failed { error, .. } = event {
                return Err(error);
            }
        }
    }
    let (times, ids): (Vec<Vec<f64>>, Vec<Vec<u32>>) =
        stamps.iter().map(|s| s.take().into_iter().unzip()).unzip();
    println!(
        "BATCH {}",
        json!({"engine": "rllm", "name": case.name, "sessions": k, "stamps": times,
               "prompts": case.prompts[..k].iter().map(Vec::len).collect::<Vec<_>>()})
    );
    for (seed, ids) in ids.iter().enumerate() {
        let text = tokenizer
            .decode(ids)
            .map_err(|e| RuntimeError::Invalid(e.0))?;
        std::fs::write(answers.join(format!("{}-{k}x-{seed}.txt", case.name)), text)?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let [checkpoint, manifest, cases, answers] = args.as_slice() else {
        return Err(RuntimeError::Invalid(
            "rllm-batch-speed CHECKPOINT MANIFEST CASES.json ANSWERS_DIR".into(),
        ));
    };
    let tokenizer = Tokenizer::load(checkpoint).map_err(|e| RuntimeError::Invalid(e.0))?;
    let cases: Vec<Case> = serde_json::from_slice(&std::fs::read(cases)?)?;
    let total = |c: &Case| -> Vec<u64> {
        let tokens = c.prompts.iter().map(|p| (p.len() + c.max_tokens) as u64);
        tokens.collect()
    };
    let longest = cases.iter().flat_map(total).max().unwrap_or_default();
    let limits = limits_for(16, longest as usize);
    let config =
        rllm_checkpoint::qwen4::Config::parse(&std::fs::read(checkpoint.join("config.json"))?)?;
    let format = KvFormat::from_env()?;
    let layout = kv::layout(&config.text_config, limits.positions(), format)?;
    let pages = |c: &Case| total(c).iter().map(|&n| layout.pages(n)).sum::<usize>();
    let pages = cases
        .iter()
        .map(pages)
        .max()
        .unwrap_or_default()
        .max(16 * layout.pages(16_000 + 1000));
    let options = KvOptions {
        pages: Some(pages),
        format,
        ..Default::default()
    };
    let mut model = Model::open_with_kv(checkpoint, manifest, true, limits, options)?;
    let text = cases
        .iter()
        .max_by_key(|c| c.prompts.iter().map(Vec::len).min())
        .ok_or_else(|| RuntimeError::Invalid("no cases".into()))?;
    for past in [1000, 16_000] {
        steps(&mut model, &text.prompts, past)?;
    }
    for case in &cases {
        for k in 1..=case.prompts.len() {
            side_by_side(&mut model, case, k, &tokenizer, answers)?;
        }
    }
    println!("PEAK workspace,state,kv={:?}", model.peak_bytes());
    Ok(())
}
