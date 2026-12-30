//! Single-session benchmark with one resident model, fresh cache per request.
//!
//! The cases come from `tools/target/ref/speed.py`, which gives the same token IDs to other
//! engines and reads the output of all. Every answer is saved as `ANSWERS_DIR/NAME-SEED.txt`.
use rllm_runtime::{
    Result, RuntimeError,
    generate::{Request, end_tokens, generate},
    kv_format::KvFormat,
    model::KvOptions,
    model::{Model, limits_for},
};
use rllm_text::{sampler::Sampling, tokenizer::Tokenizer};
use serde::Deserialize;
use serde_json::json;
use std::{path::PathBuf, time::Instant};

#[derive(Deserialize)]
struct Case {
    name: String,
    prompt: Vec<u32>,
    max_tokens: usize,
    /// Generate `max_tokens` tokens whatever they are.
    #[serde(default)]
    ignore_end: bool,
    /// Text that has to come within the first characters of the answer.
    passcode: Option<String>,
    #[serde(default)]
    passcode_within: usize,
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let [checkpoint, manifest, path, answers] = args.as_slice() else {
        return Err(RuntimeError::Invalid(
            "rllm-speed CHECKPOINT MANIFEST CASES.json ANSWERS_DIR".into(),
        ));
    };
    let cases: Vec<Case> = serde_json::from_slice(&std::fs::read(path)?)?;
    let capacity = cases
        .iter()
        .map(|c| c.prompt.len().saturating_add(c.max_tokens))
        .max()
        .ok_or_else(|| RuntimeError::Invalid("no cases".into()))?;
    let tokenizer = Tokenizer::load(checkpoint).map_err(|e| RuntimeError::Invalid(e.0))?;
    let end = end_tokens(checkpoint)?;
    let start = Instant::now();
    let limits = limits_for(1, capacity);
    let kv = KvOptions {
        format: KvFormat::from_env()?,
        ..Default::default()
    };
    let mut model = Model::open_with_kv(checkpoint, manifest, true, limits, kv)?;
    println!("LOAD seconds={:.3}", start.elapsed().as_secs_f64());
    for (i, case) in std::iter::once(&cases[0]).chain(&cases).enumerate() {
        let warmup = i == 0;
        let end = if case.ignore_end { &[] } else { &*end };
        for seed in 0..if warmup { 1 } else { 5 } {
            let request = Request {
                prompt: case.prompt.clone(),
                max_tokens: if warmup { 8 } else { case.max_tokens },
                sampling: Sampling::default(),
                seed,
                stop: vec![],
            };
            let mut output = String::new();
            let recorded = model.recording();
            let ans = generate(&mut model, &tokenizer, end, &request, |piece| {
                output.push_str(piece);
                Ok(())
            })?;
            if warmup {
                continue;
            }
            std::fs::write(answers.join(format!("{}-{seed}.txt", case.name)), &output)?;
            // A wrong answer still has a speed. `speed.py` fails the run at its end.
            let passcode_ok = case.passcode.as_ref().map(|passcode| {
                let first: String = output.chars().take(case.passcode_within).collect();
                first.contains(passcode)
            });
            let n = case.prompt.len();
            let k = ans.tokens.len();
            let elapsed = ans.prompt_seconds + ans.decode_seconds - ans.ttft_seconds;
            if k < 2 || elapsed <= 0.0 {
                return Err(RuntimeError::Verification(
                    "insufficient decode samples".into(),
                ));
            }
            let recording = model.recording().saturating_sub(recorded);
            println!(
                "R6 {}",
                json!({
                    "engine":"rllm","name":case.name,"seed":seed,"prompt":n,"tokens":k,
                    "ttft":ans.ttft_seconds,
                    "read":n as f64 / ans.ttft_seconds,"decode":(k-1) as f64 / elapsed,
                    "record_ms":recording.as_secs_f64() * 1e3,
                    "passcode_ok":passcode_ok,
                    "prefill":n as f64 / ans.prompt_seconds,
                    "peak_workspace_state_kv":model.peak_bytes()
                })
            );
        }
    }
    Ok(())
}
