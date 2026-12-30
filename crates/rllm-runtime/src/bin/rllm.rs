//! `rllm generate`: text in, text out, on one card.
use rllm_runtime::{
    Result, RuntimeError,
    generate::{Request, end_tokens, generate},
    model::{DEFAULT_POSITIONS, Model, limits_for},
};
use rllm_text::{
    chat::{Options, render_tokens},
    sampler::Sampling,
    tokenizer::Tokenizer,
};
use serde_json::{Value, json};
use std::{io::Write, path::PathBuf};

const USAGE: &str = "rllm generate CHECKPOINT MANIFEST_DIR TEXT [options]
  --messages        TEXT is a JSON list of chat messages instead of one user message
  --raw             TEXT is continued as it is, without the chat template
  --ids             TEXT is the path of a JSON list of token IDs to continue
  --effort LEVEL    off, low, high or xhigh (default high)
  --max-tokens N    default 2048
  --temperature X   default 1, 0 always takes the best token
  --top-k N         default 20, 0 is off
  --top-p X         default 0.95
  --min-p X         default 0.05
  --seed N          default 0
  --stop TEXT       may be repeated
  --window          stream layers through a small card instead of keeping them on it
  --json FILE       also write the tokens, the text and the times";

struct Args {
    checkpoint: PathBuf,
    manifest: PathBuf,
    text: String,
    messages: bool,
    raw: bool,
    ids: bool,
    effort: Option<String>,
    max_tokens: usize,
    sampling: Sampling,
    seed: u64,
    stop: Vec<String>,
    window: bool,
    json: Option<PathBuf>,
}

fn parse(mut args: impl Iterator<Item = String>) -> Option<Args> {
    if args.next()? != "generate" {
        return None;
    }
    let mut out = Args {
        checkpoint: args.next()?.into(),
        manifest: args.next()?.into(),
        text: args.next()?,
        messages: false,
        raw: false,
        ids: false,
        effort: None,
        max_tokens: 2048,
        sampling: Sampling::default(),
        seed: 0,
        stop: Vec::new(),
        window: false,
        json: None,
    };
    while let Some(flag) = args.next() {
        let mut value = || args.next();
        match flag.as_str() {
            "--messages" => out.messages = true,
            "--raw" => out.raw = true,
            "--ids" => out.ids = true,
            "--window" => out.window = true,
            "--effort" => out.effort = Some(value()?),
            "--max-tokens" => out.max_tokens = value()?.parse().ok().filter(|&n| n > 0)?,
            "--temperature" => out.sampling.temperature = value()?.parse().ok()?,
            "--top-k" => out.sampling.top_k = value()?.parse().ok()?,
            "--top-p" => out.sampling.top_p = value()?.parse().ok()?,
            "--min-p" => out.sampling.min_p = value()?.parse().ok()?,
            "--seed" => out.seed = value()?.parse().ok()?,
            "--stop" => out.stop.push(value()?),
            "--json" => out.json = Some(value()?.into()),
            _ => return None,
        }
    }
    // Each of these reads TEXT in its own way, and only chat has a thinking effort.
    let forms = [out.messages, out.raw, out.ids];
    let chat = !out.raw && !out.ids;
    (forms.iter().filter(|&&f| f).count() <= 1 && (chat || out.effort.is_none())).then_some(out)
}

fn main() -> Result<()> {
    let invalid = |e: rllm_text::Error| RuntimeError::Invalid(e.0);
    let args =
        parse(std::env::args().skip(1)).ok_or_else(|| RuntimeError::Invalid(USAGE.into()))?;
    args.sampling.check().map_err(invalid)?;
    let tokenizer = Tokenizer::load(&args.checkpoint).map_err(invalid)?;
    let end = end_tokens(&args.checkpoint)?;
    let prompt = if args.ids {
        let ids: Vec<u32> = serde_json::from_slice(&std::fs::read(&args.text)?)?;
        // Rejects IDs outside the vocabulary.
        tokenizer.decode(&ids).map(|_| ids)
    } else if args.raw {
        tokenizer.encode(&args.text, false)
    } else {
        let messages: Vec<Value> = if args.messages {
            serde_json::from_str(&args.text)?
        } else {
            vec![json!({"role": "user", "content": args.text})]
        };
        let options = Options {
            reasoning_effort: args.effort.as_deref(),
            ..Options::default()
        };
        render_tokens(&tokenizer, &messages, &[], &options)
    }
    .map_err(invalid)?;
    let request = Request {
        prompt,
        max_tokens: args.max_tokens,
        sampling: args.sampling,
        seed: args.seed,
        stop: args.stop,
    };
    let positions = request.prompt.len().saturating_add(request.max_tokens);
    if positions > DEFAULT_POSITIONS {
        return Err(RuntimeError::Invalid(format!(
            "{} prompt tokens and {} new ones exceed {DEFAULT_POSITIONS} positions",
            request.prompt.len(),
            request.max_tokens
        )));
    }
    let limits = limits_for(1, positions);
    let mut model = Model::open(&args.checkpoint, &args.manifest, !args.window, limits)?;
    let mut shown = String::new();
    let mut stdout = std::io::stdout();
    println!("---");
    let answer = generate(&mut model, &tokenizer, &end, &request, |text| {
        shown += text;
        stdout.write_all(text.as_bytes())?;
        Ok(stdout.flush()?)
    })?;
    println!("\n---");
    println!(
        "GENERATED prompt={} tokens={} finish={:?} prompt_seconds={:.3} decode_seconds={:.3}",
        request.prompt.len(),
        answer.tokens.len(),
        answer.finish,
        answer.prompt_seconds,
        answer.decode_seconds
    );
    println!("PEAK workspace,state,kv={:?}", model.peak_bytes());
    if let Some(path) = args.json {
        let report = json!({
            "prompt": request.prompt, "tokens": answer.tokens, "text": shown,
            "finish": format!("{:?}", answer.finish),
            "prompt_seconds": answer.prompt_seconds, "decode_seconds": answer.decode_seconds,
        });
        std::fs::write(path, serde_json::to_vec_pretty(&report)?)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options_are_checked_before_anything_loads() {
        let run = |line: &str| parse(line.split_whitespace().map(String::from));
        let a = run("generate c m hi --effort low --stop a --stop b --top-k 0 --seed 7").unwrap();
        assert_eq!((a.stop.len(), a.sampling.top_k, a.seed), (2, 0, 7));
        assert_eq!(a.effort.as_deref(), Some("low"));
        assert!(run("generate c m hi --raw").is_some());
        for bad in [
            "",
            "serve c m hi",
            "generate c m",
            "generate c m hi --max-tokens 0",
            "generate c m hi --top-p",
            "generate c m hi --what",
            "generate c m hi --raw --effort low",
            "generate c m hi --raw --ids",
        ] {
            assert!(run(bad).is_none(), "{bad}");
        }
    }
}
