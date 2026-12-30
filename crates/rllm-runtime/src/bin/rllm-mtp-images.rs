//! How many drafts of the MTP layer are right after prompts with images, with each choice of what
//! the layer sees of them: as vLLM drafts (the text embedding of `<|image_pad|>`, positions by the
//! index; the default of the service), and with the images seen (their vectors and the positions
//! (T, H, W) of the model; [`Model::let_drafts_see_images`], which no flag sets).
//!
//! PROMPTS.json is what `tools/target/ref/image_prompts.py make-prompts` writes: a list of `{name,
//! ids, images: [{image, start, tokens, grid_thw}]}`. CARD is the card of `vision.py make`, whose
//! `IMAGE/merger.safetensors` holds the vectors of each image (`out`, BF16). Every prompt is
//! answered greedy for `--tokens` tokens, first with plain steps, then with drafts of `--depth`
//! under each choice; the answers must be the same, token for token. Lines:
//!   LOAD {...}
//!   SHARE {"prompt", "sees_images", "drafted", "right", "share", "tokens", "same"}
//!   TOTAL {"sees_images", "drafted", "right", "share"}
//!   MTP IMAGES DONE
//! The code is 1 when an answer with drafts is not the one of plain steps. One card, no front, no
//! kept prefixes; keys and values as `RLLM_KV_FORMAT` says.
use rllm_runtime::{
    Result, RuntimeError,
    generate::end_tokens,
    kv,
    kv_format::KvFormat,
    model::{
        DraftFeed, Feed, KvOptions, Model, limits_for,
        mtp::{DraftHead, MTP_DEPTH, Mtp},
    },
    prompt_image::PromptImage,
    replay_images::{ImageEntry, card_image},
};
use rllm_text::sampler::{Random, Sampling};
use serde::Deserialize;
use serde_json::json;
use std::{path::PathBuf, time::Instant};

const USAGE: &str = "rllm-mtp-images CHECKPOINT MANIFEST PROMPTS.json CARD [--depth 1..3] \
                     [--tokens N] [--draft-head bf16|fp8|2bit]";
fn invalid(what: impl Into<String>) -> RuntimeError {
    RuntimeError::Invalid(what.into())
}

#[derive(Debug, Deserialize)]
struct Prompt {
    name: String,
    ids: Vec<u32>,
    images: Vec<ImageEntry>,
}

struct Args {
    paths: [PathBuf; 4],
    depth: usize,
    tokens: usize,
    head: DraftHead,
}

fn args(mut given: impl Iterator<Item = String>) -> Result<Args> {
    let mut paths = Vec::new();
    let (mut depth, mut tokens, mut head) = (MTP_DEPTH, 128, DraftHead::default());
    while let Some(arg) = given.next() {
        if !arg.starts_with("--") {
            paths.push(PathBuf::from(arg));
            continue;
        }
        let value = given.next().ok_or_else(|| invalid(USAGE))?;
        let number = || {
            value
                .parse::<usize>()
                .map_err(|_| invalid(format!("{arg} {value}")))
        };
        match arg.as_str() {
            "--depth" => depth = number()?,
            "--tokens" => tokens = number()?,
            "--draft-head" => head = value.parse().map_err(invalid)?,
            _ => return Err(invalid(USAGE)),
        }
    }
    if !(1..=MTP_DEPTH).contains(&depth) || tokens == 0 {
        return Err(invalid(USAGE));
    }
    let paths = paths.try_into().map_err(|_| invalid(USAGE))?;
    Ok(Args {
        paths,
        depth,
        tokens,
        head,
    })
}

/// A greedy answer of `most` tokens: with plain steps at depth 0, else with drafts. And how many
/// drafts the model checked, and how many of them it took.
fn answer(
    model: &mut Model<'_>,
    prompt: &[u32],
    images: &[PromptImage],
    (depth, most): (usize, usize),
    end: &[u32],
) -> Result<(Vec<u32>, usize, usize)> {
    let greedy = Sampling::default();
    let mut random = Random::new(0);
    let mut session = model.session_for(prompt.len() + most, depth > 0)?;
    if depth > 0 && !session.drafts() {
        return Err(invalid("the session opened without drafts"));
    }
    session.set_images(images.to_vec())?;
    let mut answer = vec![model.prefill_and_draw(prompt, &mut session, &greedy, &mut random)?];
    let (mut drafted, mut right) = (0, 0);
    while answer.len() < most && !answer.last().is_some_and(|t| end.contains(t)) {
        let token = *answer.last().expect("a first token");
        if depth == 0 {
            let feed = Feed {
                session: &mut session,
                tokens: &[token],
                sampling: &greedy,
                random: &mut random,
            };
            answer.extend(model.step(&mut [feed]).remove(0)?);
            continue;
        }
        let feed = DraftFeed {
            session: &mut session,
            token,
            depth,
            most: most - answer.len(),
            end,
            sampling: &greedy,
            random: &mut random,
        };
        let drawn = model.step_drafting(&mut [feed]).remove(0)?;
        if let Some(fault) = drawn.fault {
            return Err(invalid(format!("the MTP layer gave up: {fault}")));
        }
        drafted += drawn.drafted;
        right += drawn.tokens.len() - 1;
        answer.extend(drawn.tokens);
    }
    model.close(session);
    Ok((answer, drafted, right))
}

fn main() -> Result<()> {
    let Args {
        paths: [checkpoint, manifest, prompts, card],
        depth,
        tokens: most,
        head,
    } = args(std::env::args().skip(1))?;
    let prompts: Vec<Prompt> = serde_json::from_slice(&std::fs::read(prompts)?)?;
    let mut read = Vec::new();
    for prompt in &prompts {
        let images = prompt.images.iter().map(|e| card_image(&card, e));
        read.push(images.collect::<Result<Vec<_>>>()?);
    }
    let longest = prompts.iter().map(|p| p.ids.len()).max();
    let positions = longest.ok_or_else(|| invalid("no prompts"))? + most;
    let format = KvFormat::from_env()?;
    let config = std::fs::read(checkpoint.join("config.json"))?;
    let text = rllm_checkpoint::qwen4::Config::parse(&config)?.text_config;
    let limits = limits_for(1, positions);
    let layout = kv::layout(&text, limits.positions(), format)?;
    let options = KvOptions {
        pages: Some(layout.pages(positions as u64)),
        format,
        ..Default::default()
    };
    let start = Instant::now();
    let mut model = Model::open_with_kv(&checkpoint, &manifest, true, limits, options)?;
    let own_pages = Mtp::pages(&text, &[positions as u64], format)?;
    let mtp = Mtp::load(&model, limits.positions() as usize, 1, own_pages, head)?;
    model.attach_mtp(mtp)?;
    model.synchronize()?;
    println!(
        "LOAD {}",
        json!({"seconds": start.elapsed().as_secs_f64(), "format": format.to_string(),
               "draft_head": head.to_string(), "depth": depth, "tokens": most,
               "prompts": prompts.len(), "positions": positions})
    );
    let end = end_tokens(&checkpoint)?;
    let mut failed = false;
    let mut totals = [(0, 0); 2];
    for (prompt, images) in prompts.iter().zip(&read) {
        let plain = answer(&mut model, &prompt.ids, images, (0, most), &end)?.0;
        for (sees, total) in [false, true].into_iter().zip(&mut totals) {
            model.let_drafts_see_images(sees)?;
            let (got, drafted, right) =
                answer(&mut model, &prompt.ids, images, (depth, most), &end)?;
            let same = got == plain;
            failed |= !same;
            (total.0, total.1) = (total.0 + drafted, total.1 + right);
            println!(
                "SHARE {}",
                json!({"prompt": prompt.name, "sees_images": sees, "drafted": drafted,
                       "right": right, "share": right as f64 / drafted.max(1) as f64,
                       "tokens": got.len(), "same": same})
            );
        }
        model.let_drafts_see_images(false)?;
    }
    for (sees, (drafted, right)) in [false, true].into_iter().zip(totals) {
        println!(
            "TOTAL {}",
            json!({"sees_images": sees, "drafted": drafted, "right": right,
                   "share": right as f64 / drafted.max(1) as f64})
        );
    }
    if failed {
        return Err(RuntimeError::Verification(
            "an answer with drafts is not the one of plain steps".into(),
        ));
    }
    println!("MTP IMAGES DONE");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arguments_are_read_or_refused() {
        let read = |line: &str| args(line.split(' ').map(str::to_owned));
        let a = read("c m p k").unwrap();
        assert_eq!(
            (a.depth, a.tokens, a.head),
            (MTP_DEPTH, 128, DraftHead::Bf16)
        );
        let b = read("c m p k --depth 2 --tokens 64 --draft-head fp8").unwrap();
        assert_eq!((b.depth, b.tokens, b.head), (2, 64, DraftHead::Fp8));
        assert_eq!(b.paths[3], PathBuf::from("k"));
        for bad in [
            "c m p",
            "c m p k q",
            "c m p k --depth 0",
            "c m p k --depth 4",
            "c m p k --tokens 0",
            "c m p k --what 1",
        ] {
            assert!(read(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_prompt_file_of_image_prompts_reads() {
        let file = r#"[{"name": "image_first", "ids": [1, 2, 3],
                        "images": [{"image": "a", "start": 1, "tokens": 4, "grid_thw": [1, 4, 4]}]}]"#;
        let prompts: Vec<Prompt> = serde_json::from_str(file).unwrap();
        assert_eq!(prompts[0].images[0].grid_thw, [1, 4, 4]);
        let card = std::env::temp_dir().join("rllm-mtp-images-no-card");
        let mut odd = prompts.into_iter().next().unwrap().images.remove(0);
        odd.tokens = 5;
        assert!(
            card_image(&card, &odd)
                .unwrap_err()
                .to_string()
                .contains("not one of 5 tokens")
        );
    }
}
