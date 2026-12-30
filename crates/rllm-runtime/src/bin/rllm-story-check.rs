//! Why an answer falls into a loop: does the model choose that, or is the state of the decode
//! path wrong?
//!
//! Generates `story` seed 0 as `rllm-speed` does, after the same cases. Then, at every position up
//! to a little past the point where the answer starts to repeat:
//!
//! * `decode`: logits of the path that draws one token at a time, fed the same tokens again;
//! * `prefill`: logits of a new session that reads everything up to there in one piece;
//! * `whole`: logits of one session that reads the whole text at once. This is another valid
//!   computation, so its distance to `prefill` is what rounding alone does.
//!
//! The states of the sessions are compared every [`MARK`] tokens, layer by layer, with a prompt
//! read in two pieces as the yardstick. Last, many seeds give the share of answers that loop.
//!
//! Every part is measured and written by itself, so a failed one leaves the others. This program
//! only measures. `tools/target/ref/story_check.py` reads the files in OUT, adds vLLM and judges.
use rllm_checkpoint::fp8::bf16_to_f32;
use rllm_runtime::{
    Result, RuntimeError,
    engine::{Engine, Event, Job, Taken},
    generate::{Request, end_tokens, generate},
    kv,
    kv_format::KvFormat,
    model::{Feed, KvOptions, Model, limits_for},
};
use rllm_text::{
    sampler::{Random, Sampling},
    stream::{Finish, Progress},
    tokenizer::Tokenizer,
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    cell::RefCell,
    collections::BTreeMap,
    path::{Path, PathBuf},
    rc::Rc,
    time::Instant,
};

const STORY: &str = "story";
const VOCAB: usize = 248_320;
/// Sessions side by side while many seeds are drawn.
const ROWS: usize = 8;
/// Tokens between two comparisons of the state.
const MARK: usize = 32;
/// Positions after the start of the loop that are still compared, and the most in total.
const AFTER: usize = 48;
const MOST: usize = 1000;
/// 12288 in BF16, twice.
const LARGE: u32 = 0x4640_4640;

#[derive(Deserialize)]
struct Case {
    name: String,
    prompt: Vec<u32>,
    max_tokens: usize,
    #[serde(default)]
    ignore_end: bool,
}

#[derive(Clone, Default)]
struct Answer {
    tokens: Vec<u32>,
    text: String,
    finish: Option<Finish>,
}

type State = Vec<(String, Vec<f32>)>;

fn failed(what: String) -> RuntimeError {
    RuntimeError::Verification(what)
}

fn text_error(e: rllm_text::Error) -> RuntimeError {
    RuntimeError::Invalid(e.0)
}

fn wide(ids: &[u32]) -> Vec<i64> {
    ids.iter().map(|&id| i64::from(id)).collect()
}

fn floats(logits: &[u16]) -> Vec<f32> {
    logits.iter().map(|&v| bf16_to_f32(v)).collect()
}

/// Where the tokens start to repeat with a period of up to 64, to the end of the answer.
fn loop_start(ids: &[u32]) -> Option<usize> {
    let starts = (1..=64).filter_map(|period| {
        let pairs = ids.iter().rev().zip(ids.iter().rev().skip(period));
        let same = pairs.take_while(|(a, b)| a == b).count();
        (same >= (3 * period).max(16)).then(|| ids.len() - same - period)
    });
    starts.min()
}

/// What the logits say about `token` and which tokens are ahead, before and after the filters.
fn view(logits: &[f32], token: u32) -> Value {
    let bad = logits.iter().filter(|x| !x.is_finite()).count();
    if bad > 0 {
        return json!({"not_finite": bad});
    }
    let mut order: Vec<u32> = (0..logits.len() as u32).collect();
    let at = |id: u32| logits[id as usize];
    let by = |a: &u32, b: &u32| at(*b).total_cmp(&at(*a)).then(a.cmp(b));
    order.select_nth_unstable_by(20, by);
    order.truncate(20);
    order.sort_unstable_by(by);
    let p = softmax(logits);
    let top: Vec<_> = order
        .iter()
        .map(|&id| json!([id, p[id as usize], at(id)]))
        .collect();
    let rank = 1 + logits.iter().filter(|&&x| x > at(token)).count();
    // What the sampler keeps, with the settings of the service.
    let kept = Sampling::default().candidates(logits).unwrap_or_default();
    json!({"not_finite": 0, "p": p[token as usize], "rank": rank, "top": top, "kept": kept})
}

fn softmax(logits: &[f32]) -> Vec<f64> {
    let best = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut p: Vec<f64> = logits.iter().map(|x| f64::from(x - best).exp()).collect();
    let total: f64 = p.iter().sum();
    p.iter_mut().for_each(|x| *x /= total);
    p
}

/// Half the sum of the differences of the probabilities: 0 alike, 1 nothing in common.
fn distance(a: &[f32], b: &[f32]) -> f64 {
    let (a, b) = (softmax(a), softmax(b));
    a.iter().zip(&b).map(|(a, b)| (a - b).abs()).sum::<f64>() / 2.0
}

/// |a - b| / |b|. Not finite when a value is not, which JSON turns into null.
fn rel(a: &[f32], b: &[f32]) -> f64 {
    let (mut diff, mut size) = (0.0, 0.0);
    for (&a, &b) in a.iter().zip(b) {
        let (a, b) = (f64::from(a), f64::from(b));
        diff += (a - b) * (a - b);
        size += b * b;
    }
    if diff == 0.0 {
        return 0.0;
    }
    diff.sqrt() / size.sqrt().max(1e-30)
}

fn state_errors(a: &State, b: &State) -> Result<BTreeMap<String, f64>> {
    let pairs = a.iter().zip(b).map(|((name, a), (other, b))| {
        if name != other || a.len() != b.len() {
            return Err(failed(format!("{name} and {other} do not match")));
        }
        Ok((name.clone(), rel(a, b)))
    });
    pairs.collect()
}

/// For every token the largest error of its keys or values in any layer.
fn by_token(a: &State, b: &State) -> Vec<f64> {
    let mut worst = Vec::new();
    for ((name, a), (_, b)) in a.iter().zip(b) {
        if name.ends_with(".keys") || name.ends_with(".values") {
            let (a, b) = (a.chunks(512), b.chunks(512));
            worst.resize(worst.len().max(a.len()), 0.0);
            for (worst, (a, b)) in worst.iter_mut().zip(a.zip(b)) {
                let error = rel(a, b);
                // NaN has to win.
                if error.is_nan() || error > *worst {
                    *worst = error;
                }
            }
        }
    }
    worst
}

struct Check<'a, 'm> {
    model: &'a mut Model<'m>,
    tokenizer: &'a Tokenizer,
    end: &'a [u32],
    story: &'a Case,
    out: &'a Path,
    failures: usize,
}

impl Check<'_, '_> {
    /// Runs one part. Its failure is counted and does not stop the others.
    fn part<T>(&mut self, name: &str, run: impl FnOnce(&mut Self) -> Result<T>) -> Option<T> {
        let started = Instant::now();
        let result = run(self);
        let seconds = started.elapsed().as_secs_f64();
        match result {
            Ok(value) => {
                println!("PART {name} ok seconds={seconds:.1}");
                Some(value)
            }
            Err(e) => {
                println!("PART {name} FAILED seconds={seconds:.1}: {e}");
                self.failures += 1;
                None
            }
        }
    }

    fn save(&self, name: &str, value: &Value) -> Result<()> {
        Ok(std::fs::write(
            self.out.join(name),
            serde_json::to_vec(value)?,
        )?)
    }

    fn capacity(&self) -> usize {
        self.story.prompt.len() + self.story.max_tokens - 1
    }

    /// `rllm-speed` up to and with `story` seed 0, through the same function.
    fn as_speed(&mut self, before: &[Case]) -> Result<Answer> {
        let cases = before.iter().chain([self.story]);
        let warmup = before.first().unwrap_or(self.story);
        let runs = std::iter::once((warmup, 0, 8)).chain(cases.flat_map(|case| {
            let seeds = if case.name == STORY { 1 } else { 5 };
            (0..seeds).map(move |seed| (case, seed, case.max_tokens))
        }));
        let mut last = Answer::default();
        for (case, seed, max_tokens) in runs {
            let request = Request {
                prompt: case.prompt.clone(),
                max_tokens,
                sampling: Sampling::default(),
                seed,
                stop: vec![],
            };
            let end = if case.ignore_end { &[] } else { self.end };
            let mut text = String::new();
            let answer = generate(self.model, self.tokenizer, end, &request, |piece| {
                text.push_str(piece);
                Ok(())
            })?;
            last = Answer {
                tokens: answer.tokens,
                text,
                finish: Some(answer.finish),
            };
        }
        Ok(last)
    }

    /// Feeds an answer again, `width` tokens per step, and calls `look` after each step with the
    /// tokens read so far, the token just drawn and the random numbers before the draw. Returns
    /// the first position that drew another token.
    fn feed_again(
        &mut self,
        seed: u64,
        tokens: &[u32],
        width: usize,
        mut look: impl FnMut(&Model<'_>, &rllm_runtime::model::Session, u32, &Random) -> Result<()>,
    ) -> Result<(Option<usize>, String)> {
        let sampling = Sampling::default();
        let mut random = Random::new(seed);
        let mut session = self.model.session(self.capacity())?;
        let prompt = &self.story.prompt;
        let first = self
            .model
            .prefill_and_draw(prompt, &mut session, &sampling, &mut random)?;
        let mut drawn = vec![first];
        for tokens in tokens[..tokens.len() - 1].chunks(width) {
            let before = random.clone();
            let feed = Feed {
                session: &mut session,
                tokens,
                sampling: &sampling,
                random: &mut random,
            };
            let step = self.model.step(&mut [feed]).remove(0)?;
            look(self.model, &session, step[step.len() - 1], &before)?;
            drawn.extend(step);
        }
        let other = drawn.iter().zip(tokens).position(|(a, b)| a != b);
        Ok((
            other.map(|i| prompt.len() + i),
            self.model.digest(&session)?,
        ))
    }

    /// The same answer after another request, on pages full of other values, and with several
    /// tokens per step. All have to draw the same tokens and leave the same state.
    fn repeats(&mut self, tokens: &[u32]) -> Result<Value> {
        let mut rows = Vec::new();
        for (name, poison, width) in [
            ("again", None, 1),
            ("zeroed pages", Some(0), 1),
            ("pages of large numbers", Some(LARGE), 1),
            ("4 tokens per step", None, 4),
        ] {
            self.model.poison_kv(poison);
            let run = self.feed_again(0, tokens, width, |_, _, _, _| Ok(()));
            self.model.poison_kv(None);
            let (other, digest) = run?;
            println!("REPEAT {name}: first other token {other:?}, state {digest}");
            rows.push(json!({"name": name, "first_other": other, "state": digest}));
        }
        Ok(rows.into())
    }

    /// A new session that reads `text` in the given pieces, and the logits after it.
    fn read(&mut self, pieces: &[&[u32]]) -> Result<(rllm_runtime::model::Session, Vec<f32>)> {
        let mut session = self.model.session(self.capacity())?;
        let mut logits = Vec::new();
        for piece in pieces {
            let caches = std::slice::from_mut(&mut session);
            logits = self.model.forward(&[wide(piece)], caches, None)?.remove(0);
        }
        Ok((session, floats(&logits)))
    }

    /// Compares the paths at every position of one answer, and writes `check-SEED.json`.
    fn examine(&mut self, seed: u64, tokens: &[u32]) -> Result<()> {
        let start = self.story.prompt.len();
        let text: Vec<u32> = self.story.prompt.iter().chain(tokens).copied().collect();
        let repeats = loop_start(tokens).map(|i| start + i);
        // The last token is not followed by any. Position `p` is the choice of `text[p]`.
        let last = repeats.map_or(text.len() - 1, |at| (at + AFTER).min(text.len() - 1));
        let last = last.min(start + MOST);
        let marks = |p: usize| p == last || p.is_multiple_of(MARK);

        let mut logits: BTreeMap<usize, Vec<u16>> = BTreeMap::new();
        let mut states: BTreeMap<usize, State> = BTreeMap::new();
        let mut sampler_differs = Vec::new();
        // The logits are worth having without the states.
        let mut lost = None;
        let sampling = Sampling::default();
        let fed = &tokens[..=last - start];
        let (other, _) = self.feed_again(seed, fed, 1, |model, session, drawn, before| {
            let p = session.len();
            let row = model.step_logits(0)?;
            // The sampler of the card against the one of the host, on the same logits.
            let host = sampling.draw(&floats(&row), &mut before.clone());
            if host.ok() != Some(drawn) {
                sampler_differs.push(p);
            }
            logits.insert(p, row);
            if marks(p) && lost.is_none() {
                match model.state(session) {
                    Ok(state) => drop(states.insert(p, state)),
                    Err(e) => lost = Some(e),
                }
            }
            Ok(())
        })?;
        println!("EXAMINE seed={seed} loop={repeats:?} last={last} first other token {other:?}");

        let mut session = self.model.session(self.capacity())?;
        let caches = std::slice::from_mut(&mut session);
        let whole = self.model.forward_all(&[wide(&text[..last])], caches)?;
        drop(session);
        let whole: Vec<&[u16]> = whole[0].chunks(VOCAB).collect();

        let mut positions = Vec::new();
        for (&p, row) in &logits {
            let token = text[p];
            let (decode, whole) = (floats(row), floats(whole[p - 1]));
            let (_, prefill) = self.read(&[&text[..p]])?;
            positions.push(json!({
                "at": p, "token": token,
                "decode": view(&decode, token), "prefill": view(&prefill, token),
                "whole": view(&whole, token),
                "rel": [rel(&decode, &prefill), rel(&whole, &prefill)],
                "distance": [distance(&decode, &prefill), distance(&whole, &prefill)],
            }));
        }
        let mut value = json!({
            "seed": seed, "prompt": start, "text": text, "loop": repeats, "last": last,
            "first_other": other, "sampler_differs": sampler_differs, "positions": positions,
        });
        let name = format!("check-{seed}.json");
        self.save(&name, &value)?;
        if let Some(e) = lost {
            return Err(e);
        }

        let mut compared = Vec::new();
        for (p, decode) in states {
            let (session, _) = self.read(&[&text[..p]])?;
            let prefill = self.model.state(&session)?;
            drop(session);
            let (session, _) = self.read(&[&text[..p / 2], &text[p / 2..p]])?;
            let split = self.model.state(&session)?;
            let not_finite = |s: &State| -> usize {
                let values = s.iter().flat_map(|(_, x)| x);
                values.filter(|x| !x.is_finite()).count()
            };
            compared.push(json!({
                "at": p, "not_finite": [not_finite(&decode), not_finite(&prefill)],
                "decode": state_errors(&decode, &prefill)?,
                "split": state_errors(&split, &prefill)?,
            }));
            if p == last {
                value["keys_by_token"] = json!({"decode": by_token(&decode, &prefill),
                                                "split": by_token(&split, &prefill)});
            }
        }
        value["states"] = compared.into();
        self.save(&name, &value)
    }

    /// Answers of seeds `0..seeds`, up to [`ROWS`] side by side.
    fn many(&mut self, seeds: u64) -> Result<Vec<Answer>> {
        let (tokenizer, end, story) = (self.tokenizer, self.end, self.story);
        let mut engine = Engine::new(&mut *self.model, seeds as usize);
        let mut answers = Vec::new();
        for seed in 0..seeds {
            let mine = Rc::new(RefCell::new(Answer::default()));
            let to = mine.clone();
            let mut progress = Progress::new(end, story.max_tokens, vec![]).map_err(text_error)?;
            let job = Job {
                prompt: story.prompt.clone(),
                shared: None,
                max_tokens: story.max_tokens,
                end: end.to_vec(),
                sampling: Sampling::default(),
                seed,
                on_token: Box::new(move |slice| {
                    let mut to = to.borrow_mut();
                    for (i, &id) in slice.iter().enumerate() {
                        let (text, finish) = progress.push(tokenizer, id).map_err(text_error)?;
                        to.tokens.push(id);
                        to.text.push_str(&text);
                        to.finish = finish;
                        if finish.is_some() {
                            return Ok(Taken {
                                used: i + 1,
                                finish,
                            });
                        }
                    }
                    Ok(Taken {
                        used: slice.len(),
                        finish: None,
                    })
                }),
            };
            engine
                .submit(job)
                .map_err(|e| failed(format!("seed {seed} was rejected: {e:?}")))?;
            answers.push(mine);
        }
        while !engine.idle() {
            for event in engine.step() {
                if let Event::Failed { id, error } = event {
                    return Err(failed(format!("seed {id} failed: {error}")));
                }
            }
        }
        Ok(answers.iter().map(|a| a.take()).collect())
    }
}

/// As `story_check.py` writes the answers of vLLM.
fn answers_json(answers: &[Answer]) -> Value {
    let rows = answers.iter().enumerate().map(|(seed, a)| {
        let finish = match a.finish {
            Some(Finish::Length) => "length",
            Some(Finish::Stop) => "stop",
            None => "none",
        };
        json!({"seed": seed, "tokens": a.tokens.len(), "finish": finish, "ids": a.tokens,
               "text": a.text, "loop": loop_start(&a.tokens)})
    });
    rows.collect()
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let usage = || {
        let what = "rllm-story-check CHECKPOINT MANIFEST CASES.json OUT SEEDS";
        RuntimeError::Invalid(what.into())
    };
    let [checkpoint, manifest, cases, out, seeds] = args.as_slice() else {
        return Err(usage());
    };
    let seeds: u64 = seeds
        .to_str()
        .and_then(|s| s.parse().ok())
        .ok_or_else(usage)?;
    let cases: Vec<Case> = serde_json::from_slice(&std::fs::read(cases)?)?;
    let at = cases.iter().position(|c| c.name == STORY);
    let at = at.ok_or_else(|| RuntimeError::Invalid("no case named story".into()))?;
    let (before, story) = (&cases[..at], &cases[at]);
    if story.prompt.is_empty() || story.max_tokens < 2 {
        return Err(RuntimeError::Invalid("the story case is empty".into()));
    }
    let tokenizer = Tokenizer::load(checkpoint).map_err(text_error)?;
    let end = end_tokens(checkpoint)?;
    // Room for the cases of `rllm-speed`, and for ROWS stories at once.
    let lengths = cases.iter().map(|c| c.prompt.len() + c.max_tokens);
    let longest = lengths.max().unwrap_or_default();
    let limits = limits_for(ROWS, longest);
    let config =
        rllm_checkpoint::qwen4::Config::parse(&std::fs::read(checkpoint.join("config.json"))?)?;
    let format = KvFormat::from_env()?;
    let layout = kv::layout(&config.text_config, limits.positions(), format)?;
    let one = (story.prompt.len() + story.max_tokens) as u64;
    let pages = layout.pages(longest as u64).max(ROWS * layout.pages(one));
    let options = KvOptions {
        pages: Some(pages),
        format,
        ..Default::default()
    };
    let words: Vec<String> = (0..VOCAB as u32)
        .map(|id| tokenizer.decode(&[id]).unwrap_or_default())
        .collect();
    std::fs::write(out.join("words.json"), serde_json::to_vec(&words)?)?;
    let started = Instant::now();
    let mut model = Model::open_with_kv(checkpoint, manifest, true, limits, options)?;
    println!("LOAD seconds={:.1}", started.elapsed().as_secs_f64());

    let mut check = Check {
        model: &mut model,
        tokenizer: &tokenizer,
        end: &end,
        story,
        out,
        failures: 0,
    };
    let answer = check.part("story after the cases of rllm-speed", |c| {
        let answer = c.as_speed(before)?;
        // Written at once: everything after it can be done again from these tokens.
        std::fs::write(c.out.join("story-0.txt"), &answer.text)?;
        c.save(
            "story-0.json",
            &answers_json(std::slice::from_ref(&answer))[0],
        )?;
        let (n, at) = (answer.tokens.len(), loop_start(&answer.tokens));
        println!("STORY seed=0 tokens={n} loop after {at:?} tokens");
        Ok(answer)
    });
    if let Some(answer) = &answer
        && answer.tokens.len() > 1
    {
        check.part("every position of seed 0", |c| c.examine(0, &answer.tokens));
        check.part("repeats of seed 0", |c| {
            let rows = c.repeats(&answer.tokens)?;
            c.save("repeats.json", &rows)
        });
    }
    let many = check.part("answers of all seeds", |c| {
        let many = c.many(seeds)?;
        c.save("answers.json", &answers_json(&many))?;
        let loops: Vec<usize> = (0..many.len())
            .filter(|&i| loop_start(&many[i].tokens).is_some())
            .collect();
        println!("SEEDS {} loops={loops:?}", many.len());
        if let (Some(alone), Some(beside)) = (&answer, many.first()) {
            let same = alone.tokens == beside.tokens;
            println!("SEEDS seed 0 beside others is the same: {same}");
        }
        Ok(many)
    });
    // One more answer that loops, if there is one, so that the verdict does not rest on one.
    let second = many.iter().flatten().enumerate().skip(1);
    if let Some((seed, answer)) = second
        .filter(|(_, a)| loop_start(&a.tokens).is_some())
        .min_by_key(|(_, a)| loop_start(&a.tokens))
    {
        check.part("every position of another answer that loops", |c| {
            c.examine(seed as u64, &answer.tokens)
        });
    }
    println!("PEAK workspace,state,kv={:?}", check.model.peak_bytes());
    match check.failures {
        0 => {
            println!("STORY CHECK DONE");
            Ok(())
        }
        n => Err(failed(format!("{n} parts failed"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_loop_starts_where_the_tokens_start_to_repeat() {
        let text: Vec<u32> = (100..430).collect();
        let with = |cycle: &[u32], n: usize| -> Vec<u32> {
            let cycle = cycle.iter().copied().cycle().take(n);
            text.iter().copied().chain(cycle).collect()
        };
        assert_eq!(loop_start(&text), None);
        assert_eq!(loop_start(&with(&[7], 12)), None);
        assert_eq!(loop_start(&with(&[7], 500)), Some(330));
        assert_eq!(loop_start(&with(&[7, 8], 1001)), Some(330));
        assert_eq!(loop_start(&with(&[7, 8, 9, 9, 8], 300)), Some(330));
        // A loop that the answer leaves again is none.
        let mut left = with(&[7, 8], 400);
        left.push(1);
        assert_eq!(loop_start(&left), None);
    }

    #[test]
    fn a_view_ranks_the_token_and_shows_what_the_sampler_keeps() {
        let mut logits = vec![-20.0f32; 100];
        (logits[5], logits[6], logits[7]) = (3.0, 2.0, -3.0);
        let seen = view(&logits, 7);
        assert_eq!(seen["rank"], 3);
        assert_eq!(seen["top"][0][0], 5);
        assert_eq!(seen["top"].as_array().map(Vec::len), Some(20));
        assert_eq!(seen["kept"].as_array().map(Vec::len), Some(2));
        let p = seen["p"].as_f64().unwrap();
        let want = (-6f64).exp() / (1.0 + (-1f64).exp() + (-6f64).exp());
        assert!((p - want).abs() < 1e-6, "{p} {want}");
        logits[9] = f32::NAN;
        assert_eq!(view(&logits, 7), json!({"not_finite": 1}));
    }

    #[test]
    fn distances_see_a_change_and_a_bad_value() {
        let a = [1.0f32, 2.0, 2.0];
        assert_eq!((rel(&a, &a), distance(&a, &a)), (0.0, 0.0));
        assert!((rel(&[1.0, 2.0, 5.0], &a) - 1.0).abs() < 1e-12);
        assert!(rel(&[1.0, f32::NAN, 2.0], &a).is_nan());
        assert!(distance(&[50.0, 0.0, 0.0], &[0.0, 0.0, 50.0]) > 0.999);
        // The second token of one layer is off.
        let keys = |x: f32| {
            vec![(
                "03.keys".to_string(),
                [vec![1.0; 512], vec![x; 512]].concat(),
            )]
        };
        assert_eq!(by_token(&keys(1.0), &keys(1.0)), [0.0, 0.0]);
        assert_eq!(by_token(&keys(3.0), &keys(1.0)), [0.0, 2.0]);
        assert!(by_token(&keys(f32::NAN), &keys(1.0))[1].is_nan());
        assert!(state_errors(&keys(1.0), &vec![("04.keys".into(), vec![])]).is_err());
    }
}
