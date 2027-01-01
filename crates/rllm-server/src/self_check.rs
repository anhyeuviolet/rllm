//! The self-check of the start: before the server says that it is ready, the model answers two
//! fixed questions at temperature 0, and every token has to be the one in a file that ships with
//! the program. The long question goes through the second card once more, if there is one. No
//! client sees any of it.
//!
//! The file keeps an answer only up to its first near tie: where the best two logits are closer
//! than [`MIN_GAP`], a new driver or card may round them the other way, and a right model would
//! then fail its check for good.
use crate::scripted::Scripted;
use crate::{
    exit::{Code, Failure},
    front::Pipe,
    request::{Prompt, Thinking},
};
use rllm_runtime::{
    RuntimeError,
    engine::{Next, RequestFlags, Round},
    governor::Text,
    kv_format::KvFormat,
    loader::read_manifest_and_placement,
    model::{Model, PREFILL_CHUNK, Progress},
};
use rllm_text::{
    sampler::{Random, Sampling},
    tokenizer::Tokenizer,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    path::{Path, PathBuf},
    sync::mpsc,
    time::{Duration, Instant},
};

/// Counts up whenever the questions or the way they are asked change: the answers to other ones
/// say nothing.
pub const QUESTIONS: u32 = 3;
/// Two logits closer than this are a near tie. BF16 logits of this size are 0.125 or 0.25 apart.
pub const MIN_GAP: f32 = 0.5;
/// An answer cut before so many tokens is too short to check anything.
pub const MIN_TOKENS: usize = 8;
/// The whole check takes about two seconds. A card that hangs would keep the server from ever
/// getting ready, and from ending.
const LIMIT: Duration = Duration::from_secs(120);

/// The flags of the check, as given.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Flags {
    pub file: Option<PathBuf>,
    pub write: Option<PathBuf>,
    pub off: bool,
}

impl Flags {
    pub const USAGE: &str =
        "  --self-check FILE    the right answers to the questions the model gets at the start. Default
                       self-check.<KV format>.json beside the program
  --no-self-check      serve without having checked an answer
  --write-self-check FILE  load, write the answers of this model to FILE, and end. Read the text
                       in it before you ship it";

    /// As [`crate::front::Flags::take`].
    pub fn take(
        &mut self,
        flag: &str,
        value: impl FnOnce() -> Option<String>,
    ) -> Option<Option<()>> {
        Some(match flag {
            "--self-check" => value().map(|v| self.file = Some(v.into())),
            "--write-self-check" => value().map(|v| self.write = Some(v.into())),
            "--no-self-check" => {
                self.off = true;
                Some(())
            }
            _ => return None,
        })
    }

    pub fn check(&self) -> Result<(), String> {
        let given = [self.file.is_some(), self.write.is_some(), self.off];
        if given.into_iter().filter(|&g| g).count() > 1 {
            return Err(
                "--self-check, --write-self-check and --no-self-check: only one of them".into(),
            );
        }
        Ok(())
    }
}

/// What the answers belong to: other weights or another KV format give other ones.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Identity {
    questions: u32,
    manifest_sha256: String,
    /// `Manifest::content_sha256`: a newer `checkpoint-manifest` may write another manifest of the
    /// same files.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    content_sha256: Option<String>,
    kv_format: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Answer {
    name: String,
    prompt_tokens: usize,
    tokens: Vec<u32>,
    /// How far the best logit was ahead of the next one at each token. Not compared.
    #[serde(default)]
    gaps: Vec<f32>,
    /// For whoever looks at the file. Not compared.
    text: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Answers {
    #[serde(flatten)]
    of: Identity,
    answers: Vec<Answer>,
}

/// What to do once the model is loaded.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    what: What,
    /// [`MIN_GAP`]. Tests on made-up weights set another one.
    pub min_gap: f32,
}

#[derive(Debug, Clone, PartialEq)]
enum What {
    Nothing,
    Compare(Answers),
    Write(PathBuf, Identity),
}

impl Plan {
    /// Reads the file before anything loads, so that one that is missing or made for another
    /// model shows at once. `manifest`: None for the fixed answer without a model, which is only
    /// checked when a flag asks for it.
    pub fn new(
        flags: &Flags,
        manifest: Option<&Path>,
        format: &'static KvFormat,
    ) -> Result<Self, Failure> {
        let plan = |what| Self {
            what,
            min_gap: MIN_GAP,
        };
        if flags.off || (manifest.is_none() && flags.file.is_none() && flags.write.is_none()) {
            return Ok(plan(What::Nothing));
        }
        let (manifest_sha256, content_sha256) = match manifest {
            Some(dir) => {
                let (manifest, placement) = read_manifest_and_placement(dir).map_err(|e| {
                    Failure::new(Code::Checkpoint, format!("{}: {e}", dir.display()))
                })?;
                (placement.manifest_sha256, manifest.content_sha256())
            }
            None => ("none".into(), None),
        };
        let here = Identity {
            questions: QUESTIONS,
            manifest_sha256,
            content_sha256,
            kv_format: format.name.into(),
        };
        if let Some(path) = &flags.write {
            return Ok(plan(What::Write(path.clone(), here)));
        }
        let path = match &flags.file {
            Some(path) => path.clone(),
            None => std::env::current_exe()
                .map_err(|e| Failure::new(Code::Config, format!("the self-check: {e}")))?
                .with_file_name(format!("self-check.{}.json", format.name)),
        };
        let wrong = |why: String| {
            let help = "Make the file with --write-self-check, or start with --no-self-check";
            let why = format!("the self-check: {}: {why}. {help}", path.display());
            Failure::new(Code::Config, why)
        };
        let text = std::fs::read(&path).map_err(|e| wrong(e.to_string()))?;
        let known: Answers = serde_json::from_slice(&text).map_err(|e| wrong(e.to_string()))?;
        if !known.of.fits(&here) {
            return Err(wrong(format!(
                "made for {}, and this server has {}",
                known.of.name(),
                here.name()
            )));
        }
        if let Some(short) = known.answers.iter().find(|a| a.tokens.len() < MIN_TOKENS) {
            let n = short.tokens.len();
            return Err(wrong(format!(
                "the {} answer has only {n} tokens",
                short.name
            )));
        }
        Ok(plan(What::Compare(known)))
    }

    /// Whether the server ends after [`Plan::run`].
    pub fn writes(&self) -> bool {
        matches!(self.what, What::Write(..))
    }

    /// Asks the model. Returns whether to serve: false once the file is written. An error of the
    /// second card is none here: it leaves the server on one card until that one is back, as an
    /// error while it serves does. A wrong answer that came through it is an error.
    pub fn run<M: Gaps>(
        self,
        model: &mut M,
        tokenizer: &Tokenizer,
        end: &[u32],
    ) -> Result<bool, Failure> {
        if self.what == What::Nothing {
            eprintln!("self-check: off, no answer of the model was checked");
            return Ok(true);
        }
        let _guard = Guard::new(LIMIT);
        let started = Instant::now();
        let known = match &self.what {
            What::Compare(known) => Some(known),
            _ => None,
        };
        let mut found = Vec::new();
        // Questions that the file cannot keep. All are measured before the tool says so.
        let mut refused: Vec<Failure> = Vec::new();
        let mut said = Vec::new();
        for question in questions(tokenizer)? {
            let Question { name, prompt, most } = &question;
            if model.room(prompt.len() + most - 1).is_err() {
                if known.is_none() {
                    let why = format!("the self-check: no room for the {name} question");
                    return Err(Failure::new(Code::Config, why));
                }
                said.push(format!(
                    "{name} left out, it needs --context {}",
                    prompt.len() + most
                ));
                continue;
            }
            let wrong = |why: String| {
                Failure::new(Code::SelfCheck, format!("the self-check is wrong: {why}"))
            };
            let known = match known {
                None => None,
                Some(known) => {
                    let known = known.answers.iter().find(|a| a.name == *name);
                    let known = known.ok_or_else(|| wrong(format!("no answer for {name}")))?;
                    if known.prompt_tokens != prompt.len() {
                        return Err(wrong(format!(
                            "the {name} question has {} tokens, and had {}",
                            prompt.len(),
                            known.prompt_tokens
                        )));
                    }
                    Some(known)
                }
            };
            // An answer that was cut is drawn as far as it goes.
            let most = known.map_or(*most, |known| known.tokens.len());
            let since = Instant::now();
            let mut gaps = Vec::new();
            let measure = known.is_none().then_some(&mut gaps);
            let mut tokens = question.ask(model, end, true, most, measure)?.0;
            let took = since.elapsed().as_secs_f64();
            said.push(format!(
                "{name} {}+{} tokens {took:.2} s",
                prompt.len(),
                tokens.len()
            ));
            let gaps = match known {
                Some(known) => {
                    same(name, &tokens, &known.tokens)?;
                    known.gaps.clone()
                }
                None => {
                    same(
                        name,
                        &tokens,
                        &question.ask(model, end, true, most, None)?.0,
                    )?;
                    let cut = match cut(name, &gaps, self.min_gap) {
                        Ok(cut) => cut,
                        Err(failure) => {
                            eprintln!("self-check: {}", failure.why);
                            refused.push(failure);
                            continue;
                        }
                    };
                    tokens.truncate(cut);
                    gaps.truncate(cut);
                    gaps
                }
            };
            let least = gaps
                .iter()
                .copied()
                .enumerate()
                .min_by(|a, b| a.1.total_cmp(&b.1));
            if let Some((at, gap)) = least {
                said.push(format!("smallest gap {gap:.3} at token {at}"));
            }
            if prompt.len() > 2 * PREFILL_CHUNK && model.check_front().is_ok() {
                let since = Instant::now();
                let (again, through) = question.through_the_front(model, end, tokens.len())?;
                let took = since.elapsed().as_secs_f64();
                match through {
                    Ok(()) => {
                        same(&format!("{name}, through the second card"), &again, &tokens)
                            .map_err(|mut failure| {
                                failure.why += ". The main card alone was right: --single-gpu \
                                                serves without the second one";
                                failure
                            })?;
                        said.push(format!("through the second card {took:.2} s"));
                    }
                    Err(why) => eprintln!(
                        "self-check: the second card failed, one card reads until it is back: \
                         {why}"
                    ),
                }
            }
            found.push(Answer {
                name: name.to_string(),
                prompt_tokens: prompt.len(),
                text: tokenizer
                    .decode(&tokens)
                    .map_err(|e| Failure::new(Code::SelfCheck, e.0))?,
                tokens,
                gaps,
            });
        }
        if let Some(first) = refused.first() {
            let all: Vec<&str> = refused.iter().map(|f| f.why.as_str()).collect();
            return Err(Failure::new(first.code, all.join("; ")));
        }
        let said = said.join(", ");
        let took = started.elapsed().as_secs_f64();
        let What::Write(path, of) = self.what else {
            eprintln!("self-check: right in {took:.2} s ({said})");
            return Ok(true);
        };
        for Answer { name, text, .. } in &found {
            println!("self-check: {name}: {text}");
        }
        let answers = Answers { of, answers: found };
        let text = serde_json::to_string_pretty(&answers).map_err(|e| e.to_string())?;
        std::fs::write(&path, text + "\n")
            .map_err(|e| Failure::new(Code::Config, format!("{}: {e}", path.display())))?;
        eprintln!("self-check: written to {} ({said})", path.display());
        Ok(false)
    }
}

impl Identity {
    /// The same questions and KV format, and the same manifest or the same files of the checkpoint.
    fn fits(&self, here: &Self) -> bool {
        let same_files =
            self.content_sha256.is_some() && self.content_sha256 == here.content_sha256;
        (self.questions, &self.kv_format) == (here.questions, &here.kv_format)
            && (self.manifest_sha256 == here.manifest_sha256 || same_files)
    }

    fn name(&self) -> String {
        let Self {
            questions,
            manifest_sha256,
            content_sha256,
            kv_format,
        } = self;
        let files = content_sha256.as_deref().unwrap_or("not hashed");
        format!("questions {questions}, manifest {manifest_sha256}, files {files}, KV {kv_format}")
    }
}

/// How many tokens of an answer to keep: those before the first near tie.
fn cut(name: &str, gaps: &[f32], least: f32) -> Result<usize, Failure> {
    let Some(at) = gaps.iter().position(|&g| g < least) else {
        return Ok(gaps.len());
    };
    let why = format!("a near tie, gap {:.3} below {least}", gaps[at]);
    if at < MIN_TOKENS {
        let why = format!(
            "the self-check cannot use the {name} question: token {at} is {why}. Fewer than \
             {MIN_TOKENS} tokens are left, so the question has to change"
        );
        return Err(Failure::new(Code::SelfCheck, why));
    }
    eprintln!(
        "self-check: {name}: cut at token {at} of {}, {why}",
        gaps.len()
    );
    Ok(at)
}

fn same(name: &str, given: &[u32], right: &[u32]) -> Result<(), Failure> {
    if given == right {
        return Ok(());
    }
    let at = given.iter().zip(right).take_while(|(a, b)| a == b).count();
    let one = |tokens: &[u32]| tokens.get(at).map_or("the end".into(), u32::to_string);
    Err(Failure::new(
        Code::SelfCheck,
        format!(
            "the self-check is wrong: {name}: token {at} is {}, not {}",
            one(given),
            one(right)
        ),
    ))
}

struct Question {
    name: &'static str,
    prompt: Vec<u32>,
    /// The most tokens of its answer.
    most: usize,
}

/// A question by name, with its prompt and the most tokens of its answer.
pub type Asked = (&'static str, Vec<u32>, usize);

/// The questions, for tests.
pub fn prompts(tokenizer: &Tokenizer) -> Result<Vec<Asked>, Failure> {
    let all = questions(tokenizer)?;
    Ok(all
        .into_iter()
        .map(|q| (q.name, q.prompt, q.most))
        .collect())
}

/// One that copies a sentence, and one that has to find a line in more than two chunks. A person
/// can tell whether the answers are right. The short one was once in free words ("explain in three
/// sentences why..."): on the real model its fifth token was a near tie (gap 0.250), which left
/// fewer than [`MIN_TOKENS`], so no file could be written for it. A copied sentence leaves the
/// model one token to choose at every place.
fn questions(tokenizer: &Tokenizer) -> Result<[Question; 2], Failure> {
    let ask = |text: String| {
        let thinking = Thinking {
            enable: None,
            effort: Some("off".into()),
            preserve: true,
        };
        let messages = vec![json!({"role": "user", "content": text})];
        Prompt::chat(tokenizer, messages, &[], &thinking, true)
            .map(|prompt| prompt.tokens)
            .map_err(|e| Failure::new(Code::Checkpoint, format!("the self-check: {}", e.message)))
    };
    let stock: String = (1..=450)
        .map(|i| format!("Kho số {i} còn {} thùng sơn.\n", 100 + i * 37 % 900))
        .collect();
    Ok([
        Question {
            name: "short",
            prompt: ask(
                "Chép lại nguyên văn câu sau, không thêm gì khác: Sơn chống thấm phải để ở nơi \
                 khô ráo, tránh nắng gắt và xa nguồn nhiệt, vì độ ẩm làm sơn vón cục."
                    .into(),
            )?,
            most: 64,
        },
        Question {
            name: "long",
            prompt: ask(stock + "\nKho số 137 còn bao nhiêu thùng sơn? Trả lời một câu.")?,
            most: 32,
        },
    ])
}

impl Question {
    /// The answer of up to `most` tokens, and whether the whole prompt went through the second
    /// card.
    fn ask<M: Gaps>(
        &self,
        model: &mut M,
        end: &[u32],
        one_card: bool,
        most: usize,
        gaps: Option<&mut Vec<f32>>,
    ) -> Result<(Vec<u32>, Result<(), String>), RuntimeError> {
        let measures = gaps.is_some();
        // The gaps need the logits of every token, one a step: no drafts.
        let mut session = open(model, &self.prompt, most, one_card, measures)?;
        model.keep_logits(measures);
        let answer = self.draw(model, &mut session, end, most, gaps);
        model.keep_logits(false);
        let chunks = self.prompt.len().div_ceil(PREFILL_CHUNK);
        let through = match one_card {
            true => Ok(()),
            false => model.check_chunk(&session, chunks),
        };
        model.close(u64::MAX, session);
        Ok((answer?, through))
    }

    /// With `gaps`: also how sure the model was of each token, which needs one token a step.
    fn draw<M: Gaps>(
        &self,
        model: &mut M,
        session: &mut M::Session,
        end: &[u32],
        most: usize,
        mut gaps: Option<&mut Vec<f32>>,
    ) -> Result<Vec<u32>, RuntimeError> {
        let (sampling, mut random) = (Sampling::GREEDY, Random::new(0));
        let mut text = Text::default();
        let mut read = 0;
        let mut answer = loop {
            let rest = &self.prompt[read..];
            match model.read(session, rest, &sampling, &mut random)? {
                Progress::Read(n) => read += n,
                Progress::Drawn(token) => break vec![token],
            }
        };
        if let Some(gaps) = gaps.as_deref_mut() {
            gaps.push(model.gap(answer[0], true)?);
        }
        loop {
            if let Some(at) = answer.iter().position(|token| end.contains(token)) {
                answer.truncate(at + 1);
                return Ok(answer);
            }
            if answer.len() >= most {
                answer.truncate(most);
                return Ok(answer);
            }
            let mut next = [Next {
                session: &mut *session,
                token: *answer.last().expect("one was drawn"),
                most: most - answer.len(),
                end,
                text: &mut text,
                sampling: &sampling,
                random: &mut random,
            }];
            let drawn = model
                .next(&mut next, Round::First(Duration::ZERO))
                .pop()
                .expect("one session, one slice")?;
            if let Some(gaps) = gaps.as_deref_mut() {
                let [token] = drawn[..] else {
                    let n = drawn.len();
                    return Err(RuntimeError::Invalid(format!(
                        "a step drew {n} tokens, not one"
                    )));
                };
                gaps.push(model.gap(token, false)?);
            }
            answer.extend(drawn);
        }
    }

    /// The numbers of the front that clients see do not count this prompt: those that add up are
    /// taken off by [`crate::served::Served`], and the longest wait is put back here.
    fn through_the_front<M: Gaps>(
        &self,
        model: &mut M,
        end: &[u32],
        most: usize,
    ) -> Result<(Vec<u32>, Result<(), String>), RuntimeError> {
        let before = model.front_totals().unwrap_or_default();
        let asked = self.ask(model, end, false, most, None);
        model.set_front_wait_longest(before.wait_longest);
        asked
    }
}

/// A session of the check. Nothing of it is kept for the prompts of clients.
fn open<M: Pipe>(
    model: &mut M,
    prompt: &[u32],
    most: usize,
    one_card: bool,
    no_drafts: bool,
) -> Result<M::Session, RuntimeError> {
    let mut flags = RequestFlags::default();
    (flags.one_card, flags.no_prefix, flags.no_drafts) = (one_card, true, no_drafts);
    let room = prompt.len() + most;
    Ok(model
        .open_request(u64::MAX, &flags, prompt, None, room)?
        .session)
}

/// How sure a model was of the tokens that it drew, for the file of the check.
pub trait Gaps: Pipe {
    /// Whether the logits are kept from now on.
    fn keep_logits(&mut self, keep: bool);
    /// How far the best logit was ahead of the next one where `drawn` was drawn: after the
    /// prompt, or `after_read` false, in the last step.
    fn gap(&mut self, drawn: u32, after_read: bool) -> Result<f32, RuntimeError>;
}

/// The logits of the token after the prompt, which the runtime keeps when asked, and those of the
/// row of the last step. Each has to have drawn the token that came of it.
impl Gaps for &mut Model<'_> {
    fn keep_logits(&mut self, keep: bool) {
        self.keep_read_logits(keep);
    }
    fn gap(&mut self, drawn: u32, after_read: bool) -> Result<f32, RuntimeError> {
        let row = match after_read {
            true => self.read_logits()?,
            false => self.step_logits(0)?,
        };
        let (best, gap) = top_two(&row)?;
        if best != drawn && gap > 0.0 {
            return Err(RuntimeError::Invalid(format!(
                "the logits that drew {drawn} have {best} on top: they are of another token"
            )));
        }
        Ok(gap)
    }
}

/// The made-up model is as sure as [`Scripted::gaps`] says, one list for each answer in turn.
impl Gaps for &mut Scripted {
    fn keep_logits(&mut self, _: bool) {}
    fn gap(&mut self, _: u32, after_read: bool) -> Result<f32, RuntimeError> {
        if after_read {
            self.gapping = (self.gaps.pop_front().unwrap_or_default(), 0);
        }
        let (gaps, at) = &mut self.gapping;
        *at += 1;
        Ok(gaps.get(*at - 1).copied().unwrap_or(8.0))
    }
}

/// The token of the best of the BF16 logits of one row, the lowest of equal ones, and how far it
/// is ahead of the next one.
pub fn top_two(row: &[u16]) -> Result<(u32, f32), RuntimeError> {
    let (mut at, mut best, mut next) = (0, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for (id, &bits) in (0u32..).zip(row) {
        let x = f32::from_bits(u32::from(bits) << 16);
        if !x.is_finite() {
            return Err(RuntimeError::Invalid("a logit is not finite".into()));
        }
        if x > best {
            (at, best, next) = (id, x, best);
        } else if x > next {
            next = x;
        }
    }
    match next.is_finite() {
        true => Ok((at, best - next)),
        false => Err(RuntimeError::Invalid("fewer than two logits".into())),
    }
}

/// Ends the program unless it is dropped in time. The model cannot be interrupted.
struct Guard {
    _done: mpsc::Sender<()>,
}

impl Guard {
    fn new(limit: Duration) -> Self {
        let (done, wait) = mpsc::channel::<()>();
        std::thread::spawn(move || {
            if wait.recv_timeout(limit) == Err(mpsc::RecvTimeoutError::Timeout) {
                let why = format!("the self-check did not end within {} s", limit.as_secs());
                eprintln!("rllm-server: {}", Failure::new(Code::Other, why));
                std::process::exit(Code::Other as i32);
            }
        });
        Self { _done: done }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        scripted::{FakeFront, Scripted},
        served::tokenizer::tokenizer,
    };

    const RIGHT: &str = "a</think>the right answer to all of it";

    fn known(tokenizer: &Tokenizer) -> Plan {
        let answer = tokenizer.encode("the right answer to all of it", true);
        let mut tokens = answer.unwrap();
        tokens.push(tokenizer.special("<|im_end|>").unwrap());
        let answer = |question: Question| Answer {
            name: question.name.into(),
            prompt_tokens: question.prompt.len(),
            tokens: tokens.clone(),
            gaps: Vec::new(),
            text: String::new(),
        };
        let what = What::Compare(Answers {
            of: Identity {
                questions: QUESTIONS,
                manifest_sha256: String::new(),
                content_sha256: None,
                kv_format: String::new(),
            },
            answers: questions(tokenizer).unwrap().map(answer).into(),
        });
        Plan {
            what,
            min_gap: MIN_GAP,
        }
    }

    /// Checks a model that is only told what to say. Every session has to be closed again.
    fn check(tune: impl FnOnce(&mut Scripted)) -> (Result<bool, Failure>, Scripted) {
        let tokenizer = tokenizer();
        let mut model = Scripted::new(&tokenizer, RIGHT, 1, 100_000);
        model.slice = 3;
        tune(&mut model);
        let end = [model.end];
        let checked = known(&tokenizer).run(&mut &mut model, &tokenizer, &end);
        assert_eq!((model.open, model.reserved), (0, 0));
        (checked, model)
    }

    /// The sessions of a check, in order: short, long, long through the front.
    fn says(model: &mut Scripted, answers: [&str; 2]) {
        for answer in answers {
            model.then(&tokenizer(), &format!("a</think>{answer}"));
        }
    }

    #[test]
    fn a_wrong_answer_is_found_wherever_it_comes_from() {
        let right = "the right answer to all of it";
        assert_eq!(check(|_| {}).0, Ok(true));
        let wrong = |tune: fn(&mut Scripted)| check(tune).0.unwrap_err();
        let main = wrong(|m| says(m, ["the right answer to all if it", "x"]));
        assert_eq!(main.code, Code::SelfCheck);
        assert!(main.why.contains("long: token 24 is"), "{main}");
        // One that is only shorter, and one that is only longer.
        for (answer, at) in [
            ("the right answer", "token 16 is"),
            ("the right answer to all of it.", "token 29 is"),
        ] {
            let (short, _) = check(|m| says(m, [answer, "x"]));
            assert!(short.unwrap_err().why.contains(at));
        }
        // Right on the main card, and wrong through the second one.
        let (peer, model) = check(|m| {
            m.front = Some(FakeFront::new(10));
            says(m, [right, "the right answer to all of us"]);
        });
        let peer = peer.unwrap_err();
        assert_eq!(peer.code, Code::SelfCheck);
        assert!(
            peer.why.contains("through the second card: token 27"),
            "{peer}"
        );
        assert!(peer.why.contains("--single-gpu"), "{peer}");
        assert_eq!(model.front.unwrap().log, [false, false, true]);
    }

    #[test]
    fn a_second_card_that_fails_leaves_the_server_on_one() {
        let (checked, model) = check(|m| {
            m.front = Some(FakeFront {
                faults: 1,
                ..FakeFront::new(10)
            });
        });
        assert_eq!(checked, Ok(true));
        let front = model.front.unwrap();
        assert!(front.dead && front.counters.fell_back == 1);
        // And such an answer does not pass for one that came through it.
        let [_, long] = questions(&tokenizer()).unwrap();
        for (faults, through) in [(0, true), (1, false)] {
            let mut model = Scripted::new(&tokenizer(), RIGHT, 1, 100_000);
            model.front = Some(FakeFront {
                faults,
                ..FakeFront::new(10)
            });
            let end = [model.end];
            let asked = long.through_the_front(&mut &mut model, &end, 30).unwrap();
            assert_eq!(asked.1.is_ok(), through, "{:?}", asked.1);
        }
        // A dead one is not asked.
        let (checked, model) = check(|m| {
            m.front = Some(FakeFront {
                dead: true,
                ..FakeFront::new(10)
            });
        });
        assert_eq!(checked, Ok(true));
        assert_eq!(model.front.unwrap().log, [false, false]);
    }

    #[test]
    fn a_model_that_fails_or_has_no_room_does_not_pass_as_right() {
        let failed = check(|m| m.fail_at = Some(3)).0.unwrap_err();
        assert_eq!(failed.code, Code::Other);
        // The short question fits, the long one does not: a small --context.
        assert_eq!(check(|m| m.tokens = 1000).0, Ok(true));
    }

    /// Writes the answers of a made-up model whose gaps are `gaps`, one list for each question.
    fn write(gaps: Vec<Vec<f32>>) -> (Result<bool, Failure>, Option<Answers>) {
        static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("rllm-gaps-{}-{n}.json", std::process::id()));
        let flags = Flags {
            write: Some(path.clone()),
            ..Flags::default()
        };
        let plan = Plan::new(&flags, None, rllm_runtime::kv_format::SERVICE).unwrap();
        let tokenizer = tokenizer();
        let mut model = Scripted::new(&tokenizer, RIGHT, 1, 100_000);
        model.gaps = gaps.into();
        let end = [model.end];
        let written = plan.run(&mut &mut model, &tokenizer, &end);
        let file = std::fs::read(&path).ok();
        let _ = std::fs::remove_file(&path);
        (written, file.map(|f| serde_json::from_slice(&f).unwrap()))
    }

    #[test]
    fn an_answer_is_kept_only_up_to_its_first_near_tie() {
        let gap = |at: usize, gap: f32| {
            let mut all = vec![1.0; 40];
            all[at] = gap;
            all
        };
        // The right answer has 30 tokens with its end.
        let (written, file) = write(vec![]);
        assert_eq!(written, Ok(false));
        let file = file.unwrap();
        let lengths: Vec<_> = file.answers.iter().map(|a| a.tokens.len()).collect();
        assert_eq!(lengths, [30, 30]);
        assert_eq!(file.answers[0].gaps, [8.0; 30]);
        // A close call in either answer.
        let (written, file) = write(vec![gap(12, 0.49), gap(9, 0.0)]);
        assert_eq!(written, Ok(false));
        let file = file.unwrap();
        let lengths: Vec<_> = file.answers.iter().map(|a| a.tokens.len()).collect();
        assert_eq!(lengths, [12, 9]);
        assert_eq!(file.answers[0].gaps, [1.0; 12]);
        // A gap of the threshold is no tie.
        let (_, file) = write(vec![gap(12, MIN_GAP)]);
        assert_eq!(file.unwrap().answers[0].tokens.len(), 30);
        // Every question is measured before the tool refuses.
        let (written, _) = write(vec![gap(2, 0.1), gap(5, 0.2)]);
        let refused = written.unwrap_err().why;
        assert!(
            refused.contains("short question: token 2")
                && refused.contains("long question: token 5"),
            "{refused}"
        );
        // Too little is left: no file.
        for early in [gap(MIN_TOKENS - 1, 0.1), gap(0, 0.0)] {
            let (written, file) = write(vec![early]);
            let refused = written.unwrap_err();
            assert_eq!(refused.code, Code::SelfCheck);
            assert!(refused.why.contains("has to change"), "{refused}");
            assert!(file.is_none());
        }

        // A cut answer is drawn as far as it goes, and compared that far.
        let tokenizer = tokenizer();
        let (_, file) = write(vec![gap(12, 0.2), gap(10, 0.2)]);
        let plan = Plan {
            what: What::Compare(file.unwrap()),
            min_gap: MIN_GAP,
        };
        let mut model = Scripted::new(&tokenizer, RIGHT, 1, 100_000);
        let end = [model.end];
        assert_eq!(
            plan.clone().run(&mut &mut model, &tokenizer, &end),
            Ok(true)
        );
        let mut model = Scripted::new(
            &tokenizer,
            "a</think>the right aNswer to all of it",
            1,
            100_000,
        );
        let wrong = plan.run(&mut &mut model, &tokenizer, &end).unwrap_err();
        assert!(wrong.why.contains("short: token 11 is"), "{wrong}");
    }

    #[test]
    fn answers_belong_to_the_files_and_not_to_one_manifest() {
        let of = |questions, manifest: &str, content: Option<&str>, format: &str| Identity {
            questions,
            manifest_sha256: manifest.into(),
            content_sha256: content.map(Into::into),
            kv_format: format.into(),
        };
        let known = of(3, "old", Some("files"), "fp8");
        assert!(known.fits(&known));
        // Another manifest of the same files, and the same one where nobody hashed the files.
        assert!(known.fits(&of(3, "new", Some("files"), "fp8")));
        assert!(known.fits(&of(3, "old", None, "fp8")));
        for other in [
            of(3, "new", Some("tuned"), "fp8"),
            of(3, "new", None, "fp8"),
            of(4, "old", Some("files"), "fp8"),
            of(3, "old", Some("files"), "fp4b"),
        ] {
            assert!(!known.fits(&other), "{other:?}");
        }
        // Two files that do not say what they were made of are not the same for that.
        assert!(!of(3, "old", None, "fp8").fits(&of(3, "new", None, "fp8")));
    }

    #[test]
    fn the_gap_is_between_the_two_best_logits() {
        let bf16 = |x: f32| (x.to_bits() >> 16) as u16;
        let row: Vec<u16> = [1.0, 3.5, -2.0, 3.0, 0.5].map(bf16).into();
        assert_eq!(top_two(&row).unwrap(), (1, 0.5));
        let row: Vec<u16> = [1.0, 3.0, 3.5, -2.0].map(bf16).into();
        assert_eq!(top_two(&row).unwrap(), (2, 0.5));
        let tie: Vec<u16> = [2.0, 7.0, 7.0].map(bf16).into();
        assert_eq!(top_two(&tie).unwrap(), (1, 0.0));
        assert!(top_two(&[bf16(1.0)]).is_err());
        assert!(top_two(&[bf16(1.0), bf16(f32::NAN)]).is_err());
    }

    #[test]
    fn gaps_are_measured_one_token_a_step() {
        let mut model = Scripted::new(&tokenizer(), RIGHT, 1, 100_000);
        model.slice = 2;
        let [short, _] = questions(&tokenizer()).unwrap();
        let end = [model.end];
        let mut gaps = Vec::new();
        let asked = short.ask(&mut &mut model, &end, true, 64, Some(&mut gaps));
        assert!(asked.unwrap_err().to_string().contains("drew 2 tokens"));
        assert_eq!((model.open, model.reserved), (0, 0));
    }

    /// With the tokenizer of the checkpoint, where it is: the long question has to go through a
    /// second card, and to stay a short one for the time it takes.
    #[test]
    fn the_long_question_is_longer_than_two_chunks() {
        let Some(dir) = std::env::var_os("RLLM_TOKENIZER") else {
            eprintln!("skipped: RLLM_TOKENIZER is not set");
            return;
        };
        let [short, long] = questions(&Tokenizer::load(Path::new(&dir)).unwrap()).unwrap();
        assert_eq!((short.most, long.most), (64, 32));
        let sizes = [short.prompt.len(), long.prompt.len()];
        eprintln!("the questions have {sizes:?} tokens");
        assert!((20..200).contains(&sizes[0]), "{sizes:?}");
        assert!(
            (2 * PREFILL_CHUNK + 500..8 * 1024).contains(&sizes[1]),
            "{sizes:?}"
        );
    }
}
