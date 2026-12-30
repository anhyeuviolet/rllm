//! Checks sessions with the real model on one card: sessions that share decode steps do not touch
//! each other, pages come back, and overload is refused cleanly.
//!
//! Every request first runs alone, on zeroed pages like those of a fresh cache. Then all run at
//! once in a pool too small for all of them, with every page full of large numbers before a
//! session gets it, and must draw the same tokens and leave the same state, bit for bit.
//!
//! Needs `LD_PRELOAD=count-alloc.so`, which counts driver allocations.
use rllm_pool::Refusal;
use rllm_runtime::{
    Result, RuntimeError,
    engine::{Engine, Event, Job, Next, Opened, Rejected, Runner, Taken},
    kv,
    kv_format::KvFormat,
    model::{Feed, KvOptions, Model, Progress, Session, limits_for},
    workspace,
};
use rllm_text::sampler::{Random, Sampling};
use std::{cell::RefCell, collections::BTreeMap, path::PathBuf, rc::Rc, time::Instant};

/// The pool holds the longest requests of this many sessions, and has one slot more.
const SESSIONS: usize = 3;
/// 12288 in BF16, twice.
const LARGE: u32 = 0x4640_4640;
const SHORT_REQUESTS: usize = 1000;

/// The model, noting the state of every session just before it closes.
struct Noting<'a, 'm> {
    model: &'a mut Model<'m>,
    digests: Option<BTreeMap<u64, Result<String>>>,
}

impl Runner for Noting<'_, '_> {
    type Session = Session;
    fn room(&self, tokens: usize) -> std::result::Result<(), Refusal> {
        self.model.room(tokens)
    }
    fn fit(&self, tokens: &[usize]) -> usize {
        self.model.fit(tokens)
    }
    fn known(&mut self, prompt: &[u32], flags: &rllm_runtime::engine::RequestFlags) -> usize {
        Runner::known(&mut self.model, prompt, flags)
    }
    fn pass(
        &mut self,
        next: rllm_runtime::engine::Prompt<'_>,
        passed: &[rllm_runtime::engine::Prompt<'_>],
    ) -> bool {
        Runner::pass(&mut self.model, next, passed)
    }
    fn open(
        &mut self,
        prompt: &[u32],
        shared: Option<usize>,
        tokens: usize,
    ) -> Result<Opened<Session>> {
        Runner::open(&mut self.model, prompt, shared, tokens)
    }
    fn read(
        &mut self,
        session: &mut Session,
        rest: &[u32],
        sampling: &Sampling,
        random: &mut Random,
    ) -> Result<Progress> {
        Runner::read(&mut self.model, session, rest, sampling, random)
    }
    fn next(
        &mut self,
        batch: &mut [Next<'_, Session>],
        beside: std::time::Duration,
    ) -> Vec<Result<Vec<u32>>> {
        Runner::next(&mut self.model, batch, beside)
    }
    fn close(&mut self, id: u64, session: Session) {
        if let Some(digests) = &mut self.digests {
            digests.insert(id, self.model.digest(&session));
        }
    }
}

#[derive(Clone)]
struct Request {
    name: String,
    prompt: Vec<u32>,
    max_tokens: usize,
    sampling: Sampling,
    seed: u64,
}

type Tokens = Rc<RefCell<Vec<u32>>>;

fn job(request: &Request) -> (Job<'static>, Tokens) {
    let tokens = Tokens::default();
    let to = tokens.clone();
    let job = Job {
        prompt: request.prompt.clone(),
        shared: None,
        max_tokens: request.max_tokens,
        end: Vec::new(),
        sampling: request.sampling.clone(),
        seed: request.seed,
        // End tokens are ignored, so that every request has the planned length.
        on_token: Box::new(move |slice| {
            to.borrow_mut().extend(slice);
            Ok(Taken {
                used: slice.len(),
                finish: None,
            })
        }),
    };
    (job, tokens)
}

fn failed(what: String) -> RuntimeError {
    RuntimeError::Verification(what)
}

struct Outcome {
    /// Tokens and digest of the final state, per request.
    answers: Vec<(Vec<u32>, String)>,
    /// The most sessions that ran side by side.
    together: usize,
    /// Steps during which a request waited although a slot was free, so for pages.
    waited: usize,
}

/// Runs the requests in order. They arrive one step apart, so prompts fall between decode steps.
fn run(model: &mut Model<'_>, requests: &[Request]) -> Result<Outcome> {
    let noting = Noting {
        model,
        digests: Some(BTreeMap::new()),
    };
    let mut engine = Engine::new(noting, requests.len());
    let mut started = Vec::new();
    let (mut together, mut waited) = (0, 0);
    let mut next = requests.iter();
    loop {
        if let Some(request) = next.next() {
            let (job, tokens) = job(request);
            let id = engine
                .submit(job)
                .map_err(|e| failed(format!("{} was rejected: {e:?}", request.name)))?;
            started.push((id, tokens));
        } else if engine.idle() {
            break;
        }
        for event in engine.step() {
            if let Event::Failed { id, error } = event {
                return Err(failed(format!("request {id} failed: {error}")));
            }
        }
        together = together.max(engine.running());
        waited += usize::from(engine.waiting() > 0 && engine.running() <= SESSIONS);
    }
    let mut digests = engine.runner_mut().digests.take().unwrap_or_default();
    let mut answers = Vec::new();
    for (id, tokens) in started {
        let digest = digests
            .remove(&id)
            .ok_or_else(|| failed(format!("request {id} never closed")))??;
        answers.push((tokens.take(), digest));
    }
    Ok(Outcome {
        answers,
        together,
        waited,
    })
}

fn no_page_left(model: &Model<'_>, after: &str) -> Result<()> {
    let [mapped, reserved, peak, total] = model.kv_pages();
    println!("PAGES after {after}: mapped={mapped} reserved={reserved} peak={peak} total={total}");
    if mapped != 0 || reserved != 0 {
        return Err(failed(format!("{after} left pages behind")));
    }
    Ok(())
}

/// Decoding may map pages but must not allocate, also when it crosses into new pages. The first
/// pass records the graph of every kind of step on the way, which may allocate in the driver.
fn count_decode(model: &mut Model<'_>, request: &Request) -> Result<()> {
    for pass in ["recording", "recorded"] {
        let mut random = Random::new(request.seed);
        let mut session = model.session(request.prompt.len() + request.max_tokens - 1)?;
        let sampling = &request.sampling;
        let mut token =
            model.prefill_and_draw(&request.prompt, &mut session, sampling, &mut random)?;
        let before = model.kv_pages()[0];
        workspace::start_count()?;
        for _ in 2..request.max_tokens {
            token = model.forward_draw(&[i64::from(token)], &mut session, sampling, &mut random)?;
        }
        let allocations = workspace::stop_count()?;
        let new = model.kv_pages()[0] - before;
        println!(
            "DECODE {} {pass} allocations={allocations} new_pages={new}",
            request.name
        );
        if new == 0 || (pass == "recorded" && allocations != 0) {
            return Err(failed("decode allocated, or never needed a page".into()));
        }
    }
    Ok(())
}

/// Feeds the answer of `request` again, several consecutive tokens per step. Every row must draw
/// what a step of its own drew, and the state must come out the same.
fn chains(model: &mut Model<'_>, request: &Request, answer: &(Vec<u32>, String)) -> Result<()> {
    let (tokens, digest) = answer;
    for width in [2, 3, 4] {
        let mut random = Random::new(request.seed);
        let mut session = model.session(request.prompt.len() + request.max_tokens - 1)?;
        let sampling = &request.sampling;
        let first = model.prefill_and_draw(&request.prompt, &mut session, sampling, &mut random)?;
        let mut drawn = vec![first];
        for tokens in tokens[..tokens.len() - 1].chunks(width) {
            let feed = Feed {
                session: &mut session,
                tokens,
                sampling,
                random: &mut random,
            };
            drawn.extend(model.step(&mut [feed]).remove(0)?);
        }
        let same = drawn == *tokens && model.digest(&session)? == *digest;
        println!(
            "CHAIN {} rows={width} {}",
            request.name,
            if same { "same" } else { "DIFFERS" }
        );
        if !same {
            let at = drawn.iter().zip(tokens).position(|(a, b)| a != b);
            return Err(failed(format!(
                "{} changed at {width} tokens per step, first token {at:?}",
                request.name
            )));
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let [checkpoint, manifest, prompts] = args.as_slice() else {
        return Err(RuntimeError::Invalid(
            "rllm-sessions CHECKPOINT MANIFEST PROMPTS.json, a list of [name, token IDs]".into(),
        ));
    };
    let prompts: Vec<(String, Vec<u32>)> = serde_json::from_slice(&std::fs::read(prompts)?)?;
    if prompts.len() <= SESSIONS {
        return Err(RuntimeError::Invalid(format!(
            "need more than {SESSIONS} prompts, so that one has to wait"
        )));
    }
    let requests: Vec<Request> = prompts
        .into_iter()
        .enumerate()
        .map(|(i, (name, prompt))| Request {
            name,
            prompt,
            // Different lengths, so sessions end at different times.
            max_tokens: 24 + 8 * i,
            sampling: if i % 2 == 0 {
                Sampling {
                    temperature: 0.0,
                    ..Sampling::default()
                }
            } else {
                Sampling::default()
            },
            seed: i as u64,
        })
        .collect();
    let lengths: Vec<usize> = requests
        .iter()
        .map(|r| r.prompt.len() + r.max_tokens)
        .collect();
    let longest = lengths.iter().copied().max().unwrap_or_default();

    let limits = limits_for(SESSIONS + 1, longest);
    let config =
        rllm_checkpoint::qwen4::Config::parse(&std::fs::read(checkpoint.join("config.json"))?)?;
    let format = KvFormat::from_env()?;
    let layout = kv::layout(&config.text_config, limits.positions(), format)?;
    let mut pages: Vec<usize> = lengths.iter().map(|&n| layout.pages(n as u64)).collect();
    pages.sort_unstable_by(|a, b| b.cmp(a));
    let total = pages[..SESSIONS].iter().sum();
    let crosses = |r: &&Request| {
        let prompt = r.prompt.len() as u64;
        layout.pages(prompt) < layout.pages(prompt + r.max_tokens as u64 - 2)
    };
    let growing = requests
        .iter()
        .find(crosses)
        .ok_or_else(|| failed("no request needs a new page while it decodes".into()))?;
    let options = KvOptions {
        pages: Some(total),
        format,
        ..Default::default()
    };
    let mut model = Model::open_with_kv(checkpoint, manifest, true, limits, options)?;

    model.poison_kv(Some(0));
    let mut alone = Vec::new();
    for request in &requests {
        alone.extend(run(&mut model, std::slice::from_ref(request))?.answers);
    }
    no_page_left(&model, "single runs")?;
    for (request, answer) in requests.iter().zip(&alone) {
        chains(&mut model, request, answer)?;
    }
    no_page_left(&model, "chains")?;
    count_decode(&mut model, growing)?;
    no_page_left(&model, "counted decode")?;

    model.poison_kv(Some(LARGE));
    let start = Instant::now();
    let all = run(&mut model, &requests)?;
    for ((request, alone), together) in requests.iter().zip(&alone).zip(&all.answers) {
        let same = alone == together;
        println!(
            "SESSION {} prompt={} tokens={} state={} {}",
            request.name,
            request.prompt.len(),
            together.0.len(),
            &together.1[..16],
            if same { "same" } else { "DIFFERS" }
        );
        if !same || together.0.len() != request.max_tokens {
            let at = alone.0.iter().zip(&together.0).position(|(a, b)| a != b);
            return Err(failed(format!(
                "{} changed beside other sessions, first token {at:?}",
                request.name
            )));
        }
    }
    println!(
        "INTERLEAVED requests={} side_by_side={} steps_short_of_pages={} seconds={:.2}",
        requests.len(),
        all.together,
        all.waited,
        start.elapsed().as_secs_f64()
    );
    if all.together < SESSIONS || all.waited == 0 {
        return Err(failed(
            "the run did not fill the pool and make one wait".into(),
        ));
    }
    no_page_left(&model, "interleaved sessions")?;

    // A long prompt that ends while its next chunk is on its way leaves nothing to the next one.
    let long = (0..requests.len())
        .max_by_key(|&i| requests[i].prompt.len())
        .ok_or_else(|| failed("no requests".into()))?;
    {
        let noting = Noting {
            model: &mut model,
            digests: None,
        };
        let mut engine = Engine::new(noting, 1);
        let dropped = engine
            .submit(job(&requests[long]).0)
            .map_err(|e| failed(format!("the long prompt was rejected: {e:?}")))?;
        engine.step();
        if !engine.cancel(dropped) {
            return Err(failed("the long prompt ended in one step".into()));
        }
    }
    if run(&mut model, &requests[long..=long])?.answers[0] != alone[long] {
        return Err(failed("a cancelled prompt changed the next one".into()));
    }
    // A feed that cannot run fails by itself, and its session refuses later calls only if its
    // state was touched.
    {
        let short = (0..requests.len())
            .min_by_key(|&i| requests[i].prompt.len())
            .expect("there are requests");
        let request = &requests[short];
        let capacity = request.prompt.len() + 8;
        let sampling = &request.sampling;
        let mut randoms = [Random::new(request.seed), Random::new(request.seed)];
        let mut open = [model.session(capacity)?, model.session(capacity)?];
        let mut last = [0; 2];
        for i in 0..2 {
            last[i] =
                model.prefill_and_draw(&request.prompt, &mut open[i], sampling, &mut randoms[i])?;
        }
        let bad = [u32::MAX];
        let [a, b] = &mut open;
        let [ra, rb] = &mut randoms;
        let mut feeds = [
            Feed {
                session: a,
                tokens: &bad,
                sampling,
                random: ra,
            },
            Feed {
                session: b,
                tokens: &last[1..],
                sampling,
                random: rb,
            },
        ];
        let drawn = model.step(&mut feeds);
        let next = alone[short].0[1];
        if drawn[0].is_ok() || !matches!(&drawn[1], Ok(t) if t[..] == [next]) {
            return Err(failed(
                "a bad feed was accepted or changed its neighbour".into(),
            ));
        }
        let token = [i64::from(last[0])];
        if model.forward_draw(&token, &mut open[0], sampling, &mut randoms[0])? != next {
            return Err(failed("a refused feed changed its session".into()));
        }
    }
    no_page_left(&model, "cancelled and refused work")?;

    // Short requests in a full queue, some cancelled while they wait or run.
    let start = Instant::now();
    let noting = Noting {
        model: &mut model,
        digests: None,
    };
    let mut engine = Engine::new(noting, 4);
    let source = requests
        .iter()
        .find(|r| r.prompt.len() >= 8)
        .ok_or_else(|| failed("no prompt has eight tokens".into()))?;
    let tiny = Request {
        name: "tiny".into(),
        prompt: source.prompt[..8].to_vec(),
        max_tokens: 3,
        ..source.clone()
    };
    let too_long = Request {
        max_tokens: limits.positions() as usize + 1,
        ..tiny.clone()
    };
    let (mut full, mut cancelled, mut done) = (0, 0, 0);
    let mut answers: Vec<(u64, Tokens)> = Vec::new();
    let mut check = |events: Vec<Event>| -> Result<()> {
        for event in events {
            match event {
                Event::Started { .. } => {}
                Event::Done { .. } => done += 1,
                Event::Failed { id, error } => {
                    return Err(failed(format!("short request {id} failed: {error}")));
                }
            }
        }
        Ok(())
    };
    for i in 0..SHORT_REQUESTS {
        if engine.submit(job(&too_long).0) != Err(Rejected::TooLong) {
            return Err(failed("a request beyond the limits was accepted".into()));
        }
        let id = loop {
            let (job, tokens) = job(&tiny);
            match engine.submit(job) {
                Ok(id) => {
                    answers.push((id, tokens));
                    break id;
                }
                Err(Rejected::QueueFull) => full += 1,
                Err(e) => return Err(failed(format!("short request {i} was rejected: {e:?}"))),
            }
            check(engine.step())?;
        };
        if i % 7 == 3 && engine.cancel(id - i as u64 % 5) {
            cancelled += 1;
        }
    }
    while !engine.idle() {
        check(engine.step())?;
    }
    drop(engine);
    let whole: Vec<Vec<u32>> = answers
        .iter()
        .map(|(_, t)| t.take())
        .filter(|t| t.len() == tiny.max_tokens)
        .collect();
    if whole.iter().any(|t| t != &whole[0]) {
        return Err(failed("equal short requests got different answers".into()));
    }
    println!(
        "SHORT requests={SHORT_REQUESTS} done={done} cancelled={cancelled} queue_full={full} seconds={:.2}",
        start.elapsed().as_secs_f64()
    );
    if done + cancelled != SHORT_REQUESTS || cancelled == 0 || full == 0 {
        return Err(failed("short requests are missing".into()));
    }
    no_page_left(&model, "short requests")?;

    // After all of that the first request still gives its first answer.
    if run(&mut model, &requests[..1])?.answers[0] != alone[0] {
        return Err(failed("the first request changed at the end".into()));
    }
    println!("PEAK workspace,state,kv={:?}", model.peak_bytes());
    println!("SESSIONS OK");
    Ok(())
}
