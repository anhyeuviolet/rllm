//! What `rllm-mtp-speed` measures: answers with drafts of the MTP layer beside the same answers
//! without.
//!
//! Without drafts a session takes plain steps, and nothing of the MTP layer runs: this is what the
//! server does today. Every graph is recorded once, when the first step of its shape comes. That
//! time is measured, left out of every clock below, and shown.
use crate::{
    Result, RuntimeError,
    model::{
        Feed, Model, Progress,
        mtp::{MTP_DEPTH, Mtp},
        round::Turn,
    },
};
use rllm_text::sampler::{Random, Sampling};
use serde::Deserialize;
use serde_json::{Value, json};
use std::time::{Duration, Instant};

/// A case as `speed.py` writes it, with one prompt, or as `batch_speed.py` does, with one prompt
/// per session, all different.
#[derive(Debug, Clone, Deserialize)]
pub struct Case {
    pub name: String,
    pub prompt: Option<Vec<u32>>,
    #[serde(default)]
    pub prompts: Vec<Vec<u32>>,
    pub max_tokens: usize,
    /// Generate `max_tokens` tokens whatever they are. Always so for several prompts.
    #[serde(default)]
    ignore_end: bool,
    /// Text that has to come within the first characters of the answer.
    pub passcode: Option<String>,
    #[serde(default)]
    pub passcode_within: usize,
}

impl Case {
    /// The prompts of `sessions` sessions side by side, if there are as many.
    pub fn prompts(&self, sessions: usize) -> Option<Vec<&[u32]>> {
        let prompts: Vec<&[u32]> = self
            .prompt
            .iter()
            .chain(&self.prompts)
            .map(Vec::as_slice)
            .collect();
        (sessions > 0 && prompts.len() >= sessions).then(|| prompts[..sessions].to_vec())
    }

    fn ends(&self) -> bool {
        !self.ignore_end && self.prompt.is_some()
    }
}

/// What is measured of every case.
#[derive(Debug, Clone)]
pub struct Plan {
    /// Tokens to draft in every round. 0 is without the MTP layer.
    pub depths: Vec<usize>,
    pub sessions: Vec<usize>,
    /// Answers at the sampling of the service. One more is greedy.
    pub seeds: usize,
}

impl Plan {
    /// The depths in the order of one seed, so that no depth is always the first or the last.
    fn order(&self, seed: usize) -> Vec<usize> {
        let mut order = self.depths.clone();
        order.rotate_left(seed / 2 % self.depths.len().max(1));
        if seed % 2 == 1 {
            order.reverse();
        }
        order
    }
}

/// One answer to give out: the case, the sessions, the depth, the seed or none for the greedy one,
/// the place of the session, and its tokens.
pub type OnAnswer<'a> =
    dyn FnMut(&Case, usize, usize, Option<usize>, usize, &[u32]) -> Result<Value> + 'a;

/// Milliseconds of one round: draft, window, draw, commit, host, and all of it.
type Parts = [f64; 6];
const PARTS: [&str; 6] = ["draft", "window", "draw", "commit", "host", "all"];

/// What the sessions of one case gave side by side.
#[derive(Default)]
struct Run {
    answers: Vec<Vec<u32>>,
    /// Seconds from the start of every prompt to its first token.
    read: Vec<f64>,
    /// Seconds in which all sessions generated, and the tokens of each in that time.
    seconds: f64,
    tokens: Vec<usize>,
    /// Of the rounds of all sessions together.
    rounds: Vec<Parts>,
    /// Rounds of single sessions, and by place of a draft how many were checked and were right.
    turns: usize,
    checked: [usize; MTP_DEPTH],
    right: [usize; MTP_DEPTH],
    recorded: Duration,
}

/// Time without what went into recording graphs.
struct Clock {
    started: Instant,
    recorded: Duration,
}

fn recorded(model: &Model<'_>, mtp: &Mtp) -> Duration {
    model.recording() + mtp.recording()
}

impl Clock {
    fn start(model: &Model<'_>, mtp: &Mtp) -> Self {
        Self {
            recorded: recorded(model, mtp),
            started: Instant::now(),
        }
    }

    fn read(&self, model: &Model<'_>, mtp: &Mtp) -> f64 {
        let all = self.started.elapsed();
        all.saturating_sub(recorded(model, mtp) - self.recorded)
            .as_secs_f64()
    }
}

fn ms(time: Duration) -> f64 {
    time.as_secs_f64() * 1e3
}

/// Of an even number of values the mean of the two in the middle. Not a number for none, which JSON
/// shows as null.
fn median(mut x: Vec<f64>) -> f64 {
    x.sort_by(f64::total_cmp);
    let half = x.len() / 2;
    match x.len() {
        0 => f64::NAN,
        n if n % 2 == 0 => (x[half - 1] + x[half]) / 2.,
        _ => x[half],
    }
}

fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len() as f64
}

/// Answers `prompts` side by side, `depth` drafts a round.
#[allow(clippy::too_many_arguments)]
fn answer(
    model: &mut Model<'_>,
    mtp: &mut Mtp,
    prompts: &[&[u32]],
    most: usize,
    end: &[u32],
    depth: usize,
    sampling: &Sampling,
    seed: usize,
) -> Result<Run> {
    if most == 0 {
        return Err(RuntimeError::Invalid("an answer of no tokens".into()));
    }
    let before = recorded(model, mtp);
    let mut run = Run::default();
    let mut open = Vec::new();
    for (i, prompt) in prompts.iter().enumerate() {
        let mut session = model.session(prompt.len() + most)?;
        let mut drafter = match depth {
            0 => None,
            _ => Some(mtp.session(model, prompt.len() + most)?),
        };
        // One session draws as in the other programs.
        let mut random = Random::new((seed * prompts.len() + i) as u64);
        model.synchronize()?;
        let clock = Clock::start(model, mtp);
        let mut rest = *prompt;
        let first = loop {
            let (session, random) = (&mut session, &mut random);
            let read = match &mut drafter {
                None => model.read(rest, session, sampling, random)?,
                Some(d) => model.read_drafting(mtp, d, rest, session, sampling, random)?,
            };
            match read {
                Progress::Read(n) => rest = &rest[n..],
                Progress::Drawn(id) => break id,
            }
        };
        run.read.push(clock.read(model, mtp));
        run.answers.push(vec![first]);
        open.push((session, drafter, random));
    }
    let done =
        |answer: &[u32]| answer.len() >= most || answer.last().is_some_and(|t| end.contains(t));
    // The MTP layer may still read the end of the last prompt.
    model.synchronize()?;
    let clock = Clock::start(model, mtp);
    let mut together = true;
    while run.answers.iter().any(|answer| !done(answer)) {
        let recording = recorded(model, mtp);
        let (times, window) = (mtp.times(), model.window_times());
        let started = Instant::now();
        let mut feeding = Vec::new();
        let mut turns = Vec::new();
        for (i, ((session, drafter, random), answer)) in
            open.iter_mut().zip(&run.answers).enumerate()
        {
            if done(answer) {
                continue;
            }
            let token = *answer.last().expect("a first token");
            match drafter {
                None => feeding.push((i, session, random, [token])),
                Some(drafter) => turns.push((
                    i,
                    Turn {
                        session,
                        drafter: Some(drafter),
                        token,
                        depth,
                        most: most - answer.len(),
                        end,
                        sampling,
                        random,
                    },
                )),
            }
        }
        let mut drawn: Vec<(usize, Vec<u32>, usize)> = Vec::new();
        if depth == 0 {
            let (places, mut feeds): (Vec<_>, Vec<_>) = feeding
                .iter_mut()
                .map(|(i, session, random, token)| {
                    let feed = Feed {
                        session,
                        tokens: &token[..],
                        sampling,
                        random,
                    };
                    (*i, feed)
                })
                .unzip();
            for (i, tokens) in places.into_iter().zip(model.step(&mut feeds)) {
                drawn.push((i, tokens?, 0));
            }
        } else {
            let (places, mut turns): (Vec<_>, Vec<_>) = turns.into_iter().unzip();
            for (i, out) in places.into_iter().zip(model.round(mtp, &mut turns)) {
                let out = out?;
                if let Some(fault) = out.fault {
                    return Err(fault);
                }
                drawn.push((i, out.tokens, out.drafted));
            }
        }
        let (all, at) = (started.elapsed(), clock.read(model, mtp));
        run.turns += drawn.len();
        for (i, tokens, drafted) in drawn {
            run.checked.iter_mut().take(drafted).for_each(|n| *n += 1);
            let right = tokens.len() - 1;
            run.right.iter_mut().take(right).for_each(|n| *n += 1);
            run.answers[i].extend(tokens);
        }
        if together {
            // The last round in which all sessions take part counts whole.
            run.seconds = at;
            run.tokens = run.answers.iter().map(|answer| answer.len() - 1).collect();
            together = !run.answers.iter().any(|answer| done(answer));
            // A round that recorded a graph says nothing about the others.
            if recording == recorded(model, mtp) {
                let now = model.window_times();
                let [step, draw, commit] = std::array::from_fn(|i| ms(now[i] - window[i]));
                let (draft, all) = (ms(mtp.times().draft - times.draft), ms(all));
                let step = if depth == 0 { all } else { step };
                let host = all - draft - step - draw - commit;
                run.rounds.push([draft, step, draw, commit, host, all]);
            }
        }
    }
    run.recorded = recorded(model, mtp) - before;
    Ok(run)
}

/// The first place where two answers differ, and the two best logits of plain steps there.
fn difference(
    model: &mut Model<'_>,
    prompt: &[u32],
    want: &[u32],
    got: &[u32],
) -> Result<Option<Value>> {
    let differs = |i: &usize| want.get(*i) != got.get(*i);
    let Some(at) = (0..want.len().max(got.len())).find(differs) else {
        return Ok(None);
    };
    let mut out = json!({"at": at, "without_drafts": want.get(at), "with_drafts": got.get(at)});
    if at > 0 && at < want.len() {
        let (greedy, mut random) = (Sampling::GREEDY, Random::new(0));
        let mut session = model.session(prompt.len() + at)?;
        model.prefill_and_draw(prompt, &mut session, &greedy, &mut random)?;
        for token in want[..at].chunks(1) {
            let feed = Feed {
                session: &mut session,
                tokens: token,
                sampling: &greedy,
                random: &mut random,
            };
            model.step(&mut [feed]).remove(0)?;
        }
        let logits = model.step_logits(0)?.into_iter();
        let logits = logits.map(rllm_checkpoint::fp8::bf16_to_f32);
        let mut best: Vec<(f32, usize)> = logits.zip(0..).collect();
        best.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        out["best"] = json!([best[0].1, best[1].1]);
        out["best_logits"] = json!([best[0].0, best[1].0]);
        out["gap"] = json!(best[0].0 - best[1].0);
    }
    Ok(Some(out))
}

/// Everything about one case, one number of sessions and one depth, over the seeds.
fn cell(case: &Case, prompts: &[&[u32]], depth: usize, greedy: bool, runs: &[Run]) -> Value {
    let k = prompts.len();
    // Every session alone.
    let speeds = |run: &Run| -> Vec<f64> {
        let speed = |&n: &usize| n as f64 / run.seconds;
        run.tokens.iter().map(speed).collect()
    };
    let all: Vec<Parts> = runs.iter().flat_map(|run| run.rounds.clone()).collect();
    let part = |i: usize| -> Vec<f64> { all.iter().map(|parts| parts[i]).collect() };
    let mut medians = serde_json::Map::new();
    let mut means = serde_json::Map::new();
    for (i, name) in PARTS.into_iter().enumerate() {
        medians.insert(name.into(), json!(median(part(i))));
        means.insert(name.into(), json!(mean(&part(i))));
    }
    let sum = |of: fn(&Run) -> usize| runs.iter().map(of).sum::<usize>();
    let seconds = runs.iter().map(|run| run.seconds).sum::<f64>();
    let together = sum(|run| run.tokens.iter().sum());
    let each: Vec<f64> = runs.iter().flat_map(speeds).collect();
    let turns = sum(|run| run.turns);
    let tokens = sum(|run| run.answers.iter().map(|answer| answer.len() - 1).sum());
    let places = |of: fn(&Run) -> &[usize; MTP_DEPTH]| -> Vec<usize> {
        (0..depth)
            .map(|i| runs.iter().map(|run| of(run)[i]).sum())
            .collect()
    };
    let (checked, right) = (places(|run| &run.checked), places(|run| &run.right));
    let rate = |(&right, &checked): (&usize, &usize)| right as f64 / checked.max(1) as f64;
    // By the place of the prompt.
    let read = |(i, prompt): (usize, &&[u32])| -> f64 {
        let speed = |run: &Run| prompt.len() as f64 / run.read[i];
        median(runs.iter().map(speed).collect())
    };
    json!({
        "name": case.name, "sessions": k, "depth": depth,
        "temperature": if greedy { 0. } else { Sampling::default().temperature },
        "prompts": prompts.iter().map(|p| p.len()).collect::<Vec<_>>(),
        "runs": runs.len(), "tokens": tokens,
        // All sessions together over the time in which all of them generated, which is what counts
        // to compare depths. Then a session: the mean and the median over all of them and seeds.
        "seconds": seconds, "tok_s_total": together as f64 / seconds,
        "tok_s_mean": mean(&each), "tok_s_median": median(each),
        "tok_s_by_run": runs.iter().map(speeds).collect::<Vec<_>>(),
        "rounds": turns,
        "tokens_per_round": tokens as f64 / turns.max(1) as f64,
        "checked": checked, "right": right,
        "right_share": right.iter().zip(&checked).map(rate).collect::<Vec<_>>(),
        "rounds_timed": all.len(),
        "round_ms_median": medians, "round_ms_mean": means,
        "read_tok_s": prompts.iter().enumerate().map(read).collect::<Vec<_>>(),
        "record_ms": runs.iter().map(|run| ms(run.recorded)).sum::<f64>(),
    })
}

/// Runs `cases` as `plan` says and gives every line of the result to `out`, with its kind. The
/// depths of a seed follow each other, in another order for every seed. `end` are the end tokens of
/// the model, for the cases that heed them.
pub fn measure(
    model: &mut Model<'_>,
    mtp: &mut Mtp,
    cases: &[Case],
    plan: &Plan,
    end: &[u32],
    on_answer: &mut OnAnswer<'_>,
    out: &mut dyn FnMut(&str, Value) -> Result<()>,
) -> Result<()> {
    if plan.depths.iter().any(|&depth| depth > MTP_DEPTH) || plan.depths.is_empty() {
        let what = format!("depths of 0 to {MTP_DEPTH}, not {:?}", plan.depths);
        return Err(RuntimeError::Invalid(what));
    }
    let mut free = model.free_bytes()?;
    for &k in &plan.sessions {
        let Some(warm) = cases.iter().find_map(|case| case.prompts(k)) else {
            out(
                "SKIP",
                json!({"sessions": k, "why": "no case has as many prompts"}),
            )?;
            continue;
        };
        let warm: Vec<&[u32]> = warm.iter().map(|p| &p[..p.len().min(600)]).collect();
        for &depth in &plan.depths {
            answer(model, mtp, &warm, 24, &[], depth, &Sampling::default(), 0)?;
        }
        for case in cases {
            let Some(prompts) = case.prompts(k) else {
                continue;
            };
            let end = if case.ends() { end } else { &[] };
            let mut runs: Vec<[Vec<Run>; 2]> =
                plan.depths.iter().map(|_| Default::default()).collect();
            for seed in 0..=plan.seeds {
                let greedy = seed == plan.seeds;
                let sampling = if greedy {
                    Sampling::GREEDY
                } else {
                    Sampling::default()
                };
                for depth in plan.order(seed) {
                    let draw = if greedy { 0 } else { seed };
                    let most = case.max_tokens;
                    let run = answer(model, mtp, &prompts, most, end, depth, &sampling, draw)?;
                    let named = (!greedy).then_some(seed);
                    let mut notes = Vec::new();
                    for (i, tokens) in run.answers.iter().enumerate() {
                        notes.push(on_answer(case, k, depth, named, i, tokens)?);
                    }
                    out(
                        "RUN",
                        json!({
                            "name": case.name, "sessions": k, "depth": depth, "seed": named,
                            "tokens": run.answers.iter().map(Vec::len).collect::<Vec<_>>(),
                            "seconds": run.seconds, "read_seconds": run.read,
                            "record_ms": ms(run.recorded), "answers": notes,
                        }),
                    )?;
                    let at = plan
                        .depths
                        .iter()
                        .position(|&d| d == depth)
                        .expect("planned");
                    runs[at][usize::from(greedy)].push(run);
                    free = free.min(model.free_bytes()?);
                }
            }
            let plain = plan.depths.iter().position(|&depth| depth == 0);
            for (at, &depth) in plan.depths.iter().enumerate() {
                for greedy in [false, true] {
                    let mine = &runs[at][usize::from(greedy)];
                    if mine.is_empty() {
                        continue;
                    }
                    let mut line = cell(case, &prompts, depth, greedy, mine);
                    if let Some(plain) = plain.filter(|_| depth > 0) {
                        let mut same = 0;
                        let mut differences = Vec::new();
                        for (seed, (got, want)) in mine
                            .iter()
                            .zip(&runs[plain][usize::from(greedy)])
                            .enumerate()
                        {
                            for (i, prompt) in prompts.iter().enumerate() {
                                let (want, got) = (&want.answers[i], &got.answers[i]);
                                match difference(model, prompt, want, got)? {
                                    None => same += 1,
                                    Some(mut what) => {
                                        (what["seed"], what["session"]) = (json!(seed), json!(i));
                                        differences.push(what);
                                    }
                                }
                            }
                        }
                        line["same_as_depth_0"] = json!(same);
                        line["differences"] = json!(differences);
                    }
                    out("CELL", line)?;
                }
            }
        }
    }
    out("FREE", json!({"least_free_bytes": free}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        kv_format::FP8,
        model::testing::{Fixture, mtp},
    };
    use std::{cell::RefCell, rc::Rc};

    fn plan(depths: &[usize]) -> Plan {
        Plan {
            depths: depths.to_vec(),
            sessions: vec![1, 2, 4, 5],
            seeds: 2,
        }
    }

    #[test]
    fn every_seed_has_all_depths_in_another_order() {
        let plan = plan(&[0, 1, 2, 3]);
        let orders: Vec<_> = (0..4).map(|seed| plan.order(seed)).collect();
        let want = [[0, 1, 2, 3], [3, 2, 1, 0], [1, 2, 3, 0], [0, 3, 2, 1]];
        assert_eq!(orders, want);
    }

    #[test]
    fn cases_of_all_programs_are_read() {
        let json = r#"[{"name":"code","prompt":[1,2],"max_tokens":9},
            {"name":"long","prompt":[1],"max_tokens":5,"ignore_end":true,"passcode":"x",
             "passcode_within":40,"dry":true},
            {"name":"batch","prompts":[[1],[2],[3]],"max_tokens":7,"dry":false}]"#;
        let cases: Vec<Case> = serde_json::from_str(json).unwrap();
        let counts = |k: usize| -> Vec<bool> {
            let has = |case: &Case| case.prompts(k).is_some();
            cases.iter().map(has).collect()
        };
        assert_eq!(counts(1), [true, true, true]);
        assert_eq!(counts(3), [false, false, true]);
        assert_eq!(counts(4), [false, false, false]);
        assert_eq!(cases[2].prompts(2).unwrap(), [[2 - 1], [2]]);
        let ends: Vec<bool> = cases.iter().map(Case::ends).collect();
        assert_eq!(ends, [true, false, false]);
    }

    #[test]
    fn a_median_favours_nobody() {
        assert_eq!(median(vec![4., 1., 2.]), 2.);
        assert_eq!(median(vec![9., 1., 3., 2.]), 2.5);
        assert!(json!(median(vec![])).is_null());
    }

    /// Four sessions of unlike speed in two runs: the total counts all tokens and all seconds.
    #[test]
    fn a_cell_counts_all_sessions_and_all_seconds() {
        let case: Case =
            serde_json::from_str(r#"{"name":"x","prompts":[],"max_tokens":9}"#).unwrap();
        let run = |tokens: [usize; 4], seconds: f64| Run {
            answers: tokens.map(|n| vec![0; n + 1]).to_vec(),
            read: vec![1.; 4],
            seconds,
            tokens: tokens.to_vec(),
            ..Run::default()
        };
        let runs = [run([10, 20, 30, 40], 1.), run([10, 20, 30, 100], 4.)];
        let cell = cell(&case, &[&[1], &[1], &[1], &[1]], 1, false, &runs);
        assert_eq!(cell["tok_s_total"], (100. + 160.) / 5.);
        // 10, 20, 30, 40, 2.5, 5, 7.5 and 25 tokens a second.
        assert_eq!(cell["tok_s_mean"], 140. / 8.);
        assert_eq!(cell["tok_s_median"], (10. + 20.) / 2.);
        // No round was timed.
        assert!(cell["round_ms_median"]["all"].is_null() && cell["rounds_timed"] == 0);
    }

    /// By session its rounds and tokens so far, then by place the drafts that the model saw and
    /// those that were right.
    type Told = Rc<RefCell<(Vec<(usize, usize)>, [[usize; MTP_DEPTH]; 2])>>;

    /// Puts so many right tokens of `known`, by round, in the place of the drafts, then wrong ones.
    /// Every session has to take part in every round.
    fn put_right_ones(mtp: &mut Mtp, known: &[Vec<u32>], right: &'static [usize]) -> Told {
        let told = Told::default();
        told.borrow_mut().0 = vec![(0, 1); known.len()];
        let (tell, known) = (told.clone(), known.to_vec());
        mtp.swap = Some(Box::new(move |i, drafts| {
            let (sessions, [seen, fine]) = &mut *tell.borrow_mut();
            let (rounds, done) = &mut sessions[i];
            let hits = right[*rounds % right.len()].min(drafts.len());
            for (at, draft) in drafts.iter_mut().enumerate() {
                let next = known[i][*done + at];
                *draft = if at < hits {
                    next
                } else {
                    (next + 1) % 248_320
                };
                seen[at] += 1;
                fine[at] += usize::from(at < hits);
            }
            (*rounds, *done) = (*rounds + 1, *done + hits + 1);
        }));
        told
    }

    /// Drafts that are right as planned are counted as such, and an end token ends an answer.
    #[test]
    #[ignore = "requires CUDA with 11 GB free, and NVRTC"]
    fn gpu_mtp_speed_counts_right_drafts_and_heeds_end_tokens() -> Result<()> {
        const MOST: usize = 40;
        const LENS: [usize; 4] = [300, 40, 700, 90];
        let ids = |n: usize| -> Vec<u32> { (0..n as u32).map(|i| i * 7919 % 248_320).collect() };
        let prompts = LENS.map(ids);
        let s = &Sampling::default();
        Fixture::for_sessions(4)?.with_kv(&FP8, 4, 800, 4 * 800, |model| {
            let mut mtp = mtp(model, 800, 4, &FP8)?;
            for k in [1, 4] {
                let prompts: Vec<&[u32]> = prompts[..k].iter().map(Vec::as_slice).collect();
                let plain = answer(model, &mut mtp, &prompts, MOST, &[], 0, s, 1)?;
                assert_eq!((plain.checked, plain.right), ([0; 3], [0; 3]));
                for depth in 1..=MTP_DEPTH {
                    let told = put_right_ones(&mut mtp, &plain.answers, &[3, 1, 0, 2]);
                    let run = answer(model, &mut mtp, &prompts, MOST, &[], depth, s, 1)?;
                    let (sessions, [seen, fine]) = &*told.borrow();
                    println!("COUNTS x{k} depth {depth}: checked {seen:?}, right {fine:?}");
                    assert_eq!((&run.checked, &run.right), (seen, fine));
                    let rounds: usize = sessions.iter().map(|(rounds, _)| rounds).sum();
                    assert_eq!(run.turns, rounds);
                    assert!(fine[..depth].iter().all(|&n| n > 0) && fine[0] < seen[0]);
                    assert_eq!(run.answers, plain.answers);
                }
                // A token that was not there before ends the first answer, and it may end others.
                let known = &plain.answers[0];
                let new = |at: &usize| !known[..*at].contains(&known[*at]);
                let at = (1..MOST - 1).rev().find(new).expect("two different tokens");
                let end = [known[at]];
                let cut = |answer: &Vec<u32>| -> Vec<u32> {
                    let last = answer.iter().position(|id| *id == end[0]);
                    answer[..last.map_or(MOST, |last| last + 1)].to_vec()
                };
                let want: Vec<Vec<u32>> = plain.answers.iter().map(cut).collect();
                for depth in [0, 3] {
                    mtp.swap = None;
                    if k == 1 {
                        put_right_ones(&mut mtp, &plain.answers, &[3]);
                    }
                    let run = answer(model, &mut mtp, &prompts, MOST, &end, depth, s, 1)?;
                    let sizes: Vec<usize> = run.answers.iter().map(Vec::len).collect();
                    println!("ENDS x{k} depth {depth}: answers of {sizes:?} tokens");
                    assert_eq!(run.answers, want, "x{k} depth {depth}");
                }
                mtp.swap = None;
            }
            Ok(())
        })
    }

    /// The program on a made-up model: the counts add up, no answer depends on the depth, and one
    /// that does is found with the logits there.
    #[test]
    #[ignore = "requires CUDA with 10 GB free, and NVRTC"]
    fn gpu_mtp_speed_measures_what_it_says() -> Result<()> {
        const MOST: usize = 30;
        let ids =
            |n: u32, by: u32| -> Vec<u32> { (0..n).map(|i| (i * by + 5) % 248_320).collect() };
        let case = |name: &str, prompts: Vec<Vec<u32>>| Case {
            name: name.into(),
            prompt: (prompts.len() == 1).then(|| prompts[0].clone()),
            prompts: if prompts.len() == 1 { vec![] } else { prompts },
            max_tokens: MOST,
            ignore_end: false,
            passcode: None,
            passcode_within: 0,
        };
        let cases = [
            case("one", vec![ids(300, 7919)]),
            case(
                "four",
                vec![ids(2_500, 104_729), ids(40, 31), ids(300, 5), ids(90, 77)],
            ),
        ];
        Fixture::for_sessions(4)?.with_kv(&FP8, 4, 2_600, 3_200, |model| {
            let mut mtp = mtp(model, 2_600, 4, &FP8)?;
            let (mut cells, mut kinds) = (Vec::new(), Vec::new());
            let mut answers = 0;
            measure(
                model,
                &mut mtp,
                &cases,
                &plan(&[0, 1, 3]),
                &[],
                &mut |_, _, _, _, _, tokens| {
                    answers += 1;
                    Ok(json!(tokens.len()))
                },
                &mut |kind, line| {
                    println!("{kind} {line}");
                    kinds.push(kind.to_owned());
                    if kind == "CELL" {
                        cells.push(line);
                    }
                    Ok(())
                },
            )?;
            // One session in both cases, two and four in the second, and nobody has five prompts.
            let count = |kind: &str| kinds.iter().filter(|k| *k == kind).count();
            assert_eq!((count("RUN"), count("CELL")), (4 * 3 * 3, 4 * 3 * 2));
            assert_eq!((count("SKIP"), count("FREE")), (1, 1));
            assert_eq!(answers, 9 * (1 + 1 + 2 + 4));
            for cell in &cells {
                let n = |key: &str| {
                    cell[key]
                        .as_u64()
                        .unwrap_or_else(|| panic!("{key}: {cell}"))
                };
                let (k, runs) = (n("sessions"), n("runs"));
                assert_eq!(n("tokens"), k * runs * (MOST as u64 - 1));
                let right: u64 = cell["right"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap())
                    .sum();
                assert_eq!(n("rounds") + right, n("tokens"), "{cell}");
                let all = cell["round_ms_mean"]["all"].as_f64().unwrap();
                let parts: f64 = PARTS[..5]
                    .iter()
                    .map(|part| cell["round_ms_mean"][part].as_f64().unwrap())
                    .sum();
                assert!((all - parts).abs() < 1e-6 && all > 0., "{cell}");
                if n("depth") > 0 {
                    assert_eq!(n("same_as_depth_0"), k * runs, "{cell}");
                }
            }
            let prompt = &cases[0].prompts(1).unwrap()[0].to_vec();
            let greedy = Sampling::GREEDY;
            let run = answer(model, &mut mtp, &[prompt], 9, &[], 0, &greedy, 0)?;
            let want = &run.answers[0];
            let mut got = want.clone();
            assert!(difference(model, prompt, want, &got)?.is_none());
            got[5] += 1;
            let what = difference(model, prompt, want, &got)?.expect("a difference");
            println!("DIFFERENCE {what}");
            assert_eq!(
                (&what["at"], &what["best"][0]),
                (&json!(5), &json!(want[5]))
            );
            assert!(what["gap"].as_f64().unwrap() >= 0.);
            Ok(())
        })
    }
}
