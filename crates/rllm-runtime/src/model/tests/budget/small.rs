//! Limits of the reasoning of a few tokens, a `<think>` in the middle of an answer, and requests of
//! every kind side by side.
use super::*;
use crate::engine::Event;
use rllm_text::mask::TokenMask;
use std::sync::Arc;

const END: u32 = 200_002;
const MARKS: (u32, u32) = (START, END);

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Plain,
    Limit(usize),
    Extras,
    Mask,
    /// All of it: a mask, penalties, scores and a limit.
    All(usize),
}
impl Kind {
    fn most(self) -> Option<usize> {
        match self {
            Kind::Limit(most) | Kind::All(most) => Some(most),
            _ => None,
        }
    }
}

struct Asked {
    prompt: Vec<u32>,
    kind: Kind,
    seed: u64,
    marks: (u32, u32),
}

struct Mixed {
    limit: Option<ThinkingLimit>,
    penalties: Option<Rc<RefCell<Penalties>>>,
    scores: Option<Wanted>,
    mask: Option<Arc<TokenMask>>,
}
impl Mixed {
    fn new(asked: &Asked) -> Option<Self> {
        let Asked { prompt, kind, .. } = asked;
        if *kind == Kind::Plain {
            return None;
        }
        let penalty = Penalty {
            presence: 0.7,
            frequency: 0.4,
            repetition: 1.2,
        };
        let extras = matches!(kind, Kind::Extras | Kind::All(_));
        let masked = matches!(kind, Kind::Mask | Kind::All(_));
        let limit = |most| ThinkingLimit::new(most, asked.marks, prompt);
        Some(Self {
            limit: kind.most().map(limit),
            penalties: extras.then(|| {
                let penalties = Penalties::new(penalty, prompt, VOCAB);
                Rc::new(RefCell::new(penalties))
            }),
            scores: extras.then(|| Wanted {
                top: 5,
                ..Wanted::default()
            }),
            mask: masked.then(|| {
                let mut mask = TokenMask::none(VOCAB);
                let some = (0..VOCAB as u32).filter(|id| id % 3 != 0);
                some.for_each(|id| mask.allow(id));
                Arc::new(mask)
            }),
        })
    }
}
impl Guide for Mixed {
    fn steer(&mut self, _: &mut usize) -> Result<Steer> {
        Ok(Steer {
            allowed: self.mask.clone(),
            penalties: self.penalties.clone(),
            force: self.limit.as_ref().and_then(ThinkingLimit::forced),
            scores: self.scores.clone(),
            ..Steer::default()
        })
    }
    fn room(&self) -> usize {
        match &self.limit {
            Some(limit) if self.keeps_drafts() => limit.room(),
            _ => 1,
        }
    }
    fn keeps_drafts(&self) -> bool {
        self.mask.is_none() && self.penalties.is_none() && self.scores.is_none()
    }
    fn cut(&self) -> Option<u32> {
        self.limit.as_ref().map(ThinkingLimit::cut)
    }
    fn drawn(&mut self, id: u32) -> Result<()> {
        if let Some(limit) = &mut self.limit {
            limit.drawn(id);
        }
        if let Some(penalties) = &self.penalties {
            penalties.borrow_mut().drawn(id);
        }
        Ok(())
    }
}

type Got = (Slices, Vec<Scores>);

/// `cancel`: the request to drop after so many steps.
fn mixed(
    model: &mut Model<'_>,
    asks: &[Asked],
    count: usize,
    drafts: bool,
    sampling: &Sampling,
    cancel: Option<(usize, usize)>,
) -> Vec<Got> {
    let mut engine = Engine::new(&mut *model, asks.len());
    let (mut logs, mut ids) = (Vec::new(), Vec::new());
    for ask in asks {
        let log: Rc<RefCell<Slices>> = Rc::default();
        let to = log.clone();
        let guide = Mixed::new(ask);
        let job = Job {
            prompt: ask.prompt.clone(),
            shared: None,
            max_tokens: count,
            end: Vec::new(),
            sampling: sampling.clone(),
            seed: ask.seed,
            on_token: Box::new(move |slice| {
                to.borrow_mut().push(slice.to_vec());
                let (used, finish) = (slice.len(), None);
                Ok(Taken { used, finish })
            }),
        };
        let flags = RequestFlags {
            no_drafts: !drafts || guide.as_ref().is_some_and(|g| !g.keeps_drafts()),
            ..RequestFlags::default()
        };
        let scores = guide.as_ref().and_then(|g| g.scores.clone());
        let guide = guide.map(|g| Box::new(g) as Box<dyn Guide>);
        ids.push(engine.submit_guided(job, flags, guide).expect("room"));
        logs.push((log, scores));
    }
    let mut steps = 0;
    while !engine.idle() {
        if let Some((which, at)) = cancel
            && at == steps
        {
            assert!(engine.cancel(ids[which]));
        }
        for event in engine.step() {
            if let Event::Failed { id, error } = event {
                panic!("{id}: {error}");
            }
        }
        steps += 1;
    }
    drop(engine);
    logs.into_iter()
        .map(|(log, scores)| {
            let scores = scores.map(|w| w.to.take().into()).unwrap_or_default();
            (log.take(), scores)
        })
        .collect()
}

fn alone(model: &mut Model<'_>, ask: &Asked, count: usize, sampling: &Sampling) -> Got {
    let ask = std::slice::from_ref(ask);
    mixed(model, ask, count, false, sampling, None).remove(0)
}

/// Requests of every kind side by side, with drafts where they may have them, are as each alone
/// without drafts; also when one of them is dropped in the middle.
#[test]
#[ignore = "requires CUDA with 9 GB free, and NVRTC"]
fn gpu_requests_of_every_kind_side_by_side_are_as_alone() -> Result<()> {
    const COUNT: usize = 40;
    let fixture = Fixture::for_sessions(4)?;
    fixture.with_kv(&FP8, 4, 500, 4 * 500, |model| {
        attach(model, 500, 4, &FP8)?;
        model.recall_drafts(true);
        model.set_read_share(1.);
        for sampling in [&Sampling::GREEDY, &WARM] {
            for (round, kinds) in [
                [Kind::Extras, Kind::Limit(17), Kind::Plain, Kind::Mask],
                [Kind::Limit(0), Kind::All(9), Kind::Limit(1), Kind::Plain],
                [Kind::All(0), Kind::Extras, Kind::Limit(2), Kind::Limit(3)],
                [
                    Kind::Plain,
                    Kind::Limit(16),
                    Kind::Limit(18),
                    Kind::Limit(19),
                ],
            ]
            .into_iter()
            .enumerate()
            {
                let ask = |(i, kind): (usize, Kind)| {
                    let mut prompt = tokens(700 + 10 * round as u64 + i as u64, 90 + 70 * i);
                    prompt.push(START);
                    Asked {
                        prompt,
                        kind,
                        seed: 40 + i as u64,
                        marks: MARKS,
                    }
                };
                let asks: Vec<Asked> = kinds.into_iter().enumerate().map(ask).collect();
                let mut wanted = Vec::new();
                for (ask, kind) in asks.iter().zip(kinds) {
                    let (slices, scores) = alone(model, ask, COUNT, sampling);
                    let answer = whole(&slices);
                    assert_eq!(answer.len(), COUNT);
                    if let Some(most) = kind.most() {
                        assert_eq!(answer[most], END, "{kind:?}");
                    }
                    if matches!(kind, Kind::Extras | Kind::All(_)) {
                        assert!(scores.iter().map(|s| s.id).eq(answer.iter().copied()));
                    }
                    wanted.push((answer, scores));
                }
                let beside = mixed(model, &asks, COUNT, true, sampling, None);
                for ((got, want), kind) in beside.iter().zip(&wanted).zip(kinds) {
                    assert_eq!(whole(&got.0), want.0, "{round} {kind:?}");
                    assert_eq!(got.1, want.1, "{round} {kind:?}: the scores");
                }
                for (which, at) in [(0, 6), (1, 11), (2, 14), (3, 9)] {
                    let some = mixed(model, &asks, COUNT, true, sampling, Some((which, at)));
                    for (i, (got, want)) in some.iter().zip(&wanted).enumerate() {
                        let got = whole(&got.0);
                        let len = if i == which { got.len() } else { COUNT };
                        assert_eq!(got, want.0[..len], "{round} {i} beside dropped {which}");
                    }
                }
            }
        }
        Ok(())
    })
}

/// Limits of 0 to 3 where the prompt comes back from what is kept.
#[test]
#[ignore = "requires CUDA with 9 GB free, and NVRTC"]
fn gpu_small_limits_hold_after_a_kept_prompt() -> Result<()> {
    let fixture = Fixture::for_sessions(1)?;
    fixture.with_kv(&FP8, 1, 4_600, 4_600, |model| {
        attach(model, 4_600, 1, &FP8)?;
        model.recall_drafts(true);
        for len in [300, 2_047, 2_048, 4_200] {
            let mut prompt = tokens(800, len);
            prompt.push(START);
            let kinds = [0, 1, 2, 3].map(Kind::Limit).into_iter();
            for kind in kinds.chain([Kind::All(0), Kind::Extras]) {
                let ask = Asked {
                    prompt: prompt.clone(),
                    kind,
                    seed: 9,
                    marks: MARKS,
                };
                let want = alone(model, &ask, 24, &WARM);
                model.keep_prefixes(None)?;
                for again in 0..2 {
                    let ask = std::slice::from_ref(&ask);
                    let got = mixed(model, ask, 24, true, &WARM, None).remove(0);
                    assert_eq!(whole(&got.0), whole(&want.0), "{len} {kind:?} {again}");
                    assert_eq!(got.1, want.1, "{len} {kind:?} {again}");
                }
                let hits = model.prefix_stats().expect("kept").hit_tokens;
                let block = 2_048;
                assert_eq!(hits, (len / block * block) as u64, "{len} {kind:?}");
                model.keep_prefixes(Some(0))?;
            }
        }
        Ok(())
    })
}

/// Once the reasoning is over, an answer takes the steps that it takes without a limit.
#[test]
#[ignore = "requires CUDA with 9 GB free, and NVRTC"]
fn gpu_a_small_limit_costs_no_step_after_the_reasoning() -> Result<()> {
    const COUNT: usize = 300;
    let fixture = Fixture::for_sessions(1)?;
    fixture.with_kv(&FP8, 1, 4_096, 4_096, |model| {
        attach(model, 4_096, 1, &FP8)?;
        model.recall_drafts(true);
        let mut prompt = tokens(810, 300);
        // Closed in the prompt, as with thinking switched off.
        prompt.extend([START, END]);
        let mut free: Option<(Vec<u32>, usize)> = None;
        for kind in [None, Some(0), Some(1), Some(2), Some(3), Some(1024)] {
            let ask = [Asked {
                prompt: prompt.clone(),
                kind: kind.map_or(Kind::Plain, Kind::Limit),
                seed: 9,
                marks: MARKS,
            }];
            // Once to know the drafts.
            let known = mixed(model, &ask, COUNT, true, &WARM, None).remove(0);
            let begun = Instant::now();
            let got = mixed(model, &ask, COUNT, true, &WARM, None).remove(0);
            let ms = begun.elapsed().as_secs_f64() * 1e3;
            let (answer, steps) = (whole(&got.0), got.0.len());
            println!("SMALL limit {kind:?}: {steps} steps, {ms:.0} ms for {COUNT} tokens");
            assert_eq!(answer, whole(&known.0));
            let (wanted, fewest) = free.get_or_insert((answer.clone(), steps));
            assert_eq!(answer, *wanted, "a limit that never comes changes nothing");
            // How deep a round is, the governor says by the clock: not the same every time.
            assert!(steps <= *fewest * 5 / 4, "{kind:?}: {steps}, not {fewest}");
        }
        Ok(())
    })
}

/// A `<think>` that the model draws itself, drafted or not, in answers side by side: the tokens are
/// those of plain steps, the limit counts from there, and one without a limit is as ever.
#[test]
#[ignore = "requires CUDA with 9 GB free, and NVRTC"]
fn gpu_a_later_think_is_heeded_beside_answers_without_a_limit() -> Result<()> {
    const COUNT: usize = 48;
    let fixture = Fixture::for_sessions(4)?;
    fixture.with_kv(&FP8, 4, 500, 4 * 500, |model| {
        attach(model, 500, 4, &FP8)?;
        model.recall_drafts(true);
        model.set_read_share(1.);
        for sampling in [&Sampling::GREEDY, &WARM] {
            let ask = |i: usize, kind: Kind, start: u32| Asked {
                prompt: tokens(840 + i as u64, 100 + 60 * i),
                kind,
                seed: 60 + i as u64,
                marks: (start, END),
            };
            let free: Vec<Vec<u32>> = (0..4)
                .map(|i| whole(&alone(model, &ask(i, Kind::Plain, START), COUNT, sampling).0))
                .collect();
            for from in [12, 13, 14, 15] {
                for most in [0, 1, 2, 3] {
                    // A token that is new there and does not come again soon stands for `<think>`.
                    let places: Vec<usize> = (0..3)
                        .map(|i| {
                            let (prompt, answer) = (tokens(840 + i as u64, 100 + 60 * i), &free[i]);
                            let new = |&k: &usize| {
                                let id = answer[k];
                                !prompt.contains(&id)
                                    && !answer[..k].contains(&id)
                                    && !answer[k + 1..k + 5].contains(&id)
                            };
                            (from + i..COUNT - 8).find(new).expect("a new token")
                        })
                        .collect();
                    let asks: Vec<Asked> = (0..4)
                        .map(|i| match places.get(i) {
                            Some(&k) => ask(i, Kind::Limit(most), free[i][k]),
                            None => ask(i, Kind::Plain, START),
                        })
                        .collect();
                    let plain = mixed(model, &asks, COUNT, false, sampling, None);
                    let before = model.draft_stats().expect("attached");
                    // The second time all drafts are right, the `<think>` too.
                    for again in 0..2 {
                        let drafted = mixed(model, &asks, COUNT, true, sampling, None);
                        for (i, (got, want)) in drafted.iter().zip(&plain).enumerate() {
                            let answer = whole(&got.0);
                            let what = format!("{i}: {from} {most} {again}");
                            assert_eq!(answer, whole(&want.0), "{what}");
                            let Some(&k) = places.get(i) else {
                                assert_eq!(answer, free[i], "{what}");
                                continue;
                            };
                            let forced = k + 1 + most;
                            assert_eq!(answer[..forced], free[i][..forced], "{what}");
                            assert_eq!(answer[forced], END, "{what}");
                            let mark = free[i][k];
                            let inner = got.0.iter().flat_map(|s| &s[..s.len() - 1]);
                            assert!(!inner.into_iter().any(|&id| id == mark), "{what}");
                        }
                    }
                    let after = model.draft_stats().expect("attached");
                    assert_eq!(after.faults, before.faults, "{:?}", after.last_fault);
                    assert!(after.accepted - before.accepted > 40);
                }
            }
        }
        Ok(())
    })
}

/// How deep the rounds of an answer are, and how many of the drafts of each are right.
type Pace<'p> = &'p dyn Fn(usize) -> (usize, usize);

/// An answer of `count` tokens round by round, with a limit of `most` tokens after a `<think>`, or
/// without one. What it left, and the size of each round with the drafts that were wanted of it.
fn paced(
    model: &mut Model<'_>,
    prompt: &[u32],
    known: &[u32],
    limit: Option<(usize, (u32, u32))>,
    count: usize,
    pace: Pace<'_>,
) -> Result<(Left, Vec<(usize, usize)>)> {
    let mut random = Random::new(3);
    let mut session = model.session(prompt.len() + count + 1)?;
    let mut limit = limit.map(|(most, marks)| ThinkingLimit::new(most, marks, prompt));
    let cut: Vec<u32> = limit.iter().map(ThinkingLimit::cut).collect();
    let steer = |limit: &Option<ThinkingLimit>| Steer {
        force: limit.as_ref().and_then(ThinkingLimit::forced),
        ..Steer::default()
    };
    session.set_steer(steer(&limit));
    let first = model.prefill_and_draw(prompt, &mut session, &WARM, &mut random)?;
    limit.iter_mut().for_each(|limit| limit.drawn(first));
    let (mut answer, mut rounds) = (vec![first], Vec::new());
    while answer.len() < count {
        session.set_steer(steer(&limit));
        let room = limit.as_ref().map_or(usize::MAX, ThinkingLimit::room);
        let room = room.min(count - answer.len());
        let (deep, right) = pace(rounds.len());
        let deep = deep.min(room - 1);
        let mut ahead = known.get(answer.len()..).unwrap_or_default().to_vec();
        let right = match ahead.len() >= MTP_DEPTH {
            true => right.min(deep),
            false => 0,
        };
        ahead.resize(ahead.len().max(MTP_DEPTH), 0);
        put_right_ones(model, vec![(ahead, right)]);
        let drawn = {
            let mut turn = feed(&mut session, &mut random, &answer, deep);
            turn.most = room;
            turn.end = &cut;
            model.step_drafting(&mut [turn]).remove(0)?
        };
        model.mtp.as_mut().expect("attached").swap = None;
        assert!(drawn.fault.is_none(), "{:?}", drawn.fault);
        assert!(drawn.tokens.len() <= room);
        let inner = &drawn.tokens[..drawn.tokens.len() - 1];
        assert!(!inner.iter().any(|id| cut.contains(id)));
        for &id in &drawn.tokens {
            limit.iter_mut().for_each(|limit| limit.drawn(id));
        }
        rounds.push((deep, drawn.tokens.len()));
        answer.extend(drawn.tokens);
    }
    let state = model.digest(&session)?;
    let layer = caught_up(model, &mut session)?;
    model.close(session);
    let left = Left {
        answer,
        random: format!("{random:?}"),
        state,
        guesses: Vec::new(),
        layer,
    };
    Ok((left, rounds))
}

/// Depths and right drafts that change from round to round, another way for each `shift`.
fn uneven(shift: usize) -> impl Fn(usize) -> (usize, usize) {
    move |i| {
        let deep = [3, 2, 3, 1, 3][(i + shift) % 5];
        (deep, [0, 1, 2, 3, 1, 0, 2][(i * 3 + shift) % 7].min(deep))
    }
}

/// With drafts that are wrong at any place, right before the limit too, the model and the layer are
/// where plain steps leave them.
#[test]
#[ignore = "requires CUDA with 9 GB free, and NVRTC"]
fn gpu_wrong_drafts_before_the_limit_leave_no_trace() -> Result<()> {
    const COUNT: usize = 32;
    let fixture = Fixture::for_sessions(2)?;
    fixture.with_kv(&FP8, 2, 2_500, 5_000, |model| {
        attach(model, 2_500, 2, &FP8)?;
        let mut prompt = tokens(820, 200);
        prompt.push(START);
        for most in [0, 1, 2, 9, 10, 11, 12] {
            let limit = Some((most, MARKS));
            let (plain, _) = paced(model, &prompt, &[], limit, COUNT, &|_| (0, 0))?;
            assert_eq!(plain.answer[most], END);
            for shift in 0..12 {
                let known = &plain.answer;
                let (got, _) = paced(model, &prompt, known, limit, COUNT, &uneven(shift))?;
                assert_eq!(got, plain, "{most} {shift}");
            }
        }
        Ok(())
    })
}

/// The same around a `<think>` in the middle of an answer, at every place of a window, where the
/// drafts end before it and the answer goes on after it. And with nothing to count, as many rounds
/// as without a limit.
#[test]
#[ignore = "requires CUDA with 9 GB free, and NVRTC"]
fn gpu_rounds_around_a_later_think_leave_what_plain_steps_do() -> Result<()> {
    const COUNT: usize = 32;
    let fixture = Fixture::for_sessions(2)?;
    fixture.with_kv(&FP8, 2, 2_500, 5_000, |model| {
        attach(model, 2_500, 2, &FP8)?;
        for len in [200, 2_100] {
            let prompt = tokens(830, len);
            let (free, _) = paced(model, &prompt, &[], None, COUNT, &|_| (0, 0))?;
            let full: Pace<'_> = &|_| (3, 3);
            let (_, wanted) = paced(model, &prompt, &free.answer, None, COUNT, full)?;
            let new = |&k: &usize| {
                let id = free.answer[k];
                let near = &free.answer[k + 1..k + 5];
                !prompt.contains(&id) && !free.answer[..k].contains(&id) && !near.contains(&id)
            };
            let places: Vec<usize> = (8..COUNT - 6).filter(new).take(5).collect();
            assert_eq!(places.len(), 5);
            // How many tokens the rounds gave that ended with the `<think>`.
            let mut sizes = BTreeSet::new();
            for most in [0, 1, 2, 3] {
                // One that never comes.
                let limit = Some((most, MARKS));
                let (got, rounds) = paced(model, &prompt, &free.answer, limit, COUNT, full)?;
                assert_eq!((&got, &rounds), (&free, &wanted), "{len} {most}");
                for &k in &places {
                    let limit = Some((most, (free.answer[k], END)));
                    let (plain, _) = paced(model, &prompt, &[], limit, COUNT, &|_| (0, 0))?;
                    assert_eq!(plain.answer[..=k + most], free.answer[..=k + most]);
                    assert_eq!(plain.answer[k + 1 + most], END);
                    let known = &plain.answer;
                    let mut check = |pace: Pace<'_>, what: usize| -> Result<()> {
                        let (got, rounds) = paced(model, &prompt, known, limit, COUNT, pace)?;
                        assert_eq!(got, plain, "{len} {most} {k} {what}");
                        let mut at = 1;
                        for (_, size) in rounds {
                            at += size;
                            sizes.extend((at == k + 1).then_some(size));
                        }
                        Ok(())
                    };
                    check(full, 0)?;
                    for shift in 0..5 {
                        check(&uneven(shift), shift + 1)?;
                    }
                }
            }
            println!("THINK prompt={len}: rounds of {sizes:?} tokens ended with it");
            assert_eq!(sizes, (1..=MTP_DEPTH + 1).collect(), "a place is missing");
        }
        Ok(())
    })
}
