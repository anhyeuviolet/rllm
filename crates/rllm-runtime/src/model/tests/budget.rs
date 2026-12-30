//! A limit of the reasoning in answers that keep their drafts: the tokens before the limit are
//! those of the same request without one, bit for bit, wherever in a window the limit falls, and
//! after the forced token the model and the MTP layer are where plain steps with the same tokens
//! leave them. Then the scores and penalties that go without drafts.
use super::{
    drafting::{attach, caught_up, feed, put_right_ones, tokens},
    *,
};
use crate::{
    engine::{Engine, Job, RequestFlags, Taken},
    model::mtp::MTP_DEPTH,
    steer::{Guide, Steer, ThinkingLimit, Wanted},
};
use rllm_text::scores::{Penalties, Penalty, Scores};
use std::{cell::RefCell, collections::BTreeSet, rc::Rc, time::Instant};

mod small;

const WARM: Sampling = Sampling {
    temperature: 1.0,
    min_p: 0.05,
    top_k: 20,
    top_p: 0.95,
};
/// Stands for `<think>`: the last token of every prompt, and none of an answer.
const START: u32 = 200_001;

struct Limited(ThinkingLimit);
impl Guide for Limited {
    fn steer(&mut self, _: &mut usize) -> Result<Steer> {
        Ok(Steer {
            force: self.0.forced(),
            ..Steer::default()
        })
    }
    fn room(&self) -> usize {
        self.0.room()
    }
    fn keeps_drafts(&self) -> bool {
        true
    }
    fn cut(&self) -> Option<u32> {
        Some(self.0.cut())
    }
    fn works(&self) -> bool {
        false
    }
    fn drawn(&mut self, id: u32) -> Result<()> {
        self.0.drawn(id);
        Ok(())
    }
}

/// One request: `limit` is the most tokens of the reasoning and what stands for `</think>`.
#[derive(Clone)]
struct Ask {
    prompt: Vec<u32>,
    max_tokens: usize,
    limit: Option<(usize, u32)>,
}

/// An answer, by the steps that gave it.
type Slices = Vec<Vec<u32>>;

/// The answers to `asks` side by side.
fn answers(model: &mut Model<'_>, asks: &[Ask], drafts: bool, sampling: &Sampling) -> Vec<Slices> {
    let mut engine = Engine::new(&mut *model, asks.len());
    let mut logs = Vec::new();
    for (i, ask) in asks.iter().enumerate() {
        let log: Rc<RefCell<Slices>> = Rc::default();
        let to = log.clone();
        let job = Job {
            prompt: ask.prompt.clone(),
            shared: None,
            max_tokens: ask.max_tokens,
            end: Vec::new(),
            sampling: sampling.clone(),
            seed: 7 + i as u64,
            on_token: Box::new(move |slice| {
                to.borrow_mut().push(slice.to_vec());
                let (used, finish) = (slice.len(), None);
                Ok(Taken { used, finish })
            }),
        };
        let flags = RequestFlags {
            no_drafts: !drafts,
            ..RequestFlags::default()
        };
        let guide = ask.limit.map(|(most, end)| {
            let limit = ThinkingLimit::new(most, (START, end), &ask.prompt);
            Box::new(Limited(limit)) as Box<dyn Guide>
        });
        engine.submit_guided(job, flags, guide).expect("room");
        logs.push(log);
    }
    while !engine.idle() {
        engine.step();
    }
    drop(engine);
    logs.into_iter().map(|log| log.take()).collect()
}

fn whole(slices: &Slices) -> Vec<u32> {
    slices.concat()
}

/// Of the step that ended right at `at` tokens: how many tokens it gave.
fn step_up_to(slices: &Slices, at: usize) -> Option<usize> {
    let mut seen = 0;
    let found = slices.iter().find(|slice| {
        seen += slice.len();
        seen == at
    });
    found.map(Vec::len)
}

#[test]
#[ignore = "requires CUDA with 9 GB free, and NVRTC"]
fn gpu_a_limit_of_the_reasoning_keeps_the_drafts_and_the_tokens_before_it() -> Result<()> {
    const LONG: usize = 64;
    /// Stands for a `</think>` that the model does not draw itself.
    const END: u32 = 200_002;
    let fixture = Fixture::for_sessions(4)?;
    fixture.with_kv(&FP8, 4, 500, 4 * 500, |model| {
        attach(model, 500, 4, &FP8)?;
        // Drafts are what earlier answers drew after the same tokens, where that is known.
        model.recall_drafts(true);
        model.set_read_share(1.);
        for sampling in [&Sampling::GREEDY, &WARM] {
            let warm = sampling.temperature > 0.;
            let asks: Vec<Ask> = (0..4)
                .map(|i| {
                    let mut prompt = tokens(310 + i, 100 + 60 * i as usize);
                    prompt.push(START);
                    Ask {
                        prompt,
                        max_tokens: LONG,
                        limit: None,
                    }
                })
                .collect();
            let free: Vec<Vec<u32>> = answers(model, &asks, false, sampling)
                .iter()
                .map(whole)
                .collect();
            assert!(
                free.iter()
                    .all(|a| !a.contains(&START) && !a.contains(&END))
            );
            let mut sizes = BTreeSet::new();
            let mut check = |what: &str, limited: &[Ask], wanted: &dyn Fn(usize, &[u32])| {
                let plain = answers(model, limited, false, sampling);
                let before = model.draft_stats().expect("attached");
                let drafted = answers(model, limited, true, sampling);
                let after = model.draft_stats().expect("attached");
                assert_eq!(after.faults, before.faults, "{:?}", after.last_fault);
                for (i, (plain, drafted)) in plain.iter().zip(&drafted).enumerate() {
                    let answer = whole(drafted);
                    assert_eq!(answer, whole(plain), "{what} {i}, warm {warm}");
                    wanted(i, &answer);
                    if let Some((most, _)) = limited[i].limit {
                        sizes.extend(step_up_to(drafted, most));
                    }
                }
                let accepted = after.accepted - before.accepted;
                println!("LIMIT {what}, warm {warm}: {accepted} right drafts");
                assert!(accepted > 20, "{what}: the drafts were not taken");
            };

            // The limit at every place of a group of drafts, in three sessions beside one without.
            for from in [20, 23, 26, 29] {
                let mut limited = asks.clone();
                for (i, ask) in limited.iter_mut().take(3).enumerate() {
                    ask.limit = Some((from + i, END));
                }
                check("forced", &limited, &|i, answer| {
                    assert_eq!(answer.len(), LONG);
                    match i {
                        3 => assert_eq!(answer, free[3]),
                        _ => {
                            let most = from + i;
                            assert_eq!(answer[..most], free[i][..most], "before the limit");
                            assert_eq!(answer[most], END);
                            // After the end of the reasoning nothing counts any more.
                            let later = &answer[most + 1..];
                            assert!(!later.contains(&END));
                        }
                    }
                });
            }

            // The model ends the reasoning itself: at the limit less 1, 2 and 3, so in the same
            // window or right before it, and then exactly where it would be forced.
            let own: Vec<(usize, u32)> = free
                .iter()
                .map(|answer| {
                    let new = |k: &usize| !answer[..*k].contains(&answer[*k]);
                    let k = (24..LONG).find(new).unwrap_or(LONG - 1);
                    (k, answer[k])
                })
                .collect();
            assert!(own.iter().all(|&(k, _)| k < LONG - 1), "no token is new");
            for more in [1, 2, 3, 0] {
                let mut limited = asks.clone();
                for (ask, &(k, end)) in limited.iter_mut().zip(&own).take(3) {
                    ask.limit = Some((k + more, end));
                }
                check("its own end", &limited, &|i, answer| {
                    let k = own[i].0;
                    assert_eq!(answer[..=k], free[i][..=k]);
                    // Never forced: the whole answer is as without a limit. Forced where the model
                    // would have drawn the same: only the random numbers after it differ.
                    if more > 0 || i == 3 || !warm {
                        assert_eq!(answer, free[i], "{more}");
                    }
                });
            }

            // `max_tokens` and the limit within one window.
            for less in [0, 1, 2, 3] {
                let mut limited = asks.clone();
                for (i, ask) in limited.iter_mut().take(3).enumerate() {
                    let most = 25 + i;
                    ask.limit = Some((most, END));
                    ask.max_tokens = most + 2 - less;
                }
                check("max_tokens", &limited, &|i, answer| {
                    if i < 3 {
                        let (most, len) = (25 + i, 27 + i - less);
                        assert_eq!(answer.len(), len);
                        assert_eq!(answer[..len.min(most)], free[i][..len.min(most)]);
                        assert_eq!(answer.get(most), (len > most).then_some(&END));
                    }
                });
            }
            println!("LIMIT the steps up to it, warm {warm}, gave {sizes:?} tokens");
            // After the first row of a window that would have been longer, and after a later one.
            // How deep they are is for the governor to say; the next test has them all.
            assert!(sizes.contains(&1) && sizes.len() > 1, "{sizes:?}");
        }
        Ok(())
    })
}

/// The answers of a request with `n` above 1, which are requests with the same prompt and seeds one
/// after the other: only the first reads the prompt, the others all but its last blocks from what
/// is kept, and every answer is as without that.
#[test]
#[ignore = "requires CUDA with 9 GB free, and NVRTC"]
fn gpu_several_answers_of_one_prompt_read_it_once() -> Result<()> {
    let fixture = Fixture::for_sessions(3)?;
    fixture.with_kv(&FP8, 3, 4_600, 3 * 4_600, |model| {
        for len in [4_500, 1_000] {
            let ask = Ask {
                prompt: tokens(360, len),
                max_tokens: 24,
                limit: None,
            };
            let asks = vec![ask; 3];
            let timed = |model: &mut Model<'_>| {
                let begun = Instant::now();
                let all = answers(model, &asks, false, &WARM);
                (all, begun.elapsed().as_secs_f64() * 1e3)
            };
            let (wanted, without) = timed(model);
            let last = wanted.iter().map(whole).collect::<BTreeSet<_>>();
            assert!(last.len() > 1, "the seeds give different answers");
            model.keep_prefixes(None)?;
            let (got, with) = timed(model);
            let stats = model.prefix_stats().expect("kept");
            println!(
                "SEVERAL prompt={len}: hits={} of {} tokens={} ms={with:.0}, without {without:.0}",
                stats.hits, stats.prompts, stats.hit_tokens
            );
            let all = |answers: &[Slices]| answers.iter().map(whole).collect::<Vec<_>>();
            assert_eq!(all(&got), all(&wanted));
            let block = 2_048;
            let kept = (len - 1) / block * block;
            assert_eq!(stats.hit_tokens, 2 * kept as u64);
            model.keep_prefixes(Some(0))?;
        }
        Ok(())
    })
}

/// What a session has after a limit in its rounds.
#[derive(Debug, PartialEq)]
struct Left {
    answer: Vec<u32>,
    random: String,
    /// The digest of the session of the model.
    state: String,
    /// What the layer itself guessed in the round after the forced token.
    guesses: Vec<u32>,
    /// All that the layer has, once it has read every row.
    layer: Vec<(&'static str, String)>,
}

/// How many tokens the step gave that ended at the limit.
type Sizes = BTreeSet<usize>;

/// `count` tokens after `prompt`, forced to `END` at `most`, in rounds as deep as `depth` says and
/// with right drafts from `known`. The round after the forced token always drafts.
fn limited_rounds(
    model: &mut Model<'_>,
    prompt: &[u32],
    known: &[u32],
    (most, end): (usize, u32),
    count: usize,
    depth: &dyn Fn(usize) -> usize,
    sizes: &mut Sizes,
) -> Result<Left> {
    let mut random = Random::new(3);
    let mut session = model.session(prompt.len() + count + 1)?;
    let mut limit = ThinkingLimit::new(most, (START, end), prompt);
    let first = model.prefill_and_draw(prompt, &mut session, &WARM, &mut random)?;
    limit.drawn(first);
    let (mut answer, mut guesses, mut round) = (vec![first], Vec::new(), 0);
    while answer.len() < count {
        let steer = Steer {
            force: limit.forced(),
            ..Steer::default()
        };
        session.set_steer(steer);
        // As the engine and the governor: no deeper than what may still come.
        let room = limit.room().min(count - answer.len());
        let after = answer.len() == most + 1;
        let deep = match after {
            true => MTP_DEPTH,
            false => depth(round),
        };
        let deep = deep.min(room - 1);
        let ahead = known.get(answer.len()..).unwrap_or_default().to_vec();
        let hits = if ahead.len() >= MTP_DEPTH { deep } else { 0 };
        let mut padded = ahead;
        padded.resize(padded.len().max(MTP_DEPTH), 0);
        let log = put_right_ones(model, vec![(padded, hits)]);
        let drawn = {
            let mut turn = feed(&mut session, &mut random, &answer, deep);
            turn.most = room;
            model.step_drafting(&mut [turn]).remove(0)?
        };
        model.mtp.as_mut().expect("attached").swap = None;
        assert!(drawn.fault.is_none(), "{:?}", drawn.fault);
        assert!(drawn.tokens.len() <= room);
        if answer.len() + drawn.tokens.len() == most {
            sizes.insert(drawn.tokens.len());
        }
        if after {
            guesses = log.take().concat();
        }
        drawn.tokens.iter().for_each(|&id| limit.drawn(id));
        answer.extend(drawn.tokens);
        round += 1;
    }
    let state = model.digest(&session)?;
    let layer = caught_up(model, &mut session)?;
    model.close(session);
    Ok(Left {
        answer,
        random: format!("{random:?}"),
        state,
        guesses,
        layer,
    })
}

/// The layer after a forced token, which no draft and no logits foretold: what it has and what it
/// guesses next are those of rounds that drafted nothing before.
#[test]
#[ignore = "requires CUDA with 9 GB free, and NVRTC"]
fn gpu_after_a_forced_token_the_layer_goes_on_as_after_plain_steps() -> Result<()> {
    const END: u32 = 200_002;
    const COUNT: usize = 40;
    let fixture = Fixture::for_sessions(2)?;
    fixture.with_kv(&FP8, 2, 2_500, 5_000, |model| {
        attach(model, 2_500, 2, &FP8)?;
        for len in [150, 2_100] {
            let mut prompt = tokens(330, len);
            prompt.push(START);
            let mut sizes = Sizes::new();
            for most in [12, 13, 14, 15] {
                let limit = (most, END);
                let want =
                    limited_rounds(model, &prompt, &[], limit, COUNT, &|_| 0, &mut Sizes::new())?;
                assert_eq!(want.answer[most], END);
                assert!(!want.guesses.is_empty());
                // Deep from the start, and of mixed depths, so that the limit meets every row.
                let paces: [&dyn Fn(usize) -> usize; 2] = [&|_| 3, &|i| [3, 1, 0, 2][i % 4]];
                for pace in paces {
                    let got = limited_rounds(
                        model,
                        &prompt,
                        &want.answer,
                        limit,
                        COUNT,
                        pace,
                        &mut sizes,
                    )?;
                    assert_eq!(got, want, "{len} {most}");
                }
            }
            assert_eq!(
                sizes,
                (1..=MTP_DEPTH + 1).collect(),
                "a place in a window is missing"
            );
            println!(
                "FORCED prompt={len}: the layer as after plain steps, {sizes:?} tokens up to it"
            );
        }
        Ok(())
    })
}

/// Scores and penalties, as the server asks for them.
struct Extras {
    penalties: Option<Rc<RefCell<Penalties>>>,
    scores: Option<Wanted>,
}
impl Guide for Extras {
    fn steer(&mut self, _: &mut usize) -> Result<Steer> {
        Ok(Steer {
            penalties: self.penalties.clone(),
            scores: self.scores.clone(),
            ..Steer::default()
        })
    }
    fn drawn(&mut self, id: u32) -> Result<()> {
        if let Some(penalties) = &self.penalties {
            penalties.borrow_mut().drawn(id);
        }
        Ok(())
    }
}

/// One answer without drafts: its tokens, what `scores` got, and the milliseconds of a step.
fn with_extras(
    model: &mut Model<'_>,
    prompt: &[u32],
    sampling: &Sampling,
    count: usize,
    extras: Option<Extras>,
) -> (Vec<u32>, Vec<Scores>, f64) {
    let wanted = extras.as_ref().and_then(|e| e.scores.clone());
    let log: Rc<RefCell<Vec<u32>>> = Rc::default();
    let to = log.clone();
    let mut engine = Engine::new(&mut *model, 1);
    let job = Job {
        prompt: prompt.to_vec(),
        shared: None,
        max_tokens: count,
        end: Vec::new(),
        sampling: sampling.clone(),
        seed: 5,
        on_token: Box::new(move |slice| {
            to.borrow_mut().extend(slice);
            let (used, finish) = (slice.len(), None);
            Ok(Taken { used, finish })
        }),
    };
    let flags = RequestFlags {
        no_drafts: true,
        ..RequestFlags::default()
    };
    let guide = extras.map(|e| Box::new(e) as Box<dyn Guide>);
    engine.submit_guided(job, flags, guide).expect("room");
    let mut times = Vec::new();
    while !engine.idle() {
        let begun = Instant::now();
        engine.step();
        times.push(begun.elapsed().as_secs_f64() * 1e3);
    }
    drop(engine);
    times.sort_by(f64::total_cmp);
    let scores = wanted.map(|w| w.to.take().into()).unwrap_or_default();
    (log.take(), scores, times[times.len() / 2])
}

#[test]
#[ignore = "requires CUDA with 9 GB free, and NVRTC"]
fn gpu_scores_change_no_token_and_penalties_are_those_of_the_host() -> Result<()> {
    const COUNT: usize = 30;
    let fixture = Fixture::for_sessions(1)?;
    fixture.with_kv(&FP8, 1, 4_096, 4_096, |model| {
        for (len, sampling) in [(300, &Sampling::GREEDY), (300, &WARM), (2_100, &WARM)] {
            let prompt = tokens(340, len);
            let (plain, ..) = with_extras(model, &prompt, sampling, COUNT, None);
            let scores = |top| {
                Some(Wanted {
                    top,
                    ..Wanted::default()
                })
            };
            let asked = Extras {
                penalties: None,
                scores: scores(5),
            };
            let (same, got, _) = with_extras(model, &prompt, sampling, COUNT, Some(asked));
            assert_eq!(same, plain, "scores changed the answer");
            assert_eq!(got.iter().map(|s| s.id).collect::<Vec<_>>(), plain);
            for s in &got {
                assert_eq!(s.top.len(), 5);
                assert!(s.logprob <= s.top[0].1 && s.top.windows(2).all(|w| w[0].1 >= w[1].1));
                let known = s.top.iter().find(|t| t.0 == s.id);
                assert!(known.is_none_or(|t| t.1 == s.logprob));
                if sampling.temperature == 0. {
                    assert_eq!((s.top[0].0, s.top[0].1), (s.id, s.logprob));
                }
            }
            // Greedy with penalties: at every place the best of the scores less what they take,
            // which the scores show where only presence and frequency count.
            let penalty = Penalty {
                presence: 1.5,
                frequency: 0.5,
                repetition: 1.,
            };
            let penalties = Penalties::new(penalty, &prompt, VOCAB);
            let asked = Extras {
                penalties: Some(Rc::new(RefCell::new(penalties))),
                scores: scores(20),
            };
            let greedy = &Sampling::GREEDY;
            let (tokens, got, _) = with_extras(model, &prompt, greedy, COUNT, Some(asked));
            for (at, s) in got.iter().enumerate() {
                let taken = |id: u32| {
                    let count = tokens[..at].iter().filter(|&&t| t == id).count() as f32;
                    0.5 * count + if count > 0. { 1.5 } else { 0. }
                };
                let best = |t: &(u32, f32)| t.1 - taken(t.0);
                let most = s.top.iter().map(best).fold(f32::MIN, f32::max);
                assert_eq!(tokens[at], s.id);
                assert!((s.logprob - taken(s.id) - most).abs() < 1e-3, "{at}: {s:?}");
            }
        }
        Ok(())
    })
}

#[test]
#[ignore = "measures; requires CUDA with 9 GB free, and NVRTC"]
fn gpu_measure_steps_with_scores_and_penalties() -> Result<()> {
    let prompt = tokens(350, 300);
    let fixture = Fixture::for_sessions(1)?;
    fixture.with_kv(&FP8, 1, 4_096, 4_096, |model| {
        let penalty = Penalty {
            presence: 0.5,
            frequency: 0.1,
            repetition: 1.1,
        };
        let extras = |penalties: bool, top: Option<usize>| Extras {
            penalties: penalties
                .then(|| Rc::new(RefCell::new(Penalties::new(penalty, &prompt, VOCAB)))),
            scores: top.map(|top| Wanted {
                top,
                ..Wanted::default()
            }),
        };
        with_extras(model, &prompt, &WARM, 50, None);
        for (name, asked) in [
            ("plain", None),
            ("logprobs", Some(extras(false, Some(0)))),
            ("logprobs top 20", Some(extras(false, Some(20)))),
            ("penalties", Some(extras(true, None))),
            ("both", Some(extras(true, Some(20)))),
            ("plain again", None),
        ] {
            let (.., ms) = with_extras(model, &prompt, &WARM, 200, asked);
            println!("EXTRAS STEP {name}: {ms:.3} ms");
        }
        Ok(())
    })
}

/// A limit that is never reached: the same rounds, and what the guide costs in one.
#[test]
#[ignore = "measures; requires CUDA with 9 GB free, and NVRTC"]
fn gpu_measure_a_limit_that_is_never_reached() -> Result<()> {
    let mut prompt = tokens(360, 300);
    prompt.push(START);
    let fixture = Fixture::for_sessions(1)?;
    fixture.with_kv(&FP8, 1, 4_096, 4_096, |model| {
        attach(model, 4_096, 1, &FP8)?;
        model.recall_drafts(true);
        let ask = |limit| {
            [Ask {
                prompt: prompt.clone(),
                max_tokens: 400,
                limit,
            }]
        };
        let known = answers(model, &ask(None), true, &WARM);
        for name in ["first", "second", "third"] {
            for limit in [None, Some((100_000, 200_002))] {
                let begun = Instant::now();
                let got = answers(model, &ask(limit), true, &WARM);
                let ms = begun.elapsed().as_secs_f64() * 1e3;
                assert_eq!(whole(&got[0]), whole(&known[0]));
                let steps = got[0].len();
                println!(
                    "UNREACHED {name} limit={}: {ms:.1} ms, {steps} steps",
                    limit.is_some()
                );
            }
        }
        // The guide alone.
        let mut guide = Limited(ThinkingLimit::new(200_000, (START, 200_002), &prompt));
        let begun = Instant::now();
        for id in 0..100_000 {
            let steer = guide.steer(&mut 0)?;
            assert!(steer.is_none() && guide.room() > 1);
            guide.drawn(id % 1000)?;
        }
        let ns = begun.elapsed().as_secs_f64() * 1e9 / 1e5;
        println!("UNREACHED guide_ns={ns:.0} a token");
        Ok(())
    })
}
