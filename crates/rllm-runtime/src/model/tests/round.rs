//! [`Model::round`] against plain steps. The drafts of made-up weights are never right, so a test
//! puts the right tokens in their place.
use super::{
    super::{
        mtp::{DraftHead, MTP_DEPTH, Mtp, MtpSession},
        round::{Drawn, Turn},
        window::Poke,
    },
    draft::{assert_same, follow, prompt, read_prompt},
    window::State,
    *,
};
use cudarc::driver::CudaSlice;
use std::{cell::RefCell, rc::Rc};

const W: usize = 8192;
const SEED: u64 = 7;
const WARM: Sampling = Sampling {
    temperature: 1.0,
    min_p: 0.05,
    top_k: 20,
    top_p: 0.95,
};

/// What plain steps make of a prompt.
struct Plain {
    prompt: Vec<u32>,
    /// The answer, the first token after the prompt included.
    known: Vec<u32>,
    random: String,
    state: State,
    /// The hidden rows of the prompt by chunk, then those of the answer one by one.
    hidden: Vec<Vec<u16>>,
}

/// `steps` plain steps after a prompt. Windows of one token give the hidden rows of the same tokens.
fn plain(
    mtp: &mut Mtp,
    model: &mut Model<'_>,
    sampling: &Sampling,
    len: usize,
    steps: usize,
) -> Result<Plain> {
    let prompt = prompt(len);
    let mut random = Random::new(SEED);
    let mut session = model.session(len + steps)?;
    let first = model.prefill_and_draw(&prompt, &mut session, sampling, &mut random)?;
    let mut known = vec![first];
    for at in 0..steps {
        let feed = Feed {
            session: &mut session,
            tokens: &known[at..=at],
            sampling,
            random: &mut random,
        };
        let drawn = model.step(&mut [feed]).remove(0)?;
        known.extend(drawn);
    }
    let (random, state) = (format!("{random:?}"), State::of(model, &session)?);
    drop(session);

    let mut again = Random::new(SEED);
    let mut session = model.session(len + steps)?;
    let mut drafter = mtp.session(model, len + steps)?;
    mtp.log = Some(Vec::new());
    let both = (&mut session, &mut drafter);
    assert_eq!(
        follow(mtp, model, both, &prompt, sampling, &mut again)?,
        first
    );
    let mut hidden = mtp.log.take().expect("logged");
    for at in 0..steps {
        let feed = Feed {
            session: &mut session,
            tokens: &known[at..=at],
            sampling,
            random: &mut again,
        };
        assert_eq!(model.step_window(&mut [feed]).remove(0)?, [known[at + 1]]);
        let row = model.window_hidden()?.slice(..W);
        hidden.push(model.stream.clone_dtoh(&row)?);
    }
    Ok(Plain {
        prompt,
        known,
        random,
        state,
        hidden,
    })
}

/// A session with the MTP layer behind it.
struct Talk {
    session: Session,
    drafter: MtpSession,
    random: Random,
    answer: Vec<u32>,
}

fn open(
    mtp: &mut Mtp,
    model: &mut Model<'_>,
    sampling: &Sampling,
    prompt: &[u32],
    room: usize,
) -> Result<Talk> {
    open_as(mtp, model, sampling, prompt, prompt.len() + room, SEED)
}

/// As `open`, for `capacity` positions in all and with random numbers of its own.
fn open_as(
    mtp: &mut Mtp,
    model: &mut Model<'_>,
    sampling: &Sampling,
    prompt: &[u32],
    capacity: usize,
    seed: u64,
) -> Result<Talk> {
    let mut random = Random::new(seed);
    let mut session = model.session(capacity)?;
    let mut drafter = mtp.session(model, capacity)?;
    let both = (&mut session, &mut drafter);
    let first = follow(mtp, model, both, prompt, sampling, &mut random)?;
    let answer = vec![first];
    Ok(Talk {
        session,
        drafter,
        random,
        answer,
    })
}

/// The drafts that the model shall see, by turn: so many tokens of the plain answer, then one that
/// is wrong. None leaves those of the MTP layer.
type Right = Rc<RefCell<Vec<Option<(Vec<u32>, usize)>>>>;

fn put_right_ones(mtp: &mut Mtp) -> Right {
    let right = Right::default();
    let from = right.clone();
    mtp.swap = Some(Box::new(move |turn, drafts| {
        if let Some(Some((next, n))) = from.borrow().get(turn) {
            for (i, draft) in drafts.iter_mut().enumerate() {
                let known = next.get(i).copied().unwrap_or(0);
                *draft = if i < *n {
                    known
                } else {
                    (known + 1) % VOCAB as u32
                };
            }
        }
    }));
    right
}

/// One round of all `talks`, each with its depth and the tokens it still takes.
fn round(
    mtp: &mut Mtp,
    model: &mut Model<'_>,
    sampling: &Sampling,
    end: &[u32],
    talks: &mut [(&mut Talk, usize, usize)],
) -> Vec<Result<Drawn>> {
    let mut turns: Vec<_> = talks
        .iter_mut()
        .map(|(talk, depth, most)| Turn {
            session: &mut talk.session,
            drafter: Some(&mut talk.drafter),
            token: *talk.answer.last().expect("a first token"),
            depth: *depth,
            most: *most,
            end,
            sampling,
            random: &mut talk.random,
        })
        .collect();
    let out = model.round(mtp, &mut turns);
    drop(turns);
    for ((talk, ..), drawn) in talks.iter_mut().zip(&out) {
        if let Ok(drawn) = drawn {
            talk.answer.extend(&drawn.tokens);
        }
    }
    out
}

/// The session is where plain steps left it, and the MTP layer has read what it reads kernel by
/// kernel from the prompt and the final tokens.
fn assert_ended(
    mtp: &mut Mtp,
    model: &mut Model<'_>,
    talk: &mut Talk,
    plain: &Plain,
    what: &str,
) -> Result<()> {
    assert_eq!(talk.answer, plain.known, "{what}: tokens");
    assert_eq!(format!("{:?}", talk.random), plain.random, "{what}: random");
    State::of(model, &talk.session)?.assert_is(&plain.state, what);
    assert_eq!(talk.drafter.settled(), talk.session.len(), "{what}");
    mtp.catch_up(model, &mut [&mut talk.drafter], 0)?;
    let tokens = [&plain.prompt[..], &plain.known].concat();
    let (len, to) = (plain.prompt.len(), talk.drafter.cache.past);
    // The last settled token is followed by one that the session has not read.
    assert_eq!(to, talk.session.len() - 1);
    let mut slow = mtp.session(model, tokens.len())?;
    let chunks = plain.hidden.len() - (plain.known.len() - 1);
    read_prompt(
        mtp,
        model,
        &mut slow,
        &plain.prompt,
        &plain.hidden[..chunks],
    )?;
    let mut last: Vec<u16> = plain.hidden[chunks - 1].clone();
    last.drain(..last.len() - W);
    for at in len - 1..to {
        let row: CudaSlice<u16> = model.stream.clone_htod(&last)?;
        mtp.read_step(model, &mut slow, &tokens[at + 1..at + 2], &row, false)?;
        last.clone_from(&plain.hidden[chunks + at + 1 - len]);
    }
    assert_same(model, &talk.drafter, &slow, what)
}

/// 200 tokens through rounds are those of plain steps with the same seed, and so are the session
/// and what the MTP layer has read: at every depth and at depths that change at random, two
/// sessions together, greedy and drawn.
#[test]
#[ignore = "requires CUDA with 10 GB free and NVRTC"]
fn gpu_rounds_draw_the_tokens_of_plain_steps() -> Result<()> {
    const TOKENS: usize = 200;
    // Across 256 tokens, and across the budget.
    const LENS: [usize; 2] = [150, 1_950];
    let fixture = Fixture::new()?;
    for format in FORMATS {
        let tokens = LENS[0] + LENS[1] + 2 * TOKENS;
        fixture.with_kv(format, 2, LENS[1] + TOKENS, tokens, |model| {
            let mut mtp = testing::mtp(model, LENS[1] + TOKENS + 1, 3, format)?;
            for sampling in [Sampling::GREEDY, WARM] {
                let plains = [
                    plain(&mut mtp, model, &sampling, LENS[0], TOKENS)?,
                    plain(&mut mtp, model, &sampling, LENS[1], TOKENS)?,
                ];
                let mut kinds = plains[0].known.clone();
                kinds.sort_unstable();
                kinds.dedup();
                for depth in [Some(1), Some(2), Some(3), None] {
                    let right = put_right_ones(&mut mtp);
                    let mut choice = Random::new(depth.unwrap_or(9) as u64);
                    let mut below = |n: usize| (choice.unit() * n as f64) as usize;
                    let mut talks = Vec::new();
                    for plain in &plains {
                        let room = TOKENS;
                        talks.push(open(&mut mtp, model, &sampling, &plain.prompt, room)?);
                    }
                    let (mut rounds, mut accepted) = (0, [0; MTP_DEPTH + 1]);
                    loop {
                        let mut turns = Vec::new();
                        right.borrow_mut().clear();
                        for (talk, plain) in talks.iter_mut().zip(&plains) {
                            let done = talk.answer.len();
                            let most = TOKENS + 1 - done;
                            if most == 0 {
                                continue;
                            }
                            // Alone and without drafts at times too.
                            let depth = depth.unwrap_or_else(|| below(MTP_DEPTH + 1));
                            let next = &plain.known[done..plain.known.len().min(done + depth)];
                            let hits = (0..depth).take_while(|_| below(10) < 6).count();
                            right.borrow_mut().push(Some((next.to_vec(), hits)));
                            turns.push((talk, depth, most));
                        }
                        if turns.is_empty() {
                            break;
                        }
                        rounds += 1;
                        let out = round(&mut mtp, model, &sampling, &[], &mut turns);
                        for drawn in out {
                            let drawn = drawn?;
                            assert!(drawn.fault.is_none() && !drawn.ended);
                            assert!(drawn.tokens.len() <= drawn.drafted + 1);
                            accepted[drawn.tokens.len() - 1] += 1;
                        }
                    }
                    let depth = depth.map_or("random".into(), |depth| depth.to_string());
                    let what = format!("{format} t={} depth {depth}", sampling.temperature);
                    for (talk, plain) in talks.iter_mut().zip(&plains) {
                        assert_ended(&mut mtp, model, talk, plain, &what)?;
                    }
                    println!(
                        "ROUNDS {what}: {rounds} rounds, by right drafts {accepted:?}, {} \
                         different tokens",
                        kinds.len()
                    );
                    assert!(accepted.iter().filter(|&&n| n > 0).count() >= 2);
                }
                // The guesses of the layer itself, with each of its heads.
                mtp.swap = None;
                let plain = &plains[0];
                for head in [DraftHead::Fp8, DraftHead::TwoBit, DraftHead::Bf16] {
                    mtp.use_head(model, head)?;
                    let mut talk = open(&mut mtp, model, &sampling, &plain.prompt, TOKENS)?;
                    while talk.answer.len() <= TOKENS {
                        let most = TOKENS + 1 - talk.answer.len();
                        let turns = &mut [(&mut talk, 3, most)];
                        let out = round(&mut mtp, model, &sampling, &[], turns);
                        { out }.remove(0)?;
                    }
                    let what = format!("{format}: drafts of the layer with {head}");
                    assert_ended(&mut mtp, model, &mut talk, plain, &what)?;
                }
            }
            Ok(())
        })?;
    }
    Ok(())
}

/// Near the end of a session windows get smaller, and a full one takes no more.
#[test]
#[ignore = "requires CUDA with 10 GB free and NVRTC"]
fn gpu_rounds_fill_a_session_to_its_end() -> Result<()> {
    const ROOM: usize = 9;
    let s = &WARM;
    Fixture::new()?.with_kv(&FP8, 2, 256, 512, |model| {
        let mut mtp = testing::mtp(model, 256, 3, &FP8)?;
        let full = plain(&mut mtp, model, s, 38, ROOM)?;
        let right = put_right_ones(&mut mtp);
        let mut talk = open(&mut mtp, model, s, &full.prompt, ROOM)?;
        let mut taken = Vec::new();
        while talk.answer.len() <= ROOM {
            let next = full.known[talk.answer.len()..].to_vec();
            *right.borrow_mut() = vec![Some((next, MTP_DEPTH))];
            let drawn = round(&mut mtp, model, s, &[], &mut [(&mut talk, 3, 99)]).remove(0)?;
            taken.push(drawn.tokens.len());
        }
        println!("CAPACITY {ROOM} tokens in rounds of {taken:?}");
        assert_eq!(taken, [4, 4, 1]);
        assert_ended(&mut mtp, model, &mut talk, &full, "a full session")?;
        let e = round(&mut mtp, model, s, &[], &mut [(&mut talk, 3, 99)]).remove(0);
        let e = e.expect_err("no room").to_string();
        assert!(
            e.contains("the session has 0") && !talk.session.broken,
            "{e}"
        );
        Ok(())
    })
}

/// Whether no token before place `at` of an answer is the one there: then an answer that this token
/// ends stops at `at`.
fn is_new(answer: &[u32], at: usize) -> bool {
    !answer[..at].contains(&answer[at])
}

/// The first and the second place of a token that an answer has twice. Not the token after the
/// prompt, with which an answer would end before any round.
fn twice(answer: &[u32]) -> Option<[usize; 2]> {
    let again = |first: usize| {
        let later = answer[first + 1..].iter();
        let next = later.clone().position(|id| *id == answer[first])?;
        Some([first, first + 1 + next])
    };
    let places = (1..answer.len()).filter(|&at| is_new(answer, at));
    places.into_iter().find_map(again)
}

#[test]
fn places_of_end_tokens_are_found_in_any_answer() {
    // As on the RTX PRO 5000: ten tokens, one of them twice.
    let answer = [5, 1, 2, 3, 2, 4, 6, 7, 8, 9];
    let new: Vec<usize> = (0..10).filter(|&at| is_new(&answer, at)).collect();
    assert_eq!(new, [0, 1, 2, 3, 5, 6, 7, 8, 9]);
    assert_eq!(twice(&answer), Some([2, 4]));
    assert_eq!(twice(&[5, 1, 2, 3]), None);
    // The token after the prompt does not count, wherever it comes again.
    assert_eq!(twice(&[5, 1, 5, 5]), None);
    assert_eq!(twice(&[5, 1, 5, 3, 3]), Some([3, 4]));
}

/// An end token stops the answer where plain steps stop it: at its first place, wherever that is
/// among right drafts, and whether or not it comes again. Which tokens a made-up model draws depends
/// on the card, so the answers are searched for.
#[test]
#[ignore = "requires CUDA with 10 GB free and NVRTC"]
fn gpu_rounds_end_where_plain_steps_end() -> Result<()> {
    // Every place of a full window, then the first one of the next.
    const PLACES: std::ops::RangeInclusive<usize> = 1..=MAX_WINDOW + 1;
    /// Prompts to look at, one token longer each.
    const PROMPTS: std::ops::Range<usize> = 38..62;
    const LONG: usize = 60;
    const ROOM: usize = LONG + 4;
    let s = &WARM;
    Fixture::new()?.with_kv(&FP8, 2, 256, 512, |model| {
        let mut mtp = testing::mtp(model, 256, 3, &FP8)?;
        // The length of a prompt, its plain answer, the place where the end token comes first, and
        // where it comes again.
        let mut cases: Vec<(usize, Vec<u32>, usize, Option<usize>)> = Vec::new();
        let mut seen = Vec::new();
        for len in PROMPTS {
            let open = |at: &usize| !cases.iter().any(|(_, _, end, _)| end == at);
            let missing: Vec<usize> = PLACES.filter(open).collect();
            if missing.is_empty() {
                break;
            }
            let known = plain(&mut mtp, model, s, len, *PLACES.end())?.known;
            let found = missing.into_iter().filter(|&at| is_new(&known, at));
            cases.extend(found.map(|at| (len, known.clone(), at, None)));
            seen.push(known);
        }
        for at in PLACES {
            let covered = cases.iter().any(|(_, _, end, _)| *end == at);
            assert!(covered, "no answer has a new token at {at}: {seen:?}");
        }
        seen.clear();
        for len in PROMPTS {
            let known = plain(&mut mtp, model, s, len, LONG)?.known;
            if let Some([first, again]) = twice(&known) {
                cases.push((len, known, first, Some(again)));
                break;
            }
            seen.push(known);
        }
        let repeated = cases.iter().any(|(.., again)| again.is_some());
        assert!(repeated, "no answer has a token twice: {seen:?}");

        for (len, known, at, again) in cases {
            let want = plain(&mut mtp, model, s, len, at)?;
            assert_eq!(want.known, known[..=at], "another plain answer");
            let end = [known[at]];
            // Full windows, then one that ends with the end token.
            let mut sizes = vec![MAX_WINDOW; at / MAX_WINDOW];
            sizes.extend((at % MAX_WINDOW > 0).then_some(at % MAX_WINDOW));
            // The drafts after the end token are those of the plain answer, or it again.
            for repeat in [false, true] {
                let mut drafts = known.clone();
                if repeat {
                    drafts[at..].fill(end[0]);
                }
                drafts.resize(drafts.len() + MTP_DEPTH, end[0]);
                let right = put_right_ones(&mut mtp);
                let mut talk = open(&mut mtp, model, s, &want.prompt, ROOM)?;
                let mut taken = Vec::new();
                loop {
                    let next = drafts[talk.answer.len()..].to_vec();
                    *right.borrow_mut() = vec![Some((next, MTP_DEPTH))];
                    let turn = &mut [(&mut talk, MTP_DEPTH, 99)];
                    let drawn = round(&mut mtp, model, s, &end, turn).remove(0)?;
                    assert_eq!(drawn.drafted + 1, drawn.tokens.len(), "a wrong draft");
                    taken.push(drawn.tokens.len());
                    if drawn.ended {
                        break;
                    }
                    assert!(talk.answer.len() <= at, "went past the end token at {at}");
                }
                println!(
                    "END at {at}, again at {again:?}, drafted again {repeat}: prompt of {len}, \
                     rounds of {taken:?}"
                );
                assert_eq!(taken, sizes);
                // The session has another capacity, which no state shows.
                assert_ended(&mut mtp, model, &mut talk, &want, "an end token")?;
            }
        }
        Ok(())
    })
}

/// An error is the business of the turn it belongs to, and a drafter that fails costs only speed.
#[test]
#[ignore = "requires CUDA with 10 GB free and NVRTC"]
fn gpu_round_errors_stay_with_their_session() -> Result<()> {
    const LEN: usize = 38;
    const STEPS: usize = 8;
    let s = &WARM;
    let held = |model: &mut Model<'_>, poke| {
        let accel = model.accel.as_mut().expect("resident");
        accel.window.as_mut().expect("a window ran").poke = poke;
    };
    Fixture::new()?.with_kv(&BF16, 2, 256, 512, |model| {
        let mut mtp = testing::mtp(model, 256, 3, &BF16)?;
        let want = plain(&mut mtp, model, s, LEN, STEPS)?;
        let right = put_right_ones(&mut mtp);
        let known = |talk: &Talk, n| Some((want.known[talk.answer.len()..].to_vec(), n));
        // Plays the good session to its end, beside the other one while there is one.
        let play =
            |mtp: &mut Mtp, model: &mut Model<'_>, talk: &mut Talk, what: &str| -> Result<()> {
                while talk.answer.len() <= STEPS {
                    *right.borrow_mut() = vec![known(talk, 2)];
                    let most = STEPS + 1 - talk.answer.len();
                    let drawn =
                        round(mtp, model, s, &[], &mut [(&mut *talk, 3, most)]).remove(0)?;
                    assert!(drawn.fault.is_none(), "{what}");
                }
                assert_ended(mtp, model, talk, &want, what)
            };
        for after in [false, true] {
            // The window gives no numbers for the first row of the bad one.
            let mut good = open(&mut mtp, model, s, &want.prompt, STEPS)?;
            let mut bad = open(&mut mtp, model, s, &want.prompt, STEPS)?;
            let mut turns = [(&mut good, 2, 9), (&mut bad, 1, 9)];
            let row = if after { 3 } else { 0 };
            if !after {
                turns.reverse();
            }
            held(model, Poke::FailDraw(row));
            let mut out = round(&mut mtp, model, s, &[], &mut turns);
            held(model, Poke::Nothing);
            let e = out.remove(usize::from(after)).expect_err("poked");
            assert_eq!(e.to_string(), "poked");
            out.remove(0)?;
            assert!(bad.session.broken && bad.drafter.is_broken());
            let e = round(&mut mtp, model, s, &[], &mut [(&mut bad, 1, 9)]).remove(0);
            println!("BROKEN after={after}: {}", e.expect_err("broken"));
            play(&mut mtp, model, &mut good, "beside a window that fails")?;
            drop((good, bad));

            // The MTP layer gives no numbers for one session, which goes on without it.
            let mut good = open(&mut mtp, model, s, &want.prompt, STEPS)?;
            let mut bad = open(&mut mtp, model, s, &want.prompt, STEPS)?;
            mtp.spoil(model, &bad.drafter)?;
            let mut turns = [(&mut good, 2, 9), (&mut bad, 3, 9)];
            if !after {
                turns.reverse();
            }
            let mut out = round(&mut mtp, model, s, &[], &mut turns);
            let drawn = out.remove(usize::from(after))?;
            let fault = drawn.fault.expect("a fault").to_string();
            println!("FAULT after={after}: {fault}");
            assert!(fault.contains("not finite"), "{fault}");
            assert_eq!((drawn.drafted, drawn.tokens.len()), (0, 1));
            assert!(out.remove(0)?.fault.is_none());
            while bad.answer.len() <= STEPS {
                let drawn = round(&mut mtp, model, s, &[], &mut [(&mut bad, 3, 9)]).remove(0)?;
                assert!(drawn.fault.is_none() && drawn.drafted == 0);
            }
            assert_eq!(bad.answer, want.known);
            State::of(model, &bad.session)?.assert_is(&want.state, "without a drafter");
            play(&mut mtp, model, &mut good, "beside a draft that fails")?;
            drop((good, bad));

            // What is refused changes nothing.
            let mut good = open(&mut mtp, model, s, &want.prompt, STEPS)?;
            let mut bad = open(&mut mtp, model, s, &want.prompt, STEPS)?;
            let first = bad.answer[0];
            for (token, depth, most, what) in [
                (VOCAB as u32, 1, 9, "outside vocabulary"),
                (first, 4, 9, "a draft of 4 tokens"),
                (first, 1, 0, "the answer 0"),
            ] {
                bad.answer[0] = token;
                let e = round(&mut mtp, model, s, &[], &mut [(&mut bad, depth, most)]);
                let e = { e }.remove(0).expect_err(what).to_string();
                println!("REFUSED {e}");
                assert!(e.contains(what), "{e}");
            }
            bad.answer[0] = first;
            play(&mut mtp, model, &mut bad, "after turns that were refused")?;
            // A step behind the back of the MTP layer.
            let feed = Feed {
                session: &mut good.session,
                tokens: &[good.answer[0]],
                sampling: s,
                random: &mut good.random,
            };
            good.answer.extend(model.step(&mut [feed]).remove(0)?);
            let e = round(&mut mtp, model, s, &[], &mut [(&mut good, 1, 9)]).remove(0);
            let e = e.expect_err("behind").to_string();
            assert!(e.contains("followed 38 positions, not the 39"), "{e}");
        }
        Ok(())
    })
}

/// Six sessions that together want more than the 16 rows of a window, with a second prompt in between
/// and depths at random beside depth 0: every one gets the tokens, the random numbers and the state
/// of plain steps on its own. The MTP layer has read the same of the tokens when no round drafted.
#[test]
#[ignore = "requires CUDA with 11 GB free and NVRTC"]
fn gpu_rounds_of_many_sessions_share_a_window() -> Result<()> {
    const N: usize = 6;
    const TOKENS: usize = 40;
    const CAPACITY: usize = 1024;
    const LENS: [usize; N] = [1, 2, 5, 38, 250, 700];
    const MORE: [usize; N] = [1, 3, 9, 7, 6, 90];
    /// The two prompts of a session, the answers to them, and what it is in the end.
    struct Want {
        prompts: [Vec<u32>; 2],
        answers: [Vec<u32>; 2],
        random: String,
        state: State,
    }
    let s = &WARM;
    Fixture::for_sessions(N)?.with_kv(&FP8, N, CAPACITY, N * CAPACITY, |model| {
        let mut mtp = testing::mtp(model, CAPACITY, 2 * N, &FP8)?;
        let mut wants = Vec::new();
        for i in 0..N {
            let mut random = Random::new(i as u64);
            let mut session = model.session(CAPACITY)?;
            let mut prompts = [prompt(LENS[i]), prompt(MORE[i])];
            let mut answers = [Vec::new(), Vec::new()];
            for part in 0..2 {
                let read = &prompts[part];
                let mut known = vec![model.prefill_and_draw(read, &mut session, s, &mut random)?];
                for at in 0..TOKENS {
                    let feed = Feed {
                        session: &mut session,
                        tokens: &known[at..=at],
                        sampling: s,
                        random: &mut random,
                    };
                    known.extend(model.step(&mut [feed]).remove(0)?);
                }
                if part == 0 {
                    // The last token of an answer is read with what comes after it.
                    prompts[1].insert(0, known[TOKENS]);
                }
                answers[part] = known;
            }
            wants.push(Want {
                prompts,
                answers,
                random: format!("{random:?}"),
                state: State::of(model, &session)?,
            });
        }
        let mut drafters: Vec<Vec<MtpSession>> = Vec::new();
        for drafting in [true, false] {
            let right = put_right_ones(&mut mtp);
            let mut choice = Random::new(77);
            let mut below = |n: usize| (choice.unit() * n as f64) as usize;
            // Each with the part that it is in.
            let mut talks = Vec::new();
            for (i, want) in wants.iter().enumerate() {
                let first = &want.prompts[0];
                let talk = open_as(&mut mtp, model, s, first, CAPACITY, i as u64)?;
                talks.push((talk, 0));
            }
            let (mut widest, mut wanted) = (0, 0);
            loop {
                for ((talk, part), want) in talks.iter_mut().zip(&wants) {
                    if *part == 0 && talk.answer.len() == TOKENS + 1 {
                        assert_eq!(talk.answer, want.answers[0]);
                        let both = (&mut talk.session, &mut talk.drafter);
                        let (next, random) = (&want.prompts[1], &mut talk.random);
                        talk.answer = vec![follow(&mut mtp, model, both, next, s, random)?];
                        *part = 1;
                    }
                }
                let mut turns = Vec::new();
                right.borrow_mut().clear();
                for ((talk, part), want) in talks.iter_mut().zip(&wants) {
                    let done = talk.answer.len();
                    let most = TOKENS + 1 - done;
                    if most == 0 {
                        continue;
                    }
                    let depth = if drafting && below(8) > 0 {
                        1 + below(MTP_DEPTH)
                    } else {
                        0
                    };
                    let hits = (0..MTP_DEPTH).take_while(|_| below(10) < 7).count();
                    let next = want.answers[*part][done..].to_vec();
                    right.borrow_mut().push(Some((next, hits)));
                    turns.push((talk, depth, most));
                }
                if turns.is_empty() {
                    break;
                }
                let rows = turns
                    .iter()
                    .map(|(_, depth, most)| 1 + *depth.min(&(most - 1)));
                wanted = wanted.max(rows.sum::<usize>());
                let mut rows = 0;
                for drawn in round(&mut mtp, model, s, &[], &mut turns) {
                    let drawn = drawn?;
                    assert!(drawn.fault.is_none(), "{:?}", drawn.fault);
                    rows += drawn.drafted + 1;
                }
                widest = widest.max(rows);
            }
            println!(
                "MANY drafting={drafting}: {widest} rows in the widest window, {wanted} wanted"
            );
            assert_eq!(widest, if drafting { MAX_ROWS } else { N });
            assert_eq!(wanted > MAX_ROWS, drafting);
            let mut read = Vec::new();
            for (i, ((mut talk, _), want)) in talks.into_iter().zip(&wants).enumerate() {
                let what = format!("drafting={drafting} session {i}");
                assert_eq!(talk.answer, want.answers[1], "{what}");
                assert_eq!(format!("{:?}", talk.random), want.random, "{what}");
                State::of(model, &talk.session)?.assert_is(&want.state, &what);
                mtp.catch_up(model, &mut [&mut talk.drafter], 0)?;
                read.push(talk.drafter);
            }
            drafters.push(read);
        }
        for (i, (a, b)) in drafters[0].iter().zip(&drafters[1]).enumerate() {
            assert_same(
                model,
                a,
                b,
                &format!("what the MTP layer read of session {i}"),
            )?;
        }
        Ok(())
    })
}

/// A drafter with fewer places than its session is refused when it is paired with it. One that runs
/// out of them all the same, at depth 0, fails alone, and its answer goes on.
#[test]
#[ignore = "requires CUDA with 10 GB free and NVRTC"]
fn gpu_rounds_fail_a_small_drafter_alone() -> Result<()> {
    const LEN: usize = 38;
    const STEPS: usize = 20;
    const SMALL: usize = 44;
    let s = &WARM;
    Fixture::new()?.with_kv(&BF16, 2, 256, 512, |model| {
        let mut mtp = testing::mtp(model, 256, 4, &BF16)?;
        let want = plain(&mut mtp, model, s, LEN, STEPS)?;
        let mut session = model.session(LEN + STEPS)?;
        let mut small = mtp.session(model, SMALL)?;
        let both = (&mut session, &mut small);
        let e = follow(
            &mut mtp,
            model,
            both,
            &want.prompt,
            s,
            &mut Random::new(SEED),
        );
        let e = e.expect_err("too small").to_string();
        println!("REFUSED {e}");
        assert!(e.contains("44 positions, too few for one of 58"), "{e}");
        assert!(!session.broken && session.is_empty() && small.settled() == 0);
        drop((session, small));

        for after in [false, true] {
            let mut good = open(&mut mtp, model, s, &want.prompt, STEPS)?;
            let mut bad = open(&mut mtp, model, s, &want.prompt, STEPS)?;
            // What follows its prompt by hand, past the check.
            bad.drafter = mtp.session(model, SMALL)?;
            let hidden = model.stream.clone_htod(&want.hidden[0])?;
            let (chunk, last) = hidden.split_at((LEN - 1) * W);
            let mut read = 0;
            while read < LEN - 1 {
                let n = (LEN - 1 - read).min(MAX_WINDOW);
                let rows = chunk.slice(read * W..(read + n) * W);
                let tokens = &want.prompt[read + 1..=read + n];
                mtp.keep(model, &mut bad.drafter, &rows, tokens)?;
                mtp.catch_up(model, &mut [&mut bad.drafter], 0)?;
                read += n;
            }
            mtp.keep(model, &mut bad.drafter, &last, &[])?;

            let mut faults = Vec::new();
            for i in 0..STEPS {
                let mut turns = [(&mut good, 0, 99), (&mut bad, 0, 99)];
                if after {
                    turns.reverse();
                }
                let out = round(&mut mtp, model, s, &[], &mut turns);
                for (j, drawn) in out.into_iter().enumerate() {
                    if let Some(fault) = drawn?.fault {
                        println!("FAULT round {i} turn {j}: {fault}");
                        faults.push((j, fault.to_string()));
                    }
                }
            }
            assert_eq!(faults.len(), 1, "{faults:?}");
            assert_eq!(faults[0].0, usize::from(!after));
            assert!(faults[0].1.contains("of 44 positions has no room"));
            assert!(bad.drafter.is_broken());
            assert_eq!(bad.answer, want.known);
            State::of(model, &bad.session)?.assert_is(&want.state, "without a drafter");
            assert_ended(&mut mtp, model, &mut good, &want, "beside a small drafter")?;
        }
        Ok(())
    })
}

/// The first thing that a model does after a short prompt is a round. The drafts and windows recorded
/// then run again while others need what they left in the workspace: the logits of a plain step, and
/// the next chunk of a long prompt that the MTP layer follows.
#[test]
#[ignore = "requires CUDA with 10 GB free and NVRTC"]
fn gpu_rounds_leave_a_waiting_chunk_alone() -> Result<()> {
    const LENS: [usize; 2] = [38, 2 * PREFILL_CHUNK + 100];
    const STEPS: usize = 12;
    const POSITIONS: usize = LENS[1] + STEPS;
    let s = &WARM;
    let fixture = Fixture::new()?;
    // On a model of its own: the plain answers step.
    let plains = fixture.with_kv(&FP8, 2, POSITIONS, 2 * POSITIONS, |model| {
        let mut mtp = testing::mtp(model, POSITIONS + 1, 1, &FP8)?;
        let short = plain(&mut mtp, model, s, LENS[0], STEPS)?;
        Ok([short, plain(&mut mtp, model, s, LENS[1], STEPS)?])
    })?;
    fixture.with_kv(&FP8, 2, POSITIONS, 2 * POSITIONS, |model| {
        let mut mtp = testing::mtp(model, POSITIONS + 1, 3, &FP8)?;
        let mut a = open(&mut mtp, model, s, &plains[0].prompt, STEPS)?;
        assert!(model.accel.as_ref().is_some_and(|a| a.held.is_none()));
        let play = |mtp: &mut Mtp, model: &mut Model<'_>, talk: &mut Talk| -> Result<()> {
            let most = STEPS + 1 - talk.answer.len();
            let drawn = round(mtp, model, s, &[], &mut [(talk, 3, most)]).remove(0)?;
            assert!(drawn.fault.is_none());
            Ok(())
        };
        play(&mut mtp, model, &mut a)?;
        let mut random = Random::new(SEED);
        let mut other = model.session(POSITIONS)?;
        model.prefill_and_draw(&prompt(50), &mut other, s, &mut random)?;
        let feed = Feed {
            session: &mut other,
            tokens: &[1],
            sampling: s,
            random: &mut random,
        };
        model.step(&mut [feed]).remove(0)?;
        let logits = model.step_logits(0)?;
        play(&mut mtp, model, &mut a)?;
        assert!(model.step_logits(0)? == logits, "a round wrote over them");
        drop(other);

        let mut random = Random::new(SEED);
        let mut session = model.session(POSITIONS)?;
        let mut drafter = mtp.session(model, POSITIONS)?;
        let mut rest = &plains[1].prompt[..];
        let first = loop {
            let (d, r) = (&mut drafter, &mut random);
            match model.read_drafting(&mut mtp, d, rest, &mut session, s, r)? {
                Progress::Read(n) => rest = &rest[n..],
                Progress::Drawn(id) => break id,
            }
            play(&mut mtp, model, &mut a)?;
        };
        let answer = vec![first];
        let mut b = Talk {
            session,
            drafter,
            random,
            answer,
        };
        for talk in [&mut a, &mut b] {
            while talk.answer.len() <= STEPS {
                play(&mut mtp, model, talk)?;
            }
        }
        assert_ended(
            &mut mtp,
            model,
            &mut a,
            &plains[0],
            "the session with rounds",
        )?;
        assert_ended(&mut mtp, model, &mut b, &plains[1], "the prompt in between")?;
        println!("WAITING CHUNK OK");
        Ok(())
    })
}

/// Prints what rounds cost beside plain steps. Run it alone, with `--release --nocapture`.
#[test]
#[ignore = "a measurement: requires CUDA with 10 GB free, and NVRTC"]
fn gpu_round_times() -> Result<()> {
    const ROUNDS: usize = 40;
    const ROOM: usize = (ROUNDS + 3) * 4;
    let ms = |time: Duration| time.as_secs_f64() * 1e3 / ROUNDS as f64;
    let fixture = Fixture::new()?;
    let s = &WARM;
    for format in FORMATS {
        fixture.with_kv(format, 2, 2_100 + ROOM, 2 * (2_100 + ROOM), |model| {
            let mut mtp = testing::mtp(model, 2_100 + ROOM, 3, format)?;
            for len in [300, 2_100] {
                let want = plain(&mut mtp, model, s, len, ROOM)?;
                for sessions in [1, 2] {
                    let right = put_right_ones(&mut mtp);
                    for (depth, hits) in [(0, 0), (1, 0), (1, 1), (2, 0), (2, 2), (3, 0), (3, 3)] {
                        let mut talks = Vec::new();
                        for _ in 0..sessions {
                            talks.push(open(&mut mtp, model, s, &want.prompt, ROOM)?);
                        }
                        let mut before = None;
                        for i in 0..ROUNDS + 3 {
                            if i == 3 {
                                let times = (mtp.times(), model.window_times(), Instant::now());
                                before = Some((times, mtp.recording() + model.recording()));
                            }
                            let known = |t: &Talk| Some((want.known[t.answer.len()..].to_vec(), hits));
                            *right.borrow_mut() = talks.iter().map(known).collect();
                            let mut turns: Vec<_> =
                                talks.iter_mut().map(|t| (t, depth, 99)).collect();
                            for drawn in round(&mut mtp, model, s, &[], &mut turns) {
                                assert_eq!(drawn?.tokens.len(), hits + 1);
                            }
                        }
                        let ((rounds, window, started), recorded) = before.expect("more rounds");
                        let wall = started.elapsed();
                        // The first catch-up of a session comes late.
                        let recorded = mtp.recording() + model.recording() - recorded;
                        let now = mtp.times();
                        let [step, draw, commit] =
                            std::array::from_fn(|i| ms(model.window_times()[i] - window[i]));
                        let (draft, all) = (now.draft - rounds.draft, now.all - rounds.all);
                        let host = ms(all) - ms(draft) - step - draw - commit;
                        println!(
                            "ROUND {format} past={len} sessions={sessions} depth={depth} right={hits}: \
                             draft={:.3} window={step:.3} draw={draw:.3} commit={commit:.3} \
                             host={host:.3} round={:.3} wall={:.3} recording={:.3} ms",
                            ms(draft),
                            ms(all),
                            ms(wall),
                            ms(recorded)
                        );
                    }
                }
            }
            Ok(())
        })?;
    }
    Ok(())
}

/// Prints what the MTP layer adds to the reads of a prompt. Run it alone, with `--release
/// --nocapture`.
#[test]
#[ignore = "a measurement: requires CUDA with 10 GB free, and NVRTC"]
fn gpu_mtp_prompt_times() -> Result<()> {
    const TIMES: usize = 8;
    let fixture = Fixture::new()?;
    let median = |times: &mut Vec<f64>| {
        times.sort_unstable_by(f64::total_cmp);
        times[times.len() / 2]
    };
    for (len, chunks) in [(300, 1), (2_000, 1), (6 * PREFILL_CHUNK, 6)] {
        fixture.with_kv(&FP8, 1, len, len, |model| {
            let mut mtp = testing::mtp(model, len, 1, &FP8)?;
            let tokens = prompt(len);
            let mut peaks = [0; 2];
            // Plain, then followed.
            let mut times = [const { Vec::new() }; 2];
            for i in 0..2 * (TIMES + 1) {
                let with = i % 2;
                let mut random = Random::new(SEED);
                let mut session = model.session(len)?;
                let mut drafter = mtp.session(model, len)?;
                model.synchronize()?;
                let started = Instant::now();
                if with == 1 {
                    let both = (&mut session, &mut drafter);
                    follow(&mut mtp, model, both, &tokens, &WARM, &mut random)?;
                } else {
                    model.prefill_and_draw(&tokens, &mut session, &WARM, &mut random)?;
                }
                model.synchronize()?;
                if i > 1 {
                    times[with].push(started.elapsed().as_secs_f64() * 1e3);
                }
                if i < 2 {
                    // A peak never goes down again.
                    peaks[with] = model.workspace.peak_bytes()[0];
                }
            }
            let [plain, with] = times.each_mut().map(median);
            println!(
                "PROMPT fp8 of {len}: {plain:.2} ms alone, {with:.2} ms with the MTP layer, \
                 {:.3} ms a chunk, {:.2}% more, workspace {peaks:?} bytes",
                (with - plain) / chunks as f64,
                100. * (with - plain) / plain
            );
            Ok(())
        })?;
    }
    Ok(())
}

/// A session that decodes across `border` tokens beside a short one, in the pages and the 4 bits of a
/// server for long contexts: rounds with drafts that are right and with those of the layer against
/// plain steps, tokens, random numbers and state.
fn rounds_across(border: usize) -> Result<()> {
    const TOKENS: usize = 90;
    let lens = [border - 44, 1_990];
    let most = lens[0] + TOKENS + 1;
    let all = lens[0] + 2_000 + 3 * TOKENS;
    let format = &crate::kv_format::FP4B;
    Fixture::new()?.with_kv(format, 2, most, all, |model| {
        let mut mtp = testing::mtp(model, most, 2, format)?;
        for sampling in [Sampling::GREEDY, WARM] {
            let mut plains = Vec::new();
            for len in lens {
                let prompt = prompt(len);
                let mut random = Random::new(SEED);
                let mut session = model.session(len + TOKENS)?;
                let first =
                    model.prefill_and_draw(&prompt, &mut session, &sampling, &mut random)?;
                let mut known = vec![first];
                for at in 0..TOKENS {
                    let feed = Feed {
                        session: &mut session,
                        tokens: &known[at..=at],
                        sampling: &sampling,
                        random: &mut random,
                    };
                    known.extend(model.step(&mut [feed]).remove(0)?);
                }
                let state = model.digest(&session)?;
                plains.push((prompt, known, format!("{random:?}"), state));
            }
            for own in [false, true] {
                let right = put_right_ones(&mut mtp);
                if own {
                    mtp.swap = None;
                }
                let mut choice = Random::new(9);
                let mut below = |n: usize| (choice.unit() * n as f64) as usize;
                let mut talks = Vec::new();
                for (prompt, ..) in &plains {
                    talks.push(open(&mut mtp, model, &sampling, prompt, TOKENS)?);
                }
                let mut accepted = [0; MTP_DEPTH + 1];
                loop {
                    let mut turns = Vec::new();
                    right.borrow_mut().clear();
                    for (talk, (_, known, ..)) in talks.iter_mut().zip(&plains) {
                        let done = talk.answer.len();
                        let most = TOKENS + 1 - done;
                        if most == 0 {
                            continue;
                        }
                        let depth = below(MTP_DEPTH + 1);
                        let next = &known[done..known.len().min(done + depth)];
                        let hits = (0..depth).take_while(|_| below(10) < 7).count();
                        right.borrow_mut().push(Some((next.to_vec(), hits)));
                        turns.push((talk, depth, most));
                    }
                    if turns.is_empty() {
                        break;
                    }
                    for drawn in round(&mut mtp, model, &sampling, &[], &mut turns) {
                        let drawn = drawn?;
                        assert!(drawn.fault.is_none(), "a fault of the layer");
                        accepted[drawn.tokens.len() - 1] += 1;
                    }
                }
                let what = format!("own drafts {own}, temperature {}", sampling.temperature);
                println!("ROUNDS across {border}, {what}: {accepted:?} by the drafts taken");
                assert!(own || accepted[1..].iter().sum::<usize>() > 20, "{what}");
                for (talk, (prompt, known, random, state)) in talks.iter().zip(&plains) {
                    let what = format!("{what}, {} tokens", prompt.len());
                    assert_eq!(talk.answer, *known, "{what}");
                    assert_eq!(format!("{:?}", talk.random), *random, "{what}");
                    assert_eq!(model.digest(&talk.session)?, *state, "{what}");
                }
            }
        }
        Ok(())
    })
}

/// 65,536 groups: from there on a step selects by one level more.
#[test]
#[ignore = "requires CUDA with 14 GB free, and NVRTC. Takes minutes"]
fn gpu_mtp_rounds_across_262144_tokens_match_plain_steps() -> Result<()> {
    rounds_across(262_144)
}

/// 131,072 groups, where the rows of a step grow once more.
#[test]
#[ignore = "requires CUDA with 14 GB free, and NVRTC. Takes a quarter of an hour"]
fn gpu_mtp_rounds_across_524288_tokens_match_plain_steps() -> Result<()> {
    rounds_across(524_288)
}
