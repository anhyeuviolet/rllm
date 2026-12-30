//! [`Model::step_window`] against plain steps. Every plain token comes from a control that only
//! steps, so the drafts can be made right or wrong at will.
use super::super::window::{Part, Poke, WindowHeld, draw_window_rows};
use super::*;

/// The token after `id`, for a draft that is wrong.
fn other(id: u32) -> u32 {
    (id + 1) % VOCAB as u32
}

fn prompt(len: usize) -> Vec<u32> {
    (0..len as u64)
        .map(|i| (i * i * 7919 % VOCAB as u64) as u32)
        .collect()
}

/// A session, its random numbers, and the tokens that plain steps draw in it: `known[0]` after the
/// prompt, then one per step. `done` of them are fed.
struct Talk {
    session: Session,
    random: Random,
    known: Vec<u32>,
    done: usize,
}

const SEED: u64 = 7;

/// Reads a prompt of `len` tokens into a session for `room` more.
fn open(model: &mut Model<'_>, sampling: &Sampling, len: usize, room: usize) -> Result<Talk> {
    let mut random = Random::new(SEED);
    let mut session = model.session(len + room)?;
    let first = model.prefill_and_draw(&prompt(len), &mut session, sampling, &mut random)?;
    let (known, done) = (vec![first], 0);
    Ok(Talk {
        session,
        random,
        known,
        done,
    })
}

/// Another session of the same prompt, with the tokens that `control` drew.
fn reopen(model: &mut Model<'_>, sampling: &Sampling, len: usize, control: &End) -> Result<Talk> {
    let mut talk = open(model, sampling, len, control.room)?;
    assert_eq!(talk.known[0], control.known[0]);
    talk.known.clone_from(&control.known);
    Ok(talk)
}

/// Where a session that only stepped ended.
struct End {
    known: Vec<u32>,
    room: usize,
    random: String,
    state: State,
}

/// A session that only steps, `steps` times.
fn control(
    model: &mut Model<'_>,
    sampling: &Sampling,
    len: usize,
    room: usize,
    steps: usize,
) -> Result<End> {
    let mut talk = open(model, sampling, len, room)?;
    for _ in 0..steps {
        learn(model, sampling, &mut talk)?;
    }
    Ok(End {
        room,
        random: format!("{:?}", talk.random),
        state: State::of(model, &talk.session)?,
        known: talk.known,
    })
}

/// A plain step that finds out the next token.
fn learn(model: &mut Model<'_>, sampling: &Sampling, talk: &mut Talk) -> Result<()> {
    assert_eq!(talk.known.len(), talk.done + 1);
    let feed = Feed {
        session: &mut talk.session,
        tokens: &[talk.known[talk.done]],
        sampling,
        random: &mut talk.random,
    };
    talk.known.extend(model.step(&mut [feed]).remove(0)?);
    talk.done += 1;
    Ok(())
}

/// One plain step of all sessions together, which must draw the known tokens.
fn step(model: &mut Model<'_>, sampling: &Sampling, talks: &mut [&mut Talk]) -> Result<()> {
    let mut feeds: Vec<_> = (talks.iter_mut())
        .map(|t| Feed {
            session: &mut t.session,
            tokens: &t.known[t.done..=t.done],
            sampling,
            random: &mut t.random,
        })
        .collect();
    let drawn = model.step(&mut feeds);
    for (talk, drawn) in talks.iter_mut().zip(drawn) {
        talk.done += 1;
        assert_eq!(drawn?, [talk.known[talk.done]]);
    }
    Ok(())
}

/// A window of `n` tokens of which plain steps would read `k`: the draft after them is wrong, and
/// those after that one look right again.
fn window_of(talk: &Talk, n: usize, k: usize) -> Vec<u32> {
    assert!((1..=n).contains(&k));
    let known = &talk.known[talk.done..];
    let mut tokens: Vec<_> = (0..n).map(|i| known.get(i).copied().unwrap_or(0)).collect();
    if k < n {
        tokens[k] = other(known[k]);
    }
    tokens
}

/// One window of these tokens. The caller counts what is done.
fn feed(
    model: &mut Model<'_>,
    sampling: &Sampling,
    parts: &mut [(&mut Talk, &[u32])],
) -> Vec<Result<Vec<u32>>> {
    let mut feeds: Vec<_> = (parts.iter_mut())
        .map(|(t, tokens)| Feed {
            session: &mut t.session,
            tokens,
            sampling,
            random: &mut t.random,
        })
        .collect();
    model.step_window(&mut feeds)
}

/// One window of all sessions together, each with its `n` and `k`, which must draw the known
/// tokens.
fn window(
    model: &mut Model<'_>,
    sampling: &Sampling,
    parts: &mut [(&mut Talk, usize, usize)],
) -> Result<()> {
    let tokens: Vec<_> = (parts.iter())
        .map(|(t, n, k)| window_of(t, *n, *k))
        .collect();
    let mut fed: Vec<_> = (parts.iter_mut().zip(&tokens))
        .map(|((t, ..), tokens)| (&mut **t, &tokens[..]))
        .collect();
    let drawn = feed(model, sampling, &mut fed);
    for ((talk, n, k), drawn) in parts.iter_mut().zip(drawn) {
        let from = talk.done + 1;
        assert_eq!(drawn?, talk.known[from..from + *k], "n={n} k={k}");
        talk.done += *k;
    }
    Ok(())
}

/// All that [`Model::digest`] covers, in its order, with names. Hashing takes a second in a test
/// build, comparing bytes a few milliseconds, and it says where two differ.
pub(super) struct State(Vec<(String, Vec<u8>)>);

impl State {
    pub(super) fn of(model: &Model<'_>, session: &Session) -> Result<Self> {
        use super::super::State as Layer;
        let s = &model.stream;
        let mut all = vec![("len".into(), (session.len() as u64).to_le_bytes().to_vec())];
        for (i, layer) in session.layers.iter().enumerate() {
            let mut put = |kind: &str, bytes| all.push((format!("layer {i} {kind}"), bytes));
            match layer {
                Layer::Delta(c) => {
                    put("conv", kv::bytes(s, &c.conv)?);
                    put("delta", kv::bytes(s, &c.state)?);
                }
                Layer::Qsa(c) => {
                    assert_eq!(c.past, session.len());
                    let (words, beside) = attention::token_words(c.format);
                    let n = c.past;
                    put("keys", kv::bytes(s, &c.keys.slice(..n * words))?);
                    put("values", kv::bytes(s, &c.values.slice(..n * words))?);
                    if let Some(array) = &c.beside {
                        put("beside", kv::bytes(s, &array.slice(..n * beside))?);
                    }
                    let groups = c.compressed.slice(..n.div_ceil(4) * 128);
                    put("compressed", kv::bytes(s, &groups)?);
                    put("tail", kv::bytes(s, &c.tail)?);
                }
            }
        }
        all.push(("ple".into(), kv::bytes(s, &session.ple.history)?));
        let history = format!("{:?}", session.history).into_bytes();
        all.push(("ngrams".into(), history));
        Ok(Self(all))
    }

    /// What [`Model::digest`] gives, if this covers the same bytes.
    fn digest(&self) -> String {
        let mut hash = Sha256::new();
        for (_, bytes) in &self.0 {
            hash.update(bytes);
        }
        hex(&hash.finalize())
    }

    /// The arrays that differ, each with its first and its last differing byte.
    fn differences(&self, other: &Self) -> Vec<String> {
        assert_eq!(self.0.len(), other.0.len());
        let mut out = Vec::new();
        for ((name, a), (name_b, b)) in self.0.iter().zip(&other.0) {
            assert_eq!(name, name_b);
            if a != b {
                let differs = |i: &usize| a.get(*i) != b.get(*i);
                let len = a.len().max(b.len());
                let first = (0..len).find(differs);
                let last = (0..len).rev().find(differs);
                let (a, b) = (a.len(), b.len());
                out.push(format!(
                    "{name}: bytes {first:?} to {last:?} of {a} and {b}"
                ));
            }
        }
        out
    }

    pub(super) fn assert_is(&self, other: &Self, what: &str) {
        let differences = self.differences(other);
        assert!(differences.is_empty(), "{what}: {differences:#?}");
    }
}

/// The session of `talk` is that of a control that ended there.
fn assert_ended(model: &Model<'_>, talk: &Talk, end: &End, what: &str) -> Result<()> {
    assert_eq!(talk.done + 1, end.known.len(), "{what}: not at the end");
    assert_eq!(format!("{:?}", talk.random), end.random, "{what}: random");
    State::of(model, &talk.session)?.assert_is(&end.state, what);
    Ok(())
}

fn held<'m>(model: &'m mut Model<'_>) -> &'m mut WindowHeld {
    let accel = model.accel.as_mut().expect("a resident model");
    accel.window.as_mut().expect("a window ran")
}

/// Makes the buffers of windows and nothing else.
fn make_held(model: &mut Model<'_>) {
    model.step_window(&mut []);
    held(model);
}

#[test]
fn law_a_accepts_until_the_first_mismatch() {
    let draw = |tokens: &[u32], after: &[u32]| {
        draw_window_rows(tokens, |row| Ok(after[row])).expect("no draw fails")
    };
    assert_eq!(draw(&[0], &[7]), [7]);
    assert_eq!(draw(&[0, 5, 8, 9], &[5, 8, 9, 11]), [5, 8, 9, 11]);
    // The draw after the last row that is right counts, and no row after it is drawn.
    assert_eq!(draw(&[0, 5, 8, 9], &[5, 8, 7]), [5, 8, 7]);
    assert_eq!(draw(&[0, 5, 8, 9], &[4]), [4]);
}

/// Drafts change neither the sequence of a seed nor the distribution, whether they are right by
/// chance (drawn from the plain sequence half of the time) or always the best token.
#[test]
fn law_a_keeps_the_distribution() {
    const DRAWS: usize = 100_000;
    let p = [0.4f64, 0.25, 0.2, 0.1, 0.05];
    let logits: Vec<f32> = p.iter().map(|p| p.ln() as f32).collect();
    let sampling = Sampling {
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
    };
    let mut random = Random::new(SEED);
    let plain: Vec<u32> = (0..DRAWS + MAX_WINDOW)
        .map(|_| sampling.draw(&logits, &mut random).unwrap())
        .collect();
    for guess in ["half right", "the best"] {
        let (mut random, mut choice) = (Random::new(SEED), Random::new(1));
        let (mut drawn, mut right, mut wrong) = (Vec::new(), 0, 0);
        while drawn.len() < DRAWS {
            let n = 1 + (choice.unit() * MAX_WINDOW as f64) as usize;
            let mut tokens = vec![0];
            for i in 0..n - 1 {
                let next = plain[drawn.len() + i];
                tokens.push(match guess {
                    "the best" => 0,
                    _ if choice.unit() < 0.5 => next,
                    _ => (next + 1 + (choice.unit() * 4.) as u32) % 5,
                });
            }
            let row = |_| Ok(sampling.draw(&logits, &mut random).unwrap());
            let out = draw_window_rows(&tokens, row).unwrap();
            right += out.len() - 1;
            wrong += usize::from(out.len() < n);
            drawn.extend(out);
        }
        drawn.truncate(DRAWS);
        assert!(drawn == plain[..DRAWS], "{guess}: another sequence");
        let chi: f64 = (p.iter().enumerate())
            .map(|(i, p)| {
                let seen = drawn.iter().filter(|&&d| d as usize == i).count() as f64;
                (seen - p * DRAWS as f64).powi(2) / (p * DRAWS as f64)
            })
            .sum();
        println!("LAW A {guess}: right={right} wrong={wrong} chi={chi:.2}");
        assert!(right > DRAWS / 10 && wrong > DRAWS / 10);
        // The 99.9% point of chi-squared with four degrees of freedom.
        assert!(chi < 18.47, "{guess}: {chi}");
    }
}

#[test]
#[ignore = "requires CUDA with 9 GB free, and NVRTC"]
fn gpu_window_settles_like_single_steps() -> Result<()> {
    settles(&BF16)
}

#[test]
#[ignore = "requires CUDA with 9 GB free, and NVRTC"]
fn gpu_window_settles_like_single_steps_in_fp8() -> Result<()> {
    settles(&FP8)
}

#[test]
#[ignore = "requires CUDA with 9 GB free and NVRTC"]
fn gpu_window_settles_like_single_steps_in_fp4() -> Result<()> {
    settles(&FP4)?;
    settles(&FP4B)
}

/// Every n and k right after prompts of these lengths. That is every remainder of 4, and windows
/// across 256 tokens, across the budget, across 1,024 groups, where another kernel scores them, and
/// past that. Each case starts from a prompt of its own. The state is compared after the window and
/// after 6 more plain steps.
fn settles(format: &'static KvFormat) -> Result<()> {
    const LENS: [usize; 16] = [
        38, 39, 40, 41, 253, 254, 255, 256, 2045, 2046, 2047, 2048, 4096, 4097, 4098, 4101,
    ];
    const AFTER: usize = 6;
    const ROOM: usize = MAX_WINDOW + AFTER;
    let sampling = Sampling::default();
    let positions = LENS[LENS.len() - 1] + ROOM;
    let started = Instant::now();
    Fixture::new()?.with_kv(format, 2, positions, 2 * positions, |model| {
        model.poison_kv(Some(0x4640_4640));
        for len in LENS {
            // What plain steps leave after every number of tokens that a case compares.
            let mut plain = open(model, &sampling, len, ROOM)?;
            let mut ends = Vec::new();
            for _ in 0..ROOM {
                learn(model, &sampling, &mut plain)?;
                ends.push(End {
                    room: ROOM,
                    known: plain.known.clone(),
                    random: format!("{:?}", plain.random),
                    state: State::of(model, &plain.session)?,
                });
            }
            let end = &ends[ROOM - 1];
            // The bytes compared here are those of the digest.
            assert_eq!(end.state.digest(), model.digest(&plain.session)?);
            drop(plain);
            for n in 1..=MAX_WINDOW {
                for k in 1..=n {
                    let mut talk = reopen(model, &sampling, len, end)?;
                    window(model, &sampling, &mut [(&mut talk, n, k)])?;
                    let what = format!("{format} past={len} n={n} k={k}");
                    assert_ended(model, &talk, &ends[k - 1], &what)?;
                    for _ in 0..AFTER {
                        step(model, &sampling, &mut [&mut talk])?;
                    }
                    let what = format!("{what}, {AFTER} steps later");
                    assert_ended(model, &talk, &ends[k + AFTER - 1], &what)?;
                }
            }
            println!(
                "SETTLES {format} past={len} cases=10 tokens={:?} at {:.1} s",
                &end.known[..4],
                started.elapsed().as_secs_f64()
            );
        }
        Ok(())
    })
}

/// A commit that leaves out one part of the state, or applies the rows after a wrong draft to it,
/// shows in that part and in nothing else.
#[test]
#[ignore = "requires CUDA with 9 GB free, and NVRTC"]
fn gpu_window_needs_its_commit() -> Result<()> {
    let sampling = Sampling::default();
    Fixture::new()?.with(2, 256, 512, |model| {
        make_held(model);
        let end = control(model, &sampling, 38, 8, 1)?;
        let mut differ = |poke: Poke| -> Result<Vec<String>> {
            held(model).poke = poke;
            let mut talk = reopen(model, &sampling, 38, &end)?;
            window(model, &sampling, &mut [(&mut talk, 2, 1)])?;
            let state = State::of(model, &talk.session)?;
            Ok(state.differences(&end.state))
        };
        assert_eq!(differ(Poke::Nothing)?, [""; 0]);
        // A convolution and a state in 30 layers, a tail and an open group in 10, one history.
        for (part, kinds, arrays) in [
            (Part::Delta, ["conv", "delta"], 60),
            (Part::Qsa, ["compressed", "tail"], 20),
            (Part::Ple, ["ple", "ple"], 1),
        ] {
            for (what, poke) in [("skip", Poke::Skip(part)), ("over", Poke::Over(part))] {
                let differ = differ(poke)?;
                println!("COMMIT {what} {part:?}: {} arrays differ", differ.len());
                assert_eq!(differ.len(), arrays, "{what} {part:?}: {differ:#?}");
                for array in &differ {
                    let name = array.split(':').next().expect("a name");
                    let kind = name.rsplit(' ').next().expect("a kind");
                    assert!(kinds.contains(&kind), "{what} {part:?}: {array}");
                }
            }
        }
        assert_eq!(differ(Poke::Nothing)?, [""; 0]);
        Ok(())
    })
}

/// One turn of a session in the test below.
#[derive(Debug, Clone, Copy)]
enum Turn {
    Step,
    Window(usize, usize),
    /// More of a prompt, instead of the token drawn last.
    Prompt(usize),
}

/// Reads `len` more prompt tokens. The first token after them takes the next place in `known`.
fn read_more(
    model: &mut Model<'_>,
    sampling: &Sampling,
    talk: &mut Talk,
    len: usize,
) -> Result<u32> {
    let (session, random) = (&mut talk.session, &mut talk.random);
    let next = model.prefill_and_draw(&prompt(len), session, sampling, random)?;
    talk.done += 1;
    Ok(next)
}

/// Windows, plain steps and pieces of a prompt in random order, on two sessions that take part
/// alone or together. Each ends every turn as a session that was alone and only stepped.
#[test]
#[ignore = "requires CUDA with 9 GB free, and NVRTC"]
fn gpu_random_turns_match_single_steps() -> Result<()> {
    const TURNS: usize = 40;
    // Every so many turns the state is compared too.
    const EVERY: usize = 8;
    const ROOM: usize = 10 * TURNS;
    let sampling = Sampling::default();
    let s = &sampling;
    let fixture = Fixture::new()?;
    for format in FORMATS {
        // Close below 256 tokens, the budget, and 1,024 groups.
        for lens in [[250, 2036], [4083, 252]] {
            let positions = lens[0].max(lens[1]) + ROOM;
            fixture.with_kv(format, 2, positions, 2 * positions, |model| {
                model.poison_kv(Some(0x4640_4640));
                let mut choice = Random::new(lens[0] as u64);
                let mut below = |n: usize| (choice.unit() * n as f64) as usize;
                let turns: Vec<([Option<Turn>; 2], bool)> = (0..TURNS)
                    .map(|_| {
                        let mut window = || {
                            let n = 1 + below(MAX_WINDOW);
                            Some(Turn::Window(n, 1 + below(n)))
                        };
                        let both = [window(), window()];
                        let turn = match below(8) {
                            0 => [Some(Turn::Prompt(2 + below(9))), None],
                            1 => [None, Some(Turn::Prompt(2 + below(9)))],
                            2 => [Some(Turn::Step); 2],
                            3 => [both[0], None],
                            4 => [None, both[1]],
                            _ => both,
                        };
                        (turn, below(2) == 1)
                    })
                    .collect();
                // Alone: the tokens, then what is there after every turn.
                let mut known = Vec::new();
                let mut after: Vec<Vec<(usize, String, Option<State>)>> = Vec::new();
                for (i, len) in lens.into_iter().enumerate() {
                    let mut talk = open(model, s, len, ROOM)?;
                    let mut ends = Vec::new();
                    for (at, (turn, _)) in turns.iter().enumerate() {
                        match turn[i] {
                            None => {}
                            Some(Turn::Step) => learn(model, s, &mut talk)?,
                            Some(Turn::Window(_, k)) => {
                                for _ in 0..k {
                                    learn(model, s, &mut talk)?;
                                }
                            }
                            Some(Turn::Prompt(n)) => {
                                let next = read_more(model, s, &mut talk, n)?;
                                talk.known.push(next);
                            }
                        }
                        let state = match (at + 1) % EVERY {
                            0 => Some(State::of(model, &talk.session)?),
                            _ => None,
                        };
                        ends.push((talk.done, format!("{:?}", talk.random), state));
                    }
                    known.push(talk.known);
                    after.push(ends);
                }
                // Together.
                let mut talks = Vec::new();
                for (len, known) in lens.into_iter().zip(known) {
                    let mut talk = open(model, s, len, ROOM)?;
                    assert_eq!(talk.known[0], known[0]);
                    talk.known = known;
                    talks.push(talk);
                }
                for (at, (turn, reversed)) in turns.iter().enumerate() {
                    let (mut steps, mut windows) = (Vec::new(), Vec::new());
                    for (talk, turn) in talks.iter_mut().zip(turn) {
                        match *turn {
                            None => {}
                            Some(Turn::Step) => steps.push(talk),
                            Some(Turn::Window(n, k)) => windows.push((talk, n, k)),
                            Some(Turn::Prompt(n)) => {
                                let next = read_more(model, s, talk, n)?;
                                assert_eq!(next, talk.known[talk.done], "turn {at} {turn:?}");
                            }
                        }
                    }
                    if *reversed {
                        steps.reverse();
                        windows.reverse();
                    }
                    if !steps.is_empty() {
                        step(model, s, &mut steps)?;
                    }
                    if !windows.is_empty() {
                        window(model, s, &mut windows)?;
                    }
                    for (talk, ends) in talks.iter().zip(&after) {
                        let (done, random, state) = &ends[at];
                        assert_eq!(talk.done, *done, "turn {at} {turn:?}");
                        assert_eq!(format!("{:?}", talk.random), *random, "turn {at} {turn:?}");
                        if let Some(state) = state {
                            let what = format!("{format} {lens:?} turn {at} {turn:?}");
                            State::of(model, &talk.session)?.assert_is(state, &what);
                        }
                    }
                }
                let ends: Vec<_> = talks.iter().map(|t| t.session.len()).collect();
                println!("RANDOM TURNS OK {format} from {lens:?} to {ends:?}");
                Ok(())
            })?;
        }
    }
    Ok(())
}

/// An answer of 200 tokens through windows of random depth, whose drafts are each right half of the
/// time, is the answer of plain steps, and so is the session at its end.
#[test]
#[ignore = "requires CUDA with 9 GB free, and NVRTC"]
fn gpu_window_generates_the_same_tokens() -> Result<()> {
    const TOKENS: usize = 200;
    let warm = Sampling {
        temperature: 1.0,
        min_p: 0.05,
        ..Sampling::default()
    };
    let fixture = Fixture::new()?;
    for format in FORMATS {
        // Across 256 tokens, and across the budget.
        fixture.with_kv(format, 2, 2300, 4600, |model| {
            for (len, sampling) in [
                (150, &warm),
                (1950, &warm),
                (150, &Sampling::GREEDY),
                (1950, &Sampling::GREEDY),
            ] {
                let end = control(model, sampling, len, TOKENS + 1, TOKENS)?;
                let mut talk = reopen(model, sampling, len, &end)?;
                let mut choice = Random::new(len as u64);
                let mut accepted = [0; MAX_WINDOW + 1];
                while talk.done < TOKENS {
                    let deep = 1 + (choice.unit() * MAX_WINDOW as f64) as usize;
                    let n = deep.min(TOKENS - talk.done);
                    let right = (1..n).take_while(|_| choice.unit() < 0.5).count();
                    window(model, sampling, &mut [(&mut talk, n, 1 + right)])?;
                    accepted[1 + right] += 1;
                }
                let temperature = sampling.temperature;
                let what = format!("{format} past={len} temperature={temperature}");
                assert_ended(model, &talk, &end, &what)?;
                assert!(accepted[1..].iter().all(|&n| n > 0));
                let mut kinds = end.known.clone();
                kinds.sort_unstable();
                kinds.dedup();
                println!(
                    "GENERATES {what}: windows by accepted tokens {:?}, {} different tokens",
                    &accepted[1..],
                    kinds.len()
                );
            }
            Ok(())
        })?;
    }
    Ok(())
}

/// Reads the next chunk of `rest`. Gives the first token after the last one.
fn read(
    model: &mut Model<'_>,
    sampling: &Sampling,
    talk: &mut Talk,
    rest: &mut &[u32],
) -> Result<()> {
    match model.read(rest, &mut talk.session, sampling, &mut talk.random)? {
        Progress::Read(n) => *rest = &rest[n..],
        Progress::Drawn(id) => {
            assert_eq!(id, talk.known[0], "the prompt read another first token");
            *rest = &[];
        }
    }
    Ok(())
}

/// A session of the prompt of `end` that has not read anything.
fn unread(model: &Model<'_>, len: usize, end: &End) -> Result<Talk> {
    Ok(Talk {
        session: model.session(len + end.room)?,
        random: Random::new(SEED),
        known: end.known.clone(),
        done: 0,
    })
}

/// Windows, plain steps and the chunks of a prompt take turns on sessions that also share them.
/// Plain graphs are recorded before the first window and used again after it. Every session ends as
/// one that was alone and only stepped. The made-up model has room for two at a time.
#[test]
#[ignore = "requires CUDA with 9 GB free, and NVRTC"]
fn gpu_windows_and_steps_interleave() -> Result<()> {
    const LENS: [usize; 3] = [300, 2045, 2 * PREFILL_CHUNK + 100];
    let sampling = Sampling::default();
    let s = &sampling;
    let fixture = Fixture::new()?;
    for format in FORMATS {
        fixture.with_kv(format, 2, 4300, 4700, |model| {
            let ends = [
                control(model, s, LENS[0], 32, 19)?,
                control(model, s, LENS[1], 32, 10)?,
                control(model, s, LENS[2], 32, 6)?,
            ];
            let made = |model: &Model<'_>| model.accel.as_ref().is_some_and(|a| a.window.is_some());
            assert!(!made(model), "the controls ran a window");
            let mut a = reopen(model, s, LENS[0], &ends[0])?;
            let mut b = reopen(model, s, LENS[1], &ends[1])?;

            step(model, s, &mut [&mut a, &mut b])?;
            window(model, s, &mut [(&mut a, 4, 2), (&mut b, 1, 1)])?;
            step(model, s, &mut [&mut a, &mut b])?;
            window(model, s, &mut [(&mut b, 4, 4), (&mut a, 3, 1)])?;
            step(model, s, &mut [&mut b, &mut a])?;
            window(model, s, &mut [(&mut a, 2, 2), (&mut b, 4, 2)])?;
            assert_ended(
                model,
                &b,
                &ends[1],
                &format!("{format} prompt of {}", LENS[1]),
            )?;
            drop(b);

            let mut c = unread(model, LENS[2], &ends[2])?;
            let long = prompt(LENS[2]);
            let mut rest = &long[..];
            read(model, s, &mut c, &mut rest)?;
            window(model, s, &mut [(&mut a, 4, 3)])?;
            step(model, s, &mut [&mut a])?;
            read(model, s, &mut c, &mut rest)?;
            step(model, s, &mut [&mut a])?;
            window(model, s, &mut [(&mut a, 4, 1)])?;
            read(model, s, &mut c, &mut rest)?;
            assert!(rest.is_empty(), "the prompt has three chunks");
            step(model, s, &mut [&mut a, &mut c])?;
            window(model, s, &mut [(&mut c, 4, 3), (&mut a, 3, 2)])?;
            step(model, s, &mut [&mut c, &mut a])?;
            window(model, s, &mut [(&mut a, 1, 1), (&mut c, 2, 1)])?;
            assert_ended(
                model,
                &a,
                &ends[0],
                &format!("{format} prompt of {}", LENS[0]),
            )?;
            assert_ended(
                model,
                &c,
                &ends[2],
                &format!("{format} prompt of {}", LENS[2]),
            )?;
            println!("INTERLEAVE OK {format} prompts={LENS:?}");
            Ok(())
        })?;
    }
    Ok(())
}

/// The first thing a model does after a short prompt is a window. Then a long prompt waits for its
/// next chunk, whose upload lies in the workspace, while the recorded window runs again.
#[test]
#[ignore = "requires CUDA with 9 GB free, and NVRTC"]
fn gpu_a_window_before_any_step_leaves_a_waiting_chunk_alone() -> Result<()> {
    const LENS: [usize; 2] = [38, 2 * PREFILL_CHUNK + 100];
    let sampling = Sampling::default();
    let s = &sampling;
    let fixture = Fixture::new()?;
    // On a model of its own: the controls step.
    let ends = fixture.with(2, 4300, 4600, |model| {
        let short = control(model, s, LENS[0], 32, 10)?;
        Ok([short, control(model, s, LENS[1], 32, 2)?])
    })?;
    fixture.with(2, 4300, 4600, |model| {
        let mut a = reopen(model, s, LENS[0], &ends[0])?;
        assert!(model.accel.as_ref().is_some_and(|a| a.held.is_none()));
        window(model, s, &mut [(&mut a, 4, 2)])?;
        assert!(model.step_logits(0).is_err(), "no plain step has run");
        let mut b = unread(model, LENS[1], &ends[1])?;
        let long = prompt(LENS[1]);
        let mut rest = &long[..];
        while !rest.is_empty() {
            read(model, s, &mut b, &mut rest)?;
            window(model, s, &mut [(&mut a, 4, 2)])?;
        }
        step(model, s, &mut [&mut b])?;
        // What a plain step leaves for later lies there too.
        let logits = model.step_logits(0)?;
        window(model, s, &mut [(&mut a, 4, 2)])?;
        assert!(model.step_logits(0)? == logits, "a window wrote over them");
        step(model, s, &mut [&mut b])?;
        assert_ended(model, &a, &ends[0], "the session with windows")?;
        assert_ended(model, &b, &ends[1], "the prompt in between")?;
        println!("WAITING CHUNK OK");
        Ok(())
    })
}

/// An error is the business of the session it belongs to. A feed that is refused leaves its
/// session as it was. A window that fails leaves the sessions in it broken.
#[test]
#[ignore = "requires CUDA with 9 GB free, and NVRTC"]
fn gpu_window_errors_stay_with_their_session() -> Result<()> {
    const LEN: usize = 38;
    const ROOM: usize = 4;
    const OUTSIDE: u32 = VOCAB as u32;
    let sampling = Sampling::default();
    let s = &sampling;
    let text = |out: &Result<Vec<u32>>| out.as_ref().expect_err("an error").to_string();
    Fixture::new()?.with(2, 256, 512, |model| {
        let two = control(model, s, LEN, ROOM, 2)?;
        let four = control(model, s, LEN, ROOM, 4)?;
        let t = four.known.clone();
        // What a good session feeds: two tokens are right, and it ends as `two`.
        let good = [t[0], t[1], other(t[2])];
        // Feeds `tokens` to `bad` beside a good session, before it or after it. Gives the error.
        let beside = |model: &mut Model<'_>, bad: &mut Talk, tokens: &[u32], after: bool| {
            let mut fine = reopen(model, s, LEN, &two)?;
            let mut parts = [(&mut fine, &good[..]), (&mut *bad, tokens)];
            if !after {
                parts.reverse();
            }
            let mut out = feed(model, s, &mut parts);
            let (mine, its) = (usize::from(!after), usize::from(after));
            assert_eq!(out[mine].as_ref().expect("the good one"), &t[1..3]);
            fine.done = 2;
            assert_ended(model, &fine, &two, "beside an error")?;
            Result::Ok(text(&out.remove(its)))
        };

        // The first token of these would do every time.
        let mut bad = reopen(model, s, LEN, &four)?;
        let before = State::of(model, &bad.session)?;
        let random = format!("{:?}", bad.random);
        let refused: [(&[u32], &str); 3] = [
            (
                &[],
                "a window has 1 to 4 tokens and there is room for 4, not 0",
            ),
            (
                &t[..5],
                "a window has 1 to 4 tokens and there is room for 4, not 5",
            ),
            (&[t[0], t[1], OUTSIDE], "outside vocabulary"),
        ];
        for (tokens, want) in refused {
            for after in [false, true] {
                let error = beside(model, &mut bad, tokens, after)?;
                println!("REFUSED after={after}: {error}");
                assert!(error.contains(want), "{want}: {error}");
                assert!(!bad.session.broken, "{want}");
                assert_eq!(format!("{:?}", bad.random), random, "{want}");
                State::of(model, &bad.session)?.assert_is(&before, want);
            }
        }
        // It reads on, up to its last place. Then there is no room, for one or for four.
        window(model, s, &mut [(&mut bad, 4, 4)])?;
        assert_ended(model, &bad, &four, "a window that fills the session")?;
        let error = beside(model, &mut bad, &t[4..5], false)?;
        println!("REFUSED {error}");
        assert!(error.contains("room for 0, not 1"), "{error}");
        assert!(!bad.session.broken);
        State::of(model, &bad.session)?.assert_is(&four.state, "a full session");
        drop(bad);
        let mut short = reopen(model, s, LEN, &four)?;
        step(model, s, &mut [&mut short])?;
        let before = State::of(model, &short.session)?;
        let error = beside(model, &mut short, &t[1..5], true)?;
        println!("REFUSED {error}");
        assert!(error.contains("room for 3, not 4"), "{error}");
        assert!(!short.session.broken);
        State::of(model, &short.session)?.assert_is(&before, "one place short");
        window(model, s, &mut [(&mut short, 3, 3)])?;
        assert_ended(model, &short, &four, "the last three places")?;
        drop(short);

        // The second row of a session gives no numbers: that session breaks alone.
        for (after, row) in [(false, 1), (true, 4)] {
            let mut bad = reopen(model, s, LEN, &four)?;
            held(model).poke = Poke::FailDraw(row);
            assert_eq!(beside(model, &mut bad, &t[..3], after)?, "poked");
            held(model).poke = Poke::Nothing;
            assert!(bad.session.broken);
            println!("FAILED a draw, after={after}: only its session is broken");
        }
        // A session cannot count its tokens after the commit: it breaks alone.
        for after in [false, true] {
            let mut bad = reopen(model, s, LEN, &four)?;
            held(model).poke = Poke::FailSettle(bad.session.serial);
            assert_eq!(beside(model, &mut bad, &t[..3], after)?, "poked");
            held(model).poke = Poke::Nothing;
            assert!(bad.session.broken);
            println!("FAILED to settle, after={after}: only its session is broken");
        }
        // The card fails: every session in the window breaks. A refused one keeps its own error.
        for (poke, want) in [
            (Poke::FailWindow, "the window failed: poked"),
            (Poke::FailCommit, "the commit of a window failed: poked"),
        ] {
            let mut bad = reopen(model, s, LEN, &four)?;
            let before = State::of(model, &bad.session)?;
            let grams = format!("{:?}", bad.session.history);
            {
                let mut first = reopen(model, s, LEN, &two)?;
                held(model).poke = poke;
                let out = feed(model, s, &mut [(&mut first, &good), (&mut bad, &[])]);
                held(model).poke = Poke::Nothing;
                assert_eq!(text(&out[0]), want);
                assert!(text(&out[1]).contains("a window has 1 to 4 tokens"));
                assert!(first.session.broken && !bad.session.broken);
                State::of(model, &bad.session)?.assert_is(&before, want);
            }
            let mut last = reopen(model, s, LEN, &two)?;
            held(model).poke = poke;
            let out = feed(model, s, &mut [(&mut bad, &good), (&mut last, &good)]);
            held(model).poke = Poke::Nothing;
            assert_eq!([text(&out[0]), text(&out[1])], [want, want]);
            for talk in [&mut bad, &mut last] {
                assert!(talk.session.broken, "{want}");
                // Neither drafts nor accepted tokens count.
                assert_eq!(format!("{:?}", talk.session.history), grams);
                let again = feed(model, s, &mut [(talk, &good)]).remove(0);
                assert!(text(&again).contains("the session failed before"));
            }
            println!("FAILED {want}");
        }

        // Row by row, without the resident path: a refused feed changes nothing there either,
        // though its first rows would do and the drafts are right.
        let accel = model.accel.take();
        let end = control(model, s, LEN, 2, 2)?;
        let t = end.known.clone();
        let mut talk = reopen(model, s, LEN, &end)?;
        let before = State::of(model, &talk.session)?;
        for (tokens, want) in [
            (&[][..], "a window has 1 to 4 tokens"),
            (&[t[0], OUTSIDE], "outside vocabulary"),
            (&t[..3], "room for 2, not 3"),
            (&[t[0], t[1], t[2], 0, 0], "a window has 1 to 4 tokens"),
        ] {
            let random = format!("{:?}", talk.random);
            let out = feed(model, s, &mut [(&mut talk, tokens)]).remove(0);
            println!("ALONE {out:?}");
            assert!(text(&out).contains(want), "{want}: {}", text(&out));
            assert!(!talk.session.broken);
            assert_eq!(format!("{:?}", talk.random), random);
            State::of(model, &talk.session)?.assert_is(&before, "alone");
        }
        window(model, s, &mut [(&mut talk, 2, 2)])?;
        assert_ended(model, &talk, &end, "alone")?;
        model.accel = accel;
        Ok(())
    })
}

/// A window maps the KV pages of all its rows. They go back with the session, right after it too,
/// and the next session in the same memory is not disturbed.
#[test]
#[ignore = "requires CUDA with 9 GB free, and NVRTC"]
fn gpu_a_session_dropped_after_a_window_returns_its_pages() -> Result<()> {
    // The third row of a window is the first one in a new page of every array.
    const LEN: usize = 2046;
    let sampling = Sampling::default();
    let s = &sampling;
    Fixture::new()?.with(2, 2100, 4200, |model| {
        let mapped = |model: &Model<'_>| model.kv_pages()[0];
        let end = control(model, s, LEN, 8, 1)?;
        assert_eq!(model.kv_pages()[..2], [0, 0]);
        for i in 0..3 {
            let mut talk = reopen(model, s, LEN, &end)?;
            let read = mapped(model);
            let aside = model.kv_pages()[1];
            window(model, s, &mut [(&mut talk, 4, 1)])?;
            let after = mapped(model);
            assert!(
                after > read,
                "{after} pages after {read}: no new page to give back"
            );
            // From those of the session, not from what others could have.
            assert_eq!(model.kv_pages()[1], aside);
            if i == 0 {
                drop(talk);
            } else {
                // The memory of the session before this one.
                assert_ended(model, &talk, &end, "in used memory")?;
                drop(talk);
            }
            assert_eq!(model.kv_pages()[..2], [0, 0], "round {i}");
            println!(
                "PAGES read={read} after the window={after} dropped={}",
                mapped(model)
            );
        }
        Ok(())
    })
}

/// The hidden row of a position does not depend on the window that read it. The MTP layer goes on
/// from these rows.
#[test]
#[ignore = "requires CUDA with 9 GB free, and NVRTC"]
fn gpu_window_hidden_rows_are_those_of_single_rows() -> Result<()> {
    const ROW: usize = 8192;
    const LENS: [usize; 2] = [254, 2046];
    let sampling = Sampling::default();
    let s = &sampling;
    let fixture = Fixture::new()?;
    for format in FORMATS {
        fixture.with_kv(format, 2, 2100, 4200, |model| {
            assert!(model.window_hidden().is_err(), "no window has run");
            // Every position in a window of its own.
            let mut single = Vec::new();
            let mut ends = Vec::new();
            for len in LENS {
                let end = control(model, s, len, 8, 4)?;
                let mut talk = reopen(model, s, len, &end)?;
                for _ in 0..4 {
                    window(model, s, &mut [(&mut talk, 1, 1)])?;
                    let row = model.window_hidden()?.slice(..ROW);
                    single.push(model.stream.clone_dtoh(&row)?);
                }
                ends.push(end);
            }
            for (at, a) in single.iter().enumerate() {
                assert!(single[..at].iter().all(|b| a != b), "two rows are alike");
            }
            // Three and four rows, some of them after a wrong draft, whose values do not count.
            let mut a = reopen(model, s, LENS[0], &ends[0])?;
            let mut b = reopen(model, s, LENS[1], &ends[1])?;
            window(model, s, &mut [(&mut a, 3, 2), (&mut b, 4, 4)])?;
            let rows = model.window_hidden()?.slice(..7 * ROW);
            let rows = model.stream.clone_dtoh(&rows)?;
            for (row, want) in [(0, 0), (1, 1), (3, 4), (4, 5), (5, 6), (6, 7)] {
                let same = rows[row * ROW..][..ROW] == single[want];
                assert!(same, "{format}: row {row} differs from single row {want}");
            }
            assert!(
                rows[2 * ROW..][..ROW] != single[2],
                "a wrong token, the same row"
            );
            println!("HIDDEN OK {format} prompts={LENS:?}");
            Ok(())
        })?;
    }
    Ok(())
}

/// Without a window, no kernel of windows is compiled and none of their buffers is made.
#[test]
#[ignore = "requires CUDA with 9 GB free, and NVRTC"]
fn gpu_plain_steps_make_nothing_for_windows() -> Result<()> {
    let sampling = Sampling::default();
    let s = &sampling;
    let made = |model: &Model<'_>| {
        let [delta, qsa] = model.attention.windows_compiled();
        let buffers = model.accel.as_ref().is_some_and(|a| a.window.is_some());
        [buffers, delta, qsa, model.ple.window_compiled()]
    };
    Fixture::new()?.with(2, 2200, 4400, |model| {
        let mut end = control(model, s, 2100, 8, 4)?;
        let mut a = reopen(model, s, 2100, &end)?;
        let tokens = end.known[..3].to_vec();
        let out = {
            let (session, random) = (&mut a.session, &mut a.random);
            let feed = Feed {
                session,
                tokens: &tokens,
                sampling: s,
                random,
            };
            model.step(&mut [feed]).remove(0)?
        };
        assert_eq!(out, end.known[1..4]);
        a.done = 3;
        assert_eq!(made(model), [false; 4]);
        println!("PLAIN made [buffers, delta, qsa, ple] {:?}", made(model));
        window(model, s, &mut [(&mut a, 1, 1)])?;
        assert_eq!(made(model), [true; 4]);
        println!("A WINDOW made {:?}", made(model));
        end.known.truncate(5);
        assert_ended(model, &a, &end, "steps of three rows, then a window")
    })
}

/// Prints what a window costs. Run it alone, with `--release --nocapture`.
#[test]
#[ignore = "a measurement: requires CUDA with 9 GB free, and NVRTC"]
fn gpu_window_times() -> Result<()> {
    const ROUNDS: usize = 60;
    // One round more records the graphs.
    const STEPS: usize = (ROUNDS + 1) * MAX_WINDOW;
    let ms = |mut times: Vec<Duration>| -> f64 {
        times.remove(0);
        times.sort_unstable();
        times[times.len() / 2].as_secs_f64() * 1e3
    };
    let free = || -> Result<usize> { Ok(cudarc::driver::result::mem_get_info()?.0) };
    let mib = |bytes: usize| bytes as f64 / (1 << 20) as f64;
    let sampling = Sampling::default();
    let s = &sampling;
    let fixture = Fixture::new()?;
    for format in FORMATS {
        fixture.with_kv(format, 2, 2100 + STEPS, 2 * (2100 + STEPS), |model| {
            for past in [300, 2100] {
                let end = control(model, s, past, STEPS, STEPS)?;
                if past == 300 {
                    let before = free()?;
                    make_held(model);
                    println!(
                        "TIMES {format} buffers of windows: {:.1} MiB in arrays, {:.1} MiB less \
                         free on the card",
                        mib(held(model).device_bytes()),
                        mib(before - free()?)
                    );
                }
                // The memory of the card goes in units of 2 MiB.
                for n in 1..=MAX_WINDOW {
                    if past != 300 {
                        break;
                    }
                    // The window alone, then the same one from the cache, and its commit.
                    let mut used = [0; 2];
                    for (used, poke) in used.iter_mut().zip([Poke::FailWindow, Poke::Nothing]) {
                        let mut talk = reopen(model, s, past, &end)?;
                        held(model).poke = poke;
                        let before = free()?;
                        let tokens = window_of(&talk, n, n);
                        let out = feed(model, s, &mut [(&mut talk, &tokens)]).remove(0);
                        *used = before.saturating_sub(free()?);
                        assert_eq!(out.is_ok(), poke == Poke::Nothing);
                    }
                    println!(
                        "TIMES {format} graphs of {n} rows{}: step {:.1} MiB, commit {:.1} MiB",
                        if n == 1 { ", with the kernels" } else { "" },
                        mib(used[0]),
                        mib(used[1])
                    );
                }
                for (sessions, n) in [(1, 1), (1, 2), (1, 3), (1, 4), (2, 4)] {
                    let open = |model: &mut Model<'_>| -> Result<Vec<Talk>> {
                        (0..sessions)
                            .map(|_| reopen(model, s, past, &end))
                            .collect()
                    };
                    let mut talks = open(model)?;
                    let mut plain = Vec::new();
                    for _ in 0..=ROUNDS {
                        let started = Instant::now();
                        let mut feeds: Vec<_> = (talks.iter_mut())
                            .map(|t| Feed {
                                session: &mut t.session,
                                tokens: &t.known[t.done..t.done + n],
                                sampling: s,
                                random: &mut t.random,
                            })
                            .collect();
                        for drawn in model.step(&mut feeds) {
                            drawn?;
                        }
                        plain.push(started.elapsed());
                        talks.iter_mut().for_each(|t| t.done += n);
                    }
                    drop(talks);
                    let plain = ms(plain);
                    // Rounds that wait for the commit, then rounds that do not. The whole time of
                    // the latter ends when the card is done.
                    let mut lines = Vec::new();
                    for wait in [true, false] {
                        let mut talks = open(model)?;
                        let mut parts = [const { Vec::new() }; 4];
                        let mut all = Instant::now();
                        for round in 0..=ROUNDS {
                            if round == 1 {
                                model.synchronize()?;
                                all = Instant::now();
                            }
                            held(model).wait = wait;
                            let before = held(model).times;
                            let started = Instant::now();
                            let mut feeds: Vec<_> =
                                talks.iter_mut().map(|t| (t, n, n)).collect();
                            window(model, s, &mut feeds)?;
                            parts[3].push(started.elapsed());
                            for (i, before) in before.into_iter().enumerate() {
                                parts[i].push(held(model).times[i] - before);
                            }
                        }
                        model.synchronize()?;
                        let mean = all.elapsed().as_secs_f64() * 1e3 / ROUNDS as f64;
                        let [step, draw, commit, round] = parts.map(ms);
                        lines.push(format!(
                            "window={step:.3} draw={draw:.3} commit={commit:.3} round={round:.3} \
                             mean of all={mean:.3}"
                        ));
                    }
                    held(model).wait = true;
                    println!(
                        "TIMES {format} past={past} sessions={sessions} n={n} ms: plain={plain:.3} | \
                         waits for the commit: {} | does not: {}",
                        lines[0], lines[1]
                    );
                }
            }
            println!("TIMES {format} recording so far {:?}", model.recording());
            Ok(())
        })?;
    }
    Ok(())
}
