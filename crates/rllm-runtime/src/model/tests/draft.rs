//! Recorded drafts against the MTP layer kernel by kernel, and the MTP layer behind the reads of
//! prompts.
use super::*;
use crate::{
    attention::{RopeViews, rotary, token_words},
    exec::AuxBranch,
    model::mtp::{Guess, MTP_DEPTH, MTP_ROWS, Mtp, MtpFeed, MtpSession},
    step::testing::floats,
};
use cudarc::driver::CudaSlice;
use std::fmt::Write;

const W: usize = 8192;

/// Tokens that no two positions near each other share.
pub(super) fn ids(first: usize, n: usize) -> Vec<u32> {
    let id = |i: usize| (i as u32).wrapping_mul(7919).wrapping_add(17) % VOCAB as u32;
    (first..first + n).map(id).collect()
}

pub(super) fn rows(
    model: &Model<'_>,
    x: &CudaSlice<u16>,
    at: usize,
    n: usize,
) -> Result<CudaSlice<u16>> {
    Ok(model.stream.clone_dtod(&x.slice(at * W..(at + n) * W))?)
}

/// All that the digest of the cache covers, by name.
pub(super) fn state(
    model: &Model<'_>,
    session: &MtpSession,
) -> Result<Vec<(&'static str, Vec<u8>)>> {
    let (s, c) = (&model.stream, &session.cache);
    let (n, (words, beside)) = (c.past, token_words(c.format));
    // A group of the index has so many tokens, and its key so many values.
    let t = &model.manifest.config.text_config;
    let group = t.indexer_compress_ratio as usize;
    let key = (t.indexer_kv_heads * t.indexer_head_dim) as usize;
    let mut all = vec![
        ("keys", kv::bytes(s, &c.keys.slice(..n * words))?),
        ("values", kv::bytes(s, &c.values.slice(..n * words))?),
        (
            "index",
            kv::bytes(s, &c.compressed.slice(..n.div_ceil(group) * key))?,
        ),
        ("tail", kv::bytes(s, &c.tail)?),
    ];
    if let Some(array) = &c.beside {
        all.push(("beside", kv::bytes(s, &array.slice(..n * beside))?));
    }
    Ok(all)
}

pub(super) fn assert_same(
    model: &Model<'_>,
    got: &MtpSession,
    want: &MtpSession,
    what: &str,
) -> Result<()> {
    assert_eq!(got.cache.past, want.cache.past, "{what}");
    for ((name, a), (_, b)) in state(model, got)?.iter().zip(&state(model, want)?) {
        let differ = a.iter().zip(b).position(|(a, b)| a != b);
        assert_eq!((a.len(), differ), (b.len(), None), "{what}: {name}");
    }
    Ok(())
}

/// Reads positions `0..to` in chunks, kernel by kernel, or as behind a prompt.
fn read(
    mtp: &mut Mtp,
    model: &mut Model<'_>,
    session: &mut MtpSession,
    x: &CudaSlice<u16>,
    to: usize,
    behind: bool,
) -> Result<()> {
    for at in (0..to).step_by(PREFILL_CHUNK) {
        let n = (to - at).min(PREFILL_CHUNK);
        let hidden = rows(model, x, at, n)?;
        if !behind {
            mtp.read_chunk(model, session, &ids(at, n), &hidden, at)?;
            continue;
        }
        if n <= MTP_ROWS {
            // No chunk, and no wait for others here.
            mtp.keep(model, session, &hidden.slice(..), &ids(at, n))?;
            mtp.catch_up(model, &mut [&mut *session], 0)?;
            continue;
        }
        let (cos, sin) = rotary(at, n, model.attention.theta);
        let (cos, sin) = (
            model.stream.clone_htod(&cos)?,
            model.stream.clone_htod(&sin)?,
        );
        let rope = RopeViews {
            cos: cos.slice(..),
            sin: sin.slice(..),
            past: at,
            len: n,
        };
        let _guard = model.workspace.enter();
        let mut accel = model.accel.take().expect("resident");
        let aux: &mut AuxBranch = &mut accel.aux_branch;
        let read = mtp.follow_chunk(model, aux, session, &ids(at, n), &hidden, &rope);
        model.accel = Some(accel);
        read?;
    }
    Ok(())
}

/// One session of a case below: its settled positions before the draft, then what it reads and
/// guesses.
#[derive(Debug, Clone, Copy)]
struct Talk {
    past: usize,
    rows: usize,
    depth: usize,
}

/// The ids and the last rows of streams of a draft, kernel by kernel.
fn by_kernels(
    mtp: &mut Mtp,
    model: &mut Model<'_>,
    session: &mut MtpSession,
    x: &CudaSlice<u16>,
    talk: Talk,
) -> Result<Vec<(u32, Vec<u16>)>> {
    let hidden = rows(model, x, talk.past, talk.rows)?;
    let tokens = ids(talk.past, talk.rows);
    let step = mtp.read_step(model, session, &tokens, &hidden, false)?;
    let mut row = mtp.last_row(model, step.multi_out)?;
    let mut out = Vec::new();
    loop {
        let (_, logits) = mtp.head(model, &row)?;
        let logits = floats(&model.stream, &*logits)?;
        let best = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let id = logits.iter().position(|&v| v == best).expect("logits") as u32;
        out.push((id, model.stream.clone_dtoh(&*row)?));
        if out.len() == talk.depth {
            return Ok(out);
        }
        row = mtp.draft_step(model, session, id, &row, false)?.multi_out;
    }
}

/// The recorded graph gives the ids, the streams and the state that the kernels give one by one:
/// for every number of rows and every depth, next to other sessions and alone, over the steps of the
/// attention kernels at 256 tokens, of the budget at 2,048 and of the scores at 1,024 groups.
#[test]
#[ignore = "requires CUDA with 10 GB free and NVRTC"]
fn gpu_mtp_recorded_drafts_have_the_bits_of_single_kernels() -> Result<()> {
    const CAPACITY: usize = 4_200;
    const PAST: [usize; 15] = [
        38, 40, 41, 253, 254, 255, 256, 257, 2_045, 2_046, 2_047, 2_048, 2_049, 4_098, 4_101,
    ];
    let mut cases: Vec<Vec<Talk>> = Vec::new();
    for past in PAST {
        for rows in 1..=MTP_ROWS {
            cases.extend((1..=MTP_DEPTH).map(|depth| vec![Talk { past, rows, depth }]));
        }
    }
    let mut choice = Random::new(5);
    let mut below = |n: usize| (choice.unit() * n as f64) as usize;
    for sessions in 2..=4 {
        for _ in 0..12 {
            let talk = |_| Talk {
                past: PAST[below(PAST.len())],
                rows: 1 + below(MTP_ROWS),
                depth: 1 + below(MTP_DEPTH),
            };
            cases.push((0..sessions).map(talk).collect());
        }
    }
    // As many rows as a step can have, at one depth, and the least.
    for rows in [MTP_ROWS, 1] {
        let of = |past| Talk {
            past,
            rows,
            depth: 3,
        };
        cases.push([254, 40, 4_101, 2_046].map(of).to_vec());
    }
    let strides = against_kernels(&cases, CAPACITY, &FORMATS)?;
    assert!(strides.iter().all(|&s| s <= 8_192), "{strides:?}");
    Ok(())
}

/// The same for sessions of a capacity past 32,768 positions: a draft of several sessions takes
/// the regime of the longest that the layer holds, whose selection runs in slices
/// (`select_slices`), and so does a row that far itself. Short rows beside it are scored with room
/// for more groups than they have, and keep their bits. 34,000 positions take some 2 GB of the card
/// beside the model and noise for every position.
#[test]
#[ignore = "requires CUDA with 10 GB free and NVRTC"]
fn gpu_mtp_long_sessions_select_in_slices_with_the_bits_of_single_kernels() -> Result<()> {
    const CAPACITY: usize = 34_000;
    let talk = |past, rows, depth| Talk { past, rows, depth };
    let mut cases: Vec<Vec<Talk>> = Vec::new();
    for past in [40, 2_049, 33_990] {
        for rows in [1, MTP_ROWS] {
            cases.push(vec![talk(past, rows, MTP_DEPTH)]);
        }
    }
    cases.push(vec![talk(40, 1, 3), talk(2_049, MTP_ROWS, 1)]);
    cases.push(vec![
        talk(254, 2, 2),
        talk(33_990, 1, 3),
        talk(40, MTP_ROWS, 1),
    ]);
    let strides = against_kernels(&cases, CAPACITY, &[&FP8])?;
    println!("SLICES: strides of the regimes {strides:?}");
    assert!(strides.iter().any(|&s| s > 8_192), "{strides:?}");
    Ok(())
}

/// Runs every case of sessions at `capacity` drafted together against each session kernel by
/// kernel, and gives the strides of the regimes that the drafts took.
fn against_kernels(
    cases: &[Vec<Talk>],
    capacity: usize,
    formats: &[&'static KvFormat],
) -> Result<Vec<usize>> {
    let mut strides = std::collections::BTreeSet::new();
    let fixture = Fixture::new()?;
    for &format in formats {
        fixture.with_kv(format, 1, capacity, capacity, |model| {
            let mut mtp = testing::mtp(model, capacity, 8, format)?;
            let x = noise(&model.stream, capacity * W, 2100)?;
            let mut seen = std::collections::HashSet::new();
            for case in cases {
                let mut fast = Vec::new();
                let mut want = Vec::new();
                for &talk in case {
                    let mut a = mtp.session(model, capacity)?;
                    let mut b = mtp.session(model, capacity)?;
                    read(&mut mtp, model, &mut a, &x, talk.past, true)?;
                    read(&mut mtp, model, &mut b, &x, talk.past, false)?;
                    if seen.insert(talk.past) {
                        let what = format!("{format}: a prompt of {} rows", talk.past);
                        assert_same(model, &a, &b, &what)?;
                    }
                    want.push((by_kernels(&mut mtp, model, &mut b, &x, talk)?, b));
                    let hidden = x.slice(talk.past * W..(talk.past + talk.rows) * W);
                    mtp.keep(model, &mut a, &hidden, &ids(talk.past, talk.rows))?;
                    fast.push(a);
                }
                let mut feeds: Vec<_> = (fast.iter_mut().zip(case))
                    .map(|(session, talk)| Guess {
                        session,
                        depth: talk.depth,
                    })
                    .collect();
                let got = mtp.guess(model, &mut feeds);
                drop(feeds);
                let mut order: Vec<usize> = (0..case.len()).collect();
                order.sort_by_key(|&i| std::cmp::Reverse(case[i].depth));
                for (i, (got, talk)) in got.into_iter().zip(case).enumerate() {
                    let what = format!("{format} {case:?}, session {i}");
                    let (want, session) = &want[i];
                    let ids: Vec<u32> = want.iter().map(|(id, _)| *id).collect();
                    assert_eq!(got?, ids, "{what}: ids");
                    let g = order.iter().position(|&j| j == i).expect("in order");
                    for (step, (_, streams)) in want.iter().enumerate().take(talk.depth) {
                        let got = mtp.last_streams(model, step, g)?;
                        assert!(got == *streams, "{what}: streams of step {step}");
                    }
                    assert_same(model, &fast[i], session, &what)?;
                }
            }
            println!(
                "RECORDED {format}: {} cases as kernel by kernel, {} graphs in {:?}",
                cases.len(),
                mtp.graphs()[0],
                mtp.recording()
            );
            for (_, _, regime) in mtp.shapes() {
                let stride = regime.split("stride: ").nth(1).and_then(|s| {
                    let digits = s.split(|c: char| !c.is_ascii_digit()).next()?;
                    digits.parse::<usize>().ok()
                });
                strides.insert(stride.expect("a stride in the regime"));
            }
            Ok(())
        })?;
    }
    Ok(strides.into_iter().collect())
}

/// Rows that wait are read in any portions: many at once, some of them, with or without a draft.
/// The state is that of rows read one by one.
#[test]
#[ignore = "requires CUDA with 10 GB free and NVRTC"]
fn gpu_mtp_catches_up_with_waiting_rows() -> Result<()> {
    const CAPACITY: usize = 2_200;
    let fixture = Fixture::new()?;
    for format in FORMATS {
        fixture.with_kv(format, 1, CAPACITY, CAPACITY, |model| {
            let mut mtp = testing::mtp(model, CAPACITY, 4, format)?;
            let x = noise(&model.stream, CAPACITY * W, 2200)?;
            for (past, waiting) in [([39, 250], [16, 11]), ([2_041, 7], [13, 5])] {
                let mut open = |past| -> Result<[MtpSession; 2]> {
                    let mut pair = [mtp.session(model, CAPACITY)?, mtp.session(model, CAPACITY)?];
                    for session in &mut pair {
                        read(&mut mtp, model, session, &x, past, false)?;
                    }
                    Ok(pair)
                };
                let [mut a, mut one_a] = open(past[0])?;
                let [mut b, mut one_b] = open(past[1])?;
                for (session, past, n) in [(&mut a, past[0], waiting[0]), (&mut b, past[1], 5)] {
                    let hidden = x.slice(past * W..(past + n) * W);
                    // The token after the last row comes later.
                    mtp.keep(model, session, &hidden, &ids(past, n - 1))?;
                }
                let refused = mtp.guess(
                    model,
                    &mut [Guess {
                        session: &mut a,
                        depth: 1,
                    }],
                );
                let refused = refused[0].as_ref().expect_err("no token to go on from");
                assert!(refused.to_string().contains("goes on from"), "{refused}");
                mtp.catch_up(model, &mut [&mut b], 0)?;
                assert_eq!((b.cache.past, b.waiting.rows), (past[1] + 4, 1));
                b.follow(ids(past[1] + 4, 1)[0]);
                let more = past[1] + 5..past[1] + waiting[1].max(6);
                let hidden = x.slice(more.start * W..more.end * W);
                mtp.keep(model, &mut b, &hidden, &ids(more.start, more.len()))?;
                a.follow(ids(past[0] + waiting[0] - 1, 1)[0]);
                let guess = |session, depth| Guess { session, depth };
                let mut feeds = [guess(&mut a, 2), guess(&mut b, 3)];
                let got = mtp.guess(model, &mut feeds);
                for (session, one, got) in [(&a, &mut one_a, &got[0]), (&b, &mut one_b, &got[1])] {
                    let (from, to) = (one.cache.past, session.cache.past);
                    assert_eq!(session.waiting.rows, 0);
                    for at in from..to - 1 {
                        let hidden = rows(model, &x, at, 1)?;
                        mtp.read_step(model, one, &ids(at, 1), &hidden, false)?;
                    }
                    let got = got.as_ref().expect("a guess");
                    let (rows, depth) = (1, got.len());
                    let last = Talk {
                        past: to - 1,
                        rows,
                        depth,
                    };
                    let want = by_kernels(&mut mtp, model, one, &x, last)?;
                    let want: Vec<u32> = want.into_iter().map(|(id, _)| id).collect();
                    let what = format!("{format} {from}..{to}");
                    assert_eq!(*got, want, "{what}");
                    assert_same(model, session, one, &what)?;
                    println!("CAUGHT UP {what}");
                }
            }
            Ok(())
        })?;
    }
    Ok(())
}

pub(super) fn prompt(len: usize) -> Vec<u32> {
    (0..len as u64)
        .map(|i| (i * i * 7919 % VOCAB as u64) as u32)
        .collect()
}

/// Reads `tokens` into both sessions and gives the first token of the answer.
pub(super) fn follow(
    mtp: &mut Mtp,
    model: &mut Model<'_>,
    (session, drafter): (&mut Session, &mut MtpSession),
    tokens: &[u32],
    sampling: &Sampling,
    random: &mut Random,
) -> Result<u32> {
    let mut rest = tokens;
    loop {
        match model.read_drafting(mtp, drafter, rest, session, sampling, random)? {
            Progress::Read(n) => rest = &rest[n..],
            Progress::Drawn(id) => return Ok(id),
        }
    }
}

/// What the MTP layer reads kernel by kernel for a prompt whose chunks gave `hidden`, up to the row
/// that waits for the first drawn token. The last row of a chunk is read in front of the next one.
pub(super) fn read_prompt(
    mtp: &mut Mtp,
    model: &mut Model<'_>,
    session: &mut MtpSession,
    tokens: &[u32],
    hidden: &[Vec<u16>],
) -> Result<()> {
    let all = hidden.concat();
    let mut read = |from: usize, to: usize| -> Result<()> {
        let x = model.stream.clone_htod(&all[from * W..to * W])?;
        mtp.read_step(model, session, &tokens[from + 1..=to], &x, false)?;
        Ok(())
    };
    let (mut at, mut last) = (0, 0);
    for (i, x) in hidden.iter().enumerate() {
        last += x.len() / W - usize::from(i == 0);
        if last - at > MTP_ROWS {
            read(at, last)?;
            at = last;
        }
    }
    // Too few for the kernels of a prompt.
    if last > at {
        read(at, last)?;
    }
    Ok(())
}

/// The MTP layer behind a prompt changes nothing of it, and has read what it reads kernel by kernel
/// from the hidden rows of the last layer. Then a second prompt goes on from the first.
#[test]
#[ignore = "requires CUDA with 10 GB free and NVRTC"]
fn gpu_mtp_follows_a_prompt() -> Result<()> {
    const LENS: [usize; 8] = [1, 2, 5, 6, 300, 2_048, 2_049, 4_399];
    const MORE: [usize; 3] = [1, 7, 2_050];
    let positions = LENS[7] + MORE.iter().sum::<usize>();
    let sampling = Sampling::default();
    let fixture = Fixture::new()?;
    for format in FORMATS {
        // Room beside the session for the one that warms a front up.
        fixture.with_kv(format, 2, positions, positions + PREFILL_CHUNK, |model| {
            model.poison_kv(Some(0x4640_4640));
            let mut mtp = testing::mtp(model, positions, 2, format)?;
            for len in LENS {
                let tokens = prompt(len);
                // Without it, with the hash of the hidden rows after the layers of every chunk.
                let mut random = Random::new(3);
                let mut plain = model.session(positions)?;
                model.probe(true);
                let first = model.prefill_and_draw(&tokens, &mut plain, &sampling, &mut random)?;
                let probed: Vec<String> = model.take_probe().into_iter().map(|p| p.cut).collect();
                model.probe(false);
                let mut ends = vec![(first, model.digest(&plain)?)];
                for more in MORE {
                    let next = &prompt(more);
                    let id = model.prefill_and_draw(next, &mut plain, &sampling, &mut random)?;
                    ends.push((id, model.digest(&plain)?));
                }
                drop(plain);

                let mut random = Random::new(3);
                let mut session = model.session(positions)?;
                let mut drafter = mtp.session(model, positions)?;
                mtp.log = Some(Vec::new());
                let both = (&mut session, &mut drafter);
                let id = follow(&mut mtp, model, both, &tokens, &sampling, &mut random)?;
                assert_eq!((id, model.digest(&session)?), ends[0], "{format} {len}");
                assert_eq!(drafter.settled(), len);
                let hidden = mtp.log.take().expect("logged");
                if len > PREFILL_CHUNK {
                    let hash = |x: &Vec<u16>| {
                        let bytes: Vec<u8> = x.iter().flat_map(|w| w.to_le_bytes()).collect();
                        hex(&Sha256::digest(&bytes))
                    };
                    let logged: Vec<String> = hidden.iter().map(hash).collect();
                    assert_eq!(logged, probed, "{format} {len}: other hidden rows");
                }
                let mut slow = mtp.session(model, positions)?;
                read_prompt(&mut mtp, model, &mut slow, &tokens, &hidden)?;
                // The last row waits alone, or with the few that are no chunk, and then with the
                // last one of the chunk before too.
                let own = (len - 1) % PREFILL_CHUNK + 1;
                let all = own + usize::from(len > PREFILL_CHUNK);
                let few = all <= MTP_ROWS + 1;
                assert_eq!(drafter.waiting.rows, if few { all } else { 1 });
                mtp.catch_up(model, &mut [&mut drafter], 0)?;
                assert_eq!(drafter.waiting.rows, 1);
                assert_same(model, &drafter, &slow, &format!("{format} {len}"))?;
                let last = hidden.last().expect("a chunk");
                let kept = mtp.kept_rows(model, &drafter)?;
                assert!(kept == last[last.len() - W..], "{format} {len}: the row");
                drop(slow);

                for (more, end) in MORE.into_iter().zip(&ends[1..]) {
                    let both = (&mut session, &mut drafter);
                    let next = &prompt(more);
                    let id = follow(&mut mtp, model, both, next, &sampling, &mut random)?;
                    assert_eq!((id, model.digest(&session)?), *end, "{format} {len}+{more}");
                    assert_eq!(drafter.settled(), session.len());
                }
                println!("FOLLOWED {format}: a prompt of {len}, then {MORE:?}");
            }

            // What it cannot follow it refuses, and nothing is read.
            let tokens = prompt(10);
            let mut session = model.session(positions)?;
            let random = &mut Random::new(3);
            model.prefill_and_draw(&tokens, &mut session, &sampling, random)?;
            let mut drafter = mtp.session(model, positions)?;
            let both = (&mut session, &mut drafter);
            let e = follow(&mut mtp, model, both, &tokens, &sampling, random);
            let e = e.expect_err("behind").to_string();
            assert!(e.contains("followed 0 positions, not the 10"), "{e}");
            Ok(())
        })?;
    }
    Ok(())
}

/// What the MTP layer reads of a second prompt is what its kernels read one by one: the row that
/// waited since the first prompt in front of the first chunk of the second one, then every chunk at
/// its own positions.
#[test]
#[ignore = "requires CUDA with 10 GB free and NVRTC"]
fn gpu_mtp_follows_a_second_prompt() -> Result<()> {
    const LEN: usize = 38;
    const CAPACITY: usize = 2_200;
    let sampling = Sampling::default();
    Fixture::new()?.with_kv(&FP8, 1, CAPACITY, CAPACITY, |model| {
        let mut mtp = testing::mtp(model, CAPACITY, 2, &FP8)?;
        for len in [1, 3, 7, 300, 2_050] {
            let (one, two) = (prompt(LEN), ids(5, len));
            let mut random = Random::new(1);
            let mut session = model.session(CAPACITY)?;
            let mut drafter = mtp.session(model, CAPACITY)?;
            mtp.log = Some(Vec::new());
            for tokens in [&one, &two] {
                let both = (&mut session, &mut drafter);
                follow(&mut mtp, model, both, tokens, &sampling, &mut random)?;
            }
            let hidden = mtp.log.take().expect("logged");
            mtp.catch_up(model, &mut [&mut drafter], 0)?;

            let mut slow = mtp.session(model, CAPACITY)?;
            let both = [&one[..], &two].concat();
            read_prompt(&mut mtp, model, &mut slow, &both, &hidden)?;
            assert_same(model, &drafter, &slow, &format!("a second prompt of {len}"))?;
            println!("FOLLOWED a second prompt of {len}");
        }
        Ok(())
    })
}

/// Prints what drafts cost. Run it alone, with `--release --nocapture`.
#[test]
#[ignore = "a measurement: requires CUDA with 10 GB free, and NVRTC"]
fn gpu_mtp_draft_times() -> Result<()> {
    const TIMES: usize = 40;
    let positions = 2_100 + 4 * (TIMES + 2);
    let median = |mut times: Vec<f64>| -> f64 {
        times.sort_unstable_by(f64::total_cmp);
        times[times.len() / 2]
    };
    let fixture = Fixture::new()?;
    for format in FORMATS {
        fixture.with_kv(format, 1, positions, positions, |model| {
            let mut mtp = testing::mtp(model, positions, 4, format)?;
            let x = noise(&model.stream, positions * W, 2300)?;
            for past in [300, 2_100] {
                for (sessions, rows) in [(1, 1), (1, 2), (1, 4), (4, 1), (4, 4)] {
                    let mut line = format!("DRAFT {format} past={past} {sessions}x{rows} rows, ms:");
                    for depth in 1..=3 {
                        let mut open = |n: usize| -> Result<Vec<MtpSession>> {
                            let mut out = Vec::new();
                            for _ in 0..n {
                                let mut session = mtp.session(model, positions)?;
                                read(&mut mtp, model, &mut session, &x, past, true)?;
                                out.push(session);
                            }
                            Ok(out)
                        };
                        let mut all = open(sessions)?;
                        let mut fast = [Vec::new(), Vec::new()];
                        for (headless, times) in fast.iter_mut().enumerate() {
                            for i in 0..TIMES / 2 {
                                for session in &mut all {
                                    let at = session.settled();
                                    let hidden = x.slice(at * W..(at + rows) * W);
                                    mtp.keep(model, session, &hidden, &ids(at, rows))?;
                                }
                                if i == 0 {
                                    mtp.leave_out_the_head(headless == 1);
                                }
                                model.synchronize()?;
                                let started = Instant::now();
                                let mut feeds: Vec<_> = (all.iter_mut())
                                    .map(|session| Guess { session, depth })
                                    .collect();
                                for guess in mtp.guess(model, &mut feeds) {
                                    if headless == 0 {
                                        guess?;
                                    }
                                }
                                if i > 1 {
                                    times.push(started.elapsed().as_secs_f64() * 1e3);
                                }
                            }
                        }
                        mtp.leave_out_the_head(false);
                        drop(all);
                        let mut slow = Vec::new();
                        if sessions == 1 {
                            let mut session = mtp.session(model, positions)?;
                            read(&mut mtp, model, &mut session, &x, past, true)?;
                            for i in 0..8 {
                                let at = session.cache.past;
                                let hidden = self::rows(model, &x, at, rows)?;
                                let feed = MtpFeed {
                                    session: &mut session,
                                    tokens: &ids(at, rows),
                                    hidden: &hidden,
                                };
                                model.synchronize()?;
                                let started = Instant::now();
                                mtp.draft(model, &mut [feed], depth)?;
                                if i > 1 {
                                    slow.push(started.elapsed().as_secs_f64() * 1e3);
                                }
                            }
                        }
                        let [all, body] = fast.map(median);
                        write!(line, " depth {depth}: {all:.3}, head {:.3}", all - body).unwrap();
                        if !slow.is_empty() {
                            write!(line, ", by kernels {:.3}", median(slow)).unwrap();
                        }
                        line.push(';');
                    }
                    println!("{line}");
                }
            }
            let ([graphs, held], [_, pages, buffers]) = (mtp.graphs(), mtp.card_bytes());
            println!(
                "DRAFT {format} bytes: {buffers} in buffers, {pages} in pages, {held} for {graphs} graphs"
            );
            Ok(())
        })?;
    }
    Ok(())
}
