//! Restored prompts against prompts read from the start, on the made-up model of the real shape.
use super::*;
use crate::{
    engine::{Engine, Event, Job, Opened, Taken},
    prefix::{BLOCK, Block, PrefixStore, Snapshot},
};
use std::{cell::RefCell, collections::BTreeMap, time::Instant};

const LARGE: u32 = 0x4640_4640;

/// As `Fixture::with`, once for every KV format. Only the check of time and memory runs in BF16 alone:
/// prefix.sh is the same program in the other formats, on the real model.
fn in_every_format(
    sessions: usize,
    positions: usize,
    tokens: usize,
    f: impl Fn(&mut Model<'_>) -> Result<()>,
) -> Result<()> {
    let fixture = Fixture::new()?;
    for format in FORMATS {
        println!("IN {format}");
        fixture.with_kv(format, sessions, positions, tokens, &f)?;
    }
    Ok(())
}

/// A prompt that differs from others of another seed in every block.
fn tokens(seed: u64, len: usize) -> Vec<u32> {
    (0..len as u64)
        .map(|i| ((i * i * 7919 + seed * 104_729 + i * seed) % VOCAB as u64) as u32)
        .collect()
}

fn cat(parts: &[&[u32]]) -> Vec<u32> {
    parts.concat()
}

/// The state after the prompt, the tokens drawn, and the state after them.
#[derive(Debug, Clone, PartialEq)]
struct Answer {
    read: String,
    tokens: Vec<u32>,
    decoded: String,
}

fn read_all(
    model: &mut Model<'_>,
    session: &mut Session,
    prompt: &[u32],
    random: &mut Random,
) -> Result<u32> {
    let rest = &prompt[session.len()..];
    model.prefill_and_draw(rest, session, &Sampling::default(), random)
}

fn step(
    model: &mut Model<'_>,
    session: &mut Session,
    token: u32,
    random: &mut Random,
) -> Result<u32> {
    let feed = Feed {
        session,
        tokens: &[token],
        sampling: &Sampling::default(),
        random,
    };
    Ok(model.step(&mut [feed]).remove(0)?[0])
}

/// Reads what is left of the prompt of a session and draws `count` tokens.
fn finish(
    model: &mut Model<'_>,
    mut session: Session,
    prompt: &[u32],
    count: usize,
) -> Result<Answer> {
    let mut random = Random::new(3);
    let mut tokens = vec![read_all(model, &mut session, prompt, &mut random)?];
    let read = model.digest(&session)?;
    while tokens.len() < count {
        let last = tokens[tokens.len() - 1];
        tokens.push(step(model, &mut session, last, &mut random)?);
    }
    let decoded = model.digest(&session)?;
    model.close(session);
    Ok(Answer {
        read,
        tokens,
        decoded,
    })
}

/// What the prompt gives without any of this.
fn plain(model: &mut Model<'_>, prompt: &[u32], count: usize) -> Result<Answer> {
    let session = model.session(prompt.len() + count)?;
    finish(model, session, prompt, count)
}

/// The same through the kept prefixes, and how many tokens came from there.
fn kept(
    model: &mut Model<'_>,
    prompt: &[u32],
    shared: Option<usize>,
    count: usize,
) -> Result<(usize, Answer)> {
    let opened = model.open_prompt(prompt, shared, prompt.len() + count)?;
    Ok((opened.cached, finish(model, opened.session, prompt, count)?))
}

/// Opens a prompt that may be restored but that saves nothing.
fn only_restored(
    model: &mut Model<'_>,
    prompt: &[u32],
    capacity: usize,
) -> Result<Opened<Session>> {
    let mut opened = model.open_prompt(prompt, None, capacity)?;
    opened.session.plan.as_mut().expect("a plan").writing = None;
    Ok(opened)
}

/// The bytes that the store has for the longest start of `prompt`.
fn bytes(model: &mut Model<'_>, prompt: &[u32]) -> Option<(Vec<Arc<Block>>, Snapshot)> {
    model.settle_prefixes();
    let store: &mut PrefixStore = &mut model.reuse.as_mut()?.store;
    let mut pending = store.begin(prompt);
    let hit = store.find(&mut pending);
    store.end(pending);
    hit.map(|h| (h.blocks, h.snapshot))
}

fn same(a: &(Vec<Arc<Block>>, Snapshot), b: &(Vec<Arc<Block>>, Snapshot)) -> bool {
    let arrays = |x: &(Vec<Arc<Block>>, Snapshot)| {
        x.0.iter().map(|b| b.arrays().to_vec()).collect::<Vec<_>>()
    };
    a.1 == b.1 && arrays(a) == arrays(b)
}

/// Holds a stream up for a while, so that the host gets far ahead of the card.
pub(super) fn stall(stream: &CudaStream, ms: u64) {
    unsafe extern "C" fn sleep(ms: *mut std::ffi::c_void) {
        std::thread::sleep(Duration::from_millis(ms as u64));
    }
    use cudarc::driver::sys::cuLaunchHostFunc;
    // SAFETY: the function takes the number itself and calls no driver.
    let code = unsafe { cuLaunchHostFunc(stream.cu_stream(), Some(sleep), ms as *mut _) };
    code.result().expect("a host function");
}

fn no_orphans(model: &mut Model<'_>) {
    model.settle_prefixes();
    let stats = model.prefix_stats().expect("prefixes are kept");
    assert_eq!(stats.store.orphans, 0);
    assert_eq!(model.reuse.as_ref().map(|r| r.writers.len()), Some(0));
    assert!(stats.store.bytes <= stats.store.cap);
}

/// The prompt from the start, then from a snapshot at every block boundary in it.
fn from_every_mark(model: &mut Model<'_>, len: usize, count: usize) -> Result<()> {
    let prompt = tokens(1, len);
    model.poison_kv(Some(0));
    let started = Instant::now();
    let want = plain(model, &prompt, count)?;
    let alone = started.elapsed();
    model.poison_kv(Some(LARGE));
    assert_eq!(plain(model, &prompt, count)?, want, "the prompt alone");
    model.keep_prefixes(None)?;
    let last = (len - 1) / BLOCK * BLOCK;
    for mark in (BLOCK..=last).step_by(BLOCK) {
        // A prompt that leaves after `mark` tokens makes the snapshot, itself restored from the
        // one before it.
        let other = cat(&[&prompt[..mark], &[prompt[mark] ^ 1]]);
        model.poison_kv(Some([0, LARGE, 0xffff_ffff][mark / BLOCK % 3]));
        let (cached, _) = kept(model, &other, None, 1)?;
        assert_eq!(cached, mark - BLOCK);
        model.poison_kv(Some([0x7fc0_7fc0, 0, LARGE][mark / BLOCK % 3]));
        let started = Instant::now();
        let opened = only_restored(model, &prompt, len + count)?;
        assert_eq!(opened.cached, mark);
        // The host is done with every copy before the first one starts.
        stall(&model.stream, 100);
        let got = finish(model, opened.session, &prompt, count)?;
        assert_eq!(got, want, "{len} tokens, restored {mark}");
        if mark == last {
            println!(
                "RESTORED {mark} of {len}: {:?} instead of {alone:?}",
                started.elapsed()
            );
        }
    }
    no_orphans(model);
    Ok(())
}

#[test]
#[ignore = "requires CUDA with 9 GB free, and NVRTC"]
fn gpu_prefix_restored_is_bit_exact() -> Result<()> {
    in_every_format(1, 12_000, 12_000, |model| {
        // Only with both of these.
        let accel = model.accel.take();
        assert!(model.keep_prefixes(None).is_err());
        model.accel = accel;
        let kv = model.kv.take();
        assert!(model.keep_prefixes(None).is_err());
        model.kv = kv;
        assert_eq!(model.prefix_stats(), None);
        // Nothing to keep, and nothing to find, below a block and a token.
        model.keep_prefixes(None)?;
        // Nor anything that another format has stored.
        let own = model.kv.as_ref().expect("paged").format();
        let manifest = &model.pool.loaded().placement.manifest_sha256;
        let block = tokens(1, BLOCK);
        let key = model.reuse.as_ref().expect("on").store.begin(&block);
        for format in FORMATS {
            let other = PrefixStore::new(format.name, manifest).begin(&block);
            assert_eq!(key.keys() == other.keys(), format == own, "{own}, {format}");
        }
        for len in [5, 2047, 2048] {
            let prompt = tokens(1, len);
            let want = plain(model, &prompt, 4)?;
            for _ in 0..2 {
                assert_eq!(kept(model, &prompt, Some(len), 4)?, (0, want.clone()));
            }
        }
        assert_eq!(model.prefix_stats().map(|s| s.store.blocks), Some(0));
        for len in [2049, 4096, 4097, 2 * 4096 + 700] {
            from_every_mark(model, len, 64)?;
        }
        Ok(())
    })
}

/// Why the tail of a prompt after its last whole block is read again, not kept: for that the chunk
/// would have to end where two prompts part, and a prompt that is cut elsewhere ends in another
/// state. The day this fails, tails can be kept.
#[test]
#[ignore = "requires CUDA with 9 GB free, and NVRTC"]
fn gpu_a_prompt_cut_elsewhere_ends_in_another_state() -> Result<()> {
    in_every_format(1, 4_000, 4_000, |model| {
        let prompt = tokens(1, 3522);
        let read = |model: &mut Model<'_>, cut: Option<usize>| -> Result<String> {
            let mut session = model.session(prompt.len() + 1)?;
            for end in cut.into_iter().chain([prompt.len()]) {
                read_all(model, &mut session, &prompt[..end], &mut Random::new(3))?;
            }
            let state = model.digest(&session)?;
            model.close(session);
            Ok(state)
        };
        let want = read(model, None)?;
        assert_eq!(read(model, None)?, want, "the same cuts");
        assert_eq!(read(model, Some(BLOCK))?, want, "the cut of every prompt");
        let cuts = [2560, 3072, 3456, 3488, 3490];
        let mut same = Vec::new();
        for cut in cuts {
            if read(model, Some(cut))? == want {
                same.push(cut);
            }
        }
        println!("cut at {cuts:?}: the same state after {same:?}");
        assert!(same.len() < cuts.len());
        Ok(())
    })
}

#[test]
#[ignore = "requires CUDA with 10 GB free, and NVRTC. Takes minutes"]
fn gpu_prefix_restored_is_bit_exact_at_50000() -> Result<()> {
    Fixture::new()?.with(1, 50_100, 50_100, |model| {
        from_every_mark(model, 50_000, 64)
    })
}

/// Not part of a usual run: it needs a card with nothing else on it.
#[test]
#[ignore = "requires CUDA with 14 GB free, and NVRTC. Takes minutes"]
fn gpu_time_prefix_at_250000() -> Result<()> {
    const LEN: usize = 250_000;
    Fixture::new()?.with(1, LEN + 64, LEN + 64, |model| {
        let prompt = tokens(1, LEN);
        let want = plain(model, &prompt, 64)?;
        model.poison_kv(Some(LARGE));
        model.keep_prefixes(None)?;
        assert_eq!(kept(model, &prompt, Some(100_000), 64)?, (0, want.clone()));
        let started = Instant::now();
        assert_eq!(kept(model, &prompt, None, 64)?, (249_856, want.clone()));
        println!(
            "RESTORED 249856 of {LEN} and drew 64 in {:?}",
            started.elapsed()
        );
        // From the hint: another prompt that leaves after it.
        let other = cat(&[&prompt[..100_000], &tokens(2, 3000)]);
        let want = plain(model, &other, 64)?;
        assert_eq!(kept(model, &other, None, 64)?, (98_304, want));
        Ok(())
    })
}

/// Prompts that share a start, a session that decodes in between every two calls, and the hint
/// of the shared part.
#[test]
#[ignore = "requires CUDA with 11 GB free, and NVRTC"]
fn gpu_prefix_branches_beside_a_session_that_decodes() -> Result<()> {
    const COUNT: usize = 32;
    in_every_format(2, 45_000, 60_000, |model| {
        let start = tokens(4, 38_000);
        let a = cat(&[&start, &tokens(5, 3000)]);
        let b = cat(&[&start, &tokens(6, 2500)]);
        let c = cat(&[&start, &tokens(7, 10)]);
        let wants = [&a, &b, &c].map(|p| plain(model, p, COUNT));
        let [want_a, want_b, want_c] = wants;
        let (want_a, want_b, want_c) = (want_a?, want_b?, want_c?);
        let chat = tokens(8, 3000);
        let want_chat = plain(model, &chat, 200)?;
        for shared in [None, Some(start.len())] {
            model.poison_kv(Some(LARGE));
            model.keep_prefixes(None)?;
            let mut random = Random::new(3);
            let mut other = model.session(chat.len() + 200)?;
            let mut said = vec![read_all(model, &mut other, &chat, &mut random)?];
            // Without the hint the second prompt finds the fork and the third one uses it.
            let fork = 36_864;
            let cached = match shared {
                None => [0, 0, fork, 40_960],
                Some(_) => [0, fork, fork, 40_960],
            };
            let prompts = [(&a, &want_a), (&b, &want_b), (&c, &want_c), (&a, &want_a)];
            for ((prompt, want), cached) in prompts.into_iter().zip(cached) {
                let opened = model.open_prompt(prompt, shared, prompt.len() + COUNT)?;
                assert_eq!(opened.cached, cached, "hint {shared:?}");
                let (mut session, mut mine) = (opened.session, Random::new(3));
                loop {
                    let last = said[said.len() - 1];
                    said.push(step(model, &mut other, last, &mut random)?);
                    let rest = &prompt[session.len()..];
                    let sampling = Sampling::default();
                    match model.read(rest, &mut session, &sampling, &mut mine)? {
                        Progress::Drawn(token) => {
                            assert_eq!(token, want.tokens[0]);
                            break;
                        }
                        Progress::Read(n) => assert!(n <= 8 * BLOCK),
                    }
                    if session.len() < cached {
                        // Half of a prefix is no state to go on from.
                        let mut unused = Random::new(0);
                        assert!(step(model, &mut session, 1, &mut unused).is_err());
                    }
                }
                assert_eq!(model.digest(&session)?, want.read, "hint {shared:?}");
                let mut tokens = vec![want.tokens[0]];
                while tokens.len() < COUNT {
                    let last = tokens[tokens.len() - 1];
                    tokens.push(step(model, &mut session, last, &mut mine)?);
                }
                assert_eq!(tokens, want.tokens);
                assert_eq!(model.digest(&session)?, want.decoded);
                model.close(session);
            }
            assert_eq!(said[..], want_chat.tokens[..said.len()]);
            model.close(other);
            no_orphans(model);
        }
        Ok(())
    })
}

/// A prompt dropped at every point of its way leaves no page, no writer and no block without a
/// snapshot, and what it did leave is right.
#[test]
#[ignore = "requires CUDA with 10 GB free, and NVRTC"]
fn gpu_prefix_cancelled_anywhere_leaves_nothing_wrong() -> Result<()> {
    in_every_format(2, 30_000, 40_000, |model| {
        let start = tokens(4, 24_000);
        let prompt = cat(&[&start, &tokens(5, 5000)]);
        let want = plain(model, &prompt, 8)?;
        // Short enough to read often.
        let short = &prompt[..3 * BLOCK + 9];
        let want_short = plain(model, short, 8)?;
        model.keep_prefixes(None)?;
        kept(model, short, None, 1)?;
        let right = bytes(model, short).expect("a hit");
        let sampling = Sampling::default();

        // While it is saved. The copies are held up, so that they are on their way when the
        // session goes, and the next session gets the same pages at once.
        for calls in 1..=4 {
            for (round, close) in [true, false].into_iter().enumerate() {
                model.keep_prefixes(None)?;
                model.poison_kv(Some(LARGE));
                let shared = Some(2 * BLOCK);
                let opened = model.open_prompt(short, shared, short.len() + 8)?;
                let (mut session, mut random) = (opened.session, Random::new(3));
                stall(&model.stream, 20);
                stall(&model.reuse.as_ref().expect("on").down, 60);
                for _ in 0..calls {
                    model.read(
                        &short[session.len()..],
                        &mut session,
                        &sampling,
                        &mut random,
                    )?;
                }
                if close {
                    model.close(session);
                } else {
                    drop(session);
                }
                model.poison_kv(Some(0x7fc0_7fc0));
                assert_eq!(plain(model, short, 8)?, want_short);
                no_orphans(model);
                let found = bytes(model, short);
                let blocks = found.as_ref().map_or(0, |f| f.0.len());
                // The snapshot at the hint is in after two calls, the last one after three.
                assert_eq!(blocks, [0, 2, 3, 3][calls - 1], "round {round}");
                if let Some((blocks, _)) = &found {
                    for (got, want) in blocks.iter().zip(&right.0) {
                        assert!(got.arrays() == want.arrays(), "{calls} calls");
                    }
                }
                if blocks == 3 {
                    assert!(same(&found.expect("three blocks"), &right));
                }
                let (cached, got) = kept(model, short, None, 8)?;
                assert_eq!((cached, &got), (blocks * BLOCK, &want_short));
            }
        }

        // While it is restored: 14 blocks, in two pieces.
        model.keep_prefixes(None)?;
        kept(model, &prompt, None, 1)?;
        let before = model.prefix_stats().expect("on").store;
        for calls in 0..=2 {
            model.poison_kv(Some(LARGE));
            let opened = model.open_prompt(&prompt, None, prompt.len() + 8)?;
            assert_eq!(opened.cached, 14 * BLOCK);
            let (mut session, mut random) = (opened.session, Random::new(3));
            stall(&model.stream, 60);
            for call in 0..calls {
                let rest = &prompt[session.len()..];
                let read = model.read(rest, &mut session, &sampling, &mut random)?;
                assert_eq!(read, Progress::Read([8, 6][call] * BLOCK));
            }
            drop(session);
            // The pages and the state go to this one.
            assert_eq!(plain(model, short, 8)?, want_short, "after {calls} calls");
            no_orphans(model);
            assert_eq!(model.prefix_stats().expect("on").store, before);
        }
        assert_eq!(kept(model, &prompt, None, 8)?, (14 * BLOCK, want));
        // Another prompt than the one the session was opened for is refused.
        let opened = model.open_prompt(&prompt, None, prompt.len())?;
        let mut session = opened.session;
        let mut random = Random::new(3);
        assert!(
            model
                .read(&start, &mut session, &sampling, &mut random)
                .is_err()
        );
        assert!(
            model
                .prefill(&[vec![1]], std::slice::from_mut(&mut session))
                .is_err()
        );
        Ok(())
    })
}

/// A prompt of 600,001 tokens in 4 bits comes back whole from the kept prefixes, and one that leaves it
/// at 300,000 from the state that was asked for there: bit for bit as read from the start, with 64
/// tokens after it.
#[test]
#[ignore = "requires CUDA with 14 GB free, and NVRTC. Takes minutes"]
fn gpu_prefix_restores_600000_tokens_bit_exact() -> Result<()> {
    const LEN: usize = 600_001;
    const HINT: usize = 300_000;
    let fixture = Fixture::new()?;
    fixture.with_kv(&crate::kv_format::FP4B, 1, LEN + 64, LEN + 64, |model| {
        let prompt = tokens(1, LEN);
        let want = plain(model, &prompt, 64)?;
        model.poison_kv(Some(LARGE));
        model.keep_prefixes(Some(12 << 30))?;
        assert_eq!(
            kept(model, &prompt, Some(HINT), 64)?,
            (0, want.clone()),
            "with states on the way"
        );
        let last = (LEN - 1) / BLOCK * BLOCK;
        assert_eq!(kept(model, &prompt, None, 64)?, (last, want));
        let other = cat(&[&prompt[..HINT], &tokens(2, 3000)]);
        let want = plain(model, &other, 64)?;
        let hint = HINT / BLOCK * BLOCK;
        assert_eq!(kept(model, &other, None, 64)?, (hint, want));
        no_orphans(model);
        Ok(())
    })
}

/// A read of more than 262,144 tokens that is let go goes on from its last state on the way, and
/// gives the bits of one read from the start.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC. Takes minutes"]
fn gpu_prefix_a_long_read_that_is_cut_off_goes_on_from_its_way() -> Result<()> {
    const LEN: usize = 290_000;
    let fixture = Fixture::new()?;
    fixture.with_kv(&crate::kv_format::FP4B, 1, LEN + 64, LEN + 64, |model| {
        let prompt = tokens(9, LEN);
        let want = plain(model, &prompt, 4)?;
        model.keep_prefixes(None)?;
        // What is asked before a model loads is a little less than what the loaded one says: the
        // state, some 65 MB.
        let need = model.kept_need(LEN).expect("on");
        let least = super::super::room::kept_least_of(
            &model.manifest.config.text_config,
            &crate::kv_format::FP4B,
            LEN,
            false,
        )?;
        assert!((1..100 << 20).contains(&(need - least)), "{need} {least}");
        // Closed right after the chunk that ends at the state: its copy may still be on its way.
        for (read, there) in [(140_000, 131_072), (131_072 + 131_072, 262_144)] {
            let opened = model.open_prompt(&prompt, None, LEN + 8)?;
            let (mut session, mut random) = (opened.session, Random::new(3));
            while session.len() < read {
                let rest = &prompt[session.len()..];
                model.read(rest, &mut session, &Sampling::default(), &mut random)?;
            }
            model.close(session);
            model.settle_prefixes();
            no_orphans(model);
            assert_eq!(model.known(&prompt, true, &[]), there);
            // One that goes on from the first state has less than 262,144 left, and would leave none
            // on its way: read it from the start again.
            if there < 262_144 {
                assert_eq!(kept(model, &prompt, None, 4)?, (there, want.clone()));
                model.keep_prefixes(None)?;
            }
        }
        assert_eq!(kept(model, &prompt, None, 4)?, (262_144, want));
        Ok(())
    })
}

type Log = Rc<RefCell<Vec<u32>>>;

fn job(prompt: &[u32], shared: Option<usize>, count: usize, seed: u64) -> (Job<'static>, Log) {
    let log = Log::default();
    let to = log.clone();
    let job = Job {
        prompt: prompt.to_vec(),
        shared,
        max_tokens: count,
        end: Vec::new(),
        sampling: Sampling::default(),
        seed,
        on_token: Box::new(move |slice| {
            to.borrow_mut().extend(slice);
            Ok(Taken {
                used: slice.len(),
                finish: None,
            })
        }),
    };
    (job, log)
}

/// A prompt that is passed keeps what is kept of it, though the store is full and it was used
/// longest ago of all.
#[test]
#[ignore = "requires CUDA with 11 GB free, and NVRTC"]
fn gpu_a_prompt_that_is_passed_keeps_its_kept_start() -> Result<()> {
    use crate::engine::ReadOrder;
    Fixture::for_sessions(4)?.with(4, 40_000, 60_000, |model| {
        let (start, other) = (tokens(71, 17_000), tokens(72, 17_000));
        let turn = cat(&[&start, &tokens(73, 20_000)]);
        let prompts = [tokens(74, 1000), turn, tokens(75, 3000)];
        let mut cap = None;
        for full in [false, true] {
            model.keep_prefixes(cap)?;
            kept(model, &start, None, 1)?;
            kept(model, &other, None, 1)?;
            model.settle_prefixes();
            let stats = model.prefix_stats().expect("on").store;
            assert_eq!(stats.blocks, 16);
            cap = Some(stats.bytes + (1 << 20));
            if !full {
                continue;
            }
            let mut engine = Engine::new(&mut *model, 4);
            engine.set_read_order(ReadOrder::Short);
            for prompt in &prompts {
                engine
                    .submit(job(prompt, None, 2, 0).0)
                    .expect("room in the queue");
            }
            let mut opened = Vec::new();
            while !engine.idle() {
                for event in engine.step() {
                    match event {
                        Event::Started { id, cached } => opened.push((id, cached)),
                        Event::Done { .. } => {}
                        Event::Failed { error, .. } => return Err(error),
                    }
                }
            }
            assert_eq!(opened, [(0, 0), (2, 0), (1, 8 * BLOCK)]);
        }
        Ok(())
    })
}

/// The order of reading with the model: while one prompt is read, a cold one of 10 chunks waits,
/// and one of 17,000 tokens of which 16,384 are kept. The second goes ahead only if what is kept
/// counts, and only with the order that lets it. Every answer, drawn with a seed, is the one of the
/// prompt alone.
#[test]
#[ignore = "requires CUDA with 11 GB free, and NVRTC"]
fn gpu_a_restored_prompt_goes_ahead_of_a_cold_one() -> Result<()> {
    use crate::engine::ReadOrder;
    Fixture::for_sessions(4)?.with(4, 24_000, 60_000, |model| {
        let prompts = [tokens(61, 5000), tokens(62, 20_000), tokens(63, 17_000)];
        let mut want = Vec::new();
        for (i, prompt) in prompts.iter().enumerate() {
            let mut engine = Engine::new(&mut *model, 4);
            let (job, log) = job(prompt, None, 12, i as u64);
            engine.submit(job).expect("room in the queue");
            while !engine.idle() {
                engine.step();
            }
            want.push(log.take());
        }
        for (order, opened) in [
            (ReadOrder::Short, [0, 2, 1]),
            (ReadOrder::Arrival, [0, 1, 2]),
        ] {
            model.keep_prefixes(None)?;
            kept(model, &prompts[2], None, 1)?;
            let mut engine = Engine::new(&mut *model, 4);
            engine.set_read_order(order);
            let mut logs = Vec::new();
            let (mut started, mut cached) = (Vec::new(), Vec::new());
            for (i, prompt) in prompts.iter().enumerate() {
                let (job, log) = job(prompt, None, 12, i as u64);
                assert_eq!(engine.submit(job), Ok(i as u64));
                logs.push(log);
            }
            while !engine.idle() {
                for event in engine.step() {
                    match event {
                        Event::Started { id, cached: n } => {
                            started.push(id);
                            cached.push(n);
                        }
                        Event::Done { .. } => {}
                        Event::Failed { error, .. } => return Err(error),
                    }
                }
            }
            assert_eq!(started, opened, "{order:?}");
            assert_eq!(cached.iter().sum::<usize>(), 8 * BLOCK);
            assert_eq!(engine.passes().ahead, u64::from(order == ReadOrder::Short));
            let got: Vec<_> = logs.iter().map(|log| log.take()).collect();
            assert_eq!(got, want, "{order:?}");
        }
        Ok(())
    })
}

/// Turns of conversations and cancelled requests through the engine, with a cap that only holds
/// a few of them. Every answer is the one without kept prefixes.
#[test]
#[ignore = "requires CUDA with 11 GB free, and NVRTC. Takes minutes"]
fn gpu_prefix_serves_many_requests_within_its_cap() -> Result<()> {
    const REQUESTS: usize = 300;
    Fixture::new()?.with(2, 12_000, 24_000, |model| {
        // Four conversations of three turns. The first two have the same system text.
        let system = tokens(20, 2500);
        let turns: Vec<Vec<u32>> = (0..4u64)
            .flat_map(|chat| {
                let mut text = match chat {
                    0 | 1 => cat(&[&system, &tokens(30 + chat, 1700)]),
                    _ => tokens(30 + chat, 4200),
                };
                (0..3u64)
                    .map(|turn| {
                        text.extend(tokens(40 + 10 * chat + turn, 900 + 1300 * turn as usize));
                        text.clone()
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        let ask = |model: &mut Model<'_>, picks: &[(usize, bool)]| -> Result<_> {
            let mut engine = Engine::new(&mut *model, 4);
            let mut asked: Vec<(u64, usize, Log)> = Vec::new();
            let mut cached = std::collections::HashMap::new();
            let (mut next, mut steps, mut failed) = (0, 0, 0);
            while next < picks.len() || !engine.idle() {
                let mut events = Vec::new();
                steps += 1;
                if next < picks.len() && engine.waiting() < 2 {
                    let (turn, cancel) = picks[next];
                    let shared = (turn < 6).then_some(system.len());
                    let (job, log) = job(&turns[turn], shared, 2 + next % 5, turn as u64);
                    let id = engine.submit(job).expect("room in the queue");
                    if cancel {
                        // Waiting, in the middle of its prompt, or beside another one.
                        for _ in 0..next % 4 {
                            events.extend(engine.step());
                        }
                        engine.cancel(id);
                    } else {
                        asked.push((id, turn, log));
                    }
                    next += 1;
                }
                events.extend(engine.step());
                for event in events {
                    match event {
                        Event::Started { id, cached: n } => drop(cached.insert(id, n)),
                        Event::Done { .. } => {}
                        Event::Failed { error, .. } => {
                            eprintln!("{error}");
                            failed += 1;
                        }
                    }
                }
                let stats = engine.runner().prefix_stats();
                assert!(
                    stats.is_none_or(|s| s.store.bytes <= s.store.cap),
                    "step {steps}"
                );
            }
            assert_eq!(failed, 0);
            Ok((asked, cached))
        };
        // Without kept prefixes, the longest answer of each turn.
        let alone: Vec<(usize, bool)> = (0..turns.len()).map(|t| (t, false)).collect();
        let mut want = Vec::new();
        for &(turn, _) in &alone {
            let picks = [(turn, false); 5];
            let (asked, cached) = ask(model, &picks)?;
            assert!(cached.values().all(|&n| n == 0));
            want.push(asked[4].2.take());
        }
        // Three turns of one conversation: each goes on from the last whole block of the one before.
        model.keep_prefixes(None)?;
        let (asked, cached) = ask(model, &[(0, false), (1, false), (2, false)])?;
        let cached: Vec<_> = asked.iter().map(|(id, ..)| cached[id]).collect();
        assert_eq!(cached, [0, 2 * BLOCK, 3 * BLOCK]);
        for (_, turn, log) in &asked {
            assert_eq!(log.borrow()[..], want[*turn][..log.borrow().len()]);
        }
        let block = 41 * 1024 * 1024;
        for cap in [60 * block, 12 * block, block / 2] {
            model.keep_prefixes(Some(cap))?;
            model.poison_kv(Some(LARGE));
            let mut x = cap as u64 | 1;
            let picks: Vec<(usize, bool)> = (0..REQUESTS / 3)
                .map(|_| {
                    x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    (
                        (x >> 33) as usize % turns.len(),
                        (x >> 50).is_multiple_of(5),
                    )
                })
                .collect();
            let (asked, cached) = ask(model, &picks)?;
            let mut hits = 0;
            for (id, turn, log) in &asked {
                let log = log.borrow();
                assert_eq!(log[..], want[*turn][..log.len()], "turn {turn}");
                assert!(log.len() >= 2);
                let n = cached[id];
                assert!(n < turns[*turn].len() && n.is_multiple_of(BLOCK));
                hits += usize::from(n > 0);
            }
            no_orphans(model);
            let stats = model.prefix_stats().expect("on");
            println!(
                "CAP {} blocks: {hits} of {} from the store, {stats:?}",
                cap / block,
                asked.len()
            );
            assert_eq!(model.kv_pages()[..2], [0, 0]);
            if cap < block {
                assert_eq!((hits, stats.store.bytes), (0, 0));
            } else {
                assert!(hits > 20);
            }
        }
        Ok(())
    })
}

/// The checks of the real model on this one, with shorter prompts. Its times say nothing about
/// that one, so only what ends the run counts here.
#[test]
#[ignore = "requires CUDA with 11 GB free, and NVRTC. Takes minutes"]
fn gpu_prefix_check_runs_to_its_end() -> Result<()> {
    use crate::prefix_check::{CHAT, CHAT_TOKENS, Plan, TOKENS, run};
    let plan = Plan {
        sizes: [9000, 21_000],
        // Three prompts of the second size, of ten blocks each.
        cap: 1600 << 20,
        small_cap: 1 << 30,
        requests: 60,
    };
    let longest = plan.sizes[1] + TOKENS;
    let all = longest + 2 * (CHAT + CHAT_TOKENS) + 4096;
    Fixture::new()?.with(2, longest, all, |model| {
        let missed = run(model, &tokens(1, 120_000), &plan)?;
        println!("{missed:?}");
        Ok(())
    })
}

#[test]
#[ignore = "requires CUDA with 10 GB free, and NVRTC"]
fn gpu_full_load_runs_to_its_end() -> Result<()> {
    in_every_format(2, 12_000, 24_000, |model| {
        model.poison_kv(Some(LARGE));
        let loads: [&[usize]; 2] = [&[12_000, 9000], &[12_000; 2]];
        crate::full_load::run(model, &tokens(1, 12_000), &loads)
    })
}

/// The thread that saves dies at every point of a prompt that is saved, and of one that is
/// restored. Every prompt gets its answer, and from then on nothing is kept.
#[test]
#[ignore = "requires CUDA with 10 GB free, and NVRTC"]
fn gpu_prefix_goes_on_without_its_thread() -> Result<()> {
    in_every_format(1, 24_000, 24_000, |model| {
        let prompt = tokens(1, 10 * BLOCK + 9);
        let short = &prompt[..3 * BLOCK + 9];
        let want = plain(model, &prompt, 8)?;
        let want_short = plain(model, short, 8)?;
        let sampling = Sampling::default();
        fn kill(model: &mut Model<'_>) -> Result<()> {
            model.reuse.as_mut().expect("on").break_thread()
        }
        let gone = |model: &mut Model<'_>, case: &str| -> Result<()> {
            for _ in 0..2 {
                assert_eq!(kept(model, short, Some(BLOCK), 8)?, (0, want_short.clone()));
                let stats = model.prefix_stats().expect("on");
                assert!(stats.failed, "{case}");
                let store = stats.store;
                assert_eq!(
                    (store.bytes, store.blocks, store.snapshots),
                    (0, 0, 0),
                    "{case}"
                );
                no_orphans(model);
            }
            assert_eq!(model.kv_pages()[..2], [0, 0], "{case}");
            Ok(())
        };
        // While nothing happens, with something in the store.
        model.keep_prefixes(None)?;
        kept(model, &prompt, None, 1)?;
        assert!(!model.prefix_stats().expect("on").failed);
        kill(model)?;
        gone(model, "idle")?;
        // While a prompt is saved: the first copies are waiting, and more come after.
        for calls in 0..=3 {
            model.keep_prefixes(None)?;
            model.poison_kv(Some(LARGE));
            let opened = model.open_prompt(short, Some(BLOCK), short.len() + 8)?;
            let (mut session, mut random) = (opened.session, Random::new(3));
            stall(&model.reuse.as_ref().expect("on").down, 60);
            for _ in 0..calls {
                model.read(
                    &short[session.len()..],
                    &mut session,
                    &sampling,
                    &mut random,
                )?;
            }
            kill(model)?;
            let got = finish(model, session, short, 8)?;
            assert_eq!(got, want_short, "after {calls} calls");
            gone(model, "saving")?;
        }
        // While one is restored: the rest of it still comes from the store.
        for calls in 0..=2 {
            model.keep_prefixes(None)?;
            kept(model, &prompt, None, 1)?;
            model.poison_kv(Some(LARGE));
            let opened = model.open_prompt(&prompt, None, prompt.len() + 8)?;
            assert_eq!(opened.cached, 10 * BLOCK);
            let (mut session, mut random) = (opened.session, Random::new(3));
            for _ in 0..calls {
                model.read(
                    &prompt[session.len()..],
                    &mut session,
                    &sampling,
                    &mut random,
                )?;
            }
            // Every buffer of the KV goes with it.
            for _ in 0..3 {
                kill(model)?;
            }
            let got = finish(model, session, &prompt, 8)?;
            assert_eq!(got, want, "after {calls} calls");
            gone(model, "restoring")?;
        }
        // It can be turned on again.
        model.keep_prefixes(None)?;
        kept(model, short, None, 8)?;
        assert_eq!(
            kept(model, short, None, 8)?,
            (3 * BLOCK, want_short.clone())
        );
        Ok(())
    })
}

/// The state goes down right before the next chunk writes over it, and the KV beside that chunk.
/// The same prompt many times, with the card and the copies held up in turn, must save the same
/// bytes every time.
#[test]
#[ignore = "requires CUDA with 9 GB free, and NVRTC. Takes minutes"]
fn gpu_prefix_saved_bytes_do_not_depend_on_timing() -> Result<()> {
    const ROUNDS: usize = 200;
    in_every_format(1, 12_000, 12_000, |model| {
        // Five blocks are more than the ring holds. Snapshots right after each other.
        let prompt = tokens(9, 5 * BLOCK + 1);
        let mut want = BTreeMap::new();
        for round in 0..ROUNDS {
            model.keep_prefixes(None)?;
            model.poison_kv(Some([LARGE, 0, 0xffff_ffff][round % 3]));
            let count = [5, 2][usize::from(round % 4 != 0)];
            let prompt = &prompt[..count * BLOCK + 1];
            let shared = Some((count - 1) * BLOCK);
            let opened = model.open_prompt(prompt, shared, prompt.len())?;
            let mut session = opened.session;
            let down = model.reuse.as_ref().expect("on").down.clone();
            match round % 5 {
                1 => stall(&model.stream, 30),
                2 => stall(&down, 80),
                3 => stall(&model.accel.as_ref().expect("on").aux_branch.stream, 30),
                _ => {}
            }
            read_all(model, &mut session, prompt, &mut Random::new(3))?;
            model.close(session);
            // The snapshot at the hint too, which the next whole chunk writes over.
            for blocks in [count - 1, count] {
                let prompt = &prompt[..blocks * BLOCK + 1];
                let got = bytes(model, prompt).expect("a hit");
                assert_eq!(got.0.len(), blocks);
                if let Some(want) = want.get(&blocks) {
                    assert!(same(want, &got), "round {round}, {blocks} blocks");
                    continue;
                }
                // Bytes that are always wrong in the same way would agree with each other.
                let alone = plain(model, prompt, 4)?;
                let opened = only_restored(model, prompt, prompt.len() + 4)?;
                assert_eq!(opened.cached, blocks * BLOCK);
                assert_eq!(finish(model, opened.session, prompt, 4)?, alone);
                want.insert(blocks, got);
            }
        }
        Ok(())
    })
}

/// How much longer reading takes while it is saved, and how long a restore takes. Run it alone,
/// with `--release --nocapture`.
#[test]
#[ignore = "a measurement: requires CUDA with 11 GB free, and NVRTC"]
fn gpu_time_keeping_a_prompt() -> Result<()> {
    const TOKENS: usize = 50_000;
    Fixture::new()?.with(1, TOKENS, TOKENS, |model| {
        let prompt = tokens(1, TOKENS);
        let read = |model: &mut Model<'_>, mut opened: Opened<Session>| -> Result<Vec<f64>> {
            let (sampling, mut random) = (Sampling::default(), Random::new(3));
            let mut ms = Vec::new();
            loop {
                let started = Instant::now();
                let rest = &prompt[opened.session.len()..];
                let progress = model.read(rest, &mut opened.session, &sampling, &mut random)?;
                ms.push(started.elapsed().as_secs_f64() * 1e3);
                if let Progress::Drawn(_) = progress {
                    model.close(opened.session);
                    return Ok(ms);
                }
            }
        };
        let (mut off, mut on) = (Vec::new(), Vec::new());
        for round in 0..6 {
            model.keep_prefixes(None)?;
            let started = Instant::now();
            let opened = if round % 2 == 0 {
                Opened {
                    session: model.session(TOKENS)?,
                    cached: 0,
                }
            } else {
                model.open_prompt(&prompt, Some(20_000), TOKENS)?
            };
            read(model, opened)?;
            let seconds = started.elapsed().as_secs_f64();
            [&mut off, &mut on][round % 2].push(seconds);
            if round % 2 == 1 {
                let started = Instant::now();
                model.settle_prefixes();
                let settled = started.elapsed();
                let started = Instant::now();
                let opened = model.open_prompt(&prompt, None, TOKENS)?;
                let (open, cached) = (started.elapsed(), opened.cached);
                let ms = read(model, opened)?;
                let total = started.elapsed();
                println!("settle {settled:?}, restore {cached}: open {open:?}, whole {total:?}, calls ms {ms:.1?}");
                let started = Instant::now();
                model.keep_prefixes(None)?;
                println!("giving up {cached} tokens and starting again: {:?}", started.elapsed());
            }
        }
        let mean = |x: &[f64]| x.iter().sum::<f64>() / x.len() as f64;
        println!(
            "READ {TOKENS}: off {off:.3?}, on {on:.3?}, slower by {:.2} %",
            100. * (mean(&on) / mean(&off) - 1.)
        );
        Ok(())
    })
}
