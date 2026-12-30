//! The front beside kept prefixes, on the made-up model of the real shape. As in `front.rs`, the
//! band runs on a context of its own of the one card of this machine, so these tests show the logic
//! and the bits, not the speed.
use super::front::{ALONE, CH, Files, PIPED, greedy, prompt};
use super::*;
use crate::prefix::{Block, Snapshot};

/// Tokens drawn after the first one.
const DRAWN: usize = 16;
/// Tokens that a later turn adds to a prompt that was read before.
const MORE: usize = 5;
/// The prompts of most tests here: a last chunk of 1, 3 and 701 tokens, and one that ends a chunk.
const LENGTHS: [usize; 4] = [3 * CH + 1, 3 * CH + 3, 3 * CH + 701, 4 * CH];
/// Positions of the sessions that meet a fault: a prompt of four chunks and the tokens drawn after
/// it.
const AROUND: usize = 4 * CH + 1 + DRAWN;

/// What a prompt leaves: the digest after it, the first token and the greedy steps after it, and
/// the digest after those.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Answer {
    read: String,
    tokens: Vec<u32>,
    decoded: String,
}

/// What one prompt did.
struct Read {
    answer: Answer,
    /// Tokens restored from the kept prefixes.
    cached: usize,
    /// Chunks that went through the front.
    piped: usize,
    /// Tokens that the band took from the kept prefixes.
    seeded: usize,
}

/// Reads `prompt` in a session opened through [`Model::open_prompt`], draws [`DRAWN`] tokens
/// after it greedily, and closes the session.
fn read(model: &mut Model<'_>, prompt: &[u32], pattern: u32) -> Result<Read> {
    model.poison_kv(Some(pattern));
    let (sampling, mut random) = (greedy(), Random::new(0));
    let opened = model.open_prompt(prompt, None, prompt.len() + DRAWN)?;
    let (mut session, cached) = (opened.session, opened.cached);
    let first = model.prefill_and_draw(prompt, &mut session, &sampling, &mut random)?;
    let (piped, seeded) = (model.last_read().piped, model.last_read().seeded);
    assert!(
        !model.last_read().fell_back,
        "no test here makes the front fail"
    );
    let read = model.digest(&session)?;
    let mut tokens = vec![first];
    for i in 0..DRAWN {
        let feed = Feed {
            session: &mut session,
            tokens: &[tokens[i]],
            sampling: &sampling,
            random: &mut random,
        };
        tokens.extend(model.step(&mut [feed]).remove(0)?);
    }
    let decoded = model.digest(&session)?;
    model.close(session);
    let answer = Answer {
        read,
        tokens,
        decoded,
    };
    Ok(Read {
        answer,
        cached,
        piped,
        seeded,
    })
}

/// What the kept prefixes hold for the longest start of `prompt`, once every copy is in.
fn kept(model: &mut Model<'_>, prompt: &[u32]) -> Option<(Vec<Arc<Block>>, Snapshot)> {
    model.settle_prefixes();
    let store = &mut model.reuse.as_mut()?.store;
    let mut pending = store.begin(prompt);
    let hit = store.find(&mut pending);
    store.end(pending);
    hit.map(|h| (h.blocks, h.snapshot))
}

/// Byte for byte.
fn same(a: &(Vec<Arc<Block>>, Snapshot), b: &(Vec<Arc<Block>>, Snapshot)) -> bool {
    let arrays = |x: &(Vec<Arc<Block>>, Snapshot)| {
        x.0.iter().map(|b| b.arrays().to_vec()).collect::<Vec<_>>()
    };
    a.1 == b.1 && arrays(a) == arrays(b)
}

/// Empties the kept prefixes, so that the next prompt reads from its start.
fn forget(model: &mut Model<'_>) {
    model.settle_prefixes();
    model.reuse.as_mut().expect("kept").store.clear();
}

/// The store of what a prompt left, its blocks and snapshot counted.
fn counted(model: &Model<'_>) -> (usize, usize) {
    let stats = model.prefix_stats().expect("kept").store;
    (stats.blocks, stats.snapshots)
}

/// With prefixes kept, a prompt read through the front leaves the bits of one read on one card with
/// prefixes kept, the kept prefixes are the same bytes, and a later turn restored from them reads
/// as one restored from those of the read on one card.
fn kept_through_the_front(
    formats: &[&'static KvFormat],
    bands: &[usize],
    lengths: &[usize],
) -> Result<()> {
    let files = Files::new()?;
    let positions = lengths.iter().max().expect("a length") + MORE + DRAWN;
    for &format in formats {
        let mut experts = None;
        let mut model = files.whole_at(format, &mut experts, positions)?;
        model.keep_prefixes(None)?;
        let mut alone = Vec::new();
        for &len in lengths {
            forget(&mut model);
            let first = prompt(len);
            let got = read(&mut model, &first, ALONE)?;
            assert_eq!((got.cached, got.piped), (0, 0));
            let store = kept(&mut model, &first).expect("the prompt was kept");
            let blocks = counted(&model);
            let later = prompt(len + MORE);
            let again = read(&mut model, &later, ALONE)?;
            assert_eq!((again.cached, again.piped), ((len - 1) / CH * CH, 0));
            println!(
                "KEPT ALONE {format} tokens={len} blocks={blocks:?} {:?}",
                got.answer
            );
            alone.push((got.answer, store, blocks, again.answer));
        }
        for &k in bands {
            model.attach_front(files.front_at(format, k, None, positions)?)?;
            for (&len, (want, store, blocks, again)) in lengths.iter().zip(&alone) {
                forget(&mut model);
                let first = prompt(len);
                let got = read(&mut model, &first, PIPED)?;
                let chunks = len.div_ceil(CH);
                let case = format!("{format} k={k} tokens={len}");
                assert_eq!((got.cached, got.piped), (0, chunks), "{case}");
                assert_eq!(got.answer, *want, "{case}");
                let piped = kept(&mut model, &first).expect("the prompt was kept");
                assert!(same(&piped, store), "{case}: the kept prefixes differ");
                assert_eq!(counted(&model), *blocks, "{case}");
                // A later turn restores from what the pipe kept, and reads the rest on one card.
                let later = prompt(len + MORE);
                let restored = read(&mut model, &later, PIPED)?;
                assert_eq!(restored.cached, (len - 1) / CH * CH, "{case}");
                assert_eq!(restored.answer, *again, "{case}: restored");
                println!(
                    "PIPE KEPT OK {case} chunks={} kept_blocks={} restored={}",
                    got.piped, blocks.0, restored.cached
                );
            }
            let front = model.detach_front().expect("attached");
            assert_eq!(front.error(), None);
        }
        model.stream.context().check_err()?;
    }
    Ok(())
}

/// The test above in both formats, with a band of 10 and of 2 layers.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC. Takes minutes"]
fn gpu_kept_prefixes_through_the_front_read_as_on_one_card() -> Result<()> {
    kept_through_the_front(&FORMATS, &[10, 2], &LENGTHS)
}

/// Reads `prompt` in a new session chunk by chunk and draws after it, as [`read`] does without
/// kept prefixes. Also what each call of [`Model::read`] said it read.
fn read_counted(model: &mut Model<'_>, prompt: &[u32], pattern: u32) -> Result<(Read, Vec<usize>)> {
    model.poison_kv(Some(pattern));
    let (sampling, mut random) = (greedy(), Random::new(0));
    let mut session = model.session(prompt.len() + DRAWN)?;
    let mut said = Vec::new();
    let mut rest = prompt;
    let first = loop {
        match model.read(rest, &mut session, &sampling, &mut random)? {
            Progress::Drawn(id) => break id,
            Progress::Read(n) => {
                said.push(n);
                rest = &rest[n..];
            }
        }
    };
    assert_eq!(session.read_report().piped, model.last_read().piped);
    let piped = session.read_report().piped;
    let read = model.digest(&session)?;
    let mut tokens = vec![first];
    for i in 0..DRAWN {
        let feed = Feed {
            session: &mut session,
            tokens: &[tokens[i]],
            sampling: &sampling,
            random: &mut random,
        };
        tokens.extend(model.step(&mut [feed]).remove(0)?);
    }
    let decoded = model.digest(&session)?;
    model.close(session);
    let answer = Answer {
        read,
        tokens,
        decoded,
    };
    let read = Read {
        answer,
        cached: 0,
        piped,
        seeded: 0,
    };
    Ok((read, said))
}

fn counters(model: &Model<'_>) -> FrontCounters {
    model.front_counters().expect("a front is attached")
}

/// The band refuses a prompt, once when a test says so and once because its session cannot hold it.
/// The prompt reads on one card bit for bit, the front lives, and the next prompt goes through it.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC"]
fn gpu_a_prompt_that_the_band_refuses_reads_on_one_card() -> Result<()> {
    let files = Files::new()?;
    let (short, long) = (prompt(3 * CH + 3), prompt(4 * CH));
    let mut experts = None;
    let mut model = files.whole_at(&FP8, &mut experts, AROUND)?;
    let (want_short, _) = read_counted(&mut model, &short, ALONE)?;
    let (want_long, _) = read_counted(&mut model, &long, ALONE)?;
    let refused = PassedBy::Refused as usize;

    let mut front = files.front_at(&FP8, 8, None, AROUND)?;
    front.poke(Some(Poke::Refuse));
    model.attach_front(front)?;
    let (got, said) = read_counted(&mut model, &short, PIPED)?;
    assert_eq!((got.piped, &got.answer), (0, &want_short.answer));
    assert_eq!(said, [CH, CH, CH]);
    assert!(!model.last_read().fell_back);
    let front = model.front_mut().expect("attached");
    assert_eq!(front.error(), None);
    front.poke(None);
    let (got, _) = read_counted(&mut model, &short, PIPED)?;
    assert_eq!((got.piped, &got.answer), (4, &want_short.answer));
    let c = counters(&model);
    assert_eq!((c.prompts, c.passed_by[refused], c.fell_back), (1, 1, 0));
    assert!(c.up);
    println!("PIPE REFUSED OK by the test, then piped: {c:?}");
    drop(model.detach_front());

    // A band whose session holds a prompt of 3 chunks and 701 tokens, and no more.
    model.attach_front(files.front_at(&FP8, 8, None, 3 * CH + 701)?)?;
    let (got, _) = read_counted(&mut model, &long, PIPED)?;
    assert_eq!((got.piped, &got.answer), (0, &want_long.answer));
    let front = model.front().expect("attached");
    assert_eq!(front.error(), None);
    let (got, _) = read_counted(&mut model, &short, PIPED)?;
    assert_eq!((got.piped, &got.answer), (4, &want_short.answer));
    let c = counters(&model);
    assert_eq!((c.prompts, c.passed_by[refused]), (1, 1));
    assert_eq!(c.passed_by_tokens[refused], long.len() as u64);
    println!("PIPE REFUSED OK for room, then piped: {c:?}");

    // A prompt that its caller keeps off the front, as the server does for `X-Rllm-Front: off`.
    model.poison_kv(Some(PIPED));
    let (sampling, mut random) = (greedy(), Random::new(0));
    let opened = model.open_prompt_with(&short, None, short.len() + DRAWN, false)?;
    let mut session = opened.session;
    let first = model.prefill_and_draw(&short, &mut session, &sampling, &mut random)?;
    assert_eq!(session.read_report().piped, 0);
    assert_eq!(model.digest(&session)?, want_short.answer.read);
    assert_eq!(first, want_short.answer.tokens[0]);
    model.close(session);
    let off = counters(&model).passed_by[PassedBy::Off as usize];
    assert_eq!(off, 1);
    let (got, _) = read_counted(&mut model, &short, PIPED)?;
    assert_eq!((got.piped, &got.answer), (4, &want_short.answer));
    println!("PIPE OFF OK for one prompt, then piped");
    model.stream.context().check_err()?;
    Ok(())
}

/// A session closed while its prompt is on its way through the front, after one, two and three of
/// four chunks. The band reads at most one more chunk of it and lets its KV pages go, and the next
/// prompt goes through the front bit for bit.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC"]
fn gpu_a_prompt_closed_on_its_way_lets_the_band_go() -> Result<()> {
    let files = Files::new()?;
    let long = prompt(4 * CH);
    let mut experts = None;
    let mut model = files.whole_at(&FP8, &mut experts, AROUND)?;
    let (want, _) = read_counted(&mut model, &long, ALONE)?;
    model.attach_front(files.front_at(&FP8, 8, None, AROUND)?)?;
    let (sampling, mut random) = (greedy(), Random::new(0));
    for chunks in 1..=3 {
        let late = model.front().expect("attached").late_chunks();
        let mut session = model.session(long.len() + DRAWN)?;
        for c in 0..chunks {
            let n = model.read(&long[c * CH..], &mut session, &sampling, &mut random)?;
            assert_eq!(n, Progress::Read(CH));
        }
        let held = model.front().expect("attached").band_kv_pages();
        assert!(held > 0, "the band holds the prompt");
        model.close(session);
        let front = model.front_mut().expect("attached");
        front.settle()?;
        let pages = front.band_kv_pages();
        let late = front.late_chunks() - late;
        assert_eq!(pages, 0, "after {chunks} chunks");
        assert!(late <= 1, "after {chunks} chunks the band read {late} more");
        let (got, _) = read_counted(&mut model, &long, PIPED)?;
        assert_eq!((got.piped, &got.answer), (4, &want.answer));
        println!("PIPE CANCELLED OK after {chunks} chunks: held={held} pages={pages} late={late}");
    }
    assert_eq!(model.front().expect("attached").error(), None);
    model.stream.context().check_err()?;
    Ok(())
}

/// The front fails when the main card takes chunk 0, a chunk in the middle or the last one, or when
/// the engine thread orders a chunk. The prompt reads on to its end on one card bit for bit, and
/// every call says what it read.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC"]
fn gpu_a_prompt_whose_front_fails_ends_on_one_card() -> Result<()> {
    let files = Files::new()?;
    let mut experts = None;
    let mut model = files.whole_at(&FP8, &mut experts, AROUND)?;
    for len in [3 * CH + 3, 4 * CH] {
        let long = prompt(len);
        let (want, said) = read_counted(&mut model, &long, ALONE)?;
        let chunks = len.div_ceil(CH);
        let cases = [
            ("receive.first", Poke::FailAt(0), 0),
            ("receive.middle", Poke::FailAt(1), 1),
            ("receive.last", Poke::FailAt(chunks - 1), chunks - 1),
            ("order.first", Poke::OrderFailsAfter(0), 1),
            ("order.middle", Poke::OrderFailsAfter(1), 2),
        ];
        for (name, poke, piped) in cases {
            // The dead front of the case before goes first: a card of 16 GB does not hold two bands
            // beside the model.
            drop(model.detach_front());
            let mut front = files.front_at(&FP8, 8, None, AROUND)?;
            front.poke(Some(poke));
            model.attach_front(front)?;
            let (got, by_call) = read_counted(&mut model, &long, PIPED)?;
            let case = format!("{name} tokens={len}");
            assert_eq!(got.answer, want.answer, "{case}");
            assert_eq!(got.piped, piped, "{case}");
            assert_eq!(by_call, said, "{case}");
            assert!(model.last_read().fell_back, "{case}");
            let c = counters(&model);
            assert_eq!((c.prompts, c.fell_back, c.up), (1, 1, false), "{case}");
            let error = model.front().expect("attached").error().map(str::to_owned);
            println!("PIPE FELL BACK OK {case} piped={piped} error={error:?}");
            // The next prompt reads on one card, the front being dead.
            let (got, _) = read_counted(&mut model, &long, PIPED)?;
            assert_eq!((got.piped, &got.answer), (0, &want.answer), "{case}: next");
            let c = counters(&model);
            assert_eq!(c.passed_by[PassedBy::Dead as usize], 1, "{case}");
        }
    }
    model.stream.context().check_err()?;
    Ok(())
}

/// Rule 4 of the front: all the waits of one call of [`Model::read`] share one deadline. A prompt
/// let go while the band still reads a slow chunk of it makes the next prompt wait for that first,
/// when it opens; if the band then hangs on chunk 0 of that prompt, the call still ends by the
/// deadline, reads nothing, and the next calls read the prompt on one card bit for bit.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC"]
fn gpu_one_call_waits_for_the_front_one_deadline_at_most() -> Result<()> {
    const DEADLINE: Duration = Duration::from_millis(2000);
    // The drain alone takes most of the deadline: with a fresh deadline for each wait, the call
    // waited about 1.3 s and then 2 s more.
    const SLOW: Duration = Duration::from_millis(1200);
    let files = Files::new()?;
    let long = prompt(4 * CH);
    let mut experts = None;
    let mut model = files.whole_at(&FP8, &mut experts, AROUND)?;
    let (want, _) = read_counted(&mut model, &long, ALONE)?;
    let (sampling, mut random) = (greedy(), Random::new(0));
    // An ordinary call that reads a chunk on one card, to its end on the card.
    let mut step = Duration::ZERO;
    for _ in 0..3 {
        let mut session = model.session(long.len() + DRAWN)?;
        let started = Instant::now();
        model.read(&long, &mut session, &sampling, &mut random)?;
        model.synchronize()?;
        step = step.max(started.elapsed());
    }
    // For the record: the same call after the card had nothing to do for the deadline, as after a
    // hang.
    std::thread::sleep(DEADLINE);
    let idle_step = {
        let mut session = model.session(long.len() + DRAWN)?;
        let started = Instant::now();
        model.read(&long, &mut session, &sampling, &mut random)?;
        model.synchronize()?;
        started.elapsed()
    };

    let mut front = files.front_at(&FP8, 8, None, AROUND)?;
    front.set_timeout(DEADLINE);
    front.poke(Some(Poke::SlowChunk(SLOW)));
    model.attach_front(front)?;
    let mut left = model.session(long.len() + DRAWN)?;
    let n = model.read(&long, &mut left, &sampling, &mut random)?;
    assert_eq!((n, model.last_read().piped), (Progress::Read(CH), 1));
    // The band is in the wait before chunk 1 of it.
    model.close(left);

    let (release, hang) = std::sync::mpsc::channel();
    let front = model.front_mut().expect("attached");
    front.poke(Some(Poke::NeverAnswer(hang)));
    let late = front.late_chunks();
    model.poison_kv(Some(PIPED));
    let mut session = model.session(long.len() + DRAWN)?;
    let started = Instant::now();
    let first = model.read(&long, &mut session, &sampling, &mut random)?;
    model.synchronize()?;
    let took = started.elapsed();
    // The chunk that the call above left: it reads on one card now.
    let started = Instant::now();
    let second = model.read(&long, &mut session, &sampling, &mut random)?;
    model.synchronize()?;
    let upgraded = started.elapsed();
    let Progress::Read(n) = second else {
        panic!("{second:?}: the prompt is longer than a chunk")
    };
    let mut calls = vec![first, second];
    let mut rest = &long[n..];
    let token = loop {
        match model.read(rest, &mut session, &sampling, &mut random)? {
            Progress::Drawn(id) => break id,
            Progress::Read(n) => {
                calls.push(Progress::Read(n));
                rest = &rest[n..];
            }
        }
    };
    let digest = model.digest(&session)?;
    model.close(session);
    // The band that answered for the prompt before in this call is late, not dead: the front lives
    // until a whole deadline passes in silence. It does once the reader is let go and ends: the
    // next prompt finds it dead.
    let c = counters(&model);
    assert_eq!((c.prompts, c.fell_back, c.up), (2, 1, true));
    drop(release);
    let (got, _) = read_counted(&mut model, &long, PIPED)?;
    assert_eq!((got.piped, &got.answer), (0, &want.answer));
    println!(
        "ONE DEADLINE took_ms={} deadline_ms={} step_ms={} calls={calls:?}",
        took.as_millis(),
        DEADLINE.as_millis(),
        step.as_millis()
    );
    println!(
        "ONE DEADLINE a chunk on one card: warm {step:?}, after {DEADLINE:?} idle {idle_step:?}, \
         the chunk left by the call that ran out {upgraded:?}"
    );
    let late = model.front().expect("attached").late_chunks() - late;
    assert_eq!(late, 1, "the drain waited for a chunk of the prompt let go");
    assert_eq!(
        first,
        Progress::Read(0),
        "the call that ran out reads nothing"
    );
    assert!(took >= DEADLINE, "the front did not hang: {took:?}");
    assert!(
        took < DEADLINE + step,
        "{took:?}: more than the deadline and an ordinary step, {step:?}"
    );
    assert_eq!(calls[1..], [Progress::Read(CH); 3]);
    assert_eq!((digest, token), (want.answer.read, want.answer.tokens[0]));
    let c = counters(&model);
    assert_eq!((c.prompts, c.fell_back, c.up), (2, 1, false));
    assert_eq!(c.passed_by[PassedBy::Dead as usize], 1);
    println!("ONE DEADLINE OK {c:?}");
    model.stream.context().check_err()?;
    Ok(())
}

/// A front whose band would not leave the reserve free on its card is refused before anything
/// loads, and says what it would take.
#[test]
#[ignore = "requires CUDA"]
fn gpu_a_band_that_does_not_fit_its_card_is_refused_before_it_loads() -> Result<()> {
    let files = Files::new()?;
    let dir = files.dir().to_path_buf();
    let budget = Front::band_budget(&dir, 2, AROUND, &FP8)?;
    let cards = rllm_cuda::list_cards().map_err(|e| RuntimeError::Invalid(e.to_string()))?;
    let card = cards[0].total_bytes;
    let mut options = FrontOptions::new(2, 0);
    options.positions = AROUND;
    options.kv.format = &FP8;
    options.reserve_bytes = card - budget.total() + 1;
    let started = Instant::now();
    let err = Front::open_with(dir.clone(), dir, options).err();
    let err = err.expect("a band that leaves too little").to_string();
    assert!(err.contains("the band needs"), "{err}");
    assert!(started.elapsed() < Duration::from_secs(5));
    assert!(budget.kv_pages > 0 && budget.weights > 0);
    println!("FRONT BUDGET REFUSED {budget}: {err}");
    Ok(())
}

/// Turns the attached front on or off.
fn front_on(model: &mut Model<'_>, on: bool) {
    model.front_mut().expect("attached").set_on(on);
}

/// Keeps `blocks` blocks of `first` and nothing else, read on one card or through the front.
fn keep(model: &mut Model<'_>, first: &[u32], piped: bool) -> Result<()> {
    forget(model);
    front_on(model, piped);
    let got = read(model, first, PIPED)?;
    front_on(model, true);
    let chunks = first.len().div_ceil(CH);
    let want = if piped && chunks > 2 { chunks } else { 0 };
    assert_eq!((got.cached, got.piped), (0, want));
    Ok(())
}

/// A prompt whose first `hit` blocks are kept, and `rest` tokens after them. Restored with a band
/// of `k` layers that is seeded, it reads as restored on one card, from kept prefixes written on
/// one card and through the front. A rest under [`SEED_MIN_CHUNKS`] chunks reads on one card.
fn seeded_through_the_front(
    formats: &[&'static KvFormat],
    k: usize,
    hits: &[usize],
    rests: &[usize],
) -> Result<()> {
    let files = Files::new()?;
    let most = hits.iter().max().expect("a hit") * CH + rests.iter().max().expect("a rest");
    let positions = most + DRAWN + 1;
    for &format in formats {
        let mut experts = None;
        let mut model = files.whole_at(format, &mut experts, positions)?;
        model.keep_prefixes(None)?;
        model.attach_front(files.front_at(format, k, None, positions)?)?;
        for &hit in hits {
            for &rest in rests {
                let first = prompt(hit * CH + 1);
                let later = prompt(hit * CH + rest);
                let chunks = rest.div_ceil(CH);
                let case = format!("{format} k={k} hit={hit} rest={rest}");
                keep(&mut model, &first, false)?;
                front_on(&mut model, false);
                let want = read(&mut model, &later, ALONE)?;
                front_on(&mut model, true);
                assert_eq!((want.cached, want.piped), (hit * CH, 0), "{case}");
                let before = counters(&model);
                for (store, piped) in [("one card", false), ("the front", true)] {
                    keep(&mut model, &first, piped)?;
                    let got = read(&mut model, &later, PIPED)?;
                    let case = format!("{case} kept through {store}");
                    assert_eq!(got.cached, hit * CH, "{case}");
                    assert_eq!(got.answer, want.answer, "{case}");
                    if chunks < SEED_MIN_CHUNKS {
                        assert_eq!((got.piped, got.seeded), (0, 0), "{case}");
                    } else {
                        assert_eq!((got.piped, got.seeded), (chunks, hit * CH), "{case}");
                    }
                    println!(
                        "PIPE SEEDED OK {case} chunks={chunks} piped={} seeded={}",
                        got.piped, got.seeded
                    );
                }
                let c = counters(&model);
                let short = PassedBy::RestoredShort as usize;
                if chunks < SEED_MIN_CHUNKS {
                    assert_eq!(c.passed_by[short] - before.passed_by[short], 2, "{case}");
                } else {
                    let seeded = c.seeded_tokens - before.seeded_tokens;
                    assert_eq!(seeded, 2 * (hit * CH) as u64, "{case}");
                }
            }
        }
        let front = model.detach_front().expect("attached");
        assert_eq!(front.error(), None);
        model.stream.context().check_err()?;
    }
    Ok(())
}

/// Hits of 1, 8 and 9 blocks, a rest of three chunks, of four and of six, in both formats, with a
/// band of 10 layers. And a rest of two chunks, which reads on one card.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC. Takes minutes"]
fn gpu_a_restored_prompt_reads_on_through_a_seeded_band() -> Result<()> {
    let rests = [CH + 5, 2 * CH + 3, 3 * CH + 3, 6 * CH];
    seeded_through_the_front(&FORMATS, 10, &[1, 8, 9], &rests)
}

/// As the tests above past 262,144 tokens, in the pages and the 4 bits of a server for a million:
/// the band, with one layer of KV, is seeded with 129 blocks and reads on from there.
#[test]
#[ignore = "requires CUDA with 14 GB free, and NVRTC. Takes minutes"]
fn gpu_a_restored_prompt_past_262144_tokens_reads_on_through_a_seeded_band() -> Result<()> {
    let format = &crate::kv_format::FP4B;
    seeded_through_the_front(&[format], 4, &[129], &[3 * CH + 3])
}

/// As above, with a band of 2 layers, which holds no KV: the seed is its state alone.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC"]
fn gpu_a_band_without_kv_is_seeded_with_its_state() -> Result<()> {
    seeded_through_the_front(&[&FP8], 2, &[1, 9], &[2 * CH + 3])
}

/// What a read with a poke left: the digest after the prompt and the first token, or why there
/// is none.
fn poked_read(model: &mut Model<'_>, prompt: &[u32]) -> Result<(Option<String>, Option<u32>)> {
    model.poison_kv(Some(PIPED));
    let (sampling, mut random) = (greedy(), Random::new(0));
    let opened = model.open_prompt(prompt, None, prompt.len() + DRAWN)?;
    let mut session = opened.session;
    let first = model.prefill_and_draw(prompt, &mut session, &sampling, &mut random);
    let read = model.digest(&session).ok();
    model.close(session);
    Ok((read, first.ok()))
}

/// The recurrent arrays of the band are filled with a strange byte before it is seeded. With the
/// whole seed the prompt reads as on one card. Without the KV of layer 3, the convolution of layer
/// 0, the PLE history or the n-gram context it does not.
///
/// The tail of layer 3 is the exception: at the seed, a multiple of 2,048 tokens, it holds no
/// token, and `qsa_index_chunk_fused` zeroes all of it unread in the first chunk after. No bit of
/// the prompt depends on it, so no comparison of the answer can see it left out. The band reads
/// its seed back from the card for that: every part left out, the tail too, has to be named there.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC"]
fn gpu_a_seed_that_leaves_anything_out_is_noticed() -> Result<()> {
    const FILL: Option<u8> = Some(0x5a);
    let files = Files::new()?;
    let (hit, rest) = (2, 3 * CH + 3);
    let (first, later) = (prompt(hit * CH + 1), prompt(hit * CH + rest));
    let positions = later.len() + DRAWN + 1;
    let mut experts = None;
    let mut model = files.whole_at(&FP8, &mut experts, positions)?;
    model.keep_prefixes(None)?;
    model.attach_front(files.front_at(&FP8, 10, None, positions)?)?;
    keep(&mut model, &first, false)?;
    front_on(&mut model, false);
    let want = read(&mut model, &later, ALONE)?;
    front_on(&mut model, true);

    let poke = |model: &mut Model<'_>, leave_out, check| {
        let front = model.front_mut().expect("attached");
        front.poke(Some(Poke::Seed {
            fill: FILL,
            leave_out,
            check,
        }));
    };
    poke(&mut model, None, true);
    keep(&mut model, &first, false)?;
    let got = read(&mut model, &later, PIPED)?;
    assert_eq!((got.piped, got.seeded), (4, hit * CH));
    assert_eq!(
        got.answer, want.answer,
        "the whole seed over the filled state"
    );
    let front = model.front().expect("attached");
    assert_eq!(front.last_refusal(), None, "the whole seed reads back");
    println!("PIPE SEED FILLED OK seeded={}", got.seeded);

    let parts = [
        ("kv.layer3", SeedPart::Kv(3), "03.kv0", true),
        (
            "tail.layer3",
            SeedPart::Piece(Piece::Tail(3)),
            "03.tail",
            false,
        ),
        (
            "conv.layer0",
            SeedPart::Piece(Piece::Conv(0)),
            "00.conv",
            true,
        ),
        (
            "ple.history",
            SeedPart::Piece(Piece::PleHistory),
            "ple.history",
            true,
        ),
        ("ngram.context", SeedPart::Context, "ngram.context", true),
    ];
    let refused = PassedBy::Refused as usize;
    let mut missed = Vec::new();
    for (name, part, named, shows) in parts {
        poke(&mut model, Some(part), false);
        keep(&mut model, &first, false)?;
        let (digest, first_token) = poked_read(&mut model, &later)?;
        let report = model.last_read().clone();
        assert_eq!((report.piped, report.seeded), (4, hit * CH), "{name}");
        assert_eq!(model.front().expect("attached").error(), None, "{name}");
        let differs = digest.as_ref() != Some(&want.answer.read)
            || first_token != Some(want.answer.tokens[0]);
        if differs != shows {
            missed.push(name);
        }

        // The same seed, read back on the band.
        poke(&mut model, Some(part), true);
        keep(&mut model, &first, false)?;
        let before = counters(&model).passed_by[refused];
        let got = read(&mut model, &later, PIPED)?;
        let front = model.front().expect("attached");
        let why = front.last_refusal().unwrap_or_default().to_owned();
        let caught = got.piped == 0 && why.contains(named);
        if !caught {
            missed.push(name);
        }
        assert_eq!(
            got.answer, want.answer,
            "{name}: refused, it reads on one card"
        );
        assert_eq!(counters(&model).passed_by[refused], before + 1, "{name}");
        println!(
            "PIPE SEED POKED {name} answer_differs={differs} token={first_token:?} want={} \
             read_back={why}",
            want.answer.tokens[0]
        );
    }
    front_on(&mut model, true);
    model.front_mut().expect("attached").poke(None);
    keep(&mut model, &first, false)?;
    let got = read(&mut model, &later, PIPED)?;
    assert_eq!(got.answer, want.answer, "without pokes");
    assert!(missed.is_empty(), "the comparison missed {missed:?}");
    model.stream.context().check_err()?;
    Ok(())
}

/// A fault while the band is seeded: a session closed after its first restore. The band lets the
/// prompt go, holds no KV page, and the next prompts go through the front bit for bit, a seeded one
/// too.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC"]
fn gpu_a_prompt_closed_while_its_band_is_seeded_lets_it_go() -> Result<()> {
    let files = Files::new()?;
    let (hit, rest) = (9, 3 * CH + 3);
    let (first, later) = (prompt(hit * CH + 1), prompt(hit * CH + rest));
    let fresh = prompt(4 * CH);
    let positions = later.len() + DRAWN + 1;
    let mut experts = None;
    let mut model = files.whole_at(&FP8, &mut experts, positions)?;
    model.keep_prefixes(None)?;
    model.attach_front(files.front_at(&FP8, 10, None, positions)?)?;
    forget(&mut model);
    let (want_fresh, _) = read_counted(&mut model, &fresh, ALONE)?;
    keep(&mut model, &first, false)?;
    front_on(&mut model, false);
    let want = read(&mut model, &later, ALONE)?;
    front_on(&mut model, true);

    let (sampling, mut random) = (greedy(), Random::new(0));
    // The last time the seed takes long enough that the close comes while it goes on for sure.
    for slow in [false, false, true] {
        keep(&mut model, &first, false)?;
        let front = model.front_mut().expect("attached");
        let late = front.late_chunks();
        front.poke(slow.then_some(Poke::SlowSeed(Duration::from_secs(20))));
        let opened = model.open_prompt(&later, None, later.len() + DRAWN)?;
        let mut session = opened.session;
        let n = model.read(&later, &mut session, &sampling, &mut random)?;
        assert_eq!(n, Progress::Read(8 * CH), "the first restore");
        model.close(session);
        let front = model.front_mut().expect("attached");
        front.poke(None);
        let started = Instant::now();
        front.settle()?;
        let settled = started.elapsed();
        let (pages, late) = (front.band_kv_pages(), front.late_chunks() - late);
        assert_eq!(pages, 0);
        assert!(late <= 1, "{late}");
        if slow {
            assert_eq!(late, 0, "no chunk of a prompt let go while seeded");
            assert!(settled < Duration::from_secs(5), "{settled:?}");
        }
        assert_eq!(front.error(), None);
        let (got, _) = read_counted(&mut model, &fresh, PIPED)?;
        assert_eq!((got.piped, &got.answer), (4, &want_fresh.answer));
        keep(&mut model, &first, false)?;
        let got = read(&mut model, &later, PIPED)?;
        assert_eq!((got.piped, got.seeded), (4, hit * CH));
        assert_eq!(got.answer, want.answer);
        println!(
            "PIPE SEED CANCELLED OK slow={slow} pages={pages} late={late} settled_ms={}",
            settled.as_millis()
        );
    }
    model.stream.context().check_err()?;
    Ok(())
}

/// A band that is not seeded by the deadline. The rest of the prompt reads on one card bit for bit,
/// the front lives, and the next prompts go through it, a seeded one too.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC"]
fn gpu_a_band_seeded_too_late_leaves_the_rest_to_one_card() -> Result<()> {
    const DEADLINE: Duration = Duration::from_millis(1500);
    let files = Files::new()?;
    let (hit, rest) = (2, 3 * CH + 3);
    let (first, later) = (prompt(hit * CH + 1), prompt(hit * CH + rest));
    let positions = later.len() + DRAWN + 1;
    let mut experts = None;
    let mut model = files.whole_at(&FP8, &mut experts, positions)?;
    model.keep_prefixes(None)?;
    let mut front = files.front_at(&FP8, 10, None, positions)?;
    front.set_timeout(DEADLINE);
    model.attach_front(front)?;
    keep(&mut model, &first, false)?;
    front_on(&mut model, false);
    let want = read(&mut model, &later, ALONE)?;
    front_on(&mut model, true);

    let slow = Poke::SlowSeed(4 * DEADLINE);
    model.front_mut().expect("attached").poke(Some(slow));
    keep(&mut model, &first, false)?;
    model.poison_kv(Some(PIPED));
    let (sampling, mut random) = (greedy(), Random::new(0));
    let opened = model.open_prompt(&later, None, later.len() + DRAWN)?;
    let mut session = opened.session;
    let started = Instant::now();
    let first_token = model.prefill_and_draw(&later, &mut session, &sampling, &mut random)?;
    let took = started.elapsed();
    let report = session.read_report().clone();
    let digest = model.digest(&session)?;
    model.close(session);
    assert_eq!(
        (digest, first_token),
        (want.answer.read.clone(), want.answer.tokens[0])
    );
    assert!(report.fell_back && report.piped == 0, "{report:?}");
    assert!(took >= DEADLINE && took < 3 * DEADLINE, "{took:?}");
    let front = model.front_mut().expect("attached");
    assert_eq!(front.error(), None);
    let c = front.counters();
    assert_eq!((c.prompts, c.fell_back, c.seeded_tokens), (1, 1, 0));
    front.poke(None);
    println!("PIPE SEED LATE OK in {:.3} s: {c:?}", took.as_secs_f64());

    keep(&mut model, &first, false)?;
    let got = read(&mut model, &later, PIPED)?;
    assert_eq!((got.piped, got.seeded), (4, hit * CH));
    assert_eq!(got.answer, want.answer);
    // The band let the pages of the prompt go when it was read.
    let front = model.front_mut().expect("attached");
    front.settle()?;
    assert_eq!(
        front.band_kv_pages(),
        0,
        "the band let the prompt it read go"
    );
    assert_eq!(front.error(), None);

    // A seeded prompt that the band refuses, which it says only when the first chunk is waited
    // for, calls after the first restore: it never counts in `prompts`, not even for a while. No
    // number of `/metrics` goes down.
    model
        .front_mut()
        .expect("attached")
        .poke(Some(Poke::Refuse));
    keep(&mut model, &first, false)?;
    let before = counters(&model);
    let opened = model.open_prompt(&later, None, later.len() + DRAWN)?;
    let mut session = opened.session;
    let (sampling, mut random) = (greedy(), Random::new(0));
    let (mut rest, mut prompts) = (&later[..], Vec::new());
    loop {
        let progress = model.read(rest, &mut session, &sampling, &mut random)?;
        prompts.push(counters(&model).prompts as i64 - before.prompts as i64);
        match progress {
            Progress::Read(n) => rest = &rest[n..],
            Progress::Drawn(_) => break,
        }
    }
    model.close(session);
    model.front_mut().expect("attached").poke(None);
    let refused = PassedBy::Refused as usize;
    let more = counters(&model).passed_by[refused] - before.passed_by[refused];
    assert!(
        prompts.iter().all(|&n| n == 0),
        "prompts after each call {prompts:?}"
    );
    assert_eq!(more, 1);
    println!("PIPE SEED REFUSED OK prompts after each call {prompts:?}");
    model.stream.context().check_err()?;
    Ok(())
}

/// The second reading of the fixes, finding 2: the band of a seeded prompt says it opened, and
/// answers chunk 0 only after the deadline of the call. Slowness there is the seed's (3.2): the
/// rest of the prompt reads on one card bit for bit, the front lives, and the next prompts go
/// through it, a seeded one too.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC"]
fn gpu_a_seeded_band_late_with_chunk_0_leaves_the_rest_to_one_card() -> Result<()> {
    const DEADLINE: Duration = Duration::from_millis(1500);
    let files = Files::new()?;
    let (hit, rest) = (2, 3 * CH + 3);
    let (first, later) = (prompt(hit * CH + 1), prompt(hit * CH + rest));
    let fresh = prompt(4 * CH);
    let positions = later.len() + DRAWN + 1;
    let mut experts = None;
    let mut model = files.whole_at(&FP8, &mut experts, positions)?;
    model.keep_prefixes(None)?;
    let mut front = files.front_at(&FP8, 10, None, positions)?;
    front.set_timeout(DEADLINE);
    model.attach_front(front)?;
    forget(&mut model);
    front_on(&mut model, false);
    let (want_fresh, _) = read_counted(&mut model, &fresh, ALONE)?;
    assert_eq!(want_fresh.piped, 0);
    keep(&mut model, &first, false)?;
    front_on(&mut model, false);
    let want = read(&mut model, &later, ALONE)?;
    front_on(&mut model, true);

    // The band opens at once, and waits longer than the deadline before chunk 0. It has answered
    // well before the next prompt opens: the rest takes four chunks on one card.
    let slow = Poke::SlowChunk(DEADLINE * 3 / 2);
    model.front_mut().expect("attached").poke(Some(slow));
    keep(&mut model, &first, false)?;
    let before = counters(&model);
    model.poison_kv(Some(PIPED));
    let (sampling, mut random) = (greedy(), Random::new(0));
    let opened = model.open_prompt(&later, None, later.len() + DRAWN)?;
    let mut session = opened.session;
    let first_token = model.prefill_and_draw(&later, &mut session, &sampling, &mut random)?;
    let report = session.read_report().clone();
    let digest = model.digest(&session)?;
    model.close(session);
    assert_eq!(
        (digest, first_token),
        (want.answer.read.clone(), want.answer.tokens[0])
    );
    assert!(report.fell_back && report.piped == 0, "{report:?}");
    let front = model.front_mut().expect("attached");
    let why = front.last_refusal().unwrap_or_default().to_owned();
    assert_eq!(front.error(), None, "the front lives: {why}");
    assert!(why.contains("did not read chunk 0"), "{why}");
    let c = front.counters();
    let more = (c.prompts - before.prompts, c.fell_back - before.fell_back);
    assert_eq!((more, c.up), ((1, 1), true));
    assert_eq!(c.seeded_tokens - before.seeded_tokens, (hit * CH) as u64);
    println!("PIPE SEED CHUNK 0 LATE OK: {why}; {c:?}");

    let (got, _) = read_counted(&mut model, &fresh, PIPED)?;
    assert_eq!((got.piped, &got.answer), (4, &want_fresh.answer));
    keep(&mut model, &first, false)?;
    let got = read(&mut model, &later, PIPED)?;
    assert_eq!((got.piped, got.seeded), (4, hit * CH));
    assert_eq!(got.answer, want.answer);
    assert_eq!(model.front().expect("attached").error(), None);
    println!("PIPE SEED CHUNK 0 LATE OK, then piped and seeded");
    model.stream.context().check_err()?;
    Ok(())
}

/// The second reading of the fixes, finding 1: before it orders chunk `c + 2`, the engine thread
/// waits for the main card's own copy of chunk `c` out of its slot, within the deadline of the
/// call. The main card is held up past it: the band is not at fault. The rest of the prompt reads
/// on one card bit for bit, every call says what it read, the front lives, and the next prompt
/// goes through it.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC"]
fn gpu_a_main_card_late_with_its_own_copy_leaves_the_front_alive() -> Result<()> {
    const DEADLINE: Duration = Duration::from_millis(2000);
    let files = Files::new()?;
    let long = prompt(4 * CH);
    let mut experts = None;
    let mut model = files.whole_at(&FP8, &mut experts, AROUND)?;
    let (want, said) = read_counted(&mut model, &long, ALONE)?;
    let mut front = files.front_at(&FP8, 8, None, AROUND)?;
    front.set_timeout(DEADLINE);
    model.attach_front(front)?;

    model.poison_kv(Some(PIPED));
    let (sampling, mut random) = (greedy(), Random::new(0));
    let mut session = model.session(long.len() + DRAWN)?;
    let n = model.read(&long, &mut session, &sampling, &mut random)?;
    assert_eq!((n, model.last_read().piped), (Progress::Read(CH), 1));
    // The main stream stands still for longer than the deadline before the call that reads chunk
    // 1 queues its copy up; the band is ahead.
    super::reuse::stall(&model.stream, 3 * DEADLINE.as_millis() as u64 / 2);
    let (mut calls, mut rest) = (vec![CH], &long[CH..]);
    let token = loop {
        match model.read(rest, &mut session, &sampling, &mut random)? {
            Progress::Drawn(id) => break id,
            Progress::Read(n) => {
                calls.push(n);
                rest = &rest[n..];
            }
        }
    };
    let report = session.read_report().clone();
    let digest = model.digest(&session)?;
    model.close(session);
    assert_eq!(
        (digest, token),
        (want.answer.read.clone(), want.answer.tokens[0])
    );
    assert_eq!(calls, said);
    assert!(report.fell_back && report.piped == 2, "{report:?}");
    let front = model.front_mut().expect("attached");
    let why = front.last_refusal().unwrap_or_default().to_owned();
    assert_eq!(front.error(), None, "the front lives: {why}");
    assert!(why.contains("did not copy slot 1"), "{why}");
    let c = front.counters();
    assert_eq!((c.prompts, c.fell_back, c.up), (1, 1, true));
    println!("PIPE MAIN COPY LATE OK calls={calls:?}: {why}; {c:?}");

    let (got, _) = read_counted(&mut model, &long, PIPED)?;
    assert_eq!((got.piped, &got.answer), (4, &want.answer));
    assert_eq!(model.front().expect("attached").error(), None);
    println!("PIPE MAIN COPY LATE OK, then piped");
    model.stream.context().check_err()?;
    Ok(())
}
