//! On the made-up model of the real shape: a front that comes back after it dies, one that hangs,
//! the one deadline of a call that heard the band, the label of a prompt that is cancelled, and the
//! waits for the front. As in `front.rs`, the band runs on a context of its own of the one card of
//! this machine: these tests show the logic and the bits, not the speed.
use super::front::{ALONE, CH, Files, PIPED, greedy, prompt};
use super::*;
use crate::model::front::{self as pipe, Poke};
use std::sync::mpsc;

const STEPS: usize = 16;
const AT: usize = 4 * CH + STEPS;
const SERVER_TIMEOUT: Duration = Duration::from_secs(1);
/// The deadline of the warm-up of a front that comes back here, as the server's default.
const W: Duration = WARM_UP_TIMEOUT;

/// The digest after the prompt and every token drawn from it.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Answer {
    read: String,
    tokens: Vec<u32>,
}

fn answer(
    model: &mut Model<'_>,
    session: &mut Session,
    first: u32,
    random: &mut Random,
) -> Result<Answer> {
    let read = model.digest(session)?;
    let sampling = greedy();
    let mut tokens = vec![first];
    for i in 0..STEPS {
        let feed = Feed {
            session,
            tokens: &tokens[i..=i],
            sampling: &sampling,
            random,
        };
        tokens.extend(model.step(&mut [feed]).remove(0)?);
    }
    assert_eq!(tokens.len(), STEPS + 1);
    Ok(Answer { read, tokens })
}

/// What one prompt did.
struct Read {
    answer: Answer,
    piped: usize,
    fell_back: bool,
    /// How long each call of [`Model::read`] took, to the end of its work on the card.
    calls: Vec<Duration>,
}

/// Reads `prompt` in a new session chunk by chunk, and closes it.
fn read(model: &mut Model<'_>, prompt: &[u32], pattern: u32) -> Result<Read> {
    read_with(model, prompt, pattern, nothing)
}

fn read_with(
    model: &mut Model<'_>,
    prompt: &[u32],
    pattern: u32,
    mut between: impl FnMut(&mut Model<'_>) -> Result<()>,
) -> Result<Read> {
    model.poison_kv(Some(pattern));
    let (sampling, mut random) = (greedy(), Random::new(0));
    let mut session = model.session(prompt.len() + STEPS)?;
    let mut rest = prompt;
    let mut calls = Vec::new();
    let token = loop {
        let started = Instant::now();
        let progress = model.read(rest, &mut session, &sampling, &mut random)?;
        model.synchronize()?;
        calls.push(started.elapsed());
        between(model)?;
        match progress {
            Progress::Drawn(id) => break id,
            Progress::Read(n) => rest = &rest[n..],
        }
    };
    let report = session.read_report().clone();
    let answer = answer(model, &mut session, token, &mut random)?;
    model.close(session);
    Ok(Read {
        answer,
        piped: report.piped,
        fell_back: report.fell_back,
        calls,
    })
}

fn totals(model: &Model<'_>) -> FrontCounters {
    model.front_totals().expect("a front was attached")
}

/// Prompts that the totals counted: through the front, and by every reason not.
fn counted(c: &FrontCounters) -> u64 {
    c.prompts + c.passed_by.iter().sum::<u64>()
}

/// No counter of `after` is below the one of `before`.
fn grew(before: &FrontCounters, after: &FrontCounters, case: &str) {
    let pairs = [
        ("prompts", before.prompts, after.prompts),
        ("tokens", before.tokens, after.tokens),
        ("seeded_tokens", before.seeded_tokens, after.seeded_tokens),
        ("fell_back", before.fell_back, after.fell_back),
        ("waits", before.waits, after.waits),
        ("waits_first", before.waits_first, after.waits_first),
        ("deaths", before.deaths, after.deaths),
        ("hangs", before.hangs, after.hangs),
        ("revive_tries", before.revive_tries, after.revive_tries),
        ("revives", before.revives, after.revives),
    ];
    for (name, was, is) in pairs {
        assert!(is >= was, "{case}: {name} went from {was} to {is}");
    }
    for i in 0..PassedBy::COUNT {
        assert!(
            after.passed_by[i] >= before.passed_by[i],
            "{case}: passed_by[{i}]"
        );
        let tokens = (before.passed_by_tokens[i], after.passed_by_tokens[i]);
        assert!(tokens.1 >= tokens.0, "{case}: passed_by_tokens[{i}]");
    }
    let times = [
        ("wait", before.wait, after.wait),
        ("wait_first", before.wait_first, after.wait_first),
        ("wait_longest", before.wait_longest, after.wait_longest),
    ];
    for (name, was, is) in times {
        assert!(is >= was, "{case}: {name} went from {was:?} to {is:?}");
    }
}

/// How the tests bring a front of `k` layers back: as the server does, with a backoff of 1 ms so
/// that a try is due at once, and the band of the made-up checkpoint.
fn keep_alive(model: &mut Model<'_>, files: &Files, k: usize, positions: usize) {
    let dir = files.dir().to_path_buf();
    // The checkpoint on disk holds fewer layers than the model of the real shape that the band is
    // made of: the card is asked for room for a band of 2 of its layers, which fits.
    let mut options = FrontOptions::new(2, 0);
    options.positions = positions;
    options.kv.format = &FP8;
    // The main model is on the same card here: the card is asked for room for the band alone.
    options.reserve_bytes = 0;
    let mut revive = Revive::new(dir.clone(), dir, options);
    revive.backoff = Backoff::new(Duration::from_millis(1), 100);
    revive.warm_up = W;
    let timeout = model.front().expect("attached").timeout();
    model.make_fronts_with(files.maker(&FP8, k, positions, timeout));
    model.keep_front_alive(revive);
}

/// Calls [`Model::tend_front`] every [`TEND`] until `done` says so, for a minute at most, and
/// calls `between` between two turns. The turns it saw, in order and without repeats.
fn tend_until(
    model: &mut Model<'_>,
    mut done: impl FnMut(&Model<'_>, FrontTurn) -> bool,
    mut between: impl FnMut(&mut Model<'_>) -> Result<()>,
) -> Result<Vec<(FrontTurn, Option<FrontState>)>> {
    let started = Instant::now();
    let mut seen = Vec::new();
    loop {
        let turn = model.tend_front(Instant::now());
        let state = (turn, model.front_state());
        if seen.last() != Some(&state) {
            seen.push(state);
        }
        if done(model, turn) {
            return Ok(seen);
        }
        assert!(
            started.elapsed() < Duration::from_secs(60),
            "no end after {seen:?}"
        );
        between(model)?;
        std::thread::sleep(TEND);
    }
}

fn nothing(_: &mut Model<'_>) -> Result<()> {
    Ok(())
}

/// The warm-up of the server after [`FrontTurn::WarmUp`]: a prompt of three chunks through the
/// new front, under the deadline `W`. Then the front is warmed, and the longest wait put back.
fn warm_up(model: &mut Model<'_>, want: &Answer) -> Result<Vec<Duration>> {
    let before = totals(model);
    let warm = prompt(WARM_UP_TOKENS);
    let got = read_with(model, &warm, PIPED, |model| {
        assert_eq!(model.tend_front(Instant::now()), FrontTurn::WarmUp);
        assert_eq!(model.front_state(), Some(FrontState::Reviving));
        assert!(!totals(model).up);
        assert!(!model.reads_between(), "nothing goes between its chunks");
        Ok(())
    })?;
    assert_eq!((got.piped, &got.answer), (3, want), "the warm-up");
    model.front_warmed(Instant::now(), Ok(()));
    assert!(model.reads_between(), "the front is warm");
    model.set_front_wait_longest(before.wait_longest);
    assert_eq!(totals(model).wait_longest, before.wait_longest);
    Ok(got.calls)
}

/// A session that decodes through all that a test does, a step at a time: the longest time
/// between two of its tokens.
struct Decoding {
    session: Session,
    token: u32,
    random: Random,
    last: Instant,
    longest: Duration,
    steps: usize,
}

impl Decoding {
    fn new(model: &mut Model<'_>, prompt: &[u32], steps: usize) -> Result<Self> {
        let (sampling, mut random) = (greedy(), Random::new(0));
        let mut session = model.session(prompt.len() + steps + 1)?;
        let token = model.prefill_and_draw(prompt, &mut session, &sampling, &mut random)?;
        Ok(Self {
            session,
            token,
            random,
            last: Instant::now(),
            longest: Duration::ZERO,
            steps,
        })
    }

    /// What comes before this is no gap between two tokens that the test measures.
    fn mark(&mut self) {
        self.last = Instant::now();
    }

    fn step(&mut self, model: &mut Model<'_>) -> Result<()> {
        assert!(self.steps > 0, "the decoder must run through every revival");
        let sampling = greedy();
        let feed = Feed {
            session: &mut self.session,
            tokens: &[self.token],
            sampling: &sampling,
            random: &mut self.random,
        };
        self.token = model.step(&mut [feed]).remove(0)?[0];
        model.synchronize()?;
        self.steps -= 1;
        self.longest = self.longest.max(self.last.elapsed());
        self.last = Instant::now();
        Ok(())
    }
}

/// Five deaths of the front and five revivals in a row in one model. Each time the dead front goes
/// once no prompt is on its way, a prompt opened in the gap counts as `reviving` and reads on one
/// card, the new front takes the hang of the one that died and the deadline `W` for its warm-up,
/// which reads bit for bit, then its old deadline, and the next prompt goes through it bit for bit.
/// No counter ever goes down, every prompt counts once, and a session that decodes meanwhile never
/// waits more than `W` and two chunks between two tokens.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC. Takes minutes"]
fn gpu_a_dead_front_comes_back_five_times_and_counts_on() -> Result<()> {
    let files = Files::new()?;
    let mut experts = None;
    let mut model = files.whole_for_two(&FP8, &mut experts)?;
    let (long, short) = (prompt(4 * CH), prompt(CH + 5));
    let want = read(&mut model, &long, ALONE)?;
    let chunk = want.calls.iter().copied().max().expect("calls");
    let want_local = read(&mut model, &prompt(CH + 1), ALONE)?.answer;
    let want_warm = read(&mut model, &prompt(WARM_UP_TOKENS), ALONE)?.answer;
    let hang = Duration::from_secs(7);
    let mut front = files.front(&FP8, 8, None)?;
    front.set_hang(hang);
    front.set_timeout(SERVER_TIMEOUT);
    let timeout = front.timeout();
    model.attach_front(front)?;
    keep_alive(&mut model, &files, 8, AT);
    assert_eq!(model.front_state(), Some(FrontState::Live));

    let mut decoding = Decoding::new(&mut model, &short, 4 * CH - short.len())?;
    let mut sent = 1;
    let mut samples = vec![totals(&model)];
    let mut warm_calls = Vec::new();
    let reviving = PassedBy::Reviving as usize;
    for cycle in 1..=5 {
        let case = format!("cycle {cycle}");
        model
            .front_mut()
            .expect("attached")
            .poke(Some(Poke::FailAt(1)));
        let got = read(&mut model, &long, PIPED)?;
        sent += 1;
        assert_eq!((got.piped, got.fell_back), (1, true), "{case}");
        assert_eq!(
            got.answer, want.answer,
            "{case}: the prompt the front died in"
        );
        assert_eq!(model.front_state(), Some(FrontState::Dead), "{case}");
        samples.push(totals(&model));

        // It goes at the next turn, and a try starts once its reader ended. The gaps between two
        // tokens count from here: the prompts that the test reads meanwhile do not.
        decoding.mark();
        let turns = tend_until(
            &mut model,
            |m, _| m.front_state() == Some(FrontState::Reviving),
            |m| decoding.step(m),
        )?;
        assert!(model.front().is_none(), "{case}");
        let gap = totals(&model);
        assert!(!gap.up, "{case}: front_up is 0 in the gap");
        assert_eq!(gap.band_kv_pages, 0, "{case}");
        // A prompt that opens while the try is under way.
        let before = gap.passed_by[reviving];
        let got = read(&mut model, &long, PIPED)?;
        sent += 1;
        assert_eq!(
            (got.piped, &got.answer),
            (0, &want.answer),
            "{case}: in the gap"
        );
        assert_eq!(totals(&model).passed_by[reviving], before + 1, "{case}");
        samples.push(totals(&model));

        decoding.mark();
        let more = tend_until(
            &mut model,
            |_, turn| turn == FrontTurn::WarmUp,
            |m| decoding.step(m),
        )?;
        let front = model.front().expect("attached for the warm-up");
        assert_eq!(front.timeout(), W);
        assert_eq!(
            front.timeout(),
            W.max(timeout),
            "{case}: the deadline of the warm-up"
        );
        assert_eq!(
            (front.hang(), front.live()),
            (hang, true),
            "{case}: the deadline, hang and switch of the front that died"
        );
        assert_eq!(model.front_state(), Some(FrontState::Reviving), "{case}");
        let before = totals(&model);
        let mut turn = |m: &mut Model<'_>| {
            assert_eq!(m.tend_front(Instant::now()), FrontTurn::WarmUp);
            assert_eq!(m.front_state(), Some(FrontState::Reviving));
            assert!(!totals(m).up);
            decoding.step(m)
        };
        let local = read_with(&mut model, &prompt(CH + 1), ALONE, &mut turn)?;
        assert_eq!(
            (local.piped, local.fell_back, local.calls.len()),
            (0, false, 2)
        );
        assert_eq!(local.answer, want_local);
        warm_calls.extend(local.calls);
        let warm = read_with(&mut model, &prompt(WARM_UP_TOKENS), PIPED, turn)?;
        assert_eq!((warm.piped, &warm.answer), (3, &want_warm));
        warm_calls.extend(warm.calls);
        model.front_warmed(Instant::now(), Ok(()));
        model.set_front_wait_longest(before.wait_longest);
        assert_eq!(totals(&model).wait_longest, before.wait_longest);
        sent += 2;
        decoding.step(&mut model)?;
        let front = model.front().expect("warmed");
        assert_eq!(
            front.timeout(),
            timeout,
            "{case}: the old deadline after the warm-up"
        );
        assert_eq!(model.front_state(), Some(FrontState::Live), "{case}");
        let c = totals(&model);
        assert_eq!(
            (c.deaths, c.revive_tries, c.revives),
            (cycle, cycle, cycle),
            "{case}"
        );
        assert_eq!(c.hangs, 0, "{case}");
        println!("REVIVE {case} turns={turns:?} then {more:?}");

        let got = read(&mut model, &long, PIPED)?;
        sent += 1;
        assert_eq!(
            (got.piped, &got.answer),
            (4, &want.answer),
            "{case}: through the new front"
        );
        samples.push(totals(&model));
    }
    for pair in samples.windows(2) {
        grew(&pair[0], &pair[1], "the totals");
    }
    let c = totals(&model);
    assert!(c.up);
    assert_eq!(counted(&c), sent, "every prompt counts once: {c:?}");
    let slowest = warm_calls.iter().copied().max().expect("warm-ups");
    println!(
        "REVIVE OK five times: longest gap between two tokens {:?} (W {W:?}, a chunk on one card \
         {chunk:?}); the slowest call of a warm-up {slowest:?}, so W = 2 x {slowest:?} = {:?}; \
         totals {c:?}",
        decoding.longest,
        2 * slowest
    );
    assert!(decoding.longest <= W + 2 * chunk, "{:?}", decoding.longest);
    model.close(decoding.session);
    model.stream.context().check_err()?;
    Ok(())
}

/// A dead front goes, and a band loaded for it comes, only once no prompt is on its way. A prompt
/// read in part keeps the dead front attached; one read in part and closed does not; a prompt read
/// in part while the band loads holds it back, and the warm-up runs after it. Every prompt reads
/// bit for bit.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC"]
fn gpu_a_front_goes_and_comes_only_between_prompts() -> Result<()> {
    let files = Files::new()?;
    let mut experts = None;
    let mut model = files.whole_for_two(&FP8, &mut experts)?;
    let long = prompt(4 * CH);
    let want = read(&mut model, &long, ALONE)?.answer;
    let want_warm = read(&mut model, &prompt(WARM_UP_TOKENS), ALONE)?.answer;
    model.attach_front(files.front(&FP8, 8, None)?)?;
    keep_alive(&mut model, &files, 8, AT);
    let (sampling, mut random) = (greedy(), Random::new(0));
    let mut sent = 0;

    // The front dies in the second chunk of a prompt, which reads on to its end on one card.
    model
        .front_mut()
        .expect("attached")
        .poke(Some(Poke::FailAt(1)));
    model.poison_kv(Some(PIPED));
    let mut session = model.session(long.len() + STEPS)?;
    sent += 1;
    let mut rest = &long[..];
    for _ in 0..2 {
        let Progress::Read(n) = model.read(rest, &mut session, &sampling, &mut random)? else {
            panic!("four chunks")
        };
        rest = &rest[n..];
    }
    assert_eq!(model.front_state(), Some(FrontState::Dead));
    assert!(!model.between_prompts(), "the prompt is on its way");
    for _ in 0..3 {
        assert_eq!(model.tend_front(Instant::now()), FrontTurn::Idle);
        std::thread::sleep(TEND);
    }
    assert!(
        model.front().is_some(),
        "it stays while the prompt is on its way"
    );
    let token = loop {
        match model.read(rest, &mut session, &sampling, &mut random)? {
            Progress::Drawn(id) => break id,
            Progress::Read(n) => rest = &rest[n..],
        }
    };
    assert_eq!(answer(&mut model, &mut session, token, &mut random)?, want);
    // Read in part and closed: nothing is on its way after it.
    let mut left = model.session(long.len() + 3)?;
    sent += 1;
    let n = model.read(&long, &mut left, &sampling, &mut random)?;
    assert_eq!(n, Progress::Read(CH));
    model.close(session);
    assert!(
        !model.between_prompts(),
        "a prompt read in part is on its way"
    );
    model.close(left);
    assert!(
        model.between_prompts(),
        "nothing is on its way after a close"
    );
    model.tend_front(Instant::now());
    assert!(model.front().is_none(), "the dead front went");
    // A try whose band fails to load: the front stays dead, and the next try comes.
    model.fail_next_front_load();
    tend_until(&mut model, |m, _| totals(m).revive_tries == 1, nothing)?;
    assert_eq!(model.front_state(), Some(FrontState::Dead));

    // A prompt read in part while the band loads: the band waits, and so does the warm-up.
    tend_until(
        &mut model,
        |m, _| m.front_state() == Some(FrontState::Reviving),
        nothing,
    )?;
    model.poison_kv(Some(PIPED));
    let mut session = model.session(long.len() + STEPS)?;
    sent += 1;
    let n = model.read(&long, &mut session, &sampling, &mut random)?;
    assert_eq!(n, Progress::Read(CH));
    let held = tend_until(&mut model, |_, turn| turn == FrontTurn::Hold, nothing)?;
    let mut rest = &long[CH..];
    let token = loop {
        assert_eq!(model.tend_front(Instant::now()), FrontTurn::Hold);
        assert!(
            model.front().is_none(),
            "no front comes while a prompt is on its way"
        );
        match model.read(rest, &mut session, &sampling, &mut random)? {
            Progress::Drawn(id) => break id,
            Progress::Read(n) => rest = &rest[n..],
        }
    };
    assert_eq!(session.read_report().piped, 0);
    assert_eq!(answer(&mut model, &mut session, token, &mut random)?, want);
    model.close(session);
    assert_eq!(model.tend_front(Instant::now()), FrontTurn::WarmUp);
    assert_eq!(totals(&model).passed_by[PassedBy::Reviving as usize], 1);
    for no_prefix in [false, true] {
        use crate::engine::{RequestFlags, Runner};
        let flags = RequestFlags {
            no_prefix,
            ..Default::default()
        };
        let mut client = Runner::open_request(&mut &mut model, 1, &flags, &long, None, AT)?.session;
        let before = totals(&model);
        let first = model.prefill_and_draw(&long, &mut client, &sampling, &mut random)?;
        assert_eq!(client.read_report().piped, 0, "client during warm-up");
        assert_eq!(answer(&mut model, &mut client, first, &mut random)?, want);
        model.close(client);
        assert_eq!(model.tend_front(Instant::now()), FrontTurn::WarmUp);
        assert_eq!(
            totals(&model).passed_by[PassedBy::Reviving as usize],
            before.passed_by[PassedBy::Reviving as usize] + 1
        );
        sent += 1;
    }
    warm_up(&mut model, &want_warm)?;
    sent += 1;
    let got = read(&mut model, &long, PIPED)?;
    sent += 1;
    assert_eq!((got.piped, &got.answer), (4, &want));
    let c = totals(&model);
    assert_eq!(counted(&c), sent, "{c:?}");
    assert_eq!(c.passed_by[PassedBy::Reviving as usize], 3, "{c:?}");
    assert_eq!(c.passed_by[PassedBy::Dead as usize], 1, "{c:?}");
    println!("REVIVE BETWEEN PROMPTS OK held {held:?}: {c:?}");
    model.stream.context().check_err()?;
    Ok(())
}

/// The reader of a dead front stops later than a drop would wait for it. The slots stay until it
/// ended, then the page-locked bytes are those before the front was attached, and only then does a
/// try start.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC"]
fn gpu_a_reader_that_stops_late_gives_its_slots_back_before_a_try() -> Result<()> {
    const DEADLINE: Duration = Duration::from_millis(2000);
    let files = Files::new()?;
    let mut experts = None;
    let mut model = files.whole_for_two(&FP8, &mut experts)?;
    let long = prompt(4 * CH);
    let want = read(&mut model, &long, ALONE)?.answer;
    let want_warm = read(&mut model, &prompt(WARM_UP_TOKENS), ALONE)?.answer;
    let before = pipe::slot_bytes();
    let mut front = files.front(&FP8, 8, None)?;
    front.set_timeout(DEADLINE);
    front.set_hang(Duration::from_secs(60));
    model.attach_front(front)?;
    let attached = pipe::slot_bytes();
    assert!(attached > before);
    keep_alive(&mut model, &files, 8, AT);
    let (late, stop) = mpsc::channel::<()>();
    let front = model.front_mut().expect("attached");
    front.poke(Some(Poke::LateStop(stop)));
    front.poke(Some(Poke::FailAt(1)));
    let got = read(&mut model, &long, PIPED)?;
    assert_eq!((got.piped, &got.answer), (1, &want));
    model.tend_front(Instant::now());
    assert!(model.front().is_none(), "it went");
    let stopped = Instant::now();
    // Past the deadline of a drop: the reader is still there, and holds the slots.
    while stopped.elapsed() < DEADLINE * 3 / 2 {
        model.tend_front(Instant::now());
        assert_eq!(pipe::slot_bytes(), attached);
        assert_eq!(
            totals(&model).revive_tries,
            0,
            "no try while the reader holds on"
        );
        assert_eq!(model.front_state(), Some(FrontState::Dead));
        std::thread::sleep(TEND);
    }
    drop(late);
    // The turn that frees the slots may start the try too, after it.
    tend_until(&mut model, |m, _| totals(m).revive_tries > 0, nothing)?;
    let freed = pipe::slot_bytes();
    let turns = tend_until(&mut model, |_, turn| turn == FrontTurn::WarmUp, nothing)?;
    warm_up(&mut model, &want_warm)?;
    let got = read(&mut model, &long, PIPED)?;
    assert_eq!((got.piped, &got.answer), (4, &want));
    assert_eq!(model.front().expect("back").timeout(), DEADLINE);
    let c = totals(&model);
    println!(
        "REVIVE AFTER A LATE STOP OK: page-locked {before} -> {attached} -> {freed} bytes when \
         the try started, then {turns:?}: {c:?}"
    );
    assert_eq!(freed, before, "the try came after the slots went back");
    assert_eq!((c.revive_tries, c.revives), (1, 1));
    model.stream.context().check_err()?;
    Ok(())
}

/// After a prompt ends, the reader stays busy with no prompt waiting for it. Below the hang it is
/// only slow, and the front lives; past it the front is `hung` within the hang and a turn, and no
/// try starts while its reader holds on, however due. Once the reader ends the front is `dead`, a
/// try starts, and the front comes back.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC"]
fn gpu_a_band_that_hangs_with_no_prompt_is_found_and_a_slow_one_is_not() -> Result<()> {
    const HANG: Duration = Duration::from_millis(3000);
    let files = Files::new()?;
    let mut experts = None;
    let mut model = files.whole_for_two(&FP8, &mut experts)?;
    let long = prompt(4 * CH);
    let want = read(&mut model, &long, ALONE)?.answer;
    let want_warm = read(&mut model, &prompt(WARM_UP_TOKENS), ALONE)?.answer;
    let mut front = files.front(&FP8, 8, None)?;
    front.set_hang(HANG);
    model.attach_front(front)?;
    keep_alive(&mut model, &files, 8, AT);

    // Slow: busy for a third of the hang after the prompt ends. It took the release before the
    // last read returned, while the digest and the close ran: that counts too.
    let (busy, hold) = mpsc::channel::<()>();
    let front = model.front_mut().expect("attached");
    front.poke(Some(Poke::BusyOnRelease(hold)));
    let got = read(&mut model, &long, PIPED)?;
    assert_eq!((got.piped, &got.answer), (4, &want));
    let ended = Instant::now();
    let mut busy = Some(busy);
    while ended.elapsed() < 2 * HANG {
        if ended.elapsed() >= HANG / 3 {
            busy = None;
        }
        assert_eq!(model.tend_front(Instant::now()), FrontTurn::Idle);
        assert_eq!(
            model.front_state(),
            Some(FrontState::Live),
            "slow is not hung"
        );
        std::thread::sleep(TEND);
    }
    assert!(busy.is_none());
    let got = read(&mut model, &long, PIPED)?;
    assert_eq!((got.piped, &got.answer), (4, &want));

    // Hung.
    let (busy, hold) = mpsc::channel::<()>();
    let front = model.front_mut().expect("attached");
    front.poke(Some(Poke::BusyOnRelease(hold)));
    let got = read(&mut model, &long, PIPED)?;
    assert_eq!((got.piped, &got.answer), (4, &want));
    let stopped = model
        .front()
        .expect("attached")
        .busy_since()
        .expect("holding the release");
    let mut last = Instant::now();
    let mut step = Duration::ZERO;
    let turns = tend_until(
        &mut model,
        |m, _| {
            let now = Instant::now();
            step = step.max(now - last);
            last = now;
            !totals(m).up
        },
        nothing,
    )?;
    let found = last - stopped;
    assert_eq!(model.front_state(), Some(FrontState::Hung));
    let held = Instant::now();
    while held.elapsed() < 2 * HANG {
        model.tend_front(Instant::now());
        assert_eq!(model.front_state(), Some(FrontState::Hung));
        assert_eq!(
            totals(&model).revive_tries,
            0,
            "a hung front is never tried"
        );
        std::thread::sleep(TEND);
    }
    assert!(model.front().is_none(), "it went, and its reader holds on");
    let c = totals(&model);
    assert_eq!((c.deaths, c.hangs), (1, 1));
    // The prompts meanwhile read on one card, and count as dead.
    let got = read(&mut model, &long, PIPED)?;
    assert_eq!((got.piped, &got.answer), (0, &want));
    assert_eq!(totals(&model).passed_by[PassedBy::Dead as usize], 1);
    drop(busy);
    let back = tend_until(&mut model, |_, turn| turn == FrontTurn::WarmUp, nothing)?;
    warm_up(&mut model, &want_warm)?;
    let got = read(&mut model, &long, PIPED)?;
    assert_eq!((got.piped, &got.answer), (4, &want));
    assert_eq!(model.front().expect("back").hang(), HANG);
    let c = totals(&model);
    println!(
        "HANG OK found in {found:?} (hang {HANG:?}, a turn {step:?}) after {turns:?}, back after \
         {back:?}: {c:?}"
    );
    assert!(found <= HANG + step, "{found:?}");
    assert_eq!((c.deaths, c.hangs, c.revive_tries, c.revives), (1, 1, 1, 1));
    model.stream.context().check_err()?;
    Ok(())
}

/// Chunk 0 starts while the main card restores the prefix. Its wait runs out, but the
/// band finishes the chunk less than one hang after the prompt lets it go.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC"]
fn gpu_a_late_reader_lives_when_hang_equals_timeout() -> Result<()> {
    let files = Files::new()?;
    let first = prompt(2 * CH + 1);
    let later = prompt(6 * CH);
    let positions = later.len() + STEPS;
    let mut experts = None;
    let mut model = files.whole_at(&FP8, &mut experts, positions)?;
    model.keep_prefixes(None)?;
    let (sampling, mut random) = (greedy(), Random::new(0));
    let mut session = model.open_prompt(&first, None, positions)?.session;
    model.prefill_and_draw(&first, &mut session, &sampling, &mut random)?;
    model.close(session);
    model.settle_prefixes();

    let mut front = files.front_at(&FP8, 10, None, positions)?;
    front.set_timeout(SERVER_TIMEOUT);
    front.set_hang(SERVER_TIMEOUT);
    front.poke(Some(Poke::SlowChunk(SERVER_TIMEOUT * 3 / 2)));
    model.attach_front(front)?;
    keep_alive(&mut model, &files, 10, positions);
    let mut session = model.open_prompt(&later, None, positions)?.session;
    let mut rest = &later[..];
    loop {
        let progress = model.read(rest, &mut session, &sampling, &mut random)?;
        model.tend_front(Instant::now());
        assert_eq!(model.front_state(), Some(FrontState::Live));
        match progress {
            Progress::Read(n) => rest = &rest[n..],
            Progress::Drawn(_) => break,
        }
    }
    assert!(session.read_report().fell_back);
    model.close(session);
    let got = read(&mut model, &prompt(4 * CH), PIPED)?;
    assert_eq!((got.piped, got.fell_back), (4, false));
    let c = totals(&model);
    assert_eq!((c.fell_back, c.hangs, c.deaths), (1, 0, 0));
    Ok(())
}

/// The band reads a chunk of a prompt let go for most of the deadline of the drain of the next
/// prompt, then chunk 0 of that one comes after the deadline. The front lives, the prompt reads on
/// one card bit for bit, and the next prompt goes through the front bit for bit.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC"]
fn gpu_a_band_late_after_the_drain_lives_and_the_next_prompt_pipes() -> Result<()> {
    const DEADLINE: Duration = Duration::from_millis(2000);
    let files = Files::new()?;
    let long = prompt(4 * CH);
    let mut experts = None;
    let mut model = files.whole_for_two(&FP8, &mut experts)?;
    let want = read(&mut model, &long, ALONE)?.answer;
    let mut front = files.front(&FP8, 8, None)?;
    front.set_timeout(DEADLINE);
    front.poke(Some(Poke::SlowChunk(DEADLINE * 3 / 5)));
    model.attach_front(front)?;
    let (sampling, mut random) = (greedy(), Random::new(0));
    let mut left = model.session(long.len() + 3)?;
    let n = model.read(&long, &mut left, &sampling, &mut random)?;
    assert_eq!((n, model.last_read().piped), (Progress::Read(CH), 1));
    // The band is in the wait before chunk 1 of it, which it reads after all.
    model.close(left);

    let front = model.front_mut().expect("attached");
    front.poke(Some(Poke::SlowChunk(DEADLINE * 3 / 4)));
    let before = front.counters();
    let started = Instant::now();
    let got = read(&mut model, &long, PIPED)?;
    let took = started.elapsed();
    let front = model.front().expect("attached");
    let why = front.last_refusal().unwrap_or_default().to_owned();
    assert_eq!(front.error(), None, "the front lives: {why}");
    assert!(why.contains("did not read chunk 0"), "{why}");
    assert_eq!((got.piped, got.fell_back, &got.answer), (0, true, &want));
    assert_eq!(got.calls.len(), 5, "the call that ran out reads nothing");
    let c = front.counters();
    assert_eq!(
        (c.prompts, c.fell_back),
        (before.prompts + 1, before.fell_back + 1)
    );
    assert!(c.up);
    let got = read(&mut model, &long, PIPED)?;
    assert_eq!((got.piped, &got.answer), (4, &want));
    assert_eq!(model.front().expect("attached").error(), None);
    println!("LATE AFTER THE DRAIN OK in {took:?}: {why}; {c:?}");
    model.stream.context().check_err()?;
    Ok(())
}

/// The other way round (only a reader silent for a whole deadline is dead): a band silent from
/// chunk 0 of a long prompt is dead by its deadline also when that prompt is not the first. Before
/// it, a prompt read whole through the front, whose release the band answered long ago; or one
/// closed after a chunk, whose last chunk and release the band answered long ago. Neither answer is
/// work of this call, so neither makes it late. Each prompt reads on one card bit for bit, and the
/// front is down at once.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC"]
fn gpu_a_band_silent_from_chunk_0_of_a_later_prompt_is_dead_by_its_deadline() -> Result<()> {
    const DEADLINE: Duration = Duration::from_millis(2000);
    let files = Files::new()?;
    let long = prompt(4 * CH);
    let mut experts = None;
    let mut model = files.whole_for_two(&FP8, &mut experts)?;
    let want = read(&mut model, &long, ALONE)?;
    let chunk = want.calls.iter().copied().max().expect("calls");
    let (sampling, mut random) = (greedy(), Random::new(0));
    for case in [
        "after a whole prompt",
        "after a prompt closed after a chunk",
    ] {
        let mut front = files.front(&FP8, 8, None)?;
        front.set_timeout(DEADLINE);
        front.set_hang(Duration::from_secs(600));
        model.attach_front(front)?;
        match case {
            "after a whole prompt" => {
                let got = read(&mut model, &long, PIPED)?;
                assert_eq!((got.piped, &got.answer), (4, &want.answer), "{case}");
            }
            _ => {
                let mut left = model.session(long.len() + 3)?;
                let n = model.read(&long, &mut left, &sampling, &mut random)?;
                assert_eq!((n, model.last_read().piped), (Progress::Read(CH), 1));
                model.close(left);
                // The band reads chunk 1 to its end and answers the release, unheard.
                std::thread::sleep(DEADLINE);
            }
        }
        let (release, hang) = mpsc::channel::<()>();
        model
            .front_mut()
            .expect("attached")
            .poke(Some(Poke::NeverAnswer(hang)));
        let started = Instant::now();
        let got = read(&mut model, &long, PIPED)?;
        let took = started.elapsed();
        let front = model.front().expect("attached");
        let error = front.error().map(str::to_owned);
        let c = front.counters();
        println!(
            "SILENT FROM CHUNK 0 {case}: {took:?} (deadline {DEADLINE:?}), {error:?}, refusal {:?}",
            front.last_refusal()
        );
        assert_eq!((got.piped, &got.answer), (0, &want.answer), "{case}");
        assert!(got.fell_back, "{case}");
        let error = error.unwrap_or_else(|| panic!("{case}: late, not dead: {c:?}"));
        assert!(error.contains("no answer for chunk 0"), "{case}: {error}");
        assert!(!c.up, "{case}: front_up is 0 at once");
        assert!(took >= DEADLINE, "{case}: {took:?}");
        assert!(took < DEADLINE + 6 * chunk, "{case}: {took:?}");
        drop(release);
    }
    model.stream.context().check_err()?;
    Ok(())
}

/// Wait for the reader to reach the chosen side of the send before closing.
fn reply(
    front: &mut Front,
    chunk: Option<usize>,
    slow: bool,
) -> impl FnOnce(&mut Model<'_>, Session) + use<> {
    let (reached, wait) = mpsc::channel();
    let (release, hold) = mpsc::channel();
    front.poke(Some(Poke::Reply {
        chunk,
        reached,
        hold: slow.then_some(hold),
    }));
    move |model, session| {
        wait.recv_timeout(pipe::TIMEOUT)
            .expect("reader reached the reply");
        model.close(session);
        drop(release);
    }
}

/// What a cancel did to the counters: (prompts, cancelled) more than `before`.
fn more(model: &Model<'_>, before: &FrontCounters) -> (u64, u64) {
    let c = model.front_counters().expect("attached");
    let cancelled = PassedBy::Cancelled as usize;
    (
        c.prompts - before.prompts,
        c.passed_by[cancelled] - before.passed_by[cancelled],
    )
}

/// A session closed before the engine thread heard the band say "opened", while it is seeded,
/// counts as `cancelled`, whether the band said it already or not; one closed after 1, 2 and 3
/// chunks counts as a prompt, whether the band read ahead or not. Each counts once, also after the
/// band answered all, and with every prompt sent the counters add up to the prompts sent.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC"]
fn gpu_a_cancelled_prompt_counts_once_by_what_the_engine_heard() -> Result<()> {
    let files = Files::new()?;
    let (hit, rest) = (2, 3 * CH + 3);
    let (first, later) = (prompt(hit * CH + 1), prompt(hit * CH + rest));
    let long = prompt(4 * CH);
    let positions = later.len() + 16 + 1;
    let mut experts = None;
    let mut model = files.whole_at(&FP8, &mut experts, positions)?;
    model.keep_prefixes(None)?;
    model.attach_front(files.front_at(&FP8, 10, None, positions)?)?;
    let (sampling, mut random) = (greedy(), Random::new(0));
    let keep = |model: &mut Model<'_>| -> Result<()> {
        model.settle_prefixes();
        model.reuse.as_mut().expect("kept").store.clear();
        model.front_mut().expect("attached").set_on(false);
        let opened = model.open_prompt(&first, None, first.len() + 3)?;
        let mut session = opened.session;
        let (sampling, mut random) = (greedy(), Random::new(0));
        model.prefill_and_draw(&first, &mut session, &sampling, &mut random)?;
        model.close(session);
        model.settle_prefixes();
        model.front_mut().expect("attached").set_on(true);
        Ok(())
    };
    let start = model.front_counters().expect("attached");
    let mut sent = 0;

    // While seeded: the band said "opened" before the close, unheard; or it is still seeding.
    for slow in [false, true] {
        keep(&mut model)?;
        sent += 2;
        let front = model.front_mut().expect("attached");
        let cancel = reply(front, None, slow);
        let before = front.counters();
        let opened = model.open_prompt(&later, None, later.len() + 16)?;
        let mut session = opened.session;
        let n = model.read(&later, &mut session, &sampling, &mut random)?;
        assert_eq!(n, Progress::Read(hit * CH), "the first restore");
        assert!(!model.between_prompts(), "the prompt is on its way");
        cancel(&mut model, session);
        assert!(model.between_prompts());
        let case = format!("seeded, slow={slow}");
        assert_eq!(more(&model, &before), (0, 1), "{case}");
        let front = model.front_mut().expect("attached");
        front.poke(None);
        front.settle()?;
        assert_eq!(front.band_kv_pages(), 0, "{case}");
        assert_eq!(more(&model, &before), (0, 1), "{case}: once");
        println!("CANCELLED OK {case}");
    }
    // After "opened": the band read ahead, or waits before each chunk.
    for slow in [false, true] {
        for chunks in 1..=3 {
            sent += 1;
            let front = model.front_mut().expect("attached");
            let cancel = reply(front, Some(chunks), slow);
            let before = front.counters();
            let mut session = model.session(long.len() + 3)?;
            for c in 0..chunks {
                let n = model.read(&long[c * CH..], &mut session, &sampling, &mut random)?;
                assert_eq!(n, Progress::Read(CH));
            }
            cancel(&mut model, session);
            let case = format!("after {chunks} chunks, slow={slow}");
            assert_eq!(more(&model, &before), (1, 0), "{case}");
            tend_until(&mut model, |m, _| totals(m).band_kv_pages == 0, nothing)?;
            let front = model.front_mut().expect("attached");
            front.settle()?;
            assert_eq!(front.band_kv_pages(), 0, "{case}");
            assert_eq!(more(&model, &before), (1, 0), "{case}: once");
            println!("CANCELLED OK {case}");
        }
    }
    let got = read(&mut model, &long, PIPED)?;
    sent += 1;
    assert_eq!(got.piped, 4);
    let c = model.front_counters().expect("attached");
    // The prompts that `keep` read count as `off`.
    let off = c.passed_by[PassedBy::Off as usize] - start.passed_by[PassedBy::Off as usize];
    assert_eq!(off, 2, "one keep per order");
    assert_eq!(counted(&c) - counted(&start), sent, "{c:?}");
    assert_eq!(c.passed_by[PassedBy::Cancelled as usize], 2, "{c:?}");
    println!("CANCELLED OK, all counted once: {c:?}");
    model.stream.context().check_err()?;
    Ok(())
}

/// The waits for the front in the counters are those that the probe measures, one a chunk, the
/// waits for chunk 0 apart, and the longest of all.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC"]
fn gpu_the_waits_for_the_front_are_those_the_probe_measures() -> Result<()> {
    let files = Files::new()?;
    let mut experts = None;
    let mut model = files.whole_for_two(&FP8, &mut experts)?;
    let long = prompt(4 * CH);
    let want = read(&mut model, &long, ALONE)?.answer;
    model.attach_front(files.front(&FP8, 8, None)?)?;
    model.probe(true);
    let mut probed = Vec::new();
    for _ in 0..3 {
        let got = read(&mut model, &long, PIPED)?;
        assert_eq!((got.piped, &got.answer), (4, &want));
        probed.push(model.last_read().chunks.clone());
    }
    model.probe(false);
    let c = model.front_counters().expect("attached");
    let all: Vec<_> = probed.iter().flatten().collect();
    let first: Vec<_> = all.iter().filter(|p| p.chunk == 0).collect();
    assert_eq!(
        (c.waits, c.waits_first),
        (all.len() as u64, first.len() as u64)
    );
    assert_eq!((c.waits, c.waits_first), (12, 3));
    assert_eq!(c.wait, all.iter().map(|p| p.wait).sum::<Duration>());
    assert_eq!(c.wait_first, first.iter().map(|p| p.wait).sum::<Duration>());
    let longest = all.iter().map(|p| p.wait).max().expect("chunks");
    assert_eq!(c.wait_longest, longest);
    assert_eq!(totals(&model).wait_longest, longest);
    let mean = c.wait / c.waits as u32;
    let mean_first = c.wait_first / c.waits_first as u32;
    println!(
        "WAITS OK waits={} mean={mean:?} first={} mean_first={mean_first:?} longest={longest:?}",
        c.waits, c.waits_first
    );
    model.stream.context().check_err()?;
    Ok(())
}

/// For the record: how long the band of this card takes to be seeded with the longest hit that the
/// tests of kept prefixes have, 9 blocks, and to read chunk 0 after it, while the main card
/// restores the same blocks. A hit of 255K cannot be kept on this card.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC"]
fn gpu_the_seed_of_the_longest_hit_takes_this_long() -> Result<()> {
    let files = Files::new()?;
    let (hit, rest) = (9, 3 * CH + 3);
    let (first, later) = (prompt(hit * CH + 1), prompt(hit * CH + rest));
    let positions = later.len() + 16 + 1;
    let mut experts = None;
    let mut model = files.whole_at(&FP8, &mut experts, positions)?;
    model.keep_prefixes(None)?;
    model.attach_front(files.front_at(&FP8, 10, None, positions)?)?;
    let (sampling, mut random) = (greedy(), Random::new(0));
    let mut seeds = Vec::new();
    for _ in 0..3 {
        model.settle_prefixes();
        model.reuse.as_mut().expect("kept").store.clear();
        model.front_mut().expect("attached").set_on(false);
        let opened = model.open_prompt(&first, None, first.len() + 3)?;
        let mut session = opened.session;
        model.prefill_and_draw(&first, &mut session, &sampling, &mut random)?;
        model.close(session);
        model.settle_prefixes();
        model.front_mut().expect("attached").set_on(true);
        model.probe(true);
        let opened = model.open_prompt(&later, None, later.len() + 16)?;
        let mut session = opened.session;
        let started = Instant::now();
        let mut rest = &later[..];
        let mut restored = Duration::ZERO;
        loop {
            let progress = model.read(rest, &mut session, &sampling, &mut random)?;
            model.synchronize()?;
            if session.read_report().piped > 0 {
                break;
            }
            restored = started.elapsed();
            match progress {
                Progress::Read(n) => rest = &rest[n..],
                Progress::Drawn(_) => panic!("the rest is three chunks and more"),
            }
        }
        let to_chunk_0 = started.elapsed();
        let report = session.read_report().clone();
        model.close(session);
        model.probe(false);
        assert_eq!(report.seeded, hit * CH);
        let wait = report.chunks.first().map(|p| p.wait).unwrap_or_default();
        seeds.push((restored, wait, to_chunk_0));
    }
    for (restored, wait, to_chunk_0) in &seeds {
        println!(
            "SEED of {} tokens: the main card restored them in {restored:?}, then waited \
             {wait:?} for chunk 0; chunk 0 came {to_chunk_0:?} after the open",
            hit * CH
        );
    }
    model.stream.context().check_err()?;
    Ok(())
}
