//! A whole prompt read between two chunks of a long one, on the made-up model of the real shape. Every
//! prompt is held to itself read alone on one card: the digest after the read, the tokens after it and
//! the digest after those, and what the MTP layer has of it if one is attached.
//!
//! As in `front.rs`, the band runs on a context of its own of the one card, so these tests show the
//! logic and the bits, not the speed.
use super::{
    drafting::{attach, followed, logged_job},
    front::{ALONE, PIPED},
    images::{picture, tokens},
    *,
};
use crate::{
    engine::{Engine, Event, ReadOrder, RequestFlags, Runner},
    model::drafting::DraftFeed,
};
use std::sync::mpsc;

const CH: usize = PREFILL_CHUNK;
/// The long prompts: eight chunks, the last one not full.
const LONG: usize = 7 * CH + 701;
/// Blocks that the store has of a long prompt that restores its start. Five chunks are left.
const SEEDED: usize = 3;
/// Tokens of each answer.
const DRAWN: usize = 6;
/// The session that decodes at every step beside the two: its prompt, and the most that it draws.
const BESIDE: usize = 300;
const MOST: usize = 200;
const POSITIONS: usize = 8 * CH + 64;
/// KV for the long prompt, for the longest that goes between, and for the one that decodes.
const TOKENS: usize = 2 * POSITIONS + BESIDE + MOST;
const SESSIONS: usize = 3;
/// Layers of the band.
const K: usize = 8;

/// A prompt, and how many blocks at its start the store has before it opens.
struct Text {
    ids: Vec<u32>,
    images: Vec<PromptImage>,
    kept: usize,
}

impl Text {
    /// One that differs from those of other seeds in every block.
    fn new(seed: u64, len: usize) -> Self {
        Self {
            ids: tokens(seed, len),
            images: Vec::new(),
            kept: 0,
        }
    }
    fn kept(seed: u64, blocks: usize, rest: usize) -> Self {
        Self {
            kept: blocks,
            ..Self::new(seed, blocks * CH + rest)
        }
    }
    /// A later turn that has all whole blocks of this prompt in common with it.
    fn later(&self) -> Self {
        let blocks = (self.ids.len() - 1) / CH;
        let mut ids = self.ids[..blocks * CH].to_vec();
        ids.extend(tokens(99, 5));
        Self {
            ids,
            images: Vec::new(),
            kept: blocks,
        }
    }
}

/// What the MTP layer has of a session, by name. Nothing without one.
type Layer = Vec<(&'static str, String)>;

fn layer(model: &Model<'_>, session: &Session) -> Result<Layer> {
    match model.mtp() {
        Some(_) => followed(model, session),
        None => Ok(Vec::new()),
    }
}

/// What a prompt leaves.
struct Want {
    read: String,
    layer: Layer,
    tokens: Vec<u32>,
    end: String,
}

/// A prompt that is read.
struct Reading<'t> {
    text: &'t Text,
    session: Session,
    random: Random,
}

impl<'t> Reading<'t> {
    /// Opens it as the engine does.
    fn open(model: &mut Model<'_>, text: &'t Text, between: bool) -> Result<Self> {
        let flags = RequestFlags {
            between,
            ..RequestFlags::default()
        };
        Self::open_with(model, text, flags)
    }
    /// As `open`, without a plan of the kept prefixes: only the chunk that was staged says what the
    /// prompt was.
    fn open_plain(model: &mut Model<'_>, text: &'t Text, between: bool) -> Result<Self> {
        let flags = RequestFlags {
            between,
            no_prefix: true,
            ..RequestFlags::default()
        };
        Self::open_with(model, text, flags)
    }
    fn open_with(model: &mut Model<'_>, text: &'t Text, flags: RequestFlags) -> Result<Self> {
        let flags = RequestFlags {
            images: text.images.clone(),
            ..flags
        };
        let mut runner = &mut *model;
        let room = text.ids.len() + DRAWN;
        let opened = Runner::open_request(&mut runner, 0, &flags, &text.ids, None, room)?;
        assert_eq!(opened.cached, text.kept * CH, "what the store has of it");
        Ok(Self {
            text,
            session: opened.session,
            random: Random::new(3),
        })
    }
    /// One call of [`Model::read`].
    fn call(&mut self, model: &mut Model<'_>) -> Result<Progress> {
        let rest = &self.text.ids[self.session.len()..];
        let sampling = Sampling::default();
        let read = model.read(rest, &mut self.session, &sampling, &mut self.random)?;
        let (own, last) = (self.session.read_report(), model.last_read());
        assert_eq!((own.piped, own.fell_back), (last.piped, last.fell_back));
        Ok(read)
    }
    /// So many calls, none of which draws.
    fn calls(&mut self, model: &mut Model<'_>, count: usize) -> Result<()> {
        for _ in 0..count {
            let read = self.call(model)?;
            assert!(matches!(read, Progress::Read(_)), "it drew: {read:?}");
        }
        Ok(())
    }
    /// A call with another token at the start of the next chunk. What it says.
    fn call_with_another(&mut self, model: &mut Model<'_>) -> String {
        let mut rest = self.text.ids[self.session.len()..].to_vec();
        rest[0] ^= 1;
        let (len, sampling) = (self.session.len(), Sampling::default());
        let read = model.read(&rest, &mut self.session, &sampling, &mut self.random);
        assert_eq!(self.session.len(), len, "nothing more was read");
        read.expect_err("another prompt").to_string()
    }
    /// Breaks the session: a prompt that changes between two chunks.
    fn breaks(&mut self, model: &mut Model<'_>) {
        let error = self.call_with_another(model);
        assert!(error.contains("changed between two chunks"), "{error}");
        let error = self.call(model).expect_err("a broken session");
        assert!(error.to_string().contains("failed before"), "{error}");
    }
    fn read_all(&mut self, model: &mut Model<'_>) -> Result<u32> {
        loop {
            if let Progress::Drawn(first) = self.call(model)? {
                return Ok(first);
            }
        }
    }
    /// After its draw: the session as it answers, up to `most` tokens.
    fn answers(self, model: &Model<'_>, first: u32, most: usize) -> Result<Answering> {
        Ok(Answering {
            read: model.digest(&self.session)?,
            layer: layer(model, &self.session)?,
            session: self.session,
            random: self.random,
            tokens: vec![first],
            most,
        })
    }
}

/// A session past its prompt.
struct Answering {
    session: Session,
    random: Random,
    tokens: Vec<u32>,
    most: usize,
    read: String,
    layer: Layer,
}

impl Answering {
    fn over(&self) -> bool {
        self.tokens.len() >= self.most
    }
    /// Draws what is left, closes the session, and holds it all to `want`.
    fn finish(mut self, model: &mut Model<'_>, want: &Want, case: &str) -> Result<()> {
        while !self.over() {
            step(model, std::slice::from_mut(&mut self))?;
        }
        let end = model.digest(&self.session)?;
        assert_eq!(self.read, want.read, "{case}: after the read");
        assert_eq!(self.layer, want.layer, "{case}: the MTP layer");
        assert_eq!(self.tokens, want.tokens, "{case}: the answer");
        assert_eq!(end, want.end, "{case}: after the answer");
        model.close(self.session);
        Ok(())
    }
}

/// One round of all that still answer, with two drafts each if there is a layer for them.
fn step(model: &mut Model<'_>, all: &mut [Answering]) -> Result<()> {
    let sampling = Sampling::default();
    let open: Vec<bool> = all.iter().map(|a| !a.over()).collect();
    let mut feeds = Vec::new();
    for a in all.iter_mut().filter(|a| !a.over()) {
        feeds.push(DraftFeed {
            token: *a.tokens.last().expect("the first"),
            depth: if a.session.drafts() { 2 } else { 0 },
            most: a.most - a.tokens.len(),
            end: &[],
            sampling: &sampling,
            session: &mut a.session,
            random: &mut a.random,
        });
    }
    if feeds.is_empty() {
        return Ok(());
    }
    let mut drawn = model.step_drafting(&mut feeds).into_iter();
    drop(feeds);
    for (a, _) in all.iter_mut().zip(open).filter(|(_, open)| *open) {
        let drawn = drawn.next().expect("one for each")?;
        assert!(drawn.fault.is_none(), "{:?}", drawn.fault);
        a.tokens.extend(drawn.tokens);
    }
    Ok(())
}

/// The prompt alone, read from its start on one card, and `count` tokens after it.
fn alone(model: &mut Model<'_>, text: &Text, count: usize) -> Result<Want> {
    model.poison_kv(Some(ALONE));
    let mut session = model.session(text.ids.len() + count)?;
    session.set_images(text.images.clone())?;
    session.set_pipe(false);
    let random = Random::new(3);
    let mut reading = Reading {
        text,
        session,
        random,
    };
    let first = reading.read_all(model)?;
    assert_eq!(model.last_read().piped, 0);
    let mut a = reading.answers(model, first, count)?;
    while !a.over() {
        step(model, std::slice::from_mut(&mut a))?;
    }
    let end = model.digest(&a.session)?;
    model.close(a.session);
    Ok(Want {
        read: a.read,
        layer: a.layer,
        tokens: a.tokens,
        end,
    })
}

/// Puts the start of `text` into the store: of a prompt that leaves it one token later.
fn keep(model: &mut Model<'_>, text: &Text) -> Result<()> {
    if text.kept == 0 {
        return Ok(());
    }
    let mut ids = text.ids[..=text.kept * CH].to_vec();
    *ids.last_mut().expect("one token more") ^= 1;
    let mut session = model.open_prompt(&ids, None, ids.len())?.session;
    session.set_pipe(false);
    let (sampling, mut random) = (Sampling::default(), Random::new(1));
    model.prefill_and_draw(&ids, &mut session, &sampling, &mut random)?;
    model.close(session);
    model.settle_prefixes();
    Ok(())
}

/// Empties the store, then puts the starts of `texts` there.
fn only_keep<'t>(model: &mut Model<'_>, texts: impl Iterator<Item = &'t Text>) -> Result<()> {
    model.settle_prefixes();
    model.reuse.as_mut().expect("kept").store.clear();
    texts.into_iter().try_for_each(|text| keep(model, text))
}

/// A prompt and what it leaves alone.
struct Known {
    text: Text,
    want: Want,
}

impl Known {
    fn new(model: &mut Model<'_>, text: Text) -> Result<Self> {
        let want = alone(model, &text, DRAWN)?;
        Ok(Self { text, want })
    }
}

/// How the long prompt is to go: the chunks that the front reads of it, and whether it falls back.
#[derive(Clone, Copy)]
struct Way {
    /// Calls after which its start is not yet restored whole.
    restoring: usize,
    piped: usize,
    fell_back: bool,
}

/// Reads `long`, and the prompts of `plan` between its chunks: each after so many calls for the long
/// one, whole. A session decodes after every call for any of them.
fn run(
    model: &mut Model<'_>,
    long: &Known,
    later: &Known,
    way: Way,
    plan: &[(usize, &Known)],
    case: &str,
) -> Result<()> {
    let started = Instant::now();
    let texts = plan.iter().map(|(_, k)| &k.text);
    only_keep(model, texts.chain([&long.text]))?;
    model.poison_kv(Some(PIPED));
    let beside = Text::new(90, BESIDE);
    let mut session = model.session(BESIDE + MOST)?;
    session.set_pipe(false);
    let random = Random::new(3);
    let mut reading = Reading {
        text: &beside,
        session,
        random,
    };
    let first = reading.read_all(model)?;
    // It stands first, and those that went between answer after it.
    let mut answering = vec![reading.answers(model, first, MOST)?];
    let before = model.front_counters();
    assert!(model.between_prompts() && model.reads_between(), "{case}");

    let mut a = Reading::open(model, &long.text, false)?;
    let (mut calls, mut read_between, mut took) = (0, 0, Vec::new());
    let first = loop {
        let one = Instant::now();
        let read = a.call(model)?;
        took.push(one.elapsed());
        calls += 1;
        if let Progress::Drawn(first) = read {
            break first;
        }
        assert!(!model.between_prompts(), "{case}: after call {calls}");
        // While it restores it is on its way and has no chunk staged.
        let plan_of_it = a.session.plan.as_ref();
        let restoring = plan_of_it.is_some_and(|plan| plan.hit.is_some());
        assert_eq!(restoring, calls <= way.restoring, "{case}: call {calls}");
        let accel = model.accel.as_ref().expect("the resident path");
        let staged = accel.staged.of(a.session.serial).is_some();
        assert!(!restoring || !staged, "{case}: call {calls}");
        step(model, &mut answering)?;
        for (i, &(at, short)) in plan.iter().enumerate() {
            if at != calls {
                continue;
            }
            let case = format!("{case}: {i}, of {} tokens", short.text.ids.len());
            // There is a slot for one of them only.
            while answering.len() > 1 {
                let done = answering.remove(1);
                done.finish(model, &plan[read_between - 1].1.want, &case)?;
            }
            assert!(model.reads_between(), "{case}");
            let mut b = Reading::open(model, &short.text, true)?;
            let first = loop {
                match b.call(model)? {
                    Progress::Drawn(first) => break first,
                    Progress::Read(_) => {
                        assert!(!model.between_prompts(), "{case}: both are on their way");
                        assert!(!model.reads_between(), "{case}: no third");
                        // Right after a restore it has read nothing of its own yet.
                        let steps = b.session.check().is_ok();
                        assert!(!steps || short.text.kept > 0, "{case}: in the middle");
                        step(model, &mut answering)?;
                    }
                }
            };
            let report = b.session.read_report();
            assert_eq!((report.piped, report.fell_back), (0, false), "{case}");
            assert!(!model.between_prompts(), "{case}: the long one is not read");
            assert!(model.reads_between(), "{case}: the next may go between");
            let b = b.answers(model, first, DRAWN)?;
            assert_eq!(b.read, short.want.read, "{case}: after the read");
            answering.push(b);
            read_between += 1;
            step(model, &mut answering)?;
        }
    };
    assert_eq!(read_between, plan.len(), "{case}: {calls} calls");
    assert!(model.between_prompts(), "{case}: all are read");
    let report = a.session.read_report().clone();
    assert_eq!(
        (report.piped, report.fell_back),
        (way.piped, way.fell_back),
        "{case}"
    );
    let seeded = if way.piped > 0 { long.text.kept } else { 0 };
    assert_eq!(report.seeded, seeded * CH, "{case}");
    if let (Some(before), Some(after)) = (before, model.front_counters()) {
        let past = |why: PassedBy| after.passed_by[why as usize] - before.passed_by[why as usize];
        let (between, dead) = (past(PassedBy::Between), past(PassedBy::Dead));
        assert_eq!(between + dead, plan.len() as u64, "{case}: {after:?}");
        assert!(dead == 0 || way.fell_back, "{case}: {after:?}");
        assert_eq!(past(PassedBy::Off), 0, "{case}: {after:?}");
        let more = (
            after.prompts - before.prompts,
            after.fell_back - before.fell_back,
        );
        assert_eq!(more, (1, u64::from(way.fell_back)), "{case}: {after:?}");
    }
    let a = a.answers(model, first, DRAWN)?;
    a.finish(model, &long.want, case)?;
    while answering.len() > 1 {
        let done = answering.remove(1);
        done.finish(model, &plan[read_between - 1].1.want, case)?;
    }
    let mut beside_it = answering.remove(0);
    beside_it.most = beside_it.tokens.len();
    let want = alone(model, &beside, beside_it.most)?;
    beside_it.finish(model, &want, "the one that decodes")?;

    // The store is whole after two that saved there at once: a later turn restores what the long
    // one kept.
    model.settle_prefixes();
    let mut turn = Reading::open(model, &later.text, false)?;
    let first = turn.read_all(model)?;
    let turn = turn.answers(model, first, DRAWN)?;
    turn.finish(model, &later.want, &format!("{case}: a later turn"))?;
    let took: Vec<u128> = took.iter().map(Duration::as_millis).collect();
    println!(
        "BETWEEN OK {case}: {} prompts between, {} chunks piped, seconds {:.1}, ms of the calls \
         for the long one {took:?}",
        plan.len(),
        way.piped,
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Ways for the long prompt to go.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Long {
    /// No front is attached.
    OneCard,
    Front,
    /// Its start comes from the store, for the band too.
    Seeded,
    /// The front fails when chunk 4 is taken: the chunk was staged for it, and is staged in full
    /// after others were read between.
    Fails,
    /// The front fails when the order after chunk 3 goes, with chunk 4 staged for it.
    OrderFails,
    /// The band is silent at chunk 4: one call waits for a whole deadline and reads nothing.
    Hangs,
}

impl Long {
    fn way(self) -> Way {
        let (piped, fell_back) = match self {
            Self::OneCard => (0, false),
            Self::Front => (8, false),
            Self::Seeded => (8 - SEEDED, false),
            Self::Fails | Self::OrderFails | Self::Hangs => (4, true),
        };
        Way {
            restoring: 0,
            piped,
            fell_back,
        }
    }
    /// The calls after which others are read: early, in the middle, and before the last chunk.
    fn places(self) -> [usize; 3] {
        match self {
            // The first call restores.
            Self::Seeded => [1, 3, 8 - SEEDED],
            // The fifth reads nothing.
            Self::Hangs => [4, 5, 8],
            _ => [1, 4, 7],
        }
    }
}

/// A prompt of every kind that goes between: of a chunk or less, of two and of five chunks, and with
/// four blocks from the store and a rest of one and of three chunks.
fn every_kind(model: &mut Model<'_>) -> Result<[Known; 6]> {
    let mut known = |text: Text| Known::new(model, text);
    Ok([
        known(Text::new(10, 300))?,
        known(Text::new(11, CH + 5))?,
        known(Text::kept(12, 4, 1500))?,
        known(Text::new(13, CH))?,
        known(Text::new(14, 4 * CH + 701))?,
        known(Text::kept(15, 4, 2 * CH + 3))?,
    ])
}

/// Every way of `ways` with prompts of every kind between. With `all` each kind stands at each place.
fn cells(format: &'static KvFormat, drafts: bool, ways: &[Long], all: bool) -> Result<()> {
    let fixture = Fixture::for_sessions(SESSIONS)?;
    fixture.with_kv(format, SESSIONS, POSITIONS, TOKENS, |model| {
        if drafts {
            attach(model, POSITIONS, SESSIONS, format)?;
        }
        model.keep_prefixes(None)?;
        let shorts = every_kind(model)?;
        let mut known = |text: Text| Known::new(model, text);
        let long = known(Text::new(1, LONG))?;
        let seeded = known(Text::kept(2, SEEDED, LONG - SEEDED * CH))?;
        let laters = [known(long.text.later())?, known(seeded.text.later())?];
        for &way in ways {
            let faulty = way.way().fell_back;
            if way != Long::OneCard && !faulty {
                model.attach_front(fixture.front(format, K, POSITIONS)?)?;
            }
            let (long, later) = match way {
                Long::Seeded => (&seeded, &laters[1]),
                _ => (&long, &laters[0]),
            };
            let turns = if all { 0..6 } else { 0..2 };
            for turn in turns {
                // Three kinds a turn, the other three in the next, each a place further on.
                let (half, shift) = (turn % 2, if all { turn / 2 } else { turn });
                let plan: Vec<_> = (0..3)
                    .map(|i| (way.places()[i], &shorts[3 * half + (i + shift) % 3]))
                    .collect();
                // Held until the prompts are read.
                let mut hold = None;
                if faulty {
                    drop(model.detach_front());
                    let mut front = fixture.front(format, K, POSITIONS)?;
                    let poke = match way {
                        Long::Fails => Poke::FailAt(4),
                        Long::OrderFails => Poke::OrderFailsAfter(3),
                        _ => {
                            // Longer than any chunk takes the band here.
                            front.set_timeout(Duration::from_secs(5));
                            let (reached, was_reached) = mpsc::channel();
                            let (release, held) = mpsc::channel::<()>();
                            hold = Some((release, was_reached));
                            Poke::Reply {
                                chunk: Some(4),
                                reached,
                                hold: Some(held),
                            }
                        }
                    };
                    front.poke(Some(poke));
                    model.attach_front(front)?;
                }
                let case = format!("{format} {way:?} drafts {drafts} turn {turn}");
                run(model, long, later, way.way(), &plan, &case)?;
                drop(hold);
            }
            if let Some(front) = model.detach_front() {
                assert_eq!(front.error().is_some(), faulty, "{way:?}");
            }
        }
        if let Some(stats) = model.draft_stats() {
            assert_eq!((stats.faults, stats.last_fault), ([0; 5], None));
        }
        Ok(())
    })
}

/// The long prompt on one card, no front attached.
#[test]
#[ignore = "requires CUDA with 13 GB free, and NVRTC. Takes minutes"]
fn gpu_between_chunks_of_a_prompt_on_one_card() -> Result<()> {
    cells(&FP8, false, &[Long::OneCard], true)
}

/// The long prompt goes through the front, and loses no chunk of it to those between.
#[test]
#[ignore = "requires CUDA with 13 GB free, and NVRTC. Takes minutes"]
fn gpu_between_chunks_of_a_prompt_through_the_front() -> Result<()> {
    cells(&FP8, false, &[Long::Front], true)
}

/// The long prompt restores its start, and the band is seeded with it.
#[test]
#[ignore = "requires CUDA with 13 GB free, and NVRTC. Takes minutes"]
fn gpu_between_chunks_of_a_restored_prompt_through_the_front() -> Result<()> {
    cells(&FP8, false, &[Long::Seeded], true)
}

/// The front fails in the middle of the long prompt, which ends on one card. Others are read between
/// before the fault, right before the call that meets it, and after it.
#[test]
#[ignore = "requires CUDA with 13 GB free, and NVRTC. Takes minutes"]
fn gpu_between_chunks_of_a_prompt_whose_front_fails() -> Result<()> {
    cells(&FP8, false, &[Long::Fails, Long::OrderFails], true)?;
    cells(&FP8, false, &[Long::Hangs], false)
}

/// Every way in 4 bits, each kind of prompt once.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC. Takes minutes"]
fn gpu_between_chunks_in_4_bits() -> Result<()> {
    let ways = [
        Long::OneCard,
        Long::Front,
        Long::Seeded,
        Long::Fails,
        Long::OrderFails,
    ];
    cells(&FP4B, false, &ways, false)
}

/// Every way with the MTP layer behind all sessions, which draft in every round.
#[test]
#[ignore = "requires CUDA with 14 GB free, and NVRTC. Takes minutes"]
fn gpu_between_chunks_with_the_layer_behind() -> Result<()> {
    let ways = [
        Long::OneCard,
        Long::Front,
        Long::Seeded,
        Long::Fails,
        Long::Hangs,
    ];
    cells(&FP8, true, &ways, false)
}

/// As above in 4 bits, the ways of a service without faults.
#[test]
#[ignore = "requires CUDA with 13 GB free, and NVRTC. Takes minutes"]
fn gpu_between_chunks_with_the_layer_behind_in_4_bits() -> Result<()> {
    cells(&FP4B, true, &[Long::Front, Long::Seeded], false)
}

/// Images in both prompts, one across the end of a chunk of the long one, which goes through the front
/// and then on one card.
#[test]
#[ignore = "requires CUDA with 13 GB free, and NVRTC. Takes minutes"]
fn gpu_between_chunks_with_images() -> Result<()> {
    let fixture = Fixture::for_sessions(SESSIONS)?;
    fixture.with_kv(&FP8, SESSIONS, POSITIONS, TOKENS, |model| {
        model.keep_prefixes(None)?;
        let mut long = Text::new(20, LONG);
        long.images = vec![
            picture(model, &mut long.ids, 1900, (16, 22), 1)?,
            picture(model, &mut long.ids, 4 * CH + 40, (10, 12), 2)?,
        ];
        let mut one = Text::new(21, 1200);
        one.images = vec![picture(model, &mut one.ids, 100, (16, 22), 3)?];
        let mut three = Text::new(22, 2 * CH + 5);
        three.images = vec![picture(model, &mut three.ids, CH - 60, (10, 12), 4)?];
        // Its images are part of what a later turn has to find.
        let mut later = long.later();
        later.images = long.images.clone();
        let mut known = |text: Text| Known::new(model, text);
        let (long, later) = (known(long)?, known(later)?);
        let (one, three) = (known(one)?, known(three)?);
        let plan = &[(1, &one), (3, &three)];
        run(model, &long, &later, Long::OneCard.way(), plan, "images")?;
        model.attach_front(fixture.front(&FP8, K, POSITIONS)?)?;
        let case = "images through the front";
        run(model, &long, &later, Long::Front.way(), plan, case)?;
        let front = model.detach_front().expect("attached");
        assert_eq!(front.error(), None);
        Ok(())
    })
}

/// The long prompt restores 17 blocks in three calls, and others are read between those: it is on its
/// way then and has no chunk staged, so the one between has both sets of buffers. On one card, and
/// through a front whose band is seeded meanwhile.
#[test]
#[ignore = "requires CUDA with 14 GB free, and NVRTC. Takes minutes"]
fn gpu_between_two_calls_that_restore_a_long_start() -> Result<()> {
    const KEPT: usize = 17;
    const POSITIONS: usize = (KEPT + 3) * CH + 64;
    const TOKENS: usize = POSITIONS + 7 * CH + BESIDE + MOST;
    let fixture = Fixture::for_sessions(SESSIONS)?;
    fixture.with_kv(&FP8, SESSIONS, POSITIONS, TOKENS, |model| {
        model.keep_prefixes(None)?;
        let shorts = every_kind(model)?;
        let long = Known::new(model, Text::kept(3, KEPT, 2 * CH + 701))?;
        let later = Known::new(model, long.text.later())?;
        for piped in [0, 3] {
            if piped > 0 {
                model.attach_front(fixture.front(&FP8, K, POSITIONS)?)?;
            }
            let way = Way {
                restoring: 2,
                piped,
                fell_back: false,
            };
            for (turn, two) in shorts.chunks(2).enumerate() {
                let plan = [(1, &two[0]), (2, &two[1])];
                let case = format!("a long restore, piped {piped}, turn {turn}");
                run(model, &long, &later, way, &plan, &case)?;
            }
        }
        let front = model.detach_front().expect("attached");
        assert_eq!(front.error(), None);
        Ok(())
    })
}

/// A session that breaks in the middle of its prompt leaves the other right: the one between, then the
/// long one while the other is read. Its buffers and its place are free at once, though nobody closed
/// it yet, and another prompt goes between. A call that is refused before it changes anything breaks
/// nothing, and that prompt goes on.
#[test]
#[ignore = "requires CUDA with 13 GB free, and NVRTC. Takes minutes"]
fn gpu_one_of_two_prompts_that_breaks_on_its_way_leaves_the_other_right() -> Result<()> {
    let fixture = Fixture::for_sessions(SESSIONS)?;
    fixture.with_kv(&FP8, SESSIONS, POSITIONS, TOKENS, |model| {
        model.keep_prefixes(None)?;
        let mut known = |text: Text| Known::new(model, text);
        let long = known(Text::new(1, LONG))?;
        let five = known(Text::new(14, 4 * CH + 701))?;
        let two = known(Text::new(11, CH + 5))?;
        // Whole, and right, while a broken session is still there.
        let goes_between = |model: &mut Model<'_>, case: &str| -> Result<()> {
            assert!(model.reads_between(), "{case}");
            let mut c = Reading::open(model, &two.text, true)?;
            let first = c.read_all(model)?;
            let c = c.answers(model, first, DRAWN)?;
            c.finish(model, &two.want, &format!("{case}: the next between"))
        };
        model.attach_front(fixture.front(&FP8, K, POSITIONS)?)?;
        for piped in [8, 0] {
            model.front_mut().expect("attached").set_on(piped > 0);
            for read in [1, 2, 4] {
                let case = format!("piped {piped}, broken after {read}");
                // The one between breaks.
                only_keep(model, [].into_iter())?;
                model.poison_kv(Some(PIPED));
                let mut a = Reading::open(model, &long.text, false)?;
                a.calls(model, 2)?;
                let mut b = Reading::open_plain(model, &five.text, true)?;
                b.calls(model, read)?;
                let refused = a.call_with_another(model);
                assert!(refused.contains("not the prompt that"), "{refused}");
                assert!(!model.reads_between(), "{case}: both are on their way");
                b.breaks(model);
                assert!(!model.between_prompts(), "{case}: the long one goes on");
                goes_between(model, &case)?;
                a.calls(model, 1)?;
                let first = a.read_all(model)?;
                assert!(model.between_prompts(), "{case}: a broken one is on no way");
                let report = a.session.read_report();
                assert_eq!((report.piped, report.fell_back), (piped, false), "{case}");
                let a = a.answers(model, first, DRAWN)?;
                a.finish(model, &long.want, &format!("{case}: the long one"))?;
                model.close(b.session);
                assert!(model.between_prompts() && model.reads_between(), "{case}");

                // The long one breaks while the other is read.
                only_keep(model, [].into_iter())?;
                let mut a = Reading::open_plain(model, &long.text, false)?;
                a.calls(model, 3)?;
                let mut b = Reading::open(model, &five.text, true)?;
                b.calls(model, read)?;
                a.breaks(model);
                assert!(!model.between_prompts(), "{case}: the other is on its way");
                goes_between(model, &case)?;
                let first = b.read_all(model)?;
                let b = b.answers(model, first, DRAWN)?;
                b.finish(model, &five.want, &format!("{case}: the one between"))?;
                // The front hears of it with the close.
                assert_eq!(model.between_prompts(), piped == 0, "{case}");
                model.close(a.session);
                assert!(model.between_prompts() && model.reads_between(), "{case}");

                // The same prompt again, whole.
                only_keep(model, [].into_iter())?;
                let mut again = Reading::open(model, &long.text, false)?;
                let first = again.read_all(model)?;
                assert_eq!(again.session.read_report().piped, piped, "{case}");
                let again = again.answers(model, first, DRAWN)?;
                again.finish(model, &long.want, &format!("{case}: the long one again"))?;
                println!("BETWEEN BROKEN OK {case}");
            }
        }
        let front = model.detach_front().expect("attached");
        assert_eq!(front.error(), None);
        Ok(())
    })
}

/// A prompt that is closed in the middle, or only dropped, leaves the other as it is: the one between,
/// then the long one while the other is read. Through the front, which reads on for the next prompt,
/// and on one card. The store is whole after it.
#[test]
#[ignore = "requires CUDA with 13 GB free, and NVRTC. Takes minutes"]
fn gpu_one_of_two_prompts_closed_on_its_way_leaves_the_other_right() -> Result<()> {
    let fixture = Fixture::for_sessions(SESSIONS)?;
    fixture.with_kv(&FP8, SESSIONS, POSITIONS, TOKENS, |model| {
        model.keep_prefixes(None)?;
        let mut known = |text: Text| Known::new(model, text);
        let long = known(Text::new(1, LONG))?;
        let later = known(long.text.later())?;
        let five = known(Text::new(14, 4 * CH + 701))?;
        let two = known(Text::new(11, CH + 5))?;
        model.attach_front(fixture.front(&FP8, K, POSITIONS)?)?;
        for piped in [8, 0] {
            model.front_mut().expect("attached").set_on(piped > 0);
            for (closed, read) in [(true, 1), (false, 2), (true, 4)] {
                let case = format!("piped {piped}, closed {closed} after {read}");
                // The one between goes.
                only_keep(model, [].into_iter())?;
                model.poison_kv(Some(PIPED));
                let mut a = Reading::open(model, &long.text, false)?;
                a.calls(model, 2)?;
                let mut b = Reading::open(model, &five.text, true)?;
                b.calls(model, read)?;
                match closed {
                    true => model.close(b.session),
                    false => drop(b),
                }
                assert!(!model.between_prompts(), "{case}: the long one goes on");
                assert!(model.reads_between(), "{case}");
                a.calls(model, 1)?;
                let mut b = Reading::open(model, &two.text, true)?;
                let first = b.read_all(model)?;
                let b = b.answers(model, first, DRAWN)?;
                b.finish(model, &two.want, &format!("{case}: the next between"))?;
                let first = a.read_all(model)?;
                assert!(model.between_prompts(), "{case}");
                let report = a.session.read_report();
                assert_eq!((report.piped, report.fell_back), (piped, false), "{case}");
                let a = a.answers(model, first, DRAWN)?;
                a.finish(model, &long.want, &format!("{case}: the long one"))?;

                // The long one goes while the other is read.
                only_keep(model, [].into_iter())?;
                let mut a = Reading::open(model, &long.text, false)?;
                a.calls(model, 3)?;
                let mut b = Reading::open(model, &five.text, true)?;
                b.calls(model, read)?;
                match closed {
                    true => model.close(a.session),
                    // The front only hears of a close.
                    false if piped > 0 => model.close(a.session),
                    false => drop(a),
                }
                assert!(!model.between_prompts(), "{case}: the other is on its way");
                let first = b.read_all(model)?;
                assert!(model.between_prompts(), "{case}: nothing is on its way");
                let b = b.answers(model, first, DRAWN)?;
                b.finish(model, &five.want, &format!("{case}: the one between"))?;

                // Again, whole: it restores what the store has of it, or reads it all.
                let opened = model.open_prompt(&long.text.ids, None, LONG + DRAWN)?;
                let mut again = Reading {
                    text: &long.text,
                    session: opened.session,
                    random: Random::new(3),
                };
                let first = again.read_all(model)?;
                let again = again.answers(model, first, DRAWN)?;
                again.finish(model, &long.want, &format!("{case}: the long one again"))?;
                let mut turn = Reading::open(model, &later.text, false)?;
                let first = turn.read_all(model)?;
                let turn = turn.answers(model, first, DRAWN)?;
                turn.finish(model, &later.want, &format!("{case}: a later turn"))?;
                println!("BETWEEN CLOSED OK {case}");
            }
        }
        let front = model.detach_front().expect("attached");
        assert_eq!(front.error(), None);
        Ok(())
    })
}

/// With two prompts in the middle a third one of several chunks is refused before anything of it is
/// read, and before it takes the front from the long one, which nobody told it to keep off. A third
/// one of a chunk needs no staging buffers and reads. The two go on as if none had been there, and
/// then the one that was refused reads. While the model probes, no prompt goes between.
#[test]
#[ignore = "requires CUDA with 13 GB free, and NVRTC"]
fn gpu_a_third_prompt_never_reads_over_the_two_on_their_way() -> Result<()> {
    let fixture = Fixture::for_sessions(SESSIONS)?;
    fixture.with_kv(&FP8, SESSIONS, POSITIONS, TOKENS, |model| {
        let mut known = |text: Text| Known::new(model, text);
        let long = known(Text::new(1, LONG))?;
        let five = known(Text::new(14, 4 * CH + 701))?;
        let two = known(Text::new(11, CH + 5))?;
        let one = known(Text::new(10, 300))?;
        let three = known(Text::new(16, 2 * CH + 9))?;
        model.attach_front(fixture.front(&FP8, K, POSITIONS)?)?;
        assert!(model.reads_between());
        model.probe(true);
        assert!(!model.reads_between(), "the probes are one list");
        model.probe(false);

        model.poison_kv(Some(PIPED));
        let mut a = Reading::open(model, &long.text, false)?;
        a.calls(model, 2)?;
        assert!(model.reads_between());
        let mut b = Reading::open(model, &five.text, true)?;
        b.calls(model, 2)?;
        assert!(!model.reads_between(), "two are on their way");
        let mut c = Reading::open(model, &two.text, true)?;
        let refused = c.call(model).expect_err("no buffers are left");
        assert!(refused.to_string().contains("no third"), "{refused}");
        assert_eq!(c.session.len(), 0);
        model.close(c.session);
        let mut c = Reading::open(model, &one.text, true)?;
        let first = c.read_all(model)?;
        let c = c.answers(model, first, DRAWN)?;
        c.finish(model, &one.want, "a third one of one chunk")?;
        let mut third = Reading::open(model, &three.text, false)?;
        let error = third.call(model).expect_err("no buffers are left");
        assert!(error.to_string().contains("no third"), "{error}");
        // By turns, a chunk of each: more than the engine asks for.
        let mut firsts = [None, None];
        while firsts.contains(&None) {
            for (reading, first) in [&mut a, &mut b].into_iter().zip(&mut firsts) {
                if first.is_none()
                    && let Progress::Drawn(id) = reading.call(model)?
                {
                    *first = Some(id);
                }
            }
        }
        let [first_a, first_b] = firsts.map(|first| first.expect("drawn"));
        let report = a.session.read_report();
        assert_eq!((report.piped, report.fell_back), (8, false));
        let a = a.answers(model, first_a, DRAWN)?;
        a.finish(model, &long.want, "the long one")?;
        let b = b.answers(model, first_b, DRAWN)?;
        b.finish(model, &five.want, "the one between")?;
        assert!(model.between_prompts() && model.reads_between());
        let first = third.read_all(model)?;
        assert_eq!(third.session.read_report().piped, 3);
        let third = third.answers(model, first, DRAWN)?;
        third.finish(model, &three.want, "the third one after the two")?;
        let front = model.detach_front().expect("attached");
        let c = front.counters();
        let between = c.passed_by[PassedBy::Between as usize];
        assert_eq!((c.prompts, c.fell_back, between), (2, 0, 2), "{c:?}");
        assert_eq!(c.passed_by.iter().sum::<u64>(), 2, "{c:?}");
        println!("THIRD PROMPT OK: {refused}");
        Ok(())
    })
}

/// The front dies in the middle of the long prompt. It stays attached while that prompt is read,
/// though others are read whole in between and draw, and goes after it.
#[test]
#[ignore = "requires CUDA with 13 GB free, and NVRTC"]
fn gpu_a_dead_front_stays_until_the_long_prompt_is_read() -> Result<()> {
    let fixture = Fixture::for_sessions(SESSIONS)?;
    fixture.with_kv(&FP8, SESSIONS, POSITIONS, TOKENS, |model| {
        let mut known = |text: Text| Known::new(model, text);
        let long = known(Text::new(1, LONG))?;
        let shorts = [known(Text::new(10, 300))?, known(Text::new(11, CH + 5))?];
        let mut front = fixture.front(&FP8, K, POSITIONS)?;
        front.poke(Some(Poke::FailAt(2)));
        model.attach_front(front)?;
        // The first try to bring a front back is due long after this test.
        model.keep_front_alive(fixture.revive(&FP8, POSITIONS));
        fixture.revive_with_bands(model, &FP8, K, POSITIONS);
        let stays = |model: &mut Model<'_>, what: &str| {
            assert_eq!(model.tend_front(Instant::now()), FrontTurn::Idle, "{what}");
            assert!(model.front().is_some(), "{what}");
            assert!(!model.between_prompts(), "{what}");
        };
        model.poison_kv(Some(PIPED));
        let mut a = Reading::open(model, &long.text, false)?;
        a.calls(model, 3)?;
        assert_eq!(model.front_state(), Some(FrontState::Dead));
        stays(model, "the long one is on its way");
        for short in &shorts {
            let mut b = Reading::open(model, &short.text, true)?;
            let first = loop {
                match b.call(model)? {
                    Progress::Drawn(first) => break first,
                    Progress::Read(_) => stays(model, "both are on their way"),
                }
            };
            stays(model, "the short one drew");
            let b = b.answers(model, first, DRAWN)?;
            b.finish(model, &short.want, "between")?;
            stays(model, "the short one is closed");
            a.calls(model, 1)?;
        }
        let first = a.read_all(model)?;
        assert!(model.between_prompts());
        assert_eq!(model.tend_front(Instant::now()), FrontTurn::Idle);
        assert!(model.front().is_none(), "the dead front went");
        let a = a.answers(model, first, DRAWN)?;
        a.finish(model, &long.want, "the long one")?;
        let c = model.front_totals().expect("one was attached");
        assert_eq!((c.prompts, c.fell_back, c.deaths), (1, 1, 1), "{c:?}");
        println!("DEAD FRONT OK {c:?}");
        Ok(())
    })
}

/// Through the engine: a session decodes, a prompt of 16 chunks is read through the front, and two
/// short ones come after its first chunk, one of two chunks and a later turn with four blocks in the
/// store. With [`ReadOrder::Between`] both draw their first token before the long one does, and with
/// [`ReadOrder::Short`] after. Every answer is that of the prompt alone.
#[test]
#[ignore = "requires CUDA with 14 GB free, and NVRTC. Takes minutes"]
fn gpu_the_engine_reads_short_prompts_between_the_chunks_of_a_long_one() -> Result<()> {
    const LONG: usize = 15 * CH + 701;
    const POSITIONS: usize = 16 * CH + 64;
    const TOKENS: usize = POSITIONS + 6 * CH + 1000;
    /// The answers: of the one that decodes, which outlasts the reading, and of the others.
    const COUNTS: [usize; 4] = [120, 4, 4, 4];
    type Log = Rc<RefCell<Vec<u32>>>;
    let fixture = Fixture::for_sessions(4)?;
    fixture.with_kv(&FP8, 4, POSITIONS, TOKENS, |model| {
        attach(model, POSITIONS, 4, &FP8)?;
        model.keep_prefixes(None)?;
        let texts = [
            Text::new(90, BESIDE),
            Text::new(1, LONG),
            Text::new(11, CH + 5),
            Text::kept(12, 4, 1500),
        ];
        let mut want = Vec::new();
        for (text, count) in texts.iter().zip(COUNTS) {
            let log = Log::default();
            let mut engine = Engine::new(&mut *model, 4);
            let job = logged_job(&text.ids, count, &log);
            engine.submit(job).expect("room in the queue");
            while !engine.idle() {
                engine.step();
            }
            drop(engine);
            want.push(log.take());
        }
        model.attach_front(fixture.front(&FP8, K, POSITIONS)?)?;
        for (order, between) in [(ReadOrder::Between, 2), (ReadOrder::Short, 0)] {
            only_keep(model, texts.iter())?;
            let before = model.front_counters().expect("attached");
            let logs: [Log; 4] = Default::default();
            let mut engine = Engine::new(&mut *model, 4);
            engine.set_read_order(order);
            let submit = |engine: &mut Engine<'_, _>, i: usize| {
                let job = logged_job(&texts[i].ids, COUNTS[i], &logs[i]);
                assert_eq!(engine.submit(job), Ok(i as u64));
            };
            let (mut cached, mut drew) = (Vec::new(), Vec::new());
            submit(&mut engine, 0);
            engine.step();
            submit(&mut engine, 1);
            let mut steps = 0;
            while !engine.idle() {
                steps += 1;
                if steps == 2 {
                    submit(&mut engine, 2);
                    submit(&mut engine, 3);
                }
                for event in engine.step() {
                    match event {
                        Event::Started { id, cached: n } => cached.push((id, n)),
                        Event::Done { .. } => {}
                        Event::Failed { error, .. } => return Err(error),
                    }
                }
                for (i, log) in logs.iter().enumerate() {
                    if !log.borrow().is_empty() && !drew.contains(&i) {
                        drew.push(i);
                    }
                }
            }
            let passes = engine.passes();
            drop(engine);
            assert_eq!(passes.between, between, "{order:?}: {passes:?}");
            assert!(cached.contains(&(3, 4 * CH)), "{order:?}: {cached:?}");
            assert_eq!(
                drew.iter().position(|&i| i == 1),
                Some(1 + between as usize),
                "{order:?}: {drew:?}"
            );
            for (i, log) in logs.iter().enumerate() {
                assert_eq!(*log.borrow(), want[i], "{order:?}: request {i}");
            }
            let after = model.front_counters().expect("attached");
            let why = PassedBy::Between as usize;
            let past = after.passed_by[why] - before.passed_by[why];
            assert_eq!(past, between, "{order:?}: {after:?}");
            let more = (
                after.prompts - before.prompts,
                after.fell_back - before.fell_back,
            );
            assert_eq!(more, (1, 0), "{order:?}: {after:?}");
            println!("ENGINE BETWEEN OK {order:?}: {steps} steps, first tokens in order {drew:?}");
        }
        let front = model.detach_front().expect("attached");
        assert_eq!(front.error(), None);
        Ok(())
    })
}
