//! The MTP layer attached to the model, against sessions read from the start on one card: prompts
//! restored from kept prefixes, prompts read through a front, sessions with and without drafts side
//! by side, and failures.
use super::{draft::state, reuse::stall, *};
use crate::{
    model::{
        drafting::{DraftFeed, KeptPoke, Stage},
        front::Poke,
        mtp::MTP_DEPTH,
        round::Drawn,
    },
    prefix::{BLOCK, Block, Hit},
};
use std::{cell::RefCell, rc::Rc, sync::mpsc};

const ROUNDS: usize = 40;
/// Four residual streams.
const W: usize = 8192;
/// Plain steps that give more tokens than the rounds can take.
const STEPS: usize = 4 * ROUNDS + 2;
const ROOM: usize = STEPS + 1;
/// Patterns of fresh KV pages. They look like large numbers and like none.
const FILLS: [u32; 3] = [0x4640_4640, 0x7fc0_7fc0, 0];
const WARM: Sampling = Sampling {
    temperature: 1.0,
    min_p: 0.05,
    top_k: 20,
    top_p: 0.95,
};

pub(super) fn tokens(seed: u64, len: usize) -> Vec<u32> {
    (0..len as u64)
        .map(|i| ((i * i * 7919 + seed * 104_729 + i * seed) % VOCAB as u64) as u32)
        .collect()
}

fn cat(parts: &[&[u32]]) -> Vec<u32> {
    parts.concat()
}

pub(super) fn attach(
    model: &mut Model<'_>,
    positions: usize,
    sessions: usize,
    format: &'static KvFormat,
) -> Result<()> {
    let mtp = testing::mtp(model, positions, sessions, format)?;
    model.attach_mtp(mtp)
}

/// What plain steps make of a prompt, in a session without drafts: the digest after the prompt,
/// the answer of `steps` tokens after the first, and the digest after them.
fn plain(
    model: &mut Model<'_>,
    prompt: &[u32],
    steps: usize,
) -> Result<(String, Vec<u32>, String)> {
    let mut random = Random::new(3);
    let mut session = model.session_for(prompt.len() + ROOM, false)?;
    assert!(!session.drafts());
    let first = model.prefill_and_draw(prompt, &mut session, &WARM, &mut random)?;
    let read = model.digest(&session)?;
    let mut known = vec![first];
    for at in 0..steps {
        let feed = Feed {
            session: &mut session,
            tokens: &known[at..=at],
            sampling: &WARM,
            random: &mut random,
        };
        known.extend(model.step(&mut [feed]).remove(0)?);
    }
    let end = model.digest(&session)?;
    model.close(session);
    Ok((read, known, end))
}

fn sha(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))[..16].to_owned()
}

/// What the MTP layer has of a session, by name: its cache, the positions in it, and the rows that
/// wait.
pub(super) fn followed(
    model: &Model<'_>,
    session: &Session,
) -> Result<Vec<(&'static str, String)>> {
    let drafter = session.drafter.as_ref().expect("a drafter");
    assert!(session.drafts(), "the MTP layer failed");
    let mut all: Vec<_> = state(model, drafter)?
        .into_iter()
        .map(|(name, bytes)| (name, sha(&bytes)))
        .collect();
    all.push(("past", drafter.cache.past.to_string()));
    let rows = model.mtp().expect("attached").kept_rows(model, drafter)?;
    all.push(("rows", session.waiting().to_string()));
    let rows: Vec<u8> = rows.iter().flat_map(|w| w.to_le_bytes()).collect();
    all.push(("waiting", sha(&rows)));
    Ok(all)
}

/// All that a prompt and the rounds after it leave.
#[derive(Debug, Clone, PartialEq)]
struct Seen {
    /// The digest of the session of the model after the prompt.
    read: String,
    /// What the MTP layer had then.
    followed: Vec<(&'static str, String)>,
    /// What it guessed in every round with drafts.
    guesses: Vec<Vec<u32>>,
    tokens: Vec<u32>,
    random: String,
    end: String,
    followed_end: Vec<(&'static str, String)>,
}

/// The depth of round `i`, and how many of its drafts are right.
fn pace(i: usize) -> (usize, usize) {
    ([3, 2, 3, 0, 1, 0, 0, 3][i % 8], [3, 0, 1, 2, 1][i % 5])
}

pub(super) type Guesses = Rc<RefCell<Vec<Vec<u32>>>>;

/// The drafts of made-up weights are never right. Writes down those of every turn, and puts the
/// first tokens of `known` in the place of so many of them, a wrong one after.
pub(super) fn put_right_ones(model: &mut Model<'_>, turns: Vec<(Vec<u32>, usize)>) -> Guesses {
    let log = Guesses::default();
    let to = log.clone();
    let mtp = model.mtp.as_mut().expect("attached");
    mtp.swap = Some(Box::new(move |turn, drafts| {
        to.borrow_mut().push(drafts.clone());
        let (known, hits) = &turns[turn];
        for (i, draft) in drafts.iter_mut().enumerate() {
            *draft = (known[i] + u32::from(i >= *hits)) % VOCAB as u32;
        }
    }));
    log
}

pub(super) fn feed<'a>(
    session: &'a mut Session,
    random: &'a mut Random,
    answer: &[u32],
    depth: usize,
) -> DraftFeed<'a> {
    DraftFeed {
        session,
        token: *answer.last().expect("a first token"),
        depth,
        most: 99,
        end: &[],
        sampling: &WARM,
        random,
    }
}

/// Round `i` of one session alone, and what the layer guessed in it.
fn round(
    model: &mut Model<'_>,
    session: &mut Session,
    random: &mut Random,
    answer: &mut Vec<u32>,
    known: &[u32],
    i: usize,
) -> Result<(Drawn, Vec<Vec<u32>>)> {
    let (depth, hits) = pace(i);
    let log = put_right_ones(model, vec![(known[answer.len()..].to_vec(), hits)]);
    let drawn = model.step_drafting(&mut [feed(session, random, answer, depth)]);
    let drawn = { drawn }.remove(0)?;
    answer.extend(&drawn.tokens);
    model.mtp.as_mut().expect("attached").swap = None;
    let guesses = log.take();
    Ok((drawn, guesses))
}

/// Reads `prompt` into `session` and plays the rounds after it.
fn talk(
    model: &mut Model<'_>,
    mut session: Session,
    prompt: &[u32],
    known: &[u32],
) -> Result<Seen> {
    let mut random = Random::new(3);
    let first = model.prefill_and_draw(prompt, &mut session, &WARM, &mut random)?;
    let (read, after) = (model.digest(&session)?, followed(model, &session)?);
    let (mut answer, mut guesses) = (vec![first], Vec::new());
    for i in 0..ROUNDS {
        let (drawn, guessed) = round(model, &mut session, &mut random, &mut answer, known, i)?;
        assert!(drawn.fault.is_none(), "{:?}", drawn.fault);
        let (depth, hits) = pace(i);
        assert_eq!(
            (drawn.drafted, drawn.tokens.len()),
            (depth, hits.min(depth) + 1)
        );
        let report = model.last_round();
        assert_eq!((report.plain, report.rows), (depth == 0, depth + 1));
        assert_eq!(report.guessed, [depth, depth]);
        assert_eq!(report.commit.is_zero(), depth == 0);
        guesses.extend(guessed);
    }
    assert_eq!(answer, known[..answer.len()]);
    let seen = Seen {
        read,
        followed: after,
        guesses,
        tokens: answer,
        random: format!("{random:?}"),
        end: model.digest(&session)?,
        followed_end: followed(model, &session)?,
    };
    model.close(session);
    Ok(seen)
}

/// A prompt read from the start on one card, held to plain steps, and the plain answer.
struct Want {
    seen: Seen,
    known: Vec<u32>,
}

/// What a prompt and 12 tokens after it give without drafts.
fn from_the_start_without(model: &mut Model<'_>, prompt: &[u32]) -> Result<(String, Vec<u32>)> {
    let (read, known, _) = plain(model, prompt, 11)?;
    Ok((read, known))
}

fn from_the_start(model: &mut Model<'_>, prompt: &[u32]) -> Result<Want> {
    model.poison_kv(Some(FILLS[0]));
    let (read, known, _) = plain(model, prompt, STEPS)?;
    let mut session = model.session(prompt.len() + ROOM)?;
    session.set_pipe(false);
    let seen = talk(model, session, prompt, &known)?;
    assert_eq!(seen.read, read, "the MTP layer changed the reading");
    let (_, again, end) = plain(model, prompt, seen.tokens.len() - 1)?;
    assert_eq!(
        (&seen.tokens, &seen.end),
        (&again, &end),
        "rounds against plain steps"
    );
    let kinds: std::collections::HashSet<_> = seen.guesses.iter().flatten().collect();
    assert!(
        kinds.len() > 4,
        "the guesses say nothing: {:?}",
        seen.guesses
    );
    Ok(Want { seen, known })
}

/// The same prompt through the kept prefixes, of which it finds `cached` tokens.
fn through_the_store(
    model: &mut Model<'_>,
    prompt: &[u32],
    want: &Want,
    cached: usize,
    what: &str,
) -> Result<()> {
    let opened = model.open_prompt(prompt, None, prompt.len() + ROOM)?;
    assert_eq!(opened.cached, cached, "{what}");
    if cached > 0 {
        // The host is done with every copy before the first one starts.
        stall(&model.stream, 50);
    }
    let seen = talk(model, opened.session, prompt, &want.known)?;
    assert_eq!(seen, want.seen, "{what}");
    Ok(())
}

/// Reads all rows that wait but the last one, and says what the layer has then. It depends on the
/// tokens alone, not on the rounds that gave them.
pub(super) fn caught_up(
    model: &mut Model<'_>,
    session: &mut Session,
) -> Result<Vec<(&'static str, String)>> {
    let mut mtp = model.mtp.take().expect("attached");
    let drafter = session.drafter.as_mut().expect("a drafter");
    let read = mtp.catch_up(model, &mut [drafter], 0);
    model.mtp = Some(mtp);
    read?;
    followed(model, session)
}

/// The same for the `answer` to `prompt` in plain steps with the layer behind them, alone.
fn plain_caught_up(
    model: &mut Model<'_>,
    prompt: &[u32],
    answer: &[u32],
) -> Result<Vec<(&'static str, String)>> {
    let mut random = Random::new(3);
    let mut session = model.session(prompt.len() + ROOM)?;
    let first = model.prefill_and_draw(prompt, &mut session, &WARM, &mut random)?;
    let mut known = vec![first];
    while known.len() < answer.len() {
        let feeds = &mut [feed(&mut session, &mut random, &known, 0)];
        known.extend(model.step_drafting(feeds).remove(0)?.tokens);
    }
    assert_eq!(known, answer);
    let read = caught_up(model, &mut session)?;
    model.close(session);
    Ok(read)
}

/// Reads `prompt` into a session without drafts, or one whose drafts are gone, and draws `count`
/// tokens after it in rounds. Gives the digest after the prompt and the tokens.
fn without_drafts(
    model: &mut Model<'_>,
    mut session: Session,
    prompt: &[u32],
    count: usize,
) -> Result<(String, Vec<u32>)> {
    let mut random = Random::new(3);
    let first = model.prefill_and_draw(prompt, &mut session, &WARM, &mut random)?;
    let read = model.digest(&session)?;
    let mut answer = vec![first];
    while answer.len() < count {
        let feeds = &mut [feed(&mut session, &mut random, &answer, 3)];
        let drawn = model.step_drafting(feeds).remove(0)?;
        assert_eq!(drawn.drafted, 0, "drafts without a drafter");
        answer.extend(drawn.tokens);
    }
    model.close(session);
    Ok((read, answer))
}

fn free_pages(model: &Model<'_>, what: &str) {
    assert_eq!(model.kv_pages()[..2], [0, 0], "{what}: pages of the model");
    assert_eq!(model.mtp_pages()[..2], [0, 0], "{what}: pages of the layer");
}

fn no_faults(model: &Model<'_>) {
    let stats = model.draft_stats().expect("attached");
    assert_eq!((stats.faults, stats.last_fault), ([0; 5], None));
}

/// Restored at 1, 2 and 5 blocks with every kind of rest, prompts that differ in the first token
/// after the border, and prompts that branch at different places. And from a snapshot whose session
/// went on with rounds before anyone used it.
fn go_on_from_kept_prefixes(format: &'static KvFormat) -> Result<()> {
    const LONGEST: usize = 5 * BLOCK + 2_100 + ROOM;
    let fixture = Fixture::new()?;
    fixture.with_kv(format, 1, LONGEST, LONGEST, |model| {
        attach(model, LONGEST, 1, format)?;
        model.keep_prefixes(None)?;
        println!("KEPT {format}: {:?} bytes beside", model.kept_beside());
        let base = tokens(1, 5 * BLOCK);
        for (i, blocks) in [1, 2, 4, 5].into_iter().enumerate() {
            // Leaves after the border and makes the snapshot there. It goes on for a while.
            let other = cat(&[&base[..blocks * BLOCK], &tokens(20 + i as u64, 9)]);
            let want = from_the_start(model, &other)?;
            let cached = [0, 1, 2, 4][i] * BLOCK;
            through_the_store(model, &other, &want, cached, "the one before")?;
        }
        for blocks in [1, 2, 5] {
            for (i, more) in [0, 1, 2, 3, 700, 2_100].into_iter().enumerate() {
                let prompt = cat(&[&base[..blocks * BLOCK], &tokens(30 + i as u64, more)]);
                let want = from_the_start(model, &prompt)?;
                model.poison_kv(Some(FILLS[i % 3]));
                let cached = (blocks - usize::from(more == 0)) * BLOCK;
                let what = format!("{format} {blocks} blocks and {more}");
                through_the_store(model, &prompt, &want, cached, &what)?;
                println!("RESTORED {what}: {cached} tokens, {ROUNDS} rounds alike");
            }
        }
        // One start, three ways to go on: 1, 3 and 4 blocks in.
        let start = tokens(2, 4 * BLOCK + 10);
        let prompts = [
            cat(&[&start, &tokens(41, 300)]),
            cat(&[&start[..BLOCK], &tokens(42, 2_500)]),
            cat(&[&start[..3 * BLOCK + 700], &tokens(43, 2_000)]),
            cat(&[&start[..4 * BLOCK + 1], &tokens(44, 40)]),
        ];
        // The second and the third find blocks but no snapshot, and leave one at the fork.
        for (prompt, cached) in prompts.iter().zip([0, 0, 1, 4]) {
            let want = from_the_start(model, prompt)?;
            through_the_store(model, prompt, &want, cached * BLOCK, "a branch")?;
            let last = (prompt.len() - 1) / BLOCK;
            through_the_store(model, prompt, &want, last * BLOCK, "a branch again")?;
        }
        for (at, seed) in [(1, 45), (3, 46)] {
            let prompt = cat(&[&start[..at * BLOCK], &tokens(seed, 5)]);
            let want = from_the_start(model, &prompt)?;
            through_the_store(model, &prompt, &want, at * BLOCK, "from a fork")?;
        }
        println!(
            "BRANCHED {format}: {:?}",
            model.prefix_stats().expect("on").store
        );
        no_faults(model);
        Ok(())
    })?;
    Ok(())
}

/// As `gpu_prefix_a_long_read_that_is_cut_off_goes_on_from_its_way`, with the MTP layer behind the read:
/// its part of the blocks and of the state on the way comes back too, and the drafts are the same.
#[test]
#[ignore = "requires CUDA with 14 GB free, and NVRTC. Takes minutes"]
fn gpu_drafts_go_on_from_a_state_on_the_way_of_a_long_read() -> Result<()> {
    const LEN: usize = 266_000;
    let format = &crate::kv_format::FP4B;
    let most = LEN + ROOM;
    Fixture::new()?.with_kv(format, 1, most, most, |model| {
        attach(model, most, 1, format)?;
        let prompt = tokens(3, LEN);
        let want = from_the_start(model, &prompt)?;
        model.keep_prefixes(None)?;
        let opened = model.open_prompt(&prompt, None, most)?;
        let (mut session, mut random) = (opened.session, Random::new(3));
        while session.len() < 140_000 {
            let rest = &prompt[session.len()..];
            model.read(rest, &mut session, &WARM, &mut random)?;
        }
        model.close(session);
        model.settle_prefixes();
        model.poison_kv(Some(FILLS[1]));
        through_the_store(model, &prompt, &want, 131_072, "after a cut read")?;
        no_faults(model);
        Ok(())
    })
}

#[test]
#[ignore = "requires CUDA with 11 GB free, and NVRTC. Takes minutes"]
fn gpu_drafts_go_on_from_kept_prefixes() -> Result<()> {
    go_on_from_kept_prefixes(&FP8)
}

#[test]
#[ignore = "requires CUDA with 11 GB free, and NVRTC. Takes minutes"]
fn gpu_drafts_go_on_from_kept_prefixes_in_fp4() -> Result<()> {
    go_on_from_kept_prefixes(&FP4)
}

#[test]
#[ignore = "requires CUDA with 11 GB free, and NVRTC. Takes minutes"]
fn gpu_drafts_go_on_from_kept_prefixes_in_bf16() -> Result<()> {
    go_on_from_kept_prefixes(&BF16)
}

/// One conversation that a store holds with and without the part of the MTP layer: what a session
/// without drafts saved is never taken for whole, and the next session with drafts fills it in.
/// The bytes of the model in the store are the same either way.
#[test]
#[ignore = "requires CUDA with 11 GB free, and NVRTC"]
fn gpu_what_was_kept_without_drafts_is_not_taken_for_whole() -> Result<()> {
    const LEN: usize = 3 * BLOCK + 50;
    const POSITIONS: usize = LEN + BLOCK + ROOM;
    let own = |model: &mut Model<'_>, prompt: &[u32]| -> Hit {
        model.settle_prefixes();
        let store = &mut model.reuse.as_mut().expect("on").store;
        let mut pending = store.begin(prompt);
        let hit = store.find(&mut pending).expect("kept");
        store.end(pending);
        hit
    };
    let arrays = |hit: &Hit| {
        let blocks = hit.blocks.iter().map(|b| b.arrays().to_vec());
        (blocks.collect::<Vec<_>>(), hit.snapshot.clone())
    };
    let fixture = Fixture::new()?;
    for format in FORMATS {
        let prompt = tokens(5, LEN);
        // Without the layer.
        let (bytes, bare) = fixture.with_kv(format, 1, POSITIONS, POSITIONS, |model| {
            model.keep_prefixes(None)?;
            assert!(attach(model, POSITIONS, 1, format).is_err());
            assert_eq!(model.kept_beside(), Some([0; 2]));
            let opened = model.open_prompt(&prompt, None, LEN + ROOM)?;
            let mut session = opened.session;
            model.prefill_and_draw(&prompt, &mut session, &WARM, &mut Random::new(3))?;
            model.close(session);
            let hit = own(model, &prompt);
            assert!(hit.extra.is_none() && hit.blocks.iter().all(|b| b.extras().is_empty()));
            let key = model.reuse.as_ref().expect("on").store.begin(&prompt);
            Ok((arrays(&hit), key.keys().to_vec()))
        })?;
        fixture.with_kv(format, 1, POSITIONS, POSITIONS, |model| {
            attach(model, POSITIONS, 1, format)?;
            model.keep_prefixes(None)?;
            let key = model.reuse.as_ref().expect("on").store.begin(&prompt);
            assert!(key.keys()[0] != bare[0], "{format}: the same first key");
            let want = from_the_start(model, &prompt)?;
            let off = |model: &mut Model<'_>, cached: usize| -> Result<()> {
                let opened = model.open_prompt_for(&prompt, None, LEN + ROOM, false)?;
                assert_eq!(opened.cached, cached);
                let mut session = opened.session;
                assert_eq!(model.mtp_pages()[1], 0, "no part of the layer is open");
                let mut random = Random::new(3);
                model.prefill_and_draw(&prompt, &mut session, &WARM, &mut random)?;
                assert_eq!(model.digest(&session)?, want.seen.read);
                assert!(!session.drafts() && session.waiting() == 0);
                model.close(session);
                Ok(())
            };
            off(model, 0)?;
            let hit = own(model, &prompt);
            assert!(hit.extra.is_none() && hit.blocks.iter().all(|b| b.extras().is_empty()));
            assert!(arrays(&hit) == bytes, "{format}: kept without drafts");
            let sizes = model.prefix_stats().expect("on").store.bytes;
            // One with drafts does not see it, reads all and fills it in. Then both kinds use it.
            through_the_store(model, &prompt, &want, 0, "after one without drafts")?;
            let hit = own(model, &prompt);
            assert!(arrays(&hit) == bytes, "{format}: filled in");
            let beside: usize = hit
                .blocks
                .iter()
                .flat_map(|b| b.extras())
                .map(|x| x.len())
                .chain(hit.extra.as_ref().map(|x| x.len()))
                .sum();
            let more = model.prefix_stats().expect("on").store.bytes - sizes;
            assert_eq!(more, beside);
            through_the_store(model, &prompt, &want, 3 * BLOCK, "filled in")?;
            off(model, 3 * BLOCK)?;
            // The start with, the rest without: a prompt with drafts takes the start.
            let longer = cat(&[&prompt, &tokens(6, BLOCK)]);
            for (drafts, blocks) in [(false, 3), (true, 3), (false, 4)] {
                let opened = model.open_prompt_for(&longer, None, longer.len(), drafts)?;
                assert_eq!(opened.cached, blocks * BLOCK, "drafts {drafts}");
                let mut session = opened.session;
                if !drafts {
                    model.prefill_and_draw(&longer, &mut session, &WARM, &mut Random::new(3))?;
                }
                model.close(session);
            }
            println!(
                "FILLED IN {format}: {beside} bytes beside {} of 3 blocks, {:?} at most",
                sizes,
                model.kept_beside().expect("on")
            );
            no_faults(model);
            Ok(())
        })?;
    }
    Ok(())
}

/// The prompt through an attached front, of which `piped` chunks went there.
fn through_the_front(
    model: &mut Model<'_>,
    prompt: &[u32],
    want: &Want,
    piped: usize,
    what: &str,
) -> Result<()> {
    let session = model.session(prompt.len() + ROOM)?;
    let seen = talk(model, session, prompt, &want.known)?;
    assert_eq!(model.last_read().piped, piped, "{what}");
    assert_eq!(seen, want.seen, "{what}");
    println!("PIPED {what}: {piped} chunks, {ROUNDS} rounds alike");
    Ok(())
}

/// 3 and 7 chunks and a rest go through the front, in both formats, and a prompt whose start is
/// restored goes on there.
fn follow_a_prompt_through_the_front(format: &'static KvFormat, k: usize) -> Result<()> {
    const LENS: [usize; 5] = [
        3 * BLOCK,
        2 * BLOCK + 1,
        2 * BLOCK + 703,
        7 * BLOCK,
        6 * BLOCK + 4,
    ];
    const LONGEST: usize = 13 * BLOCK + ROOM;
    let fixture = Fixture::new()?;
    fixture.with_kv(format, 1, LONGEST, LONGEST, |model| {
        attach(model, LONGEST, 1, format)?;
        model.attach_front(fixture.front(format, k, LONGEST)?)?;
        for (i, len) in LENS.into_iter().enumerate() {
            let prompt = tokens(50 + i as u64, len);
            let want = from_the_start(model, &prompt)?;
            model.poison_kv(Some(FILLS[1 + i % 2]));
            let what = format!("{format} k={k} {len} tokens");
            through_the_front(model, &prompt, &want, len.div_ceil(BLOCK), &what)?;
        }
        // Restored in one call and in two, then on through the seeded band.
        for (hit, rest) in [(1, 2 * BLOCK + 1), (9, 3 * BLOCK + 3)] {
            drop(model.reuse.take());
            model.keep_prefixes(None)?;
            let prompt = tokens(60 + hit as u64, hit * BLOCK + rest);
            let want = from_the_start(model, &prompt)?;
            let other = cat(&[&prompt[..hit * BLOCK], &[prompt[hit * BLOCK] ^ 1]]);
            let opened = model.open_prompt(&other, None, other.len())?;
            let mut session = opened.session;
            model.prefill_and_draw(&other, &mut session, &WARM, &mut Random::new(1))?;
            model.close(session);
            model.poison_kv(Some(FILLS[1]));
            let what = format!("{format} k={k} {hit} blocks and {rest}");
            through_the_store(model, &prompt, &want, hit * BLOCK, &what)?;
            let report = model.last_read();
            let chunks = rest.div_ceil(BLOCK);
            assert_eq!(
                (report.piped, report.seeded),
                (chunks, hit * BLOCK),
                "{what}"
            );
            println!("SEEDED {what}: {chunks} chunks through the front");
            // What it saved there is as good as what a read on one card saves.
            let last = (prompt.len() - 1) / BLOCK * BLOCK;
            through_the_store(model, &prompt, &want, last, "saved behind the front")?;
        }
        no_faults(model);
        drop(model.detach_front());
        Ok(())
    })
}

#[test]
#[ignore = "requires CUDA with 13 GB free, and NVRTC. Takes minutes"]
fn gpu_drafts_follow_a_prompt_through_the_front() -> Result<()> {
    follow_a_prompt_through_the_front(&FP8, 10)
}

#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC. Takes minutes"]
fn gpu_drafts_follow_a_prompt_through_the_front_in_fp4() -> Result<()> {
    follow_a_prompt_through_the_front(&FP4, 10)
}

#[test]
#[ignore = "requires CUDA with 13 GB free, and NVRTC. Takes minutes"]
fn gpu_drafts_follow_a_prompt_through_the_front_in_bf16() -> Result<()> {
    follow_a_prompt_through_the_front(&BF16, 10)
}

#[test]
#[ignore = "requires CUDA with 13 GB free, and NVRTC. Takes minutes"]
fn gpu_drafts_follow_a_prompt_through_the_front_of_two_layers() -> Result<()> {
    follow_a_prompt_through_the_front(&FP8, 2)
}

/// A prompt with images goes through the front with the MTP layer behind it, as vLLM drafts (the
/// default) and with the images seen. The model reads it as on one card, the layer follows it there
/// as it does there, and the rounds after it answer as plain steps, bit for bit, with no fault of
/// the layer.
#[test]
#[ignore = "requires CUDA with 13 GB free, and NVRTC. Takes minutes"]
fn gpu_drafts_follow_a_prompt_with_images_through_the_front() -> Result<()> {
    use super::images::picture;
    const LEN: usize = 3 * BLOCK + 703;
    const LONGEST: usize = LEN + ROOM;
    let fixture = Fixture::new()?;
    fixture.with_kv(&FP8, 1, LONGEST, LONGEST, |model| {
        attach(model, LONGEST, 1, &FP8)?;
        model.attach_front(fixture.front(&FP8, 10, LONGEST)?)?;
        let mut prompt = tokens(70, LEN);
        let images = vec![
            picture(model, &mut prompt, 1900, (16, 22), 1)?,
            picture(model, &mut prompt, 4000, (10, 12), 2)?,
        ];
        let open = |model: &mut Model<'_>, drafts: bool, pipe: bool| -> Result<Session> {
            let mut session = model.session_for(LONGEST, drafts)?;
            assert_eq!(session.drafts(), drafts);
            session.set_pipe(pipe);
            session.set_images(images.clone())?;
            Ok(session)
        };
        // Plain steps on one card, without the layer.
        let mut random = Random::new(3);
        let mut session = open(model, false, false)?;
        let first = model.prefill_and_draw(&prompt, &mut session, &WARM, &mut random)?;
        let read = model.digest(&session)?;
        let mut known = vec![first];
        for at in 0..STEPS {
            let feed = Feed {
                session: &mut session,
                tokens: &known[at..=at],
                sampling: &WARM,
                random: &mut random,
            };
            known.extend(model.step(&mut [feed]).remove(0)?);
        }
        model.close(session);
        let mut followed = Vec::new();
        for sees in [false, true] {
            model.let_drafts_see_images(sees)?;
            let session = open(model, true, false)?;
            let alone = talk(model, session, &prompt, &known)?;
            assert_eq!(model.last_read().piped, 0, "sees {sees}");
            assert_eq!(
                alone.read, read,
                "the MTP layer changed the reading (sees {sees})"
            );
            let session = open(model, true, true)?;
            let piped = talk(model, session, &prompt, &known)?;
            assert_eq!(model.last_read().piped, LEN.div_ceil(BLOCK), "sees {sees}");
            assert_eq!(piped, alone, "through the front (sees {sees})");
            no_faults(model);
            println!("PIPED WITH IMAGES sees {sees}: {ROUNDS} rounds alike");
            followed.push(alone.followed);
        }
        model.let_drafts_see_images(false)?;
        assert_ne!(followed[0], followed[1], "the switch changed nothing");
        drop(model.detach_front());
        Ok(())
    })
}

/// The front dies at each chunk, or when the next one is ordered, or hangs past its deadline. The
/// rest reads on one card, and the MTP layer behind it, bit for bit. And a prompt that is cancelled
/// in the middle leaves the next one alone.
#[test]
#[ignore = "requires CUDA with 13 GB free, and NVRTC. Takes minutes"]
fn gpu_drafts_survive_a_front_that_fails() -> Result<()> {
    const LONGEST: usize = 7 * BLOCK + ROOM;
    let fixture = Fixture::new()?;
    fixture.with_kv(&FP8, 1, LONGEST, LONGEST, |model| {
        attach(model, LONGEST, 1, &FP8)?;
        for (chunks, len) in [(3, 2 * BLOCK + 9), (7, 7 * BLOCK)] {
            let prompt = tokens(70 + chunks as u64, len);
            let want = from_the_start(model, &prompt)?;
            let killed = (0..chunks).map(|at| (Poke::FailAt(at), at));
            let orders = [0, chunks / 2 - 1].map(|at| (Poke::OrderFailsAfter(at), at + 1));
            for (poke, piped) in killed.chain(orders) {
                let what = format!(
                    "{chunks} chunks, {}",
                    if piped > 0 { "later" } else { "first" }
                );
                let mut front = fixture.front(&FP8, 10, LONGEST)?;
                front.poke(Some(poke));
                model.attach_front(front)?;
                through_the_front(model, &prompt, &want, piped, &what)?;
                assert!(model.last_read().fell_back);
            }
            for at in [0, 1, chunks - 1] {
                let (reached, _reached) = mpsc::channel();
                let (release, hold) = mpsc::channel();
                let mut front = fixture.front(&FP8, 10, LONGEST)?;
                // Longer than any chunk takes the band here, beside whatever else the card does.
                front.set_timeout(Duration::from_secs(5));
                front.poke(Some(Poke::Reply {
                    chunk: Some(at),
                    reached,
                    hold: Some(hold),
                }));
                model.attach_front(front)?;
                let mut session = model.session(len + ROOM)?;
                let (mut rest, mut random) = (&prompt[..], Random::new(3));
                let mut calls = Vec::new();
                let first = loop {
                    match model.read(rest, &mut session, &WARM, &mut random)? {
                        Progress::Drawn(id) => break id,
                        Progress::Read(n) => {
                            calls.push(n);
                            rest = &rest[n..];
                        }
                    }
                };
                let what = format!("{chunks} chunks, hung at {at}");
                let report = session.read_report();
                assert!(report.fell_back && report.piped == at, "{what}: {report:?}");
                // One call waited until the deadline and read nothing.
                assert_eq!(calls.iter().position(|&n| n == 0), Some(at), "{what}");
                assert_eq!(first, want.known[0], "{what}");
                assert_eq!(model.digest(&session)?, want.seen.read, "{what}");
                assert_eq!(followed(model, &session)?, want.seen.followed, "{what}");
                println!("HUNG {what}: calls {calls:?}");
                model.close(session);
                drop(release);
            }
            for stop in 1..chunks {
                let mut front = fixture.front(&FP8, 10, LONGEST)?;
                front.set_timeout(Duration::from_secs(20));
                model.attach_front(front)?;
                let mut session = model.session(len + ROOM)?;
                let mut random = Random::new(3);
                let other = tokens(80, len);
                for c in 0..stop {
                    let n = model.read(&other[c * BLOCK..], &mut session, &WARM, &mut random)?;
                    assert_eq!(n, Progress::Read(BLOCK));
                }
                model.close(session);
                free_pages(model, "cancelled");
                let what = format!("{chunks} chunks after one cancelled at {stop}");
                through_the_front(model, &prompt, &want, chunks, &what)?;
            }
        }
        no_faults(model);
        drop(model.detach_front());
        Ok(())
    })
}

/// Three sessions side by side, one of them without drafts, in rounds that mix depths and in rounds
/// where nobody drafts: each is as alone. The one without has no part of the layer.
#[test]
#[ignore = "requires CUDA with 11 GB free, and NVRTC"]
fn gpu_sessions_with_and_without_drafts_share_rounds() -> Result<()> {
    const LENS: [usize; 3] = [300, BLOCK + 77, 40];
    const LONGEST: usize = 2 * BLOCK + ROOM;
    let fixture = Fixture::for_sessions(3)?;
    for format in FORMATS {
        fixture.with_kv(format, 3, LONGEST, 3 * LONGEST, |model| {
            attach(model, LONGEST, 3, format)?;
            let mut wants = Vec::new();
            for (i, len) in LENS.into_iter().enumerate() {
                wants.push((
                    tokens(90 + i as u64, len),
                    from_the_start(model, &tokens(90 + i as u64, len))?,
                ));
            }
            let mut talks = Vec::new();
            for (i, (prompt, _)) in wants.iter().enumerate() {
                let before = model.mtp_pages()[1];
                let mut session = model.session_for(prompt.len() + ROOM, i != 1)?;
                assert_eq!(model.mtp_pages()[1] > before, i != 1);
                let mut random = Random::new(3);
                let first = model.prefill_and_draw(prompt, &mut session, &WARM, &mut random)?;
                talks.push((session, random, vec![first]));
            }
            let mut plains = 0;
            for i in 0..ROUNDS {
                // Every fifth round is plain, by the depths asked for.
                let depth = |s: usize| if i % 5 == 4 { 0 } else { (i + s) % 4 };
                let turns = talks.iter().zip(&wants).enumerate();
                let turns = turns.map(|(s, ((_, _, answer), (_, want)))| {
                    (want.known[answer.len()..].to_vec(), (i / 2 + s) % 4)
                });
                let turns = turns.collect();
                put_right_ones(model, turns);
                let feeds = talks.iter_mut().enumerate();
                let mut feeds: Vec<_> = feeds
                    .map(|(s, (session, random, answer))| feed(session, random, answer, depth(s)))
                    .collect();
                let drawn = model.step_drafting(&mut feeds);
                drop(feeds);
                plains += usize::from(model.last_round().plain);
                for (s, (drawn, talk)) in drawn.into_iter().zip(&mut talks).enumerate() {
                    let drawn = drawn?;
                    assert!(drawn.fault.is_none());
                    assert_eq!(drawn.drafted, if s == 1 { 0 } else { depth(s) });
                    talk.2.extend(drawn.tokens);
                }
            }
            assert!(plains >= ROUNDS / 5, "{plains} plain rounds");
            for (s, ((session, random, answer), (prompt, want))) in
                talks.into_iter().zip(&wants).enumerate()
            {
                assert_eq!(answer, want.known[..answer.len()], "{format} {s}");
                assert_eq!(session.drafts(), s != 1);
                let end = model.digest(&session)?;
                let mut session = session;
                let drafts = session.drafts();
                let read = drafts.then(|| caught_up(model, &mut session));
                let read = read.transpose()?;
                model.close(session);
                if let Some(read) = read {
                    let alone = plain_caught_up(model, prompt, &answer)?;
                    assert_eq!(read, alone, "{format} {s}: what the layer has read");
                }
                let mut again = Random::new(3);
                let (_, tokens, alone) = plain(model, prompt, answer.len() - 1)?;
                assert_eq!((tokens, alone), (answer.clone(), end), "{format} {s}");
                // As many draws as tokens.
                for _ in &answer {
                    again.unit();
                }
                assert_eq!(format!("{again:?}"), format!("{random:?}"), "{format} {s}");
            }
            free_pages(model, "after the rounds");
            println!("SIDE BY SIDE {format}: {plains} plain rounds of {ROUNDS}");
            no_faults(model);
            Ok(())
        })?;
    }
    Ok(())
}

/// A session closes in every state and leaves no page of either pool, and the store stays under a
/// cap that holds only some of the prompts, with drafts and without. The pool of the layer never
/// refuses or delays a request: one that does not fit it goes without drafts, counted.
#[test]
#[ignore = "requires CUDA with 11 GB free, and NVRTC. Takes minutes"]
fn gpu_closing_gives_the_pages_of_both_pools_back() -> Result<()> {
    const LEN: usize = 10 * BLOCK + 30;
    let fixture = Fixture::new()?;
    fixture.with_kv(&FP8, 2, LEN + ROOM, 2 * (LEN + ROOM), |model| {
        attach(model, LEN + ROOM, 2, &FP8)?;
        model.keep_prefixes(None)?;
        let prompt = tokens(100, LEN);
        let mut random = Random::new(3);
        // Restored calls first: 8 blocks, then the last two with the state. Then the last chunk.
        for kept in [false, true] {
            let calls = if kept { 3 } else { 11 };
            for stop in 0..=calls {
                let mut session = model.open_prompt(&prompt, None, LEN + ROOM)?.session;
                let mut rest = &prompt[..];
                let mut last = None;
                for _ in 0..stop {
                    match model.read(rest, &mut session, &WARM, &mut random)? {
                        Progress::Read(n) => rest = &rest[n..],
                        Progress::Drawn(id) => last = Some(id),
                    }
                }
                assert_eq!(last.is_some(), stop == calls, "{kept} {stop}");
                assert!(session.drafts() && model.mtp_pages()[1] > 0);
                if let Some(id) = last {
                    let mut answer = vec![id];
                    for depth in [3, 0, 2] {
                        let feeds = &mut [feed(&mut session, &mut random, &answer, depth)];
                        answer.extend(model.step_drafting(feeds).remove(0)?.tokens);
                    }
                }
                model.close(session);
                free_pages(model, &format!("kept {kept}, after {stop} calls"));
                if !kept && stop < calls {
                    // The next one starts anew.
                    model.settle_prefixes();
                    model.reuse.as_mut().expect("on").store.clear();
                }
            }
        }
        let stats = model.prefix_stats().expect("on").store;
        assert_eq!((stats.blocks, stats.orphans), (10, 0));
        no_faults(model);

        // Room for about seven blocks and their states: the prompts push each other out.
        let [block, state] = model.kept_beside().expect("on");
        let one = model.kept_block_sizes().expect("on").iter().sum::<usize>() + block + 4 * BLOCK;
        let state = model.reuse.as_ref().expect("on").state_bytes + state;
        let cap = 7 * one + 4 * state;
        drop(model.reuse.take());
        model.keep_prefixes(Some(cap))?;
        let prompts: Vec<_> = (0..4)
            .map(|i| tokens(110 + i, (2 + i as usize) * BLOCK + 40))
            .collect();
        let mut wants = Vec::new();
        for prompt in &prompts {
            wants.push(from_the_start(model, prompt)?);
        }
        let (mut hits, mut misses) = (0, 0);
        // Every third without drafts: the store holds prompts with and without the extras.
        let without = model.draft_stats().expect("attached");
        for (k, i) in [0, 1, 0, 2, 3, 2, 0, 1, 1, 3, 2, 0].into_iter().enumerate() {
            let (prompt, want, drafts) = (&prompts[i], &wants[i], k % 3 != 1);
            let opened = model.open_prompt_for(prompt, None, prompt.len() + ROOM, drafts)?;
            *(if opened.cached > 0 {
                &mut hits
            } else {
                &mut misses
            }) += 1;
            if drafts {
                let seen = talk(model, opened.session, prompt, &want.known)?;
                assert_eq!(seen, want.seen, "within the cap, prompt {i}");
            } else {
                let (read, answer) = without_drafts(model, opened.session, prompt, 12)?;
                assert_eq!(
                    read, want.seen.read,
                    "within the cap, prompt {i} without drafts"
                );
                assert_eq!(answer, want.known[..12], "within the cap, prompt {i}");
            }
            model.settle_prefixes();
            let stats = model.prefix_stats().expect("on").store;
            assert!(stats.bytes <= cap && stats.orphans == 0, "{stats:?}");
        }
        assert_eq!(model.draft_stats().map(|s| s.faults), Some(without.faults));
        println!("WITHIN A CAP of {cap}: {hits} hits, {misses} misses, with and without drafts");
        assert!(hits > 1 && misses > 4);
        no_faults(model);

        // The layer has a place for one session of the two that the model has places for. It never
        // refuses a request, nor makes it wait: the second one goes without drafts.
        drop((model.reuse.take(), model.mtp.take()));
        attach(model, LEN + ROOM, 1, &FP8)?;
        let before = model.draft_stats().expect("attached");
        let one = model.session(LEN + ROOM)?;
        assert_eq!(model.room(LEN + ROOM), Ok(()), "the layer has no place");
        assert_eq!(model.room_for(LEN + ROOM, true), Ok(()));
        // The kept prefixes need no place of the layer either.
        model.keep_prefixes(None)?;
        let short = tokens(103, 3 * BLOCK + 7);
        let plain_short = from_the_start_without(model, &short)?;
        let other = model.open_prompt(&short, None, LEN + ROOM)?.session;
        assert!(one.drafts() && !other.drafts());
        let got = without_drafts(model, other, &short, 12)?;
        assert_eq!(got, plain_short);
        let stats = model.draft_stats().expect("attached");
        assert_eq!(
            stats.faults[Stage::Open as usize],
            before.faults[Stage::Open as usize] + 1
        );
        // And among those that found no room, which `/metrics` shows apart.
        assert_eq!(stats.no_room, before.no_room + 1);
        let reason = stats.last_fault.expect("a reason");
        assert!(reason.contains("no room"), "{reason}");
        println!("ADMITTED without drafts: {reason}");
        assert_eq!(model.room(1), Ok(()));
        let other = model.session(LEN + ROOM)?;
        assert_eq!(
            model.room(1),
            Err(Refusal::NotNow),
            "the model has no place"
        );
        drop(one);
        drop(other);
        assert_eq!(model.room(LEN + ROOM), Ok(()));
        free_pages(model, "after both");
        Ok(())
    })
}

/// The layer fails for one session at every place where it can. That session gets the answer that
/// it would, without drafts, and the one beside it keeps its own. The failure is counted once, with
/// its reason.
#[test]
#[ignore = "requires CUDA with 11 GB free, and NVRTC. Takes minutes"]
fn gpu_a_layer_that_fails_costs_one_session_its_drafts() -> Result<()> {
    const LEN: usize = 2 * BLOCK + 33;
    const SHORT: usize = 60;
    #[derive(Debug, Clone, Copy, PartialEq)]
    enum Fault {
        Open,
        Read,
        ShortRead,
        Save,
        Restore,
        NoExtra,
        CutExtra,
        CutBlock,
        Draft,
        Pages,
        PagesAtDepth0,
        Behind,
    }
    use Fault::*;
    let all = [
        (Open, Stage::Open, "no room"),
        (Read, Stage::Read, "poked"),
        (ShortRead, Stage::Read, "poked"),
        (Save, Stage::Save, "poked"),
        (Restore, Stage::Restore, "poked"),
        (NoExtra, Stage::Restore, "missing"),
        (CutExtra, Stage::Restore, "missing"),
        (CutBlock, Stage::Restore, "missing"),
        (Draft, Stage::Round, "not finite"),
        (Pages, Stage::Round, "no page"),
        (PagesAtDepth0, Stage::Round, "no page"),
        (Behind, Stage::Round, "followed"),
    ];
    let fixture = Fixture::new()?;
    fixture.with_kv(&FP8, 2, LEN + ROOM, 2 * (LEN + ROOM), |model| {
        attach(model, LEN + ROOM, 2, &FP8)?;
        model.keep_prefixes(None)?;
        let good_prompt = tokens(120, SHORT);
        let good_want = from_the_start(model, &good_prompt)?;
        for (n, (fault, stage, why)) in all.into_iter().enumerate() {
            let len = if fault == ShortRead { SHORT } else { LEN };
            let prompt = tokens(130 + n as u64, len);
            let want = from_the_start(model, &prompt)?;
            let restores = [Restore, NoExtra, CutExtra, CutBlock].contains(&fault);
            if restores {
                through_the_store(model, &prompt, &want, 0, "to be restored")?;
            }
            if fault == Open {
                // Another layer, with a place for one session only.
                drop((model.reuse.take(), model.mtp.take()));
                attach(model, LEN + ROOM, 1, &FP8)?;
                model.keep_prefixes(None)?;
            }
            let before = model.draft_stats().expect("attached");

            let mut good = model.session(SHORT + ROOM)?;
            let mut good_random = Random::new(3);
            let first = model.prefill_and_draw(&good_prompt, &mut good, &WARM, &mut good_random)?;
            let mut good_answer = vec![first];

            let opened = model.open_prompt(&prompt, None, len + ROOM)?;
            let mut bad = opened.session;
            assert_eq!(opened.cached, if restores { 2 * BLOCK } else { 0 });
            if let Some(drafter) = &bad.drafter {
                let slot = drafter.pages.slot();
                let mtp = model.mtp.as_mut().expect("attached");
                mtp.poke = match fault {
                    Read | ShortRead => Some((Stage::Read, slot)),
                    Save => Some((Stage::Save, slot)),
                    Restore => Some((Stage::Restore, slot)),
                    _ => None,
                };
            }
            if restores && fault != Restore {
                let hit = bad.plan.as_mut().and_then(|plan| plan.hit.as_mut());
                let hit = hit.expect("restores");
                let half = |bytes: &[u8]| bytes[..bytes.len() / 2].to_vec();
                match fault {
                    NoExtra => hit.extra = None,
                    CutExtra => {
                        let cut = half(hit.extra.as_ref().expect("whole"));
                        hit.extra = Some(Arc::new(cut.into_boxed_slice()));
                    }
                    _ => {
                        let block = &hit.blocks[1];
                        let own = block.arrays().iter().map(|a| a.to_vec()).collect();
                        let beside = block.extras().iter().map(|a| half(a)).collect();
                        hit.blocks[1] = Arc::new(Block::with_extras(own, beside));
                    }
                }
            }
            let mut bad_random = Random::new(3);
            let first = model.prefill_and_draw(&prompt, &mut bad, &WARM, &mut bad_random)?;
            assert_eq!(model.digest(&bad)?, want.seen.read, "{fault:?}");
            let mut bad_answer = vec![first];
            let later = stage == Stage::Round;
            assert_eq!(bad.drafts(), later, "{fault:?} after the prompt");
            match fault {
                Draft => {
                    let mut mtp = model.mtp.take().expect("attached");
                    mtp.spoil(model, bad.drafter.as_ref().expect("a drafter"))?;
                    model.mtp = Some(mtp);
                }
                Pages | PagesAtDepth0 => bad.drafter.as_mut().expect("a drafter").starved = true,
                Behind => {
                    let feed = Feed {
                        session: &mut bad,
                        tokens: &bad_answer[..1],
                        sampling: &WARM,
                        random: &mut bad_random,
                    };
                    let drawn = model.step(&mut [feed]).remove(0)?;
                    bad_answer.extend(drawn);
                }
                _ => {}
            }

            let (mut guesses, mut faults) = (Vec::new(), Vec::new());
            for i in 0..ROUNDS {
                let (depth, hits) = pace(i);
                let good_first = i % 2 == 0;
                let known = [
                    (good_want.known[good_answer.len()..].to_vec(), hits),
                    (want.known[bad_answer.len()..].to_vec(), 2),
                ];
                let bad_depth = if fault == PagesAtDepth0 { 0 } else { 3 };
                let mut turns = known.to_vec();
                let good_feed = feed(&mut good, &mut good_random, &good_answer, depth);
                let bad_feed = feed(&mut bad, &mut bad_random, &bad_answer, bad_depth);
                let mut feeds = vec![good_feed, bad_feed];
                if !good_first {
                    feeds.reverse();
                    turns.reverse();
                }
                let log = put_right_ones(model, turns);
                let mut out = model.step_drafting(&mut feeds);
                drop(feeds);
                let own = log.take();
                if !good_first {
                    out.reverse();
                }
                // The list has a place for each turn, empty for one without drafts.
                let at = usize::from(!good_first);
                guesses.extend(own.get(at).filter(|g| !g.is_empty()).cloned());
                let drawn = out.pop().expect("two")?;
                faults.extend(drawn.fault.map(|e| e.to_string()));
                bad_answer.extend(drawn.tokens);
                let drawn = out.pop().expect("two")?;
                assert!(
                    drawn.fault.is_none(),
                    "{fault:?}: the good one, {:?}",
                    drawn.fault
                );
                good_answer.extend(drawn.tokens);
            }
            assert!(!bad.drafts() && good.drafts(), "{fault:?}");
            assert_eq!(faults.len(), usize::from(later), "{fault:?}: {faults:?}");
            assert_eq!(bad_answer, want.known[..bad_answer.len()], "{fault:?}");
            assert_eq!(good_answer, good_want.seen.tokens, "{fault:?}");
            let mut wanted = good_want.seen.guesses.clone();
            wanted.retain(|g| !g.is_empty());
            assert_eq!(guesses, wanted, "{fault:?}: the guesses of the good one");
            assert_eq!(
                followed(model, &good)?,
                good_want.seen.followed_end,
                "{fault:?}"
            );
            assert_eq!(model.digest(&good)?, good_want.seen.end, "{fault:?}");
            let end = model.digest(&bad)?;
            model.close(bad);
            model.close(good);
            free_pages(model, "after a failure");
            let (_, _, alone) = plain(model, &prompt, bad_answer.len() - 1)?;
            assert_eq!(end, alone, "{fault:?}: the failed one at its end");

            let after = model.draft_stats().expect("attached");
            let mut counted = before.faults;
            counted[stage as usize] += 1;
            let reason = after.last_fault.expect("a reason");
            println!(
                "FAILED {fault:?}: {} rounds of the good one alike, {reason}",
                ROUNDS
            );
            assert_eq!(after.faults, counted, "{fault:?}");
            assert!(
                reason.starts_with(stage.name()) && reason.contains(why),
                "{reason}"
            );
            // What a failed one kept is whole for the model, and not taken for more than it is.
            if len == LEN {
                let whole = if restores { 2 } else { 0 };
                let cached = match fault {
                    Read | Save | Open => 0,
                    Draft | Pages | PagesAtDepth0 | Behind => 2,
                    _ => whole,
                };
                through_the_store(model, &prompt, &want, cached * BLOCK, "after a failure")?;
                through_the_store(model, &prompt, &want, 2 * BLOCK, "after that")?;
            }
            if fault == Open {
                drop((model.reuse.take(), model.mtp.take()));
                attach(model, LEN + ROOM, 2, &FP8)?;
                model.keep_prefixes(None)?;
            }
        }
        Ok(())
    })
}

/// Without a layer, the engine that the server runs steps as [`Model::step`] did before there were
/// drafts, token for token, two sessions in a step, and makes nothing of drafts: no buffer of kept
/// rows or of windows, no graph of either, no counters.
#[test]
#[ignore = "requires CUDA with 9 GB free, and NVRTC"]
fn gpu_without_a_layer_the_engine_steps_as_before() -> Result<()> {
    use crate::engine::{Engine, Job, Taken};
    const COUNT: usize = 40;
    let fixture = Fixture::new()?;
    fixture.with_kv(&FP8, 2, 4_096, 8_192, |model| {
        let prompts = [tokens(180, 300), tokens(181, 2_100)];
        let mut engine = Engine::new(&mut *model, 2);
        let mut logs = Vec::new();
        for prompt in &prompts {
            let log: Rc<RefCell<Vec<u32>>> = Rc::default();
            let to = log.clone();
            let job = Job {
                prompt: prompt.clone(),
                shared: None,
                max_tokens: COUNT,
                end: Vec::new(),
                sampling: WARM,
                seed: 3,
                on_token: Box::new(move |slice| {
                    to.borrow_mut().extend(slice);
                    Ok(Taken {
                        used: slice.len(),
                        finish: None,
                    })
                }),
            };
            engine.submit(job).expect("room");
            logs.push(log);
        }
        let mut together = 0;
        while !engine.idle() {
            engine.step();
            together = together.max(engine.running());
        }
        drop(engine);
        assert_eq!(together, 2, "the two never shared a step");
        for (prompt, log) in prompts.iter().zip(&logs) {
            let (_, known, _) = plain(model, prompt, COUNT - 1)?;
            assert_eq!(*log.borrow(), known);
        }
        assert!(model.mtp().is_none() && model.draft_stats().is_none());
        assert!(model.draft_report().is_none());
        let accel = model.accel.as_ref().expect("resident");
        assert!(accel.kept.is_none() && accel.window.is_none());
        let graphs = model.graph_counts();
        assert_eq!(
            (graphs.kept, graphs.windows, graphs.commits, graphs.drafts),
            Default::default()
        );
        assert!(graphs.plain.held > 0);
        println!(
            "WITHOUT A LAYER: {} graphs of plain steps, nothing else",
            graphs.plain.held
        );
        Ok(())
    })
}

/// `max_tokens` and the end tokens of a request.
type Limit = (usize, Vec<u32>);

/// The answers of `jobs` (prompt, `max_tokens`, end tokens, without drafts) through the engine with
/// `slots` slots, all at once.
fn through_the_engine(
    model: &mut Model<'_>,
    slots: usize,
    jobs: &[(Vec<u32>, usize, Vec<u32>, bool)],
) -> Vec<Vec<u32>> {
    use crate::engine::{Engine, Job, RequestFlags, Taken};
    let mut engine = Engine::new(&mut *model, slots);
    let mut logs = Vec::new();
    for (i, (prompt, max_tokens, end, no_drafts)) in jobs.iter().enumerate() {
        let log: Rc<RefCell<Vec<u32>>> = Rc::default();
        let to = log.clone();
        let ends = end.clone();
        let job = Job {
            prompt: prompt.clone(),
            shared: None,
            max_tokens: *max_tokens,
            end: end.clone(),
            sampling: WARM,
            seed: 7 + i as u64,
            // As the server takes them: up to an end token, which stops the answer.
            on_token: Box::new(move |slice| {
                let at = slice.iter().position(|id| ends.contains(id));
                let used = at.map_or(slice.len(), |at| at + 1);
                to.borrow_mut().extend(&slice[..used]);
                Ok(Taken {
                    used,
                    finish: at.map(|_| rllm_text::stream::Finish::Stop),
                })
            }),
        };
        let flags = RequestFlags {
            no_drafts: *no_drafts,
            ..RequestFlags::default()
        };
        engine.submit_with(job, flags).expect("room");
        logs.push(log);
    }
    let mut together = 0;
    while !engine.idle() {
        engine.step();
        together = together.max(engine.running());
    }
    drop(engine);
    assert_eq!(
        together,
        jobs.len().min(slots),
        "the requests never shared a step"
    );
    logs.into_iter().map(|log| log.take()).collect()
}

/// Through the engine that the server runs: rounds that the governor plans, with right drafts
/// recalled from earlier answers, give the answers of plain steps, where `max_tokens` or an end
/// token falls at every place of a drafted group, beside a session that asked for no drafts.
#[test]
#[ignore = "requires CUDA with 9 GB free, and NVRTC"]
fn gpu_the_governed_engine_answers_as_plain_steps_at_every_end() -> Result<()> {
    const LONG: usize = 60;
    let fixture = Fixture::for_sessions(5)?;
    fixture.with_kv(&FP8, 5, 400, 5 * 400, |model| {
        attach(model, 400, 5, &FP8)?;
        model.recall_drafts(true);
        // The answers are short, and many of their rounds come while another prompt is read, where
        // the depth is held to what the read may lose: let it draft as deep as it pays there.
        model.set_read_share(1.);
        let prompts: Vec<Vec<u32>> = (0..5).map(|i| tokens(210 + i, 120 + 50 * i as usize)).collect();
        // Answers to recall later, and to find end tokens in.
        let plain_jobs = |most: &dyn Fn(usize) -> usize, ends: &dyn Fn(usize) -> Vec<u32>| {
            (prompts.iter().enumerate())
                .map(|(i, p)| (p.clone(), most(i), ends(i), true))
                .collect::<Vec<_>>()
        };
        let long = through_the_engine(model, 5, &plain_jobs(&|_| LONG, &|_| Vec::new()));
        // An end token at 4 places in a row: inside a group of right drafts at any depth.
        let first_at = |answer: &[u32], from: usize| {
            (from..answer.len()).find(|&k| !answer[..k].contains(&answer[k]))
        };
        let mut ends = Vec::new();
        // Late enough that all five run together by then.
        let mut from = 30;
        for answer in long.iter().take(4) {
            let k = first_at(answer, from).expect("a token not drawn before");
            ends.push((k, vec![answer[k]]));
            from = k + 1;
        }
        let cases: [(&str, Vec<Limit>); 2] = [
            ("max_tokens", (0..4).map(|i| (21 + i, Vec::new())).collect()),
            ("an end token", ends.iter().map(|(_, end)| (LONG, end.clone())).collect()),
        ];
        for (what, limits) in cases {
            let jobs = |drafts: bool| {
                let mut jobs: Vec<_> = (prompts.iter().zip(&limits))
                    .map(|(p, (most, end))| (p.clone(), *most, end.clone(), !drafts))
                    .collect();
                jobs.push((prompts[4].clone(), 40, Vec::new(), true));
                jobs
            };
            let want = through_the_engine(model, 5, &jobs(false));
            let before = model.draft_stats().expect("attached");
            let got = through_the_engine(model, 5, &jobs(true));
            let after = model.draft_stats().expect("attached");
            assert_eq!(got, want, "{what}");
            for (i, (answer, (most, end))) in got.iter().zip(&limits).enumerate() {
                match end.first() {
                    None => assert_eq!(answer.len(), *most, "{what} {i}"),
                    Some(end) => assert_eq!(answer.last(), Some(end), "{what} {i}"),
                }
            }
            assert_eq!(after.faults, before.faults, "{what}: {:?}", after.last_fault);
            let rounds = after.rounds - before.rounds;
            let accepted = after.accepted - before.accepted;
            let deepest = after.depths[MTP_DEPTH] - before.depths[MTP_DEPTH];
            println!(
                "GOVERNED {what}: {rounds} rounds with drafts, {accepted} right drafts, {deepest} at \
                 depth {MTP_DEPTH}; lengths {:?}",
                got.iter().map(Vec::len).collect::<Vec<_>>()
            );
            assert!(accepted > 20 && deepest > 0, "{what}: the drafts were not taken");
        }
        Ok(())
    })
}

/// The fields of the shape of a draft: rows, the sessions of each step, and the regime.
type Shape = (usize, [usize; 3], String);

/// The shapes of drafts stay few: four sessions at random depths and random right drafts, 2,000
/// rounds, with the shapes of before and with those of now, both with the caps of the model, then
/// those of now with the caps that the server keeps by default. Says which field of the shape made
/// so many before, and what each kind of graph recorded and let go after the first 100 rounds;
/// holds the rounds that record a draft then under 1 % with the caps of the model; and the tokens
/// and what the layer has read at the end are the same every way. Then the time of a draft of one
/// session at each depth, both ways. Run it alone, with `--release --nocapture`.
#[test]
#[ignore = "a measurement: requires CUDA with 13 GB free, and NVRTC. Takes minutes"]
fn gpu_draft_shapes_stay_few_over_many_rounds() -> Result<()> {
    const ROUNDS: usize = 2_000;
    const FIRST: usize = 100;
    // The graphs of windows and of drafts that the server keeps by default.
    const CAP: usize = 16;
    const LENS: [usize; 4] = [40, 300, 2_100, 4_500];
    // Plain steps of the answers that right drafts are taken from. Later drafts are wrong.
    const KNOWN: usize = 5_000;
    const POSITIONS: usize = 4_500 + 4 * ROUNDS + 8;
    let ms = |time: Duration| time.as_secs_f64() * 1e3;
    let median = |times: &mut Vec<Duration>| {
        times.sort_unstable();
        times.get(times.len() / 2).map_or(0., |t| ms(*t))
    };
    let fixture = Fixture::for_sessions(4)?;
    fixture.with_kv(&FP8, 4, POSITIONS, 4 * POSITIONS, |model| {
        attach(model, POSITIONS, 4, &FP8)?;
        let prompts: Vec<Vec<u32>> = (0..4).map(|i| tokens(190 + i as u64, LENS[i])).collect();
        let mut known: Vec<Vec<u32>> = Vec::new();
        let mut plain_talks = Vec::new();
        for prompt in &prompts {
            let mut random = Random::new(3);
            let mut session = model.session_for(POSITIONS, false)?;
            let first = model.prefill_and_draw(prompt, &mut session, &WARM, &mut random)?;
            plain_talks.push((session, random));
            known.push(vec![first]);
        }
        for at in 0..KNOWN {
            let mut feeds: Vec<Feed<'_>> = plain_talks
                .iter_mut()
                .zip(&known)
                .map(|((session, random), answer)| Feed {
                    session,
                    tokens: &answer[at..=at],
                    sampling: &WARM,
                    random,
                })
                .collect();
            let drawn = model.step(&mut feeds);
            drop(feeds);
            for (answer, drawn) in known.iter_mut().zip(drawn) {
                answer.extend(drawn?);
            }
        }
        for (session, _) in plain_talks {
            model.close(session);
        }
        let mut ends = Vec::new();
        for (as_before, cap) in [(true, MAX_GRAPHS), (false, MAX_GRAPHS), (false, CAP)] {
            let what = if as_before { "before" } else { "now" };
            model.drop_graphs();
            let mut mtp = model.mtp.take().expect("on");
            let set = mtp.shapes_as_before(model, as_before);
            model.mtp = Some(mtp);
            set?;
            // The caps of the model, then those that the server keeps by default (`--mtp-graphs`).
            let what = &format!("{what} with caps of {cap}");
            model.cap_graphs(cap, cap)?;
            let mut talks = Vec::new();
            for prompt in &prompts {
                let mut random = Random::new(3);
                let mut session = model.session(POSITIONS)?;
                let first = model.prefill_and_draw(prompt, &mut session, &WARM, &mut random)?;
                talks.push((session, random, vec![first]));
            }
            // What recorded, and what went, kind by kind, after the first rounds.
            let kinds = |g: &GraphCounts| {
                let all = [g.plain, g.kept, g.windows, g.commits, g.drafts];
                (all.map(|g| g.recorded), all.map(|g| g.evicted), g.drafts.unrecorded)
            };
            let (mut by_kind, mut went, mut first_seen) = ([0u64; 5], [0u64; 5], 0);
            let mut other_rounds = Vec::new();
            let mut seed = 11u64;
            let mut below = |n: u64| {
                seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                (seed >> 33) % n
            };
            let (mut recorded, mut drafts_recorded, mut unrecorded) = (0, 0, 0);
            let (mut times, mut all) = (Vec::new(), Duration::ZERO);
            for round in 0..ROUNDS {
                let depths: Vec<usize> = (0..4).map(|_| below(4) as usize).collect();
                let hits: Vec<usize> = (0..4).map(|_| below(4) as usize).collect();
                let turns: Vec<(Vec<u32>, usize)> = talks
                    .iter()
                    .zip(&known)
                    .zip(&hits)
                    .map(|(((_, _, answer), known), &hits)| {
                        let rest = known.get(answer.len()..).unwrap_or_default().to_vec();
                        let hits = if rest.len() > MTP_DEPTH { hits } else { 0 };
                        let mut rest = rest;
                        rest.resize(MTP_DEPTH + 1, 0);
                        (rest, hits)
                    })
                    .collect();
                put_right_ones(model, turns);
                let before = model.mtp().expect("on").draft_graphs();
                let counts = kinds(&model.graph_counts());
                let mut feeds: Vec<_> = talks
                    .iter_mut()
                    .zip(&depths)
                    .map(|((session, random, answer), &depth)| feed(session, random, answer, depth))
                    .collect();
                let drawn = model.step_drafting(&mut feeds);
                drop(feeds);
                for (talk, drawn) in talks.iter_mut().zip(drawn) {
                    let drawn = drawn?;
                    assert!(drawn.fault.is_none(), "{:?}", drawn.fault);
                    talk.2.extend(drawn.tokens);
                }
                let report = model.last_round();
                let after = model.mtp().expect("on").draft_graphs();
                let now = kinds(&model.graph_counts());
                if round >= FIRST {
                    for k in 0..5 {
                        by_kind[k] += now.0[k] - counts.0[k];
                        went[k] += now.1[k] - counts.1[k];
                    }
                    first_seen += now.2 - counts.2;
                    // A draft of a shape that came first ran without a graph: its time says
                    // nothing of later rounds, as that of one that recorded.
                    if now.2 > counts.2 {
                        assert!(report.recorded, "round {round}: a first sighting");
                    }
                    let drafted = now.0[4] > counts.0[4];
                    if report.recorded && !drafted {
                        let what: Vec<_> = (0..5).filter(|&k| now.0[k] > counts.0[k]).collect();
                        let rows = model.mtp().expect("on").shapes().len();
                        other_rounds.push((round, what, now.2 > counts.2, depths.clone(), rows));
                    }
                    recorded += usize::from(report.recorded);
                    drafts_recorded += usize::from(after.recorded > before.recorded);
                    unrecorded += (after.unrecorded - before.unrecorded) as usize;
                    let took = report.draft + report.catch_up;
                    all += took;
                    if !report.recorded {
                        times.push(took);
                    }
                }
            }
            model.mtp.as_mut().expect("on").swap = None;
            for (talk, known) in talks.iter().zip(&known) {
                let n = talk.2.len().min(known.len());
                assert_eq!(talk.2[..n], known[..n], "{what}");
            }
            let shapes = model.mtp().expect("on").shapes();
            let distinct = |f: &dyn Fn(&Shape) -> String| {
                shapes.iter().map(f).collect::<std::collections::HashSet<_>>().len()
            };
            let counted = ROUNDS - FIRST;
            println!(
                "SHAPES {what}: {} shapes of drafts in {ROUNDS} rounds; {} of rows, {} of steps, {} \
                 of regimes, {} of rows and steps. After the first {FIRST} rounds: {recorded} rounds \
                 recorded a graph, {drafts_recorded} a draft ({:.2} %), {unrecorded} drafts ran \
                 without one; a draft and its catching up took {:.2} ms in the median round that \
                 recorded nothing, {:.2} ms on average with all",
                shapes.len(),
                distinct(&|s| s.0.to_string()),
                distinct(&|s| format!("{:?}", s.1)),
                distinct(&|s| s.2.clone()),
                distinct(&|s| format!("{} {:?}", s.0, s.1)),
                100. * drafts_recorded as f64 / counted as f64,
                median(&mut times),
                ms(all) / counted as f64,
            );
            println!(
                "SHAPES {what}: after the first {FIRST} rounds recorded plain, kept, \
                 windows, commits, drafts {by_kind:?}, went {went:?}, {first_seen} drafts of a \
                 shape seen first; held at the end {:?}",
                {
                    let g = model.graph_counts();
                    [g.plain, g.kept, g.windows, g.commits, g.drafts].map(|g| g.held)
                }
            );
            for (round, made, first, depths, shapes) in &other_rounds {
                println!(
                    "SHAPES {what}: round {round} recorded no draft but kinds {made:?} (0 plain, 1 \
                     kept, 2 window, 3 commit), a first sighting {first}, depths {depths:?}, {shapes} \
                     shapes of drafts so far"
                );
            }
            if !as_before && cap == MAX_GRAPHS {
                assert!(drafts_recorded * 100 < counted, "{drafts_recorded} of {counted}");
            }
            let mut end = Vec::new();
            for (mut session, _, answer) in talks {
                end.push((answer, model.digest(&session)?, caught_up(model, &mut session)?));
                model.close(session);
            }
            ends.push(end);
        }
        // The same depths and right drafts every way settle the same tokens, and the layer has read
        // the same of them.
        for (run, now) in ends.iter().enumerate().skip(1) {
            for (s, (before, now)) in ends[0].iter().zip(now).enumerate() {
                assert_eq!(before.0.len(), now.0.len(), "run {run}, session {s}");
                assert_eq!(before.0, now.0, "run {run}, session {s}");
                assert_eq!((&before.1, &before.2), (&now.1, &now.2), "run {run}, session {s}");
            }
        }
        // One session at each depth, both ways.
        for as_before in [true, false] {
            let mut mtp = model.mtp.take().expect("on");
            let set = mtp.shapes_as_before(model, as_before);
            model.mtp = Some(mtp);
            set?;
            let mut random = Random::new(3);
            let mut session = model.session(POSITIONS)?;
            let prompt = tokens(199, 2_100);
            let first = model.prefill_and_draw(&prompt, &mut session, &WARM, &mut random)?;
            let mut answer = vec![first];
            for depth in [1, 2, 3] {
                let mut drafts = Vec::new();
                for i in 0..60 {
                    let feeds = &mut [feed(&mut session, &mut random, &answer, depth)];
                    answer.extend(model.step_drafting(feeds).remove(0)?.tokens);
                    let report = model.last_round();
                    if i >= 10 && !report.recorded {
                        drafts.push(report.draft + report.catch_up);
                    }
                }
                println!(
                    "DRAFT one session, {}: depth {depth} {:.2} ms",
                    if as_before { "before" } else { "now" },
                    median(&mut drafts)
                );
            }
            model.close(session);
        }
        Ok(())
    })
}

/// What the layer guessed for one session, round by round.
type Guessed = Vec<Vec<u32>>;

/// The depth and the right drafts of every session in every round.
type Rounds = Vec<[(usize, usize); 4]>;

/// `ROUNDS` rounds of the sessions `which` of `prompts` together, with the depths and right drafts
/// of `plan`: what the layer itself guessed for each, round by round, and the tokens it settled.
/// Right drafts are put in the place of the guesses after they are written down, so a session sees
/// the same tokens with others as alone.
fn guessed(
    model: &mut Model<'_>,
    prompts: &[Vec<u32>],
    known: &[Vec<u32>],
    which: &[usize],
    plan: &Rounds,
    positions: usize,
) -> Result<(Vec<Guessed>, Vec<Vec<u32>>)> {
    let mut talks = Vec::new();
    for &s in which {
        let mut random = Random::new(3);
        let mut session = model.session(positions)?;
        let first = model.prefill_and_draw(&prompts[s], &mut session, &WARM, &mut random)?;
        talks.push((session, random, vec![first]));
    }
    let mut guesses = vec![Vec::new(); which.len()];
    for round in plan {
        let turns: Vec<(Vec<u32>, usize)> = (talks.iter().zip(which))
            .map(|((_, _, answer), &s)| {
                let mut rest = known[s].get(answer.len()..).unwrap_or_default().to_vec();
                let hits = if rest.len() > MTP_DEPTH {
                    round[s].1
                } else {
                    0
                };
                rest.resize(MTP_DEPTH + 1, 0);
                (rest, hits)
            })
            .collect();
        let log = put_right_ones(model, turns);
        let mut feeds: Vec<_> = (talks.iter_mut().zip(which))
            .map(|((session, random, answer), &s)| feed(session, random, answer, round[s].0))
            .collect();
        let drawn = model.step_drafting(&mut feeds);
        drop(feeds);
        for (talk, drawn) in talks.iter_mut().zip(drawn) {
            let drawn = drawn?;
            assert!(drawn.fault.is_none(), "{:?}", drawn.fault);
            talk.2.extend(drawn.tokens);
        }
        // Nobody drafted: the layer was not asked.
        let log = log.borrow();
        for (j, guesses) in guesses.iter_mut().enumerate() {
            guesses.push(log.get(j).cloned().unwrap_or_default());
        }
    }
    model.mtp.as_mut().expect("on").swap = None;
    let mut answers = Vec::new();
    for (session, _, answer) in talks {
        model.close(session);
        answers.push(answer);
    }
    Ok((guesses, answers))
}

/// The guesses of the layer itself: four sessions together draft as deep as the deepest of them,
/// from recorded graphs and from launches of a shape seen first, and each gets the guesses that it
/// gets alone at its own depth, round by round, token for token. Right drafts are taken from plain
/// answers, so that rounds settle several tokens.
#[test]
#[ignore = "requires CUDA with 13 GB free, and NVRTC. Takes minutes"]
fn gpu_guesses_of_sessions_together_are_those_of_each_alone() -> Result<()> {
    const ROUNDS: usize = 400;
    const LENS: [usize; 4] = [40, 300, 2_100, 4_500];
    const KNOWN: usize = 4 * ROUNDS + 8;
    const POSITIONS: usize = 4_500 + KNOWN + 8;
    let fixture = Fixture::for_sessions(4)?;
    fixture.with_kv(&FP8, 4, POSITIONS, 4 * POSITIONS, |model| {
        attach(model, POSITIONS, 4, &FP8)?;
        model.cap_graphs(16, 16)?;
        let prompts: Vec<Vec<u32>> = (0..4).map(|i| tokens(170 + i as u64, LENS[i])).collect();
        let mut known: Vec<Vec<u32>> = Vec::new();
        let mut plain_talks = Vec::new();
        for prompt in &prompts {
            let mut random = Random::new(3);
            let mut session = model.session_for(POSITIONS, false)?;
            let first = model.prefill_and_draw(prompt, &mut session, &WARM, &mut random)?;
            plain_talks.push((session, random));
            known.push(vec![first]);
        }
        for at in 0..KNOWN {
            let mut feeds: Vec<Feed<'_>> = (plain_talks.iter_mut().zip(&known))
                .map(|((session, random), answer)| Feed {
                    session,
                    tokens: &answer[at..=at],
                    sampling: &WARM,
                    random,
                })
                .collect();
            let drawn = model.step(&mut feeds);
            drop(feeds);
            for (answer, drawn) in known.iter_mut().zip(drawn) {
                answer.extend(drawn?);
            }
        }
        for (session, _) in plain_talks {
            model.close(session);
        }
        let mut seed = 5u64;
        let mut below = |n: u64| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            ((seed >> 33) % n) as usize
        };
        let plan: Rounds = (0..ROUNDS)
            .map(|_| {
                let mut round = [(0, 0); 4];
                round.iter_mut().for_each(|r| *r = (below(4), below(4)));
                round
            })
            .collect();
        let before = model.graph_counts().drafts;
        let (together, answers) =
            guessed(model, &prompts, &known, &[0, 1, 2, 3], &plan, POSITIONS)?;
        let after = model.graph_counts().drafts;
        // Rounds where a session drafted less deep than another did.
        let shallower = (plan.iter())
            .map(|r| {
                let most = r.iter().map(|d| d.0).max().unwrap_or(0);
                r.iter().filter(|d| (1..most).contains(&d.0)).count()
            })
            .sum::<usize>();
        let (recorded, first_seen) = (
            after.recorded - before.recorded,
            after.unrecorded - before.unrecorded,
        );
        println!(
            "GUESSES together: {ROUNDS} rounds, {shallower} drafts beside deeper ones, {recorded} \
             graphs of drafts recorded and {first_seen} drafts of a shape seen first"
        );
        assert!(shallower > ROUNDS / 2 && first_seen > 0 && recorded > 0);
        for s in 0..4 {
            let (alone, answer) = guessed(model, &prompts, &known, &[s], &plan, POSITIONS)?;
            assert_eq!(answer[0], answers[s], "the tokens of session {s}");
            let n = answers[s].len().min(known[s].len());
            assert_eq!(answers[s][..n], known[s][..n], "session {s}");
            let mut drafted = 0;
            for (round, (with, own)) in together[s].iter().zip(&alone[0]).enumerate() {
                assert_eq!(with.len(), plan[round][s].0, "session {s}, round {round}");
                assert_eq!(with, own, "session {s}, round {round}: {:?}", plan[round]);
                drafted += with.len();
            }
            println!("GUESSES session {s}: {drafted} guesses, the same alone");
        }
        Ok(())
    })
}

/// What four sessions at mixed depths make of recorded graphs: how many shapes of each kind, the
/// memory of the card they take as the driver says, what recording one takes, and whether letting
/// them go gives the memory back. Then the same rounds with fewer graphs kept, and what
/// re-recording costs then. Last, drafts of one session at each depth and what catching up costs,
/// to set the tables of the governor beside those of the reference machine. Run it alone, with
/// `--release --nocapture`.
#[test]
#[ignore = "a measurement: requires CUDA with 13 GB free, and NVRTC. Takes minutes"]
fn gpu_graphs_of_four_sessions_at_mixed_depths() -> Result<()> {
    const ROUNDS: usize = 240;
    // Rows that see few tokens, more, more groups than the budget, and Tensor Cores for them.
    const LENS: [usize; 4] = [40, 300, 2_100, 4_500];
    const STEPS: usize = 4 * ROUNDS + 2;
    const POSITIONS: usize = 4_500 + STEPS + 1;
    let mib = |bytes: i64| bytes as f64 / f64::from(1 << 20);
    let ms = |time: Duration| time.as_secs_f64() * 1e3;
    let fixture = Fixture::for_sessions(4)?;
    fixture.with_kv(&FP8, 4, POSITIONS, 4 * POSITIONS, |model| {
        attach(model, POSITIONS, 4, &FP8)?;
        let prompts: Vec<Vec<u32>> = (0..4).map(|i| tokens(160 + i as u64, LENS[i])).collect();
        // The answers of plain steps, longer than `plain` has room for.
        let mut known = Vec::new();
        for prompt in &prompts {
            let mut random = Random::new(3);
            let mut session = model.session_for(POSITIONS, false)?;
            let first = model.prefill_and_draw(prompt, &mut session, &WARM, &mut random)?;
            let mut answer = vec![first];
            for at in 0..STEPS {
                let feed = Feed {
                    session: &mut session,
                    tokens: &answer[at..=at],
                    sampling: &WARM,
                    random: &mut random,
                };
                let drawn = model.step(&mut [feed]).remove(0)?;
                answer.extend(drawn);
            }
            model.close(session);
            known.push(answer);
        }
        let free = |model: &Model<'_>| -> Result<i64> {
            model.synchronize()?;
            Ok(model.free_bytes()? as i64)
        };
        let mut most = model.graph_counts();
        for caps in [None, Some((16, 16)), Some((8, 8))] {
            if let Some((windows, drafts)) = caps {
                model.drop_graphs();
                model.cap_graphs(windows, drafts)?;
            }
            let mut talks = Vec::new();
            for prompt in &prompts {
                let mut random = Random::new(3);
                let mut session = model.session(POSITIONS)?;
                let first = model.prefill_and_draw(prompt, &mut session, &WARM, &mut random)?;
                talks.push((session, random, vec![first]));
            }
            let before = (free(model)?, model.graph_counts());
            let recorded = (model.recording(), model.mtp().expect("on").recording());
            // A fixed walk through depths and right drafts, alike for every cap.
            let mut seed = 7u64;
            let mut below = |n: u64| {
                seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                (seed >> 33) % n
            };
            let (mut rounds, mut recording_rounds, mut recording) = (0, 0, Duration::ZERO);
            for _ in 0..ROUNDS {
                let depths: Vec<usize> = (0..4).map(|_| below(4) as usize).collect();
                let hits: Vec<usize> = (0..4).map(|_| below(4) as usize).collect();
                let turns = talks.iter().zip(&known).zip(&hits);
                let turns = turns
                    .map(|(((_, _, answer), known), &hits)| (known[answer.len()..].to_vec(), hits))
                    .collect();
                put_right_ones(model, turns);
                let mut feeds: Vec<_> = talks
                    .iter_mut()
                    .zip(&depths)
                    .map(|((session, random, answer), &depth)| feed(session, random, answer, depth))
                    .collect();
                let drawn = model.step_drafting(&mut feeds);
                drop(feeds);
                for (talk, drawn) in talks.iter_mut().zip(drawn) {
                    let drawn = drawn?;
                    assert!(drawn.fault.is_none(), "{:?}", drawn.fault);
                    talk.2.extend(drawn.tokens);
                }
                let report = model.last_round();
                rounds += 1;
                if report.recorded {
                    recording_rounds += 1;
                    recording += report.all;
                }
            }
            model.mtp.as_mut().expect("on").swap = None;
            for (talk, known) in talks.iter().zip(&known) {
                assert_eq!(talk.2, known[..talk.2.len()]);
            }
            let after = (free(model)?, model.graph_counts());
            let recorded = (
                model.recording() - recorded.0,
                model.mtp().expect("on").recording() - recorded.1,
            );
            let (g0, g1) = (before.1, after.1);
            let mut line = format!("GRAPHS caps {caps:?}: {rounds} rounds of 4 sessions at depths 0..3;");
            let kinds = [
                ("plain steps", g0.plain, g1.plain, None),
                ("kept steps", g0.kept, g1.kept, Some(super::super::KEPT_GRAPHS)),
                ("windows", g0.windows, g1.windows, caps.map(|c| c.0)),
                ("commits", g0.commits, g1.commits, None),
                ("drafts", g0.drafts, g1.drafts, caps.map(|c| c.1)),
            ];
            for (name, g0, g1, cap) in kinds {
                let (recorded, evicted) = (g1.recorded - g0.recorded, g1.evicted - g0.evicted);
                line += &format!(
                    " {name} {} held, {recorded} recorded, {evicted} went, {:.1} MiB held, {:.0} ms \
                     of recording;",
                    g1.held,
                    mib(g1.bytes as i64),
                    ms(g1.recording - g0.recording),
                );
                // What is held is what was recorded less what went, and never more than the cap.
                assert_eq!(g1.held as u64, g0.held as u64 + recorded - evicted, "{name}");
                if let Some(cap) = cap {
                    assert!(g1.held <= cap, "{name}: {} held, cap {cap}", g1.held);
                    let over = (g0.held as u64 + recorded).saturating_sub(cap as u64);
                    assert!(evicted >= over, "{name}: {evicted} went, {over} had to");
                }
            }
            println!(
                "{line} the card lost {:.0} MiB in all. Recording: steps, windows and commits {:.0} \
                 ms, drafts {:.0} ms; {recording_rounds} rounds recorded something and took {:.0} ms",
                mib(before.0 - after.0),
                ms(recorded.0),
                ms(recorded.1),
                ms(recording),
            );
            if caps.is_none() {
                // The buffers that the plan of the server counts are those there are.
                let accel = model.accel.as_ref().expect("resident");
                let window = accel.window.as_ref().expect("a window ran");
                assert!(accel.kept.is_some(), "a plain step kept its rows");
                let kept_bytes = model.kept_bytes().buffers;
                let planned = model.mtp_bytes(4, crate::model::mtp::DraftHead::Bf16, false)?.buffers;
                let there = model.mtp().expect("on").card_bytes()[2]
                    + window.device_bytes()
                    + kept_bytes;
                assert_eq!(planned, there, "the buffers of the plan");
                // A lower cap lets the graphs over it go now, counted, with their bytes.
                let low = (g1.windows.held / 2, g1.drafts.held / 2);
                model.cap_graphs(low.0, low.1)?;
                let capped = model.graph_counts();
                for (name, was, now, cap) in [
                    ("windows", g1.windows, capped.windows, low.0),
                    ("drafts", g1.drafts, capped.drafts, low.1),
                ] {
                    assert_eq!(now.held, cap, "{name}");
                    assert_eq!(now.evicted - was.evicted, (was.held - cap) as u64, "{name}");
                    assert!(now.bytes <= was.bytes, "{name}: {} then {}", was.bytes, now.bytes);
                }
                let held = free(model)?;
                model.drop_graphs();
                let freed = free(model)? - held;
                println!(
                    "GRAPHS dropped: {} kept steps, {} windows, {} commits, {} drafts gave back \
                     {:.0} MiB",
                    g1.kept.held,
                    g1.windows.held,
                    g1.commits.held,
                    g1.drafts.held,
                    mib(freed)
                );
                let dropped = model.graph_counts();
                let held = [dropped.kept, dropped.windows, dropped.commits, dropped.drafts];
                assert!(held.iter().all(|g| (g.held, g.bytes) == (0, 0)), "{held:?}");
                // Those let go count as gone, and the most they held stays.
                let all = [
                    ("plain steps", g1.plain, dropped.plain),
                    ("kept steps", g1.kept, dropped.kept),
                    ("windows", capped.windows, dropped.windows),
                    ("commits", g1.commits, dropped.commits),
                    ("drafts", capped.drafts, dropped.drafts),
                ];
                for (name, was, now) in all {
                    assert_eq!(now.held, 0, "{name}");
                    assert_eq!(now.recorded, now.evicted, "{name}: {now:?}");
                    assert!(now.most_bytes >= was.bytes, "{name}: {was:?} {now:?}");
                    assert_eq!(now.most_bytes, was.most_bytes, "{name}");
                }
            }
            // What was held most never falls, and is never below what is held now.
            for (name, was, now) in [
                ("windows", most.windows, g1.windows),
                ("drafts", most.drafts, g1.drafts),
                ("commits", most.commits, g1.commits),
            ] {
                assert!(now.most_bytes >= was.most_bytes, "{name}: {was:?} {now:?}");
                assert!(now.most_bytes >= now.bytes, "{name}: {now:?}");
            }
            most = g1;
            for (session, ..) in talks {
                model.close(session);
            }
        }
        // Drafts and catching up of one session, beside those that the tables of the governor have
        // from the reference machine.
        let prompt = tokens(170, 2_100);
        let mut random = Random::new(3);
        let mut session = model.session(POSITIONS)?;
        let first = model.prefill_and_draw(&prompt, &mut session, &WARM, &mut random)?;
        let mut answer = vec![first];
        for depth in [1, 2, 3, 0] {
            let (mut drafts, mut catch_ups, mut alls) = (Vec::new(), Vec::new(), Vec::new());
            for i in 0..60 {
                let feeds = &mut [feed(&mut session, &mut random, &answer, depth)];
                answer.extend(model.step_drafting(feeds).remove(0)?.tokens);
                let report = model.last_round();
                if i >= 10 && !report.recorded {
                    drafts.push(report.draft);
                    catch_ups.push(report.catch_up);
                    alls.push(report.all);
                }
            }
            let median = |times: &mut Vec<Duration>| {
                times.sort_unstable();
                ms(times[times.len() / 2])
            };
            println!(
                "ROUND one session at depth {depth}: draft {:.2} ms, catch-up {:.2} ms, all {:.2} ms",
                median(&mut drafts),
                median(&mut catch_ups),
                median(&mut alls)
            );
        }
        model.close(session);
        Ok(())
    })
}

/// A plain step with the layer behind puts the row of each session where that session waits, and
/// nowhere else: sessions side by side, one without drafts among them, in either order, through the
/// catch-ups that move where the rows wait. The rows are those of one-token windows of twins that
/// read the same tokens, and the rows that waited before stay as they were.
#[test]
#[ignore = "requires CUDA with 11 GB free, and NVRTC"]
fn gpu_plain_steps_leave_each_row_in_its_own_place() -> Result<()> {
    const LENS: [usize; 4] = [40, 300, 2_100, 41];
    /// More than a session can keep waiting, so that it catches up on the way.
    const STEPS: usize = 30;
    const LONGEST: usize = 2_100 + ROOM;
    let fixture = Fixture::for_sessions(4)?;
    for format in FORMATS {
        fixture.with_kv(format, 4, LONGEST, 4 * LONGEST, |model| {
            attach(model, LONGEST, 3, format)?;
            let prompts: Vec<_> = (0..4).map(|i| tokens(160 + i as u64, LENS[i])).collect();
            let mut talks = Vec::new();
            for (i, prompt) in prompts.iter().enumerate() {
                let mut random = Random::new(i as u64);
                // The second one has no drafts, and no place.
                let mut session = model.session_for(LONGEST, i != 1)?;
                let first = model.prefill_and_draw(prompt, &mut session, &WARM, &mut random)?;
                talks.push((session, random, vec![first]));
            }
            let kept = |model: &Model<'_>, session: &Session| -> Result<Vec<u16>> {
                let mtp = model.mtp().expect("attached");
                mtp.kept_rows(model, session.drafter.as_ref().expect("drafts"))
            };
            // By session, the row that each step left.
            let mut left: Vec<Vec<Vec<u16>>> = vec![Vec::new(); 4];
            let (mut caught, mut swapped) = (0, 0);
            for i in 0..STEPS {
                let before: Vec<_> = (talks.iter())
                    .map(|(s, ..)| s.drafts().then(|| kept(model, s)).transpose())
                    .collect::<Result<_>>()?;
                let order: Vec<usize> = match i % 3 {
                    0 => vec![0, 1, 2, 3],
                    1 => vec![3, 2, 1, 0],
                    _ => vec![2, 0, 3, 1],
                };
                swapped += usize::from(order[0] != 0);
                let mut feeds: Vec<_> = Vec::new();
                let mut by = talks.iter_mut().map(Some).collect::<Vec<_>>();
                for &s in &order {
                    let (session, random, answer) = by[s].take().expect("once");
                    feeds.push(feed(session, random, answer, 0));
                }
                let drawn = model.step_drafting(&mut feeds);
                drop((feeds, by));
                assert!(model.last_round().plain);
                for (&s, drawn) in order.iter().zip(drawn) {
                    let drawn = drawn?;
                    assert!(drawn.fault.is_none(), "{:?}", drawn.fault);
                    talks[s].2.extend(drawn.tokens);
                }
                for (s, (session, ..)) in talks.iter().enumerate() {
                    let Some(before) = &before[s] else {
                        assert!(!session.drafts());
                        continue;
                    };
                    let after = kept(model, session)?;
                    let what = format!("{format} session {s} step {i}");
                    // What waited before is still there, but for what a catch-up read.
                    let (old, new) = after.split_at(after.len() - W);
                    assert!(before.ends_with(old), "{what}: the rows that waited");
                    caught += usize::from(old.len() < before.len());
                    left[s].push(new.to_vec());
                }
            }
            assert!(caught >= 3 && swapped > 0, "{caught} catch-ups");
            let answers: Vec<_> = talks.iter().map(|t| t.2.clone()).collect();
            for (session, ..) in talks {
                model.close(session);
            }
            for (s, prompt) in prompts.iter().enumerate() {
                if left[s].is_empty() {
                    continue;
                }
                // The same tokens, a window of one at a time, which keeps its hidden row.
                let mut twin = model.session_for(LONGEST, false)?;
                let mut random = Random::new(s as u64);
                model.prefill_and_draw(prompt, &mut twin, &WARM, &mut random)?;
                for (i, want) in left[s].iter().enumerate() {
                    let feed = Feed {
                        session: &mut twin,
                        tokens: &answers[s][i..=i],
                        sampling: &WARM,
                        random: &mut random,
                    };
                    assert_eq!(model.step_window(&mut [feed]).remove(0)?, [answers[s][i + 1]]);
                    let row = model.window_hidden()?.slice(..W);
                    let row = model.stream.clone_dtoh(&row)?;
                    assert!(row == *want, "{format} session {s}: the row of step {i}");
                }
                model.close(twin);
            }
            println!("OWN PLACES {format}: {STEPS} steps of 3 sessions with drafts and one without, {caught} catch-ups");
            free_pages(model, "after the steps");
            no_faults(model);
            Ok(())
        })?;
    }
    Ok(())
}

/// What the MTP layer cannot have in a round costs drafts only: the buffers of a step that keeps
/// its rows, a graph of such a step for a key that is new later, the buffers of a window. Every
/// answer is that of plain steps, the session beside it keeps its drafter where it can, and the
/// fault is counted once.
#[test]
#[ignore = "requires CUDA with 11 GB free, and NVRTC"]
fn gpu_a_round_that_cannot_have_its_buffers_costs_drafts_only() -> Result<()> {
    const LENS: [usize; 2] = [40, 300];
    const POS: usize = 300 + ROOM;
    const COUNT: usize = 24;
    let fixture = Fixture::new()?;
    for (poke, at) in [
        (KeptPoke::Make, 0),
        (KeptPoke::Record, 6),
        (KeptPoke::Window, 0),
    ] {
        // A model of its own, which has made nothing yet.
        fixture.with_kv(&FP8, 2, POS, 2 * POS, |model| {
            attach(model, POS, 2, &FP8)?;
            let prompts = LENS.map(|len| tokens(170 + len as u64, len));
            let mut wants = Vec::new();
            for prompt in &prompts {
                wants.push(plain(model, prompt, COUNT + 4)?);
            }
            let mut talks = Vec::new();
            for (i, prompt) in prompts.iter().enumerate() {
                let mut random = Random::new(3);
                let mut session = model.session(POS)?;
                let first = model.prefill_and_draw(prompt, &mut session, &WARM, &mut random)?;
                talks.push((session, random, vec![first]));
                assert_eq!(model.digest(&talks[i].0)?, wants[i].0);
            }
            let (mut faults, mut kept) = (Vec::new(), 0);
            for i in 0..COUNT {
                if i == at {
                    model.accel.as_mut().expect("resident").kept_poke = Some(poke);
                }
                // A window when it is that one that fails; plain steps else. Before the key that
                // is new, both sessions step: then the first alone.
                let depth = usize::from(poke == KeptPoke::Window) * 2;
                let alone = poke == KeptPoke::Record && i == at;
                let mut feeds = Vec::new();
                for (session, random, answer) in talks.iter_mut().take(2 - usize::from(alone)) {
                    feeds.push(feed(session, random, answer, depth));
                }
                let drawn = model.step_drafting(&mut feeds);
                drop(feeds);
                for (s, drawn) in drawn.into_iter().enumerate() {
                    let drawn = drawn?;
                    if let Some(fault) = drawn.fault {
                        faults.push((i, s, fault.to_string()));
                    }
                    talks[s].2.extend(drawn.tokens);
                }
                kept += usize::from(model.kept_bytes().graphs > 0);
            }
            println!(
                "BUFFERS {poke:?}: faults {faults:?}, {:?}",
                model.kept_bytes()
            );
            assert_eq!(
                faults.len(),
                1 + usize::from(poke != KeptPoke::Record),
                "{poke:?}"
            );
            assert!(faults.iter().all(|(i, ..)| *i == at), "{poke:?}");
            let stats = model.draft_stats().expect("attached");
            assert_eq!(
                stats.faults[Stage::Round as usize],
                faults.len() as u64,
                "{poke:?}"
            );
            for (s, (session, _, answer)) in talks.iter().enumerate() {
                let what = format!("{poke:?} session {s}");
                let (_, known, _) = &wants[s];
                assert!(!session.broken, "{what}");
                assert_eq!(answer[..], known[..answer.len()], "{what}");
                // The one that was not in the round with the new key keeps its drafter.
                let lost = poke != KeptPoke::Record || s == 0;
                assert_eq!(session.drafts(), !lost, "{what}");
            }
            if poke == KeptPoke::Record {
                assert!(kept > 0 && model.kept_bytes().graphs > 0);
            }
            for (s, (session, _, answer)) in talks.into_iter().enumerate() {
                let end = model.digest(&session)?;
                model.close(session);
                let (_, _, alone) = plain(model, &prompts[s], answer.len() - 1)?;
                assert_eq!(end, alone, "{poke:?} session {s} at its end");
            }
            free_pages(model, "after the rounds");
            Ok(())
        })?;
    }
    Ok(())
}

/// The row that one-token window of a twin of `prompt` leaves after `answer[..=at]`, which drew
/// `answer[at + 1]`: what a step that keeps its rows has to leave for the MTP layer.
fn row_of_a_twin(
    model: &mut Model<'_>,
    prompt: &[u32],
    seed: u64,
    answer: &[u32],
    at: usize,
    positions: usize,
) -> Result<Vec<u16>> {
    let mut twin = model.session_for(positions, false)?;
    let mut random = Random::new(seed);
    model.prefill_and_draw(prompt, &mut twin, &WARM, &mut random)?;
    let mut row = Vec::new();
    for i in 0..=at {
        let feed = Feed {
            session: &mut twin,
            tokens: &answer[i..=i],
            sampling: &WARM,
            random: &mut random,
        };
        assert_eq!(model.step_window(&mut [feed]).remove(0)?, [answer[i + 1]]);
        if i == at {
            row = model
                .stream
                .clone_dtoh(&model.window_hidden()?.slice(..W))?;
        }
    }
    model.close(twin);
    Ok(row)
}

/// More keys of steps that keep their rows than [`KEPT_GRAPHS`]: sessions at three regimes step in
/// nine sets that come round again, so every step lets the oldest graph go and records one that
/// went before; then the last set steps again from its graph. Each row goes where its session
/// waits, as a twin's window leaves it, and the counts say what was held, recorded and let go.
#[test]
#[ignore = "requires CUDA with 11 GB free, and NVRTC"]
fn gpu_kept_steps_over_their_cap_record_again_what_went() -> Result<()> {
    use super::super::KEPT_GRAPHS;
    const LENS: [usize; 4] = [40, 300, 2_100, 41];
    const STEPS: usize = 40;
    // Then the last key again: a graph recorded after others went, launched with new places.
    const REPLAYS: usize = 3;
    const LONGEST: usize = 2_100 + ROOM;
    // Nine keys of rows and regimes; the second session has no drafts, and no place.
    const SETS: [&[usize]; 9] = [
        &[0],
        &[2],
        &[0, 3],
        &[0, 1],
        &[1, 2],
        &[0, 2],
        &[0, 1, 3],
        &[0, 2, 3],
        &[0, 1, 2, 3],
    ];
    let fixture = Fixture::for_sessions(4)?;
    fixture.with_kv(&FP8, 4, LONGEST, 4 * LONGEST, |model| {
        attach(model, LONGEST, 3, &FP8)?;
        let prompts: Vec<_> = (0..4).map(|i| tokens(160 + i as u64, LENS[i])).collect();
        let mut talks = Vec::new();
        for (i, prompt) in prompts.iter().enumerate() {
            let mut random = Random::new(i as u64);
            let mut session = model.session_for(LONGEST, i != 1)?;
            let first = model.prefill_and_draw(prompt, &mut session, &WARM, &mut random)?;
            talks.push((session, random, vec![first]));
        }
        let kept = |model: &Model<'_>, session: &Session| -> Result<Vec<u16>> {
            let mtp = model.mtp().expect("attached");
            mtp.kept_rows(model, session.drafter.as_ref().expect("drafts"))
        };
        let g0 = model.graph_counts().kept;
        let mut left: Vec<Vec<Vec<u16>>> = vec![Vec::new(); 4];
        let mut cycled = g0;
        for i in 0..STEPS + REPLAYS {
            if i == STEPS {
                cycled = model.graph_counts().kept;
            }
            let at = i.min(STEPS - 1);
            let mut order = SETS[at % SETS.len()].to_vec();
            if (at / SETS.len()) % 2 == 1 {
                order.reverse();
            }
            let before: Vec<_> = (talks.iter())
                .map(|(s, ..)| s.drafts().then(|| kept(model, s)).transpose())
                .collect::<Result<_>>()?;
            let mut by = talks.iter_mut().map(Some).collect::<Vec<_>>();
            let mut feeds = Vec::new();
            for &s in &order {
                let (session, random, answer) = by[s].take().expect("once");
                feeds.push(feed(session, random, answer, 0));
            }
            let drawn = model.step_drafting(&mut feeds);
            drop((feeds, by));
            assert!(model.last_round().plain);
            for (&s, drawn) in order.iter().zip(drawn) {
                let drawn = drawn?;
                assert!(drawn.fault.is_none(), "{:?}", drawn.fault);
                talks[s].2.extend(drawn.tokens);
            }
            for (s, (session, ..)) in talks.iter().enumerate() {
                let Some(before) = &before[s] else { continue };
                let after = kept(model, session)?;
                if !order.contains(&s) {
                    assert!(after == *before, "session {s} step {i}: not in the step");
                    continue;
                }
                let (old, new) = after.split_at(after.len() - W);
                assert!(
                    before.ends_with(old),
                    "session {s} step {i}: the rows that waited"
                );
                left[s].push(new.to_vec());
            }
            let g = model.graph_counts().kept;
            assert!(g.held <= KEPT_GRAPHS, "{g:?}");
            assert_eq!(
                g.held as u64,
                g0.held as u64 + g.recorded - g0.recorded - (g.evicted - g0.evicted)
            );
        }
        let g = model.graph_counts().kept;
        let (recorded, went) = (cycled.recorded - g0.recorded, cycled.evicted - g0.evicted);
        println!(
            "KEPT over the cap: {recorded} recorded, {went} let go, {} held",
            g.held
        );
        // Every step after the first nine records a key that went before; the last key again
        // records nothing.
        assert_eq!(g.held, KEPT_GRAPHS);
        assert!(recorded >= STEPS as u64 - 1 && went >= recorded - KEPT_GRAPHS as u64);
        assert_eq!((g.recorded, g.evicted), (cycled.recorded, cycled.evicted));
        let answers: Vec<_> = talks.iter().map(|t| t.2.clone()).collect();
        for (session, ..) in talks {
            model.close(session);
        }
        for s in [0, 2, 3] {
            for (k, want) in left[s].iter().enumerate() {
                let row = row_of_a_twin(model, &prompts[s], s as u64, &answers[s], k, LONGEST)?;
                assert!(row == *want, "session {s}: the row of its step {k}");
            }
        }
        free_pages(model, "after the steps");
        no_faults(model);
        Ok(())
    })
}

/// A step that keeps its rows inside the read of a prompt, a prompt of one token: when its buffers
/// cannot be made, or its graph not recorded, the drafter of that prompt alone goes, the fault is
/// counted once as one of reading, and the steps after it, of another session that keeps its rows,
/// find no fault left behind. A longer prompt takes no such step, as one of 2,049 tokens showed:
/// `read_staged` uploads the next chunk while it reads one, so even a last chunk of one token is
/// read staged, not by `draw_followed`.
#[test]
#[ignore = "requires CUDA with 11 GB free, and NVRTC"]
fn gpu_a_kept_step_that_fails_in_a_read_costs_that_prompt_only() -> Result<()> {
    const COUNT: usize = 10;
    const POS: usize = 40 + ROOM;
    let fixture = Fixture::new()?;
    for (poke, len) in [(KeptPoke::Make, 1), (KeptPoke::Record, 1)] {
        // A model of its own, which has made nothing yet.
        fixture.with_kv(&FP8, 2, POS, 2 * POS, |model| {
            attach(model, POS, 2, &FP8)?;
            let what = format!("{poke:?} after {len} tokens");
            let prompts = [tokens(230, 40), tokens(231, len)];
            let mut wants = Vec::new();
            for prompt in &prompts {
                wants.push(plain(model, prompt, COUNT + 2)?);
            }
            let mut talks = Vec::new();
            for (i, prompt) in prompts.iter().enumerate() {
                let before = model.draft_stats().expect("attached").faults;
                if i == 1 {
                    model.accel.as_mut().expect("resident").kept_poke = Some(poke);
                }
                let mut random = Random::new(3);
                let mut session = model.session(POS)?;
                let first = model.prefill_and_draw(prompt, &mut session, &WARM, &mut random)?;
                assert_eq!(model.digest(&session)?, wants[i].0, "{what}");
                assert_eq!(first, wants[i].1[0], "{what}");
                // Nothing of the read waits for the next step.
                let left = &model.accel.as_ref().expect("resident").kept_fault;
                assert!(left.is_none(), "{what}: prompt {i} left {left:?}");
                let after = model.draft_stats().expect("attached").faults;
                let mut counted = before;
                counted[Stage::Read as usize] += u64::from(i == 1);
                assert_eq!(after, counted, "{what}: prompt {i}");
                assert_eq!(session.drafts(), i == 0, "{what}: prompt {i}");
                talks.push((session, random, vec![first]));
            }
            assert!(
                model.accel.as_ref().expect("resident").kept_poke.is_none(),
                "{what}"
            );
            for _ in 0..COUNT {
                let mut feeds: Vec<_> = (talks.iter_mut())
                    .map(|(session, random, answer)| feed(session, random, answer, 0))
                    .collect();
                let drawn = model.step_drafting(&mut feeds);
                drop(feeds);
                for (talk, drawn) in talks.iter_mut().zip(drawn) {
                    let drawn = drawn?;
                    assert!(drawn.fault.is_none(), "{what}: {:?}", drawn.fault);
                    talk.2.extend(drawn.tokens);
                }
            }
            let stats = model.draft_stats().expect("attached");
            assert_eq!(
                stats.faults.iter().sum::<u64>(),
                1,
                "{what}: {:?}",
                stats.last_fault
            );
            assert!(
                talks[0].0.drafts(),
                "{what}: the other one lost its drafter"
            );
            for (s, (session, _, answer)) in talks.into_iter().enumerate() {
                assert_eq!(answer[..], wants[s].1[..answer.len()], "{what} session {s}");
                model.close(session);
            }
            free_pages(model, "after the steps");
            Ok(())
        })?;
    }
    Ok(())
}

/// A feed that `step_rows` refuses in a step that keeps rows: the rows of the feeds after it go to
/// their own places, not to the place of the one refused.
#[test]
#[ignore = "requires CUDA with 11 GB free, and NVRTC"]
fn gpu_a_feed_refused_in_a_kept_step_moves_no_row() -> Result<()> {
    const POS: usize = 300 + ROOM;
    let fixture = Fixture::for_sessions(3)?;
    fixture.with_kv(&FP8, 3, POS, 3 * POS, |model| {
        attach(model, POS, 3, &FP8)?;
        let prompts: Vec<_> = (0..3)
            .map(|i| tokens(240 + i, 40 + 130 * i as usize))
            .collect();
        let mut talks = Vec::new();
        for (i, prompt) in prompts.iter().enumerate() {
            let mut random = Random::new(i as u64);
            let mut session = model.session(POS)?;
            let first = model.prefill_and_draw(prompt, &mut session, &WARM, &mut random)?;
            talks.push((session, random, vec![first]));
        }
        // As a round does: each follows its token and takes a place. The one between has a token
        // that the step refuses.
        let mut mtp = model.mtp.take().expect("attached");
        let mut places = Vec::new();
        for (session, _, answer) in talks.iter_mut() {
            let drafter = session.drafter.as_mut().expect("drafts");
            drafter.follow(answer[0]);
            places.push(mtp.place(model, drafter)?);
        }
        model.mtp = Some(mtp);
        assert!(places.iter().all(|&p| p != 0), "{places:?}");
        let fed = [talks[0].2[0], VOCAB as u32 + 1, talks[2].2[0]];
        let mut feeds: Vec<_> = (talks.iter_mut().zip(&fed))
            .map(|((session, random, _), token)| Feed {
                session,
                tokens: std::slice::from_ref(token),
                sampling: &WARM,
                random,
            })
            .collect();
        let drawn = model.step_kept(&mut feeds, &places);
        drop(feeds);
        assert!(model.take_kept_fault().is_none());
        let mut drawn = drawn.into_iter();
        for (s, drawn) in (0..3).zip(&mut drawn) {
            let drafter = talks[s].0.drafter.as_mut().expect("drafts");
            match drawn {
                Ok(tokens) if s != 1 => {
                    drafter.placed();
                    talks[s].2.extend(tokens);
                }
                Err(_) if s == 1 => drafter.fail(),
                drawn => panic!("session {s}: {drawn:?}"),
            }
        }
        let mut left = Vec::new();
        for s in [0, 2] {
            let drafter = talks[s].0.drafter.as_ref().expect("drafts");
            let rows = model.mtp().expect("attached").kept_rows(model, drafter)?;
            left.push((s, rows[rows.len() - W..].to_vec()));
        }
        let answers: Vec<_> = talks.iter().map(|t| t.2.clone()).collect();
        for (session, ..) in talks {
            model.close(session);
        }
        // The twins need the pages of those.
        for (s, row) in left {
            let want = row_of_a_twin(model, &prompts[s], s as u64, &answers[s], 0, POS)?;
            assert!(row == want, "session {s}: its row is not in its place");
        }
        Ok(())
    })
}

/// A restore of 10 blocks takes two calls: the part of the MTP layer fails in the second one. The
/// session goes on without drafts, its answer as plain steps give it, and the fault counts once.
#[test]
#[ignore = "requires CUDA with 11 GB free, and NVRTC"]
fn gpu_a_restore_that_fails_in_its_second_call_costs_drafts_only() -> Result<()> {
    const LEN: usize = 10 * BLOCK + 33;
    const POS: usize = LEN + ROOM;
    Fixture::new()?.with_kv(&FP8, 1, POS, POS, |model| {
        attach(model, POS, 1, &FP8)?;
        model.keep_prefixes(None)?;
        let prompt = tokens(180, LEN);
        let want = from_the_start(model, &prompt)?;
        through_the_store(model, &prompt, &want, 0, "to be restored")?;
        let opened = model.open_prompt(&prompt, None, POS)?;
        assert_eq!(opened.cached, 10 * BLOCK);
        let mut session = opened.session;
        let mut random = Random::new(3);
        let n = model.read(&prompt, &mut session, &WARM, &mut random)?;
        assert_eq!(n, Progress::Read(8 * BLOCK), "the first call");
        assert!(session.drafts());
        let slot = session.drafter.as_ref().expect("drafts").pages.slot();
        model.mtp.as_mut().expect("attached").poke = Some((Stage::Restore, slot));
        let rest = &prompt[8 * BLOCK..];
        let first = model.prefill_and_draw(rest, &mut session, &WARM, &mut random)?;
        assert!(!session.drafts(), "the second call failed");
        assert_eq!(model.digest(&session)?, want.seen.read);
        let mut answer = vec![first];
        while answer.len() < 12 {
            let feeds = &mut [feed(&mut session, &mut random, &answer, 3)];
            let drawn = model.step_drafting(feeds).remove(0)?;
            assert!(drawn.fault.is_none() && drawn.drafted == 0);
            answer.extend(drawn.tokens);
        }
        assert_eq!(answer, want.known[..12]);
        model.close(session);
        let stats = model.draft_stats().expect("attached");
        assert_eq!(stats.faults, [0, 0, 0, 1, 0], "{stats:?}");
        println!("RESTORE FAILED in its second call: {:?}", stats.last_fault);
        // What it kept is whole, and the next one drafts from it.
        through_the_store(model, &prompt, &want, 10 * BLOCK, "after a failure")?;
        free_pages(model, "after all");
        Ok(())
    })
}

/// A restore into slot 1 of both pools while another session with drafts holds slot 0 of both, and
/// into slot 1 of the model and slot 0 of the layer while one without drafts holds slot 0 of the
/// model; and a restore whose hit outlives a store cleared after the find.
#[test]
#[ignore = "requires CUDA with 10 GB free, and NVRTC"]
fn gpu_restores_into_other_slots_and_after_a_clear() -> Result<()> {
    const LEN: usize = 2 * BLOCK + 3;
    const POS: usize = LEN + ROOM;
    let fixture = Fixture::new()?;
    for format in FORMATS {
        fixture.with_kv(format, 2, POS, 2 * POS, |model| {
            attach(model, POS, 2, format)?;
            model.keep_prefixes(None)?;
            let prompt = tokens(200, LEN);
            let want = from_the_start(model, &prompt)?;
            through_the_store(model, &prompt, &want, 0, "save")?;
            for drafts in [true, false] {
                let p2 = tokens(201, 300);
                let mut other = model.session_for(300 + ROOM, drafts)?;
                model.prefill_and_draw(&p2, &mut other, &WARM, &mut Random::new(5))?;
                let opened = model.open_prompt(&prompt, None, prompt.len() + ROOM)?;
                assert_eq!(opened.cached, 2 * BLOCK);
                let slots = (
                    opened.session.pages.as_ref().map(|p| p.slot()),
                    opened.session.drafter.as_ref().map(|d| d.pages.slot()),
                );
                let want_slots = if drafts { (1, 1) } else { (1, 0) };
                assert_eq!(slots, (Some(want_slots.0), Some(want_slots.1)), "{format}");
                let seen = talk(model, opened.session, &prompt, &want.known)?;
                assert_eq!(seen, want.seen, "{format} other drafts {drafts}");
                model.close(other);
                println!("OTHER SLOTS {format}: {slots:?} alike");
            }
            let opened = model.open_prompt(&prompt, None, prompt.len() + ROOM)?;
            assert_eq!(opened.cached, 2 * BLOCK);
            model.settle_prefixes();
            model.reuse.as_mut().expect("on").store.clear();
            let seen = talk(model, opened.session, &prompt, &want.known)?;
            assert_eq!(seen, want.seen, "{format} after a clear");
            println!("AFTER A CLEAR {format}: alike");
            no_faults(model);
            Ok(())
        })?;
    }
    Ok(())
}

/// In BF16 the band dies at chunk 1 of 3, its order fails, and it hangs at chunk 1.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC"]
fn gpu_drafts_survive_a_front_that_fails_in_bf16() -> Result<()> {
    const LONGEST: usize = 3 * BLOCK + ROOM;
    let fixture = Fixture::new()?;
    fixture.with_kv(&BF16, 1, LONGEST, LONGEST, |model| {
        attach(model, LONGEST, 1, &BF16)?;
        let prompt = tokens(77, 2 * BLOCK + 9);
        let want = from_the_start(model, &prompt)?;
        for (poke, piped) in [(Poke::FailAt(1), 1), (Poke::OrderFailsAfter(0), 1)] {
            let mut front = fixture.front(&BF16, 10, LONGEST)?;
            front.poke(Some(poke));
            model.attach_front(front)?;
            through_the_front(model, &prompt, &want, piped, "bf16 fails")?;
            assert!(model.last_read().fell_back);
        }
        let (reached, _reached) = mpsc::channel();
        let (release, hold) = mpsc::channel();
        let mut front = fixture.front(&BF16, 10, LONGEST)?;
        front.set_timeout(Duration::from_secs(5));
        front.poke(Some(Poke::Reply {
            chunk: Some(1),
            reached,
            hold: Some(hold),
        }));
        model.attach_front(front)?;
        let mut session = model.session(prompt.len() + ROOM)?;
        let (mut rest, mut random) = (&prompt[..], Random::new(3));
        let first = loop {
            match model.read(rest, &mut session, &WARM, &mut random)? {
                Progress::Drawn(id) => break id,
                Progress::Read(n) => rest = &rest[n..],
            }
        };
        assert!(session.read_report().fell_back);
        assert_eq!(first, want.known[0]);
        assert_eq!(model.digest(&session)?, want.seen.read);
        assert_eq!(followed(model, &session)?, want.seen.followed, "bf16 hung");
        model.close(session);
        drop(release);
        println!("FRONT FAILS bf16: dies, order fails, hangs: alike");
        no_faults(model);
        drop(model.detach_front());
        Ok(())
    })
}

/// Prints what plain steps cost with the layer behind them, what the reading of the rows that wait
/// costs, and what the layer adds to a prompt through a front. Run it alone, with `--release
/// --nocapture`.
#[test]
#[ignore = "a measurement: requires CUDA with 13 GB free, and NVRTC"]
fn gpu_time_plain_steps_with_the_layer_behind() -> Result<()> {
    const STEPS: usize = 600;
    const LEN: usize = 2_100;
    const POSITIONS: usize = LEN + 5 * STEPS;
    let us = |time: Duration, n: usize| time.as_secs_f64() * 1e6 / n as f64;
    let fixture = Fixture::for_sessions(4)?;
    fixture.with_kv(&FP8, 4, POSITIONS, 4 * POSITIONS, |model| {
        attach(model, POSITIONS, 4, &FP8)?;
        // What a small copy costs the host alone, once the card has nothing to do: a step that is
        // kept has one for every session.
        let row = model.stream.alloc_zeros::<u16>(8192)?;
        let mut to = model.stream.alloc_zeros::<u16>(8192)?;
        let mut calls = Vec::new();
        for _ in 0..200 {
            model.synchronize()?;
            let started = Instant::now();
            model.stream.memcpy_dtod(&row, &mut to)?;
            calls.push(started.elapsed());
        }
        calls.sort_unstable();
        println!("COPY of a row: the call takes {:.1} us", us(calls[100], 1));
        for sessions in [1, 4] {
            let mut talks = Vec::new();
            for i in 0..sessions {
                let mut random = Random::new(i as u64);
                let mut session = model.session(POSITIONS)?;
                let prompt = tokens(140 + i as u64, LEN);
                let first = model.prefill_and_draw(&prompt, &mut session, &WARM, &mut random)?;
                talks.push((session, random, vec![first]));
            }
            // By turns, so that both meet the same card.
            let mut plain = Vec::new();
            let (mut kept, mut card, mut host) = (Vec::new(), Vec::new(), Vec::new());
            let (mut reading, mut readings, mut together) = (Duration::ZERO, 0, Duration::ZERO);
            for i in 0..2 * STEPS {
                let warm = i >= 100;
                if i % 2 == 0 {
                    // As `Model::step`, on sessions whose drafters are aside.
                    let mut aside: Vec<_> = talks.iter_mut().map(|t| t.0.drafter.take()).collect();
                    let mut feeds: Vec<_> = talks
                        .iter_mut()
                        .map(|(session, random, answer)| Feed {
                            session,
                            tokens: &answer[answer.len() - 1..],
                            sampling: &WARM,
                            random,
                        })
                        .collect();
                    let started = Instant::now();
                    let drawn = model.step(&mut feeds);
                    let took = started.elapsed();
                    drop(feeds);
                    if warm {
                        plain.push(took);
                    }
                    for ((talk, drawn), drafter) in talks.iter_mut().zip(drawn).zip(&mut aside) {
                        talk.2.extend(drawn?);
                        talk.0.drafter = drafter.take();
                        // It stands behind the session again, with rows of other positions: only
                        // the time counts here.
                        let d = talk.0.drafter.as_mut().expect("aside");
                        d.cache.past += 1;
                    }
                    continue;
                }
                let mut feeds: Vec<_> = talks
                    .iter_mut()
                    .map(|(session, random, answer)| feed(session, random, answer, 0))
                    .collect();
                let drawn = model.step_drafting(&mut feeds);
                drop(feeds);
                for (talk, drawn) in talks.iter_mut().zip(drawn) {
                    let drawn = drawn?;
                    assert!(drawn.fault.is_none(), "{:?}", drawn.fault);
                    talk.2.extend(drawn.tokens);
                }
                let report = model.last_round();
                assert!(report.plain && (!warm || !report.recorded));
                if warm {
                    kept.push(report.all - report.catch_up);
                    card.push(report.model);
                    host.push(report.all - report.catch_up - report.model);
                    together += report.catch_up;
                    if report.catch_up > Duration::from_micros(20) {
                        (reading, readings) = (reading + report.catch_up, readings + 1);
                    }
                }
            }
            let median = |times: &mut Vec<Duration>| {
                times.sort_unstable();
                us(times[times.len() / 2], 1)
            };
            let n = kept.len();
            let (plain, kept) = (median(&mut plain), median(&mut kept));
            let (card, host) = (median(&mut card), median(&mut host));
            let read = us(reading, readings.max(1));
            let more = kept - plain + us(together, n);
            println!(
                "PLAIN STEP fp8 {sessions} sessions: {plain:.1} us alone, {kept:.1} with its rows \
                 kept ({card:.1} of them the step, {host:.1} the round around it), {read:.1} us each time {sessions} x 13 rows are read ({readings} times), \
                 {more:.1} us a step in all, {:.2} %",
                100. * more / plain
            );
            for (session, ..) in talks {
                model.close(session);
            }
        }
        println!("KEPT STEPS hold {:?}, at most {KEPT_GRAPHS} graphs", model.kept_bytes());
        // What a graph takes through the driver, which counts in large units: so many of them at
        // once, with the rows kept and without. They are recorded, never launched.
        let _guard = model.workspace.enter();
        let mut accel = model.accel.take().expect("resident");
        let mut held = accel.held.take().expect("a step ran");
        let mut kept = accel.kept.take().expect("a kept step ran");
        let regime = model.attention.regime([LEN + 100; 4]);
        let mut took = [0; 2];
        for (keeping, took) in [true, false].into_iter().zip(&mut took) {
            let free = model.free_bytes()?;
            let mut graphs = Vec::new();
            for _ in 0..KEPT_GRAPHS {
                let kept = keeping.then_some(&mut kept);
                graphs.push(model.record_graph(&mut accel, &mut held, kept, 4, regime)?.0);
            }
            *took = free.saturating_sub(model.free_bytes()?);
            drop(graphs);
        }
        (accel.held, accel.kept) = (Some(held), Some(kept));
        model.accel = Some(accel);
        println!(
            "KEPT GRAPHS of 4 rows: {KEPT_GRAPHS} take {} bytes on the card, {} each; as many plain \
             ones {} bytes",
            took[0],
            took[0] / KEPT_GRAPHS,
            took[1]
        );
        Ok(())
    })?;
    drop(fixture);
    // The speed of reading, with and without. Both cards are one here.
    const CHUNKS: usize = 6;
    let len = CHUNKS * BLOCK;
    let fixture = Fixture::new()?;
    fixture.with_kv(&FP8, 1, len, len, |model| {
        attach(model, len, 1, &FP8)?;
        let prompt = tokens(150, len);
        for piped in [false, true] {
            if piped {
                model.attach_front(fixture.front(&FP8, 10, len)?)?;
            }
            let mut times = [const { Vec::new() }; 2];
            for i in 0..18 {
                let with = i % 2;
                let mut session = model.session_for(len, with == 1)?;
                model.synchronize()?;
                let started = Instant::now();
                model.prefill_and_draw(&prompt, &mut session, &WARM, &mut Random::new(1))?;
                model.synchronize()?;
                if i > 1 {
                    times[with].push(started.elapsed());
                }
                assert_eq!(model.last_read().piped, if piped { CHUNKS } else { 0 });
                model.close(session);
            }
            let [without, with] = times.each_mut().map(|times| {
                times.sort_unstable();
                us(times[times.len() / 2], 1) / 1e3
            });
            println!(
                "PROMPT fp8 of {len}, front {piped}: {without:.2} ms alone, {with:.2} with the \
                 layer, {:.2} % more",
                100. * (with - without) / without
            );
        }
        drop(model.detach_front());
        Ok(())
    })
}

/// A job of the engine that writes its tokens down.
pub(super) fn logged_job(
    prompt: &[u32],
    max_tokens: usize,
    log: &Rc<RefCell<Vec<u32>>>,
) -> crate::engine::Job<'static> {
    let to = log.clone();
    crate::engine::Job {
        prompt: prompt.to_vec(),
        shared: None,
        max_tokens,
        end: Vec::new(),
        sampling: WARM,
        seed: 5,
        on_token: Box::new(move |slice| {
            to.borrow_mut().extend(slice);
            Ok(crate::engine::Taken {
                used: slice.len(),
                finish: None,
            })
        }),
    }
}

/// One session decodes through the engine while the long prompt of another is read, on this card
/// alone (no second card): the decode rate of the one, the read rate of the other beside it and
/// alone, the depths of the rounds in between, and those of the rounds after the read. Drafts are
/// recalled from the same answer given before, so they are right as those of a real layer on easy
/// text. Run it alone, with `--release --nocapture`.
#[test]
#[ignore = "a measurement: requires CUDA with 13 GB free, and NVRTC. Takes minutes"]
fn gpu_a_session_decodes_while_another_prompt_is_read() -> Result<()> {
    use crate::engine::Engine;
    const LONG: usize = 16 * PREFILL_CHUNK;
    const SHORT: usize = 300;
    const ANSWER: usize = 3_000;
    const FIRST: usize = 200;
    const AFTER: usize = 400;
    const POSITIONS: usize = LONG + 64;
    const TIMES: usize = 3;
    let ms = |time: Duration| time.as_secs_f64() * 1e3;
    let fixture = Fixture::for_sessions(2)?;
    fixture.with_kv(&FP8, 2, POSITIONS, 2 * POSITIONS, |model| {
        attach(model, POSITIONS, 2, &FP8)?;
        model.recall_drafts(true);
        let (short, long) = (tokens(320, SHORT), tokens(321, LONG));
        // The answer once, for the drafts to recall.
        let mut engine = Engine::new(&mut *model, 2);
        engine.submit(logged_job(&short, ANSWER, &Rc::default())).expect("room");
        while !engine.idle() {
            engine.step();
        }
        // The long prompt alone.
        let mut alone = Vec::new();
        for _ in 0..TIMES {
            engine.runner().synchronize()?;
            let started = Instant::now();
            let log = Rc::default();
            engine.submit(logged_job(&long, 1, &log)).expect("room");
            while !engine.idle() {
                engine.step();
            }
            alone.push(started.elapsed());
        }
        alone.sort_unstable();
        let alone = alone[TIMES / 2];
        println!(
            "READ ALONE of {LONG}: {:.1} ms, {:.0} tok/s",
            ms(alone),
            LONG as f64 / alone.as_secs_f64()
        );
        let depths = |before: &DraftStats, after: &DraftStats| -> [u64; MTP_DEPTH + 1] {
            std::array::from_fn(|d| after.depths[d] - before.depths[d])
        };
        // The share that the rounds may hold the read up by: the default, then any.
        let shares = [crate::governor::READ_SHARE, 1.];
        for time in 0..TIMES * shares.len() {
            let share = shares[time / TIMES];
            engine.runner_mut().set_read_share(share);
            let (a, b) = (Rc::<RefCell<Vec<u32>>>::default(), Rc::default());
            let id = engine.submit(logged_job(&short, ANSWER, &a)).expect("room");
            while a.borrow().len() < FIRST {
                engine.step();
            }
            let start = engine.runner().draft_stats().expect("attached");
            let (from, started) = (a.borrow().len(), Instant::now());
            engine.submit(logged_job(&long, 1, &b)).expect("room");
            let mut steps = 0;
            while b.borrow().is_empty() {
                engine.step();
                steps += 1;
                assert!(a.borrow().len() < ANSWER, "the answer ended before the read");
                if time % TIMES == 0 && (steps <= 6 || steps % 4 == 0) {
                    let model = engine.runner();
                    let r = model.last_round();
                    let (scales, drafting, saved) = model.mtp().expect("on").governor.learned();
                    println!(
                        "BESIDE A READ step {steps}: rows {}, plain {}, recorded {}, catch-up {:.2} \
                         ms, drafts {:.2} ms, model {:.2} ms, all {:.2} ms; pace, drafts, plain \
                         {scales:.2?}, {drafting} rounds to a plain step, {saved:.2} ms saved",
                        r.rows,
                        r.plain,
                        r.recorded,
                        ms(r.catch_up),
                        ms(r.draft),
                        ms(r.model),
                        ms(r.all),
                    );
                }
            }
            let read = started.elapsed();
            let during = engine.runner().draft_stats().expect("attached");
            let drawn = a.borrow().len() - from;
            let (from, after) = (a.borrow().len(), Instant::now());
            while a.borrow().len() < from + AFTER {
                engine.step();
            }
            let after = after.elapsed();
            let end = engine.runner().draft_stats().expect("attached");
            assert!(engine.cancel(id) && engine.idle());
            println!(
                "BESIDE A READ {time}, share {share}: the read {:.1} ms, {:.0} tok/s ({:+.1} % to \
                 alone), {steps} steps, {} rounds counted beside it that waited {:.1} ms for it; \
                 the other drew {drawn} tokens in it, {:.1} tok/s, depths {:?}; then {AFTER} tokens \
                 in {:.1} ms, {:.1} tok/s, depths {:?}; held {} all {} looks {}",
                ms(read),
                LONG as f64 / read.as_secs_f64(),
                100. * (read.as_secs_f64() / alone.as_secs_f64() - 1.),
                during.reading - start.reading,
                ms(during.read_wait - start.read_wait),
                drawn as f64 / read.as_secs_f64(),
                depths(&start, &during),
                ms(after),
                (a.borrow().len() - from) as f64 / after.as_secs_f64(),
                depths(&during, &end),
                end.held - start.held,
                end.held_all - start.held_all,
                end.looks - start.looks,
            );
        }
        drop(engine);
        no_faults(model);
        Ok(())
    })
}

/// A session drafts while the prompt of another is read chunk by chunk through the engine, and both
/// answers are those of plain steps. The rounds beside the read count as such, and some of those
/// that recorded nothing drafted.
#[test]
#[ignore = "requires CUDA with 11 GB free, and NVRTC"]
fn gpu_a_session_drafts_beside_a_read_and_answers_as_plain_steps() -> Result<()> {
    const LONG: usize = 6 * PREFILL_CHUNK + 300;
    const POSITIONS: usize = LONG + 64;
    let fixture = Fixture::new()?;
    fixture.with_kv(&FP8, 2, POSITIONS, 2 * POSITIONS, |model| {
        attach(model, POSITIONS, 2, &FP8)?;
        model.recall_drafts(true);
        // The rounds may hold the read up as long as drafts pay: this is about the answers.
        model.set_read_share(1.);
        let (short, long) = (tokens(330, 200), tokens(331, LONG));
        let jobs = |no_drafts: bool| {
            vec![
                (short.clone(), 120, Vec::new(), no_drafts),
                (long.clone(), 20, Vec::new(), no_drafts),
            ]
        };
        // Plain steps, whose answers the drafts recall.
        let want = through_the_engine(model, 2, &jobs(true));
        let before = model.draft_stats().expect("attached");
        let got = through_the_engine(model, 2, &jobs(false));
        let after = model.draft_stats().expect("attached");
        assert_eq!(got, want);
        no_faults(model);
        let drafted = |stats: &DraftStats| -> u64 {
            let mixes = stats.read_mixes.iter();
            mixes.filter(|(mix, _)| mix[1] > 0).map(|(_, t)| t.rounds).sum()
        };
        let (reading, drafted) = (after.reading - before.reading, drafted(&after) - drafted(&before));
        println!(
            "DRAFTS BESIDE A READ: {reading} rounds beside it, which waited {:.1} ms for it, {drafted} \
             of them drafted and recorded nothing; right drafts {}",
            (after.read_wait - before.read_wait).as_secs_f64() * 1e3,
            after.accepted - before.accepted
        );
        assert!(reading >= 6 && drafted > 0, "{reading} {drafted}");
        Ok(())
    })
}

/// The read share that was set before the layer is attached holds for its governor, and setting the
/// depth again keeps it.
#[test]
#[ignore = "requires CUDA with 9 GB free, and NVRTC"]
fn gpu_a_read_share_set_before_the_layer_holds_for_it() -> Result<()> {
    let fixture = Fixture::new()?;
    fixture.with_kv(&FP8, 1, 1024, 1024, |model| {
        model.set_read_share(0.25);
        attach(model, 1024, 1, &FP8)?;
        let share = |model: &Model<'_>| model.mtp().expect("attached").governor().read_share();
        assert_eq!(share(model), 0.25);
        model.set_draft_depth(1);
        assert_eq!(share(model), 0.25);
        model.set_read_share(0.5);
        assert_eq!(share(model), 0.5);
        Ok(())
    })
}

/// What one call of [`Model::read`] left to the rounds after it, beside what the fronts waited in
/// it for chunks after the first of a prompt and for first chunks, and whether the read fell back
/// to one card in it.
#[derive(Debug)]
struct ReadWait {
    left: Duration,
    later: Duration,
    first: Duration,
    fell: bool,
}

/// Reads `prompt` in `session` one call at a time, and says what each call waited.
fn waits_of_a_read(
    model: &mut Model<'_>,
    prompt: &[u32],
    mut session: Session,
) -> Result<Vec<ReadWait>> {
    let (mut rest, mut random, mut calls) = (prompt, Random::new(1), Vec::new());
    let waited = |model: &Model<'_>| {
        let c = model.front_totals().unwrap_or_default();
        (c.wait - c.wait_first, c.wait_first)
    };
    loop {
        let (before, fell) = (waited(model), session.read_report().fell_back);
        let progress = model.read(rest, &mut session, &WARM, &mut random)?;
        let after = waited(model);
        calls.push(ReadWait {
            left: model.band_wait,
            later: after.0 - before.0,
            first: after.1 - before.1,
            fell: session.read_report().fell_back && !fell,
        });
        match progress {
            Progress::Drawn(_) => break,
            Progress::Read(n) => rest = &rest[n..],
        }
    }
    model.close(session);
    Ok(calls)
}

/// The rounds after a read through the front take for free what it waited for the chunk, and
/// nothing else: not the wait for the first chunk of a prompt, which no round ran beside, also when
/// the band is seeded slowly from the kept prefixes first, and not a wait that ended in a fault.
#[test]
#[ignore = "requires CUDA with 11 GB free, and NVRTC"]
fn gpu_the_rounds_take_only_the_waits_for_later_chunks() -> Result<()> {
    const LONGEST: usize = 4 * BLOCK + ROOM;
    const SLOW: Duration = Duration::from_millis(300);
    let fixture = Fixture::new()?;
    fixture.with_kv(&FP8, 1, LONGEST, LONGEST, |model| {
        model.keep_prefixes(None)?;
        let each = |calls: &[ReadWait], what: &str| {
            println!("BAND WAIT {what}: {calls:?}");
            for call in calls {
                let left = if call.fell {
                    Duration::ZERO
                } else {
                    call.later
                };
                assert_eq!(call.left, left, "{what}: {calls:?}");
            }
        };
        // From the start, 3 chunks.
        model.attach_front(fixture.front(&FP8, 10, LONGEST)?)?;
        let prompt = tokens(70, 2 * BLOCK + 9);
        let session = model.session(LONGEST)?;
        let calls = waits_of_a_read(model, &prompt, session)?;
        each(&calls, "from the start");
        assert_eq!(model.last_read().piped, 3);
        assert!(calls.iter().filter(|c| c.left > Duration::ZERO).count() >= 2);
        assert!(
            calls
                .iter()
                .any(|c| c.first > Duration::ZERO && c.left == Duration::ZERO)
        );
        // A block restored, the band seeded slowly, then 3 chunks: a shorter rest is not seeded
        // for (`SEED_MIN_CHUNKS`).
        drop(model.reuse.take());
        model.keep_prefixes(None)?;
        let prompt = tokens(72, 3 * BLOCK + 9);
        let other = cat(&[&prompt[..BLOCK], &[prompt[BLOCK] ^ 1]]);
        let opened = model.open_prompt(&other, None, other.len() + ROOM)?;
        let mut session = opened.session;
        model.prefill_and_draw(&other, &mut session, &WARM, &mut Random::new(1))?;
        model.close(session);
        model
            .front_mut()
            .expect("attached")
            .poke(Some(Poke::SlowSeed(SLOW)));
        let opened = model.open_prompt(&prompt, None, LONGEST)?;
        assert_eq!(opened.cached, BLOCK);
        let calls = waits_of_a_read(model, &prompt, opened.session)?;
        each(&calls, "seeded");
        assert_eq!(
            (model.last_read().piped, model.last_read().seeded),
            (3, BLOCK)
        );
        assert!(calls.iter().any(|c| c.first >= SLOW), "{calls:?}");
        assert!(calls.iter().any(|c| c.left > Duration::ZERO), "{calls:?}");
        // The band dies at chunk 1.
        drop(model.detach_front());
        let mut front = fixture.front(&FP8, 10, LONGEST)?;
        front.poke(Some(Poke::FailAt(1)));
        model.attach_front(front)?;
        let prompt = tokens(71, 2 * BLOCK + 9);
        let session = model.session(LONGEST)?;
        let calls = waits_of_a_read(model, &prompt, session)?;
        each(&calls, "fails");
        let fell: Vec<_> = calls.iter().filter(|c| c.fell).collect();
        assert_eq!(fell.len(), 1, "{calls:?}");
        assert!(fell[0].later > Duration::ZERO, "{calls:?}");
        drop(model.detach_front());
        Ok(())
    })
}

/// Sessions draft beside the read of a prompt at the share of the read that is set by default, on
/// this card alone, through a front on it, and through a front that is slow to read every chunk, so
/// that the main card waits for it and the rounds have that time as well: every answer is that of
/// plain steps, through the engine, and some rounds beside the read drafted and recorded nothing.
/// Says how deep they drafted there.
#[test]
#[ignore = "requires CUDA with 13 GB free, and NVRTC"]
fn gpu_sessions_draft_beside_a_read_at_the_default_share() -> Result<()> {
    const LONG: usize = 12 * PREFILL_CHUNK + 300;
    const POSITIONS: usize = LONG + 64;
    const SLOW: Duration = Duration::from_secs(1);
    let fixture = Fixture::for_sessions(3)?;
    fixture.with_kv(&FP8, 3, POSITIONS, 3 * POSITIONS, |model| {
        attach(model, POSITIONS, 3, &FP8)?;
        model.recall_drafts(true);
        let share = model.mtp().expect("attached").governor().read_share();
        assert_eq!(share, crate::governor::READ_SHARE);
        let prompts = [tokens(340, 200), tokens(341, 300), tokens(342, LONG)];
        let jobs = |no_drafts: bool| {
            let most = [240, 240, 20];
            (prompts.iter().zip(most))
                .map(|(prompt, most)| (prompt.clone(), most, Vec::new(), no_drafts))
                .collect::<Vec<_>>()
        };
        // No front, a front, and a front that waits so long before it reads each chunk.
        for slow in [None, Some(Duration::ZERO), Some(SLOW)] {
            let front = slow.is_some();
            if front && model.front().is_none() {
                model.attach_front(fixture.front(&FP8, 10, POSITIONS)?)?;
            }
            // Plain steps, whose answers the drafts recall.
            let want = through_the_engine(model, 3, &jobs(true));
            if let Some(slow) = slow.filter(|slow| !slow.is_zero()) {
                // For the next prompt that opens on the band: the long one, the others are short.
                let poke = Some(Poke::SlowChunk(slow));
                model.front_mut().expect("attached").poke(poke);
            }
            let (before, waits) = (
                model.draft_stats().expect("attached"),
                model.front_counters(),
            );
            let got = through_the_engine(model, 3, &jobs(false));
            let after = model.draft_stats().expect("attached");
            assert_eq!(got, want, "front {slow:?}");
            no_faults(model);
            // Rounds beside the read that drafted and recorded nothing, and the deepest of them.
            let drafted = (after.read_mixes.iter()).filter_map(|(mix, times)| {
                let was = before.read_mixes.get(mix).map_or(0, |t| t.rounds);
                (mix[1] > 0 && times.rounds > was).then_some((mix[2], times.rounds - was))
            });
            let drafted: Vec<(usize, u64)> = drafted.collect();
            let rounds: u64 = drafted.iter().map(|&(_, rounds)| rounds).sum();
            let deepest = drafted.iter().map(|&(depth, _)| depth).max().unwrap_or(0);
            let waited = match (waits, model.front_counters()) {
                (Some(a), Some(b)) => (b.wait - b.wait_first) - (a.wait - a.wait_first),
                _ => Duration::ZERO,
            };
            println!(
                "DEFAULT SHARE BESIDE A READ, front {slow:?}: {} rounds beside it, {rounds} of \
                 them drafted and recorded nothing, at depth {deepest} at most ({drafted:?} by \
                 depth); {waited:?} waited for the front after the first chunks; right drafts {}",
                after.reading - before.reading,
                after.accepted - before.accepted
            );
            assert!(rounds > 0 && deepest > 0, "front {slow:?}: {drafted:?}");
            if slow == Some(SLOW) {
                assert!(waited >= SLOW, "{waited:?}");
            }
        }
        drop(model.detach_front());
        Ok(())
    })
}

/// Images, kept prefixes, a seeded strip and the MTP layer together, against one card without any
/// of them but the layer.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC. Takes minutes"]
fn gpu_restored_images_through_the_strip_with_the_layer() -> Result<()> {
    use super::images::picture;
    const LEN: usize = 5 * BLOCK + 3;
    const LONGEST: usize = LEN + ROOM;
    let fixture = Fixture::new()?;
    fixture.with_kv(&FP8, 1, LONGEST, LONGEST, |model| {
        attach(model, LONGEST, 1, &FP8)?;
        model.attach_front(fixture.front(&FP8, 10, LONGEST)?)?;
        let mut prompt = tokens(71, LEN);
        // One inside what is restored, one across its end at 4,096, one later across 6,144.
        let images = vec![
            picture(model, &mut prompt, 1000, (10, 12), 1)?,
            picture(model, &mut prompt, 3900, (16, 22), 2)?,
            picture(model, &mut prompt, 6100, (8, 10), 3)?,
        ];
        let open = |model: &mut Model<'_>, drafts: bool| -> Result<Session> {
            let mut session = model.session_for(LONGEST, drafts)?;
            session.set_pipe(false);
            session.set_images(images.clone())?;
            Ok(session)
        };
        let mut random = Random::new(3);
        let mut session = open(model, false)?;
        let first = model.prefill_and_draw(&prompt, &mut session, &WARM, &mut random)?;
        let read = model.digest(&session)?;
        let mut known = vec![first];
        for at in 0..STEPS {
            let feed = Feed {
                session: &mut session,
                tokens: &known[at..=at],
                sampling: &WARM,
                random: &mut random,
            };
            known.extend(model.step(&mut [feed]).remove(0)?);
        }
        model.close(session);
        let session = open(model, true)?;
        let alone = talk(model, session, &prompt, &known)?;
        assert_eq!(alone.read, read);
        model.keep_prefixes(None)?;
        // The start alone is kept.
        let start = prompt[..2 * BLOCK + 200].to_vec();
        let opened =
            model.open_prompt_images(&start, None, start.len(), true, images[..2].to_vec());
        // The second image ends at 4,252, inside the start.
        let mut session = opened?.session;
        model.prefill_and_draw(&start, &mut session, &WARM, &mut Random::new(1))?;
        model.close(session);
        model.settle_prefixes();
        for (cached, piped) in [(2 * BLOCK, 4), (5 * BLOCK, 0)] {
            let opened = model.open_prompt_images(&prompt, None, LONGEST, true, images.clone())?;
            assert_eq!(opened.cached, cached);
            let seen = talk(model, opened.session, &prompt, &known)?;
            assert_eq!(model.last_read().piped, piped);
            assert_eq!(seen, alone, "cached {cached}");
            println!("RESTORED cached={cached} piped={piped} alike");
            model.settle_prefixes();
        }
        no_faults(model);
        drop(model.detach_front());
        Ok(())
    })
}
