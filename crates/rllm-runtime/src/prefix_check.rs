//! The checks of `rllm-prefix`, for any model: a prompt whose start comes back from host memory
//! gives the same state and the same tokens, bit for bit, as one read from the start, sooner, and
//! without holding up the others.
//!
//! Wrong bits, a wrong number of cached tokens, or anything that fails end the run at once. A limit
//! of time or memory that is missed is written down, and the run goes on.
use crate::{
    Result, RuntimeError,
    engine::{Engine, Event, Job, Opened, Runner, Taken},
    model::{Feed, Model, PREFILL_CHUNK, Progress, Session},
    prefix::BLOCK,
};
use rllm_text::sampler::{Random, Sampling};
use serde_json::json;
use std::{cell::RefCell, rc::Rc, time::Instant};

/// Tokens drawn after a prompt. The last one is never fed back.
pub const TOKENS: usize = 64;
/// A prompt of a session that decodes while another one restores, and how long it goes on.
pub const CHAT: usize = 3000;
pub const CHAT_TOKENS: usize = 600;
/// Lengths around the ends of blocks: two of them leave one token to read after a restore.
const SMALL: [usize; 3] = [2049, 4096, 4097];
const ROUNDS: usize = 3;
/// Times that a prompt is read for the lookups in the table of the PLE.
const PLE_ROUNDS: usize = 7;
/// 12288 in BF16, twice.
const LARGE: u32 = 0x4640_4640;
/// Reading a prompt may take this much longer while it is saved.
const SLOWER: f64 = 0.02;
/// Milliseconds between two tokens of a session while another one restores.
const GAP_MS: f64 = 200.;
/// What a full store may take beyond its cap in MiB: the allocator keeps some of what was freed.
const SLACK_MIB: u64 = 1536;
/// A prompt may take this much longer beside a full store, in parts and in seconds on top. The
/// seconds keep the noise of a short prompt out.
const PLE_SLOWER: f64 = 0.1;
const PLE_SECONDS: f64 = 0.05;

/// What to run on which lengths.
pub struct Plan {
    pub sizes: [usize; 2],
    /// Bytes of the store that is filled up. Prompts of the second size must fit more than once.
    pub cap: usize,
    /// Bytes of the store of the many short requests, and their number.
    pub small_cap: usize,
    pub requests: usize,
}

/// The limits that were missed.
#[derive(Default)]
struct Missed(Vec<String>);

impl Missed {
    fn unless(&mut self, met: bool, what: String) {
        if !met {
            println!("MISSED {what}");
            self.0.push(what);
        }
    }
}

fn failed(what: String) -> RuntimeError {
    RuntimeError::Verification(what)
}

fn median(mut x: Vec<f64>) -> f64 {
    x.sort_by(f64::total_cmp);
    x[x.len() / 2]
}

/// The state after the prompt, the tokens drawn, and the state after them.
#[derive(Debug, Clone, PartialEq)]
struct Answer {
    read: String,
    tokens: Vec<u32>,
    decoded: String,
}

/// Reads and continues a prompt. Gives the seconds to the first token, after the opening.
fn answer(
    model: &mut Model<'_>,
    mut session: Session,
    prompt: &[u32],
    count: usize,
) -> Result<(f64, Answer)> {
    let (sampling, mut random) = (Sampling::default(), Random::new(0));
    let started = Instant::now();
    let first = model.prefill_and_draw(prompt, &mut session, &sampling, &mut random)?;
    let seconds = started.elapsed().as_secs_f64();
    let read = model.digest(&session)?;
    let mut tokens = vec![first];
    while tokens.len() < count {
        let feed = Feed {
            session: &mut session,
            tokens: &tokens[tokens.len() - 1..],
            sampling: &sampling,
            random: &mut random,
        };
        let drawn = model.step(&mut [feed]).remove(0)?;
        tokens.extend(drawn);
    }
    let decoded = model.digest(&session)?;
    model.close(session);
    let answer = Answer {
        read,
        tokens,
        decoded,
    };
    Ok((seconds, answer))
}

/// From the start and without saving, like a model that keeps no prefixes.
fn plain(model: &mut Model<'_>, prompt: &[u32], count: usize) -> Result<(f64, Answer)> {
    let session = model.session(prompt.len() + count)?;
    answer(model, session, prompt, count)
}

/// As the service does it, which must find `cached` tokens.
fn kept(
    model: &mut Model<'_>,
    prompt: &[u32],
    shared: Option<usize>,
    cached: usize,
) -> Result<(f64, Answer)> {
    let started = Instant::now();
    let opened = model.open_prompt(prompt, shared, prompt.len() + TOKENS)?;
    let open = started.elapsed().as_secs_f64();
    if opened.cached != cached {
        let what = format!("{} tokens were cached, not {cached}", opened.cached);
        return Err(failed(what));
    }
    let (seconds, answer) = answer(model, opened.session, prompt, TOKENS)?;
    println!(
        "OPEN tokens={} cached={cached} ms={:.2}",
        prompt.len(),
        open * 1e3
    );
    Ok((open + seconds, answer))
}

fn same(what: &str, got: &Answer, want: &Answer) -> Result<()> {
    let equal = [
        got.read == want.read,
        got.tokens[0] == want.tokens[0],
        got.tokens == want.tokens,
        got.decoded == want.decoded,
    ];
    println!("SAME {what} read,first,tokens,decoded={equal:?}");
    if equal.contains(&false) {
        return Err(failed(format!("{what} differs")));
    }
    Ok(())
}

fn no_page_left(model: &Model<'_>, after: &str) -> Result<()> {
    let [mapped, reserved, ..] = model.kv_pages();
    if mapped != 0 || reserved != 0 {
        return Err(failed(format!("{after} left pages behind")));
    }
    Ok(())
}

/// Memory of this process in MiB: its own, the mapped files, and the most of both together.
/// Gives the first, or None where the system does not tell.
fn memory(at: &str) -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let mib = |key: &str| {
        let line = status.lines().find_map(|l| l.strip_prefix(key));
        let kib = line.and_then(|l| l.split_whitespace().next()?.parse::<u64>().ok());
        kib.map(|kib| kib / 1024)
    };
    println!(
        "MEMORY {}",
        json!({"at": at, "anon_mib": mib("RssAnon:"), "file_mib": mib("RssFile:"),
               "peak_mib": mib("VmHWM:")})
    );
    mib("RssAnon:")
}

/// Pages that this process had to wait for a disk for.
fn major_faults() -> Option<u64> {
    let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
    // After the name, which may contain anything: the state is the third field, this the twelfth.
    stat.rsplit_once(')')?
        .1
        .split_whitespace()
        .nth(9)?
        .parse()
        .ok()
}

/// Bits around the ends of blocks.
fn small_sizes(model: &mut Model<'_>, text: &[u32]) -> Result<()> {
    for size in SMALL {
        let prompt = &text[..size];
        let last = (size - 1) / BLOCK * BLOCK;
        model.poison_kv(Some(0));
        let (_, want) = plain(model, prompt, TOKENS)?;
        model.keep_prefixes(None)?;
        model.poison_kv(Some(LARGE));
        let (_, got) = kept(model, prompt, None, 0)?;
        same(&format!("{size} read while saved"), &got, &want)?;
        model.poison_kv(Some(u32::MAX));
        let (_, got) = kept(model, prompt, None, last)?;
        same(&format!("{size} restored"), &got, &want)?;
    }
    no_page_left(model, "a short prompt")
}

/// Bits and times of one size. Gives the answer.
fn one_size(
    model: &mut Model<'_>,
    text: &[u32],
    size: usize,
    missed: &mut Missed,
) -> Result<Answer> {
    let prompt = &text[..size];
    let last = (size - 1) / BLOCK * BLOCK;
    let half = size / 2 / BLOCK * BLOCK;
    model.poison_kv(Some(0));
    let (_, want) = plain(model, prompt, TOKENS)?;
    println!("STATE {} {size}.read", want.read);
    println!("STATE {} {size}.decoded", want.decoded);
    println!("TOKENS {size} {:?}", want.tokens);
    let (mut off, mut on, mut restored) = (Vec::new(), Vec::new(), Vec::new());
    for round in 0..ROUNDS {
        model.poison_kv(Some(LARGE));
        let (seconds, got) = plain(model, prompt, TOKENS)?;
        same(&format!("{size} read again"), &got, &want)?;
        off.push(seconds);
        model.keep_prefixes(None)?;
        let (seconds, got) = kept(model, prompt, Some(half), 0)?;
        same(&format!("{size} read while saved"), &got, &want)?;
        on.push(seconds);
        model.poison_kv(Some([0, LARGE, u32::MAX][round % 3]));
        let (seconds, got) = kept(model, prompt, None, last)?;
        same(&format!("{size} restored"), &got, &want)?;
        restored.push(seconds);
    }
    // From the snapshot in the middle.
    let part = &text[..half + BLOCK + 701];
    let (seconds, got) = kept(model, part, None, half)?;
    let (alone, all) = plain(model, part, TOKENS)?;
    same(&format!("{size} restored to {half}"), &got, &all)?;
    no_page_left(model, "a prompt")?;
    let slower = median(on.clone()) / median(off.clone()) - 1.;
    println!(
        "TIME {}",
        json!({"tokens": size, "off_s": off, "on_s": on, "slower_percent": 100. * slower,
               "cached": last, "restored_s": restored,
               "half": {"tokens": part.len(), "cached": half, "alone_s": alone, "restored_s": seconds}})
    );
    missed.unless(
        median(restored) < median(off),
        format!("{size} tokens: restoring takes longer than reading"),
    );
    missed.unless(
        slower <= SLOWER,
        format!(
            "{size} tokens: saving makes reading {:.1} % slower",
            100. * slower
        ),
    );
    Ok(want)
}

/// One step, of which no request may fail.
fn step<R: Runner>(engine: &mut Engine<'_, R>) -> Result<Vec<Event>> {
    let mut events = Vec::new();
    for event in engine.step() {
        match event {
            Event::Failed { error, .. } => return Err(error),
            event => events.push(event),
        }
    }
    Ok(events)
}

type Stamps = Rc<RefCell<Vec<(Instant, u32)>>>;

fn job(prompt: &[u32], shared: Option<usize>, count: usize) -> (Job<'static>, Stamps) {
    let stamps = Stamps::default();
    let to = stamps.clone();
    let job = Job {
        prompt: prompt.to_vec(),
        shared,
        max_tokens: count,
        end: Vec::new(),
        sampling: Sampling::default(),
        seed: 0,
        on_token: Box::new(move |slice| {
            let now = Instant::now();
            to.borrow_mut().extend(slice.iter().map(|&id| (now, id)));
            Ok(Taken {
                used: slice.len(),
                finish: None,
            })
        }),
    };
    (job, stamps)
}

fn ids(stamps: &Stamps) -> Vec<u32> {
    stamps.borrow().iter().map(|s| s.1).collect()
}

/// Milliseconds between the tokens that `chat` draws while `prompt` is opened and read.
fn gaps(
    model: &mut Model<'_>,
    chat: &[u32],
    want: &[u32],
    prompt: &[u32],
    cached: usize,
) -> Result<(Vec<f64>, Vec<u32>)> {
    let mut engine = Engine::new(&mut *model, 2);
    let submit = |engine: &mut Engine<'_, _>, (job, stamps): (Job<'static>, Stamps)| {
        let id = engine.submit(job);
        id.map(|id| (id, stamps))
            .map_err(|e| failed(format!("rejected: {e:?}")))
    };
    let (_, talk) = submit(&mut engine, job(chat, None, CHAT_TOKENS))?;
    while talk.borrow().len() < 20 {
        if engine.idle() {
            return Err(failed("the chat ended before it began".into()));
        }
        step(&mut engine)?;
    }
    let before = talk.borrow().len();
    let (id, read) = submit(&mut engine, job(prompt, None, TOKENS))?;
    while !engine.idle() {
        for event in step(&mut engine)? {
            match event {
                Event::Started { id: i, cached: n } if i == id && n != cached => {
                    return Err(failed(format!("{n} tokens were cached, not {cached}")));
                }
                _ => {}
            }
        }
    }
    let first = read.borrow()[0].0;
    let stamps = talk.borrow();
    let times = stamps[before - 1..].iter().map(|s| s.0);
    // Up to the token that had to wait for the last piece of the prompt.
    let during = times.clone().position(|t| t > first);
    let during = during.ok_or_else(|| failed("the chat ended too soon".into()))?;
    let times: Vec<_> = times.take(during + 1).collect();
    let ms = times.windows(2).map(|w| (w[1] - w[0]).as_secs_f64() * 1e3);
    drop(engine);
    if ids(&talk) != want {
        return Err(failed("the chat changed beside a prompt".into()));
    }
    Ok((ms.collect(), ids(&read)))
}

/// A session that decodes while another one reads a long prompt, then while one restores it.
fn beside(model: &mut Model<'_>, text: &[u32], size: usize, missed: &mut Missed) -> Result<()> {
    let (chat, prompt) = (&text[1000..][..CHAT], &text[..size]);
    let chat_want = plain(model, chat, CHAT_TOKENS)?.1.tokens;
    let want = plain(model, prompt, TOKENS)?.1.tokens;
    model.keep_prefixes(None)?;
    let (read, got) = gaps(model, chat, &chat_want, prompt, 0)?;
    if got != want {
        return Err(failed("the prompt changed beside a chat".into()));
    }
    let mut restored = Vec::new();
    for _ in 0..ROUNDS {
        let cached = (size - 1) / BLOCK * BLOCK;
        let (ms, got) = gaps(model, chat, &chat_want, prompt, cached)?;
        if got != want {
            return Err(failed("the restored prompt changed beside a chat".into()));
        }
        restored.extend(ms);
    }
    let of = |ms: &[f64]| {
        let mut ms = ms.to_vec();
        ms.sort_by(f64::total_cmp);
        (
            ms[ms.len() / 2],
            ms[(ms.len() * 95).div_ceil(100) - 1],
            ms[ms.len() - 1],
        )
    };
    let (read, gap) = (of(&read), of(&restored));
    println!(
        "GAP {}",
        json!({"pieces": restored.len(),
               "restoring_ms": {"p50": gap.0, "p95": gap.1, "max": gap.2},
               "reading_and_saving_ms": {"p50": read.0, "p95": read.1, "max": read.2}})
    );
    missed.unless(
        gap.1 <= GAP_MS,
        format!("p95 of {:.0} ms between tokens while restoring", gap.1),
    );
    Ok(())
}

/// Fills a store up to its cap and beyond. It must not take more memory than that, and the table
/// of the PLE, which lives in the page cache, must not become slower for it.
fn full(model: &mut Model<'_>, text: &[u32], plan: &Plan, missed: &mut Missed) -> Result<()> {
    let prompt = &text[..plan.sizes[0]];
    let read = |model: &mut Model<'_>| -> Result<(Vec<f64>, Option<u64>)> {
        let faults = major_faults();
        let seconds = (0..PLE_ROUNDS).map(|_| Ok(plain(model, prompt, 1)?.0));
        let seconds = seconds.collect::<Result<_>>()?;
        Ok((seconds, major_faults().zip(faults).map(|(b, a)| b - a)))
    };
    let (before, before_faults) = read(model)?;
    model.keep_prefixes(Some(plan.cap))?;
    let empty_mib = memory("an empty store");
    let mut slowest = Vec::new();
    for i in 0.. {
        // Other prompts of the same length: they start at another place.
        let mut other = text[i * 4099 + 1..].to_vec();
        other.extend(&text[..i * 4099 + 1]);
        other.truncate(plan.sizes[1]);
        let opened = model.open_prompt(&other, None, other.len())?;
        slowest.push(read_pieces(model, opened, &other)?);
        model.settle_prefixes();
        let stats = model.prefix_stats().expect("prefixes are kept").store;
        println!("FULL {i} {stats:?}");
        if stats.bytes > plan.cap || stats.orphans != 0 {
            return Err(failed("the store is over its cap, or keeps orphans".into()));
        }
        // Each prompt has one snapshot. Go on until two had to make room.
        if stats.snapshots < i {
            break;
        }
        if i > 20 {
            return Err(failed("the store never fills up".into()));
        }
    }
    // Another thread frees what had to go.
    std::thread::sleep(std::time::Duration::from_secs(1));
    let full_mib = memory("a full store");
    let (after, full_faults) = read(model)?;
    println!(
        "PLE {}",
        json!({"tokens": prompt.len(), "before_s": before, "full_s": after,
               "before_major_faults": before_faults, "full_major_faults": full_faults,
               "slowest_call_ms": slowest})
    );
    let most = (plan.cap >> 20) as u64 + SLACK_MIB;
    let taken = full_mib
        .zip(empty_mib)
        .map(|(full, empty)| full.saturating_sub(empty));
    missed.unless(
        taken.is_some_and(|mib| mib <= most),
        format!("a full store takes {taken:?} MiB, and {most} are allowed"),
    );
    let (before, after) = (median(before), median(after));
    missed.unless(
        after <= before * (1. + PLE_SLOWER) + PLE_SECONDS,
        format!("a prompt takes {after:.3} s beside a full store, and {before:.3} s before"),
    );
    Ok(())
}

/// Reads a prompt and gives the milliseconds of its longest call.
fn read_pieces(model: &mut Model<'_>, opened: Opened<Session>, prompt: &[u32]) -> Result<f64> {
    let (mut session, mut random) = (opened.session, Random::new(0));
    let mut longest = 0f64;
    loop {
        let started = Instant::now();
        let rest = &prompt[session.len()..];
        let read = model.read(rest, &mut session, &Sampling::default(), &mut random)?;
        longest = longest.max(started.elapsed().as_secs_f64() * 1e3);
        if let Progress::Drawn(_) = read {
            model.close(session);
            return Ok(longest);
        }
    }
}

/// Short conversations in a full queue with a small cap, some cancelled.
fn many(model: &mut Model<'_>, text: &[u32], plan: &Plan) -> Result<()> {
    const TURNS: usize = 4;
    const CHATS: usize = 12;
    let system = &text[..2500];
    let prompts: Vec<Vec<u32>> = (0..CHATS * TURNS)
        .map(|i| {
            let (chat, turn) = (i / TURNS, i % TURNS);
            let more = &text[5000 + chat * 9000..][..700 + turn * 1900];
            [system, more].concat()
        })
        .collect();
    let count = |i: usize| 2 + i % 7;
    let mut want = Vec::new();
    for prompt in &prompts {
        want.push(plain(model, prompt, 8)?.1.tokens);
    }
    let (cap, requests) = (plan.small_cap, plan.requests);
    model.keep_prefixes(Some(cap))?;
    let started = Instant::now();
    let mut engine = Engine::new(&mut *model, 4);
    let (mut asked, mut hits, mut cancelled) = (Vec::new(), 0, 0);
    let mut x = 1u64;
    let mut next = 0;
    while next < requests || !engine.idle() {
        let mut events = Vec::new();
        if next < requests && engine.waiting() < 4 {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let pick = (x >> 33) as usize % prompts.len();
            let (job, stamps) = job(&prompts[pick], Some(system.len()), count(next));
            let id = engine.submit(job);
            let id = id.map_err(|e| failed(format!("rejected: {e:?}")))?;
            if next % 7 == 3 {
                for _ in 0..next % 3 {
                    events.extend(step(&mut engine)?);
                }
                engine.cancel(id);
                cancelled += 1;
            } else {
                asked.push((pick, count(next), stamps));
            }
            next += 1;
        }
        events.extend(step(&mut engine)?);
        for event in events {
            if let Event::Started { cached, .. } = event {
                hits += usize::from(cached > 0);
            }
        }
        let stats = engine.runner().prefix_stats().expect("prefixes are kept");
        if stats.store.bytes > cap {
            return Err(failed("the store is over its cap".into()));
        }
    }
    drop(engine);
    for (pick, count, stamps) in &asked {
        if ids(stamps)[..] != want[*pick][..*count] {
            return Err(failed(format!("prompt {pick} got another answer")));
        }
    }
    model.settle_prefixes();
    let stats = model.prefix_stats().expect("prefixes are kept");
    println!(
        "MANY requests={requests} cancelled={cancelled} hits={hits} seconds={:.1} {stats:?}",
        started.elapsed().as_secs_f64()
    );
    if stats.store.orphans != 0 || hits == 0 || cancelled == 0 {
        return Err(failed("orphans are left, or nothing was used".into()));
    }
    no_page_left(model, "many requests")
}

/// Runs everything and gives the limits that were missed. The model needs room for two sessions,
/// one of the second size, and `text` at least that many tokens and 110,000.
pub fn run(model: &mut Model<'_>, text: &[u32], plan: &Plan) -> Result<Vec<String>> {
    let mut missed = Missed::default();
    memory("the model loaded");
    // What only the first prompt needs must not count in any of the times.
    plain(model, &text[..PREFILL_CHUNK + 1], 3)?;
    small_sizes(model, text)?;
    let first = one_size(model, text, plan.sizes[0], &mut missed)?;
    one_size(model, text, plan.sizes[1], &mut missed)?;
    memory("both sizes");
    beside(model, text, plan.sizes[1], &mut missed)?;
    full(model, text, plan, &mut missed)?;
    many(model, text, plan)?;
    // After all of that the first prompt still reads as it did.
    let (_, last) = plain(model, &text[..plan.sizes[0]], TOKENS)?;
    same("the first prompt at the end", &last, &first)?;
    println!("PEAK workspace,state,kv={:?}", model.peak_bytes());
    memory("the end");
    Ok(missed.0)
}
