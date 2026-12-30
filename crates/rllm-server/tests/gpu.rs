//! The server over the real `Model` and its GPU path, with made-up weights of the real shape.
//! `--release`: the host side of kept prefixes is slow without optimizations.
#[allow(dead_code)]
mod common;

use base64::{Engine, prelude::BASE64_STANDARD};
use common::*;
use rllm_cuda::Card;
use rllm_runtime::{
    kv_format::{BF16, FORMATS, FP8, KvFormat},
    model::{Backoff, FrontState, HANG, Poke, TEND, testing::Fixture},
};
use rllm_server::{
    front::{self, Cards, Flags, attach},
    metrics::Metrics,
};
use rllm_text::tokenizer::Tokenizer;
use serde_json::{Value, json};
use std::{
    io::{BufRead, BufReader},
    net::TcpStream,
    sync::{Arc, OnceLock, mpsc},
    time::{Duration, Instant},
};

/// Tokens that a model of the real shape draws from.
const VOCAB: u32 = 248_320;
const BLOCK: usize = 2048;

/// Every token that the model may draw has a text of its own.
fn vocabulary() -> Arc<Tokenizer> {
    static TOKENIZER: OnceLock<Arc<Tokenizer>> = OnceLock::new();
    let load = || {
        let dir = std::env::temp_dir().join(format!("rllm-server-gpu-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let line = |id: u32| {
            let text = u8::try_from(id).map_or_else(|_| format!("{id:05x} ").into(), |b| vec![b]);
            format!("{} {id}\n", BASE64_STANDARD.encode(text))
        };
        std::fs::write(dir.join("tiktoken.model"), {
            let lines: String = (0..VOCAB).map(line).collect();
            lines
        })
        .unwrap();
        let end = json!({"added_tokens_decoder": {VOCAB.to_string(): {"content": "<|im_end|>"}}});
        std::fs::write(dir.join("tokenizer_config.json"), end.to_string()).unwrap();
        let tokenizer = Tokenizer::load(&dir).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        Arc::new(tokenizer)
    };
    TOKENIZER.get_or_init(load).clone()
}

fn serve(context: usize, keep: bool, drain: Duration) -> Server {
    serve_in(&BF16, context, keep, drain)
}
/// Two sessions of up to `context` tokens, whose KV holds a little more than one of them.
fn serve_in(format: &'static KvFormat, context: usize, keep: bool, drain: Duration) -> Server {
    let setup = Setup {
        context,
        drain,
        patience: Duration::from_secs(120),
        ..Setup::default()
    };
    let engine = engine_over(&setup, vocabulary(), move |worker, left| {
        let run = || {
            let fixture = Fixture::new()?;
            // It also checks that no page is left behind and that the card met no error.
            fixture.with_kv(format, 2, context, context + context / 4, |model| {
                if keep {
                    model.keep_prefixes(Some(4 << 30))?;
                }
                // What the server says of its KV when it starts.
                assert!(model.kv_tokens() > context);
                assert!(model.kv_blocks().iter().all(|&bytes| bytes > 0));
                let ended = worker.run(&mut *model);
                let [mapped, reserved, ..] = model.kv_pages();
                let _ = left.send((mapped, reserved));
                Ok(ended)
            })
        };
        run().map_err(|e| e.to_string())?
    });
    let server = Server::over(setup, vocabulary(), engine);
    server.wait("ready", |s| s.get("/health").status == 200);
    server
}

/// A prompt that differs from those of other seeds in every block.
fn prompt(seed: u64, len: usize) -> Vec<u32> {
    (0..len as u64)
        .map(|i| ((i * i * 7919 + seed * 104_729 + i * seed) % u64::from(VOCAB)) as u32)
        .collect()
}

fn ask(prompt: &[u32], count: usize) -> Value {
    json!({"model": MODEL, "prompt": prompt, "max_tokens": count, "ignore_eos": true,
           "temperature": 1, "seed": 7, "stream": true,
           "stream_options": {"include_usage": true}})
}

/// The text of an answer and how much of its prompt was kept.
fn answer(server: &Server, prompt: &[u32], count: usize) -> (String, u64) {
    let events = server.post(TEXT, &ask(prompt, count)).events();
    let texts = events
        .iter()
        .filter_map(|e| e["choices"][0]["text"].as_str());
    let usage = &events.last().unwrap()["usage"];
    assert_eq!(usage["prompt_tokens"], prompt.len());
    assert_eq!(usage["completion_tokens"], count);
    let cached = usage["prompt_tokens_details"]["cached_tokens"].as_u64();
    (texts.collect(), cached.unwrap())
}

#[test]
#[ignore = "requires CUDA with 9 GB free, and NVRTC"]
fn gpu_a_conversation_goes_on_from_what_was_kept() {
    let [bf16, fp8, fp4, fp4b] = FORMATS.map(conversation);
    // Half of the KV and the same states, then half of that and more scales.
    assert!(fp8 < bf16 && fp8 > bf16 / 2, "{fp8} of {bf16}");
    assert!(fp4 < fp8 && fp4 > fp8 / 2, "{fp4} of {fp8}");
    assert_eq!(fp4, fp4b);
}

/// On the card: `x-rllm-prefix: off` opens a session without a plan (`Model::session`): it restores
/// nothing, keeps nothing, is not counted by the kept prefixes, and answers as with them.
#[test]
#[ignore = "requires CUDA with 9 GB free, and NVRTC"]
fn gpu_a_request_without_the_kept_prefixes_restores_and_keeps_nothing() {
    const COUNT: usize = 24;
    let server = serve(12_000, true, Duration::from_secs(60));
    let kept = |name| server.metric(&format!("rllm:prefix_cache_{name}"));
    let off = [("x-rllm-prefix", "off")];
    let send_off = |prompt: &[u32]| {
        let reply = receive(send(
            server.at,
            "POST",
            TEXT,
            &off,
            &ask(prompt, COUNT).to_string(),
        ));
        let events = reply.events();
        let texts = events
            .iter()
            .filter_map(|e| e["choices"][0]["text"].as_str());
        let text: String = texts.collect();
        let usage = &events.last().unwrap()["usage"];
        assert_eq!(usage["completion_tokens"], COUNT);
        (
            text,
            usage["prompt_tokens_details"]["cached_tokens"]
                .as_u64()
                .unwrap(),
        )
    };
    let (a, b) = (prompt(7, 5000), prompt(8, 5000));
    let (first, cached) = answer(&server, &a, COUNT);
    assert_eq!(cached, 0);
    server.wait("the blocks of A", |_| kept("blocks") == 2);
    let (again, cached) = answer(&server, &a, COUNT);
    assert_eq!(cached as usize, 2 * BLOCK);
    assert_eq!(again, first);
    let counted = (
        kept("prompts_total"),
        kept("hits_total"),
        kept("hit_tokens_total"),
    );
    assert_eq!(counted, (2, 1, 2 * BLOCK as u64));
    // A without them: nothing restored, nothing counted, the same answer.
    let (alone, cached) = send_off(&a);
    assert_eq!((alone.as_str(), cached), (first.as_str(), 0));
    let after = (
        kept("prompts_total"),
        kept("hits_total"),
        kept("hit_tokens_total"),
    );
    assert_eq!(after, counted);
    // B without them keeps nothing: B after it has nothing to restore.
    let (_, cached) = send_off(&b);
    assert_eq!(cached, 0);
    server.wait("idle", |s| s.running() == 0 && s.waiting() == 0);
    assert_eq!(
        kept("blocks"),
        2,
        "B without the kept prefixes kept a block"
    );
    let (_, cached) = answer(&server, &b, COUNT);
    assert_eq!(cached, 0, "B without the kept prefixes kept its prefix");
    assert_eq!(kept("prompts_total"), 3);
    server.stop();
}

/// Returns the bytes that the kept prefixes take.
fn conversation(format: &'static KvFormat) -> u64 {
    const COUNT: usize = 40;
    let minute = Duration::from_secs(60);
    // Three turns. Each one has the prompt before it, and more.
    let whole = prompt(1, 9000);
    let turns = [5000, 6300, 9000].map(|len| &whole[..len]);
    let server = serve_in(format, 12_000, true, minute);
    let kept = |name| server.metric(&format!("rllm:prefix_cache_{name}"));
    let with = turns.map(|turn| answer(&server, turn, COUNT));
    let cached = with.each_ref().map(|(_, cached)| *cached as usize);
    assert_eq!(cached, [0, 2 * BLOCK, 3 * BLOCK]);
    // The last block is in the store once the model has nothing left to do.
    server.wait("the last block", |_| kept("blocks") == 4);
    assert_eq!((kept("prompts_total"), kept("hits_total")), (3, 2));
    assert_eq!(kept("hit_tokens_total") as usize, 5 * BLOCK);
    assert_eq!(kept("cut_short_total"), 0);
    // Four blocks, keys and values of ten layers with two heads.
    let bytes = kept("bytes");
    assert!(
        bytes > (4 * BLOCK * 40 * format.block_bytes) as u64,
        "{format}: {bytes}"
    );
    assert_eq!(
        server.metric("rllm:cached_tokens_total") as usize,
        5 * BLOCK
    );
    assert_eq!(server.metric("rllm:kv_pages_used"), 0);
    server.stop();

    let server = serve_in(format, 12_000, false, minute);
    let without = turns.map(|turn| answer(&server, turn, COUNT));
    assert!(server.number("rllm:prefix_cache_bytes").is_none());
    server.stop();
    for ((with, _), (without, cached)) in with.iter().zip(&without) {
        assert_eq!(*cached, 0);
        assert!(with.len() > COUNT, "{with:?}");
        assert_eq!(with, without, "{format}: a kept prefix changed the answer");
    }
    bytes
}

/// What the model is busy with when the client leaves or the server stops.
#[derive(Debug, Clone, Copy, PartialEq)]
enum During {
    Reading,
    Restoring,
    Drawing,
}
use During::*;

/// Sends a request and returns once the model is there, with the KV pages mapped by then.
fn start(server: &Server, kept: &[u32], during: During) -> (BufReader<TcpStream>, u64) {
    let fresh = prompt(99, kept.len());
    let prompt = if during == Restoring { kept } else { &fresh };
    let prompt = if during == Drawing {
        &fresh[..3000]
    } else {
        prompt
    };
    // An answer ends for its client a moment before its pages are back.
    let used = || server.metric("rllm:kv_pages_used");
    server.wait("the pages of the last one", |_| used() == 0);
    let request = server.open(TEXT, &ask(prompt, 2000));
    // 30 pages come with a session. A prompt on its way has more soon.
    server.wait("KV", |_| used() > 30);
    if during == Drawing {
        let mut lines = BufReader::new(request.get_ref().try_clone().unwrap()).lines();
        while !lines.next().unwrap().unwrap().contains("\"text\":\"") {}
    }
    (request, used())
}

#[test]
#[ignore = "requires CUDA with 9 GB free, and NVRTC"]
fn gpu_whoever_leaves_gives_the_kv_back_soon() {
    const CONTEXT: usize = 45_000;
    let kept = prompt(1, 42_000);
    let server = serve(CONTEXT, true, Duration::from_secs(60));
    let (first, _) = answer(&server, &kept, 8);
    let all = server.metric("rllm:kv_pages_peak");
    for round in 0..3 {
        for during in [Reading, Restoring, Drawing] {
            let cancelled = server.metric("rllm:requests_cancelled_total");
            let (request, used) = start(&server, &kept, during);
            let left = Instant::now();
            drop(request);
            server.wait("the KV", |s| s.metric("rllm:kv_pages_used") == 0);
            let took = left.elapsed();
            println!("{round} {during:?}: {used} of {all} pages came back in {took:?}");
            // What is in the queue of the card ends first: up to two chunks of a prompt, half a
            // second each on an RTX 4060 Ti. The card of a service has to make it in one.
            let limit = if during == Reading { 3 } else { 1 };
            assert!(took < Duration::from_secs(limit), "{during:?}: {took:?}");
            assert_eq!(server.metric("rllm:kv_pages_reserved"), 0);
            let now = server.metric("rllm:requests_cancelled_total");
            assert_eq!(now, cancelled + 1, "{during:?}: it had ended");
            if during != Drawing {
                assert!(used < all, "{during:?}: the prompt was already there");
            }
        }
    }
    // Nothing of that has harmed what is kept, or the card.
    let (again, cached) = answer(&server, &kept, 8);
    assert_eq!(
        (again, cached as usize),
        (first, kept.len() / BLOCK * BLOCK)
    );
    server.stop();
}

/// The server over the made-up model with a front of ten layers on the same card, started as
/// `rllm-server --front-gpu` starts it (`front::attach`: warm-up, deadline, budget). Two sessions
/// of up to `context` tokens. With `poke`, the prompts through the front after the warm-up meet
/// that fault (`Front::poke`): `Poke::NeverAnswer` hangs the first one until its sender goes.
fn serve_front(context: usize, deadline: Duration, poke: Option<Poke>) -> Server {
    serve_front_as(context, deadline, poke, Up::default())
}

/// What [`serve_front_as`] does beyond [`serve_front`].
#[derive(Default, Clone, Copy)]
struct Up {
    /// The front comes up as `rllm-server` brings it up (`front::bring_up`): the model brings a
    /// dead front back (`Model::keep_front_alive`), the first try this long after it died, at
    /// most 100 tries an hour with a custom delay, the real limit with `REVIVE_FIRST`. Without, the
    /// front is attached and warmed up alone.
    revive: Option<Duration>,
    /// Prefixes kept, up to 4 GiB, after the front came up, as `rllm-server` keeps them.
    keep: bool,
}

fn same_card() -> Card {
    Card {
        ordinal: 0,
        uuid: "GPU-the-same-card".into(),
        name: "the same card".into(),
        total_bytes: 16 << 30,
    }
}

/// A second context of card 0 stands for the second card.
fn picked(flags: &Flags) -> front::Start {
    front::Start {
        mode: flags.mode(),
        cards: Cards {
            main: None,
            front: Some(same_card()),
        },
        state: None,
        lines: Vec::new(),
    }
}

/// As [`serve_front`], with `up`.
fn serve_front_as(context: usize, deadline: Duration, poke: Option<Poke>, up: Up) -> Server {
    let flags = Flags {
        front_gpu: Some(same_card().uuid),
        timeout_ms: Some(deadline.as_millis() as u64),
        ..Flags::default()
    };
    serve_said(context, 2 * context, picked(&flags), flags, up, poke)
}

/// The server over the made-up model, with the cards that start-up picked.
fn serve_said(
    context: usize,
    tokens: usize,
    mut selection: front::Start,
    flags: Flags,
    up: Up,
    poke: Option<Poke>,
) -> Server {
    let setup = Setup {
        context,
        drain: Duration::from_secs(60),
        patience: Duration::from_secs(600),
        ..Setup::default()
    };
    // What start-up said, or why it failed: the test ends at once rather than waiting for ready.
    let (started, start) = mpsc::channel::<Result<String, String>>();
    let (give, take) = mpsc::channel::<Arc<Metrics>>();
    let engine = engine_over(&setup, vocabulary(), move |worker, left| {
        let failed = started.clone();
        let run = || {
            let fixture = Fixture::new()?;
            let band = selection
                .before_main(|_card| {
                    #[cfg(feature = "testing")]
                    if flags.test_fail == Some(front::StartStage::Load) {
                        let none = std::path::Path::new("no-such-checkpoint");
                        return front::open_band(_card, &flags, none, none, context, &FP8);
                    }
                    fixture
                        .front(&FP8, flags.k(), context)
                        .map_err(|e| e.to_string())
                })
                .map_err(rllm_runtime::RuntimeError::Invalid)?;
            fixture.with_kv(&FP8, 2, context, tokens, |model| {
                let metrics = take.recv().unwrap();
                let said = match up.revive {
                    None => attach(
                        model,
                        band.expect("a band without a revive"),
                        &selection.cards,
                        &flags,
                    )
                    .map_err(rllm_runtime::RuntimeError::Invalid)?,
                    Some(first) => {
                        let mut revive = fixture.revive(&FP8, context);
                        if first != rllm_runtime::model::REVIVE_FIRST {
                            revive.backoff = Backoff::new(first, 100);
                        }
                        fixture.revive_with_bands(model, &FP8, flags.k(), context);
                        selection
                            .after_main(model, band, &flags, &metrics.front, |_| revive)
                            .map_err(rllm_runtime::RuntimeError::Invalid)?;
                        let state = selection.state;
                        assert_eq!(metrics.front.start(), state);
                        if flags.front_gpu.is_some() {
                            assert_eq!(state, None, "the front did not come up");
                        }
                        #[cfg(feature = "testing")]
                        if flags.test_fail.is_some() {
                            assert_eq!(state, Some(FrontState::Failed));
                            assert!(model.front().is_none());
                        }
                        format!("the front at start-up: {state:?}")
                    }
                };
                if up.keep {
                    model.keep_prefixes(Some(4 << 30))?;
                }
                let time_hang =
                    up.revive.is_none() && matches!(&poke, Some(Poke::BusyOnRelease(_)));
                let step = time_hang.then(idle_step);
                if poke.is_some() {
                    model.front_mut().expect("attached").poke(poke);
                }
                let _ = started.send(Ok(said));
                let ended = worker.run(&mut *model);
                if let Some(step) = step {
                    // Without revival the dead front stays attached. Its diagnostic
                    // measures from the reader taking Release to the detecting turn.
                    let front = model.front().unwrap();
                    let why = front.error().expect("a hung reader");
                    let ms = why
                        .split_once("busy for ")
                        .unwrap()
                        .1
                        .split_once(" ms")
                        .unwrap()
                        .0;
                    let elapsed = Duration::from_millis(ms.parse().unwrap());
                    let hang = front.hang();
                    let limit = hang + step;
                    println!(
                        "HANG busy to detection {elapsed:?}, hang {hang:?}, step {step:?}, limit {limit:?}"
                    );
                    assert!(elapsed >= hang && elapsed < limit, "{why}");
                }
                let [mapped, reserved, ..] = model.kv_pages();
                let _ = left.send((mapped, reserved));
                Ok(ended)
            })
        };
        run().map_err(|e| {
            let _ = failed.send(Err(e.to_string()));
            e.to_string()
        })?
    });
    give.send(engine.metrics.clone()).unwrap();
    match start.recv() {
        Ok(Ok(said)) => println!("{said}"),
        Ok(Err(why)) => panic!("the server with a front did not start: {why}"),
        Err(_) => panic!("the server with a front did not start"),
    }
    let server = Server::over(setup, vocabulary(), engine);
    server.wait("ready", |s| s.get("/health").status == 200);
    server
}

/// The test vocabulary spells each non-byte token as its hex ID and a space.
/// Keep every event too, so even a shifted fragment fails the comparison.
#[derive(Debug, PartialEq)]
struct Greedy {
    text: String,
    tokens: Vec<u32>,
    fragments: Vec<String>,
}

impl Greedy {
    fn from_events(events: &[Value], count: usize) -> Self {
        assert_eq!(events.len(), count);
        let fragments: Vec<_> = events
            .iter()
            .map(|e| {
                e["choices"][0]["text"]
                    .as_str()
                    .expect("a text fragment")
                    .to_owned()
            })
            .collect();
        let tokens = fragments
            .iter()
            .map(|part| {
                if part.len() == 1 {
                    return u32::from(part.as_bytes()[0]);
                }
                let hex = part.strip_suffix(' ').expect("a complete token ID");
                let id = u32::from_str_radix(hex, 16).unwrap();
                assert!((256..VOCAB).contains(&id));
                assert_eq!(part, &format!("{id:05x} "));
                id
            })
            .collect();
        Self {
            text: fragments.concat(),
            tokens,
            fragments,
        }
    }
}

impl std::ops::Deref for Greedy {
    type Target = str;
    fn deref(&self) -> &str {
        &self.text
    }
}

/// The text of a greedy answer of `count` tokens, sent with `headers`.
fn greedy(server: &Server, prompt: &[u32], count: usize, headers: &[(&str, &str)]) -> Greedy {
    let body = json!({"model": MODEL, "prompt": prompt, "max_tokens": count, "ignore_eos": true,
                      "temperature": 0, "stream": true});
    let reply = receive(send(server.at, "POST", TEXT, headers, &body.to_string()));
    Greedy::from_events(&reply.events(), count)
}

/// On the card: a prompt of more than two chunks read through the front inside the loop of the
/// server answers as on one card, which `X-Rllm-Front: off` asks for in the same process, and
/// `/metrics` says which went where.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC"]
fn gpu_a_prompt_through_the_front_answers_as_on_one_card_in_the_server() {
    const COUNT: usize = 16;
    let long = prompt(5, 3 * BLOCK + 3);
    let server = serve_front(4 * BLOCK + 64, Duration::from_secs(30), None);
    assert_eq!(server.metric("rllm:front_up"), 1);
    assert_eq!(server.metric("rllm:front_layers"), 10);
    assert!(server.metric("rllm:front_peer_peak_bytes") > 0);
    let one = greedy(&server, &long, COUNT, &[("x-rllm-front", "off")]);
    let two = greedy(&server, &long, COUNT, &[]);
    let again = greedy(&server, &long, COUNT, &[("x-rllm-front", "off")]);
    assert!(one.len() > COUNT, "{one:?}");
    assert_eq!(two, one, "the front changed the answer");
    assert_eq!(again, one);
    assert_eq!(server.metric("rllm:front_prompts_total"), 1);
    assert_eq!(server.metric("rllm:front_tokens_total"), long.len() as u64);
    let off = server.get("/metrics").body;
    let off = off
        .lines()
        .find(|l| l.starts_with("rllm:front_passed_by_total{") && l.contains("why=\"off\""));
    assert!(off.is_some_and(|l| l.ends_with(" 2")), "{off:?}");
    assert_eq!(server.metric("rllm:front_up"), 1);
    server.stop();
}

/// While the front hangs on a prompt, another request that is decoding waits no longer between two
/// tokens than the deadline and two of its usual steps, measured here. The server lives on.
///
/// A usual step, measured two ways. The first: the median step that only decodes. The second: the
/// longest gap while a prompt of the same length reads on one card (`X-Rllm-Front: off`), for a
/// step of the engine may read a chunk besides. The limit holds by the second; the first is
/// printed. Since the call that runs into the deadline reads nothing, the gap of the hang has no
/// chunk in it: it is held under the deadline and one step that reads a chunk.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC"]
fn gpu_a_front_that_hangs_holds_the_others_up_no_longer_than_its_deadline() {
    const DEADLINE: Duration = Duration::from_secs(2);
    let (release, hang) = mpsc::channel();
    let server = serve_front(4 * BLOCK + 64, DEADLINE, Some(Poke::NeverAnswer(hang)));
    // The one that decodes: one chunk, never through the front.
    let body = json!({"model": MODEL, "prompt": prompt(7, 100), "max_tokens": 3000,
                      "ignore_eos": true, "temperature": 0, "stream": true});
    let decoding = send(server.at, "POST", TEXT, &[], &body.to_string());
    let (gaps, done) = mpsc::channel();
    let reader = std::thread::spawn(move || {
        let mut last = None;
        for line in decoding.lines() {
            let line = line.unwrap();
            if !line.contains("\"text\":\"") {
                continue;
            }
            let now = Instant::now();
            if let Some(before) = last.replace(now)
                && gaps.send(now - before).is_err()
            {
                return;
            }
        }
    });
    let mut sorted: Vec<Duration> = done.iter().take(50).collect();
    sorted.sort();
    let step = sorted[sorted.len() / 2];
    // The longest gap while a prompt of the same length reads on one card, a step that reads a
    // chunk besides.
    let body = ask(&prompt(8, 3 * BLOCK + 3), 4).to_string();
    let off = send(server.at, "POST", TEXT, &[("x-rllm-front", "off")], &body);
    let read_step = done.iter().take(60).max().unwrap();
    assert_eq!(receive(off).status, 200);
    // The front hangs on this one.
    let hung = server.open(TEXT, &ask(&prompt(9, 3 * BLOCK + 3), 4));
    let around: Vec<Duration> = done.iter().take(200).collect();
    let at = (0..around.len()).max_by_key(|&i| around[i]).unwrap();
    let longest = around[at];
    let limit = DEADLINE + 2 * step;
    println!(
        "DEADLINE longest gap {longest:?}, deadline {DEADLINE:?}, step {step:?}, limit {limit:?}; \
         longest gap while a prompt reads on one card {read_step:?}"
    );
    let (verdict, read_limit) = (
        |met| if met { "met" } else { "MISSED" },
        DEADLINE + 2 * read_step,
    );
    println!(
        "DEADLINE by the median decode step: {longest:?} against {limit:?}: {}",
        verdict(longest <= limit)
    );
    println!(
        "DEADLINE by the longest step that reads a chunk on one card: {longest:?} against \
         {read_limit:?} (deadline + 2 x {read_step:?}): {}",
        verdict(longest <= read_limit)
    );
    // The card has nothing to do while the engine waits, and is slower for a while after; a chunk
    // after the card idled is measured in `gpu_one_call_waits_for_the_front_one_deadline_at_most`
    // of rllm-runtime.
    let near = &around[at.saturating_sub(3)..(at + 4).min(around.len())];
    println!("DEADLINE the gaps around the longest: {near:?}");
    // The prompt that hung is read on to its end on one card, and fails nothing.
    let rest = receive(hung);
    let ended = rest
        .events()
        .last()
        .map(|e| e["choices"][0]["finish_reason"].clone());
    println!("DEADLINE the prompt that hung: {} {ended:?}", rest.status);
    assert_eq!(rest.status, 200, "{}", rest.body);
    // The band waits for this before it stops.
    drop(release);
    assert_eq!(server.get("/health").status, 200);
    assert_eq!(server.metric("rllm:front_up"), 0);
    assert_eq!(server.metric("rllm:front_fell_back_total"), 1);
    let waited = server.number("rllm:front_wait_seconds_total").unwrap();
    println!("DEADLINE the engine thread waited for the front {waited:.3} s in all");
    drop(done);
    let _ = reader.join();
    assert_eq!(server.metric("rllm:requests_failed_total"), 0);
    server.stop();
    assert!(longest >= DEADLINE, "the front did not hang: {longest:?}");
    // No chunk is read in the step that waited out the deadline.
    let alone = DEADLINE + read_step;
    assert!(
        longest < alone,
        "{longest:?}: a chunk was read after the deadline"
    );
    assert!(longest <= read_limit, "{longest:?} > {read_limit:?}");
}

/// The value of `name` with the label `label`, such as `why="off"`.
fn labelled(server: &Server, name: &str, label: &str) -> u64 {
    let text = server.get("/metrics").body;
    let line = text
        .lines()
        .find(|l| l.starts_with(&format!("{name}{{")) && l.contains(&format!(",{label}}}")));
    let line = line.unwrap_or_else(|| panic!("no {name} {label} in\n{text}"));
    line.rsplit(' ').next().unwrap().parse::<f64>().unwrap() as u64
}

/// In the server: after each kind of fault of the front (the band refuses the prompt, the front
/// dies when the main card takes a chunk, an order fails, the front hangs past its deadline) the
/// request answers as on one card, no request failed (so the count of failures of the engine
/// thread, which only a failed request moves, stayed 0), and the next request answers as well. One
/// server for each, since three of the four leave the front dead.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC"]
fn gpu_a_fault_of_the_front_fails_no_request_in_the_server() {
    const COUNT: usize = 16;
    const DEADLINE: Duration = Duration::from_secs(2);
    let long = prompt(5, 3 * BLOCK + 3);
    let (release, hang) = mpsc::channel();
    let mut release = Some(release);
    let cases = [
        ("refused", Poke::Refuse, false),
        ("died at receive", Poke::FailAt(1), true),
        ("failed at order", Poke::OrderFailsAfter(0), true),
        ("hung past the deadline", Poke::NeverAnswer(hang), true),
    ];
    for (name, poke, falls_back) in cases {
        let server = serve_front(4 * BLOCK + 64, DEADLINE, Some(poke));
        // A request kept off the front never opens there, so the fault waits for the next one.
        let want = greedy(&server, &long, COUNT, &[("x-rllm-front", "off")]);
        assert!(want.len() > COUNT, "{name}: {want:?}");
        let got = greedy(&server, &long, COUNT, &[]);
        if falls_back && name.starts_with("hung") {
            // The band waits for this before it stops.
            drop(release.take());
        }
        let refused = labelled(&server, "rllm:front_passed_by_total", "why=\"refused\"");
        let (failed, fell_back, prompts, up) = (
            server.metric("rllm:requests_failed_total"),
            server.metric("rllm:front_fell_back_total"),
            server.metric("rllm:front_prompts_total"),
            server.metric("rllm:front_up"),
        );
        let next = greedy(&server, &long, COUNT, &[]);
        let short = greedy(&server, &prompt(6, 100), COUNT, &[]);
        let finished = |s: &Server| s.metric("rllm:requests_finished_total");
        let ended = |s: &Server| finished(s) + s.metric("rllm:requests_failed_total");
        server.wait("four answers counted", |s| ended(s) == 4);
        let (after, finished) = (
            server.metric("rllm:requests_failed_total"),
            finished(&server),
        );
        println!(
            "FAULT {name}: same={} next_same={} failed={failed}/{after} finished={finished} \
             fell_back={fell_back} refused={refused} prompts={prompts} up={up}",
            got == want,
            next == want
        );
        assert_eq!(got, want, "{name}: the front changed the answer");
        assert_eq!((failed, after), (0, 0), "{name}");
        let counted = if falls_back { (1, 0, 1) } else { (0, 1, 0) };
        assert_eq!((fell_back, refused, prompts), counted, "{name}");
        assert_eq!(up, u64::from(!falls_back), "{name}");
        assert_eq!(next, want, "{name}: the next request");
        assert!(short.len() > COUNT, "{name}: {short:?}");
        assert_eq!(finished, 4, "{name}");
        assert_eq!(server.get("/health").status, 200);
        server.stop();
    }
}

/// The longest wait on an empty inbox, including how late the engine thread can wake.
fn idle_step() -> Duration {
    let (_send, inbox) = mpsc::channel::<()>();
    let mut step = TEND;
    for _ in 0..32 {
        let start = Instant::now();
        let result = inbox.recv_timeout(TEND);
        step = step.max(start.elapsed());
        assert_eq!(result, Err(mpsc::RecvTimeoutError::Timeout));
    }
    step
}

/// In the server: after a prompt read whole through the front, the reader stays busy with no prompt
/// waiting for it. Busy for less than the hang of the server (`--front-hang-ms`, by default the
/// larger of `HANG` and the deadline) it is only slow: the front stays `live`. Busy for longer, the
/// front is `hung` once that hang has passed since the reader took the release, within one measured
/// idle turn. `front_up` is 0 then, the death and the hang count once, and no request failed. Once
/// the reader ends the front is `dead`: the first try is far off here.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC"]
fn gpu_a_band_busy_with_no_prompt_waiting_is_hung_in_the_server() {
    const COUNT: usize = 16;
    const DEADLINE: Duration = Duration::from_secs(2);
    let hang = HANG.max(DEADLINE);
    let long = prompt(5, 3 * BLOCK + 3);
    let up = Up {
        revive: Some(Duration::from_secs(600)),
        ..Up::default()
    };
    // Slow: busy for a third of the hang after the prompt, which went through the front. A server
    // for each case: the fault is the one of the first prompt after the warm-up.
    let (slow, hold) = mpsc::channel::<()>();
    let server = serve_front_as(
        4 * BLOCK + 64,
        DEADLINE,
        Some(Poke::BusyOnRelease(hold)),
        up,
    );
    let want = greedy(&server, &long, COUNT, &[("x-rllm-front", "off")]);
    assert!(want.len() > COUNT, "{want:?}");
    let got = greedy(&server, &long, COUNT, &[]);
    let ended = Instant::now();
    assert_eq!(got, want);
    assert_eq!(server.metric("rllm:front_prompts_total"), 1);
    let mut slow = Some(slow);
    while ended.elapsed() < hang + Duration::from_secs(1) {
        if ended.elapsed() >= hang / 3 {
            slow = None;
        }
        assert_eq!(said_of_the_front(&server), ("live".into(), "live".into()));
        assert_eq!(server.metric("rllm:front_up"), 1, "slow is not hung");
        std::thread::sleep(TEND);
    }
    assert!(slow.is_none());
    assert_eq!(greedy(&server, &long, COUNT, &[]), want);
    assert_eq!(server.metric("rllm:front_prompts_total"), 2);
    assert_eq!(server.metric("rllm:requests_failed_total"), 0);
    server.stop();

    // Time the hang from its start with the same server loop and timeout,
    // keeping the dead front for its exact busy time in serve_said.
    let (busy, hold) = mpsc::channel::<()>();
    let server = serve_front(4 * BLOCK + 64, DEADLINE, Some(Poke::BusyOnRelease(hold)));
    assert_eq!(greedy(&server, &long, COUNT, &[]), want);
    server.wait("hung without revival", |s| s.metric("rllm:front_up") == 0);
    assert_eq!(said_of_the_front(&server), ("hung".into(), "hung".into()));
    drop(busy);
    server.stop();

    // Hung: the reader stays busy until this sender goes.
    let (busy, hold) = mpsc::channel::<()>();
    let server = serve_front_as(
        4 * BLOCK + 64,
        DEADLINE,
        Some(Poke::BusyOnRelease(hold)),
        up,
    );
    assert_eq!(
        greedy(&server, &long, COUNT, &[("x-rllm-front", "off")]),
        want
    );
    let step = idle_step();
    let limit = hang + step;
    let opened = Instant::now();
    let got = greedy(&server, &long, COUNT, &[]);
    let ended = Instant::now();
    assert_eq!(got, want);
    assert_eq!(server.metric("rllm:front_prompts_total"), 1);
    let (since_open, since_end) = loop {
        // Use the start of the poll for both upper bounds so the HTTP calls do not count.
        let polled = Instant::now();
        let (health, state) = said_of_the_front(&server);
        if state == "hung" {
            assert_eq!(health, "hung");
            assert_eq!(server.metric("rllm:front_up"), 0);
            break (opened.elapsed(), polled - ended);
        }
        assert_eq!(state, "live", "live until it hangs");
        assert!(
            polled - ended <= limit,
            "not hung {:?} after the answer ended (hang {hang:?}, step {step:?}, limit {limit:?})",
            polled - ended
        );
        std::thread::sleep(Duration::from_millis(5));
    };
    println!(
        "HANG hung {since_open:?} after the prompt opened, {since_end:?} after its answer ended \
         (hang {hang:?}, step {step:?}, limit {limit:?})"
    );
    assert!(since_open >= hang, "hung before the hang: {since_open:?}");
    assert!(since_end <= limit, "late detection: {since_end:?}");
    assert_eq!(server.metric("rllm:front_deaths_total"), 1);
    assert_eq!(server.metric("rllm:front_hangs_total"), 1);
    // The prompts meanwhile read on one card.
    assert_eq!(greedy(&server, &long, COUNT, &[]), want);
    drop(busy);
    server.wait("dead once the reader ended", |s| {
        said_of_the_front(s).0 == "dead"
    });
    assert_eq!(server.metric("rllm:front_revive_tries_total"), 0);
    assert_eq!(server.metric("rllm:requests_failed_total"), 0);
    server.stop();
}

/// A UUID that no card of this machine has is refused before anything loads. Only lists the cards:
/// no context, no memory.
#[test]
#[ignore = "requires a CUDA driver"]
fn gpu_a_card_that_is_not_here_is_refused() {
    let missing = "GPU-00000000-1111-2222-3333-444444444444";
    for flags in [["--gpu", missing], ["--front-gpu", missing]] {
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_rllm-server"))
            .args(["no-such-checkpoint", "no-such-manifest"])
            .args(flags)
            .output()
            .unwrap();
        assert!(!output.status.success());
        let said = String::from_utf8_lossy(&output.stderr);
        assert!(
            said.contains(&format!("{} {missing}: no such card", flags[0])),
            "{said}"
        );
        assert!(said.contains("cards here: "), "{said}");
    }
}

/// What `/health` says of the front, and the one label of `rllm:front_state` at 1.
fn said_of_the_front(server: &Server) -> (String, String) {
    let mut seen = Vec::new();
    for _ in 0..4 {
        let before = front_state(server);
        let health = server.get("/health");
        assert_eq!(health.status, 200);
        let front = health.json()["front"].as_str().unwrap().to_string();
        let after = front_state(server);
        // Retry only if the front changed while we asked. The caller checks what /health said.
        if before == after {
            return (front, after);
        }
        seen.push((before, front, after));
    }
    panic!("front kept changing (/metrics, /health, /metrics): {seen:?}");
}

fn front_state(server: &Server) -> String {
    let text = server.get("/metrics").body;
    let on: Vec<&str> = text
        .lines()
        .filter(|l| l.starts_with("rllm:front_state{") && l.ends_with(" 1"))
        .map(|l| {
            l.split("state=\"")
                .nth(1)
                .unwrap()
                .split('"')
                .next()
                .unwrap()
        })
        .collect();
    assert_eq!(on.len(), 1, "{text}");
    on[0].to_string()
}

/// 16 greedy tokens of a prompt of three chunks, on a server without a second card.
fn as_on_one_card(context: usize, long: &[u32]) -> Greedy {
    let server = serve_in(&FP8, context, false, Duration::ZERO);
    let text = greedy(&server, long, 16, &[]);
    server.stop();
    text
}

/// On this machine of one card: the mode that picks the card, which is the default, finds no second
/// card, says `absent` before anything loads, and the server reads as one without a second card.
#[test]
#[ignore = "requires CUDA with 9 GB free, and NVRTC, on a machine of one card"]
fn gpu_the_mode_that_picks_finds_no_second_card_here_and_reads_as_before() {
    let seen = rllm_cuda::list_cards().unwrap();
    assert_eq!(seen.len(), 1, "a test for a machine of one card: {seen:?}");
    let context = 4 * BLOCK;
    let list = || rllm_cuda::list_cards().map_err(|e| e.to_string());
    let memory = |_: &Card| -> Result<rllm_cuda::CardMemory, String> { panic!("asked a card") };
    let none = std::path::Path::new("no-such-checkpoint");
    let start = front::start(&Flags::default(), none, context, &FP8, list, memory).unwrap();
    assert_eq!(start.state, Some(FrontState::Absent));
    let line = format!(
        "front select: state=absent chosen=none main={}",
        seen[0].uuid
    );
    assert_eq!(start.lines, [line]);
    assert!(start.cards.front.is_none());

    let long = prompt(3, 3 * BLOCK);
    let up = Up {
        revive: Some(TEND),
        ..Up::default()
    };
    let server = serve_said(
        context,
        context + context / 4,
        start,
        Flags::default(),
        up,
        None,
    );
    assert_eq!(
        said_of_the_front(&server),
        ("absent".into(), "absent".into())
    );
    let picked = greedy(&server, &long, 16, &[]);
    assert_eq!(
        said_of_the_front(&server),
        ("absent".into(), "absent".into())
    );
    assert_eq!(server.metric("rllm:front_prompts_total"), 0);
    server.stop();
    assert_eq!(picked, as_on_one_card(context, &long));
}

/// The program on this machine of one card, before it loads: what it says it picked.
#[test]
#[ignore = "requires a CUDA driver, on a machine of one card"]
fn gpu_the_program_says_what_it_picked_before_it_loads() {
    let seen = rllm_cuda::list_cards().unwrap();
    assert_eq!(seen.len(), 1, "a test for a machine of one card: {seen:?}");
    let said = |flags: &[&str]| {
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_rllm-server"))
            .args(["no-such-checkpoint", "no-such-manifest"])
            .args(flags)
            .env_remove("NINFER_KEY")
            .output()
            .unwrap();
        assert!(!output.status.success());
        String::from_utf8_lossy(&output.stderr).into_owned()
    };
    let absent = format!(
        "front select: state=absent chosen=none main={}",
        seen[0].uuid
    );
    let picked = said(&[]);
    assert!(picked.lines().any(|l| l == absent), "{picked}");
    let alone = said(&["--single-gpu"]);
    assert!(
        alone.lines().any(|l| l == "front select: state=off"),
        "{alone}"
    );
    // Named, the only card is the main card too: no start.
    let named = said(&["--front-gpu", &seen[0].uuid]);
    assert!(named.contains("both"), "{named}");
    assert!(!named.contains("front select:"), "{named}");
}

/// With the feature `testing`: a band that does not load or does not warm up leaves the server on
/// one card for good, `failed`, and it answers as one without a second card; with `--front-gpu` it
/// does not start. On one card the mode that picks never gets to load: the band goes on the same
/// card, as in `serve_front`.
#[cfg(feature = "testing")]
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC"]
fn gpu_a_band_that_fails_at_start_up_leaves_the_server_on_one_card() {
    use rllm_server::front::{Mode, StartStage};
    let context = 4 * BLOCK;
    let card = same_card();
    let auto = |stage| Flags {
        test_fail: Some(stage),
        ..Flags::default()
    };
    let named = |stage| Flags {
        front_gpu: Some(card.uuid.clone()),
        ..auto(stage)
    };
    // Load: before anything of the band is read.
    let none = std::path::Path::new("no-such-checkpoint");
    for (flags, mode) in [
        (auto(StartStage::Load), Mode::Auto),
        (named(StartStage::Load), Mode::Named),
    ] {
        let mut selection = picked(&flags);
        let mut why = None;
        let band = selection.before_main(|card| {
            let band = front::open_band(card, &flags, none, none, context, &FP8);
            why = band.as_ref().err().cloned();
            band
        });
        let why = why.unwrap();
        assert!(why.contains("--front-test-fail load"), "{why}");
        match band {
            Ok(None) => {
                assert_eq!(mode, Mode::Auto);
                assert_eq!(selection.state, Some(FrontState::Failed));
            }
            Err(e) => assert_eq!((mode, e), (Mode::Named, why)),
            Ok(Some(_)) => panic!("a band that failed"),
        }
    }
    // Warm-up: the band loads, is attached, and let go.
    let flags = named(StartStage::WarmUp);
    let mut selection = picked(&flags);
    let fixture = Fixture::new().unwrap();
    let band = selection
        .before_main(|_| {
            fixture
                .front(&FP8, flags.k(), context)
                .map_err(|e| e.to_string())
        })
        .unwrap();
    fixture
        .with_kv(&FP8, 2, context, context + context / 4, |model| {
            let metrics = Metrics::default();
            let why = selection
                .after_main(model, band, &flags, &metrics.front, |_| {
                    fixture.revive(&FP8, context)
                })
                .unwrap_err();
            assert!(why.contains("--front-test-fail warm-up"), "{why}");
            assert!(model.front().is_none());
            Ok(())
        })
        .unwrap();
    drop(fixture);

    let long = prompt(3, 3 * BLOCK);
    let server = serve_failed(context, StartStage::WarmUp, Duration::from_secs(30));
    assert_eq!(
        said_of_the_front(&server),
        ("failed".into(), "failed".into())
    );
    assert_eq!(server.number("rllm:front_wait_longest_seconds"), Some(0.0));
    assert!(!server.get("/metrics").body.contains("rllm:front_info"));
    let read = greedy(&server, &long, 16, &[]);
    // Still failed after a request: start-up said it for good.
    assert_eq!(
        said_of_the_front(&server),
        ("failed".into(), "failed".into())
    );
    assert_eq!(server.metric("rllm:front_prompts_total"), 0);
    // A front that failed at start-up counts nothing, also no prompt passed by a dead front
    // (`tools/target/ref/front_metrics.py` counts on that).
    let dead = labelled(&server, "rllm:front_passed_by_total", "why=\"dead\"");
    assert_eq!(dead, 0, "the request passed by a dead front");
    server.stop();
    assert_eq!(read, as_on_one_card(context, &long));
}

#[cfg(feature = "testing")]
fn serve_failed(context: usize, stage: front::StartStage, first: Duration) -> Server {
    let flags = Flags {
        test_fail: Some(stage),
        ..Flags::default()
    };
    let up = Up {
        revive: Some(first),
        ..Up::default()
    };
    serve_said(
        context,
        context + context / 4,
        picked(&flags),
        flags,
        up,
        None,
    )
}

/// A band that failed at start-up stays gone even after several times the first wait for a
/// dead front. A long prompt would go through it if it came back.
#[cfg(feature = "testing")]
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC"]
fn gpu_a_band_that_failed_at_start_up_never_comes_back() {
    use front::StartStage;
    let context = 4 * BLOCK;
    let long = prompt(3, 3 * BLOCK);
    let want = as_on_one_card(context, &long);
    assert!(!want.is_empty());
    let first = 2 * TEND;
    for stage in [StartStage::Load, StartStage::WarmUp] {
        let server = serve_failed(context, stage, first);
        let still_failed = || {
            assert_eq!(
                said_of_the_front(&server),
                ("failed".into(), "failed".into()),
                "{stage:?}"
            );
            assert_eq!(server.metric("rllm:front_up"), 0, "{stage:?}");
            assert_eq!(
                server.metric("rllm:front_revive_tries_total"),
                0,
                "{stage:?}"
            );
            assert_eq!(server.metric("rllm:front_revives_total"), 0, "{stage:?}");
            assert_eq!(server.metric("rllm:front_prompts_total"), 0, "{stage:?}");
            // A start-up label can hide a model that still expects a front to come back.
            for why in ["dead", "reviving"] {
                let label = format!("why=\"{why}\"");
                assert_eq!(
                    labelled(&server, "rllm:front_passed_by_total", &label),
                    0,
                    "{stage:?}: {why}"
                );
            }
        };
        still_failed();
        std::thread::sleep(5 * first);
        still_failed();
        assert_eq!(greedy(&server, &long, 16, &[]), want, "{stage:?}");
        still_failed();
        server.stop();
    }
}

/// Over HTTP: a front that dies or hangs is counted and said, and the requests go on. The front
/// comes up as `rllm-server` brings it up: only a front that the model keeps alive counts its
/// death. No try comes in the test.
///
/// The band that hangs dies by its deadline, and hangs once its reader has not stopped for the
/// hang of the server (`--front-hang-ms`, 10 s here) after it was told to: that is waited for.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC"]
fn gpu_a_front_that_dies_or_hangs_is_counted_and_said() {
    let context = 4 * BLOCK;
    let long = prompt(5, 3 * BLOCK);
    let up = Up {
        revive: Some(Duration::from_secs(600)),
        ..Up::default()
    };
    let server = serve_front_as(context, Duration::from_secs(60), Some(Poke::FailAt(1)), up);
    assert!(!greedy(&server, &long, 4, &[]).is_empty());
    assert_eq!(server.metric("rllm:front_deaths_total"), 1);
    assert_eq!(said_of_the_front(&server).0, "dead");
    server.stop();

    let (sender, receiver) = mpsc::channel::<()>();
    let server = serve_front_as(
        context,
        Duration::from_secs(2),
        Some(Poke::NeverAnswer(receiver)),
        up,
    );
    let held = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_secs(15));
        drop(sender);
    });
    assert!(!greedy(&server, &long, 4, &[]).is_empty());
    server.wait("the hang", |s| s.metric("rllm:front_hangs_total") == 1);
    let state = said_of_the_front(&server).0;
    assert!(state == "hung" || state == "dead", "{state}");
    held.join().unwrap();
    server.wait("dead once the reader stopped", |s| {
        said_of_the_front(s).0 == "dead"
    });
    assert_eq!(server.metric("rllm:front_deaths_total"), 1);
    server.stop();
}

#[test]
#[ignore = "requires CUDA with 9 GB free, and NVRTC"]
fn gpu_the_server_stops_whatever_the_model_does() {
    let kept = prompt(1, 42_000);
    for during in [Reading, Restoring, Drawing] {
        let server = serve(45_000, true, Duration::ZERO);
        answer(&server, &kept, 1);
        let (mut request, used) = start(&server, &kept, during);
        // Another one waits behind it.
        let waiting = server.open(TEXT, &ask(&kept, 2000));
        server.wait("waiting", |s| s.waiting() == 1);
        let stopped = Instant::now();
        server.stop();
        let took = stopped.elapsed();
        println!("{during:?}: stopped with {used} pages in {took:?}");
        assert!(took < Duration::from_secs(5), "{during:?}: {took:?}");
        let mut rest = String::new();
        while request.read_line(&mut rest).is_ok_and(|n| n > 0) {}
        assert!(rest.contains("shutting down"), "{during:?}: {rest}");
        drop(waiting);
    }
}

/// Through the server on the card, with the feature `testing`: a front that comes back, and the
/// faults of `x-rllm-poke` on the real runtime.
#[cfg(feature = "testing")]
mod revive {
    use super::*;
    use std::{
        collections::BTreeMap,
        env, fs,
        net::SocketAddr,
        path::Path,
        process::Command,
        sync::atomic::{AtomicBool, Ordering::Relaxed},
    };

    // The cases of `poke.py`, one process for each set. Each process has three tries an hour.
    const SETS: [&str; 3] = [
        concat!(
            "cancel:1/busy,cancel:1/alone,cancel:2/busy,cancel:2/alone,",
            "cancel:3/busy,cancel:3/alone,cancel:seed/busy,cancel:seed/alone,",
            "kill/busy,kill/alone,hang/busy"
        ),
        "hang/alone,revive-load-fails",
        "revive-warm-up-fails",
    ];

    fn clean(mut cmd: Command) -> Command {
        for (key, _) in env::vars_os() {
            if key
                .to_string_lossy()
                .to_ascii_uppercase()
                .starts_with("RLLM_")
            {
                cmd.env_remove(key);
            }
        }
        cmd
    }

    fn python() -> Command {
        let mut cmd = clean(Command::new(if cfg!(windows) {
            "python"
        } else {
            "python3"
        }));
        cmd.current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/target/ref"))
            .env("RLLM_SIZE", "dry")
            .env("NO_PROXY", "127.0.0.1")
            .env("PYTHONUNBUFFERED", "1")
            .env_remove("PYTHONOPTIMIZE")
            .arg("-B");
        cmd
    }

    // Use the soak's own quiet window, ask, and pair_evidence. Its watch and request
    // logs also let us check the two usage counts and the cut against the server.
    const SOAK: &str = r#"
import json, sys
from pathlib import Path
from types import SimpleNamespace
import soak

url, prompts, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
prompt = json.loads(prompts.read_text())["long"]
(out / "soak.json").write_text(json.dumps(dict(long=dict(long=prompt), batch=[])))
load = soak.Load(SimpleNamespace(url=url, dir=out, cases=out, dry=True, expect="live",
                                 scale=1, seed=4729, watch_every=1))
outcome = load.watch_once(1, 1, soak.now())
watch = json.loads(load.watch.path.read_text(encoding="utf-8"))
print("SOAK pair", outcome, watch["why"])
lines = load.requests.path.read_text(encoding="utf-8").splitlines()
assert len(lines) == 2
for line in lines:
    r = json.loads(line)
    print("SOAK", r["kind"], r["status"], r["events"], r["done"], r["error"], r["reported"], r["tokens"])
    assert r["events"] == r["tokens"] == 128 and r["reported"] == len(prompt)
    assert r["done"] and r["error"] is None
assert outcome == "ok"

before = soak.idle_metrics(url)
cut = load.send("cancel", "read", soak.variant(prompt, "cancel", 0), 128, temperature=0, cut_s=.05)
assert cut["status"] == 200 and cut["cancelled"] and not cut["done"], cut
after = soak.idle_metrics(url)
assert soak.idle(after)
delta = soak.delta(before, after)
print("SOAK cut", soak.show(delta))
assert delta.get(soak.passed("cancelled"), 0) + delta.get(("rllm:front_prompts_total", ()), 0) == 1
"#;

    fn judges(server: &Server, dir: &Path, set: usize) -> bool {
        let url = format!("http://{}", server.at);
        let prompts = dir.parent().unwrap().join("prompts.json");
        assert_eq!(front_state(server), "live");
        assert!(server.get("/metrics").body.contains(&format!(
            "rllm:front_info{{uuid=\"{}\",layers=\"{}\"}} 1",
            same_card().uuid,
            front::LAYERS
        )));
        let poke = python()
            .args(["poke.py", "run", &url])
            .arg(&prompts)
            .args(["--cases", SETS[set], "--log"])
            .arg(dir.join("server.log"))
            .arg("--out")
            .arg(dir)
            .args(["--revive-s", "90", "--hang-ms", "50000"])
            .status()
            .unwrap();
        // The cases start with an empty prefix cache. The soak keeps the first answer's prefix.
        if set == SETS.len() - 1 {
            let before = quiet(server);
            let cancelled = server.metric("rllm:requests_cancelled_total");
            let finished = server.metric("rllm:requests_finished_total");
            let ok = python()
                .args(["-c", SOAK, &url])
                .arg(&prompts)
                .arg(dir)
                .status()
                .unwrap();
            assert!(ok.success());
            assert_eq!(counted(&quiet(server)) - counted(&before), 3.);
            assert_eq!(
                server.metric("rllm:requests_cancelled_total"),
                cancelled + 1
            );
            assert_eq!(server.metric("rllm:requests_finished_total"), finished + 2);
            assert_eq!(server.metric("rllm:requests_failed_total"), 0);
        }
        poke.success()
    }

    #[test]
    #[ignore = "requires CUDA, NVRTC and python; waits for real revivals"]
    fn gpu_the_judges_of_the_target_read_the_real_server() {
        // The child runs this same test with stderr going straight to the server log.
        const CHILD: &str = "GPU_JUDGES_SET";
        if let Ok(set) = env::var(CHILD) {
            let set = set.parse::<usize>().unwrap();
            let flags = Flags::default();
            let up = Up {
                revive: Some(rllm_runtime::model::REVIVE_FIRST),
                keep: true,
            };
            // Room for the busy request (40 + 30000) beside every long prompt.
            let context = 16 * BLOCK;
            let server = serve_said(context, 2 * context, picked(&flags), flags, up, None);
            let ok = judges(&server, &env::current_dir().unwrap(), set);
            server.stop();
            assert!(ok, "poke.py missed in p{}", set + 1);
            return;
        }

        let root =
            Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("judges-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let made = python()
            .args(["poke.py", "prompts"])
            .arg(root.join("prompts.json"))
            .arg("--synthetic")
            .status()
            .unwrap();
        assert!(made.success());
        let mut failed = Vec::new();
        for (set, cases) in SETS.iter().enumerate() {
            let dir = root.join(format!("p{}", set + 1));
            fs::create_dir(&dir).unwrap();
            let log = dir.join("server.log");
            let status = clean(Command::new(env::current_exe().unwrap()))
                .current_dir(&dir)
                .env(CHILD, set.to_string())
                .env("TMP", &dir)
                .env("TEMP", &dir)
                .env("TMPDIR", &dir)
                .stderr(fs::File::create(&log).unwrap())
                .args([
                    "--ignored",
                    "--nocapture",
                    "--exact",
                    "revive::gpu_the_judges_of_the_target_read_the_real_server",
                ])
                .status()
                .unwrap();
            let log = fs::read_to_string(log).unwrap();
            // A renamed test can make --exact run no test and still succeed.
            let rows = fs::read_to_string(dir.join("poke-cases.jsonl")).unwrap_or_default();
            if !status.success() || rows.lines().count() != cases.split(',').count() {
                eprint!("{log}");
                failed.push(set + 1);
            } else {
                for line in log.lines().filter(|line| line.starts_with("front poke:")) {
                    println!("{line}");
                }
            }
        }
        fs::remove_dir_all(root).unwrap();
        assert!(failed.is_empty(), "the judges missed in sets {failed:?}");
    }

    /// Every counter of the front in `/metrics`, by its line without the value.
    fn counters(server: &Server) -> BTreeMap<String, f64> {
        let text = server.get("/metrics").body;
        let counter = |l: &&str| {
            l.starts_with("rllm:front_") && l.split(['{', ' ']).next().unwrap().ends_with("_total")
        };
        text.lines()
            .filter(counter)
            .map(|l| {
                let (name, value) = l.rsplit_once(' ').unwrap();
                (name.to_string(), value.parse().unwrap())
            })
            .collect()
    }

    /// The value of the counter `name`, of the reason `why` if any.
    fn of(c: &BTreeMap<String, f64>, name: &str, why: Option<&str>) -> f64 {
        let found = c.iter().find(|(line, _)| {
            line.starts_with(&format!("rllm:{name}{{"))
                && why.is_none_or(|why| line.contains(&format!("why=\"{why}\"")))
        });
        *found
            .unwrap_or_else(|| panic!("no {name} {why:?} in {c:?}"))
            .1
    }

    /// Prompts that the counters counted: through the front, and by every reason not.
    fn counted(c: &BTreeMap<String, f64>) -> f64 {
        let reasons: f64 = c
            .iter()
            .filter(|(line, _)| line.starts_with("rllm:front_passed_by_total{"))
            .map(|(_, v)| v)
            .sum();
        of(c, "front_prompts_total", None) + reasons
    }

    /// What grew from `before` to `after`, by counter; no counter of the front went down.
    fn grown(
        before: &BTreeMap<String, f64>,
        after: &BTreeMap<String, f64>,
        case: &str,
    ) -> BTreeMap<String, f64> {
        let mut grew = BTreeMap::new();
        for (line, was) in before {
            let is = after[line];
            assert!(is >= *was, "{case}: {line} went from {was} to {is}");
            if is > *was {
                let name = line.split('{').next().unwrap().trim_start_matches("rllm:");
                let why = line
                    .split("why=\"")
                    .nth(1)
                    .map(|w| w.split('"').next().unwrap());
                let name = why.map_or(name.to_string(), |why| format!("{name}.{why}"));
                grew.insert(name, is - was);
            }
        }
        grew
    }

    /// What `/health` and `/metrics` say of the front every few milliseconds, as it changes: the
    /// label of `/health`, the one of `rllm:front_state` at 1, and `rllm:front_up`.
    struct Watch {
        stop: Arc<AtomicBool>,
        thread: std::thread::JoinHandle<Vec<(String, String, u64)>>,
    }

    impl Watch {
        fn start(at: SocketAddr) -> Self {
            let stop = Arc::new(AtomicBool::new(false));
            let stopped = stop.clone();
            let thread = std::thread::spawn(move || {
                let mut seen: Vec<(String, String, u64)> = Vec::new();
                let metrics = || {
                    let text = receive(send(at, "GET", "/metrics", &[], "")).body;
                    let line = |l: &&str| l.starts_with("rllm:front_state{") && l.ends_with(" 1");
                    let on: Vec<&str> = text.lines().filter(line).collect();
                    assert_eq!(on.len(), 1, "{text}");
                    let state = on[0].split("state=\"").nth(1).unwrap();
                    let state = state.split('"').next().unwrap().to_string();
                    let up = text
                        .lines()
                        .find(|l| l.starts_with("rllm:front_up{"))
                        .unwrap();
                    let up: u64 = up.rsplit(' ').next().unwrap().parse().unwrap();
                    assert_eq!(up, u64::from(state == "live"), "{text}");
                    (state, up)
                };
                // A sample taken once the test said stop ends the watch: it saw what the test
                // waited for.
                loop {
                    let last = stopped.load(Relaxed);
                    // `/health` between two reads of `/metrics` that agree: the label of a moment.
                    let before = metrics();
                    let health = receive(send(at, "GET", "/health", &[], ""));
                    assert_eq!(health.status, 200);
                    let health = health.json()["front"].as_str().unwrap().to_string();
                    let (state, up) = metrics();
                    if before == (state.clone(), up) {
                        let now = (health, state, up);
                        if seen.last() != Some(&now) {
                            seen.push(now);
                        }
                    }
                    if last {
                        break seen;
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
            });
            Self { stop, thread }
        }

        fn stop(self) -> Vec<(String, String, u64)> {
            self.stop.store(true, Relaxed);
            self.thread.join().unwrap()
        }
    }

    /// `seen` went through `labels` in this order, `/health` said what `/metrics` said at every
    /// sample, and the front was up only while live.
    fn went_through(seen: &[(String, String, u64)], labels: &[&str], case: &str) {
        for (health, state, up) in seen {
            assert_eq!(
                health, state,
                "{case}: /health and /metrics differ: {seen:?}"
            );
            assert_eq!(
                *up,
                u64::from(state == "live"),
                "{case}: front_up: {seen:?}"
            );
        }
        let mut left = labels.iter().peekable();
        for (_, state, _) in seen {
            if left.peek().is_some_and(|l| **l == state.as_str()) {
                left.next();
            }
        }
        assert!(left.peek().is_none(), "{case}: not {labels:?} in {seen:?}");
    }

    /// Waits until nothing runs or waits, the KV of the band is back, and the counters of the front
    /// stay as they are for a moment: a quiet server. Only then do the prompts through the front
    /// and every reason add up.
    fn quiet(server: &Server) -> BTreeMap<String, f64> {
        server.wait("quiet", |s| {
            // `rllm:front_kv_pages_used` is what the band had mapped at its last answer: not 0.
            let idle = s.running() == 0 && s.waiting() == 0;
            if !(idle && s.metric("rllm:kv_pages_used") == 0) {
                return false;
            }
            let before = counters(s);
            std::thread::sleep(Duration::from_millis(300));
            counters(s) == before
        });
        counters(server)
    }

    /// The answer of a request with `x-rllm-poke: value`, as it came: its status and its body.
    #[cfg(feature = "testing")]
    fn poked(server: &Server, prompt: &[u32], count: usize, value: &str) -> common::Response {
        let body = json!({"model": MODEL, "prompt": prompt, "max_tokens": count, "ignore_eos": true,
                      "temperature": 0, "stream": true});
        receive(send(
            server.at,
            "POST",
            TEXT,
            &[("x-rllm-poke", value)],
            &body.to_string(),
        ))
    }

    /// Measure an ordinary step that reads a chunk, then every token gap
    /// from before the kill through the first token after the front is live.
    fn decoding_through_revival(server: &Server, long: &[u32], want: &Greedy) {
        use rllm_runtime::model::WARM_UP_TIMEOUT;
        let body = json!({"model": MODEL, "prompt": prompt(7, 100), "max_tokens": 8000,
            "ignore_eos": true, "temperature": 0, "stream": true});
        let decoding = server.open(TEXT, &body);
        let (send_time, times) = mpsc::channel();
        let reader = std::thread::spawn(move || {
            for line in decoding.lines() {
                let line = line.unwrap();
                if line.starts_with("data: ")
                    && line.contains("\"text\":\"")
                    && send_time.send(Instant::now()).is_err()
                {
                    return;
                }
            }
        });
        let mut last = times.recv().unwrap();
        let mut through = |until: Instant| {
            let mut longest = Duration::ZERO;
            while last < until {
                let next = times.recv().expect("the decoder ended during revival");
                longest = longest.max(next - last);
                last = next;
            }
            longest
        };
        let off = greedy(server, long, 1, &[("x-rllm-front", "off")]);
        let step = through(Instant::now());
        assert_eq!(off.tokens[0], want.tokens[0]);
        let revives = server.metric("rllm:front_revives_total");
        let killed = greedy(server, long, 16, &[("x-rllm-poke", "kill:1")]);
        assert_eq!(killed.tokens[0], want.tokens[0]);
        server.wait("live during decoding", |s| {
            s.metric("rllm:front_revives_total") == revives + 1 && said_of_the_front(s).0 == "live"
        });
        let gap = through(Instant::now());
        let limit = WARM_UP_TIMEOUT + 2 * step;
        println!("REVIVE HTTP gap {gap:?}, W {WARM_UP_TIMEOUT:?}, step {step:?}, limit {limit:?}");
        drop(times);
        reader.join().unwrap();
        assert!(gap <= limit, "{gap:?} > {limit:?}");
    }

    /// Through the server: a band killed by `x-rllm-poke` comes back as `rllm-server` brings it
    /// back, twice. `/health` and `rllm:front_state` go from `dead` through `reviving` to `live`
    /// and say the same; `front_up` is 0 in the gap. The prompt of the band that died answers as on
    /// one card; one sent in the gap counts `dead` or `reviving`, or waits for the new front. The
    /// next long prompt goes through the new front (one prompt more through it, its tokens all),
    /// bit for bit. No counter goes down, no request fails, and once quiet the prompts through the
    /// front and every reason add up to the requests sent.
    #[cfg(feature = "testing")]
    #[test]
    #[ignore = "requires CUDA with 12 GB free, and NVRTC"]
    fn gpu_a_front_killed_through_the_server_comes_back_and_pipes_again() {
        const COUNT: usize = 16;
        let long = prompt(5, 3 * BLOCK + 3);
        let up = Up {
            revive: Some(Duration::from_secs(2)),
            ..Up::default()
        };
        let server = serve_front_as(4 * BLOCK + 64, front::TIMEOUT, None, up);
        assert!(
            server
                .get("/metrics")
                .body
                .lines()
                .any(|l| l == "rllm:front_info{uuid=\"GPU-the-same-card\",layers=\"10\"} 1")
        );
        let want = greedy(&server, &long, COUNT, &[("x-rllm-front", "off")]);
        assert!(want.len() > COUNT, "{want:?}");
        let mut sent = 1;
        let start = quiet(&server);
        assert_eq!(counted(&start), 1.);
        for round in 1..=2 {
            let case = format!("round {round}");
            assert_eq!(said_of_the_front(&server), ("live".into(), "live".into()));
            let before = quiet(&server);
            let watch = Watch::start(server.at);
            let killed = greedy(&server, &long, COUNT, &[("x-rllm-poke", "kill:1")]);
            sent += 1;
            assert_eq!(killed, want, "{case}: the prompt of the band that died");
            server.wait("a try", |s| said_of_the_front(s).0 == "reviving");
            let gap = counters(&server);
            let in_gap = greedy(&server, &long, COUNT, &[]);
            sent += 1;
            assert_eq!(in_gap, want, "{case}: the prompt of the gap");
            server.wait("live again", |s| said_of_the_front(s).0 == "live");
            let seen = watch.stop();
            went_through(&seen, &["live", "dead", "reviving", "live"], &case);
            let back = quiet(&server);
            let grew = grown(&before, &back, &case);
            let gap = grown(&gap, &back, &case);
            println!(
                "REVIVE SERVER {case}: the states {seen:?}; grew {grew:?}; the gap prompt {gap:?}"
            );
            for name in [
                "front_deaths_total",
                "front_revive_tries_total",
                "front_revives_total",
            ] {
                assert_eq!(grew.get(name), Some(&1.), "{case}: {name}: {grew:?}");
            }
            let in_gap_went = [
                "front_passed_by_total.reviving",
                "front_passed_by_total.dead",
            ]
            .iter()
            .chain(&["front_prompts_total"])
            .filter(|name| gap.contains_key(**name))
            .count();
            assert_eq!(in_gap_went, 1, "{case}: the prompt of the gap: {gap:?}");
            // The next long prompt, through the new front.
            let piped = greedy(&server, &long, COUNT, &[]);
            sent += 1;
            assert_eq!(piped, want, "{case}: through the front that came back");
            let after = quiet(&server);
            let grew = grown(&back, &after, &case);
            let tokens = long.len() as f64;
            assert_eq!(
                grew.get("front_prompts_total"),
                Some(&1.),
                "{case}: {grew:?}"
            );
            assert_eq!(
                grew.get("front_tokens_total"),
                Some(&tokens),
                "{case}: {grew:?}"
            );
            assert!(
                !grew.keys().any(|k| k.starts_with("front_passed_by")),
                "{case}: {grew:?}"
            );
            assert_eq!(counted(&after), f64::from(sent), "{case}: {after:?}");
            assert_eq!(server.metric("rllm:requests_failed_total"), 0, "{case}");
            println!("REVIVE SERVER {case} OK: {sent} requests, all counted once");
        }
        decoding_through_revival(&server, &long, &want);
        sent += 3;
        let after = quiet(&server);
        assert_eq!(counted(&after), f64::from(sent));
        assert_eq!(server.metric("rllm:requests_failed_total"), 0);
        grown(&start, &counters(&server), "the whole test");
        server.stop();
    }

    /// The build with `testing`, on the real runtime: every value of `x-rllm-poke` makes its fault
    /// inside the loop of the server. `kill:<n>` and `hang:<ms>` answer as `X-Rllm-Front: off` and
    /// the front comes back; `cancel:<n>` ends the request after n chunks through the front, which
    /// stays live; `revive-load-fails` and `revive-warm-up-fails` fail the next try, and the one
    /// after brings the front back. No request fails.
    ///
    /// Also: whatever way a request ends (an answer, a cancel by the server, a client that leaves
    /// while its prompt reads, a fault), no prompt is left on its way: a band killed after it comes
    /// back, which it only does between prompts.
    #[cfg(feature = "testing")]
    #[test]
    #[ignore = "requires CUDA with 12 GB free, and NVRTC"]
    fn gpu_every_poke_of_the_header_makes_its_fault_on_the_card() {
        const COUNT: usize = 16;
        let long = prompt(5, 3 * BLOCK + 3);
        let up = Up {
            revive: Some(Duration::from_secs(2)),
            ..Up::default()
        };
        let server = serve_front_as(4 * BLOCK + 64, Duration::from_secs(2), None, up);
        let want = greedy(&server, &long, COUNT, &[("x-rllm-front", "off")]);
        assert!(want.len() > COUNT, "{want:?}");
        let mut sent = 1;
        let kill_and_back = |server: &Server, case: &str| {
            let before = quiet(server);
            let killed = greedy(server, &long, COUNT, &[("x-rllm-poke", "kill:1")]);
            assert_eq!(killed, want, "{case}: killed after it");
            server.wait("live again", |s| said_of_the_front(s).0 == "live");
            let grew = grown(&before, &quiet(server), case);
            assert_eq!(
                grew.get("front_revives_total"),
                Some(&1.),
                "{case}: {grew:?}"
            );
            println!("POKE {case}: a kill after it came back: {grew:?}");
        };

        for value in ["kill:1", "kill:2", "hang:15000"] {
            let before = quiet(&server);
            let watch = Watch::start(server.at);
            let got = greedy(&server, &long, COUNT, &[("x-rllm-poke", value)]);
            sent += 1;
            assert_eq!(got, want, "{value}");
            if value.starts_with("hang") {
                server.wait("the hang", |s| {
                    s.metric("rllm:front_hangs_total")
                        == of(&before, "front_hangs_total", None) as u64 + 1
                });
            }
            server.wait("live again", |s| said_of_the_front(s).0 == "live");
            let seen = watch.stop();
            // The band that hangs says "opened" and then nothing: silent for the whole deadline of
            // the call, it is dead, and its prompt reads on one card. Its reader does not stop when
            // told to: `hung` after the hang, without a try, until it ends at the end of the hang;
            // the backoff counts from the death, so the try comes at once then.
            let labels: &[&str] = match value.starts_with("hang") {
                true => &["live", "dead", "hung", "reviving", "live"],
                false => &["live", "dead", "reviving", "live"],
            };
            went_through(&seen, labels, value);
            let grew = grown(&before, &quiet(&server), value);
            println!("POKE {value}: {seen:?}; {grew:?}");
            assert_eq!(
                grew.get("front_deaths_total"),
                Some(&1.),
                "{value}: {grew:?}"
            );
            assert_eq!(
                grew.get("front_revives_total"),
                Some(&1.),
                "{value}: {grew:?}"
            );
            if let Some(chunk) = value.strip_prefix("kill:") {
                let chunk: usize = chunk.parse().unwrap();
                assert_eq!(
                    grew.get("front_tokens_total"),
                    Some(&((chunk * BLOCK) as f64)),
                    "{value}: {grew:?}"
                );
            }
            let hangs = u64::from(value.starts_with("hang"));
            assert_eq!(
                grew.get("front_hangs_total").copied().unwrap_or(0.) as u64,
                hangs,
                "{value}: {grew:?}"
            );
        }

        for chunks in 1..=3 {
            let value = format!("cancel:{chunks}");
            let before = quiet(&server);
            let cancelled = server.metric("rllm:requests_cancelled_total");
            let reply = poked(&server, &long, COUNT, &value);
            sent += 1;
            assert!(
                reply.body.contains("x-rllm-poke"),
                "{value}: {} {}",
                reply.status,
                reply.body
            );
            let after = quiet(&server);
            assert_eq!(
                server.metric("rllm:requests_cancelled_total"),
                cancelled + 1
            );
            assert_eq!(said_of_the_front(&server).0, "live", "{value}");
            let grew = grown(&before, &after, &value);
            assert_eq!(counted(&after) - counted(&before), 1., "{value}: {grew:?}");
            assert_eq!(
                grew.get("front_tokens_total"),
                Some(&((chunks * BLOCK) as f64)),
                "{value}: {grew:?}"
            );
            println!("POKE {value}: {} {grew:?}", reply.status);
            kill_and_back(&server, &format!("after {value}"));
            sent += 1;
        }

        // A client that leaves while its prompt reads through the front.
        let before = quiet(&server);
        let cancelled = server.metric("rllm:requests_cancelled_total");
        let request = server.open(TEXT, &ask(&long, COUNT));
        server.wait("its prompt on its way", |s| {
            s.metric("rllm:kv_pages_used") > 30
        });
        drop(request);
        sent += 1;
        let after = quiet(&server);
        assert_eq!(
            server.metric("rllm:requests_cancelled_total"),
            cancelled + 1,
            "it ended before the client left"
        );
        let grew = grown(&before, &after, "a client that left");
        assert_eq!(counted(&after) - counted(&before), 1., "{grew:?}");
        println!("POKE a client that left while its prompt read: {grew:?}");
        kill_and_back(&server, "after a client that left");
        sent += 1;

        for value in ["revive-load-fails", "revive-warm-up-fails"] {
            let short = prompt(6, 100);
            let before = quiet(&server);
            let reply = poked(&server, &short, 4, value);
            sent += 1;
            assert_eq!(reply.status, 200, "{value}: {}", reply.body);
            let watch = Watch::start(server.at);
            let killed = greedy(&server, &long, COUNT, &[("x-rllm-poke", "kill:1")]);
            sent += 1;
            assert_eq!(killed, want, "{value}");
            server.wait("live again", |s| {
                said_of_the_front(s).0 == "live"
                    && s.metric("rllm:front_revive_tries_total")
                        >= of(&before, "front_revive_tries_total", None) as u64 + 2
            });
            let seen = watch.stop();
            // A load that a test fails fails at once, before the try says `reviving`.
            let labels: &[&str] = match value {
                "revive-load-fails" => &["live", "dead", "reviving", "live"],
                _ => &["live", "dead", "reviving", "dead", "reviving", "live"],
            };
            went_through(&seen, labels, value);
            let grew = grown(&before, &quiet(&server), value);
            println!("POKE {value}: {seen:?}; {grew:?}");
            assert_eq!(
                grew.get("front_revive_tries_total"),
                Some(&2.),
                "{value}: {grew:?}"
            );
            assert_eq!(
                grew.get("front_revives_total"),
                Some(&1.),
                "{value}: {grew:?}"
            );
        }

        let before = quiet(&server);
        let piped = greedy(&server, &long, COUNT, &[]);
        sent += 1;
        assert_eq!(piped, want);
        let after = quiet(&server);
        let grew = grown(&before, &after, "the last");
        assert_eq!(grew.get("front_prompts_total"), Some(&1.), "{grew:?}");
        assert_eq!(
            grew.get("front_tokens_total"),
            Some(&(long.len() as f64)),
            "{grew:?}"
        );
        assert_eq!(counted(&after), f64::from(sent), "{after:?}");
        assert_eq!(server.metric("rllm:requests_failed_total"), 0);
        println!("POKE OK: {sent} requests, all counted once");
        server.stop();
    }

    /// `cancel:seed` on the real runtime: a prompt that restores two blocks from the kept prefixes
    /// and seeds the band with them. With the default deadline cancel once the band is seeding,
    /// before the first wait. With a deadline above SEED_SLOW keep the delayed control: the cancel
    /// due at two seconds reaches the engine after the seed. Both leave the front live and able to
    /// seed the next prompt.
    #[cfg(feature = "testing")]
    #[test]
    #[ignore = "requires CUDA with 12 GB free, and NVRTC"]
    fn gpu_a_cancel_in_the_seed_of_the_band_comes_when_the_engine_thread_hears_it() {
        use rllm_server::served::SEED_SLOW;
        const COUNT: usize = 8;
        let first = prompt(11, 2 * BLOCK + 1);
        let later = |seed: u64| -> Vec<u32> {
            let mut later = first[..2 * BLOCK].to_vec();
            later.extend(prompt(seed, 6 * BLOCK + 3));
            later
        };
        let up = Up {
            revive: Some(Duration::from_secs(600)),
            keep: true,
        };
        for deadline in [Duration::from_secs(1), SEED_SLOW + Duration::from_secs(2)] {
            let case = format!("deadline {deadline:?}");
            let (left, heard) = mpsc::channel();
            let server = serve_front_as(9 * BLOCK, deadline, Some(Poke::SeedLeft(left)), up);
            let kept = |s: &Server| s.metric("rllm:prefix_cache_blocks");
            greedy(&server, &first, 4, &[]);
            server.wait("the blocks of the first", |s| kept(s) == 2);
            let before = quiet(&server);
            let cancelled = server.metric("rllm:requests_cancelled_total");
            let hits = server.metric("rllm:prefix_cache_hits_total");
            let sent = Instant::now();
            let reply = poked(&server, &later(12), COUNT, "cancel:seed");
            let took = sent.elapsed();
            let after = quiet(&server);
            assert_eq!(
                server.metric("rllm:prefix_cache_hits_total"),
                hits + 1,
                "{case}: no seed without a hit"
            );
            let grew = grown(&before, &after, &case);
            println!(
                "CANCEL SEED {case}: the request ended {took:?} after it was sent (the seed takes \
             {SEED_SLOW:?}, the cancel is due {}): {} {}; grew {grew:?}",
                if deadline <= SEED_SLOW {
                    "when the seed starts".to_string()
                } else {
                    format!("at {:?}", SEED_SLOW / 2)
                },
                reply.status,
                reply.body.lines().last().unwrap_or_default()
            );
            assert!(reply.body.contains("x-rllm-poke"), "{case}: {}", reply.body);
            assert_eq!(
                server.metric("rllm:requests_cancelled_total"),
                cancelled + 1
            );
            assert_eq!(counted(&after) - counted(&before), 1., "{case}: {grew:?}");
            assert_eq!(said_of_the_front(&server).0, "live", "{case}");
            if deadline < SEED_SLOW / 2 {
                assert_eq!(
                    heard.recv_timeout(deadline),
                    Ok(()),
                    "{case}: the band did not leave a seed in progress"
                );
                assert_eq!(
                    grew.get("front_passed_by_total.cancelled"),
                    Some(&1.),
                    "{grew:?}"
                );
                assert_eq!(
                    grew.get("front_passed_by_tokens_total.cancelled"),
                    Some(&((6 * BLOCK + 3) as f64))
                );
                for name in [
                    "front_fell_back_total",
                    "front_prompts_total",
                    "front_seeded_tokens_total",
                    "front_tokens_total",
                    "front_waits_total",
                ] {
                    assert!(!grew.contains_key(name), "{case}: {grew:?}");
                }
                assert!(
                    took < SEED_SLOW,
                    "{case}: the cancel came after the seed: {took:?}"
                );
            } else {
                assert_eq!(heard.try_recv(), Err(mpsc::TryRecvError::Empty), "{case}");
                assert!(
                    took >= SEED_SLOW,
                    "{case}: the cancel came in the seed: {took:?}"
                );
            }
            // The front seeds the next one and reads it through.
            let before = quiet(&server);
            assert!(!greedy(&server, &later(13), COUNT, &[]).is_empty());
            let grew = grown(&before, &quiet(&server), &case);
            assert_eq!(
                grew.get("front_prompts_total"),
                Some(&1.),
                "{case}: {grew:?}"
            );
            assert_eq!(
                grew.get("front_seeded_tokens_total"),
                Some(&((2 * BLOCK) as f64)),
                "{case}: {grew:?}"
            );
            assert_eq!(server.metric("rllm:requests_failed_total"), 0, "{case}");
            server.stop();
        }
    }
}
