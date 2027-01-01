//! `--read-order between` over HTTP, with the scripted model: a short prompt that comes while a long
//! one is being read is read between two chunks of it. What it answers, who may, what `/metrics`
//! says, and what happens when a client leaves in the middle.
#[allow(dead_code)]
mod common;

use common::*;
use rllm_runtime::{engine::ReadOrder, model::FrontTurn};
use rllm_server::scripted::{FakeFront, Scripted};
use serde_json::{Value, json};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering::Relaxed},
    },
    time::Duration,
};

const CHUNK: usize = 2048;
/// Tokens of the long prompt. Others may cost it a quarter of its 24 chunks.
const LONG: usize = 24 * CHUNK;
const SHORT: usize = 100;
/// How long each chunk takes: the long prompt 3.6 s, in which the short one has to come.
const READ: Duration = Duration::from_millis(150);
/// Where more has to happen while the long prompt is read. A client that leaves in the middle has to
/// be seen before the last chunk of [`HALFWAY`]: 3 s after the first one. [`Scripted::quick`] saves
/// the rest of the time.
const SLOW: Duration = Duration::from_secs(1);
const HALFWAY: usize = 5 * CHUNK;
/// What the first request that starts is told, and what every later one.
const FIRST: &str = "Đây là câu trả lời cho đề dài.";
const LATER: &str = "And this is what the short one gets.";

fn setup(order: ReadOrder, answer: &'static str) -> Setup {
    Setup {
        answer,
        sessions: 4,
        context: 60_000,
        order,
        constrain: true,
        extras: Some(4),
        ..Setup::default()
    }
}

/// A server with a second card that it pretends to have, on which the long prompt is read.
fn start(order: ReadOrder, tune: impl FnOnce(&mut Scripted) + Send + 'static) -> Server {
    Server::start(setup(order, FIRST), move |m| {
        m.then(&tokenizer(), LATER);
        m.front = Some(FakeFront::new(10));
        m.read_time = READ;
        // An answer without a form comes in one step after its first token.
        m.slice = 64;
        tune(m);
    })
}

fn prompt(len: usize) -> Value {
    json!({"model": MODEL, "prompt": vec![65; len], "max_tokens": 200, "stream": true})
}

/// The answer to `body` from a server that has nothing else to do and says `answer`.
fn alone(answer: &'static str, path: &str, body: &Value) -> Response {
    let server = Server::start(setup(ReadOrder::Arrival, answer), |_| {});
    let reply = server.post(path, body);
    server.stop();
    reply
}

/// That two replies say the same, whatever slices they came in.
fn same(got: &Response, want: &Response) {
    assert_eq!(said(got).0, said(want).0);
}

fn labelled(server: &Server, name: &str, label: &str) -> u64 {
    let text = server.get("/metrics").body;
    let line = text
        .lines()
        .find(|l| l.starts_with(&format!("rllm:{name}{{")) && l.contains(&format!(",{label}}}")));
    let line = line.unwrap_or_else(|| panic!("no {name} {label} in\n{text}"));
    let value: f64 = line.rsplit(' ').next().unwrap().parse().unwrap();
    value as u64
}
/// Requests that went through a stage so far: `open`, `first_token`.
fn stage(server: &Server, stage: &str) -> u64 {
    let label = format!("stage=\"{stage}\"");
    labelled(server, "request_stage_seconds_count", &label)
}
/// Prompts that the front did not get for `why`, and their tokens.
fn passed(server: &Server, why: &str) -> [u64; 2] {
    let label = format!("why=\"{why}\"");
    ["front_passed_by_total", "front_passed_by_tokens_total"]
        .map(|name| labelled(server, name, &label))
}
fn between(server: &Server) -> u64 {
    server.metric("rllm:prompts_read_between_total")
}
fn ahead(server: &Server) -> u64 {
    server.metric("rllm:prompts_read_ahead_total")
}
fn enabled(server: &Server) -> u64 {
    server.metric("rllm:read_between_enabled")
}

/// Rounds that answers drew ahead of a chunk so far, and the tokens of an answer that may be.
fn answered_ahead(server: &Server) -> [u64; 2] {
    [
        "rllm:between_answer_rounds_total",
        "rllm:between_answer_tokens",
    ]
    .map(|n| server.metric(n))
}

/// Sends a short prompt, which fails.
fn fails(server: &Server) {
    let mut short = prompt(SHORT);
    short["stream"] = json!(false);
    assert_eq!(server.post(TEXT, &short).status, 500);
}
fn ends_after_three(server: Server) {
    let why = server.ended();
    let said = "the model failed 3 times in a row: the script ends in an error";
    assert!(why.contains(said), "{why}");
}

/// As [`start`] with [`SLOW`] chunks, until the flag is set.
fn start_slow(tune: impl FnOnce(&mut Scripted) + Send + 'static) -> (Server, Arc<AtomicBool>) {
    let quick = Arc::new(AtomicBool::new(false));
    let theirs = quick.clone();
    let server = start(ReadOrder::Between, move |m| {
        m.read_time = SLOW;
        m.quick = theirs;
        tune(m);
    });
    (server, quick)
}

/// Sends the long prompt, and returns once its first chunk is being read.
fn long(server: &Server) -> std::io::BufReader<std::net::TcpStream> {
    let long = server.open(TEXT, &prompt(LONG));
    server.wait("the long one is read", |s| stage(s, "open") == 1);
    long
}

/// The short prompt has its first token before the long one only with `between`, both answers are
/// what they are alone, and the counters say which it was.
#[test]
fn a_short_prompt_is_read_between_two_chunks_of_a_long_one() {
    let want = [
        alone(FIRST, TEXT, &prompt(LONG)),
        alone(LATER, TEXT, &prompt(SHORT)),
    ];
    for (order, went) in [
        (ReadOrder::Between, 1),
        (ReadOrder::Short, 0),
        (ReadOrder::Arrival, 0),
    ] {
        let server = start(order, |_| {});
        let first = long(&server);
        let short = receive(server.open(TEXT, &prompt(SHORT)));
        // First tokens once the short answer is complete: its own, and that of the long one.
        assert_eq!(stage(&server, "first_token"), 2 - went, "{order:?}");
        same(&receive(first), &want[0]);
        same(&short, &want[1]);

        assert_eq!((between(&server), ahead(&server)), (went, 0), "{order:?}");
        assert_eq!(enabled(&server), went, "{order:?}");
        let held_up = server.number("rllm:prompt_held_up_seconds_max").unwrap();
        assert_eq!(held_up >= READ.as_secs_f64(), went == 1, "{held_up}");
        // The long one is on the front, and the short one is not, for a reason of its own.
        assert_eq!(server.metric("rllm:front_prompts_total"), 1);
        let one = [1, SHORT as u64];
        let (yes, no) = if went == 1 {
            ("between", "short")
        } else {
            ("short", "between")
        };
        assert_eq!((passed(&server, yes), passed(&server, no)), (one, [0, 0]));
        server.stop();
    }
}

/// Drawn token by token, the short answer goes ahead of the next chunks of the long prompt, unless it
/// may not or its prompt was not read between. It says the same in any case.
#[test]
fn the_first_tokens_of_a_short_answer_go_ahead_of_the_next_chunk() {
    let want = [
        alone(FIRST, TEXT, &prompt(LONG)),
        alone(LATER, TEXT, &prompt(SHORT)),
    ];
    // The tokens that may, what the server says of them, and the most rounds that come. One round
    // comes before each chunk in any case: of three tokens the read draws one, that round the next,
    // and the third is left to a further one.
    for (order, tokens, says, most) in [
        (ReadOrder::Between, 256, 256, 48),
        (ReadOrder::Between, 3, 3, 1),
        (ReadOrder::Between, 0, 0, 0),
        (ReadOrder::Short, 256, 0, 0),
    ] {
        let case = format!("{order:?} {tokens}");
        let setup = Setup {
            between_answer: tokens,
            ..setup(order, FIRST)
        };
        let server = Server::start(setup, |m| {
            m.then(&tokenizer(), LATER);
            m.front = Some(FakeFront::new(10));
            m.read_time = READ;
        });
        let first = long(&server);
        let short = receive(server.open(TEXT, &prompt(SHORT)));
        same(&short, &want[1]);
        same(&receive(first), &want[0]);
        assert_eq!(between(&server), u64::from(order == ReadOrder::Between));
        let [rounds, now] = answered_ahead(&server);
        assert_eq!(now, says, "{case}");
        assert!(
            rounds <= most && (rounds > 0) == (most > 0),
            "{case}: {rounds}"
        );
        server.stop();
    }
}

/// It passes a long one that waits as well, and counts in both numbers. The one that waits is not
/// short beside the one that is read, so it does not go between itself.
#[test]
fn a_prompt_between_also_passes_those_that_wait() {
    let server = start(ReadOrder::Between, |_| {});
    let first = long(&server);
    let second = server.open(TEXT, &prompt(9 * CHUNK));
    server.wait("one waits", |s| s.waiting() == 1);
    let short = receive(server.open(TEXT, &prompt(SHORT)));
    assert_eq!(short.status, 200);
    assert_eq!(stage(&server, "first_token"), 1);
    assert_eq!((between(&server), ahead(&server)), (1, 1));
    for reply in [first, second] {
        assert_eq!(receive(reply).status, 200);
    }
    assert_eq!((between(&server), ahead(&server)), (1, 1));
    server.stop();
}

/// The client of the long prompt leaves while the short one is read between its chunks: the short one
/// is read to its end, and the server goes on.
#[test]
fn the_long_one_may_leave_while_another_is_read_between() {
    let (server, quick) = start_slow(|_| {});
    let first = long(&server);
    let body = prompt(HALFWAY);
    let short = server.open(TEXT, &body);
    server.wait("one between", |s| between(s) == 1);
    drop(first);
    let cancelled = |s: &Server| s.metric("rllm:requests_cancelled_total") == 1;
    server.wait("cancelled", cancelled);
    assert_eq!(stage(&server, "first_token"), 0, "it left in the middle");
    quick.store(true, Relaxed);
    let want = alone(LATER, TEXT, &body);
    same(&receive(short), &want);
    // Nobody is being read now, so the next one goes between nothing.
    same(&server.post(TEXT, &body), &want);
    assert_eq!(between(&server), 1);
    server.stop();
}

/// The client of the short prompt leaves while it is read: the long one goes on where it was, and
/// another short one may go between.
#[test]
fn the_short_one_may_leave_while_it_is_read_between() {
    let (server, quick) = start_slow(|_| {});
    let first = long(&server);
    let short = server.open(TEXT, &prompt(HALFWAY));
    server.wait("one between", |s| between(s) == 1);
    drop(short);
    let cancelled = |s: &Server| s.metric("rllm:requests_cancelled_total") == 1;
    server.wait("cancelled", cancelled);
    assert_eq!(stage(&server, "first_token"), 0, "it left in the middle");
    // The first one cost the long prompt five chunks, though it left. One more is what it can take.
    let next = receive(server.open(TEXT, &prompt(SHORT)));
    assert_eq!(stage(&server, "first_token"), 1);
    quick.store(true, Relaxed);
    same(&next, &alone(LATER, TEXT, &prompt(SHORT)));
    same(&receive(first), &alone(FIRST, TEXT, &prompt(LONG)));
    assert_eq!(between(&server), 2);
    server.stop();
}

/// Prompts between that fail before their first token are not counted towards the end of the server,
/// but after three in a row nobody goes between any more: from then on it is `--read-order short`,
/// and whoever fails counts as ever.
#[test]
fn three_failures_between_in_a_row_end_the_reading_between() {
    // The three after the long one do not open.
    let (server, quick) = start_slow(|m| m.fail_open = vec![1, 2, 3]);
    let first = long(&server);
    assert_eq!((enabled(&server), answered_ahead(&server)), (1, [0, 256]));
    (0..3).for_each(|_| fails(&server));
    server.wait("nobody goes between", |s| enabled(s) == 0);
    server.wait("no answer goes ahead", |s| answered_ahead(s) == [0, 0]);
    // The next ones wait for the long one, and the short one of them still goes ahead of the other.
    let second = server.open(TEXT, &prompt(9 * CHUNK));
    server.wait("one waits", |s| s.waiting() == 1);
    let third = server.open(TEXT, &prompt(SHORT));
    server.wait("two wait", |s| s.waiting() == 2);
    quick.store(true, Relaxed);
    same(&receive(first), &alone(FIRST, TEXT, &prompt(LONG)));
    same(&receive(third), &alone(LATER, TEXT, &prompt(SHORT)));
    assert_eq!(receive(second).status, 200);
    assert_eq!((between(&server), ahead(&server)), (0, 1));
    assert_eq!(server.metric("rllm:requests_failed_total"), 3);
    assert_eq!((enabled(&server), server.get("/health").status), (0, 200));
    server.stop();

    // No prompt gets a first token. The three are read between, and the long one is the first that
    // counts towards the end of the server. Two that waited are the others.
    let (server, quick) = start_slow(|m| m.fail_at = Some(0));
    let first = long(&server);
    (0..3).for_each(|_| fails(&server));
    server.wait("nobody goes between", |s| enabled(s) == 0);
    server.wait("three were read", |s| (between(s), s.running()) == (3, 1));
    assert_eq!(server.get("/health").status, 200);
    let more = [(); 2].map(|_| server.open(TEXT, &prompt(SHORT)));
    server.wait("two wait", |s| s.waiting() == 2);
    quick.store(true, Relaxed);
    for reply in [first].into_iter().chain(more) {
        assert!(receive(reply).body.contains("the script ends in an error"));
    }
    ends_after_three(server);
}

/// One that gets its first token starts the count again.
#[test]
fn a_prompt_that_is_read_between_starts_the_count_of_failures_again() {
    let (server, quick) = start_slow(|m| m.fail_open = vec![1, 2, 4, 5]);
    let first = long(&server);
    for read in 1..=2 {
        (0..2).for_each(|_| fails(&server));
        assert_eq!(server.post(TEXT, &prompt(SHORT)).status, 200);
        // Its own first token: the long one has none yet.
        assert_eq!(stage(&server, "first_token"), read);
    }
    assert_eq!((between(&server), enabled(&server)), (2, 1));
    quick.store(true, Relaxed);
    same(&receive(first), &alone(FIRST, TEXT, &prompt(LONG)));
    server.stop();
}

/// Once it has its first token a prompt between counts as any other: if none of them can decode, the
/// server ends, though the long one is read well.
#[test]
fn one_that_fails_after_its_first_token_counts_towards_the_end_of_the_server() {
    let (server, _) = start_slow(|m| m.fail_at = Some(1));
    let first = long(&server);
    (0..2).for_each(|_| fails(&server));
    assert_eq!((stage(&server, "first_token"), enabled(&server)), (2, 1));
    fails(&server);
    ends_after_three(server);
    drop(first);
}

/// Requests of other kinds between: an answer in the form of a schema, a call of a tool that has to
/// come, tools that may be called, and several answers to one prompt, each read on its own.
#[test]
fn a_form_or_tools_or_several_answers_may_go_between() {
    let schema = json!({"type": "object", "properties": {"n": {"type": "integer"},
        "color": {"enum": ["red", "blue"]}}, "required": ["n", "color"], "additionalProperties": false});
    let tools = json!([{"type": "function", "function": {"name": "search", "parameters": schema}}]);
    let chat = |more: Value| {
        let mut body = json!({"model": MODEL, "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 2000, "seed": 7, "chat_template_kwargs": {"enable_thinking": false}});
        for (name, value) in more.as_object().unwrap() {
            body[name] = value.clone();
        }
        body
    };
    let format = json!({"type": "json_schema", "json_schema": {"name": "answer", "strict": true,
        "schema": schema}});
    let mut several = prompt(SHORT);
    several["n"] = json!(3);
    for (what, path, body, count) in [
        ("a form", CHAT, chat(json!({"response_format": format})), 1),
        (
            "a call",
            CHAT,
            chat(json!({"tools": tools, "tool_choice": "required"})),
            1,
        ),
        ("tools", CHAT, chat(json!({"tools": tools})), 1),
        ("several", TEXT, several, 3),
    ] {
        let server = start(ReadOrder::Between, |_| {});
        let first = long(&server);
        let short = server.open(path, &body);
        // The counters come at the end of the step, after the first token.
        server.wait(what, |s| between(s) == count);
        // All of them, so none of the first tokens is that of the long prompt.
        assert_eq!(stage(&server, "first_token"), count, "{what}");
        assert_eq!(passed(&server, "between")[0], count, "{what}");
        let short = receive(short);
        let want = alone(LATER, path, &body);
        same(&short, &want);
        if what == "a form" {
            let content = short.json()["choices"][0]["message"]["content"].clone();
            let content: Value = serde_json::from_str(content.as_str().unwrap()).unwrap();
            assert!(content["n"].is_i64() && content["color"].is_string());
        }
        if what == "a call" {
            let call = &short.json()["choices"][0]["message"]["tool_calls"][0];
            assert_eq!(call["function"]["name"], "search");
        }
        same(&receive(first), &alone(FIRST, TEXT, &prompt(LONG)));
        server.stop();
    }
}

/// While the engine holds new prompts back for a front that comes back, none goes between either. The
/// short one is read after the warm-up, for which no prompt may be on its way.
#[test]
fn nobody_goes_between_while_the_front_comes_back() {
    let front = FakeFront::new(10);
    let (turns, warmed) = (front.turns.clone(), front.warmed.clone());
    let tends = front.tends.clone();
    let server = start(ReadOrder::Between, move |m| m.front = Some(front));
    let first = long(&server);
    turns.lock().unwrap().extend([FrontTurn::Hold; 1000]);
    // The turn after this one is surely a hold.
    let seen = tends.load(Relaxed);
    server.wait("held", |_| tends.load(Relaxed) > seen + 1);
    let short = server.open(TEXT, &prompt(SHORT));
    server.wait("the short one waits", |s| s.waiting() == 1);
    same(&receive(first), &alone(FIRST, TEXT, &prompt(LONG)));
    // The long one is read and done, and the short one has not begun.
    assert_eq!((stage(&server, "open"), server.waiting()), (1, 1));
    {
        let mut turns = turns.lock().unwrap();
        turns.clear();
        turns.push_back(FrontTurn::WarmUp);
    }
    same(&receive(short), &alone(LATER, TEXT, &prompt(SHORT)));
    assert_eq!(*warmed.lock().unwrap(), [Ok(())]);
    assert_eq!((between(&server), ahead(&server)), (0, 0));
    assert_eq!(passed(&server, "between"), [0, 0]);
    server.stop();
}
