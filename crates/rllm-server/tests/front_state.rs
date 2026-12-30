//! The front that comes back as the server shows it, over the scripted model: the state of the
//! front in `/metrics` and `/health`, the new numbers of the front, and the header that keeps a
//! request away from the kept prefixes.
#[allow(dead_code)]
mod common;

use common::*;
use rllm_runtime::model::{FrontState, FrontTurn, PrefixStats, TEND};
use rllm_server::scripted::FakeFront;
use serde_json::{Value, json};
use std::sync::atomic::Ordering::Relaxed;

const CHUNK: usize = 2048;
/// Three chunks: the shortest prompt that goes through a front.
const LONG: usize = 2 * CHUNK + 1;

fn setup() -> Setup {
    Setup {
        context: 4 * CHUNK,
        ..Setup::default()
    }
}

/// The nine labels of `rllm:front_state`, in their order.
const STATES: [&str; 9] = [
    "live",
    "off",
    "absent",
    "busy",
    "too_small",
    "failed",
    "dead",
    "hung",
    "reviving",
];

/// The lines of `rllm:front_state`, as label and value, in the order of `/metrics`.
fn states(server: &Server) -> Vec<(String, u64)> {
    let text = server.get("/metrics").body;
    text.lines()
        .filter_map(|l| l.strip_prefix("rllm:front_state{"))
        .map(|l| {
            let label = l
                .split("state=\"")
                .nth(1)
                .unwrap()
                .split('"')
                .next()
                .unwrap();
            let value = l.rsplit(' ').next().unwrap().parse::<f64>().unwrap();
            (label.to_string(), value as u64)
        })
        .collect()
}

/// The one label that is 1, which there has to be.
fn state(server: &Server) -> String {
    let lines = states(server);
    let labels: Vec<&str> = lines.iter().map(|(l, _)| l.as_str()).collect();
    assert_eq!(labels, STATES, "the labels of rllm:front_state");
    let on: Vec<&(String, u64)> = lines.iter().filter(|(_, v)| *v != 0).collect();
    assert_eq!(on.len(), 1, "one label is 1: {lines:?}");
    assert_eq!(on[0].1, 1, "{lines:?}");
    on[0].0.clone()
}

/// What `/health` says of the front, which must be the label that `/metrics` has at 1.
fn health(server: &Server) -> String {
    let reply = server.get("/health");
    assert_eq!(reply.status, 200, "{}", reply.body);
    assert!(
        reply.head.contains("content-type: application/json"),
        "{}",
        reply.head
    );
    let body: Value =
        serde_json::from_str(&reply.body).unwrap_or_else(|e| panic!("{e}: {reply:?}"));
    let label = body["front"].as_str().unwrap_or_else(|| panic!("{body}"));
    assert_eq!(body.as_object().unwrap().len(), 1, "{body}");
    label.to_string()
}

/// A server without a front, as `--fake` is, says `off` in both places, and has every new number of
/// the front at 0.
#[test]
fn without_a_front_the_server_says_off_in_metrics_and_health() {
    let server = Server::start(setup(), |_| {});
    assert_eq!(state(&server), "off");
    assert_eq!(health(&server), "off");
    for name in [
        "rllm:front_kv_pages_used",
        "rllm:front_wait_longest_seconds",
        "rllm:front_waits_total",
        "rllm:front_wait_first_seconds_total",
        "rllm:front_waits_first_total",
        "rllm:front_deaths_total",
        "rllm:front_hangs_total",
        "rllm:front_revive_tries_total",
        "rllm:front_revives_total",
    ] {
        assert_eq!(server.metric(name), 0, "{name}");
        let text = server.get("/metrics").body;
        assert_eq!(
            text.matches(&format!("# TYPE {name} ")).count(),
            1,
            "{name} in\n{text}"
        );
    }
    let text = server.get("/metrics").body;
    for kind in [
        "# TYPE rllm:front_state gauge",
        "# TYPE rllm:front_kv_pages_used gauge",
        "# TYPE rllm:front_wait_longest_seconds gauge",
        "# TYPE rllm:front_waits_total counter",
        "# TYPE rllm:front_deaths_total counter",
        "# TYPE rllm:front_revives_total counter",
    ] {
        assert!(text.lines().any(|l| l == kind), "{kind}");
    }
    // A request in between changes neither.
    let reply = server.post(
        TEXT,
        &json!({"model": MODEL, "prompt": vec![65; 5], "max_tokens": 2}),
    );
    assert_eq!(reply.status, 200);
    assert_eq!(
        (state(&server), health(&server)),
        ("off".into(), "off".into())
    );
    server.stop();
}

#[test]
fn a_cancel_while_held_counts_on_both_sides_of_the_front_total() {
    let (server, seen) = fronted(None, vec![FrontTurn::Hold; 100]);
    server.wait("held", |_| seen.tends.load(Relaxed) > 0);
    let body = json!({"model": MODEL, "prompt": vec![65; LONG], "max_tokens": 2, "stream": true});
    let client = server.open(TEXT, &body);
    server.wait("queued", |s| s.waiting() == 1);
    drop(client);
    server.wait("cancelled", |s| {
        s.metric("rllm:requests_cancelled_total") == 1 && s.waiting() == 0
    });
    let text = server.get("/metrics").body;
    for (name, label, count) in [
        ("front_passed_by_total", "why=\"cancelled\"", 1),
        ("front_passed_by_tokens_total", "why=\"cancelled\"", LONG),
        ("request_stage_seconds_count", "stage=\"queue\"", 1),
        ("request_stage_seconds_count", "stage=\"open\"", 0),
    ] {
        assert!(
            text.lines()
                .any(|l| l.starts_with(&format!("rllm:{name}{{"))
                    && l.ends_with(&format!(",{label}}} {count}"))),
            "{name}: {text}"
        );
    }
    server.stop();
}

#[test]
fn only_the_warm_up_can_pipe_while_the_front_is_reviving() {
    use rllm_runtime::{
        engine::{RequestFlags, Runner},
        model::{PassedBy, Progress},
    };
    use rllm_server::{metrics::Metrics, scripted::Scripted, served::Served};
    use rllm_text::sampler::{Random, Sampling};
    use std::{sync::Arc, time::Instant};

    let mut model = Scripted::new(&tokenizer(), "test", 2, 5 * CHUNK);
    model.cached = CHUNK;
    model.prefixes = Some(PrefixStats::default());
    let front = FakeFront::new(10);
    front.turns.lock().unwrap().push_back(FrontTurn::WarmUp);
    let warmed = front.warmed.clone();
    model.front = Some(front);
    let metrics = Arc::new(Metrics::default());
    let mut served = Served::new(&mut model, metrics.clone());

    // The client opens before the band comes back. Its first read is between
    // the two warm-up prompts, when no other prompt is on its way.
    let prompt = vec![65; LONG];
    let flags = RequestFlags {
        no_prefix: true,
        ..RequestFlags::default()
    };
    let mut client = served
        .open_request(u64::MAX, &flags, &prompt, None, LONG)
        .unwrap();
    assert_eq!(client.cached, 0);
    assert!(served.tend(Instant::now()));
    assert!(served.tend(Instant::now()));
    let read = served
        .read(
            &mut client.session,
            &prompt,
            &Sampling::default(),
            &mut Random::new(0),
        )
        .unwrap();
    assert_eq!(read, Progress::Read(CHUNK));
    served.close(u64::MAX, client.session);
    served.gauge();
    let reviving = PassedBy::Reviving as usize;
    assert_eq!(metrics.front.passed_by[reviving].load(Relaxed), 1);

    assert!(served.tend(Instant::now()));
    assert!(served.tend(Instant::now()));
    assert!(!served.tend(Instant::now()));
    assert_eq!(*warmed.lock().unwrap(), [Ok(())]);
    served.gauge();
    assert_eq!(metrics.front.prompts.load(Relaxed), 0);
    assert_eq!(metrics.front.passed_by[reviving].load(Relaxed), 1);
    assert_eq!(served.prefix_stats().unwrap().prompts, 0);
    assert_eq!(model.front.unwrap().log, [false, false, true]);
}

#[test]
fn a_warm_up_takes_five_turns_and_releases_its_session_on_shutdown() {
    use rllm_runtime::engine::Runner;
    use rllm_server::{metrics::Metrics, scripted::Scripted, served::Served};
    use std::{sync::Arc, time::Instant};

    for stop in 1..=5 {
        let mut model = Scripted::new(&tokenizer(), "test", 2, 4 * CHUNK);
        let front = FakeFront::new(10);
        front.turns.lock().unwrap().push_back(FrontTurn::WarmUp);
        let warmed = front.warmed.clone();
        model.front = Some(front);
        let metrics = Arc::new(Metrics::default());
        let mut served = Served::new(&mut model, metrics.clone());
        for turn in 1..=stop {
            assert_eq!(served.tend(Instant::now()), turn < 5, "turn {turn}");
            served.gauge();
            assert_eq!(served.kv_pages()[1] > 0, matches!(turn, 1 | 3 | 4));
            let expected = if turn < 5 {
                FrontState::Reviving
            } else {
                FrontState::Live
            };
            assert_eq!(metrics.front.state(), expected);
            assert_eq!(metrics.front.up.load(Relaxed), u64::from(turn == 5));
            assert_eq!(metrics.front.prompts.load(Relaxed), 0);
            assert_eq!(metrics.front.tokens.load(Relaxed), 0);
            assert_eq!(metrics.front.wait_longest_nanos.load(Relaxed), 0);
            assert_eq!(metrics.front.waits.load(Relaxed), 0);
            assert!(metrics.front.passed_by.iter().all(|n| n.load(Relaxed) == 0));
            assert_eq!(warmed.lock().unwrap().len(), usize::from(turn == 5));
        }
        served.shutdown();
        served.gauge();
        assert_eq!(served.kv_pages()[..2], [0, 0]);
        assert_eq!(metrics.front.wait_longest_nanos.load(Relaxed), 0);
        let results = warmed.lock().unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].is_ok(), stop == 5);
    }
}

#[test]
fn health_detects_a_stall_during_an_idle_warm_up() {
    let front = FakeFront::new(10);
    let turns = front.turns.clone();
    let options = Setup {
        stall: TEND,
        ..setup()
    };
    let server = Server::start(options, move |m| {
        m.front = Some(front);
        m.read_time = 4 * TEND;
    });
    turns.lock().unwrap().push_back(FrontTurn::WarmUp);
    server.wait("warm-up stall", |s| s.get("/health").status == 503);
    server.stop();
}

/// The model of the prefix tests: every prompt longer than one chunk restores a chunk.
fn kept() -> Server {
    Server::start(setup(), |m| {
        m.cached = CHUNK;
        m.prefixes = Some(PrefixStats::default());
    })
}

/// Sends `len` tokens with `headers` and returns the status and the tokens it said were cached.
fn cached(server: &Server, len: usize, headers: &[(&str, &str)]) -> (u16, Option<u64>) {
    let body = json!({"model": MODEL, "prompt": vec![65; len], "max_tokens": 2});
    let reply = receive(send(server.at, "POST", TEXT, headers, &body.to_string()));
    if reply.status != 200 {
        return (reply.status, None);
    }
    let usage = &reply.json()["usage"];
    (
        200,
        usage["prompt_tokens_details"]["cached_tokens"].as_u64(),
    )
}

/// Over the scripted model: `x-rllm-prefix: off` restores nothing, and is not counted by the kept
/// prefixes; `on` is as without it; any other value is refused, as for `x-rllm-front`.
#[test]
fn a_request_that_says_prefix_off_keeps_away_from_the_kept_prefixes() {
    let server = kept();
    let prompts = |s: &Server| s.metric("rllm:prefix_cache_prompts_total");
    let hits = |s: &Server| s.metric("rllm:prefix_cache_hits_total");
    assert_eq!(cached(&server, LONG, &[]), (200, Some(CHUNK as u64)));
    assert_eq!((prompts(&server), hits(&server)), (1, 1));
    for off in ["off", "OFF", " off "] {
        assert_eq!(
            cached(&server, LONG, &[("x-rllm-prefix", off)]),
            (200, Some(0))
        );
    }
    assert_eq!(
        (prompts(&server), hits(&server)),
        (1, 1),
        "counted with off"
    );
    assert_eq!(
        cached(&server, LONG, &[("x-rllm-prefix", "on")]),
        (200, Some(CHUNK as u64))
    );
    assert_eq!((prompts(&server), hits(&server)), (2, 2));
    for bad in ["of", "no", "", "off,on"] {
        let (status, _) = cached(&server, LONG, &[("x-rllm-prefix", bad)]);
        assert_eq!(status, 400, "{bad:?}");
    }
    assert_eq!(prompts(&server), 2);
    // Both headers at once: one card and no prefixes.
    let both = [("x-rllm-front", "off"), ("x-rllm-prefix", "off")];
    assert_eq!(cached(&server, LONG, &both), (200, Some(0)));
    let chat = json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1});
    let refused = receive(send(
        server.at,
        "POST",
        CHAT,
        &[("x-rllm-prefix", "maybe")],
        &chat.to_string(),
    ));
    assert_eq!(refused.status, 400);
    assert!(refused.body.contains("x-rllm-prefix"), "{}", refused.body);
    server.stop();
}

/// A server over a made-up front that says `state` and answers the turns `turns`.
fn fronted(state: Option<FrontState>, turns: Vec<FrontTurn>) -> (Server, FakeFront) {
    let mut front = FakeFront::new(10);
    front.state = state;
    *front.turns.lock().unwrap() = turns.into();
    let seen = FakeFront {
        turns: front.turns.clone(),
        tends: front.tends.clone(),
        warmed: front.warmed.clone(),
        pokes: front.pokes.clone(),
        load_fails: front.load_fails.clone(),
        ..FakeFront::default()
    };
    let server = Server::start(setup(), move |m| m.front = Some(front));
    (server, seen)
}

/// Whatever the front says, `/health` and `/metrics` say it from the same cell, and the engine
/// thread asks it again every turn without a request.
#[test]
fn health_and_metrics_say_what_the_front_says_without_a_request() {
    for (said, label) in [
        (None, "live"),
        (Some(FrontState::Dead), "dead"),
        (Some(FrontState::Hung), "hung"),
        (Some(FrontState::Reviving), "reviving"),
    ] {
        let (server, seen) = fronted(said, Vec::new());
        // Tended every TEND while there is nothing to do.
        server.wait("two turns", |_| seen.tends.load(Relaxed) >= 2);
        assert_eq!(
            (state(&server), health(&server)),
            (label.into(), label.into())
        );
        server.stop();
    }
}

/// The warm-up of a front that came back is the server's, under the turn of the runtime: it counts
/// in no number that a client sent, and the front is counted as come back.
#[test]
fn the_warm_up_of_a_front_that_came_back_counts_nowhere_but_in_revives() {
    let (server, seen) = fronted(None, vec![FrontTurn::Idle, FrontTurn::WarmUp]);
    server.wait("the warm-up", |_| !seen.warmed.lock().unwrap().is_empty());
    assert_eq!(*seen.warmed.lock().unwrap(), [Ok(())]);
    server.wait("the numbers", |s| s.metric("rllm:front_revives_total") == 1);
    for name in [
        "rllm:front_prompts_total",
        "rllm:front_tokens_total",
        "rllm:front_waits_total",
        "rllm:front_waits_first_total",
        "rllm:front_fell_back_total",
    ] {
        assert_eq!(server.metric(name), 0, "{name}");
    }
    assert_eq!(server.number("rllm:front_wait_seconds_total"), Some(0.0));
    assert_eq!(
        server.number("rllm:front_wait_first_seconds_total"),
        Some(0.0)
    );
    // The longest wait is put back as it was before the warm-up.
    assert_eq!(server.number("rllm:front_wait_longest_seconds"), Some(0.0));
    let short = server.get("/metrics").body;
    assert!(
        short
            .lines()
            .any(|l| l.starts_with("rllm:front_passed_by_total{")
                && l.contains("why=\"short\"")
                && l.ends_with(" 0")),
        "{short}"
    );
    // A prompt of a client after it counts as before.
    let body = json!({"model": MODEL, "prompt": vec![65; LONG], "max_tokens": 2});
    assert_eq!(server.post(TEXT, &body).status, 200);
    assert_eq!(server.metric("rllm:front_prompts_total"), 1);
    assert_eq!(server.metric("rllm:front_tokens_total"), LONG as u64);
    server.stop();
}

/// While a band that came back waits for the prompts on their way, no request starts; it starts
/// as soon as the turn lets it, and the engine thread does not spin meanwhile.
#[test]
fn while_the_front_holds_a_request_waits_and_then_runs() {
    let (server, seen) = fronted(None, Vec::new());
    server.wait("a turn", |_| seen.tends.load(Relaxed) >= 1);
    // Held for as long as the test wants: 100 turns are 10 s.
    seen.turns.lock().unwrap().extend([FrontTurn::Hold; 100]);
    server.wait("held", |_| seen.turns.lock().unwrap().len() < 100);
    let body = json!({"model": MODEL, "prompt": vec![65; 5], "max_tokens": 2});
    let at = server.at;
    let text = body.to_string();
    let reply = std::thread::spawn(move || receive(send(at, "POST", TEXT, &[], &text)));
    server.wait("the request in the queue", |s| s.waiting() == 1);
    // It waits, and the engine is not taken for busy.
    let (tends, since) = (seen.tends.load(Relaxed), std::time::Instant::now());
    std::thread::sleep(5 * TEND);
    assert_eq!((server.running(), server.waiting()), (0, 1));
    assert!(!reply.is_finished());
    // About one turn every TEND, not one per spin of the loop.
    let turns = (seen.tends.load(Relaxed) - tends) as u128;
    let most = since.elapsed().as_millis() / TEND.as_millis() + 2;
    assert!(
        turns >= 2 && turns <= most,
        "{turns} turns in {:?}",
        since.elapsed()
    );
    // Let go: it runs.
    seen.turns.lock().unwrap().clear();
    let reply = reply.join().unwrap();
    assert_eq!(reply.status, 200);
    server.stop();
}

/// Commands that come closer than TEND to each other, as requests refused while the front holds,
/// do not keep the front from its turns: the hold is still lifted.
#[test]
fn requests_that_keep_coming_do_not_keep_the_front_from_its_turns() {
    let (server, seen) = fronted(None, Vec::new());
    server.wait("a turn", |_| seen.tends.load(Relaxed) >= 1);
    seen.turns.lock().unwrap().extend([FrontTurn::Hold; 1000]);
    server.wait("held", |_| seen.turns.lock().unwrap().len() < 1000);
    let at = server.at;
    let body = json!({"model": MODEL, "prompt": vec![65; 5], "max_tokens": 2}).to_string();
    let send_for = |time: std::time::Duration| {
        let body = body.clone();
        std::thread::spawn(move || {
            let since = std::time::Instant::now();
            let mut statuses = Vec::new();
            // At least once.
            loop {
                statuses.push(receive(send(at, "POST", TEXT, &[], &body)).status);
                if since.elapsed() >= time {
                    break statuses;
                }
            }
        })
    };
    // The queue fills and the others are refused, one after the other.
    let queued: Vec<_> = (0..8)
        .map(|_| send_for(std::time::Duration::ZERO))
        .collect();
    server.wait("a full queue", |s| s.waiting() == 8);
    let tends = seen.tends.load(Relaxed);
    let since = std::time::Instant::now();
    let refused = send_for(10 * TEND).join().unwrap();
    let turns = seen.tends.load(Relaxed) - tends;
    let other = refused.iter().find(|&&s| s != 429);
    assert!(
        refused.len() > 20 && other.is_none(),
        "{} refused, {other:?}",
        refused.len()
    );
    let least = (since.elapsed().as_millis() / TEND.as_millis()) as usize / 2;
    assert!(
        turns >= least.max(3),
        "{turns} turns in {:?}",
        since.elapsed()
    );
    seen.turns.lock().unwrap().clear();
    for request in queued {
        assert_eq!(request.join().unwrap(), [200]);
    }
    server.stop();
}

/// Without the feature `testing`, `x-rllm-poke` is a header like any other it does not know.
#[cfg(not(feature = "testing"))]
#[test]
fn without_testing_the_poke_header_is_not_read() {
    let (server, seen) = fronted(None, Vec::new());
    for value in ["kill:0", "garbage"] {
        let body = json!({"model": MODEL, "prompt": vec![65; LONG], "max_tokens": 2});
        let reply = receive(send(
            server.at,
            "POST",
            TEXT,
            &[("x-rllm-poke", value)],
            &body.to_string(),
        ));
        assert_eq!(reply.status, 200, "{value}");
    }
    assert!(seen.pokes.lock().unwrap().is_empty());
    assert_eq!(server.metric("rllm:front_fell_back_total"), 0);
    assert_eq!(
        (state(&server), health(&server)),
        ("live".into(), "live".into())
    );
    server.stop();
}

/// With the feature `testing`: what `x-rllm-poke` asks reaches the front of its request alone, and
/// any other value is refused.
#[cfg(feature = "testing")]
#[test]
fn with_testing_the_poke_header_reaches_the_front_of_its_request() {
    let (server, seen) = fronted(None, Vec::new());
    let poke = |value: &str, len: usize| {
        let body = json!({"model": MODEL, "prompt": vec![65; len], "max_tokens": 2});
        receive(send(
            server.at,
            "POST",
            TEXT,
            &[("x-rllm-poke", value)],
            &body.to_string(),
        ))
    };
    for bad in ["", "kill", "kill:x", "hang:0", "cancel:", "revive", "seed"] {
        let reply = poke(bad, LONG);
        assert_eq!(reply.status, 400, "{bad:?}");
        assert!(reply.body.contains("x-rllm-poke"), "{}", reply.body);
    }
    assert!(seen.pokes.lock().unwrap().is_empty());
    // The faults the runtime does not count as made by the front are counted where they go.
    assert_eq!(poke("revive-load-fails", 5).status, 200);
    assert_eq!(seen.load_fails.load(Relaxed), 1);
    // Kill: the prompt falls back, and the fault is taken back once it is read.
    assert_eq!(poke("kill:1", LONG).status, 200);
    assert_eq!(
        *seen.pokes.lock().unwrap(),
        [Some("FailAt(1)".to_string()), None]
    );
    assert_eq!(server.metric("rllm:front_fell_back_total"), 1);
    server.wait("dead", |s| health(s) == "dead");
    server.stop();

    // Cancel after a chunk: the request ends, with the error of the header, and is cancelled.
    let (server, _) = fronted(None, Vec::new());
    let body = json!({"model": MODEL, "prompt": vec![65; 3 * CHUNK + 1], "max_tokens": 2});
    let reply = receive(send(
        server.at,
        "POST",
        TEXT,
        &[("x-rllm-poke", "cancel:1")],
        &body.to_string(),
    ));
    assert_ne!(reply.status, 200, "{reply:?}");
    assert!(reply.body.contains("x-rllm-poke"), "{}", reply.body);
    assert_eq!(server.metric("rllm:requests_cancelled_total"), 1);
    let after = json!({"model": MODEL, "prompt": vec![65; 5], "max_tokens": 2});
    assert_eq!(server.post(TEXT, &after).status, 200);
    server.stop();

    // The next warm-up fails, as the header asked, and only that one; it counts nowhere.
    let (server, seen) = fronted(None, Vec::new());
    let body = json!({"model": MODEL, "prompt": vec![65; 5], "max_tokens": 2});
    let headers = [("x-rllm-poke", "revive-warm-up-fails")];
    assert_eq!(
        receive(send(server.at, "POST", TEXT, &headers, &body.to_string())).status,
        200
    );
    seen.turns
        .lock()
        .unwrap()
        .extend([FrontTurn::WarmUp, FrontTurn::WarmUp]);
    server.wait("two warm-ups", |_| seen.warmed.lock().unwrap().len() == 2);
    let warmed = seen.warmed.lock().unwrap().clone();
    assert!(
        matches!(&warmed[0], Err(why) if why.contains("x-rllm-poke")),
        "{warmed:?}"
    );
    assert_eq!(warmed[1], Ok(()));
    server.wait("one revive", |s| s.metric("rllm:front_revives_total") == 1);
    assert_eq!(server.metric("rllm:front_prompts_total"), 0);
    server.stop();
}
