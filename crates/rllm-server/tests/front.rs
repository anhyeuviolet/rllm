//! The front as the server shows it, over the scripted model and the front it pretends to have: the
//! header that turns it off, `/metrics`, the stages of a request, and failures of the front, which
//! never end the server.
#[allow(dead_code)]
mod common;

use common::*;
use rllm_server::scripted::FakeFront;
use serde_json::{Value, json};
use std::{
    process::Command,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering::SeqCst},
    },
    time::Duration,
};

const CHUNK: usize = 2048;
/// Three chunks: the shortest prompt that goes through a front.
const LONG: usize = 2 * CHUNK + 1;

fn setup() -> Setup {
    Setup {
        context: 4 * CHUNK,
        ..Setup::default()
    }
}

/// A server whose model has a front of ten layers, tuned by `tune`.
fn with_front(tune: impl FnOnce(&mut FakeFront) + Send + 'static) -> Server {
    Server::start(setup(), move |m| {
        let mut front = FakeFront::new(10);
        tune(&mut front);
        m.front = Some(front);
    })
}

fn prompt(len: usize) -> Value {
    json!({"model": MODEL, "prompt": vec![65; len], "max_tokens": 2})
}

/// Sends a prompt of `len` tokens with `headers`, and returns the status.
fn ask(server: &Server, len: usize, headers: &[(&str, &str)]) -> u16 {
    let body = prompt(len).to_string();
    receive(send(server.at, "POST", TEXT, headers, &body)).status
}

/// The value of `name` with the label `label`, such as `why="off"`.
fn labelled(server: &Server, name: &str, label: &str) -> u64 {
    let text = server.get("/metrics").body;
    let line = text
        .lines()
        .find(|l| l.starts_with(&format!("{name}{{")) && l.contains(&format!(",{label}}}")));
    let line = line.unwrap_or_else(|| panic!("no {name} {label} in\n{text}"));
    let value: f64 = line.rsplit(' ').next().unwrap().parse().unwrap();
    value as u64
}

fn passed(server: &Server, why: &str) -> (u64, u64) {
    let label = format!("why=\"{why}\"");
    (
        labelled(server, "rllm:front_passed_by_total", &label),
        labelled(server, "rllm:front_passed_by_tokens_total", &label),
    )
}

#[test]
fn every_number_of_the_front_is_there_also_without_a_front() {
    let server = Server::start(setup(), |_| {});
    let text = server.get("/metrics").body;
    for name in [
        "rllm:front_up",
        "rllm:front_layers",
        "rllm:front_prompts_total",
        "rllm:front_tokens_total",
        "rllm:front_seeded_tokens_total",
        "rllm:front_fell_back_total",
        "rllm:front_wait_seconds_total",
        "rllm:front_peer_peak_bytes",
    ] {
        assert_eq!(server.metric(name), 0, "{name}");
        assert!(text.contains(&format!("# TYPE {name} ")), "{name}");
    }
    for why in ["short", "restored_short", "refused", "dead", "off"] {
        assert_eq!(passed(&server, why), (0, 0), "{why}");
    }
    for stage in ["parse", "template", "queue", "open", "read", "first_token"] {
        let label = format!("stage=\"{stage}\"");
        assert_eq!(
            labelled(&server, "rllm:request_stage_seconds_count", &label),
            0
        );
        assert_eq!(
            labelled(&server, "rllm:request_stage_seconds_total", &label),
            0
        );
    }
    // Without a front a prompt counts nowhere in it, whatever the header says.
    assert_eq!(ask(&server, LONG, &[("x-rllm-front", "off")]), 200);
    assert_eq!(ask(&server, LONG, &[]), 200);
    assert_eq!(server.metric("rllm:front_prompts_total"), 0);
    assert_eq!(passed(&server, "off"), (0, 0));
    server.stop();
}

/// A restored prompt counts the tokens after the hit, as the runtime does: those are what the
/// front reads, or what passes it by.
#[test]
fn a_restored_prompt_counts_the_rest_after_its_hit() {
    let server = Server::start(setup(), |m| {
        m.cached = CHUNK;
        m.front = Some(FakeFront::new(10));
    });
    let (long, short) = (CHUNK + 3 * CHUNK - 2, CHUNK + 100);
    assert_eq!(ask(&server, long, &[]), 200);
    assert_eq!(ask(&server, short, &[]), 200);
    assert_eq!(server.metric("rllm:front_prompts_total"), 1);
    assert_eq!(
        server.metric("rllm:front_tokens_total"),
        (long - CHUNK) as u64
    );
    assert_eq!(
        server.metric("rllm:front_seeded_tokens_total"),
        CHUNK as u64
    );
    assert_eq!(passed(&server, "restored_short"), (1, 100));
    server.stop();
}

#[test]
fn a_request_that_says_off_reads_on_one_card_and_only_it() {
    let server = with_front(|_| {});
    assert_eq!(server.metric("rllm:front_up"), 1);
    assert_eq!(server.metric("rllm:front_layers"), 10);
    for (headers, status) in [
        (&[][..], 200),
        (&[("x-rllm-front", "off")][..], 200),
        (&[("X-Rllm-Front", "OFF")][..], 200),
        // The one before turned it off for itself alone.
        (&[("x-rllm-front", "on")][..], 200),
        (&[("x-rllm-front", "of")][..], 400),
        (&[][..], 200),
    ] {
        assert_eq!(ask(&server, LONG, headers), status, "{headers:?}");
    }
    assert_eq!(server.metric("rllm:front_prompts_total"), 3);
    assert_eq!(server.metric("rllm:front_tokens_total"), 3 * LONG as u64);
    assert_eq!(passed(&server, "off"), (2, 2 * LONG as u64));
    // Two chunks pass it by, with the header or without.
    assert_eq!(ask(&server, LONG - 1, &[]), 200);
    assert_eq!(ask(&server, 5, &[("x-rllm-front", "on")]), 200);
    assert_eq!(passed(&server, "short"), (2, LONG as u64 - 1 + 5));
    for why in ["restored_short", "refused", "dead"] {
        assert_eq!(passed(&server, why), (0, 0), "{why}");
    }
    // A refused header reaches neither the engine nor its numbers; the chat and messages read it
    // as well.
    assert_eq!(server.metric("rllm:requests_finished_total"), 7);
    let chat = json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1});
    let refused = receive(send(
        server.at,
        "POST",
        CHAT,
        &[("x-rllm-front", "no")],
        &chat.to_string(),
    ));
    assert_eq!(refused.status, 400);
    assert!(refused.body.contains("x-rllm-front"), "{}", refused.body);
    let messages = json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1});
    let path = "/v1/messages";
    for (value, status) in [("off", 200), ("maybe", 400)] {
        let reply = receive(send(
            server.at,
            "POST",
            path,
            &[("x-rllm-front", value)],
            &messages.to_string(),
        ));
        assert_eq!(reply.status, status, "{value}: {}", reply.body);
    }
    server.stop();
}

#[test]
fn every_request_in_the_engine_has_its_stages_timed() {
    let server = with_front(|_| {});
    let chat = json!({"messages": [{"role": "user", "content": "x".repeat(3 * CHUNK)}],
                      "max_tokens": 2});
    let reply = receive(send(server.at, "POST", CHAT, &[], &chat.to_string()));
    assert_eq!(reply.status, 200, "{}", reply.body);
    assert_eq!(ask(&server, LONG, &[]), 200);
    let count = |stage: &str| {
        let label = format!("stage=\"{stage}\"");
        labelled(&server, "rllm:request_stage_seconds_count", &label)
    };
    let seconds = |stage: &str| {
        let text = server.get("/metrics").body;
        let label = format!("stage=\"{stage}\"}}");
        let line = text
            .lines()
            .find(|l| l.starts_with("rllm:request_stage_seconds_total{") && l.contains(&label))
            .unwrap();
        line.rsplit(' ').next().unwrap().parse::<f64>().unwrap()
    };
    for stage in ["parse", "template", "queue", "open", "read", "first_token"] {
        assert_eq!(count(stage), 2, "{stage}");
    }
    // The chat went through the template, and the first token comes after all of it.
    assert!(seconds("template") > 0.);
    let parts: f64 = ["parse", "template", "queue", "open", "read"]
        .iter()
        .map(|s| seconds(s))
        .sum();
    assert!(seconds("first_token") >= parts, "{parts}");
    // The chat of three chunks went through the front too.
    assert_eq!(server.metric("rllm:front_prompts_total"), 2);
    server.stop();
}

#[test]
fn failures_of_the_front_never_end_the_server() {
    // Faults one after another, with nothing in between: three of the model would end the server
    // (`a_model_that_only_fails_ends_the_server`). A fault of the front fails no request: each
    // prompt is read on to its end on one card.
    let server = with_front(|f| {
        f.faults = 5;
        f.dies = false;
    });
    for _ in 0..5 {
        assert_eq!(ask(&server, LONG, &[]), 200);
        assert_eq!(server.get("/health").status, 200);
    }
    assert_eq!(server.metric("rllm:requests_failed_total"), 0);
    assert_eq!(server.metric("rllm:front_fell_back_total"), 5);
    assert_eq!(server.metric("rllm:front_up"), 1);
    assert_eq!(ask(&server, LONG, &[]), 200);
    assert_eq!(server.metric("rllm:front_prompts_total"), 6);
    assert_eq!(server.metric("rllm:front_tokens_total"), LONG as u64);
    server.stop();

    // A front that dies of its fault, as that of the runtime does: the prompt after it reads on
    // one card, and so does every later one.
    let server = with_front(|f| f.faults = 1);
    assert_eq!(ask(&server, LONG, &[]), 200);
    assert_eq!(server.metric("rllm:front_up"), 0);
    for _ in 0..3 {
        assert_eq!(ask(&server, LONG, &[]), 200);
    }
    assert_eq!(passed(&server, "dead"), (3, 3 * LONG as u64));
    assert_eq!(server.metric("rllm:front_prompts_total"), 1);
    assert_eq!(server.metric("rllm:front_fell_back_total"), 1);
    assert_eq!(server.metric("rllm:requests_failed_total"), 0);
    server.stop();

    // A band that refuses a prompt: it reads on one card, the front lives, the next goes through.
    let server = with_front(|f| f.refusals = 1);
    assert_eq!(ask(&server, LONG, &[]), 200);
    assert_eq!(passed(&server, "refused"), (1, LONG as u64));
    assert_eq!(server.metric("rllm:front_up"), 1);
    assert_eq!(ask(&server, LONG, &[]), 200);
    assert_eq!(server.metric("rllm:front_prompts_total"), 1);
    assert_eq!(server.metric("rllm:requests_failed_total"), 0);
    server.stop();
}

#[test]
fn a_failure_of_the_model_still_counts_where_the_front_fell_back() {
    // The model fails every answer at its first token. Two prompts whose front fails fall back to
    // one card and then fail there: that is the model, and the third failure in a row ends the
    // server.
    let server = Server::start(setup(), |m| {
        let mut front = FakeFront::new(10);
        front.faults = 2;
        front.dies = false;
        m.front = Some(front);
        m.fail_at = Some(0);
    });
    for _ in 0..2 {
        assert_eq!(ask(&server, LONG, &[]), 500);
    }
    assert_eq!(server.metric("rllm:front_fell_back_total"), 2);
    assert_eq!(server.get("/health").status, 200);
    assert_eq!(ask(&server, 5, &[]), 500);
    let why = server.ended();
    assert!(
        why.starts_with("the model failed 3 times in a row: "),
        "{why}"
    );
}

/// A client that leaves while its prompt goes through the front has the front let it go; one
/// that leaves after its first token, or whose prompt read on one card, does not.
#[test]
fn a_prompt_whose_client_leaves_is_let_go_by_the_front() {
    let let_go = Arc::new(AtomicUsize::new(0));
    let counted = let_go.clone();
    let server = Server::start(setup(), move |m| {
        let mut front = FakeFront::new(10);
        front.let_go = counted;
        m.front = Some(front);
        m.read_time = Duration::from_millis(300);
    });
    for (headers, through) in [(&[][..], 1), (&[("x-rllm-front", "off")][..], 0)] {
        let before = let_go.load(SeqCst);
        let body = prompt(LONG).to_string();
        let reading = send(server.at, "POST", TEXT, headers, &body);
        server.wait("running", |s| s.running() == 1);
        drop(reading);
        server.wait("idle", |s| s.running() == 0);
        assert_eq!(let_go.load(SeqCst) - before, through, "{headers:?}");
    }
    // Read to its end: nothing is left on the front.
    assert_eq!(ask(&server, LONG, &[]), 200);
    assert_eq!(let_go.load(SeqCst), 1);
    // The runtime counts a prompt when it opens on the front: the one let go as well.
    assert_eq!(server.metric("rllm:front_prompts_total"), 2);
    assert_eq!(passed(&server, "off"), (1, LONG as u64));
    server.stop();
}

/// What the program says when it refuses its flags. There is no checkpoint, so it always ends.
fn refused(flags: &[&str]) -> String {
    let mut command = Command::new(env!("CARGO_BIN_EXE_rllm-server"));
    command
        .args(["no-such-checkpoint", "no-such-manifest"])
        .args(flags);
    let output = command.output().unwrap();
    assert!(!output.status.success());
    String::from_utf8_lossy(&output.stderr).into_owned()
}

#[test]
fn the_program_refuses_flags_of_the_front_that_cannot_work_in_one_line() {
    const A: &str = "GPU-aaaaaaaa-1111-2222-3333-444444444444";
    // These flags go without --front-gpu, but not with --single-gpu.
    for (flags, says) in [
        (
            &["--single-gpu", "--front-layers", "8"][..],
            "rllm-server: --front-layers is for the second card",
        ),
        (
            &["--single-gpu", "--front-timeout-ms", "5"][..],
            "rllm-server: --front-timeout-ms is for",
        ),
        (
            &["--single-gpu", "--front-gpu", A][..],
            "rllm-server: --single-gpu and --front-gpu",
        ),
        (
            &["--front-hang-ms", "999"][..],
            "--front-hang-ms 999 is below",
        ),
        (&["--front-layers", "1"][..], "--front-layers 1: "),
        (
            &["--front-gpu", A, "--front-layers", "1"][..],
            "--front-layers 1: ",
        ),
        (
            &["--front-gpu", A, "--front-layers", "40"][..],
            "--front-layers 40: ",
        ),
        (
            &["--gpu", A, "--front-gpu", &A.to_lowercase()][..],
            "both name",
        ),
    ] {
        let said = refused(flags);
        assert!(said.contains(says), "{flags:?}: {said}");
        assert_eq!(said.trim_end().lines().count(), 1, "{said}");
    }
    let said = refused(&["--front-layers", "x"]);
    assert!(said.contains("--front-gpu UUID"), "the usage: {said}");
}
