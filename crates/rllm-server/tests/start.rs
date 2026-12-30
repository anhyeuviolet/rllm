//! How the program starts and why it ends: the self-check and the exit codes. No model and no card.
#[allow(dead_code)]
mod common;
#[allow(dead_code)]
mod program;

use common::{receive, send};
use program::{Dir, Program, free};
use serde_json::{Value, json};
use std::{
    io::{ErrorKind, Read},
    net::{SocketAddr, TcpListener, TcpStream},
    time::{Duration, Instant},
};

/// The status of `/health`, or None while nobody listens.
fn health(at: SocketAddr) -> Option<u16> {
    match TcpStream::connect_timeout(&at, Duration::from_millis(200)) {
        Ok(_) => {}
        Err(e) if e.kind() == ErrorKind::InvalidInput => panic!("{e}"),
        Err(_) => return None,
    }
    // It may end right now.
    std::panic::catch_unwind(|| receive(send(at, "GET", "/health", &[], "")).status).ok()
}

/// Every different answer of `/health` in order, until it is 200 or the program ends.
fn healths(program: &mut Program) -> Vec<u16> {
    let mut seen = Vec::new();
    let since = Instant::now();
    while program.ended().is_none() && seen.last() != Some(&200) {
        assert!(since.elapsed() < Duration::from_secs(60), "{seen:?}");
        if let Some(status) = health(program.at)
            && seen.last() != Some(&status)
        {
            seen.push(status);
        }
    }
    seen
}

/// The file with the answers of the made-up model.
fn answers(dir: &Dir) -> (String, Value) {
    let path = dir.file("answers.json");
    let (code, said) = Program::fake(dir, &["--write-self-check", &path], &[]).end();
    assert_eq!(code, 0, "{said}");
    assert!(said.contains("self-check: written to"), "{said}");
    assert!(!said.contains("ready on"), "{said}");
    let known: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    assert_eq!(known["kv_format"], "fp8");
    assert_eq!(known["answers"][0]["tokens"].as_array().unwrap().len(), 64);
    assert_eq!(known["answers"][1]["tokens"].as_array().unwrap().len(), 32);
    (path, known)
}

/// What a stream of the program with `flags` says in the first `time`, while its request waits behind
/// another one: `None` for an end before that.
fn while_it_waits(flags: &[&str], time: Duration) -> Option<String> {
    let dir = Dir::new();
    let mut program = Program::fake(&dir, &[&["--sessions", "1"], flags].concat(), &[]);
    assert_eq!(healths(&mut program).last(), Some(&200));
    let ask = |path, more: Value| {
        let mut body = json!({"model": "qwen4-35b-a3b", "stream": true});
        let fields = body.as_object_mut().unwrap();
        fields.extend(more.as_object().unwrap().clone());
        send(program.at, "POST", path, &[], &body.to_string())
    };
    // 5 ms a token at least.
    let most = 2 * time.as_millis() as u64 / 5;
    let busy = json!({"prompt": [1], "ignore_eos": true, "max_tokens": most});
    let mut first = ask("/v1/completions", busy);
    let mut byte = [0];
    // Not before the first one runs.
    while byte != *b"{" {
        first.read_exact(&mut byte).unwrap();
    }
    let hi = json!([{"role": "user", "content": "hi"}]);
    let mut second = ask("/v1/chat/completions", json!({"messages": hi}));
    let (since, mut said) = (Instant::now(), Vec::new());
    while let Some(left) = time.checked_sub(since.elapsed()).filter(|t| !t.is_zero()) {
        second.get_ref().set_read_timeout(Some(left)).unwrap();
        let mut some = [0; 4096];
        match second.read(&mut some) {
            Ok(0) => return None,
            Ok(n) => said.extend(&some[..n]),
            Err(e) => assert!(matches!(
                e.kind(),
                ErrorKind::WouldBlock | ErrorKind::TimedOut
            )),
        }
    }
    drop(first);
    let said = String::from_utf8(said).unwrap();
    let (head, body) = said.split_once("\r\n\r\n").expect("a head");
    assert!(head.contains(" 200 "), "{head}");
    Some(body.into())
}

/// `--keep-alive-secs` reaches the streams, and without it only a context above 262,144 has comments:
/// the others stay silent for longer than those say nothing.
#[test]
fn only_who_asks_or_has_a_longer_context_hears_comments() {
    let long = Duration::from_secs(17);
    let cases: [(&[&str], Duration, usize); 5] = [
        (&["--keep-alive-secs", "1"], Duration::from_secs(4), 2),
        (&["--context", "1048576"], long, 1),
        (&["--context", "1048576", "--keep-alive-secs", "0"], long, 0),
        (&["--context", "262144"], long, 0),
        (&[], long, 0),
    ];
    std::thread::scope(|scope| {
        for (flags, time, least) in cases {
            scope.spawn(move || {
                let said = while_it_waits(flags, time).expect("an open stream");
                let comments = said.matches(": keep-alive\n\n").count();
                assert!(!said.contains("data:"), "{flags:?}: {said}");
                match least {
                    0 => assert_eq!(said, "", "{flags:?}"),
                    _ => assert!(comments >= least, "{flags:?}: {said}"),
                }
            });
        }
    });
}

#[test]
fn it_is_ready_only_once_its_answers_are_right() {
    let dir = Dir::new();
    let (path, known) = answers(&dir);
    for front in [false, true] {
        let mut flags = vec!["--self-check", &path];
        if front {
            flags.extend(["--front-gpu", "GPU-made-up"]);
        }
        let mut program = Program::fake(&dir, &flags, &[]);
        assert_eq!(healths(&mut program), [503, 200]);
        // No client asked anything yet.
        let metrics = receive(send(program.at, "GET", "/metrics", &[], "")).body;
        for name in ["rllm:front_prompts_total", "rllm:requests_finished_total"] {
            let line = metrics.lines().find(|l| l.starts_with(name)).unwrap();
            assert!(line.ends_with(" 0"), "{line}");
        }
        let said = program.kill();
        assert!(said.contains("self-check: right in"), "{said}");
        assert_eq!(said.contains("through the second card"), front, "{said}");
    }

    // One token of either answer is another one.
    for answer in [0, 1] {
        let mut wrong = known.clone();
        let token = &mut wrong["answers"][answer]["tokens"][20];
        *token = (token.as_u64().unwrap() + 1).into();
        let path = dir.file("wrong.json");
        std::fs::write(&path, wrong.to_string()).unwrap();
        let mut program = Program::fake(&dir, &["--self-check", &path], &[]);
        let healths = healths(&mut program);
        let (code, said) = program.end();
        assert_eq!(code, 14, "{said}");
        assert_eq!(healths, [503], "{said}");
        assert!(said.contains("token 20 is "), "{said}");
        assert!(!said.contains("ready on"), "{said}");
    }

    // Without the flag, as before.
    let mut program = Program::fake(&dir, &[], &[]);
    assert_eq!(healths(&mut program).last(), Some(&200));
    assert!(program.kill().contains("self-check: off"));
}

#[test]
fn every_reason_to_end_has_its_exit_code() {
    let dir = Dir::new();
    let (path, known) = answers(&dir);
    let foreign = |name: &str, field: &str, value: Value| {
        let mut other = known.clone();
        other[field] = value;
        let path = dir.file(name);
        std::fs::write(&path, other.to_string()).unwrap();
        path
    };
    let weights = foreign("weights.json", "manifest_sha256", "abc".into());
    let old = foreign("old.json", "questions", 0.into());
    let mut cut = known["answers"].clone();
    cut[0]["tokens"] = json!(cut[0]["tokens"].as_array().unwrap()[..3]);
    let cut = foreign("cut.json", "answers", cut);
    let broken = dir.file("broken.json");
    std::fs::write(&broken, &known.to_string()[1..]).unwrap();
    let checkpoint = dir.file("");
    let used = TcpListener::bind("127.0.0.1:0").unwrap();
    let used = used.local_addr().map(|at| (at, used)).unwrap();
    let port = used.0.to_string();

    let fake = [checkpoint.as_str(), "--fake"];
    let own = free().to_string();
    let own = [fake[0], fake[1], "--listen", &own];
    let with =
        |more: &[&str]| -> Vec<String> { own.iter().chain(more).map(|s| s.to_string()).collect() };
    let plain = |args: &[&str]| -> Vec<String> { args.iter().map(|s| s.to_string()).collect() };
    for (args, code, says) in [
        (plain(&[]), 10, "Exit codes."),
        (with(&["--what"]), 10, "Exit codes."),
        (with(&["--front-layers", "1"]), 10, "--front-layers 1"),
        (
            with(&["--context", "1048577"]),
            10,
            "rllm-server: --context 1048577: a request has at least 1 token and at most 1048576",
        ),
        (with(&["--context", "0"]), 10, "rllm-server: --context 0: "),
        (
            with(&["--no-self-check", "--self-check", &path]),
            10,
            "only one of them",
        ),
        (
            plain(&[fake[0], fake[1], "--listen", "0.0.0.0:0"]),
            10,
            "without NINFER_KEY",
        ),
        (
            plain(&[
                fake[0],
                fake[1],
                "--listen",
                "127.0.0.1:0",
                "--listen",
                &port,
            ]),
            15,
            &port,
        ),
        (
            plain(&["no-such-checkpoint", "--fake"]),
            13,
            "tokenizer_config",
        ),
        (
            with(&["--self-check", "no-such-file.json"]),
            10,
            "--write-self-check",
        ),
        (with(&["--self-check", &broken]), 10, "--no-self-check"),
        (with(&["--self-check", &weights]), 10, "manifest abc"),
        (with(&["--self-check", &old]), 10, "questions 0"),
        (with(&["--self-check", &cut]), 10, "has only 3 tokens"),
        (
            with(&["--self-check", &path, "--kv-format", "bf16"]),
            10,
            "KV bf16",
        ),
        // The answers of FP8 judge no server in 4 bits.
        (
            with(&["--self-check", &path, "--kv-format", "fp4"]),
            10,
            "KV fp4",
        ),
        (with(&["--kv-format", "fp5"]), 10, "--kv-format"),
        // No card is visible, so none is touched.
        (plain(&[&checkpoint, "no-such-manifest"]), 11, "card"),
    ] {
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        let none = [("CUDA_VISIBLE_DEVICES", "-1")];
        let (ended, said) = Program::run(&dir, &args, &none, used.0).end();
        assert_eq!(ended, code, "{args:?}: {said}");
        // A machine without the driver has no card either, and says so in other words.
        let no_driver = code == 11 && said.contains("no CUDA driver");
        assert!(said.contains(says) || no_driver, "{args:?}: {said}");
        let number = format!("(exit code {code}: ");
        assert!(
            said.contains(&number) || said.contains("Exit codes."),
            "{args:?}: {said}"
        );
    }
    let (code, said) = Program::run(&dir, &["--help"], &[], used.0).end();
    assert_eq!(code, 0);
    assert!(said.contains("--no-self-check") && said.contains("15 port in use"));
}

/// A directory with the `config.json` of the model and the end of its answers beside a tokenizer: all
/// that is read of a checkpoint before it loads.
fn checkpoint() -> Dir {
    let dir = Dir::new();
    let config = include_bytes!("../../rllm-checkpoint/tests/qwen4-35b-a3b.config.json");
    std::fs::write(dir.file("config.json"), config).unwrap();
    let end = json!({"eos_token_id": [257]}).to_string();
    std::fs::write(dir.file("generation_config.json"), end).unwrap();
    dir
}

/// A store that keeps no prompt of a longer context is refused before anything loads, and one that may
/// keep it is not. One card and no `--gpu`: no card is looked at.
#[test]
fn a_store_too_small_for_a_longer_context_ends_the_program_before_it_loads() {
    let dir = checkpoint();
    let own = free();
    let listen = own.to_string();
    let fixed = [&dir.file(""), "no-such-manifest", "--listen", &listen];
    let one = ["--single-gpu", "--context", "1048576", "--kv-pages", "9999"];
    for (more, says) in [
        (
            &["--prefix-cache-gib", "10"][..],
            "Ask for --prefix-cache-gib 11, for a smaller --context, or for --no-prefix-cache",
        ),
        (
            &["--prefix-cache-gib", "6", "--kv-format", "fp4b", "--mtp"],
            "Ask for --prefix-cache-gib 7, for a smaller",
        ),
        // These go on to the manifest, which is not there.
        (&["--prefix-cache-gib", "11"], "no-such-manifest"),
        (&["--no-prefix-cache"], "no-such-manifest"),
        (
            &["--prefix-cache-gib", "1", "--context", "262144"],
            "no-such-manifest",
        ),
    ] {
        let args = [&fixed[..], &one, more].concat();
        let (_, said) = Program::run(&dir, &args, &[], own).end();
        // A machine without the driver ends before.
        let driver = !said.contains("no CUDA driver");
        assert!(!driver || said.contains(says), "{more:?}: {said}");
    }
}

/// A context that this card could not hold with nothing else on it is refused with 10 before anything
/// loads: with 12 the container would try again. One that it could hold goes on to the load.
#[test]
#[ignore = "requires a CUDA card of less than 21 GB"]
fn gpu_a_context_that_the_card_never_holds_ends_the_program_before_it_loads() {
    let dir = checkpoint();
    let manifest = Dir::new();
    let fixture = rllm_runtime::model::testing::Fixture::new().unwrap();
    fixture.write_manifest(&manifest.0).unwrap();
    let card = rllm_cuda::list_cards().unwrap().remove(0);
    let own = free();
    let listen = own.to_string();
    let args = [
        &dir.file(""),
        manifest.0.to_str().unwrap(),
        "--listen",
        &listen,
        "--single-gpu",
        "--gpu",
        &card.uuid,
        "--no-self-check",
        "--context",
        "1048576",
        "--kv-format",
    ];
    // 21 GB of pages, and 6.3.
    let (code, said) = Program::run(&dir, &[&args[..], &["bf16"]].concat(), &[], own).end();
    assert_eq!(code, 10, "{said}");
    let says = "--context 1048576 takes 10560 KV pages of 2 MiB, and beside the model a card of ";
    assert!(said.contains(says), "{said}");
    let (code, said) = Program::run(&dir, &[&args[..], &["fp4b"]].concat(), &[], own).end();
    assert_ne!(code, 10, "{said}");
    assert!(!said.contains("KV pages of 2 MiB, and beside"), "{said}");
}

/// The program with `--mtp` ends with exit code 10, before any card is looked at, for flags that no
/// card can meet: a ceiling below the weights that the placement puts on it, one below those with
/// the graphs and first launches that the plan counts whatever the pages, and more tokens than
/// `--sessions` sessions of `--context` ever hold.
#[test]
fn flags_of_the_layer_that_no_card_meets_end_the_program_before_it_loads() {
    let dir = Dir::new();
    let manifest = Dir::new();
    let fixture = rllm_runtime::model::testing::Fixture::new().unwrap();
    fixture.write_manifest(&manifest.0).unwrap();
    let weights = rllm_runtime::model::Model::weights_with_mtp(&manifest.0).unwrap();
    assert!(weights > 2 << 20, "{weights} bytes");
    let own = free().to_string();
    let checkpoint = dir.file("");
    let models = [checkpoint.as_str(), manifest.0.to_str().unwrap()];
    let low = ((weights >> 20) - 1).to_string();
    let fixed = ["--listen", own.as_str(), "--mtp"];
    let with = |more: &[&str]| -> Vec<String> {
        let all = models.iter().chain(&fixed).chain(more);
        all.map(|s| s.to_string()).collect()
    };
    let floor = [
        "--sessions",
        "2",
        "--context",
        "4096",
        "--min-capacity",
        "8193",
    ];
    let met = [
        "--sessions",
        "2",
        "--context",
        "4096",
        "--min-capacity",
        "8192",
    ];
    // Above the weights, but below them with the graphs and the first launches of the plan.
    let above = weights.div_ceil(1 << 20).to_string();
    let over = [&met[..4], &["--card-ceiling-mib", above.as_str()]].concat();
    for (args, code, says) in [
        (with(&["--card-ceiling-mib", &low]), 10, "is below the"),
        (with(&over), 10, "--mtp: this server would hold at least"),
        (
            with(&floor),
            10,
            "--min-capacity 8193 is more than the 8192 tokens",
        ),
        // Flags that may be met go on to the card, of which none is visible.
        (with(&met), 11, "card"),
    ] {
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        let none = [("CUDA_VISIBLE_DEVICES", "-1")];
        let (ended, said) = Program::run(&dir, &args, &none, own.parse().unwrap()).end();
        assert_eq!(ended, code, "{args:?}: {said}");
        // A machine without the driver has no card either, and says so in other words.
        let no_driver = code == 11 && said.contains("no CUDA driver");
        assert!(said.contains(says) || no_driver, "{args:?}: {said}");
        assert!(said.contains(&format!("(exit code {code}: ")), "{said}");
    }
}
