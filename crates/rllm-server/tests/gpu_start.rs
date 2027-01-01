//! The start on a card, over the real `Model` with made-up weights: the self-check of the start and
//! the log of a server that clients tried to write into.
#[allow(dead_code)]
mod common;
mod marks;

use base64::{Engine, prelude::BASE64_STANDARD};
use common::*;
use marks::{MARK, Marks, changes, right};
use rllm_cuda::Card;
use rllm_runtime::{
    engine::{Next, RequestFlags, Round, Runner},
    kv_format::FP8,
    model::{Model, Poke, Progress, testing::Fixture},
};
use rllm_server::{
    exit::Code,
    front::{Cards, Flags, attach},
    self_check::{self, MIN_TOKENS, Plan},
};
use rllm_text::{
    sampler::{Random, Sampling},
    tokenizer::Tokenizer,
};
use serde_json::{Value, json};
use std::{
    path::Path,
    process::Command,
    sync::{Arc, mpsc},
    time::{Duration, Instant},
};

/// Tokens that a model of the real shape draws from.
const VOCAB: u32 = 248_320;
const NAMES: [&str; 6] = [
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
];
/// Set for the process whose output is searched.
const CHILD: &str = "RLLM_LOG_CHILD";

/// Every token that the model may draw has a text, and the control tokens are among them.
fn vocabulary() -> Arc<Tokenizer> {
    let dir = std::env::temp_dir().join(format!("rllm-server-start-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let texts = VOCAB - NAMES.len() as u32;
    let line = |id: u32| {
        let text = u8::try_from(id).map_or_else(|_| format!("{id:05x} ").into(), |b| vec![b]);
        format!("{} {id}\n", BASE64_STANDARD.encode(text))
    };
    let lines: String = (0..texts).map(line).collect();
    let added: serde_json::Map<_, _> = (texts..)
        .zip(NAMES)
        .map(|(id, name)| (id.to_string(), json!({"content": name})))
        .collect();
    let config = json!({"added_tokens_decoder": added}).to_string();
    std::fs::write(dir.join("tiktoken.model"), lines).unwrap();
    std::fs::write(dir.join("tokenizer_config.json"), config).unwrap();
    let tokenizer = Tokenizer::load(&dir).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    Arc::new(tokenizer)
}

/// The second card is another context of the only one.
fn cards() -> Cards {
    Cards {
        main: None,
        front: Some(Card {
            ordinal: 0,
            uuid: "GPU-the-same-card".into(),
            name: "the same card".into(),
            total_bytes: 16 << 30,
        }),
    }
}

fn plan(flag: &str, path: &Path) -> Plan {
    let mut flags = self_check::Flags::default();
    let value = || Some(path.to_str().unwrap().to_string());
    flags.take(flag, value).unwrap().unwrap();
    Plan::new(&flags, None, &FP8).unwrap()
}

/// A session of one card that keeps nothing, and the prompt read but for its last `keep` tokens.
fn opened(
    model: &mut &mut Model<'_>,
    prompt: &[u32],
    room: usize,
    keep: usize,
) -> (rllm_runtime::model::Session, Option<u32>) {
    let mut flags = RequestFlags::default();
    (flags.one_card, flags.no_prefix) = (true, true);
    let opened = Runner::open_request(model, u64::MAX, &flags, prompt, None, room);
    let mut session = opened.unwrap().session;
    let (sampling, mut random) = (Sampling::GREEDY, Random::new(0));
    let head = &prompt[..prompt.len() - keep];
    let mut read = 0;
    loop {
        match Runner::read(model, &mut session, &head[read..], &sampling, &mut random).unwrap() {
            Progress::Read(n) => read += n,
            Progress::Drawn(token) => return (session, Some(token)),
        }
    }
}

/// One step of greedy decoding after `token`.
fn stepped(
    model: &mut &mut Model<'_>,
    session: &mut rllm_runtime::model::Session,
    token: u32,
) -> u32 {
    let (sampling, mut random) = (Sampling::GREEDY, Random::new(0));
    let mut text = rllm_runtime::governor::Text::default();
    let mut next = [Next {
        session,
        token,
        most: 1,
        end: &[],
        text: &mut text,
        sampling: &sampling,
        random: &mut random,
    }];
    Runner::next(model, &mut next, Round::First(Duration::ZERO))
        .pop()
        .unwrap()
        .unwrap()[0]
}

/// How far the best logit of a row is ahead of the next one, found by sorting the whole row.
fn sorted_gap(row: &[u16]) -> f32 {
    let mut logits: Vec<f32> = row
        .iter()
        .map(|&b| f32::from_bits(u32::from(b) << 16))
        .collect();
    logits.sort_by(|a, b| b.total_cmp(a));
    logits[0] - logits[1]
}

/// The answer as the check draws it, the prompt at once and then a step for each token, and the
/// gap of the logits that drew each token.
fn answered(model: &mut Model<'_>, prompt: &[u32], most: usize, end: u32) -> (Vec<u32>, Vec<f32>) {
    model.keep_read_logits(true);
    let mut model = model;
    let (mut session, first) = opened(&mut model, prompt, prompt.len() + most, 0);
    let mut answer = vec![first.unwrap()];
    let mut gaps = vec![sorted_gap(&model.read_logits().unwrap())];
    while answer.len() < most && *answer.last().unwrap() != end {
        let next = stepped(&mut model, &mut session, *answer.last().unwrap());
        answer.push(next);
        gaps.push(sorted_gap(&model.step_logits(0).unwrap()));
    }
    Runner::close(&mut model, u64::MAX, session);
    model.keep_read_logits(false);
    (answer, gaps)
}

#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC"]
fn gpu_the_self_check_knows_its_model_and_goes_through_the_front() {
    let tokenizer = vocabulary();
    let end = [tokenizer.special("<|im_end|>").unwrap()];
    let path = std::env::temp_dir().join(format!("rllm-self-check-{}.json", std::process::id()));
    // One token of this vocabulary is one byte, so the long question is 16K tokens here.
    const CONTEXT: usize = 24_000;
    let fixture = Fixture::new().unwrap();
    let flags = Flags {
        timeout_ms: Some(20_000),
        ..Flags::default()
    };
    let checked = fixture.with_kv(&FP8, 2, CONTEXT, 2 * CONTEXT, |model| {
        let check = |plan: Plan, model: &mut rllm_runtime::model::Model<'_>| {
            let started = Instant::now();
            let checked = plan.run(&mut &mut *model, &tokenizer, &end);
            println!("CHECK {checked:?} in {:?}", started.elapsed());
            checked
        };
        // What the check has to find, found here. Made-up weights have close calls anywhere, so
        // none counts as one at first.
        let write = |least: f32, model: &mut Model<'_>| {
            let mut writes = plan("--write-self-check", &path);
            writes.min_gap = least;
            check(writes, model)
        };
        let read = || -> Value { serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap() };
        let numbers = |answer: &Value, field: &str| -> Vec<f64> {
            let list = answer[field].as_array().unwrap();
            list.iter().map(|x| x.as_f64().unwrap()).collect()
        };
        let mut expected = Vec::new();
        for (name, prompt, most) in self_check::prompts(&tokenizer).unwrap() {
            let (tokens, gaps) = answered(model, &prompt, most, end[0]);
            println!("GAPS {name}: {} tokens, gaps {gaps:?}", tokens.len());
            expected.push((name, prompt.len(), tokens, gaps));
        }
        assert_eq!(write(0.0, model), Ok(false));
        let file = read();
        for (answer, (name, _, tokens, gaps)) in
            file["answers"].as_array().unwrap().iter().zip(&expected)
        {
            let kept: Vec<u32> = numbers(answer, "tokens")
                .iter()
                .map(|&t| t as u32)
                .collect();
            let measured: Vec<f32> = numbers(answer, "gaps").iter().map(|&g| g as f32).collect();
            assert_eq!((&kept, &measured), (tokens, gaps), "{name}");
        }
        assert_eq!(check(plan("--self-check", &path), model), Ok(true));
        // Thresholds that cut: each answer ends before its first gap below, and the first answer
        // cut before MIN_TOKENS is refused. What is cut where comes from the gaps measured here.
        for least in [0.25, 0.5, 1.0] {
            let cuts: Vec<usize> = expected
                .iter()
                .map(|e| e.3.iter().position(|&g| g < least).unwrap_or(e.3.len()))
                .collect();
            let written = write(least, model);
            match cuts.iter().position(|&at| at < MIN_TOKENS) {
                Some(q) => {
                    let (name, at) = (expected[q].0, cuts[q]);
                    let said = format!(
                        "the {name} question: token {at} is a near tie, gap {:.3}",
                        expected[q].3[at]
                    );
                    let refused = written.unwrap_err();
                    assert!(refused.why.contains(&said), "{least}: {refused}");
                    println!("CUT by {least}: refused, {name} at {at}");
                }
                None => {
                    assert_eq!(written, Ok(false), "{least}");
                    let kept: Vec<usize> = read()["answers"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|a| numbers(a, "tokens").len())
                        .collect();
                    assert_eq!(kept, cuts, "{least}");
                    assert_eq!(check(plan("--self-check", &path), model), Ok(true));
                    println!("CUT by {least}: kept {cuts:?}");
                }
            }
        }
        std::fs::write(&path, file.to_string()).unwrap();
        let known = file;
        // A threshold that every token misses: no file.
        let refused = write(1e9, model).unwrap_err();
        assert_eq!(refused.code, Code::SelfCheck);
        assert!(refused.why.contains("has to change"), "{refused}");
        std::fs::write(&path, known.to_string()).unwrap();

        let front = fixture.front(&FP8, 10, CONTEXT)?;
        attach(model, front, &cards(), &flags).unwrap();
        let prompts = |model: &rllm_runtime::model::Model<'_>| {
            let totals = model.front_totals().unwrap();
            (totals.prompts, totals.fell_back)
        };
        let before = prompts(model);
        assert_eq!(check(plan("--self-check", &path), model), Ok(true));
        assert_eq!(prompts(model), (before.0 + 1, before.1));

        // One token of the long answer.
        let mut wrong = known.clone();
        let token = &mut wrong["answers"][1]["tokens"][0];
        *token = json!((token.as_u64().unwrap() + 1) % 1000);
        std::fs::write(&path, wrong.to_string()).unwrap();
        let failed = check(plan("--self-check", &path), model).unwrap_err();
        assert_eq!(failed.code, Code::SelfCheck);
        assert!(failed.why.contains("long: token 0"), "{failed}");

        // The front dies in the middle: right on one card, and no error of the server.
        std::fs::write(&path, known.to_string()).unwrap();
        model.front_mut().unwrap().poke(Some(Poke::FailAt(3)));
        assert_eq!(check(plan("--self-check", &path), model), Ok(true));
        assert!(model.front().unwrap().error().is_some());
        assert_eq!(prompts(model).1, before.1 + 1);
        Ok(())
    });
    std::fs::remove_file(&path).unwrap();
    checked.unwrap();
}

/// Everything that a test process with this server in it prints is searched: the lines of the
/// runtime, of a front that dies on a prompt of a client, and of every request.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC"]
fn gpu_nothing_that_a_client_sent_is_in_the_log() {
    if std::env::var_os(CHILD).is_some() {
        return marked_requests();
    }
    let output = Command::new(std::env::current_exe().unwrap())
        .env(CHILD, "1")
        .args(["--ignored", "--nocapture", "--exact"])
        .arg("gpu_nothing_that_a_client_sent_is_in_the_log")
        .output()
        .unwrap();
    let said = [output.stdout, output.stderr].concat();
    let said = String::from_utf8_lossy(&said);
    assert!(output.status.success(), "{said}");
    let count = |what: &str| said.matches(what).count();
    println!(
        "{} bytes of log, {} requests finished, {} lines of ignored fields",
        said.len(),
        count("finished, prompt"),
        count("ignored fields: ")
    );
    assert!(count("finished, prompt") > 10 && count("ignored fields: ") > 2);
    assert!(said.contains("every prompt reads on one card from now on"));
    assert!(said.contains("THE END OF THE REQUESTS"), "{said}");
    let found: Vec<&str> = said.lines().filter(|l| l.contains(MARK)).collect();
    assert!(found.is_empty(), "{found:?}");
}

fn marked_requests() {
    const CONTEXT: usize = 24_000;
    let setup = Setup {
        context: CONTEXT,
        patience: Duration::from_secs(300),
        ..Setup::default()
    };
    let tokenizer = vocabulary();
    let engine = engine_over(&setup, tokenizer.clone(), move |worker, left| {
        let run = || {
            let fixture = Fixture::new()?;
            let front = fixture.front(&FP8, 10, CONTEXT)?;
            fixture.with_kv(&FP8, 2, CONTEXT, 2 * CONTEXT, |model| {
                attach(model, front, &cards(), &Flags::default()).unwrap();
                model.keep_prefixes(Some(2 << 30))?;
                model.front_mut().unwrap().poke(Some(Poke::FailAt(2)));
                let ended = worker.run(&mut *model);
                let [mapped, reserved, ..] = model.kv_pages();
                let _ = left.send((mapped, reserved));
                Ok(ended)
            })
        };
        run().map_err(|e| e.to_string())?
    });
    let server = Server::over(setup, tokenizer, engine);
    server.wait("ready", |s| s.get("/health").status == 200);
    let mut marks = Marks(0);
    // Its prompt goes through the front, which dies of it.
    let long: String = (0..1500).map(|_| marks.next()).collect();
    let long = json!({"prompt": long, "max_tokens": 2});
    assert_eq!(server.post(TEXT, &long).status, 200);
    for (path, body) in right(&mut marks) {
        assert_eq!(server.post(path, &body).status, 200, "{path}");
        for changed in changes(&body, &mut marks).iter().step_by(7) {
            server.post(path, changed);
        }
        drop(server.open(path, &body));
    }
    let (stop, stopped) = mpsc::channel();
    std::thread::spawn(move || {
        server.stop();
        let _ = stop.send(());
    });
    stopped.recv_timeout(Duration::from_secs(60)).unwrap();
    println!("THE END OF THE REQUESTS");
}
