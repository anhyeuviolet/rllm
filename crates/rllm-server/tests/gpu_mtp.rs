//! The server with the MTP layer, over the real `Model` with made-up weights and a made-up layer,
//! set up as `rllm-server --mtp` sets it up (`drafts::attach`). The drafts of a made-up layer are
//! never right, so they are the tokens that the same answer drew before (`Model::recall_drafts`):
//! the second time a request is asked, its rounds settle up to four tokens, and slices of several
//! tokens reach the server.
//!
//! `--release`: the host side of kept prefixes is slow without optimizations.
#[allow(dead_code)]
mod common;

use base64::{Engine, prelude::BASE64_STANDARD};
use common::*;
use rllm_cuda::Card;
use rllm_runtime::{
    kv_format::{FP4, FP8, KvFormat},
    model::{
        Model,
        mtp::{DraftHead, Mtp, MtpWeights},
        testing::Fixture,
    },
};
use rllm_server::{
    drafts,
    exit::{Code, Failure},
    front::{Cards, Flags, attach},
    self_check::{self, Plan},
};
use rllm_text::tokenizer::Tokenizer;
use serde_json::{Map, Value, json};
use std::{
    collections::BTreeMap,
    io::{BufRead, BufReader},
    net::TcpStream,
    ops::Deref,
    panic::{AssertUnwindSafe, catch_unwind},
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

/// Tokens that a model of the real shape draws from.
const VOCAB: u32 = 248_320;
const BLOCK: usize = 2048;
const NAMES: [&str; 6] = [
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
];
/// A prompt of three chunks goes through the front, and one of two blocks comes back from the kept
/// prefixes.
const CONTEXT: usize = 4 * BLOCK + 512;

/// Every token that the model may draw has a text, and the control tokens are among them.
fn vocabulary() -> Arc<Tokenizer> {
    static TOKENIZER: std::sync::OnceLock<Arc<Tokenizer>> = std::sync::OnceLock::new();
    let load = || {
        let dir = std::env::temp_dir().join(format!("rllm-server-mtp-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let texts = VOCAB - NAMES.len() as u32;
        let line = |id: u32| {
            let text = u8::try_from(id).map_or_else(|_| format!("{id:05x} ").into(), |b| vec![b]);
            format!("{} {id}\n", BASE64_STANDARD.encode(text))
        };
        let lines: String = (0..texts).map(line).collect();
        let added: Map<_, _> = (texts..)
            .zip(NAMES)
            .map(|(id, name)| (id.to_string(), json!({"content": name})))
            .collect();
        let config = json!({"added_tokens_decoder": added}).to_string();
        std::fs::write(dir.join("tiktoken.model"), lines).unwrap();
        std::fs::write(dir.join("tokenizer_config.json"), config).unwrap();
        let tokenizer = Tokenizer::load(&dir).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        Arc::new(tokenizer)
    };
    TOKENIZER.get_or_init(load).clone()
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

/// The flags of `rllm-server --mtp`.
fn mtp_flags() -> drafts::Flags {
    drafts::Flags {
        on: true,
        ..drafts::Flags::default()
    }
}

/// Bytes that the plan counts for the weights of the made-up layer, about those of the real one;
/// what it then took is held to the plan.
const MADE_UP: usize = 870 << 20;

/// What other programs hold of the card before the model opens, as `rllm-server` asks it.
fn others() -> u64 {
    rllm_cuda::held_by_others(0).expect("the card").bytes
}

/// Two sessions of `context` positions, on pages that came from the room on the card unless
/// `given`, beside `others` bytes of other programs.
fn serving(context: usize, given: bool, others: u64) -> drafts::Serving {
    drafts::Serving {
        sessions: 2,
        context,
        pages_given: given,
        others,
    }
}

/// A made-up layer as `rllm-server --mtp` loads the real one: the pages of the plan for sessions
/// of `capacity` positions, and the 2-bit head. `format` is that of the model, as `Mtp::load` has it.
fn made_up(
    model: &Model<'_>,
    format: &'static KvFormat,
    capacity: usize,
    pages: usize,
) -> rllm_runtime::Result<Mtp> {
    let weights = MtpWeights::made_up(model)?;
    Mtp::new(
        model,
        weights,
        format,
        capacity,
        2,
        pages,
        DraftHead::TwoBit,
    )
}

/// What the plan of the layer said, line by line.
type Said = Arc<std::sync::Mutex<Vec<String>>>;

/// The server over the made-up model, two sessions, a front of ten layers on the same card and
/// kept prefixes, with the MTP layer if `mtp`. What its plan said goes to `said`.
fn serve(mtp: bool, said: Said) -> Server {
    let setup = Setup {
        context: CONTEXT,
        drain: Duration::from_secs(60),
        patience: Duration::from_secs(600),
        ..Setup::default()
    };
    let engine = engine_over(&setup, vocabulary(), move |worker, left| {
        let run = || {
            let others = others();
            let fixture = Fixture::new()?;
            let front = fixture.front(&FP8, 10, CONTEXT)?;
            fixture.with_kv(&FP8, 2, CONTEXT, 2 * CONTEXT, |model| {
                let flags = Flags {
                    timeout_ms: Some(30_000),
                    ..Flags::default()
                };
                attach(model, front, &cards(), &flags).map_err(invalid)?;
                if mtp {
                    let load = |model: &Model<'_>, pages| made_up(model, &FP8, CONTEXT, pages);
                    let say = |line: String| {
                        println!("{line}");
                        said.lock().unwrap().push(line);
                    };
                    let flags = mtp_flags();
                    let serving = serving(CONTEXT, false, others);
                    drafts::attach(model, &flags, serving, Some(MADE_UP), load, say)
                        .map_err(|f| invalid(f.to_string()))?;
                    model.recall_drafts(true);
                }
                model.keep_prefixes(Some(4 << 30))?;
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

/// A server that is stopped when the test ends by a panic too. One left running keeps the files of
/// its `Fixture` (`rllm-model-<pid>` in the temp dir, made with `create_dir`) for as long as the
/// process lives, and the next test of the process then fails to make its own: `AlreadyExists`.
struct Stops(Option<Server>);

impl Stops {
    fn stop(mut self) {
        self.0.take().unwrap().stop();
    }
}

impl Deref for Stops {
    type Target = Server;

    fn deref(&self) -> &Server {
        self.0.as_ref().unwrap()
    }
}

impl Drop for Stops {
    fn drop(&mut self) {
        // Its own failure is not told over the one that is being unwound.
        if let Some(server) = self.0.take() {
            let _ = catch_unwind(AssertUnwindSafe(|| server.stop()));
        }
    }
}

fn invalid(why: String) -> rllm_runtime::RuntimeError {
    rllm_runtime::RuntimeError::Invalid(why)
}

/// A prompt that differs from those of other seeds in every block.
fn prompt(seed: u64, len: usize) -> Vec<u32> {
    (0..len as u64)
        .map(|i| ((i * i * 7919 + seed * 104_729 + i * seed) % u64::from(VOCAB - 6)) as u32)
        .collect()
}

/// One request of the comparison.
#[derive(Clone)]
struct Ask {
    name: &'static str,
    path: &'static str,
    body: Value,
    headers: Vec<(&'static str, &'static str)>,
}

fn text(name: &'static str, prompt: &[u32], count: usize, more: Value) -> Ask {
    let mut body = json!({"model": MODEL, "prompt": prompt, "max_tokens": count,
        "temperature": 1, "seed": 7, "stream": true, "stream_options": {"include_usage": true}});
    body.as_object_mut()
        .unwrap()
        .extend(more.as_object().unwrap().clone());
    if body["stream"] == false {
        body.as_object_mut().unwrap().remove("stream_options");
    }
    Ask {
        name,
        path: TEXT,
        body,
        headers: Vec::new(),
    }
}

fn with(ask: Ask, header: (&'static str, &'static str)) -> Ask {
    let mut ask = ask;
    ask.headers.push(header);
    ask
}

/// The requests: completions to `max_tokens` and to end tokens, greedy and sampled, streamed and
/// not; chat with tools and thinking; `/v1/messages`; a prompt through the front; one from the kept
/// prefixes; one without drafts; and two whose MTP layer fails.
fn asks() -> Vec<Ask> {
    let tools = json!([{"type": "function", "function": {"name": "stock",
        "parameters": {"type": "object", "properties": {"code": {"type": "string"}}}}}]);
    let chat = json!({"model": MODEL, "max_tokens": 40, "temperature": 1, "seed": 5,
        "stream": true, "stream_options": {"include_usage": true}, "tools": tools,
        "chat_template_kwargs": {"enable_thinking": true},
        "messages": [{"role": "system", "content": "Be brief."},
                     {"role": "user", "content": "Kho 137 còn bao nhiêu thùng sơn?"}]});
    let messages = json!({"model": MODEL, "max_tokens": 40, "temperature": 1, "seed": 9,
        "stream": true, "thinking": {"type": "enabled", "budget_tokens": 2000},
        "tools": [{"name": "Bash", "input_schema": {"type": "object",
            "properties": {"command": {"type": "string"}}}}],
        "messages": [{"role": "user", "content": "List the files."}]});
    // Two at a time, as [`ask_all`] sends them.
    vec![
        text("sampled", &prompt(1, 300), 48, json!({"ignore_eos": true})),
        with(
            text(
                "no drafts",
                &prompt(7, 300),
                30,
                json!({"ignore_eos": true}),
            ),
            ("x-rllm-mtp", "off"),
        ),
        greedy(),
        text(
            "unstreamed",
            &prompt(3, 200),
            33,
            json!({"stream": false, "seed": 3}),
        ),
        Ask {
            name: "chat",
            path: CHAT,
            body: chat,
            headers: Vec::new(),
        },
        Ask {
            name: "messages",
            path: "/v1/messages",
            body: messages,
            headers: Vec::new(),
        },
        text(
            "front",
            &prompt(5, 3 * BLOCK + 3),
            20,
            json!({"temperature": 0}),
        ),
        text("kept", &prompt(6, 2 * BLOCK + 100), 24, json!({})),
        with(
            text("fails in a round", &prompt(8, 300), 30, json!({})),
            ("x-rllm-poke", "mtp:round"),
        ),
        with(
            text("fails when it reads", &prompt(9, 300), 30, json!({})),
            ("x-rllm-poke", "mtp:read"),
        ),
        text("kept again", &prompt(6, 2 * BLOCK + 100), 24, json!({})),
    ]
}

/// A greedy answer that ends at `max_tokens`, inside a slice once there are drafts.
fn greedy() -> Ask {
    text("greedy", &prompt(2, 500), 37, json!({"temperature": 0}))
}

/// Asks two at a time, as two sessions, and gives what each reply said and in how many events.
/// After each pair the kept prefixes settle, so that every server keeps the same.
fn ask_all(server: &Server, asks: &[Ask]) -> Vec<(BTreeMap<String, Value>, usize)> {
    let mut out = Vec::new();
    for pair in asks.chunks(2) {
        let open = |ask: &Ask| {
            let headers: Vec<(&str, &str)> = ask.headers.to_vec();
            send(server.at, "POST", ask.path, &headers, &ask.body.to_string())
        };
        let opened: Vec<_> = pair.iter().map(open).collect();
        out.extend(opened.into_iter().map(|reply| said(&receive(reply))));
        settle(server);
    }
    out
}

/// Waits until nothing runs and the kept prefixes stay as they are.
fn settle(server: &Server) {
    server.wait("idle", |s| s.running() == 0 && s.waiting() == 0);
    let blocks = || server.metric("rllm:prefix_cache_blocks");
    let mut before = blocks();
    loop {
        std::thread::sleep(Duration::from_millis(1_200));
        let now = blocks();
        if now == before {
            return;
        }
        before = now;
    }
}

/// The value of `name` with the label `label`, such as `stage="round"`.
fn labelled(server: &Server, name: &str, label: &str) -> u64 {
    let text = server.get("/metrics").body;
    let line = text
        .lines()
        .find(|l| l.starts_with(&format!("{name}{{")) && l.contains(&format!(",{label}}}")));
    let line = line.unwrap_or_else(|| panic!("no {name} {label} in\n{text}"));
    line.rsplit(' ').next().unwrap().parse::<f64>().unwrap() as u64
}

/// A request that is cancelled while it draws: the client leaves after the first events.
fn cancel(server: &Server) {
    let ask = text(
        "cancelled",
        &prompt(11, 400),
        200,
        json!({"ignore_eos": true}),
    );
    let mut reply = send(server.at, "POST", TEXT, &[], &ask.body.to_string());
    let mut line = String::new();
    let mut events = 0;
    while events < 4 {
        line.clear();
        assert!(reply.read_line(&mut line).unwrap() > 0);
        events += usize::from(line.starts_with("data: "));
    }
    drop::<BufReader<TcpStream>>(reply);
    server.wait("the cancel", |s| s.running() == 0);
}

/// The same requests to a server without and with `--mtp` give the same text, finish reason, usage
/// and contents of their events: completions to `max_tokens` and to end tokens in the middle of a
/// slice and to a stop string in the middle of a slice, chat with tools and thinking,
/// `/v1/messages`, two sessions at a time, a prompt through the front and one from kept prefixes,
/// `x-rllm-mtp: off` beside one that drafts, and requests whose layer fails, which `/metrics`
/// counts. A request cancelled between rounds leaves nothing behind. Without `--mtp`, `/metrics`
/// has nothing of drafts.
#[test]
#[ignore = "requires CUDA with 14 GB free, and NVRTC. Takes minutes"]
fn gpu_answers_with_drafts_are_those_without() {
    let uuid = server_card();
    // Every server is asked the same in the same order: first the greedy answer alone, then all
    // twice, with a cancelled request after each time.
    let passes = |server: &Server, asks: &[Ask]| -> Vec<Vec<(BTreeMap<String, Value>, usize)>> {
        (0..2)
            .map(|_| {
                let replies = ask_all(server, asks);
                cancel(server);
                replies
            })
            .collect()
    };
    let server = Stops(Some(serve(false, Said::default())));
    let sampler = Sampler::start(&uuid);
    let metrics = server.get("/metrics").body;
    assert!(
        !metrics.contains("draft") && !metrics.contains("mtp"),
        "{metrics}"
    );
    let probe = ask_all(&server, &[greedy()]);
    // A stop string in the middle of what the greedy one said.
    let said = probe[0].0[".choices[0].text"].as_str().unwrap().to_string();
    let words: Vec<&str> = said.split_inclusive(' ').collect();
    let stop = words[words.len() / 2].trim_end().to_string();
    assert!(stop.len() >= 5, "{said}");
    let mut stopped = greedy();
    stopped.name = "stop string";
    stopped.body["stop"] = json!([stop]);
    let mut asks = asks();
    asks.insert(4, stopped);
    let plain = passes(&server, &asks);
    let stopped = &plain[0][4].0;
    assert_eq!(stopped[".choices[0].finish_reason"], "stop");
    assert_eq!(stopped[".choices[0].stop_reason"], json!(stop));
    let cached = ".usage.prompt_tokens_details.cached_tokens";
    assert_eq!(plain[0].last().unwrap().0[cached], 2 * BLOCK);
    let base = sampler.peak();
    println!("PEAK of the card without the layer {base} MiB at 100 ms");
    server.stop();

    let plan = Said::default();
    // What `nvidia-smi` says the card holds before this server starts, programs of others included.
    // On a desktop it may be more than CUDA says of them (the plan counts those of CUDA), so only
    // the growth is held to the plan, not the whole.
    let before = held_now(&uuid);
    let server = Stops(Some(serve(true, plan.clone())));
    // From when it is ready: what loading takes for a moment is not what serving holds.
    let card = Sampler::start(&uuid);
    assert_eq!(ask_all(&server, &[greedy()]), probe, "the greedy probe");
    let drafted = passes(&server, &asks);
    for (pass, (plain, drafted)) in plain.iter().zip(&drafted).enumerate() {
        for ((ask, (want, events)), (got, now)) in asks.iter().zip(plain).zip(drafted) {
            assert_eq!(got, want, "{} in pass {pass}", ask.name);
            println!(
                "{}: {events} events without drafts, {now} with, pass {pass}",
                ask.name
            );
        }
    }
    // The second time, slices of several tokens reached the stream.
    assert!(
        drafted[1][0].1 < plain[1][0].1,
        "{} events",
        drafted[1][0].1
    );
    server.wait("idle", |s| s.running() == 0 && s.waiting() == 0);
    let metrics = server.get("/metrics").body;
    let ours: Vec<&str> = metrics
        .lines()
        .filter(|l| l.contains("draft") || l.contains("mtp"))
        .filter(|l| !l.starts_with('#'))
        .collect();
    println!("{}", ours.join("\n"));
    let at = |place: &str| labelled(&server, "rllm:draft_accepted_per_position_total", place);
    assert!(server.metric("rllm:draft_rounds_total") > 0);
    assert!(at("position=\"2\"") > 0, "no round settled four tokens");
    assert!(at("position=\"0\"") >= at("position=\"1\""));
    let accepted = server.metric("rllm:draft_accepted_tokens_total");
    assert_eq!(
        accepted,
        (0..3)
            .map(|i| at(&format!("position=\"{i}\"")))
            .sum::<u64>()
    );
    for stage in ["round", "read"] {
        let faults = labelled(
            &server,
            "rllm:mtp_faults_total",
            &format!("stage=\"{stage}\""),
        );
        assert_eq!(faults, 2, "{stage}");
    }
    assert!(server.metric("rllm:mtp_sessions_without_total") >= 2);
    assert_eq!(server.metric("rllm:mtp_kv_pages_used"), 0);
    assert_eq!(server.metric("rllm:kv_pages_used"), 0);
    assert_eq!(server.metric("rllm:requests_failed_total"), 0);
    std::fs::write(std::env::temp_dir().join("rllm-mtp-metrics.txt"), &metrics).unwrap();
    // This server never made the card hold more than the plan said it would at its peak. The plan
    // counts what CUDA says (`mem_get_info`), and `nvidia-smi` may see more held by other programs
    // than CUDA does, so what is compared is how much the card grew from before the server started
    // to its peak, with what other programs held at the start taken off the plan.
    let peak = card.peak();
    let said = plan.lock().unwrap().clone();
    let loaded = said.iter().find(|l| l.starts_with("MTP plan as loaded"));
    // The number just before `after`, in MiB, of the line of the plan.
    let number = |after: &str| {
        let (head, _) = loaded?.split_once(after)?;
        head.rsplit(' ').next()?.parse::<f64>().ok()
    };
    let planned = number(" MiB at its peak").unwrap_or_else(|| panic!("no peak in {said:?}"));
    let others = number(" of it at the start").unwrap_or_else(|| panic!("no others in {said:?}"));
    let allowed = planned - others;
    let grew = f64::from(peak) - f64::from(before);
    println!(
        "PEAK of the card {peak} MiB at 100 ms, {before} MiB before the server: it grew by {grew:.0} \
         MiB; the plan said {planned:.1} MiB at its peak with {others:.1} of other programs at the \
         start, so {allowed:.1} MiB for the server, and {TOLERANCE_MIB} MiB more are allowed"
    );
    assert!(
        grew <= allowed + TOLERANCE_MIB,
        "the card grew by {grew:.0} MiB ({before} to {peak}), {:.0} MiB over the {allowed:.1} of the \
         plan, {said:?}",
        grew - allowed
    );
    server.stop();
}

/// What the growth of the card may be over the plan, in MiB: nothing. No tolerance was ever
/// measured, and none is taken.
///
/// On a desktop card the reading moves by hundreds of MiB by itself, and it was measured: on the
/// RTX 4060 Ti with its desktop, nothing of the tests on it (two runs of 600 s, a reading every 100
/// ms), the card held 1,254 to 1,874 MiB, then 1,663 to 2,020, and the most of 300 s of readings
/// was above the first of them by 355 and 155 MiB in the median, 468 and 332 at most. It stays put
/// for minutes (1,688 MiB from 240 to 330 s) and then moves by up to 254 MiB within 30 s. So a pass
/// or a fail of this test on such a card says nothing about the plan. The yardstick is a run on a
/// card that no other program moves. (WDDM gives no memory by process, so there is no other on
/// Windows.)
const TOLERANCE_MIB: f64 = 0.0;

/// The UUID and `memory.used` of `nvidia-smi`, one line for every card.
const USED: [&str; 2] = [
    "--query-gpu=uuid,memory.used",
    "--format=csv,noheader,nounits",
];

/// The UUID of the card that the server of these tests runs on, CUDA0, as `nvidia-smi` knows it:
/// CUDA and `nvidia-smi` may count the cards in another order.
fn server_card() -> String {
    let cards = rllm_cuda::list_cards().expect("the cards");
    let card = cards.into_iter().find(|card| card.ordinal == 0);
    card.expect("CUDA0").uuid
}

/// The most `memory.used` of the card `uuid` in lines of [`USED`], in MiB: lines of other cards
/// are not its.
fn most_used<S: AsRef<str>>(lines: impl IntoIterator<Item = S>, uuid: &str) -> Option<u32> {
    let used = |line: &str| {
        let (card, used) = line.split_once(',')?;
        let ours = card.trim().eq_ignore_ascii_case(uuid.trim());
        ours.then(|| used.trim().parse().ok()).flatten()
    };
    lines.into_iter().filter_map(|l| used(l.as_ref())).max()
}

/// What `nvidia-smi` says the card `uuid` holds now, in MiB.
fn held_now(uuid: &str) -> u32 {
    let out = std::process::Command::new("nvidia-smi")
        .args(USED)
        .output()
        .expect("nvidia-smi");
    let text = String::from_utf8_lossy(&out.stdout);
    most_used(text.lines(), uuid).unwrap_or_else(|| panic!("no memory.used of {uuid} in {text:?}"))
}

/// Of the cards that a machine with two of them lists, the one of the server is read, also where
/// the other holds more, in one reading and in several.
#[test]
fn the_card_of_the_server_is_read_alone() {
    let once = "GPU-0e5b, 15000\nGPU-6bbb, 1200\n";
    assert_eq!(most_used(once.lines(), "gpu-6BBB"), Some(1200));
    let samples = "GPU-0e5b, 15000\nGPU-6bbb, 1200\nGPU-0e5b, 15100\nGPU-6bbb, 1250\n";
    assert_eq!(most_used(samples.lines(), "GPU-6bbb"), Some(1250));
    assert_eq!(most_used(["GPU-6bbb, [N/A]"], "GPU-6bbb"), None);
    assert_eq!(most_used(["GPU-0e5b, 15000"], "GPU-6bbb"), None);
}

/// `nvidia-smi` every 100 ms: the most memory that the card `uuid` held meanwhile, in MiB.
struct Sampler {
    child: std::process::Child,
    peak: Option<std::thread::JoinHandle<u32>>,
}

impl Sampler {
    fn start(uuid: &str) -> Self {
        let mut child = std::process::Command::new("nvidia-smi")
            .args(USED)
            .args(["-lms", "100"])
            .stdout(std::process::Stdio::piped())
            .spawn()
            .expect("nvidia-smi");
        let out = BufReader::new(child.stdout.take().unwrap());
        let uuid = uuid.to_string();
        let peak = std::thread::spawn(move || {
            let lines = out.lines().map_while(Result::ok);
            most_used(lines, &uuid).unwrap_or(0)
        });
        Self {
            child,
            peak: Some(peak),
        }
    }

    fn peak(mut self) -> u32 {
        let _ = self.child.kill();
        let _ = self.child.wait();
        self.peak.take().unwrap().join().unwrap()
    }
}

impl Drop for Sampler {
    /// A test that panics does not leave an `nvidia-smi` that samples for as long as the machine runs.
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn plan(flag: &str, path: &Path, format: &'static KvFormat) -> Result<Plan, Failure> {
    let mut flags = self_check::Flags::default();
    let value = || Some(path.to_str().unwrap().to_string());
    flags.take(flag, value).unwrap().unwrap();
    Plan::new(&flags, None, format)
}

/// The self-check of the start with `--mtp`: the answers that a model without the layer wrote are
/// those that it gives with it, also when its rounds settle several tokens, and the answers that
/// it writes with the layer are those without, for they are written one token a step.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC"]
fn gpu_the_self_check_passes_with_drafts() {
    self_check_passes_with_drafts(&FP8, &FP4);
}

/// The same in FP4, layer and all.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC"]
fn gpu_the_self_check_passes_with_drafts_in_fp4() {
    self_check_passes_with_drafts(&FP4, &FP8);
}

/// With keys and values in `format`. A server in the format `other` refuses the answers.
fn self_check_passes_with_drafts(format: &'static KvFormat, other: &'static KvFormat) {
    // One token of this vocabulary is one byte, so the long question is 16K tokens here.
    const CHECKED: usize = 24_000;
    let tokenizer = vocabulary();
    let end = [tokenizer.special("<|im_end|>").unwrap()];
    let dir = std::env::temp_dir();
    let name = format!("rllm-self-check-mtp-{format}-{}", std::process::id());
    let path = dir.join(format!("{name}.json"));
    let again = dir.join(format!("{name}-2.json"));
    // What an earlier run left is not read as this one's, and what this one writes is removed when
    // the test ends, by a panic too.
    let _files = Files::fresh([&path, &again]);
    let others = others();
    let fixture = Fixture::new().unwrap();
    let checked = fixture.with_kv(format, 2, CHECKED, 2 * CHECKED, |model| {
        let mut writes = plan("--write-self-check", &path, format).unwrap();
        writes.min_gap = 0.0;
        assert_eq!(writes.run(&mut &mut *model, &tokenizer, &end), Ok(false));
        let load = |model: &Model<'_>, pages| made_up(model, format, CHECKED, pages);
        let say = |line: String| println!("{line}");
        let serving = serving(CHECKED, false, others);
        drafts::attach(model, &mtp_flags(), serving, Some(MADE_UP), load, say).unwrap();
        model.recall_drafts(true);
        for _ in 0..2 {
            let checks = plan("--self-check", &path, format).unwrap();
            assert_eq!(checks.run(&mut &mut *model, &tokenizer, &end), Ok(true));
        }
        let stats = model.draft_stats().unwrap();
        println!("SELF-CHECK with drafts: {stats:?}");
        assert!(stats.accepted > 0, "no draft was right");
        let refused = plan("--self-check", &path, other).unwrap_err().to_string();
        assert!(refused.contains(&format!("KV {other}")), "{refused}");
        let mut writes = plan("--write-self-check", &again, format).unwrap();
        writes.min_gap = 0.0;
        assert_eq!(writes.run(&mut &mut *model, &tokenizer, &end), Ok(false));
        let read = |p: &Path| std::fs::read_to_string(p).unwrap();
        assert_eq!(read(&again), read(&path), "written with the layer");
        Ok(())
    });
    checked.unwrap();
}

/// Files of a test, removed when it ends, by a panic too, and before it starts.
struct Files(Vec<PathBuf>);

impl Files {
    fn fresh<'a>(paths: impl IntoIterator<Item = &'a PathBuf>) -> Self {
        let files = Self(paths.into_iter().cloned().collect());
        files.remove();
        files
    }

    fn remove(&self) {
        for p in &self.0 {
            let _ = std::fs::remove_file(p);
        }
    }
}

impl Drop for Files {
    fn drop(&mut self) {
        self.remove();
    }
}

/// A plan that does not fit is refused before the layer loads, by its cause: one that this server
/// alone does not fit (a ceiling below its peak, pages of `--kv-pages` that hold too few tokens)
/// with the exit code of a wrong flag, one that does not fit beside what other programs hold now
/// with that of memory; and the plan of a layer that fits is held to what it took.
#[test]
#[ignore = "requires CUDA with 9 GB free, and NVRTC"]
fn gpu_a_plan_that_does_not_fit_is_refused_before_anything_loads() {
    let others = others();
    let fixture = Fixture::new().unwrap();
    fixture
        .with_kv(&FP8, 2, CONTEXT, 2 * CONTEXT, |model| {
            let loads = std::cell::Cell::new(0);
            let load = |model: &Model<'_>, pages: usize| {
                loads.set(loads.get() + 1);
                made_up(model, &FP8, CONTEXT, pages)
            };
            let flags = mtp_flags();
            let alone = serving(CONTEXT, false, others);
            let plan = drafts::Plan::new(model, &flags, alone, Some(MADE_UP))
                .map_err(|f| invalid(f.to_string()))?;
            let own = plan.own_peak() >> 20;
            let mut lines = Vec::new();
            // The ceiling below the peak of this server alone, with pages that --kv-pages asked for:
            // the same at every try. Fewer pages would fit, and are named: without --min-capacity no
            // number of tokens is asked.
            let given = serving(CONTEXT, true, others);
            let low = drafts::Flags {
                ceiling_mib: Some(own - 100),
                ..mtp_flags()
            };
            let said = |line: String| lines.push(line);
            let refused = drafts::attach(model, &low, given, Some(MADE_UP), load, said);
            let refused = refused.unwrap_err();
            assert_eq!(refused.code, Code::Config, "{refused}");
            assert!(
                refused.why.starts_with("--mtp: this server would hold"),
                "{refused}"
            );
            assert!(refused.why.contains("would fit"), "{refused}");
            assert!(!refused.why.contains("--min-capacity"), "{refused}");
            assert!(lines[0].starts_with("MTP plan: KV"), "{lines:?}");
            // With as many tokens asked as the model holds now, no fewer pages do.
            let all = drafts::Flags {
                min_capacity: Some(model.kv_tokens()),
                ..low.clone()
            };
            let refused = drafts::attach(model, &all, alone, Some(MADE_UP), load, |_| {});
            let refused = refused.unwrap_err();
            assert_eq!(refused.code, Code::Config, "{refused}");
            assert!(refused.why.contains("--min-capacity"), "{refused}");
            assert!(!refused.why.contains("would fit"), "{refused}");
            // When others hold a GiB more, it fits alone, but not beside them: maybe at the next try.
            let busy = drafts::Flags {
                ceiling_mib: Some(own - 512),
                ..mtp_flags()
            };
            let more_others = serving(CONTEXT, true, others + (1 << 30));
            let mut lines = Vec::new();
            let said = |line: String| lines.push(line);
            let refused = drafts::attach(model, &busy, more_others, Some(MADE_UP), load, said);
            let refused = refused.unwrap_err();
            assert_eq!(refused.code, Code::Memory, "{refused}\n{lines:?}");
            assert!(refused.why.contains("other programs"), "{refused}");
            let more = drafts::Flags {
                min_capacity: Some(model.kv_tokens() + 1),
                ..mtp_flags()
            };
            let alone = serving(CONTEXT, false, others);
            let few = drafts::attach(model, &more, alone, Some(MADE_UP), load, |_| {});
            assert!(few.unwrap_err().why.contains("--min-capacity"));
            assert_eq!(loads.get(), 0, "a layer loaded");
            assert!(model.mtp().is_none());
            // A tight plan, as a start with a suggested --kv-pages has: all the tokens of the model
            // asked for, and a ceiling less than half the pages of the layer over the peak. Once
            // loaded, its pages are not counted again.
            let slack = (plan.mtp.pages * plan.mtp.page_bytes) as u64 / 2;
            let tight = drafts::Flags {
                min_capacity: Some(model.kv_tokens()),
                ceiling_mib: Some((plan.peak() + slack) >> 20),
                ..mtp_flags()
            };
            let mut lines = Vec::new();
            let said = |line: String| lines.push(line);
            let loaded = drafts::attach(model, &tight, alone, Some(MADE_UP), load, said);
            println!("{}", lines.join("\n"));
            loaded.unwrap();
            assert_eq!(loads.get(), 1);
            assert!(lines[2].starts_with("MTP plan as loaded"), "{lines:?}");
            Ok(())
        })
        .unwrap();
}

/// Without `--kv-pages` the model gives back the pages that the layer needs under the ceiling, before
/// the layer loads, and serves with the others: the log says how many, and the card has the memory.
#[test]
#[ignore = "requires CUDA with 9 GB free, and NVRTC"]
fn gpu_pages_that_nobody_asked_for_go_to_the_layer() {
    pages_go_to_the_layer(MADE_UP);
}

/// The same for a layer that takes more than its plan said: the rest goes once it has loaded.
#[test]
#[ignore = "requires CUDA with 9 GB free, and NVRTC"]
fn gpu_a_layer_that_took_more_than_planned_gets_more_pages() {
    pages_go_to_the_layer(0);
}

/// `weights` are the bytes that the plan counts for those of the layer; a made-up one takes about
/// 100 MiB beside its head, pages and buffers.
fn pages_go_to_the_layer(weights: usize) {
    let others = others();
    let fixture = Fixture::new().unwrap();
    fixture
        .with_kv(&FP8, 2, CONTEXT, 2 * CONTEXT, |model| {
            let alone = serving(CONTEXT, false, others);
            let plan = drafts::Plan::new(model, &mtp_flags(), alone, Some(weights))
                .map_err(|f| invalid(f.to_string()))?;
            let low = drafts::Flags {
                ceiling_mib: Some((plan.peak() >> 20) - 20),
                ..mtp_flags()
            };
            let had = model.kv_pages()[3];
            let free = model.free_bytes()?;
            // The pages when the layer loads.
            let kept = std::cell::Cell::new(had);
            let load = |model: &Model<'_>, pages: usize| {
                kept.set(model.kv_pages()[3]);
                // Other programs of the card may take or give a little meanwhile.
                let back = model.free_bytes()? as i64 - free as i64;
                let gone = ((had - kept.get()) * plan.mtp.page_bytes) as i64;
                println!("{back} bytes came back for {gone} of pages");
                assert!(back >= gone - (8 << 20), "{back} of {gone}");
                made_up(model, &FP8, CONTEXT, pages)
            };
            let mut lines = Vec::new();
            let said = |line: String| lines.push(line);
            let loaded = drafts::attach(model, &low, alone, Some(weights), load, said);
            println!("{}", lines.join("\n"));
            loaded.unwrap();
            let (kept, now) = (kept.get(), model.kv_pages()[3]);
            // 20 MiB are ten pages, with those of the layer among them.
            assert!((had - 12..had).contains(&kept), "{kept} of {had}");
            assert!(
                lines[1].starts_with("MTP plan: the model gives back"),
                "{lines:?}"
            );
            let plans = |pages| {
                format!(
                    "MTP plan: KV {pages} pages, {} tokens",
                    plan.tokens_of(pages)
                )
            };
            assert!(
                lines.iter().any(|l| l.starts_with(&plans(kept))),
                "{lines:?}"
            );
            let loaded = format!("MTP plan as loaded: {}", plans(now));
            assert!(lines.last().unwrap().starts_with(&loaded), "{lines:?}");
            let second = lines[lines.len() - 2].starts_with("MTP plan: the model gives back");
            assert_eq!(
                (second, now < kept),
                (weights == 0, weights == 0),
                "{lines:?}"
            );
            assert!(model.room(CONTEXT).is_ok());
            assert!(model.mtp().is_some());
            Ok(())
        })
        .unwrap();
}

/// `--mtp-read-share` reaches the governor that the rounds use, and `MTP layer: ...` says what
/// that governor has; the depth set again keeps it.
#[test]
#[ignore = "requires CUDA with 9 GB free, and NVRTC"]
fn gpu_the_read_share_reaches_the_governor() {
    let others = others();
    let fixture = Fixture::new().unwrap();
    fixture
        .with_kv(&FP8, 2, CONTEXT, 2 * CONTEXT, |model| {
            let load = |model: &Model<'_>, pages| made_up(model, &FP8, CONTEXT, pages);
            let flags = drafts::Flags {
                read_share: Some(0.25),
                ..mtp_flags()
            };
            let mut lines = Vec::new();
            let said = |line: String| lines.push(line);
            let alone = serving(CONTEXT, false, others);
            drafts::attach(model, &flags, alone, Some(MADE_UP), load, said)
                .map_err(|f| invalid(f.to_string()))?;
            println!("{}", lines.join("\n"));
            assert!(lines[1].starts_with("MTP layer:"), "{lines:?}");
            assert!(lines[1].ends_with(", read share 0.25"), "{lines:?}");
            let share = |model: &Model<'_>| model.mtp().expect("attached").governor().read_share();
            assert_eq!(share(model), 0.25);
            let report = model.draft_report().expect("attached");
            assert_eq!(report.scales.read_share, 0.25);
            model.set_draft_depth(1);
            assert_eq!(share(model), 0.25);
            Ok(())
        })
        .unwrap();
}
