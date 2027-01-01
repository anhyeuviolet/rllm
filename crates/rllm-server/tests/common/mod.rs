//! A server with a scripted model on a port of its own, and a plain HTTP client.
pub mod tokenizer;
use rllm_server::{
    App, Config,
    engine_thread::{EngineHandle, Options, Worker},
    metrics::Metrics,
    scripted::Scripted,
    serve,
    vision::{FakeEncoder, Limits, VisionSetup},
};
use rllm_text::tokenizer::Tokenizer;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    io::{BufRead, BufReader, Read, Write},
    net::{SocketAddr, TcpStream},
    path::Path,
    sync::{Arc, mpsc},
    thread::JoinHandle,
    time::{Duration, Instant},
};
pub use tokenizer::tokenizer;

/// What a reply says, whatever slices of tokens it came in: the texts of a stream joined by where
/// they belong, and every other field as its last event has it, without the IDs and times. And in
/// how many events it came.
#[allow(dead_code)]
pub fn said(reply: &Response) -> (BTreeMap<String, Value>, usize) {
    assert_eq!(reply.status, 200, "{}", reply.body);
    let events: Vec<Value> = if reply.head.contains("text/event-stream") {
        reply
            .body
            .split_terminator("\n\n")
            .filter_map(|event| event.lines().find_map(|l| l.strip_prefix("data: ")))
            .filter(|data| *data != "[DONE]")
            .map(|data| serde_json::from_str(data).unwrap())
            .collect()
    } else {
        vec![reply.json()]
    };
    let mut all = BTreeMap::new();
    for event in &events {
        flatten(event, String::new(), &mut all);
    }
    (all, events.len())
}

/// Texts are joined; anything else is overwritten.
#[allow(dead_code)]
fn flatten(value: &Value, path: String, all: &mut BTreeMap<String, Value>) {
    const TEXTS: [&str; 8] = [
        "text",
        "content",
        "reasoning_content",
        "reasoning",
        "thinking",
        "partial_json",
        "arguments",
        "name",
    ];
    // IDs, times, and the signatures of thinking, whose key each server makes up.
    const SKIPPED: [&str; 5] = ["id", "created", "index", "system_fingerprint", "signature"];
    // A part of a stream says where it belongs.
    let index = |value: &Value| value.get("index").map(|i| format!("[{i}]"));
    match value {
        Value::Object(fields) => {
            let at = match path.is_empty() {
                true => index(value).unwrap_or_default(),
                false => String::new(),
            };
            for (key, value) in fields {
                if SKIPPED.contains(&key.as_str()) {
                    continue;
                }
                flatten(value, format!("{path}{at}.{key}"), all);
            }
        }
        Value::Array(items) => {
            for (i, item) in items.iter().enumerate() {
                let at = index(item).unwrap_or_else(|| format!(".{i}"));
                flatten(item, format!("{path}{at}"), all);
            }
        }
        Value::String(s) if TEXTS.iter().any(|t| path.ends_with(&format!(".{t}"))) => {
            let joined = all.entry(path).or_insert_with(|| json!(""));
            let before = joined.as_str().unwrap_or_default().to_string();
            *joined = json!(before + s);
        }
        other if !other.is_null() => {
            all.insert(path, other.clone());
        }
        _ => {}
    }
}

pub const MODEL: &str = "qwen4-35b-a3b";
pub const CHAT: &str = "/v1/chat/completions";
pub const TEXT: &str = "/v1/completions";

pub struct Setup {
    /// The name clients call the model by (`--model`). A label: the checkpoint is the same.
    pub model: &'static str,
    pub answer: &'static str,
    /// The control tokens that end an answer.
    pub ends: &'static [&'static str],
    pub sessions: usize,
    pub context: usize,
    pub max_tokens: Option<usize>,
    pub queue: usize,
    pub order: rllm_runtime::engine::ReadOrder,
    pub between_answer: usize,
    pub key: Option<&'static str>,
    pub timeout: Option<Duration>,
    pub drain: Duration,
    pub stall: Duration,
    pub accept: Duration,
    pub ping: Duration,
    pub keep_alive: Duration,
    pub responses: bool,
    /// Whether answers in a form are taken. Off, these tests hold the server to what it said
    /// before there were any.
    pub constrain: bool,
    /// The same of `logprobs`, the penalties, `n` and the limit of the reasoning.
    pub extras: Option<usize>,
    /// The model counts as loaded once this yields.
    pub load: Option<mpsc::Receiver<()>>,
    /// How long [`Server::wait`] waits at most.
    pub patience: Duration,
    /// The image encoder, a clone of which the server gets. None: images are refused.
    pub encoder: Option<FakeEncoder>,
    /// What the vectors of recent images may take.
    pub image_cache: usize,
    /// The other limits of images ([`rllm_server::vision::Limits`]; its `cache_bytes` is the one
    /// above), and when the encoder loads.
    pub image_limits: rllm_server::vision::Limits,
    pub image_gate: rllm_server::vision::Gate,
    /// The real encoder on a card instead of the fake one.
    pub real_encoder: Option<rllm_server::vision::card::Place>,
}

impl Default for Setup {
    fn default() -> Self {
        Self {
            model: MODEL,
            answer: "Let me see.</think>Xin chào, ệ và 🙂.",
            ends: &["<|im_end|>"],
            sessions: 2,
            context: 4096,
            max_tokens: None,
            queue: 8,
            order: rllm_runtime::engine::ReadOrder::Between,
            between_answer: rllm_server::policy::BETWEEN_ANSWER,
            key: None,
            timeout: None,
            drain: Duration::from_secs(20),
            stall: Duration::from_secs(60),
            accept: Duration::from_secs(10),
            ping: Duration::from_secs(10),
            keep_alive: Duration::ZERO,
            responses: true,
            constrain: false,
            extras: None,
            load: None,
            // Only a limit: two of the largest images took more than 10 s to decode on a busy machine.
            patience: Duration::from_secs(60),
            encoder: None,
            image_cache: rllm_server::vision::CACHE_BYTES,
            image_limits: rllm_server::vision::Limits::default(),
            image_gate: rllm_server::vision::Gate::Always,
            real_encoder: None,
        }
    }
}

/// The engine, what it counts, and what the model still holds once its thread ends.
pub struct Engines {
    pub handle: EngineHandle,
    pub metrics: Arc<Metrics>,
    pub thread: JoinHandle<Result<(), String>>,
    pub left: mpsc::Receiver<(usize, usize)>,
}

pub fn engine(setup: &mut Setup, tune: impl FnOnce(&mut Scripted) + Send + 'static) -> Engines {
    let (answer, sessions, load) = (setup.answer, setup.sessions, setup.load.take());
    let tokens = sessions * setup.context;
    engine_over(setup, tokenizer(), move |worker, left| {
        let mut model = Scripted::new(&tokenizer(), answer, sessions, tokens);
        tune(&mut model);
        if let Some(load) = load {
            let _ = load.recv();
        }
        let ended = worker.run(&mut model);
        let _ = left.send((model.open, model.reserved));
        ended
    })
}

/// The real tokenizer, from the folder that `RLLM_TOKENIZER` names. None without.
#[allow(dead_code, reason = "not every suite draws with it")]
pub fn real_tokenizer() -> Option<Arc<Tokenizer>> {
    let dir = std::env::var_os("RLLM_TOKENIZER");
    if dir.is_none() {
        eprintln!("RLLM_TOKENIZER is not set: tested with a token for each byte only");
    }
    Some(Arc::new(Tokenizer::load(Path::new(&dir?)).unwrap()))
}

/// A server whose model draws with the tokens of `tokenizer`.
#[allow(dead_code, reason = "as above")]
pub fn server_with(
    setup: Setup,
    tokenizer: Arc<Tokenizer>,
    tune: impl FnOnce(&mut Scripted) + Send + 'static,
) -> Server {
    let words = tokenizer.clone();
    let (answer, sessions) = (setup.answer, setup.sessions);
    let tokens = sessions * setup.context;
    let engines = engine_over(&setup, tokenizer.clone(), move |worker, left| {
        let mut model = Scripted::new(&words, answer, sessions, tokens);
        tune(&mut model);
        let ended = worker.run(&mut model);
        let _ = left.send((model.open, model.reserved));
        ended
    });
    let server = Server::over(setup, tokenizer, engines);
    server.wait("ready", |s| s.get("/health").status == 200);
    server
}

/// As `engine`, but `run` builds the model, and sends what it still holds in the end.
pub fn engine_over(
    setup: &Setup,
    tokenizer: Arc<Tokenizer>,
    run: impl FnOnce(Worker, mpsc::Sender<(usize, usize)>) -> Result<(), String> + Send + 'static,
) -> Engines {
    let metrics = Arc::new(Metrics::default());
    let options = Options {
        end: (setup.ends.iter())
            .map(|name| tokenizer.special(name).unwrap())
            .collect(),
        tokenizer,
        queue: setup.queue,
        order: setup.order,
        between_answer: setup.between_answer,
        timeout: setup.timeout,
        stall: setup.stall,
        accept: setup.accept,
        metrics: metrics.clone(),
    };
    let (to, left) = mpsc::channel();
    let make = match (&setup.real_encoder, &setup.encoder) {
        (Some(place), _) => Some(rllm_server::vision::card::factory(place.clone())),
        (None, Some(encoder)) => Some(encoder.factory()),
        (None, None) => None,
    };
    let vision = make.map(|make| VisionSetup {
        make,
        limits: Limits {
            cache_bytes: setup.image_cache,
            ..setup.image_limits
        },
        gate: setup.image_gate,
    });
    let (handle, thread) = EngineHandle::spawn_with(options, vision, move |worker| run(worker, to));
    Engines {
        handle,
        metrics,
        thread,
        left,
    }
}

pub struct Server {
    pub at: SocketAddr,
    stop: tokio::sync::oneshot::Sender<()>,
    http: JoinHandle<()>,
    handle: EngineHandle,
    engine: JoinHandle<Result<(), String>>,
    left: mpsc::Receiver<(usize, usize)>,
    patience: Duration,
}

impl Server {
    pub fn start(mut setup: Setup, tune: impl FnOnce(&mut Scripted) + Send + 'static) -> Self {
        let waits = setup.load.is_some();
        let engine = engine(&mut setup, tune);
        let server = Self::over(setup, tokenizer(), engine);
        if !waits {
            server.wait("ready", |s| s.get("/health").status == 200);
        }
        server
    }

    /// A server before its engine, which may still load.
    pub fn over(setup: Setup, tokenizer: Arc<Tokenizer>, engine: Engines) -> Self {
        let handle = engine.handle.clone();
        let app = Arc::new(App {
            config: Config {
                model: setup.model.into(),
                context: setup.context,
                max_tokens: setup.max_tokens,
                key: setup.key.map(String::from),
                ping: setup.ping,
                keep_alive: setup.keep_alive,
                responses: setup.responses,
                constrain: setup.constrain,
                extras: setup.extras,
            },
            tokenizer,
            engine: engine.handle,
            metrics: engine.metrics,
        });
        let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
        let (bound, at) = mpsc::channel();
        let http = std::thread::spawn(move || {
            let runtime = tokio::runtime::Runtime::new().unwrap();
            runtime.block_on(async {
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                bound.send(listener.local_addr().unwrap()).unwrap();
                let stop = async {
                    let _ = stopped.await;
                };
                serve(listener, app, stop, setup.drain).await.unwrap();
            });
        });
        Self {
            at: at.recv().unwrap(),
            stop,
            http,
            handle,
            engine: engine.thread,
            left: engine.left,
            patience: setup.patience,
        }
    }

    /// Asks the server to stop. Returns a function that waits for the end.
    pub fn stopping(self) -> impl FnOnce() {
        self.stop.send(()).unwrap();
        move || {
            self.http.join().unwrap();
            self.handle.join(self.engine).unwrap();
            assert_eq!(self.left.recv().unwrap(), (0, 0), "sessions left open");
        }
    }
    /// Stops a server whose model never finishes to load.
    pub fn give_up(self) {
        self.stop.send(()).unwrap();
        self.http.join().unwrap();
        self.handle.join(self.engine).unwrap();
        assert!(self.left.try_recv().is_err(), "the model was loaded");
    }
    /// Waits for a server that ends by itself, and returns why.
    pub fn ended(self) -> String {
        self.wait("the end of the server", |s| s.http.is_finished());
        self.http.join().unwrap();
        let why = self.handle.join(self.engine).unwrap_err();
        assert_eq!(self.left.recv().unwrap(), (0, 0), "sessions left open");
        why
    }
    pub fn stop(self) {
        self.stopping()();
    }

    pub fn get(&self, path: &str) -> Response {
        receive(send(self.at, "GET", path, &[], ""))
    }
    pub fn post(&self, path: &str, body: &Value) -> Response {
        receive(self.open(path, body))
    }
    /// Sends a request and leaves the answer unread.
    pub fn open(&self, path: &str, body: &Value) -> BufReader<TcpStream> {
        send(self.at, "POST", path, &[], &body.to_string())
    }

    /// None when `/metrics` has no such line.
    pub fn number(&self, name: &str) -> Option<f64> {
        let text = self.get("/metrics").body;
        let line = text.lines().find(|l| l.starts_with(&format!("{name}{{")));
        line.map(|l| l.rsplit(' ').next().unwrap().parse().unwrap())
    }
    pub fn metric(&self, name: &str) -> u64 {
        let value = self.number(name).unwrap_or_else(|| panic!("no {name}"));
        assert_eq!(value.fract(), 0., "{name}");
        value as u64
    }
    pub fn running(&self) -> u64 {
        self.metric("vllm:num_requests_running")
    }
    pub fn waiting(&self) -> u64 {
        self.metric("vllm:num_requests_waiting")
    }
    pub fn wait(&self, what: &str, done: impl Fn(&Self) -> bool) {
        let since = Instant::now();
        while !done(self) {
            assert!(since.elapsed() < self.patience, "never: {what}");
            std::thread::sleep(Duration::from_millis(5));
        }
    }
}

#[derive(Debug)]
pub struct Response {
    pub status: u16,
    pub head: String,
    pub body: String,
}

impl Response {
    pub fn json(&self) -> Value {
        serde_json::from_str(&self.body).unwrap_or_else(|e| panic!("{e}: {}", self.body))
    }
    /// The events of a stream, which must end as it should.
    pub fn events(&self) -> Vec<Value> {
        assert!(self.head.contains("text/event-stream; charset=utf-8"));
        let rest = self.body.strip_suffix("data: [DONE]\n\n").expect("an end");
        let events = rest
            .split_terminator("\n\n")
            .map(|event| serde_json::from_str(event.strip_prefix("data: ").unwrap()).unwrap());
        events.collect()
    }
}

pub fn send(
    at: SocketAddr,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: &str,
) -> BufReader<TcpStream> {
    let mut stream = TcpStream::connect(at).unwrap();
    let json = [("content-type", "application/json")];
    let json = match headers.iter().any(|(name, _)| *name == "content-type") {
        true => &[][..],
        false => &json[..],
    };
    let headers: String = headers
        .iter()
        .chain(json)
        .map(|(name, value)| format!("{name}: {value}\r\n"))
        .collect();
    let length = body.len();
    let head = format!(
        "{method} {path} HTTP/1.1\r\nhost: test\r\nconnection: close\r\n\
         content-length: {length}\r\n{headers}\r\n"
    );
    stream.write_all(head.as_bytes()).unwrap();
    // A server that refuses a body may close before it has read all of it.
    let _ = stream.write_all(body.as_bytes());
    BufReader::new(stream)
}

pub fn receive(mut from: BufReader<TcpStream>) -> Response {
    let mut head = String::new();
    while !head.ends_with("\r\n\r\n") {
        assert!(from.read_line(&mut head).unwrap() > 0, "cut off: {head:?}");
    }
    head.make_ascii_lowercase();
    let mut body = Vec::new();
    if head.contains("transfer-encoding: chunked") {
        loop {
            let mut size = String::new();
            from.read_line(&mut size).unwrap();
            let size = usize::from_str_radix(size.trim(), 16).expect("a whole chunk");
            let start = body.len();
            body.resize(start + size + 2, 0);
            from.read_exact(&mut body[start..]).unwrap();
            body.truncate(start + size);
            if size == 0 {
                break;
            }
        }
    } else {
        from.read_to_end(&mut body).unwrap();
    }
    Response {
        status: head[9..12].parse().unwrap(),
        head,
        body: String::from_utf8(body).unwrap(),
    }
}
