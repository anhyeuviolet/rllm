//! `rllm-server`: the model behind HTTP.
use rllm_runtime::{
    engine::ReadOrder,
    generate::end_tokens,
    kv_format::{self, KvFormat},
    model::{
        DEFAULT_POSITIONS, FrontState, KvOptions, MAX_POSITIONS, Model, PREFILL_CHUNK, Revive,
        WORKSPACE_LEAST, kept_least, most_pages, mtp::Mtp, session_pages, workspace_least,
    },
    prefix::DEFAULT_CAP,
};
use rllm_server::{
    App, Config, drafts,
    engine_thread::{EngineHandle, Options, Worker},
    exit::{self, Code, Failure, Kept},
    front,
    metrics::Metrics,
    policy, quiet,
    scripted::{self, Scripted},
    self_check, serve,
    vision::{self as images, Gate, Status, VisionSetup, card, setup},
};
use rllm_text::tokenizer::Tokenizer;
use std::{net::SocketAddr, path::PathBuf, process::ExitCode, sync::Arc, time::Duration};
use tokio::net::TcpListener;

const USAGE: &str = "rllm-server CHECKPOINT MANIFEST_DIR [options]
rllm-server CHECKPOINT --fake [options]    a fixed answer, without a model or a GPU
  --listen ADDRESS     default 127.0.0.1:8082. Any other host needs a key
  --model NAME         the name clients ask for (a label only), default qwen4-35b-a3b
  --context N          most tokens of one request, default 262144, at most 1048576. The memory of both
                       cards is planned for it. A server whose main card has too little does not
                       start. A second card with too little is left out, and a line says so, unless
                       --front-gpu names it: then the server does not start either.
                       Past the default give --max-tokens too: a request that does not say how long
                       its answer may be holds the whole context
  --sessions N         requests that run at once, default 4
  --kv-pages N         KV pages of 2 MiB they share, default enough for full contexts, or what
                       the card has room for, with --mtp beside the MTP layer
  --workspace-mib N    memory of a running step on the main card, at least 384. Default 1409 with
                       four sessions, which is more than serving takes: the server says at its end
                       how much it took (PEAK workspace)
  --max-tokens N       longest answer of a request that does not say. Default all the context
                       leaves: such a request holds that much KV, and others may have to wait
  --kv-format NAME     how keys and values are kept: fp8 (default), or bf16 in twice the memory. In 4
                       bits, 0.58 times the memory of fp8 with larger errors: fp4, or fp4b, which
                       looks for the best scales. Neither is a default
  --queue N            requests that may wait, default 64
  --read-order NAME    which prompt is read next. short: of those that wait a short one may go ahead of
                       others that take four times as long or more. Their reading begins later by about
                       a quarter of their chunks, and about 16 chunks (2.6 s) at most, and is slower
                       while those that went ahead draw: up to 4.8 s in all for 260K.
                       between (default): as short, and a short one may also be read between two chunks
                       of a long one that is being read, which stands still meanwhile, within the same
                       bound, and the rounds of --between-answer-tokens come on top; once three in a
                       row fail so, as short until restarted. arrival: as they came
  --between-answer-tokens N
                       with --read-order between: an answer whose prompt was read between two chunks
                       of a long one is drawn ahead of the next chunks until it has N tokens, default
                       256. The long one waits for these rounds, for 128 in all at most and for fewer
                       if it has less than 64 chunks: at 17 ms a round 128 are about 2.2 s, and more
                       when several answers draw. All others that draw wait for them as well. None
                       comes while another prompt is read so. 0: one round a chunk, as all others
  --timeout SECONDS    longest time for one request, default none
  --keep-alive-secs N  a stream of /v1/chat/completions or /v1/completions that has said nothing for
                       so long says an SSE comment, which clients read over: while its prompt waits or
                       is read. 0: never. Default 0, and 15 with a --context above 262144
  --drain SECONDS      time for running requests when the server stops, default 30
  --prefix-cache-gib N host memory for the starts of earlier prompts, default 16
  --no-prefix-cache    never reuse the start of an earlier prompt
  --no-responses       no /v1/responses: it answers 404
  --no-constrain       refuse `response_format` and a `tool_choice` that asks for a call, instead of
                       holding the answer to them
  --no-extras          refuse `logprobs`, the penalties, `n` above 1 and `thinking_token_budget`, and
                       ignore `thinking.budget_tokens`
The key clients must send is read from the environment variable NINFER_KEY.";

struct Args {
    checkpoint: PathBuf,
    /// Absent for the fixed answer.
    manifest: Option<PathBuf>,
    listen: SocketAddr,
    model: String,
    context: usize,
    sessions: usize,
    kv_pages: Option<usize>,
    /// Bytes of the workspace.
    workspace: Option<u64>,
    kv_format: &'static KvFormat,
    max_tokens: Option<usize>,
    /// Bytes for the starts of earlier prompts. 0 keeps none.
    prefixes: usize,
    queue: usize,
    order: ReadOrder,
    between_answer: usize,
    timeout: Option<Duration>,
    /// Zero for never. Absent: by the context ([`policy::keep_alive`]).
    keep_alive: Option<Duration>,
    drain: Duration,
    /// Whether `/v1/responses` is there.
    responses: bool,
    /// Holds answers to the form that a request asks for.
    constrain: bool,
    /// Takes `logprobs`, penalties, several answers and a limit of the reasoning.
    extras: bool,
    /// The cards, and the second one that reads ahead.
    front: front::Flags,
    self_check: self_check::Flags,
    /// The MTP layer and its drafts.
    drafts: drafts::Flags,
    /// The flags of images: `--no-vision`, `--vision-on-main` and the limits.
    vision: setup::Flags,
}

impl Args {
    /// Even cuInit uses memory on every visible card. Keep the operator's choice of cards.
    fn visible_devices(&self, current: Option<&std::ffi::OsStr>) -> Option<String> {
        if self.manifest.is_none() || !self.front.single_gpu {
            return None;
        }
        let gpu = self.front.gpu.as_deref().map(str::trim);
        let Some(current) = current else {
            return Some(gpu.unwrap_or("0").to_owned());
        };
        let list = current.to_str()?;
        if list.is_empty() {
            return None;
        }
        let mut entries = list
            .split(',')
            .map(str::trim)
            .filter(|entry| !entry.is_empty());
        match gpu {
            Some(uuid) => entries.find(|entry| entry.eq_ignore_ascii_case(uuid)),
            None => entries.next(),
        }
        .map(str::to_owned)
    }
}

fn parse(mut args: impl Iterator<Item = String>) -> Option<Args> {
    let mut out = Args {
        checkpoint: args.next().filter(|a| !a.starts_with("--"))?.into(),
        manifest: None,
        listen: ([127, 0, 0, 1], 8082).into(),
        model: "qwen4-35b-a3b".into(),
        context: DEFAULT_POSITIONS,
        sessions: 4,
        kv_pages: None,
        workspace: None,
        kv_format: kv_format::SERVICE,
        max_tokens: None,
        prefixes: DEFAULT_CAP,
        queue: policy::QUEUE,
        order: ReadOrder::Between,
        between_answer: policy::BETWEEN_ANSWER,
        timeout: None,
        keep_alive: None,
        drain: Duration::from_secs(30),
        responses: true,
        constrain: true,
        extras: true,
        front: front::Flags::default(),
        self_check: self_check::Flags::default(),
        drafts: drafts::Flags::default(),
        vision: setup::Flags::default(),
    };
    match args.next()?.as_str() {
        "--fake" => {}
        flag if flag.starts_with("--") => return None,
        manifest => out.manifest = Some(manifest.into()),
    }
    while let Some(flag) = args.next() {
        let mut value = || args.next();
        let positive = |text: String| text.parse().ok().filter(|&n| n > 0);
        match flag.as_str() {
            "--listen" => out.listen = value()?.parse().ok()?,
            "--model" => out.model = value()?,
            // `context_allowed` says what is wrong with a number out of range.
            "--context" => out.context = value()?.parse().ok()?,
            "--sessions" => out.sessions = positive(value()?)?,
            "--kv-pages" => out.kv_pages = Some(positive(value()?)?),
            "--workspace-mib" => {
                let bytes = (positive(value()?)? as u64).checked_mul(1 << 20)?;
                out.workspace = Some(bytes).filter(|&n| n >= WORKSPACE_LEAST);
                out.workspace?;
            }
            "--kv-format" => out.kv_format = KvFormat::named(&value()?)?,
            "--max-tokens" => out.max_tokens = Some(positive(value()?)?),
            "--prefix-cache-gib" => out.prefixes = positive(value()?)?.checked_mul(1 << 30)?,
            "--queue" => out.queue = positive(value()?)?,
            "--read-order" => out.order = value()?.parse().ok()?,
            "--between-answer-tokens" => out.between_answer = value()?.parse().ok()?,
            "--timeout" => {
                let seconds = value()?.parse().ok().filter(|&n| n > 0)?;
                out.timeout = Some(Duration::from_secs(seconds));
            }
            "--keep-alive-secs" => {
                out.keep_alive = Some(Duration::from_secs(value()?.parse().ok()?));
            }
            "--drain" => out.drain = Duration::from_secs(value()?.parse().ok()?),
            "--no-prefix-cache" => out.prefixes = 0,
            "--no-responses" => out.responses = false,
            "--no-constrain" => out.constrain = false,
            "--no-extras" => out.extras = false,
            other => match out.vision.take(other, &mut value) {
                Some(taken) => taken?,
                None => match out.self_check.take(other, &mut value) {
                    Some(taken) => taken?,
                    None => match out.drafts.take(other, &mut value) {
                        Some(taken) => taken?,
                        None => out.front.take(other, &mut value)??,
                    },
                },
            },
        }
    }
    Some(out)
}

fn main() -> ExitCode {
    quiet::panics();
    let given: Vec<String> = std::env::args().skip(1).collect();
    let usage = || {
        [
            USAGE,
            front::Flags::USAGE,
            #[cfg(feature = "testing")]
            front::Flags::TEST_USAGE,
            drafts::Flags::USAGE,
            setup::USAGE,
            self_check::Flags::USAGE,
            exit::USAGE,
        ]
        .join("\n")
    };
    if given.iter().any(|flag| flag == "--help") {
        println!("{}", usage());
        return ExitCode::SUCCESS;
    }
    let Some(args) = parse(given.into_iter()) else {
        eprintln!("{}", usage());
        return Code::Config.into();
    };
    let checked = context_allowed(args.context)
        .and_then(|()| args.front.check())
        .and_then(|()| args.self_check.check())
        .and_then(|()| args.drafts.check())
        .and_then(|()| args.vision.check())
        .and_then(|()| workspace_for(args.context, args.workspace));
    if let Err(why) = checked {
        eprintln!("rllm-server: {}", Failure::new(Code::Config, why));
        return Code::Config.into();
    }
    // After the flags are accepted: a refusal stays one line.
    eprintln!("{}", rllm_server::build_info::line());
    let current = std::env::var_os("CUDA_VISIBLE_DEVICES");
    if let Some(value) = args.visible_devices(current.as_deref()) {
        // SAFETY: still on the only thread, before CUDA or the runtime starts.
        unsafe { std::env::set_var("CUDA_VISIBLE_DEVICES", value) };
    }
    match run(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(failure) => {
            eprintln!("rllm-server: {failure}");
            failure.code.into()
        }
    }
}

fn run(args: Args) -> Result<(), Failure> {
    let text = |e: &dyn std::fmt::Display| e.to_string();
    let key = std::env::var("NINFER_KEY").ok().filter(|k| !k.is_empty());
    if key.is_none() {
        if !args.listen.ip().is_loopback() {
            let why = "without NINFER_KEY the server may only listen on 127.0.0.1";
            return Err(Failure::new(Code::Config, why));
        }
        eprintln!("warning: NINFER_KEY is not set, every local request is let in");
    }
    // Before anything loads: what the flags of the MTP layer ask for that no card can give.
    if args.drafts.on {
        let manifest = args.manifest.as_deref();
        let weights = manifest.and_then(|dir| Model::weights_with_mtp(dir).ok());
        (args.drafts).check_before_loading(args.sessions, args.context, weights)?;
    }
    // Before anything loads: which second card, if any. With `--single-gpu` and no `--gpu` no card
    // is even listed, as before the flags of the cards. What the band will take of the second card
    // comes from the headers of the checkpoint alone: with `--front-gpu` a band that would not
    // leave the reserve free is refused here.
    let mut start = match &args.manifest {
        Some(_) => {
            // SAFETY: only looks for the library, and nothing has loaded it yet. Without it the
            // first call would panic.
            if !unsafe { cudarc::driver::sys::is_culib_present() } {
                return Err(Failure::new(Code::NoCard, "no CUDA driver is here"));
            }
            let seen = std::cell::OnceCell::new();
            let list = || {
                let cards = rllm_cuda::list_cards().map_err(|e| format!("the cards: {e}"))?;
                Ok(seen.get_or_init(|| cards).clone())
            };
            let memory = |card: &rllm_cuda::Card| {
                rllm_cuda::card_memory(card.ordinal).map_err(|e| e.to_string())
            };
            let start = front::start(
                &args.front,
                &args.checkpoint,
                args.context,
                args.kv_format,
                list,
                memory,
            )
            .map_err(|why| {
                let seen = seen.get().map(Vec::as_slice);
                let code = Code::of_cards(&args.front, &args.checkpoint, seen);
                Failure::new(code, why)
            })?;
            for line in &start.lines {
                eprintln!("{line}");
            }
            start
        }
        // No card is looked at.
        None => front::Start {
            mode: args.front.mode(),
            cards: front::Cards {
                main: None,
                front: None,
            },
            state: args.front.front_gpu.is_none().then_some(FrontState::Off),
            lines: Vec::new(),
        },
    };
    let wrong = |e: &dyn std::fmt::Display| Failure::new(Code::Checkpoint, e.to_string());
    let tokenizer = Arc::new(Tokenizer::load(&args.checkpoint).map_err(|e| wrong(&e))?);
    let end: Vec<u32> = match &args.manifest {
        Some(_) => end_tokens(&args.checkpoint).map_err(|e| {
            let of = args.checkpoint.display();
            wrong(&format!("{of}, generation_config.json: {e}"))
        })?,
        None => tokenizer.special("<|im_end|>").into_iter().collect(),
    };
    // The pages of a session follow from the config alone, and so do the blocks of a kept prompt: too
    // little for the context is refused before anything loads.
    let pages = match &args.manifest {
        Some(manifest) => {
            let of = |format| session_pages(&args.checkpoint, format).map_err(|e| wrong(&e));
            let (pages, small) = (of(args.kv_format)?, of(&kv_format::FP4B)?);
            let small = small(args.context);
            let refused = |why| Failure::new(Code::Config, why);
            match (args.kv_pages, &start.cards.main) {
                (Some(given), _) => {
                    holds(args.context, given, &pages, small).map_err(refused)?;
                }
                // By the whole card, not by what is free now: that is asked after the load, and may
                // be more at the next start. What cannot be read is said by who needs it.
                (None, Some(card)) => {
                    let total = card.total_bytes;
                    let (sessions, workspace) = (args.sessions, args.workspace);
                    if let Ok(most) = most_pages(manifest, sessions, args.context, workspace, total)
                    {
                        may_hold(args.context, most, total, &pages, small).map_err(refused)?;
                    }
                }
                // With `--single-gpu` alone no card is listed.
                (None, None) => {}
            }
            // A little less than what the loaded model says, which is asked after the load.
            let layer = args.drafts.on;
            let least = kept_least(&args.checkpoint, args.kv_format, args.context, layer);
            if let (1.., Ok(least)) = (args.prefixes, least) {
                kept_for(args.context, args.prefixes, least).map_err(refused)?;
            }
            Some((pages, small))
        }
        None => None,
    };
    let check = self_check::Plan::new(&args.self_check, args.manifest.as_deref(), args.kv_format)?;
    let runtime = tokio::runtime::Runtime::new().map_err(|e| text(&e))?;
    // Before the model loads, which takes minutes, so that a port in use shows at once. One that
    // only writes the answers of the self-check serves nobody and may run beside another server.
    let listen = match check.writes() {
        true => ([127, 0, 0, 1], 0).into(),
        false => args.listen,
    };
    let listener = runtime.block_on(TcpListener::bind(listen)).map_err(|e| {
        let used = e.kind() == std::io::ErrorKind::AddrInUse;
        let code = if used { Code::PortInUse } else { Code::Config };
        Failure::new(code, format!("{listen}: {e}"))
    })?;

    let mut signals = {
        let _runtime = runtime.enter();
        Signals::listen().map_err(|e| text(&e))?
    };
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    runtime.spawn(async move {
        signals.next().await;
        let _ = stop.send(());
        signals.next().await;
        eprintln!("rllm-server: stopped without waiting");
        std::process::exit(1);
    });

    let metrics = Arc::new(Metrics::default());
    let options = Options {
        tokenizer: tokenizer.clone(),
        end: end.clone(),
        queue: args.queue,
        order: args.order,
        between_answer: args.between_answer,
        timeout: args.timeout,
        stall: policy::STALL,
        accept: policy::ACCEPT,
        metrics: metrics.clone(),
    };
    let (context, sessions, constrain) = (args.context, args.sessions, args.constrain);
    let extras = args.extras.then_some(sessions);
    let script = tokenizer.clone();
    let states = metrics.clone();
    let codes = Kept::default();
    let kept = codes.clone();
    // Where the image encoder goes, refused here when its card has no room for it.
    let reserve_mib = args.front.reserve_mib();
    let planned = vision(&args, &start).map_err(|why| Failure::new(Code::Config, why))?;
    eprintln!("{}", planned.line(reserve_mib));
    let on_main = matches!(planned, setup::Plan::Main { .. });
    // What a refusal of the memory of the main card adds: the encoder took some of it first.
    let taken = match &planned {
        setup::Plan::Main { cost, .. } => format!(
            "; the image encoder took {} MiB of this card first (--vision-on-main): reduce \
             --sessions or --context, or start without --vision-on-main",
            cost.total().div_ceil(1 << 20)
        ),
        _ => String::new(),
    };
    let vision = match planned {
        setup::Plan::Refused(_) => None,
        setup::Plan::Second { place, .. } | setup::Plan::Main { place, .. } => Some(VisionSetup {
            make: card::factory(place),
            limits: args.vision.limits,
            gate: if on_main { Gate::Wait } else { Gate::Front },
        }),
    };
    let model = move |worker: Worker| match args.manifest {
        None if args.drafts.on => {
            let why = "--mtp: the fixed answer has no MTP layer";
            Err(Failure::new(Code::Config, why))
        }
        None => {
            let tokens = sessions * context;
            let mut model = Scripted::new(&script, scripted::DEFAULT, sessions, tokens);
            model.draw_time = Duration::from_millis(5);
            if args.front.front_gpu.is_some() {
                // No card is looked at: a made-up front, to try the flags and the header.
                let k = args.front.k();
                model.front = Some(scripted::FakeFront::new(k));
                eprintln!("front: a made-up second card reads layers 0..{k}");
            }
            if let Some(state) = start.state {
                states.front.set_start(state);
            }
            if !check.run(&mut &mut model, &script, &end)? {
                return Ok(());
            }
            quiet::serving();
            eprintln!("ready on {listen}, with a fixed answer");
            Ok(worker.run(&mut model)?)
        }
        Some(manifest) => {
            let kv = KvOptions {
                pages: args.kv_pages,
                format: args.kv_format,
                workspace: args.workspace,
            };
            let flags = &args.front;
            // Only `--front-gpu` makes an error of the second card one of the server.
            let peer = |why: String| Failure::new(Code::said(&why), why);
            let band = start
                .before_main(|card| {
                    front::open_band(
                        card,
                        flags,
                        &args.checkpoint,
                        &manifest,
                        context,
                        args.kv_format,
                    )
                })
                .map_err(peer)?;
            // What other programs hold of the main card before this one makes its context there,
            // for the plan of the MTP layer: that is not this server's. The context that asks is
            // told apart where the card gives a second context: it is this server's, which makes
            // one as large to open the model (`drafts::others_held`).
            let others = match args.drafts.on {
                true => {
                    let ordinal = start.cards.main.as_ref().map_or(0, |card| card.ordinal);
                    let found = rllm_cuda::held_by_others(ordinal);
                    drafts::others_held(found, |line| eprintln!("{line}"))
                }
                false => 0,
            };
            // `--vision-on-main`: the encoder before the model, whose KV pages are then what the
            // card has left. Measured after what others hold, so that it is not counted there.
            if let (true, Some(vision)) = (on_main, worker.vision()) {
                vision.set_gate(Gate::Always);
                match vision.wait_loaded(images::LOAD_MOST) {
                    Status::Up => {}
                    Status::Loading => {
                        let why = "the image encoder did not load on the main card in time";
                        return Err(Failure::new(Code::Other, why));
                    }
                    Status::Down(why) => {
                        let why = format!("{why}; start with --no-vision to serve text only");
                        return Err(Failure::new(Code::said(&why), why));
                    }
                }
            }
            let mut model = front::open_main(
                &start.cards,
                &args.checkpoint,
                &manifest,
                sessions,
                context,
                kv,
            )
            .map_err(Failure::from)
            .map_err(|f| match f.code {
                Code::Memory => Failure::new(f.code, format!("{}{taken}", f.why)),
                _ => f,
            })?;
            let kv = [model.kv_pages()[3], model.kv_tokens()];
            // Without --kv-pages there are as many as the card has room for now.
            let code = match args.kv_pages {
                Some(_) => Code::Config,
                None => Code::Memory,
            };
            let (pages, small) = pages.expect("a manifest is given");
            holds(context, kv[0], &pages, small)
                .map_err(|why| Failure::new(code, format!("{why}{taken}")))?;
            // `holds` has counted the pages of such a request. This asks the pool that gives them,
            // so that a count that is wrong shows here and not at the first long request.
            let one_fits = |model: &Model<'_>| {
                model.room(context).map_err(|refusal| {
                    let why = format!("no room for one request of {context} tokens: {refusal:?}");
                    Failure::new(Code::Other, why)
                })
            };
            one_fits(&model)?;
            eprintln!("{}", room_line(context, sessions, kv));
            eprintln!("{}", blocks_of(&model.kv_blocks()));
            start
                .after_main(&mut model, band, flags, &states.front, |card| {
                    let options = front::band_options(card, flags, context, args.kv_format);
                    Revive::new(args.checkpoint.clone(), manifest.clone(), options)
                })
                .map_err(peer)?;
            // On the second card: once its band is up, the encoder loads beside it, before the
            // server says it is ready. If it fails, images get a 503 and text goes on.
            if let (false, Some(vision), Some(FrontState::Live)) =
                (on_main, worker.vision(), model.front_state())
            {
                states.front.set_state(FrontState::Live);
                if let Status::Down(why) = vision.wait_loaded(images::LOAD_MOST) {
                    eprintln!("images: refused with a 503 for now: {why}");
                }
            }
            // Before the kept prefixes, whose store has to know of it.
            if args.drafts.on {
                let head = args.drafts.head();
                let load =
                    |model: &Model<'_>, pages| Mtp::load(model, context, sessions, pages, head);
                let say = |line: String| eprintln!("{line}");
                let serving = drafts::Serving {
                    sessions,
                    context,
                    pages_given: args.kv_pages.is_some(),
                    others,
                };
                drafts::attach(&mut model, &args.drafts, serving, None, load, say)
                    .map_err(|f| Failure::new(f.code, format!("{}{taken}", f.why)))?;
                // Without --kv-pages the layer may have taken the place of some.
                let now = [model.kv_pages()[3], model.kv_tokens()];
                if now != kv {
                    one_fits(&model)?;
                    eprintln!("{}", room_line(context, sessions, now));
                }
            }
            match args.prefixes {
                0 => eprintln!("prefix cache: off"),
                cap => {
                    let kept = model.keep_prefixes(Some(cap));
                    kept.map_err(|e| {
                        Failure::new(Code::of(&e), format!("cannot keep prefixes: {e}"))
                    })?;
                    kept_for(context, cap, model.kept_need(context).unwrap_or(0))
                        .map_err(|why| Failure::new(Code::Config, why))?;
                    eprintln!("prefix cache: up to {} GiB of host memory", cap >> 30);
                }
            }
            if !check.run(&mut &mut model, &script, &end)? {
                return Ok(());
            }
            if args.constrain || args.extras {
                // Last, so that everything before it is as without: its small kernel is compiled
                // here and not while the first such request holds the others up. Nothing else needs
                // it, so without it the others are served.
                rllm_server::constrain::prepared(&states, model.prepare_steer());
            }
            quiet::serving();
            eprintln!("ready on {listen}, keys and values in {}", args.kv_format);
            let ended = worker.run(&mut model);
            println!("PEAK workspace,state,kv={:?}", model.peak_bytes());
            if model.mtp().is_some() {
                eprintln!("{}", drafts::graphs_line(&model));
                for line in drafts::rounds_lines(&model) {
                    eprintln!("{line}");
                }
            }
            Ok(ended?)
        }
    };
    let (engine, thread) =
        EngineHandle::spawn_with(options, vision, move |worker| kept.keep(model(worker)));
    let config = Config {
        model: args.model,
        context,
        max_tokens: args.max_tokens,
        key,
        ping: policy::PING,
        keep_alive: policy::keep_alive(context, args.keep_alive),
        responses: args.responses,
        constrain,
        extras,
    };
    let app = Arc::new(App {
        config,
        tokenizer,
        engine: engine.clone(),
        metrics,
    });
    let stop = async {
        let _ = stopped.await;
    };
    let served = runtime.block_on(serve(listener, app, stop, args.drain));
    let stopping = std::time::Instant::now();
    let ended = engine.join(thread);
    let took = stopping.elapsed().as_secs_f64();
    eprintln!("the model gave its memory back in {took:.2} s");
    // Does not wait for a prompt that is still being read.
    runtime.shutdown_background();
    ended.map_err(|why| codes.with(why))?;
    Ok(served.map_err(|e| text(&e))?)
}

/// Whether the workspace of the main card, if one is asked for, holds a step of the longest request.
/// Else the first long prompt would end with an error.
fn workspace_for(context: usize, workspace: Option<u64>) -> Result<(), String> {
    let least = workspace_least(context);
    match workspace.filter(|&bytes| bytes < least) {
        None => Ok(()),
        Some(bytes) => Err(format!(
            "--workspace-mib {} is too little for --context {context}: {} MiB are missing. Ask for \
             --workspace-mib {}",
            bytes >> 20,
            (least - bytes).div_ceil(1 << 20),
            least.div_ceil(1 << 20)
        )),
    }
}

/// Whether a request may be so long.
fn context_allowed(context: usize) -> Result<(), String> {
    match (1..=MAX_POSITIONS).contains(&context) {
        true => Ok(()),
        false => Err(format!(
            "--context {context}: a request has at least 1 token and at most {MAX_POSITIONS}"
        )),
    }
}

/// The longest request that `pages` KV pages hold, if any, of up to `context` tokens, which they do not
/// hold. `need` gives the pages of one of so many tokens.
fn longest(context: usize, pages: usize, need: impl Fn(usize) -> usize) -> Option<usize> {
    // `most` fits and `less` does not.
    let (mut most, mut less) = (0, context);
    while less - most > 1 {
        let middle = most + (less - most) / 2;
        *(if need(middle) <= pages {
            &mut most
        } else {
            &mut less
        }) = middle;
    }
    Some(most).filter(|&most| most > 0)
}

/// Whether a card of `total` bytes, which has room for `most` KV pages beside the model when nothing
/// else is on it, may hold a request of the full context: as [`holds`], but by the card and not by the
/// pages there are, so that only what no new start can cure is refused.
fn may_hold(
    context: usize,
    most: usize,
    total: u64,
    need: impl Fn(usize) -> usize,
    small: usize,
) -> Result<(), String> {
    let all = need(context);
    if all <= most {
        return Ok(());
    }
    let mut ask = Vec::new();
    if let Some(tokens) = longest(context, most, need) {
        ask.push(format!("--context {tokens}"));
    }
    if small <= most {
        ask.push(format!(
            "--kv-format fp4b, which takes {small} pages for it"
        ));
    }
    let ask = match ask.is_empty() {
        true => String::new(),
        false => format!(". Ask for {}", ask.join(", or for ")),
    };
    Err(format!(
        "--context {context} takes {all} KV pages of 2 MiB, and beside the model a card of {} MiB has \
         room for {most} at the most, with nothing else on it: {} MiB are missing{ask}",
        total >> 20,
        (all - most) * 2
    ))
}

/// Whether `pages` KV pages of 2 MiB hold a request of the full context when it is alone. `need` gives
/// the pages of one of so many tokens, and `small` those of the context in the smallest format. A
/// server that could never run such a request does not start, as vLLM does not: the limit that
/// clients see has to be true.
fn holds(
    context: usize,
    pages: usize,
    need: impl Fn(usize) -> usize,
    small: usize,
) -> Result<(), String> {
    let all = need(context);
    if all <= pages {
        return Ok(());
    }
    let (held, ask) = match longest(context, pages, need) {
        Some(most) => (
            format!("one request of up to {most} tokens"),
            format!("Ask for --context {most}, or for more --kv-pages"),
        ),
        None => ("no request".into(), "Ask for more --kv-pages".into()),
    };
    let small = match small < all {
        true => format!(", or for --kv-format fp4b, which takes {small} for it"),
        false => String::new(),
    };
    Err(format!(
        "{pages} KV pages of 2 MiB hold {held}, not of {context}, which takes {all}: {} MiB are \
         missing. {ask}{small}",
        (all - pages) * 2
    ))
}

/// What the KV pages of 2 MiB hold, for the log.
fn room_line(context: usize, sessions: usize, [pages, tokens]: [usize; 2]) -> String {
    format!(
        "KV: {pages} pages of 2 MiB ({:.1} GiB), {tokens} tokens for all of {sessions} \
         sessions, up to {context} for one",
        pages as f64 / 512.
    )
}

/// Whether a store of `cap` bytes keeps a prompt of the full context, which takes `need`. One that
/// does not would read a long conversation from its start at every turn, and say nothing. Contexts
/// up to the default are served as they always were.
fn kept_for(context: usize, cap: usize, need: usize) -> Result<(), String> {
    if context <= DEFAULT_POSITIONS || need <= cap {
        return Ok(());
    }
    Err(format!(
        "--prefix-cache-gib {} keeps no prompt of the {context} tokens of --context: {} MiB are \
         missing. Ask for --prefix-cache-gib {}, for a smaller --context, or for --no-prefix-cache",
        cap >> 30,
        (need - cap).div_ceil(1 << 20),
        need.div_ceil(1 << 30)
    ))
}

/// How many pages a session takes, for scripts: each array has its own, the last one in part.
/// `tools/api/kv_pages.py` reads this line.
fn blocks_of(arrays: &[usize]) -> String {
    let mut sizes = std::collections::BTreeMap::new();
    for bytes in arrays {
        *sizes.entry(bytes).or_insert(0) += 1;
    }
    let each: Vec<_> = sizes.iter().map(|(b, n)| format!("{n} x {b}")).collect();
    let each = each.join(", ");
    format!("KV arrays, bytes of {PREFILL_CHUNK} tokens: {each}")
}

/// Ctrl-C, and on Linux also what `docker stop` sends. Listens all the time, so that none is lost.
struct Signals {
    #[cfg(unix)]
    interrupt: tokio::signal::unix::Signal,
    #[cfg(unix)]
    terminate: tokio::signal::unix::Signal,
    #[cfg(windows)]
    interrupt: tokio::signal::windows::CtrlC,
}

impl Signals {
    #[cfg(unix)]
    fn listen() -> std::io::Result<Self> {
        use tokio::signal::unix::{SignalKind, signal};
        Ok(Self {
            interrupt: signal(SignalKind::interrupt())?,
            terminate: signal(SignalKind::terminate())?,
        })
    }
    #[cfg(windows)]
    fn listen() -> std::io::Result<Self> {
        let interrupt = tokio::signal::windows::ctrl_c()?;
        Ok(Self { interrupt })
    }

    async fn next(&mut self) {
        let interrupt = std::pin::pin!(self.interrupt.recv());
        #[cfg(unix)]
        futures_util::future::select(interrupt, std::pin::pin!(self.terminate.recv())).await;
        #[cfg(windows)]
        interrupt.await;
    }
}

/// Where the image encoder goes ([`setup::plan`]): on the second card, or on the main one with
/// `--vision-on-main`. Never with `--no-vision`, with the fixed answer, or with one card and no
/// switch: every image is then refused with the 400 of a server without images.
fn vision(args: &Args, start: &front::Start) -> Result<setup::Plan, String> {
    if args.manifest.is_none() {
        let why = if args.vision.off {
            "--no-vision"
        } else {
            "the fixed answer has no image encoder"
        };
        return Ok(setup::Plan::Refused(why.into()));
    }
    let main = start.cards.main.as_ref().map_or(0, |card| card.ordinal);
    // Only a second card that is to hold a band: one ruled out at start never reads.
    let second = (start.cards.front.as_ref())
        .filter(|_| start.state.is_none())
        .map(|card| card.ordinal);
    let reserve = args.front.reserve_mib();
    setup::plan(&args.vision, &args.checkpoint, main, second, reserve)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn images_are_refused_with_no_vision_and_while_no_encoder_is_there() {
        let run = |line: &str| parse(line.split_whitespace().map(String::from));
        assert!(!run("c m").unwrap().vision.off);
        assert!(run("c m --no-vision").unwrap().vision.off);
        assert!(run("c --fake --no-vision --queue 3").unwrap().vision.off);
        assert_eq!(run("c --fake").unwrap().order, ReadOrder::Between);
        for (name, order) in [
            ("short", ReadOrder::Short),
            ("between", ReadOrder::Between),
            ("arrival", ReadOrder::Arrival),
        ] {
            let args = run(&format!("c m --read-order {name}")).unwrap();
            assert_eq!(args.order, order);
            assert!(
                USAGE.contains(&format!(" {name}: "))
                    || USAGE.contains(&format!("{name} (default): "))
            );
        }
        let ahead = |line: &str| run(line).unwrap().between_answer;
        assert_eq!(ahead("c m"), 256);
        assert!(USAGE.contains("until it has N tokens, default\n                       256."));
        assert_eq!(ahead("c m --between-answer-tokens 0"), 0);
        assert_eq!(ahead("c m --between-answer-tokens 512 --queue 3"), 512);
        let card = |ordinal| rllm_cuda::Card {
            ordinal,
            uuid: format!("GPU-{ordinal}"),
            name: "card".into(),
            total_bytes: 16 << 30,
        };
        let start = |front: Option<rllm_cuda::Card>, state| front::Start {
            mode: front::Flags::default().mode(),
            cards: front::Cards {
                main: Some(card(0)),
                front,
            },
            state,
            lines: Vec::new(),
        };
        let refused = |line: &str, start: &front::Start| {
            matches!(
                vision(&run(line).unwrap(), start),
                Ok(setup::Plan::Refused(_))
            )
        };
        // One card: no encoder unless asked for; and never with --no-vision or the fixed answer.
        let one = start(None, Some(FrontState::Off));
        let two = start(Some(card(1)), None);
        assert!(refused("c m --no-vision", &one));
        assert!(refused("c m", &one));
        assert!(refused("c m --no-vision", &two));
        assert!(refused("c --fake --vision-on-main", &two));
        // A second card ruled out at start reads no images either.
        assert!(refused(
            "c m",
            &start(Some(card(1)), Some(FrontState::TooSmall))
        ));
        assert!(setup::USAGE.contains("--no-vision"));
        assert!(setup::USAGE.contains("--vision-on-main"));
    }

    #[test]
    fn a_workspace_smaller_than_any_run_needs_is_refused() {
        let run = |line: &str| parse(line.split_whitespace().map(String::from));
        assert_eq!(run("c m").unwrap().workspace, None);
        let least = WORKSPACE_LEAST >> 20;
        assert_eq!(
            run("c m --workspace-mib 512").unwrap().workspace,
            Some(512 << 20)
        );
        let at_least = format!("c m --workspace-mib {least}");
        assert_eq!(run(&at_least).unwrap().workspace, Some(WORKSPACE_LEAST));
        for wrong in ["383", "0", "-1", "all", "99999999999999999999", ""] {
            assert!(run(&format!("c m --workspace-mib {wrong}")).is_none());
        }
        assert!(USAGE.contains(&format!("at least {least}")));
        // The scores of a long prompt go through the workspace in pieces: no context needs more.
        for context in [1, DEFAULT_POSITIONS, 600_000, MAX_POSITIONS] {
            assert!(workspace_for(context, Some(WORKSPACE_LEAST)).is_ok());
            assert!(workspace_for(context, None).is_ok());
        }
        let why = workspace_for(MAX_POSITIONS, Some(WORKSPACE_LEAST - (3 << 20))).unwrap_err();
        assert!(
            why.contains("3 MiB are missing. Ask for --workspace-mib 384"),
            "{why}"
        );
    }

    #[test]
    fn single_gpu_limits_cuda_to_the_main_card_only_with_a_manifest() {
        let visible = |line: &str, current: Option<&str>| {
            let args = parse(line.split_whitespace().map(String::from)).unwrap();
            args.visible_devices(current.map(std::ffi::OsStr::new))
        };
        let a = "GPU-aaaaaaaa-0000-0000-0000-000000000000";
        let b = "GPU-bbbbbbbb-0000-0000-0000-000000000000";
        let both = format!("{a},{b}");
        let single = "c m --single-gpu";
        let named = format!("{single} --gpu {b}");
        assert_eq!(visible(&named, None).as_deref(), Some(b));
        assert_eq!(visible(&named, Some(&both)).as_deref(), Some(b));
        assert_eq!(visible(&named, Some(b)).as_deref(), Some(b));
        assert_eq!(
            visible(&named, Some(&format!(" {a},\t{b} "))).as_deref(),
            Some(b)
        );
        assert_eq!(
            visible(&named, Some(&format!(", \t{b}, {a}"))).as_deref(),
            Some(b)
        );
        for list in ["", a, "0,1", "GPU-bbbbbbbb", &format!("{b}0")] {
            assert_eq!(visible(&named, Some(list)), None, "{list}");
        }
        assert_eq!(visible(single, None).as_deref(), Some("0"));
        assert_eq!(visible(single, Some("1,0")).as_deref(), Some("1"));
        assert_eq!(visible(single, Some(&both)).as_deref(), Some(a));
        assert_eq!(visible(single, Some(" \t, 1 ,\t0 ")).as_deref(), Some("1"));
        assert_eq!(visible(single, Some("")), None);
        for line in [
            "c m",
            &format!("c m --gpu {b}"),
            &format!("c m --front-gpu {b}"),
            "c --fake --single-gpu",
            &format!("c --fake --single-gpu --gpu {b}"),
        ] {
            assert_eq!(visible(line, None), None, "{line}");
            assert_eq!(visible(line, Some(&both)), None, "{line}");
        }
    }

    #[test]
    fn the_kv_has_to_hold_one_full_context() {
        let said = room_line(100, 4, [512, 4608]);
        assert!(
            said.contains("512 pages of 2 MiB (1.0 GiB), 4608 tokens"),
            "{said}"
        );
        // One page a token.
        let room = |context, pages| holds(context, pages, |n| n, 60);
        assert!(room(100, 512).is_ok());
        assert!(room(100, 100).is_ok());
        // No length fits: none is asked for.
        let why = room(100, 0).unwrap_err();
        assert!(!why.contains("--context 0"), "{why}");
        assert!(why.contains("Ask for more --kv-pages"), "{why}");
        for pages in [1, 2, 50, 99] {
            let why = room(100, pages).unwrap_err();
            assert!(
                why.contains(&format!("Ask for --context {pages},")),
                "{why}"
            );
            let missing = format!("takes 100: {} MiB are missing", 2 * (100 - pages));
            assert!(why.contains(&missing), "{why}");
            assert!(why.ends_with("--kv-format fp4b, which takes 60 for it"));
        }
        // Already in the smallest format.
        let why = holds(100, 99, |n| n, 100).unwrap_err();
        assert!(why.ends_with("or for more --kv-pages"), "{why}");
    }

    /// What the service of the reference machine gives, and a session of 1M tokens.
    #[test]
    fn a_million_tokens_fit_the_pages_of_the_service_in_4_bits_and_not_in_fp8() {
        // `config.json` as the checkpoint has it, by another name in the tree.
        let dir = std::env::temp_dir().join(format!("rllm-pages-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let config = include_bytes!("../../rllm-checkpoint/tests/qwen4-35b-a3b.config.json");
        std::fs::write(dir.join("config.json"), config).unwrap();
        let of = |format| session_pages(&dir, format).unwrap();
        let (fp8, fp4b) = (of(&kv_format::FP8), of(&kv_format::FP4B));
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(holds(MAX_POSITIONS, 4110, &fp4b, 3200).is_ok());
        assert!(holds(DEFAULT_POSITIONS, 4110, &fp8, 800).is_ok());
        let why = holds(MAX_POSITIONS, 4110, &fp8, fp4b(MAX_POSITIONS)).unwrap_err();
        assert_eq!(
            why,
            "4110 KV pages of 2 MiB hold one request of up to 786432 tokens, not of 1048576, which \
             takes 5480: 2740 MiB are missing. Ask for --context 786432, or for more --kv-pages, or \
             for --kv-format fp4b, which takes 3200 for it"
        );
    }

    /// A command line as `tools/target/compose.rllm.yaml` puts it together: the last of two equal
    /// flags counts.
    #[test]
    fn the_flags_of_a_server_of_a_million_tokens_go_behind_those_of_the_service() {
        let line = "c m --listen 127.0.0.1:18082 --model my-model --gpu GPU-aaaa --prefix-cache-gib 7 \
                    --drain 30 --mtp --kv-pages 4110 --min-capacity 786432 --workspace-mib 512 \
                    --context 1048576 --kv-format fp4b --max-tokens 32768 --prefix-cache-gib 13";
        let a = parse(line.split_whitespace().map(String::from)).unwrap();
        assert_eq!((a.context, a.kv_format.name), (MAX_POSITIONS, "fp4b"));
        assert_eq!((a.max_tokens, a.prefixes >> 30), (Some(32_768), 13));
        assert_eq!((a.kv_pages, a.sessions), (Some(4110), 4));
        assert_eq!(a.keep_alive, None);
        assert!(a.front.check().is_ok() && a.drafts.check().is_ok());
        assert!(workspace_for(a.context, a.workspace).is_ok());
        let before = a.drafts.check_before_loading(a.sessions, a.context, None);
        assert!(before.is_ok());
    }

    /// Before the load, by the card: 4,159 pages are what the main card of the reference machine
    /// has room for by default (`most_pages`), and 0 what one does that the model alone does not
    /// fit.
    #[test]
    fn a_context_that_the_card_never_holds_is_refused_by_the_card() {
        let hold = |context: usize, most, small| {
            may_hold(
                context,
                most,
                48_403 << 20,
                |n: usize| n.div_ceil(100),
                small,
            )
        };
        assert!(hold(415_900, 4_159, 0).is_ok());
        let why = hold(548_000, 4_159, 3_200).unwrap_err();
        assert_eq!(
            why,
            "--context 548000 takes 5480 KV pages of 2 MiB, and beside the model a card of 48403 \
             MiB has room for 4159 at the most, with nothing else on it: 2642 MiB are missing. Ask \
             for --context 415900, or for --kv-format fp4b, which takes 3200 pages for it"
        );
        let why = hold(548_000, 3_000, 3_200).unwrap_err();
        assert!(why.ends_with("Ask for --context 300000"), "{why}");
        let why = hold(548_000, 0, 3_200).unwrap_err();
        assert!(why.ends_with("10960 MiB are missing"), "{why}");
    }

    #[test]
    fn a_context_past_the_default_needs_a_store_that_keeps_it() {
        // 11.88 GiB in FP8.
        let need = 12_756_000_000;
        assert!(kept_for(MAX_POSITIONS, 13 << 30, need).is_ok());
        let why = kept_for(MAX_POSITIONS, 7 << 30, need).unwrap_err();
        assert!(why.contains("4998 MiB are missing"), "{why}");
        assert!(why.contains("Ask for --prefix-cache-gib 12,"), "{why}");
        // As always: such a server starts, and keeps what fits.
        assert!(kept_for(DEFAULT_POSITIONS, 1 << 30, need).is_ok());
    }

    #[test]
    fn the_interface_of_codex_is_there_unless_it_is_turned_off() {
        let there = |more: &[&str]| {
            let args = ["checkpoint", "manifest"].iter().chain(more);
            parse(args.map(|a| a.to_string())).map(|a| a.responses)
        };
        assert_eq!(there(&[]), Some(true));
        assert_eq!(there(&["--no-responses", "--sessions", "2"]), Some(false));
        assert!(USAGE.contains("--no-responses"));
    }

    #[test]
    fn keys_and_values_are_fp8_unless_another_format_is_asked_for() {
        let format = |more: &[&str]| {
            let args = ["checkpoint", "manifest"].iter().chain(more);
            parse(args.map(|a| a.to_string())).map(|a| a.kv_format.name)
        };
        assert_eq!(format(&[]), Some("fp8"));
        assert_eq!(format(&["--kv-format", "bf16"]), Some("bf16"));
        assert_eq!(format(&["--kv-format", "fp8"]), Some("fp8"));
        assert_eq!(
            format(&["--sessions", "2", "--kv-format", "bf16"]),
            Some("bf16")
        );
        assert_eq!(format(&["--kv-format", "fp4"]), Some("fp4"));
        assert_eq!(format(&["--kv-format", "fp4b"]), Some("fp4b"));
        for unknown in ["fp5", "FP8", "FP4", ""] {
            assert_eq!(format(&["--kv-format", unknown]), None);
        }
        assert_eq!(format(&["--kv-format"]), None);
        assert!(USAGE.contains("fp8 (default), or bf16"));
        for known in kv_format::FORMATS {
            assert!(USAGE.contains(known.name), "{known}");
        }
    }

    #[test]
    fn scripts_learn_the_size_of_the_kv() {
        let (pair, group) = (2 << 20, 128 << 10);
        let layers = [pair, pair, group].repeat(10);
        assert_eq!(
            blocks_of(&layers),
            "KV arrays, bytes of 2048 tokens: 10 x 131072, 20 x 2097152"
        );
    }

    #[test]
    fn prefixes_are_kept_unless_told_otherwise() {
        let run = |line: &str| parse(line.split_whitespace().map(String::from));
        let cap = |line: &str| run(line).map(|a| a.prefixes >> 30);
        assert_eq!(cap("c m"), Some(16));
        assert_eq!(cap("c m --prefix-cache-gib 5"), Some(5));
        assert_eq!(cap("c m --prefix-cache-gib 5 --no-prefix-cache"), Some(0));
        assert_eq!(run("c m").unwrap().max_tokens, None);
        assert_eq!(run("c m --max-tokens 9").unwrap().max_tokens, Some(9));
        for bad in [
            "--prefix-cache-gib 0",
            "--prefix-cache-gib 18446744073709551615",
        ] {
            assert!(run(&format!("c m {bad}")).is_none(), "{bad}");
        }
    }

    #[test]
    fn the_flags_of_the_cards_are_taken_and_checked_before_anything_loads() {
        let run = |line: &str| parse(line.split_whitespace().map(String::from));
        let (a, b) = ("GPU-aaaa", "GPU-bbbb");
        let none = run("c m").unwrap();
        assert_eq!(none.front, front::Flags::default());
        let all = run(&format!(
            "c m --sessions 2 --gpu {a} --front-gpu {b} --front-layers 8 \
             --front-reserve-mib 3000 --front-timeout-ms 400 --no-prefix-cache"
        ))
        .unwrap();
        assert_eq!((all.sessions, all.prefixes), (2, 0));
        let f = &all.front;
        assert_eq!(
            (f.gpu.as_deref(), f.front_gpu.as_deref()),
            (Some(a), Some(b))
        );
        assert_eq!(
            (f.k(), f.reserve_mib(), f.timeout().as_millis()),
            (8, 3000, 400)
        );
        assert!(f.check().is_ok());
        assert!(run(&format!("c --fake --front-gpu {b}")).is_some());
        for bad in [
            "--front-layers x",
            "--front-timeout-ms 0",
            "--front-gpu",
            "--front-what 1",
        ] {
            assert!(run(&format!("c m {bad}")).is_none(), "{bad}");
        }
        // The mode that picks the card takes them alone.
        let picked = run("c m --front-layers 11 --front-reserve-mib 3000 --front-hang-ms 2000");
        let picked = picked.unwrap().front;
        assert!(picked.check().is_ok());
        assert_eq!((picked.k(), picked.hang().as_millis()), (11, 2000));
        assert!(run("c m --single-gpu").unwrap().front.single_gpu);
        for (line, says) in [
            ("--single-gpu --front-layers 8".to_string(), "--single-gpu"),
            (format!("--single-gpu --front-gpu {b}"), "--single-gpu"),
            ("--front-hang-ms 10".to_string(), "below the deadline"),
            (format!("--front-gpu {b} --front-layers 1"), "2 <= k < 40"),
            (format!("--front-gpu {b} --front-layers 40"), "2 <= k < 40"),
            (
                format!("--gpu {a} --front-gpu {}", a.to_lowercase()),
                "both name",
            ),
        ] {
            let why = run(&format!("c m {line}"))
                .unwrap()
                .front
                .check()
                .unwrap_err();
            assert!(why.contains(says), "{line}: {why}");
        }
    }

    #[test]
    fn options_are_checked_before_anything_loads() {
        let run = |line: &str| parse(line.split_whitespace().map(String::from));
        let a = run("c m --listen 0.0.0.0:80 --sessions 3 --timeout 5 --no-prefix-cache").unwrap();
        assert_eq!((a.listen.port(), a.sessions), (80, 3));
        assert_eq!(a.timeout, Some(Duration::from_secs(5)));
        assert!(run("c --fake").unwrap().manifest.is_none());
        // Nothing is said into a silent stream unless it is asked for, or the context is longer.
        let alive = |line: &str| {
            let args = run(line).unwrap();
            policy::keep_alive(args.context, args.keep_alive).as_secs()
        };
        assert_eq!(alive("c m"), 0);
        assert_eq!(alive("c m --context 262144"), 0);
        assert_eq!(alive("c m --context 262145"), 15);
        assert_eq!(alive("c m --context 1048576"), 15);
        assert_eq!(alive("c m --context 1048576 --keep-alive-secs 0"), 0);
        assert_eq!(alive("c m --keep-alive-secs 7"), 7);
        // Longer sessions only for those who ask.
        let context = |line: &str| run(line).unwrap().context;
        assert_eq!(context("c m"), 262_144);
        assert_eq!(context("c m --context 1048576"), 1_048_576);
        assert_eq!([DEFAULT_POSITIONS, MAX_POSITIONS], [262_144, 1_048_576]);
        for bad in [
            "",
            "c",
            "--fake",
            "c --context 5",
            "c m --context -1",
            "c m --context all",
            "c m --listen here",
            "c m --queue",
            "c m --read-order",
            "c m --read-order shortest",
            "c m --read-order Between",
            "c m --between-answer-tokens",
            "c m --between-answer-tokens -1",
            "c m --between-answer-tokens all",
            "c m --timeout 0",
            "c m --keep-alive-secs",
            "c m --keep-alive-secs -1",
            "c m --what",
        ] {
            assert!(run(bad).is_none(), "{bad}");
        }
    }

    /// `--mtp-read-share` among the other flags: a share that is not 0 or more is a wrong flag, and
    /// one without `--mtp` is refused before anything loads.
    #[test]
    fn the_read_share_of_the_drafts_is_taken_with_the_other_flags() {
        let run = |line: &str| parse(line.split_whitespace().map(String::from));
        let given = run("c m --mtp --mtp-read-share 0.5 --sessions 2").unwrap();
        assert_eq!((given.drafts.read_share(), given.sessions), (0.5, 2));
        assert!(given.drafts.check().is_ok());
        let default = run("c m --mtp").unwrap().drafts.read_share();
        assert_eq!(default, rllm_runtime::governor::READ_SHARE);
        for bad in ["-0.5", "nan", "inf", "half"] {
            assert!(
                run(&format!("c m --mtp --mtp-read-share {bad}")).is_none(),
                "{bad}"
            );
        }
        assert!(run("c m --mtp --mtp-read-share").is_none());
        let alone = run("c m --mtp-read-share 0.5").unwrap();
        assert!(alone.drafts.check().is_err());
    }

    /// The name clients call the model by is any label: it picks nothing, and `--model` needs one.
    #[test]
    fn the_name_of_the_model_is_taken_as_it_is() {
        let run = |line: &str| parse(line.split_whitespace().map(String::from));
        assert_eq!(run("c m").unwrap().model, "qwen4-35b-a3b");
        let named = run("c m --model my-model --sessions 2").unwrap();
        assert_eq!((named.model.as_str(), named.sessions), ("my-model", 2));
        assert_eq!(run("c --fake --model my-model").unwrap().model, "my-model");
        assert!(run("c m --model").is_none());
    }
}
