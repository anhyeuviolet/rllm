//! The one thread that owns the model, and how the HTTP side talks to it.
//!
//! Commands go in through one channel. Every request has its own channel out, which never
//! blocks: a client that reads slowly only lets its own answer pile up, and `max_tokens` bounds
//! that. Dropping a [`Generation`] cancels its request, wherever it is.
//!
//! A request with images that are still to encode waits on this thread, beside the queue of the
//! engine and counted in it, while the encoder thread ([`images`]) makes their vectors. It enters
//! the engine when they come back as a command; the loop never waits for them.
mod images;
mod inbox;

use crate::{
    answer::{Answer, Slice},
    drafts::StallLog,
    error::ApiError,
    extras::Steering,
    front::Pipe,
    metrics::ImageFailure,
    metrics::{Metrics, Stage},
    request::{Request, Timing},
    served::{Clock, Served},
    vision::{Gate, Held, Picture, Status, Vision, VisionSetup, budget::Hold},
};
use rllm_pool::Refusal;
use rllm_runtime::{
    RuntimeError,
    engine::{Engine, Event, Job, ReadOrder, Rejected, RequestFlags, Runner},
    model::TEND,
    prompt_image::{PromptImage, check_images},
    steer::Guide,
};
use rllm_text::tokenizer::Tokenizer;
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering::Relaxed},
        mpsc,
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};
use tokio::sync::{
    mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel},
    oneshot, watch,
};

/// What the HTTP side hears about a request. `Started` comes before the first `Slice`.
#[derive(Debug)]
pub enum Output {
    Started {
        /// Tokens of the prompt that were known already.
        cached: usize,
    },
    Slice(Slice),
}

/// An error may come at any time, also before `Started`.
type Sent = Result<Output, String>;

enum Command {
    Submit {
        ticket: u64,
        /// Boxed: with what it asks of how it is read, far larger than a cancel.
        request: Box<Request>,
        to: UnboundedSender<Sent>,
        reply: oneshot::Sender<Result<(), ApiError>>,
        /// For the encoder thread, to say when the images of the request are encoded.
        back: mpsc::Sender<Command>,
    },
    Cancel(u64),
    /// The vectors of the images of a request that waits for them, from the encoder thread.
    Encoded {
        ticket: u64,
        vectors: images::Vectors,
    },
    Shutdown,
}

/// When the engine last came forward. Written by its thread, read by the HTTP side.
struct Pulse {
    base: Instant,
    /// Milliseconds after `base`, plus one. 0 while there is nothing to do.
    last: AtomicU64,
}

impl Pulse {
    fn rest(&self) {
        self.last.store(0, Relaxed);
    }
    fn beat(&self) {
        let now = self.base.elapsed().as_millis() as u64;
        self.last.store(now + 1, Relaxed);
    }
    /// How long there has been work without a step.
    fn silent(&self) -> Duration {
        match self.last.load(Relaxed) {
            0 => Duration::ZERO,
            last => (self.base.elapsed()).saturating_sub(Duration::from_millis(last - 1)),
        }
    }
}

/// Steps in a row in which the model failed and nothing worked, until it counts as broken and the
/// server ends: better none than one that answers everybody with an error and says it is well. A
/// chunk that was read is no proof that it works: a model may read and never draw.
///
/// A prompt that goes between two chunks of another and fails before its first token is not one of
/// these. The other one is read on, and fails itself if the model is broken, so the server must not
/// end for it. But the fault may be in the way that only such prompts are read, and then each of
/// them would fail for ever beside a server that says it is well. So they have a count of their own,
/// and at the same number in a row nobody goes between any more ([`Worker::failed_between`]).
const FAILURES: usize = 3;
/// How often the numbers of the kept prefixes are read while nothing starts or ends. That walks
/// through all that is kept, so not after every step.
const LOOK: Duration = Duration::from_secs(1);
/// How long the model may take to give its memory back.
const END: Duration = Duration::from_secs(10);
/// How often the encoder is watched while requests wait for their images and nothing else runs.
const WATCH: Duration = Duration::from_millis(100);

#[derive(Clone)]
pub struct EngineHandle {
    commands: mpsc::Sender<Command>,
    /// True once the model is loaded. Closed when the thread ends, also by a panic.
    ready: watch::Receiver<bool>,
    pulse: Arc<Pulse>,
    timeout: Option<Duration>,
    stall: Duration,
    accept: Duration,
    /// None without an image encoder: images are refused.
    vision: Option<Arc<Vision>>,
}

pub struct Options {
    pub tokenizer: Arc<Tokenizer>,
    /// The tokens that end an answer.
    pub end: Vec<u32>,
    /// Requests that may wait beside the running ones.
    pub queue: usize,
    /// In which order the prompts of those that wait are read.
    pub order: ReadOrder,
    /// As [`Engine::set_between_answer_tokens`]. Counts with [`ReadOrder::Between`] only.
    pub between_answer: usize,
    /// The longest a request may take, waiting included.
    pub timeout: Option<Duration>,
    /// [`crate::policy::STALL`] and [`crate::policy::ACCEPT`], shorter in tests.
    pub stall: Duration,
    pub accept: Duration,
    pub metrics: Arc<Metrics>,
}

impl EngineHandle {
    /// `run` builds the model on the new thread, because a model cannot move between threads,
    /// and passes it to [`Worker::run`].
    pub fn spawn<F>(options: Options, run: F) -> (Self, JoinHandle<Result<(), String>>)
    where
        F: FnOnce(Worker) -> Result<(), String> + Send + 'static,
    {
        Self::spawn_with(options, None, run)
    }

    /// As [`Self::spawn`], with an image encoder on a thread of its own when `vision` has one.
    pub fn spawn_with<F>(
        options: Options,
        vision: Option<VisionSetup>,
        run: F,
    ) -> (Self, JoinHandle<Result<(), String>>)
    where
        F: FnOnce(Worker) -> Result<(), String> + Send + 'static,
    {
        let (vision, encoder, encoder_thread) = match vision {
            None => (None, None, None),
            Some(setup) => {
                let metrics = options.metrics.clone();
                let vision = Vision::new(setup.limits, setup.gate, metrics, options.queue);
                let vision = Arc::new(vision);
                let (jobs, thread) = images::spawn(setup.make, vision.clone());
                (Some(vision), Some(jobs), thread)
            }
        };
        let (commands, inbox) = mpsc::channel();
        let (loaded, ready) = watch::channel(false);
        let pulse = Arc::new(Pulse {
            base: Instant::now(),
            last: AtomicU64::new(0),
        });
        let handle = Self {
            commands,
            ready,
            pulse: pulse.clone(),
            timeout: options.timeout,
            stall: options.stall,
            accept: options.accept,
            vision: vision.clone(),
        };
        let worker = Worker {
            vision,
            encoder,
            encoder_thread,
            encoder_gone: Cell::new(false),
            pending: Cell::new(0),
            inbox,
            loaded,
            pulse,
            tokenizer: options.tokenizer,
            end: options.end.into(),
            queue: options.queue,
            order: options.order,
            between_answer: options.between_answer,
            metrics: options.metrics,
            held: Cell::new(false),
            tended_at: Cell::new(Instant::now()),
            chunk_ended_at: Cell::new(Instant::now()),
            stalls: RefCell::new(StallLog::default()),
        };
        (handle, std::thread::spawn(move || run(worker)))
    }

    /// Whether requests can be sent: the model is loaded, the thread runs, and its steps end.
    pub fn check(&self) -> Result<(), ApiError> {
        Err(ApiError::unavailable(
            if self.ready.has_changed().is_err() {
                "the engine has stopped"
            } else if !*self.ready.borrow() {
                "the model is not loaded"
            } else if self.pulse.silent() > self.stall {
                "the engine does not respond"
            } else {
                return Ok(());
            },
        ))
    }

    /// What the reading of images shares with the encoder. None: images are refused.
    pub fn vision(&self) -> Option<&Vision> {
        self.vision.as_deref()
    }

    /// Resolves when the thread has ended.
    pub async fn ended(&self) {
        let mut ready = self.ready.clone();
        while ready.changed().await.is_ok() {}
    }

    /// Ends every request and the thread.
    pub fn shutdown(&self) {
        let _ = self.commands.send(Command::Shutdown);
    }

    /// After [`Self::shutdown`]: waits until the model has given its memory back, and says how
    /// the thread ended. Does not wait for a model that still loads, because that cannot be
    /// interrupted and takes minutes. The end of the process frees it.
    pub fn join(&self, thread: JoinHandle<Result<(), String>>) -> Result<(), String> {
        if !*self.ready.borrow() && self.ready.has_changed().is_ok() {
            return Ok(());
        }
        let since = Instant::now();
        while !thread.is_finished() {
            if since.elapsed() > END {
                return Err("the engine thread does not end".into());
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        thread.join().map_err(|_| "the engine thread panicked")?
    }

    /// Resolves once the request is in the queue, or refused.
    pub async fn submit(&self, mut request: Request) -> Result<Generation, ApiError> {
        self.check()?;
        // Its images decode here, outside the readers of bodies and before the queue.
        if let Some(vision) = &self.vision {
            crate::vision::prepare::images(vision, &mut request.prompt).await?;
        }
        let gone = || ApiError::unavailable("the engine has stopped");
        let (to, outputs) = unbounded_channel();
        let (reply, accepted) = oneshot::channel();
        // Before the command is sent, so that a client that leaves now still cancels it.
        let generation = Generation {
            ticket: crate::random(),
            commands: self.commands.clone(),
            outputs,
            deadline: self.timeout.map(|t| tokio::time::Instant::now() + t),
        };
        let command = Command::Submit {
            ticket: generation.ticket,
            request: Box::new(request),
            to,
            reply,
            back: self.commands.clone(),
        };
        self.commands.send(command).map_err(|_| gone())?;
        // If this takes too long, the dropped `Generation` sends its cancel after the request, so
        // an engine that comes back does not keep it.
        tokio::time::timeout(self.accept, accepted)
            .await
            .map_err(|_| ApiError::unavailable("the engine does not respond"))?
            .map_err(|_| gone())??;
        Ok(generation)
    }
}

/// A request in the engine. Dropping it cancels the request.
pub struct Generation {
    ticket: u64,
    commands: mpsc::Sender<Command>,
    outputs: UnboundedReceiver<Sent>,
    deadline: Option<tokio::time::Instant>,
}

impl Generation {
    /// Names the request in the log, and in the ID its client sees.
    pub fn ticket(&self) -> u64 {
        self.ticket
    }

    /// Nothing comes after an error or after the slice with the end.
    pub async fn next(&mut self) -> Result<Output, ApiError> {
        let output = match self.deadline {
            Some(at) => tokio::time::timeout_at(at, self.outputs.recv())
                .await
                .map_err(|_| ApiError::timeout())?,
            None => self.outputs.recv().await,
        };
        output
            .unwrap_or_else(|| Err("the engine has stopped".into()))
            .map_err(ApiError::internal)
    }
}

impl Drop for Generation {
    fn drop(&mut self) {
        // A request that has ended is unknown by now, which is fine.
        let _ = self.commands.send(Command::Cancel(self.ticket));
    }
}

/// The way out for one request, shared by its `on_token` and the loop.
struct Outbox {
    to: UnboundedSender<Sent>,
    started: bool,
    /// The engine reports the start of a request after the step in which it may already have
    /// drawn the first token. That slice waits here.
    early: Option<Slice>,
    /// Sent only after the engine has counted the end of the request.
    last: Option<Slice>,
    cached: usize,
    tokens: usize,
}

impl Outbox {
    fn start(&mut self, cached: usize) {
        self.started = true;
        self.cached = cached;
        let _ = self.to.send(Ok(Output::Started { cached }));
        if let Some(slice) = self.early.take() {
            let _ = self.to.send(Ok(Output::Slice(slice)));
        }
    }
    fn slice(&mut self, slice: Slice) {
        if slice.end.is_some() {
            self.last = Some(slice);
        } else if self.started {
            let _ = self.to.send(Ok(Output::Slice(slice)));
        } else {
            debug_assert!(self.early.is_none());
            self.early = Some(slice);
        }
    }
}

struct Live {
    ticket: u64,
    /// The ID the engine gave.
    id: u64,
    outbox: Rc<RefCell<Outbox>>,
    prompt: usize,
    since: Instant,
    /// The share of the memory of images that its vectors hold, given back when it ends.
    _holds: Vec<Hold>,
}

/// What a request asks of its draws, to count it.
struct Asked {
    form: bool,
    extras: bool,
}

/// A request ready for the engine but for the vectors of its images.
struct Entry {
    ticket: u64,
    job: Job<'static>,
    flags: RequestFlags,
    /// Holds the answer to what it was asked for ([`Steering`]).
    guide: Option<Box<dyn Guide>>,
    asked: Asked,
    outbox: Rc<RefCell<Outbox>>,
    prompt: usize,
    timing: Timing,
    /// When it reached this thread.
    since: Instant,
    holds: Vec<Hold>,
}

/// A request whose images the encoder thread has. It holds a place in the queue.
struct Pending {
    entry: Entry,
    pictures: Vec<Picture>,
    cancel: Arc<AtomicBool>,
}

/// Where [`Worker::submit`] put a request.
enum Admitted {
    Live(Live),
    Pending(Box<Pending>),
}

/// The inside of the engine thread.
pub struct Worker {
    /// What the reading of requests shares with the encoder thread. None without an encoder.
    vision: Option<Arc<Vision>>,
    /// Where the images to encode go. None without an image encoder.
    encoder: Option<mpsc::Sender<images::Job>>,
    /// The thread of the encoder, to see that it ended ([`Self::watch`]).
    encoder_thread: Option<JoinHandle<()>>,
    /// The thread of the encoder ended, and its requests were failed; or it hangs on an image.
    encoder_gone: Cell<bool>,
    /// Requests that wait for the vectors of their images (those [`Self::run`] holds), which
    /// count in the queue.
    pending: Cell<usize>,
    inbox: mpsc::Receiver<Command>,
    loaded: watch::Sender<bool>,
    pulse: Arc<Pulse>,
    tokenizer: Arc<Tokenizer>,
    end: Arc<[u32]>,
    queue: usize,
    order: ReadOrder,
    between_answer: usize,
    metrics: Arc<Metrics>,
    /// No request starts while this holds: a band that came back waits for the prompts on their
    /// way.
    held: Cell<bool>,
    /// When the front started its last turn.
    tended_at: Cell<Instant>,
    /// A chunk can take a whole TEND. Commands get their turn after it ends.
    chunk_ended_at: Cell<Instant>,
    /// Which stalls of the drafts the log said, at most one line every ten minutes.
    stalls: RefCell<StallLog>,
}

impl Worker {
    /// Serves requests until the server shuts down. Fails when the model does, again and again. A
    /// fault of the front never gets here: the runtime reads that prompt on to its end on one card,
    /// so it neither fails a request nor counts as a failure.
    ///
    /// A model that ever had a front is tended after every step and every [`TEND`] while there is
    /// nothing to do: a front that hangs or dies is seen without a request, and comes back. While a
    /// band that came back waits for the prompts on their way, no request starts. A model that
    /// never had one waits as before.
    pub fn run<R: Runner + Pipe>(self, runner: R) -> Result<(), String> {
        let mut engine = Engine::new(Served::new(runner, self.metrics.clone()), self.queue);
        engine.set_read_order(self.order);
        let between = self.order == ReadOrder::Between;
        self.metrics.may_between.store(between, Relaxed);
        let ahead = if between { self.between_answer } else { 0 };
        self.set_between_answer(&mut engine, ahead);
        let mut live: Vec<Live> = Vec::new();
        // Requests that wait for the vectors of their images, in the order they came.
        let mut pending: Vec<Pending> = Vec::new();
        // Set by the requests whenever the model has decoded.
        let decoded = Rc::new(Cell::new(false));
        let mut failures = 0;
        let mut looked = Instant::now();
        let tended = engine.runner().tended();
        self.gauge(&engine);
        self.look(&engine);
        self.first_load();
        self.loaded.send_replace(true);
        let mut inbox = inbox::Inbox::new(&self.inbox);
        let result = loop {
            if self.watch(&mut pending) {
                self.set_pending(pending.len());
                self.gauge(&engine);
            }
            // Commands come before the next step, but not without end ([`inbox`]). Without work,
            // sleep: with work that is held back and none running, too. While images are read,
            // wake up now and then to watch their encoder.
            let command = if engine.idle() || self.stopped(&engine) {
                if engine.idle() {
                    engine.runner_mut().rest();
                }
                self.look(&engine);
                self.pulse.rest();
                let watch = (!pending.is_empty() || self.loading()).then_some(WATCH);
                let command = match tended {
                    false => match inbox.wait(watch) {
                        Ok(command) => Some(command),
                        Err(mpsc::RecvTimeoutError::Timeout) => None,
                        Err(mpsc::RecvTimeoutError::Disconnected) => Some(Command::Shutdown),
                    },
                    true => self.wait(&mut engine, &mut live, |interval| {
                        let left = interval.saturating_sub(self.tended_at.get().elapsed());
                        inbox.wait(Some(left))
                    }),
                };
                self.pulse.beat();
                match command {
                    Some(command) => command,
                    None => continue,
                }
            } else {
                match inbox.next() {
                    Some(command) => command,
                    None => {
                        inbox.stepped();
                        let mut failed = None;
                        let mut worked = false;
                        let events = engine.step();
                        if !events.is_empty() {
                            engine.runner().gauge();
                        }
                        let look = !events.is_empty() || looked.elapsed() > LOOK;
                        let ended = !events.is_empty();
                        for event in events {
                            worked |= matches!(event, Event::Done { .. });
                            let between = matches!(event, Event::Failed { id, .. }
                                if engine.runner().unread_between(id));
                            match self.report(event, &mut live) {
                                Some(why) if between => self.failed_between(&mut engine, &why),
                                why => failed = why.or(failed),
                            }
                        }
                        if ended {
                            engine
                                .runner_mut()
                                .retain(|id| live.iter().any(|l| l.id == id));
                        }
                        if tended {
                            self.tend(&mut engine, &mut live);
                        }
                        self.pulse.beat();
                        self.gauge(&engine);
                        if look {
                            self.look(&engine);
                            looked = Instant::now();
                        }
                        // A step that fails for every session is one failure.
                        match failed {
                            _ if decoded.take() || worked => failures = 0,
                            Some(_) => failures += 1,
                            None => {}
                        }
                        if let Some(why) = failed.filter(|_| failures == FAILURES) {
                            break Err(format!(
                                "the model failed {FAILURES} times in a row: {why}"
                            ));
                        }
                        continue;
                    }
                }
            };
            // The place in the queue that a request with images held while it decoded: given back
            // once the gauge counts it here, so that no moment counts it nowhere.
            let mut place = None;
            match command {
                Command::Submit {
                    ticket,
                    mut request,
                    to,
                    reply,
                    back,
                } => {
                    place = request.prompt.place.take();
                    let queued = place.is_some();
                    let submitted =
                        self.submit(&mut engine, &decoded, ticket, *request, queued, to, back);
                    if submitted.is_err() {
                        self.metrics.rejected.fetch_add(1, Relaxed);
                    }
                    let _ = reply.send(submitted.map(|admitted| match admitted {
                        Admitted::Live(request) => live.push(request),
                        Admitted::Pending(request) => pending.push(*request),
                    }));
                }
                Command::Cancel(ticket) => {
                    if let Some(i) = live.iter().position(|l| l.ticket == ticket) {
                        let request = live.remove(i);
                        self.cancel(&mut engine, &request, "cancelled");
                    } else if let Some(request) = unpend(&mut pending, ticket) {
                        request.cancel.store(true, Relaxed);
                        self.close_pending(&request, "cancelled", &self.metrics.cancelled);
                    }
                }
                Command::Encoded { ticket, vectors } => {
                    if let Some(request) = unpend(&mut pending, ticket) {
                        self.encoded(&mut engine, &mut live, request, vectors);
                    }
                }
                Command::Shutdown => break Ok(()),
            }
            self.set_pending(pending.len());
            self.gauge(&engine);
            drop(place);
        };
        engine.runner_mut().shutdown();
        for request in live {
            self.cancel(&mut engine, &request, "stopped");
            let why = "the server is shutting down".into();
            let _ = request.outbox.borrow().to.send(Err(why));
        }
        for request in pending {
            request.cancel.store(true, Relaxed);
            self.close_pending(&request, "stopped", &self.metrics.cancelled);
            let why = "the server is shutting down".into();
            let _ = request.entry.outbox.borrow().to.send(Err(why));
        }
        self.set_pending(0);
        self.gauge(&engine);
        result
    }

    /// The images of a request are encoded, or failed: it enters the engine, or ends.
    fn encoded<R: Runner + Pipe>(
        &self,
        engine: &mut Engine<'_, Served<R>>,
        live: &mut Vec<Live>,
        request: Pending,
        vectors: images::Vectors,
    ) {
        let to = request.entry.outbox.borrow().to.clone();
        let (ticket, prompt, since) = (
            request.entry.ticket,
            request.entry.prompt,
            request.entry.since,
        );
        let entered = vectors.and_then(|vectors| {
            let images = place(&request.pictures, vectors)?;
            self.enter(engine, request.entry, images)
                .map_err(|e| ApiError::from(e).message)
        });
        match entered {
            Ok(request) => live.push(request),
            Err(why) => {
                self.metrics.failed.fetch_add(1, Relaxed);
                eprintln!(
                    "request {ticket:016x}: failed while its images were read, prompt {prompt} in \
                     {:.2} s: {why}",
                    since.elapsed().as_secs_f64()
                );
                let _ = to.send(Err(why));
            }
        }
    }

    /// How many requests wait for their images, for the queue and for `/metrics`.
    fn set_pending(&self, n: usize) {
        self.pending.set(n);
        if let Some(vision) = &self.vision {
            vision.counts.waiting.store(n as u64, Relaxed);
        }
    }

    /// What the reading of requests shares with the encoder thread: for start-up, to say where
    /// it goes and to wait for it. None without an encoder.
    pub fn vision(&self) -> Option<&Arc<Vision>> {
        self.vision.as_ref()
    }

    /// An encoder that loads at once ([`Gate::Always`]) is there before the server says it is
    /// ready, or has said why it is not.
    fn first_load(&self) {
        let Some(vision) = &self.vision else { return };
        let since = Instant::now();
        while vision.gate() == Gate::Always
            && vision.status() == Status::Loading
            && !self.encoder_thread.as_ref().is_none_or(|t| t.is_finished())
            && since.elapsed() < vision.limits.load_timeout
        {
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    /// Fails every request that waits for its images when their encoder can no longer give them:
    /// its thread ended, or it has been on one image for longer than
    /// [`crate::vision::Limits::timeout`]. Stops the image being encoded when the card of the
    /// encoder went down. Text goes on in all cases. True when a request ended.
    fn watch(&self, pending: &mut Vec<Pending>) -> bool {
        let Some(vision) = &self.vision else {
            return false;
        };
        if vision.gate() == Gate::Front && !vision.wanted() {
            vision.stop_current();
        }
        let ended = self
            .encoder_thread
            .as_ref()
            .is_some_and(|t| t.is_finished());
        let all = if ended {
            if !self.encoder_gone.replace(true) {
                let why = "the thread of the image encoder has ended";
                eprintln!("images: {why}; requests with images are refused, text goes on");
                vision.set_status(Status::Down(why.into()));
            }
            Some((
                "this server reads no images now: the thread of the image encoder has ended".into(),
                ImageFailure::Stopped,
            ))
        } else if let Some(why) = vision.overdue() {
            // Once for each image that hangs; the encoder thread loads it again when it lets go.
            eprintln!("images: {why}; it is loaded again once it lets go, text goes on");
            Some((format!("{why}; try again later"), ImageFailure::Timeout))
        } else if let Some(why) = vision.load_overdue() {
            eprintln!("images: {why}; images are refused until it ends, text goes on");
            Some((format!("{why}; try again later"), ImageFailure::Timeout))
        } else {
            None
        };
        if let Some((why, kind)) = all {
            let failed = !pending.is_empty();
            for request in pending.drain(..) {
                self.fail_pending(vision, &request, kind, why.clone());
            }
            return failed;
        }
        // Each request also has its own deadline, whatever the encoder does: one that waited
        // `timeout` while the encoder gave nothing ends, also one that came after the deadline
        // above fired, or while a load hangs.
        let quiet = vision.last_progress();
        let timeout = vision.limits.timeout;
        let before = pending.len();
        pending.retain(|request| {
            if request.entry.since.max(quiet).elapsed() <= timeout {
                return true;
            }
            let why = format!(
                "the image encoder gave no image for {} s while this request waited; try again \
                 later",
                timeout.as_secs_f64()
            );
            self.fail_pending(vision, request, ImageFailure::Timeout, why);
            false
        });
        pending.len() < before
    }

    /// A load of the encoder is under way and not yet late: the loop wakes now and then to see
    /// whether it is, as no request may come to make it look.
    fn loading(&self) -> bool {
        self.vision.as_ref().is_some_and(|v| v.load_watched())
    }

    /// Ends a request that waits for its images, with `why`.
    fn fail_pending(&self, vision: &Vision, request: &Pending, kind: ImageFailure, why: String) {
        request.cancel.store(true, Relaxed);
        vision.counts.failed(kind);
        self.close_pending(request, "failed", &self.metrics.failed);
        let _ = request.entry.outbox.borrow().to.send(Err(why));
    }

    /// Counts and logs a request that ended while its images were read. Never any of its text.
    fn close_pending(&self, request: &Pending, how: &str, counter: &AtomicU64) {
        counter.fetch_add(1, Relaxed);
        let entry = &request.entry;
        eprintln!(
            "request {:016x}: {how} while its images were read, prompt {} in {:.2} s",
            entry.ticket,
            entry.prompt,
            entry.since.elapsed().as_secs_f64()
        );
    }

    fn cancel<R: Runner + Pipe>(
        &self,
        engine: &mut Engine<'_, Served<R>>,
        request: &Live,
        how: &str,
    ) {
        if !request.outbox.borrow().started {
            engine
                .runner_mut()
                .cancelled_in_queue(request.id, request.prompt);
        }
        engine.cancel(request.id);
        engine.runner_mut().retain(|id| id != request.id);
        engine.runner().gauge();
        self.close(request, how, &self.metrics.cancelled);
    }

    /// Waits for the next command while there is nothing to step, and tends the front every
    /// [`TEND`]. Between warm-up chunks only check for commands. None means work can start.
    fn wait<R: Runner + Pipe>(
        &self,
        engine: &mut Engine<'_, Served<R>>,
        live: &mut Vec<Live>,
        mut receive: impl FnMut(Duration) -> Result<Command, mpsc::RecvTimeoutError>,
    ) -> Option<Command> {
        use mpsc::RecvTimeoutError::{Disconnected, Timeout};
        loop {
            let warming = engine.runner().warming();
            let interval = if warming { Duration::ZERO } else { TEND };
            let command = match receive(interval) {
                Ok(Command::Shutdown) | Err(Disconnected) => return Some(Command::Shutdown),
                Ok(command) => Some(command),
                Err(Timeout) => None,
            };
            let last = if warming {
                self.chunk_ended_at.get()
            } else {
                self.tended_at.get()
            };
            if command.is_none() || last.elapsed() >= TEND {
                self.pulse.beat();
                self.tend(engine, live);
                self.gauge(engine);
                self.pulse.rest();
            }
            match command {
                Some(command) => return Some(command),
                None if !engine.idle() && !self.stopped(engine) => return None,
                // The encoder of the images they wait for is watched between two turns.
                None if self.pending.get() > 0 || self.loading() => return None,
                None => {}
            }
        }
    }

    /// One turn of the front: hold new requests back or let them start, warm up a front that
    /// came back, and cancel what a fault of a test asks to.
    fn tend<R: Runner + Pipe>(&self, engine: &mut Engine<'_, Served<R>>, live: &mut Vec<Live>) {
        self.tended_at.set(Instant::now());
        let held = engine.runner_mut().tend(Instant::now());
        self.held.set(held);
        engine.set_hold(held);
        #[cfg(feature = "testing")]
        for id in engine.runner_mut().cancels(Instant::now()) {
            if let Some(i) = live.iter().position(|l| l.id == id) {
                let request = live.remove(i);
                let why = format!("cancelled by the header {}", crate::request::POKE_HEADER);
                self.cancel(engine, &request, "cancelled");
                let _ = request.outbox.borrow().to.send(Err(why));
            }
        }
        #[cfg(not(feature = "testing"))]
        let _ = live;
        if engine.runner().warming() {
            self.chunk_ended_at.set(Instant::now());
        }
    }

    /// `queued`: it holds a place in the queue while it decoded, which the loop gives back once
    /// the gauge counts it here, as pending or in the engine.
    #[allow(clippy::too_many_arguments)]
    fn submit<R: Runner + Pipe>(
        &self,
        engine: &mut Engine<'_, Served<R>>,
        decoded: &Rc<Cell<bool>>,
        ticket: u64,
        mut request: Request,
        queued: bool,
        to: UnboundedSender<Sent>,
        back: mpsc::Sender<Command>,
    ) -> Result<Admitted, ApiError> {
        let pictures = std::mem::take(&mut request.prompt.images);
        let holds = std::mem::take(&mut request.prompt.holds);
        let mut answer = Answer::new(self.tokenizer.clone(), self.end.clone(), &request)
            .map_err(|e| Rejected::Invalid(e.0))?;
        let outbox = Rc::new(RefCell::new(Outbox {
            to,
            started: false,
            early: None,
            last: None,
            cached: 0,
            tokens: 0,
        }));
        let (out, decoded) = (outbox.clone(), decoded.clone());
        let prompt = request.prompt.tokens.len();
        let (timing, flags) = (request.prompt.timing, request.prompt.flags);
        let submitted = Instant::now();
        let asked = Asked {
            form: request.form.is_some(),
            extras: request.extras.any(),
        };
        let thinking = request.prompt.thinking;
        let steering = Steering::new(
            (request.form)
                .map(|form| form.follow(&self.tokenizer, &self.end, thinking, &self.metrics)),
            request.penalties,
            request.extras,
            &request.prompt.tokens,
            &self.tokenizer,
        );
        let scored = steering.as_ref().and_then(Steering::scored);
        let guide = steering.map(|steering| Box::new(steering) as Box<dyn Guide>);
        // The end tokens that end this answer, which a model that drafts must not read past. Those
        // before `min_tokens` do not, but stopping the drafts there only costs a little speed.
        let end = match request.ignore_eos {
            true => Vec::new(),
            false => self.end.to_vec(),
        };
        let job = Job {
            prompt: request.prompt.tokens,
            shared: request.prompt.shared,
            max_tokens: request.max_tokens,
            end,
            sampling: request.sampling,
            seed: request.seed,
            on_token: Box::new(move |slice| {
                let mut out = out.borrow_mut();
                // Fails only for a token that the tokenizer does not know.
                let (mut slice, taken) =
                    answer.push(slice).map_err(|e| RuntimeError::Invalid(e.0))?;
                if let Some(scored) = &scored {
                    // One for each token of the slice, also for those that nobody takes any more.
                    let mut scored = scored.borrow_mut();
                    let used = scored.drain(..).take(taken.used).enumerate();
                    let own = used.filter(|(i, _)| !slice.noted.contains(i));
                    slice.scores = own.map(|(_, scores)| scores).collect();
                }
                // The first token comes from reading the prompt.
                if out.tokens > 0 {
                    decoded.set(true);
                }
                out.tokens = answer.tokens();
                out.slice(slice);
                Ok(taken)
            }),
        };
        let entry = Entry {
            ticket,
            job,
            flags,
            guide,
            asked,
            outbox,
            prompt,
            timing,
            since: submitted,
            holds,
        };
        // Requests with images count in the queue: those that wait for their vectors, and those
        // that hold a place while they decode, other than this one.
        let decoding = self.vision.as_ref().map_or(0, |v| v.decoding());
        let waiting = self.pending.get() + decoding.saturating_sub(queued as usize);
        if waiting == 0 && pictures.is_empty() {
            return Ok(self.enter(engine, entry, Vec::new()).map(Admitted::Live)?);
        }
        // What the engine would refuse comes first, as there; then the requests that wait for
        // their images count in the queue.
        fits(engine, &entry.job)?;
        if engine.waiting() + waiting >= self.queue {
            return Err(Rejected::QueueFull.into());
        }
        let mut ready = Vec::with_capacity(pictures.len());
        for picture in &pictures {
            match &picture.held {
                Held::Ready { vectors, .. } => ready.push(vectors.clone()),
                Held::Encode(_) => {}
                Held::Counted | Held::File(_) | Held::Encoding(_) => {
                    return Err(Rejected::Invalid("an image that was not read".into()).into());
                }
            }
        }
        if ready.len() == pictures.len() {
            let images = place(&pictures, ready).map_err(Rejected::Invalid)?;
            return Ok(self.enter(engine, entry, images).map(Admitted::Live)?);
        }
        let gone = || Rejected::Invalid("this server reads no images".into());
        let encoder = self.encoder.as_ref().ok_or_else(gone)?;
        // An encoder that went down while this request decoded (it hangs, its load hangs, its card
        // died): the 503 now, not a wait. This thread is the one that marks it down, so no request
        // comes between.
        if let Some(vision) = &self.vision {
            vision.usable()?;
        }
        // This thread keeps only the ids; the encoder thread the only hold on the patches, which
        // go as soon as their vectors exist.
        let mut pictures = pictures;
        let items = pictures
            .iter_mut()
            .map(|picture| match &picture.held {
                Held::Ready { vectors, .. } => images::Item::Ready(vectors.clone()),
                Held::Encode(image) => {
                    let image = image.clone();
                    picture.held = Held::Encoding(image.id);
                    images::Item::Encode(image)
                }
                _ => images::Item::Gone,
            })
            .collect();
        let cancel = Arc::<AtomicBool>::default();
        let job = images::Job {
            ticket,
            images: items,
            cancel: cancel.clone(),
            back,
        };
        encoder.send(job).map_err(|_| gone())?;
        Ok(Admitted::Pending(Box::new(Pending {
            entry,
            pictures,
            cancel,
        })))
    }

    /// Puts a request into the queue of the engine.
    fn enter<R: Runner + Pipe>(
        &self,
        engine: &mut Engine<'_, Served<R>>,
        entry: Entry,
        images: Vec<PromptImage>,
    ) -> Result<Live, Rejected> {
        let Entry {
            ticket,
            job,
            mut flags,
            guide,
            asked,
            outbox,
            prompt,
            timing,
            since,
            holds,
        } = entry;
        check_images(&images, job.prompt.len()).map_err(Rejected::Invalid)?;
        flags.images = images;
        // Of clients only: the self-check asks the same for what it measures.
        let off = flags.no_drafts && timing.arrived.is_some();
        // The drafts are checked against the logits as they are, not against what a form or a
        // penalty leaves of them, so such an answer has none.
        flags.no_drafts |= guide.as_ref().is_some_and(|guide| !guide.keeps_drafts());
        let id = engine.submit_guided(job, flags, guide)?;
        if off {
            self.metrics.mtp_off.fetch_add(1, Relaxed);
        }
        for (asked, counter) in [
            (asked.form, &self.metrics.formed),
            (asked.extras, &self.metrics.extras),
        ] {
            counter.fetch_add(asked.into(), Relaxed);
        }
        let clock = Clock {
            arrived: timing.arrived,
            submitted: since,
        };
        engine.runner_mut().admit(id, clock);
        if timing.arrived.is_some() {
            self.metrics.stage(Stage::Parse, timing.parse);
            self.metrics.stage(Stage::Template, timing.template);
        }
        Ok(Live {
            ticket,
            id,
            outbox,
            prompt,
            since,
            _holds: holds,
        })
    }

    /// Passes an event on. Returns the error of a request that failed. What is wrong with a
    /// request shows before it is in the queue, so this is the fault of the model.
    fn report(&self, event: Event, live: &mut Vec<Live>) -> Option<String> {
        let (Event::Started { id, .. } | Event::Done { id, .. } | Event::Failed { id, .. }) = event;
        let i = live.iter().position(|l| l.id == id)?;
        match event {
            Event::Started { cached, .. } => {
                live[i].outbox.borrow_mut().start(cached);
                None
            }
            Event::Done { .. } => {
                let request = live.remove(i);
                self.close(&request, "finished", &self.metrics.finished);
                let mut out = request.outbox.borrow_mut();
                let last = out.last.take().expect("the answer ended");
                let _ = out.to.send(Ok(Output::Slice(last)));
                None
            }
            Event::Failed { error, .. } => {
                let request = live.remove(i);
                let error = error.to_string();
                eprintln!("request {:016x}: {error}", request.ticket);
                self.close(&request, "failed", &self.metrics.failed);
                let _ = request.outbox.borrow().to.send(Err(error.clone()));
                Some(error)
            }
        }
    }

    /// How many tokens of an answer go ahead from now on, in the engine and in `/metrics`.
    fn set_between_answer<R: Runner + Pipe>(
        &self,
        engine: &mut Engine<'_, Served<R>>,
        tokens: usize,
    ) {
        engine.set_between_answer_tokens(tokens);
        let gauge = &self.metrics.between_answer_tokens;
        gauge.store(tokens as u64, Relaxed);
    }

    /// A prompt between two chunks of another failed before its first token. After [`FAILURES`] of
    /// them in a row the server goes on as with `--read-order short`, until it is started again. Then
    /// no answer goes ahead of a chunk either, also none of those that are being drawn.
    fn failed_between<R: Runner + Pipe>(&self, engine: &mut Engine<'_, Served<R>>, why: &str) {
        if engine.runner_mut().failed_between() < FAILURES {
            return;
        }
        engine.set_read_order(ReadOrder::Short);
        self.metrics.may_between.store(false, Relaxed);
        self.set_between_answer(engine, 0);
        eprintln!(
            "no prompt is read between two chunks of another any more, as with --read-order short, \
             until the server is started again: {FAILURES} such prompts in a row failed before their \
             first token, the last one with: {why}"
        );
    }

    /// Counts and logs a request that has ended. Never any of its text.
    fn close(&self, request: &Live, how: &str, counter: &AtomicU64) {
        let out = request.outbox.borrow();
        counter.fetch_add(1, Relaxed);
        if out.started {
            let m = &self.metrics;
            m.prompt_tokens.fetch_add(request.prompt as u64, Relaxed);
            m.cached_tokens.fetch_add(out.cached as u64, Relaxed);
            m.generated_tokens.fetch_add(out.tokens as u64, Relaxed);
        }
        eprintln!(
            "request {:016x}: {how}, prompt {} cached {} tokens {} in {:.2} s",
            request.ticket,
            request.prompt,
            out.cached,
            out.tokens,
            request.since.elapsed().as_secs_f64()
        );
    }

    fn gauge<R: Runner + Pipe>(&self, engine: &Engine<'_, Served<R>>) {
        engine.runner().gauge();
        // With work, the next step runs at least one request. A script that asks in between
        // must not take the machine for idle.
        let running = engine
            .running()
            .max(usize::from(!engine.idle() && !self.stopped(engine)));
        // Those that wait for their images wait too.
        let all = engine.running() + engine.waiting() + self.pending.get();
        self.metrics.running.store(running as u64, Relaxed);
        self.metrics.waiting.store((all - running) as u64, Relaxed);
        let passes = engine.passes();
        self.metrics.ahead.store(passes.ahead, Relaxed);
        self.metrics.between.store(passes.between, Relaxed);
        let rounds = &self.metrics.between_answer_rounds;
        rounds.store(passes.further, Relaxed);
        let longest = u64::try_from(passes.longest.as_nanos()).unwrap_or(u64::MAX);
        self.metrics.held_up_nanos.store(longest, Relaxed);
        let pages = engine.runner().kv_pages();
        for (to, pages) in self.metrics.kv_pages.iter().zip(pages) {
            to.store(pages as u64, Relaxed);
        }
    }

    /// Whether no step can run a request: the engine holds the new ones and none runs.
    fn stopped<R: Runner>(&self, engine: &Engine<'_, R>) -> bool {
        self.held.get() && engine.running() == 0
    }

    fn look<R: Runner>(&self, engine: &Engine<'_, R>) {
        let prefixes = &self.metrics.prefixes;
        *prefixes.lock().unwrap_or_else(|e| e.into_inner()) = engine.runner().prefix_stats();
        let report = engine.runner().draft_report();
        // At most a second after a stall began: this runs after every step with an event and
        // every second of steps.
        let stall = self
            .stalls
            .borrow_mut()
            .line(report.as_ref(), Instant::now());
        if let Some(line) = stall {
            eprintln!("{line}");
        }
        let drafts = &self.metrics.drafts;
        *drafts.lock().unwrap_or_else(|e| e.into_inner()) = report;
    }
}

/// Takes a request that waits for its images out of their queue.
fn unpend(pending: &mut Vec<Pending>, ticket: u64) -> Option<Pending> {
    let at = pending.iter().position(|p| p.entry.ticket == ticket)?;
    Some(pending.remove(at))
}

/// What [`Engine::submit_with`] refuses before it looks at its queue, for a request that has to
/// wait beside it: so that it is refused now, and not after its images are encoded.
fn fits<R: Runner>(engine: &Engine<'_, R>, job: &Job<'_>) -> Result<(), Rejected> {
    if job.prompt.is_empty() || job.max_tokens == 0 {
        return Err(Rejected::Invalid(
            "the prompt and max_tokens must not be empty".into(),
        ));
    }
    if job.shared.is_some_and(|shared| shared > job.prompt.len()) {
        return Err(Rejected::Invalid("shared is longer than the prompt".into()));
    }
    job.sampling.check().map_err(|e| Rejected::Invalid(e.0))?;
    // As `Job::positions`: the last token of an answer is never fed back.
    let positions = job.prompt.len().saturating_add(job.max_tokens - 1);
    if engine.runner().room(positions) == Err(Refusal::Never) {
        return Err(Rejected::TooLong);
    }
    Ok(())
}

/// The images of a prompt with their vectors, which come in the same order.
fn place(pictures: &[Picture], vectors: Vec<Arc<[u16]>>) -> Result<Vec<PromptImage>, String> {
    if vectors.len() != pictures.len() {
        return Err(format!(
            "the image encoder gave {} vectors for {} images",
            vectors.len(),
            pictures.len()
        ));
    }
    let image = |(picture, vectors): (&Picture, Arc<[u16]>)| PromptImage {
        start: picture.start,
        rows: picture.rows,
        cols: picture.cols,
        id: picture.id().unwrap_or([0; 32]),
        vectors,
    };
    Ok(pictures.iter().zip(vectors).map(image).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scripted::{FakeFront, Scripted};
    use crate::served::tokenizer::tokenizer;
    use rllm_runtime::model::{FrontState, FrontTurn};

    fn options() -> Options {
        Options {
            tokenizer: tokenizer(),
            end: vec![],
            queue: 1,
            order: ReadOrder::Between,
            between_answer: crate::policy::BETWEEN_ANSWER,
            timeout: None,
            stall: TEND,
            accept: TEND,
            metrics: Arc::default(),
        }
    }

    #[test]
    fn a_warm_up_finishes_while_commands_keep_coming() {
        let (_handle, thread) = EngineHandle::spawn(options(), |worker| {
            let mut model = Scripted::new(&worker.tokenizer, "test", 2, 8192);
            let front = FakeFront::new(10);
            front.turns.lock().unwrap().push_back(FrontTurn::WarmUp);
            let turns = front.tends.clone();
            let warmed = front.warmed.clone();
            model.front = Some(front);
            let mut engine = Engine::new(Served::new(&mut model, worker.metrics.clone()), 1);
            let mut live = Vec::new();
            worker.tend(&mut engine, &mut live);
            assert!(worker.stopped(&engine));
            assert_eq!(engine.runner().front_state(), FrontState::Reviving);

            // Two chunks for the short prompt and three through the front. One is done.
            for ticket in 1..=4 {
                let overdue = Instant::now() - TEND;
                worker.tended_at.set(overdue);
                worker.chunk_ended_at.set(overdue);
                let command = worker.wait(&mut engine, &mut live, |interval| {
                    assert_eq!(interval, Duration::ZERO);
                    Ok(Command::Cancel(ticket))
                });
                assert!(matches!(command, Some(Command::Cancel(id)) if id == ticket));
            }
            assert_eq!(turns.load(Relaxed), 5);
            assert_eq!(*warmed.lock().unwrap(), [Ok(())]);
            assert_eq!(engine.runner().front_state(), FrontState::Live);
            assert!(!worker.stopped(&engine));
            Ok(())
        });
        thread.join().unwrap().unwrap();
    }

    #[test]
    fn an_idle_warm_up_polls_for_commands_between_chunks() {
        let (_handle, thread) = EngineHandle::spawn(options(), |worker| {
            let mut model = Scripted::new(&worker.tokenizer, "test", 2, 8192);
            let front = FakeFront::new(10);
            front.turns.lock().unwrap().extend([
                FrontTurn::WarmUp,
                FrontTurn::Hold,
                FrontTurn::WarmUp,
            ]);
            let turns = front.tends.clone();
            let warmed = front.warmed.clone();
            model.front = Some(front);
            let mut engine = Engine::new(Served::new(&mut model, worker.metrics.clone()), 1);
            let mut live = Vec::new();
            worker.tend(&mut engine, &mut live);
            // Even if the last chunk took a whole TEND, take the command first.
            worker.tended_at.set(Instant::now() - TEND);
            let command = worker.wait(&mut engine, &mut live, |_| Ok(Command::Cancel(7)));
            assert!(matches!(command, Some(Command::Cancel(7))));
            assert_eq!(turns.load(Relaxed), 1);

            // Record the waits the worker asks for, without sleeping for any of them.
            let mut waits = Vec::new();
            let command = worker.wait(&mut engine, &mut live, |interval| {
                waits.push(interval);
                if turns.load(Relaxed) == 7 {
                    return Ok(Command::Shutdown);
                }
                Err(mpsc::RecvTimeoutError::Timeout)
            });
            assert!(matches!(command, Some(Command::Shutdown)));
            let poll = Duration::ZERO;
            assert_eq!(waits, [poll, poll, poll, poll, TEND, TEND, poll]);
            assert!(engine.runner().kv_pages()[1] > 0);
            engine.runner_mut().shutdown();
            assert_eq!(engine.runner().kv_pages()[..2], [0, 0]);
            assert_eq!(
                *warmed.lock().unwrap(),
                [Ok(()), Err("the server is shutting down".into())]
            );
            Ok(())
        });
        thread.join().unwrap().unwrap();
    }
}
