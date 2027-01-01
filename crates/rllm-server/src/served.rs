//! The model as the engine thread serves it: times the stages of every request in the engine,
//! shows in `/metrics` what the runtime counts of the front, and warms up a front that came back.
use crate::{
    front::{Pipe, WarmUp},
    metrics::{Metrics, Stage},
};
use rllm_pool::Refusal;
use rllm_runtime::{
    Result,
    engine::{Next, Opened, Prompt, RequestFlags, Round, Runner},
    model::{DraftReport, FrontCounters, FrontState, FrontTurn, PassedBy, PrefixStats, Progress},
    steer::Steer,
};
#[cfg(feature = "testing")]
use rllm_runtime::{engine::RequestPoke, model::Poke};
use rllm_text::sampler::{Random, Sampling};
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
    time::Instant,
};
#[cfg(feature = "testing")]
use std::{sync::mpsc, time::Duration};

/// When a request came, as the engine thread learns it.
#[derive(Debug, Clone, Copy)]
pub struct Clock {
    /// When the server had the head of its HTTP request. None for one from elsewhere.
    pub arrived: Option<Instant>,
    /// When it reached the engine thread.
    pub submitted: Instant,
}

pub struct Session<S> {
    inner: S,
    /// The request, as the engine numbers it.
    id: u64,
    /// When it opened.
    opened: Instant,
}

pub struct Served<R: Runner> {
    inner: R,
    metrics: Arc<Metrics>,
    clocks: HashMap<u64, Clock>,
    /// Requests that opened, or tried to, between two chunks of another prompt and have no first
    /// token yet.
    between: HashSet<u64>,
    /// How many of such prompts failed since the last one that got its first token.
    failed_between: usize,
    /// What the warm-ups of the server counted, which no client sent: that of start-up, as the
    /// front had counted it when the server took over, and that of every front that came back.
    base: FrontCounters,
    warming: Option<(WarmUp<R::Session>, Instant)>,
    /// Requests and tokens cancelled before the runtime saw their prompts.
    queued_cancels: [u64; 2],
    /// The faults of `x-rllm-poke`.
    #[cfg(feature = "testing")]
    pokes: Pokes,
}

/// What the faults of `x-rllm-poke` still have to do.
#[cfg(feature = "testing")]
#[derive(Default)]
struct Pokes {
    /// Requests whose fault the front holds until their prompt is read, or they end: one that
    /// did not go through the front must not leave it to the next prompt.
    armed: HashSet<u64>,
    /// Requests to cancel once so many of their chunks went through the front.
    after_chunks: HashMap<u64, usize>,
    /// Only one prompt can be on its way through the front.
    seed: Option<SeedCancel>,
    /// Requests to cancel at a time.
    at: HashMap<u64, Instant>,
    /// Requests to cancel now.
    due: Vec<u64>,
    /// The warm-up of the next front that comes back fails.
    warm_up_fails: bool,
}

#[cfg(feature = "testing")]
struct SeedCancel {
    id: u64,
    started: mpsc::Receiver<()>,
    /// Set on the first turn after the restore. A prompt without a seed may never signal.
    until: Option<Instant>,
}

/// Allow several busy engine steps before giving up on a reader that never starts.
#[cfg(feature = "testing")]
const SEED_START: Duration = Duration::from_secs(2);

/// How slow the seed of the band is for `cancel:seed`.
#[cfg(feature = "testing")]
pub const SEED_SLOW: Duration = Duration::from_secs(4);

/// The ID of a session that the engine did not open through [`Runner::open_request`].
const NO_ID: u64 = u64::MAX;

impl<R: Runner + Pipe> Served<R> {
    pub fn new(inner: R, metrics: Arc<Metrics>) -> Self {
        let base = inner.front_totals().unwrap_or_default();
        Self {
            inner,
            metrics,
            clocks: HashMap::new(),
            between: HashSet::new(),
            failed_between: 0,
            base,
            warming: None,
            queued_cancels: [0; 2],
            #[cfg(feature = "testing")]
            pokes: Pokes::default(),
        }
    }

    /// The request `id` is in the queue of the engine.
    pub fn admit(&mut self, id: u64, clock: Clock) {
        self.clocks.insert(id, clock);
    }

    /// A request left the queue without opening. Count its queue time and its
    /// reason together, only on a server tending a front.
    pub fn cancelled_in_queue(&mut self, id: u64, tokens: usize) {
        if self.tended()
            && let Some(clock) = self.clocks.get(&id)
        {
            self.metrics.stage(Stage::Queue, clock.submitted.elapsed());
            self.queued_cancels[0] += 1;
            self.queued_cancels[1] += tokens as u64;
        }
    }

    /// Forgets every request but those of `live`.
    pub fn retain(&mut self, live: impl Fn(u64) -> bool) {
        self.clocks.retain(|&id, _| live(id));
        self.between.retain(|&id| live(id));
    }

    /// Whether the request `id` went between two chunks of another prompt and has no first token
    /// yet. True until [`Self::retain`] also for one that ended, so whoever reports its end can ask.
    pub fn unread_between(&self, id: u64) -> bool {
        self.between.contains(&id)
    }

    /// One of [`Self::unread_between`] failed. Returns how many did in a row, with none between them
    /// that got its first token.
    pub fn failed_between(&mut self) -> usize {
        self.failed_between += 1;
        self.failed_between
    }

    /// Whether the model ever had a front: then the engine thread tends it, also while it has
    /// nothing else to do. Without, it has no such work.
    pub fn tended(&self) -> bool {
        self.inner.front_state().is_some()
    }

    pub(crate) fn warming(&self) -> bool {
        self.warming.is_some()
    }

    /// What the front is doing: what start-up decided for good, else what the model says, else
    /// `off`.
    pub fn front_state(&self) -> FrontState {
        let start = self.metrics.front.start();
        start
            .or_else(|| self.inner.front_state())
            .unwrap_or(FrontState::Off)
    }

    /// The numbers of the front, as the runtime counts them, and its state, in the one cell that
    /// `/metrics` and `/health` read.
    pub fn gauge(&self) {
        let mut now = self.inner.front_totals().unwrap_or_default();
        let cancelled = PassedBy::Cancelled as usize;
        now.passed_by[cancelled] += self.queued_cancels[0];
        now.passed_by_tokens[cancelled] += self.queued_cancels[1];
        self.metrics
            .front
            .publish(self.front_state(), &now, &self.base);
    }

    /// One turn of the front. Keep new prompts out until the last warm-up chunk.
    pub fn tend(&mut self, now: Instant) -> bool {
        let turn = self.inner.tend_front(now);
        if self.warming.is_none() {
            match turn {
                FrontTurn::Idle => return false,
                FrontTurn::Hold => return true,
                FrontTurn::WarmUp => self.warming = Some((WarmUp::new(), now)),
            }
        }
        self.warm_step(false)
    }

    pub fn shutdown(&mut self) {
        if self.warming.is_some() {
            self.warm_step(true);
        }
    }

    fn warm_step(&mut self, stopping: bool) -> bool {
        let (warm, started) = self.warming.as_mut().expect("warming");
        let before = self.inner.front_totals().unwrap_or_default();
        let failure = stopping.then(|| "the server is shutting down".to_string());
        #[cfg(feature = "testing")]
        let failure = match std::mem::take(&mut self.pokes.warm_up_fails) {
            true => Some(format!(
                "{}: revive-warm-up-fails",
                crate::request::POKE_HEADER
            )),
            false => failure,
        };
        let step = match failure {
            Some(why) => Err(why),
            None => warm.step(&mut self.inner),
        };
        let more = matches!(step, Ok(false));
        if !more {
            warm.close(&mut self.inner);
            match &step {
                Ok(_) => eprintln!(
                    "front: the band that came back warmed up in {:.2} s",
                    started.elapsed().as_secs_f64()
                ),
                Err(why) => eprintln!("front: the band that came back did not warm up: {why}"),
            }
            self.inner.front_warmed(Instant::now(), step.map(|_| ()));
            self.warming = None;
        }
        // No client can read a prompt during this turn. Subtract the chunk
        // before anyone sees the counters, including what close counted.
        let after = self.inner.front_totals().unwrap_or_default();
        self.base.add_warm_up(&before, &after);
        self.inner.set_front_wait_longest(before.wait_longest);
        more
    }

    /// The requests that a fault of `x-rllm-poke` cancels now.
    #[cfg(feature = "testing")]
    pub fn cancels(&mut self, now: Instant) -> Vec<u64> {
        let pokes = &mut self.pokes;
        if let Some(seed) = &mut pokes.seed {
            seed.until.get_or_insert(now + SEED_START);
            if seed.started.try_recv().is_ok() {
                pokes.due.push(seed.id);
                pokes.seed = None;
            }
        }
        let at: Vec<u64> = pokes
            .at
            .iter()
            .filter(|&(_, &at)| now >= at)
            .map(|(&id, _)| id)
            .collect();
        for id in &at {
            pokes.at.remove(id);
        }
        let mut due = std::mem::take(&mut pokes.due);
        due.extend(at);
        due
    }

    /// What `poke` asks of the request `id`, which opens now. `between` two chunks of another prompt
    /// it keeps off the front, so a fault of the front would hit the other: it is left out.
    #[cfg(feature = "testing")]
    fn poked(&mut self, id: u64, poke: &RequestPoke, between: bool) {
        use RequestPoke::{CancelSeed, Hang, Kill};
        if between && matches!(poke, Kill(_) | Hang(_) | CancelSeed) {
            eprintln!(
                "{}: {poke:?} is left out: the prompt is read between two chunks of another, off \
                 the front",
                crate::request::POKE_HEADER
            );
            return;
        }
        let fault = match poke {
            RequestPoke::Kill(chunk) => Some(Poke::FailAt(*chunk)),
            RequestPoke::Hang(time) => {
                // The reader answers nothing until this sender goes.
                let (sender, receiver) = std::sync::mpsc::channel::<()>();
                let time = *time;
                let held = std::thread::Builder::new()
                    .name("rllm-poke-hang".into())
                    .spawn(move || {
                        std::thread::sleep(time);
                        drop(sender);
                    });
                if let Err(e) = held {
                    eprintln!("{}: hang: {e}", crate::request::POKE_HEADER);
                }
                Some(Poke::NeverAnswer(receiver))
            }
            RequestPoke::Cancel(chunks) => {
                self.pokes.after_chunks.insert(id, *chunks);
                None
            }
            RequestPoke::CancelSeed => {
                if self.inner.front_timeout() <= SEED_SLOW {
                    let (started, heard) = mpsc::channel();
                    self.pokes.seed = Some(SeedCancel {
                        id,
                        started: heard,
                        until: None,
                    });
                    Some(Poke::CancelSeed(SEED_SLOW, started))
                } else {
                    // Long-deadline control: wait in read until the seed finishes.
                    self.pokes.at.insert(id, Instant::now() + SEED_SLOW / 2);
                    Some(Poke::SlowSeed(SEED_SLOW))
                }
            }
            RequestPoke::ReviveLoadFails => {
                self.inner.fail_next_front_load();
                None
            }
            RequestPoke::ReviveWarmUpFails => {
                self.pokes.warm_up_fails = true;
                None
            }
            // The runtime sets it on the session that opens.
            RequestPoke::Drafts(_) => None,
        };
        if let Some(fault) = fault {
            self.inner.poke(Some(fault));
            self.pokes.armed.insert(id);
        }
    }

    /// The fault of the request `id` is spent or no longer wanted.
    #[cfg(feature = "testing")]
    fn disarm(&mut self, id: u64) {
        self.pokes.seed.take_if(|seed| seed.id == id);
        if self.pokes.armed.remove(&id) {
            self.inner.poke(None);
        }
    }

    /// The prompt of `s` is read and its first token drawn.
    fn read_all(&mut self, s: &Session<R::Session>) {
        let m = &self.metrics;
        m.stage(Stage::Read, s.opened.elapsed());
        if let Some(arrived) = self.clocks.get(&s.id).and_then(|c| c.arrived) {
            m.stage(Stage::FirstToken, arrived.elapsed());
        }
    }
}

/// Every method of the trait is here. One that is left out has the default of the trait, which
/// compiles and says that the model cannot do it.
impl<R: Runner + Pipe> Runner for Served<R> {
    type Session = Session<R::Session>;

    fn room(&self, tokens: usize) -> std::result::Result<(), Refusal> {
        self.inner.room(tokens)
    }
    fn fit(&self, tokens: &[usize]) -> usize {
        self.inner.fit(tokens)
    }
    fn known(&mut self, prompt: &[u32], flags: &RequestFlags) -> usize {
        self.inner.known(prompt, flags)
    }
    fn pass(&mut self, next: Prompt<'_>, passed: &[Prompt<'_>]) -> bool {
        self.inner.pass(next, passed)
    }
    fn between(&self) -> bool {
        self.inner.between()
    }

    fn open(
        &mut self,
        prompt: &[u32],
        shared: Option<usize>,
        tokens: usize,
    ) -> Result<Opened<Self::Session>> {
        self.open_request(NO_ID, &RequestFlags::default(), prompt, shared, tokens)
    }

    fn open_request(
        &mut self,
        id: u64,
        flags: &RequestFlags,
        prompt: &[u32],
        shared: Option<usize>,
        tokens: usize,
    ) -> Result<Opened<Self::Session>> {
        let started = Instant::now();
        if let Some(clock) = self.clocks.get(&id) {
            self.metrics
                .stage(Stage::Queue, started - clock.submitted.min(started));
        }
        if flags.between {
            self.between.insert(id);
        }
        #[cfg(feature = "testing")]
        if let Some(poke) = &flags.poke {
            self.poked(id, poke, flags.between);
        }
        let opened = self.inner.open_request(id, flags, prompt, shared, tokens);
        #[cfg(feature = "testing")]
        if opened.is_err() {
            self.disarm(id);
            self.pokes.after_chunks.remove(&id);
            self.pokes.at.remove(&id);
        }
        let opened = opened?;
        self.metrics.stage(Stage::Open, started.elapsed());
        let session = Session {
            inner: opened.session,
            id,
            opened: Instant::now(),
        };
        Ok(Opened {
            session,
            cached: opened.cached,
        })
    }

    fn read(
        &mut self,
        s: &mut Self::Session,
        rest: &[u32],
        sampling: &Sampling,
        random: &mut Random,
    ) -> Result<Progress> {
        // The first read sends Open and restores the main card. Give the engine another
        // turn if the reader has yet to start the seed: the next read can wait a deadline.
        #[cfg(feature = "testing")]
        if let Some(seed) = &self.pokes.seed
            && seed.id == s.id
            && let Some(until) = seed.until
        {
            // The reader may have started while the engine drew for another session.
            let now = Instant::now();
            if seed.started.try_recv().is_ok() {
                self.pokes.due.push(s.id);
                self.pokes.seed = None;
            } else if now >= until {
                return Err(rllm_runtime::RuntimeError::Invalid(format!(
                    "cancel:seed: the band did not start to seed within {SEED_START:?}"
                )));
            }
            return Ok(Progress::Read(0));
        }
        let read = self.inner.read(&mut s.inner, rest, sampling, random);
        #[cfg(feature = "testing")]
        {
            if let Some(&chunks) = self.pokes.after_chunks.get(&s.id)
                && self.inner.piped(&s.inner) >= chunks
            {
                self.pokes.after_chunks.remove(&s.id);
                self.pokes.due.push(s.id);
            }
            if !matches!(read, Ok(Progress::Read(_))) {
                self.disarm(s.id);
            }
        }
        if let Ok(Progress::Drawn(_)) = &read {
            // From here on it fails as any other request does.
            if self.between.remove(&s.id) {
                self.failed_between = 0;
            }
            self.read_all(s);
        }
        read
    }

    fn next(
        &mut self,
        batch: &mut [Next<'_, Self::Session>],
        round: Round,
    ) -> Vec<Result<Vec<u32>>> {
        let mut inner: Vec<Next<'_, R::Session>> = batch
            .iter_mut()
            .map(|n| Next {
                session: &mut n.session.inner,
                token: n.token,
                most: n.most,
                end: n.end,
                text: &mut *n.text,
                sampling: n.sampling,
                random: &mut *n.random,
            })
            .collect();
        self.inner.next(&mut inner, round)
    }

    fn steer(&mut self, session: &mut Self::Session, steer: Steer) -> Result<()> {
        self.inner.steer(&mut session.inner, steer)
    }

    fn close(&mut self, id: u64, session: Self::Session) {
        self.inner.close(id, session.inner);
        #[cfg(feature = "testing")]
        {
            self.disarm(session.id);
            self.pokes.after_chunks.remove(&session.id);
            self.pokes.at.remove(&session.id);
        }
    }

    fn rest(&mut self) {
        self.inner.rest();
    }

    fn kv_pages(&self) -> [usize; 4] {
        self.inner.kv_pages()
    }

    fn prefix_stats(&self) -> Option<PrefixStats> {
        self.inner.prefix_stats()
    }

    fn draft_report(&self) -> Option<DraftReport> {
        self.inner.draft_report()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rllm_runtime::model::PassedBy;
    use std::time::Duration;

    /// A warm-up adds what it read to `base`, and nothing of the numbers that no warm-up is taken
    /// off.
    #[test]
    fn a_warm_up_adds_its_counters_to_the_base_and_nothing_else() {
        let short = PassedBy::Short as usize;
        let mut base = FrontCounters {
            prompts: 1,
            tokens: 6146,
            ..FrontCounters::default()
        };
        base.passed_by[short] = 1;
        let mut before = FrontCounters {
            prompts: 10,
            tokens: 50_000,
            waits: 30,
            wait: Duration::from_millis(300),
            wait_longest: Duration::from_millis(40),
            deaths: 1,
            ..FrontCounters::default()
        };
        before.passed_by[short] = 4;
        let mut after = FrontCounters {
            prompts: 11,
            tokens: 56_146,
            waits: 33,
            waits_first: 1,
            wait: Duration::from_millis(900),
            wait_first: Duration::from_millis(500),
            wait_longest: Duration::from_millis(500),
            deaths: 1,
            revives: 1,
            band_kv_pages: 9,
            up: true,
            ..FrontCounters::default()
        };
        after.passed_by[short] = 5;
        after.passed_by_tokens[short] = 2049;
        base.add_warm_up(&before, &after);
        let mut want = FrontCounters {
            prompts: 2,
            tokens: 12_292,
            waits: 3,
            waits_first: 1,
            wait: Duration::from_millis(600),
            wait_first: Duration::from_millis(500),
            ..FrontCounters::default()
        };
        want.passed_by[short] = 2;
        want.passed_by_tokens[short] = 2049;
        assert_eq!(base, want);
    }

    /// What the model can do between two chunks of a prompt reaches the engine through this wrapper.
    #[test]
    fn whether_a_prompt_may_go_between_is_what_the_model_says() {
        use crate::scripted::{FakeFront, Scripted};
        let read = |served: &mut Served<&mut Scripted>, s: &mut Session<_>, rest: &[u32]| {
            served
                .read(s, rest, &Sampling::default(), &mut Random::new(0))
                .unwrap()
        };
        let mut model = Scripted::new(&tokenizer::tokenizer(), "test", 3, 100_000);
        model.front = Some(FakeFront::new(10));
        let mut served = Served::new(&mut model, Arc::default());
        assert!(served.between());
        let prompt = vec![65; 5000];
        let open = |served: &mut Served<&mut Scripted>| {
            let mut s = served.open(&prompt, None, prompt.len()).unwrap().session;
            assert_eq!(read(served, &mut s, &prompt), Progress::Read(2048));
            s
        };
        let first = open(&mut served);
        assert!(served.between(), "beside one that is read");
        let second = open(&mut served);
        assert!(!served.between(), "two are on their way");
        served.close(1, second);
        assert!(served.between());
        served.close(0, first);
        served.inner.front.as_mut().unwrap().warming = true;
        assert!(!served.between(), "the front warms up");
    }
}

#[cfg(test)]
#[path = "../tests/common/tokenizer.rs"]
pub(crate) mod tokenizer;

#[cfg(all(test, feature = "testing"))]
mod seed_cancel {
    use super::*;
    use crate::scripted::{FakeFront, Scripted};
    use rllm_runtime::{
        RuntimeError,
        engine::{Engine, Event, Job},
    };

    fn pending(model: &mut Scripted) -> (Engine<'_, Served<&mut Scripted>>, u64, mpsc::Sender<()>) {
        model.front = Some(FakeFront::new(10));
        model.chunk = 1;
        model.cached = 1;
        let mut engine = Engine::new(Served::new(model, Arc::default()), 1);
        let job = Job {
            prompt: vec![65; 4],
            shared: None,
            max_tokens: 1,
            end: Vec::new(),
            sampling: Sampling::default(),
            seed: 0,
            on_token: Box::new(|_| panic!("the prompt should not finish")),
        };
        let flags = RequestFlags {
            poke: Some(RequestPoke::CancelSeed),
            ..RequestFlags::default()
        };
        let id = engine.submit_with(job, flags).unwrap();
        assert!(matches!(
            engine.step()[..],
            [Event::Started { cached: 1, .. }]
        ));
        // The fake front records the poke but has no reader. Signal in its place.
        let (send, heard) = mpsc::channel();
        engine.runner_mut().pokes.seed.as_mut().unwrap().started = heard;
        (engine, id, send)
    }

    #[test]
    fn a_seed_that_started_is_cancelled_even_after_a_long_step() {
        let mut model = Scripted::new(&tokenizer::tokenizer(), "test", 1, 4);
        let (mut engine, id, send) = pending(&mut model);
        assert!(engine.runner_mut().cancels(Instant::now()).is_empty());
        send.send(()).unwrap();
        // The engine is still generating for another session.
        std::thread::sleep(Duration::from_millis(2100));
        let events = engine.step();
        assert!(events.is_empty(), "{events:?}");
        assert_eq!(engine.runner_mut().cancels(Instant::now()), [id]);
        assert!(engine.cancel(id));
        assert!(engine.idle());
        assert!(engine.runner_mut().cancels(Instant::now()).is_empty());
    }

    /// A prompt between two chunks of another keeps off the front, which may be at work for the
    /// other: a fault that it asks for must not hit that one.
    #[test]
    fn a_fault_of_a_prompt_between_is_not_set_for_the_other() {
        let mut model = Scripted::new(&tokenizer::tokenizer(), "test", 2, 100_000);
        let front = FakeFront::new(10);
        let pokes = front.pokes.clone();
        model.front = Some(front);
        let mut served = Served::new(&mut model, Arc::default());
        for poke in [
            RequestPoke::Kill(1),
            RequestPoke::Hang(Duration::ZERO),
            RequestPoke::CancelSeed,
        ] {
            for between in [true, false] {
                let flags = RequestFlags {
                    between,
                    poke: Some(poke.clone()),
                    ..RequestFlags::default()
                };
                let opened = served.open_request(7, &flags, &[65; 9], None, 9).unwrap();
                let set = pokes.lock().unwrap().iter().flatten().count();
                assert_eq!(set, usize::from(!between), "{poke:?}");
                served.close(7, opened.session);
                pokes.lock().unwrap().clear();
            }
        }
    }

    #[test]
    fn a_seed_that_never_starts_fails_after_two_seconds() {
        let mut model = Scripted::new(&tokenizer::tokenizer(), "test", 1, 4);
        let (mut engine, id, _send) = pending(&mut model);
        let start = Instant::now();
        assert!(engine.runner_mut().cancels(start).is_empty());
        assert_eq!(
            engine.runner().pokes.seed.as_ref().unwrap().until,
            Some(start + Duration::from_secs(2))
        );
        assert!(engine.step().is_empty());
        std::thread::sleep(Duration::from_secs(2));
        let events = engine.step();
        assert!(
            matches!(
                &events[..],
                [Event::Failed { id: failed, error: RuntimeError::Invalid(why) }]
                    if *failed == id && why.contains("cancel:seed")
            ),
            "{events:?}"
        );
        assert!(engine.idle());
        assert!(engine.runner_mut().cancels(Instant::now()).is_empty());
    }
}
