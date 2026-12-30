//! Several requests over one model: a bounded queue, admission, and cancelling.
//!
//! Requests wait in the order they came. While the model has no room for the first of them, nobody
//! starts: a later, shorter request never takes room that an earlier one waits for. Each
//! [`Engine::step`] draws the next slice of every request that is past its prompt, all in one step
//! of the model, then reads one chunk of the prompt of the newest request. So a long prompt holds
//! the others up by one chunk per slice, and only one prompt is being read at a time.
//!
//! A request starts when its reading does, and only then has a slot and KV. Of those at the front of
//! the queue that have room all together, a short prompt may be read ahead of longer ones, which
//! are held up so by a bounded time ([`order`]).
//!
//! A slice is one token, or more when the model drafts: then it never goes past what `max_tokens`
//! leaves, nor on after a token that ends the answer, and its tokens are those that one token at a
//! time would give.
use crate::{
    Result, RuntimeError,
    governor::Text,
    model::{DraftReport, Governed, Model, PrefixStats, Progress, Session},
    prompt_image::check_images,
    steer::{Guide, Steer, WORK},
    step::MAX_ROWS,
};
use rllm_pool::Refusal;
use rllm_text::{
    sampler::{Random, Sampling},
    stream::Finish,
};
use std::{
    collections::VecDeque,
    time::{Duration, Instant},
};

mod order;
pub use order::{Passes, ReadOrder};

/// What one request asks of how it is read, from the headers of the server. The default is a
/// request without any of them: it opens as before them.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RequestFlags {
    /// `x-rllm-front: off`: the prompt reads on the main card alone, beside a second card that
    /// would read the first layers ahead of it.
    pub one_card: bool,
    /// `x-rllm-prefix: off`: the request restores nothing from the kept prefixes and keeps
    /// nothing there.
    pub no_prefix: bool,
    /// `x-rllm-mtp: off`: the answer is drawn one token a step, without drafts.
    pub no_drafts: bool,
    /// The images of the prompt with their vectors, in the order of their tokens.
    pub images: Vec<crate::prompt_image::PromptImage>,
    /// `x-rllm-poke`: a fault of the front for this request, for tests.
    #[cfg(any(test, feature = "testing"))]
    pub poke: Option<RequestPoke>,
}

/// The faults that `x-rllm-poke` asks for. Plain data: the server turns each into what the runtime
/// needs when the request opens.
#[cfg(any(test, feature = "testing"))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RequestPoke {
    /// `kill:<n>`: the band dies at chunk `n` of this prompt.
    Kill(usize),
    /// `hang:<ms>`: the band answers nothing for so long, then its reader stops.
    Hang(Duration),
    /// `cancel:<n>`: the server cancels the request once `n` chunks went through the front.
    Cancel(usize),
    /// `cancel:seed`: the seed of the band is slow, and the server cancels the request meanwhile.
    CancelSeed,
    /// `revive-load-fails`: the next band that comes back for a dead front fails to load.
    ReviveLoadFails,
    /// `revive-warm-up-fails`: the warm-up of the next front that comes back fails.
    ReviveWarmUpFails,
    /// `mtp:<stage>`: the MTP layer fails this request at that stage, and its answer goes on
    /// without drafts.
    Drafts(crate::model::DraftStage),
}

/// One session that draws its next slice of tokens.
pub struct Next<'s, S> {
    pub session: &'s mut S,
    /// The last token drawn, not read yet.
    pub token: u32,
    /// The answer takes no more tokens than these, at least one.
    pub most: usize,
    /// Tokens that end the answer, and the [`cut`](Guide::cut) of its guide. A slice never goes on
    /// after one.
    pub end: &'s [u32],
    /// What the drafts of the request showed so far, for the governor of the model.
    pub text: &'s mut Text,
    pub sampling: &'s Sampling,
    pub random: &'s mut Random,
}

/// A new session and how much of its prompt the model already knows.
pub struct Opened<S> {
    pub session: S,
    /// Tokens at the start of the prompt that need no computing. Only for the report: they still
    /// go through [`Runner::read`], which may take them in larger pieces.
    pub cached: usize,
}

/// A prompt that waits, and what it asked of how it is read.
pub type Prompt<'a> = (&'a [u32], &'a RequestFlags);

/// What the engine needs from a model.
pub trait Runner {
    type Session;
    /// Whether a session of up to `tokens` tokens could open now.
    fn room(&self, tokens: usize) -> std::result::Result<(), Refusal>;
    /// How many sessions of up to so many tokens, from the first on, could be open together beside
    /// those that are open now. The engine reads only among these in another order than they came,
    /// so with this default, which knows of the first alone, in none.
    fn fit(&self, tokens: &[usize]) -> usize {
        usize::from(tokens.first().is_some_and(|&n| self.room(n).is_ok()))
    }
    /// The tokens at the start of `prompt` that would need no computing if it opened now with
    /// `flags`. A guess is enough: only the order of reading goes by it.
    fn known(&mut self, prompt: &[u32], flags: &RequestFlags) -> usize {
        let _ = (prompt, flags);
        0
    }
    /// Asked before `next` opens ahead of the prompts `passed`, which came before it: whether it can
    /// be read without costing one of them what [`Runner::known`] says of it. If not, it does not go
    /// ahead. If so, what is kept for them has to stay meanwhile.
    fn pass(&mut self, next: Prompt<'_>, passed: &[Prompt<'_>]) -> bool {
        let _ = (next, passed);
        true
    }
    /// Opens a session of up to `tokens` tokens. `prompt` is the whole prompt and `shared` is
    /// [`Job::shared`], both only to look for a known prefix. Must not take long.
    fn open(
        &mut self,
        prompt: &[u32],
        shared: Option<usize>,
        tokens: usize,
    ) -> Result<Opened<Self::Session>>;
    /// Reads a piece of the prompt, of which `rest` is not read yet. Draws the first token
    /// after the last piece.
    fn read(
        &mut self,
        session: &mut Self::Session,
        rest: &[u32],
        sampling: &Sampling,
        random: &mut Random,
    ) -> Result<Progress>;
    /// Draws the next slice of up to [`MAX_ROWS`] sessions, in the same order. A slice has at
    /// least one token and fits into the room its session opened with. `beside` is how long the
    /// rest of the last step took, the chunk of a prompt that it read: a model that drafts weighs
    /// its rounds against it.
    fn next(
        &mut self,
        batch: &mut [Next<'_, Self::Session>],
        beside: Duration,
    ) -> Vec<Result<Vec<u32>>>;
    /// As [`Runner::open`], for the request that [`Engine::submit_with`] numbered `id`, with what
    /// it asked for in `flags`. A runner without a second card or kept prefixes ignores them, as
    /// this default does. Images are another matter: they are part of the prompt, which reads
    /// as other text without them. This default refuses them, and so must a runner that does not
    /// read them.
    fn open_request(
        &mut self,
        id: u64,
        flags: &RequestFlags,
        prompt: &[u32],
        shared: Option<usize>,
        tokens: usize,
    ) -> Result<Opened<Self::Session>> {
        let _ = id;
        if !flags.images.is_empty() {
            return Err(RuntimeError::Invalid("this engine reads no images".into()));
        }
        self.open(prompt, shared, tokens)
    }
    /// What every draw of `session` from now on has to heed, until the next call. Only asked of the
    /// sessions of requests with a [`Guide`]. A runner that cannot heed it must refuse it, as this
    /// default does: an answer that only looks as if it had been heeded is worse than none.
    fn steer(&mut self, session: &mut Self::Session, steer: Steer) -> Result<()> {
        let _ = session;
        match steer.is_none() {
            true => Ok(()),
            false => Err(RuntimeError::Invalid(
                "this engine cannot limit what is drawn".into(),
            )),
        }
    }
    /// Called once for every session that opened, however it ended.
    fn close(&mut self, _id: u64, session: Self::Session) {
        drop(session);
    }
    /// Called when there is nothing left to do, before the wait for the next request.
    fn rest(&mut self) {}
    /// As [`Model::kv_pages`]. Asked after every step.
    fn kv_pages(&self) -> [usize; 4] {
        [0; 4]
    }
    /// As [`Model::prefix_stats`].
    fn prefix_stats(&self) -> Option<PrefixStats> {
        None
    }
    /// As [`Model::draft_report`].
    fn draft_report(&self) -> Option<DraftReport> {
        None
    }
}

impl Runner for &mut Model<'_> {
    type Session = Session;
    fn room(&self, tokens: usize) -> std::result::Result<(), Refusal> {
        Model::room(self, tokens)
    }
    fn fit(&self, tokens: &[usize]) -> usize {
        Model::fit(self, tokens)
    }
    fn known(&mut self, prompt: &[u32], flags: &RequestFlags) -> usize {
        match flags.no_prefix {
            true => 0,
            false => Model::known(self, prompt, !flags.no_drafts, &flags.images),
        }
    }
    fn pass(&mut self, next: Prompt<'_>, passed: &[Prompt<'_>]) -> bool {
        fn asked<'a>(&(prompt, flags): &Prompt<'a>) -> crate::prefix::Asked<'a> {
            (prompt, !flags.no_drafts, &flags.images)
        }
        // One that asked for no kept prefix finds none, and one that keeps nothing takes nothing.
        let theirs = passed.iter().filter(|p| !p.1.no_prefix);
        let theirs: Vec<_> = theirs.map(asked).collect();
        next.1.no_prefix || Model::hold(self, asked(&next), &theirs)
    }
    fn open(
        &mut self,
        prompt: &[u32],
        shared: Option<usize>,
        tokens: usize,
    ) -> Result<Opened<Session>> {
        Model::open_prompt(self, prompt, shared, tokens)
    }
    /// `one_card` keeps the prompt off an attached front, and the front counts it as passed by for
    /// `off`. `no_prefix` opens a session without a plan of the kept prefixes, as the warm-up of
    /// the server does: it restores nothing, saves nothing, and the kept prefixes do not count it.
    /// `no_drafts` opens it without the MTP layer behind it, if one is attached. The fault of a
    /// test is the server's to set before this, but for one of the MTP layer, which needs the
    /// session.
    ///
    /// `images` read in place of their tokens. A prompt with images goes through the front as one
    /// of text does, the order of each chunk carrying its part of them, and its kept prefixes hold
    /// the images too.
    fn open_request(
        &mut self,
        _id: u64,
        flags: &RequestFlags,
        prompt: &[u32],
        shared: Option<usize>,
        tokens: usize,
    ) -> Result<Opened<Session>> {
        let images = flags.images.clone();
        let drafts = !flags.no_drafts;
        let mut opened = if flags.no_prefix {
            check_images(&images, prompt.len()).map_err(RuntimeError::Invalid)?;
            let mut session = Model::client_session_for(self, tokens, drafts)?;
            session.set_images(images)?;
            Opened { session, cached: 0 }
        } else {
            Model::open_prompt_images(self, prompt, shared, tokens, drafts, images)?
        };
        if flags.one_card {
            opened.session.set_pipe(false);
        }
        #[cfg(any(test, feature = "testing"))]
        if let Some(RequestPoke::Drafts(at)) = flags.poke {
            Model::poke_drafts(self, at, &opened.session);
        }
        Ok(opened)
    }
    fn read(
        &mut self,
        session: &mut Session,
        rest: &[u32],
        sampling: &Sampling,
        random: &mut Random,
    ) -> Result<Progress> {
        let read = Model::read(self, rest, session, sampling, random);
        #[cfg(any(test, feature = "testing"))]
        match read {
            Ok(Progress::Read(n)) => Model::recall(self, session, &rest[..n]),
            Ok(Progress::Drawn(first)) => {
                Model::recall(self, session, rest);
                Model::recall(self, session, &[first]);
            }
            Err(_) => {}
        }
        read
    }
    fn next(&mut self, batch: &mut [Next<'_, Session>], beside: Duration) -> Vec<Result<Vec<u32>>> {
        let mut feeds: Vec<Governed<'_>> = batch
            .iter_mut()
            .map(|n| Governed {
                session: &mut *n.session,
                token: n.token,
                most: n.most,
                end: n.end,
                text: &mut *n.text,
                sampling: n.sampling,
                random: &mut *n.random,
            })
            .collect();
        Model::step_governed(self, &mut feeds, beside)
    }
    fn steer(&mut self, session: &mut Session, steer: Steer) -> Result<()> {
        session.set_steer(steer);
        Ok(())
    }
    fn close(&mut self, _id: u64, session: Session) {
        #[cfg(any(test, feature = "testing"))]
        Model::forget(self, &session);
        Model::close(self, session);
    }
    fn rest(&mut self) {
        Model::settle_prefixes(self);
    }
    fn kv_pages(&self) -> [usize; 4] {
        Model::kv_pages(self)
    }
    fn prefix_stats(&self) -> Option<PrefixStats> {
        Model::prefix_stats(self)
    }
    fn draft_report(&self) -> Option<DraftReport> {
        Model::draft_report(self)
    }
}

/// What became of a slice of drawn tokens.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Taken {
    /// Tokens of the slice that count towards the answer. All of them unless it is complete.
    pub used: usize,
    pub finish: Option<Finish>,
}

/// Takes every drawn slice and says when the answer is complete. Never gets more tokens than
/// `max_tokens` leaves.
pub type OnToken<'a> = Box<dyn FnMut(&[u32]) -> Result<Taken> + 'a>;

pub struct Job<'a> {
    pub prompt: Vec<u32>,
    /// Tokens at the start of the prompt that other requests may have in common with it: the
    /// system text and the tools. Only a hint on what to keep.
    pub shared: Option<usize>,
    /// The most tokens `on_token` will ask for. The engine stops there in any case.
    pub max_tokens: usize,
    /// Tokens that end the answer when the model draws them, none if nothing does. A model that
    /// drafts feeds none of them: it would read past the end.
    pub end: Vec<u32>,
    pub sampling: Sampling,
    pub seed: u64,
    pub on_token: OnToken<'a>,
}

impl Job<'_> {
    /// The last token of an answer is never fed back.
    fn positions(&self) -> usize {
        self.prompt.len().saturating_add(self.max_tokens - 1)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Rejected {
    Invalid(String),
    /// More tokens than the model can ever hold for one request.
    TooLong,
    QueueFull,
}

#[derive(Debug)]
pub enum Event {
    /// The request left the queue. Comes before its other events, but a short prompt is read in
    /// the same step, so `on_token` may run before the caller sees this.
    Started {
        id: u64,
        cached: usize,
    },
    Done {
        id: u64,
        finish: Finish,
    },
    Failed {
        id: u64,
        error: RuntimeError,
    },
}

struct Running<'a, S> {
    id: u64,
    job: Job<'a>,
    session: S,
    random: Random,
    last: u32,
    /// Tokens of the prompt read so far.
    read: usize,
    /// None before the whole prompt is read.
    drawn: usize,
    /// What its drafts showed so far.
    text: Text,
    /// Says before every draw what it has to heed.
    guide: Option<Box<dyn Guide + 'a>>,
    /// How many tokens it may draw until its guide is asked again. All of them without one.
    room: usize,
}

/// A request in the queue.
struct Waiting<'a> {
    /// Larger than those of all that came before.
    id: u64,
    job: Job<'a>,
    /// What it asked of how it is read.
    flags: RequestFlags,
    /// What the prompts that went ahead of it cost, as [`order::cost`] counts.
    lost: usize,
    /// How long it waited for them.
    held_up: Duration,
    /// Says before every draw what it has to heed.
    guide: Option<Box<dyn Guide + 'a>>,
}

pub struct Engine<'a, R: Runner> {
    runner: R,
    waiting: VecDeque<Waiting<'a>>,
    queue: usize,
    running: Vec<Running<'a, R::Session>>,
    next_id: u64,
    /// No request starts while this holds ([`Engine::set_hold`]).
    hold: bool,
    /// How long the reading of prompts took in the last step.
    read_time: Duration,
    order: ReadOrder,
    /// The request whose prompt is read ahead of some that came before it, and since when.
    ahead: Option<(u64, Instant)>,
    passes: Passes,
    /// What the guides may still take in this step.
    work: usize,
}

impl<'a, R: Runner> Engine<'a, R> {
    /// At most `queue` requests wait; the running ones do not count.
    pub fn new(runner: R, queue: usize) -> Self {
        Self {
            runner,
            waiting: VecDeque::new(),
            queue,
            running: Vec::new(),
            next_id: 0,
            hold: false,
            read_time: Duration::ZERO,
            order: ReadOrder::default(),
            ahead: None,
            passes: Passes::default(),
            work: 0,
        }
    }

    /// In which order the prompts that wait are read from now on. At first in that of arrival.
    pub fn set_read_order(&mut self, order: ReadOrder) {
        self.order = order;
    }

    /// What prompts that went ahead of others did so far.
    pub fn passes(&self) -> Passes {
        self.passes
    }

    /// While `hold`, no request leaves the queue: those that started read and draw on, and new
    /// ones are still taken into the queue. For a front that comes back, which may only attach and
    /// warm up once no prompt is on its way.
    pub fn set_hold(&mut self, hold: bool) {
        self.hold = hold;
    }

    pub fn runner(&self) -> &R {
        &self.runner
    }
    pub fn runner_mut(&mut self) -> &mut R {
        &mut self.runner
    }
    pub fn waiting(&self) -> usize {
        self.waiting.len()
    }
    pub fn running(&self) -> usize {
        self.running.len()
    }
    pub fn idle(&self) -> bool {
        self.waiting.is_empty() && self.running.is_empty()
    }

    /// Queues a request and returns its ID. A rejected request changes nothing.
    pub fn submit(&mut self, job: Job<'a>) -> std::result::Result<u64, Rejected> {
        self.submit_with(job, RequestFlags::default())
    }

    /// As [`Engine::submit`]. `flags` reach [`Runner::open_request`] when the request starts. Their
    /// images are refused here unless [`check_images`] takes them for the prompt.
    pub fn submit_with(
        &mut self,
        job: Job<'a>,
        flags: RequestFlags,
    ) -> std::result::Result<u64, Rejected> {
        self.submit_guided(job, flags, None)
    }

    /// As [`Engine::submit_with`]. The `guide` says before every draw what it has to heed. Unless
    /// it [keeps the drafts](Guide::keeps_drafts), its answer is drawn one token a step, and
    /// `flags` must ask for no drafts.
    pub fn submit_guided(
        &mut self,
        job: Job<'a>,
        flags: RequestFlags,
        guide: Option<Box<dyn Guide + 'a>>,
    ) -> std::result::Result<u64, Rejected> {
        if guide.as_ref().is_some_and(|g| !g.keeps_drafts()) && !flags.no_drafts {
            let why = "an answer with such a guide has no drafts";
            return Err(Rejected::Invalid(why.into()));
        }
        check_images(&flags.images, job.prompt.len()).map_err(Rejected::Invalid)?;
        if job.prompt.is_empty() || job.max_tokens == 0 {
            return Err(Rejected::Invalid(
                "the prompt and max_tokens must not be empty".into(),
            ));
        }
        if job.shared.is_some_and(|shared| shared > job.prompt.len()) {
            return Err(Rejected::Invalid("shared is longer than the prompt".into()));
        }
        job.sampling.check().map_err(|e| Rejected::Invalid(e.0))?;
        if self.runner.room(job.positions()) == Err(Refusal::Never) {
            return Err(Rejected::TooLong);
        }
        if self.waiting.len() >= self.queue {
            return Err(Rejected::QueueFull);
        }
        let id = self.next_id;
        self.next_id += 1;
        // To the model it is one more token that a slice does not go on after.
        let mut job = job;
        job.end.extend(guide.as_ref().and_then(|guide| guide.cut()));
        self.waiting.push_back(Waiting {
            id,
            job,
            flags,
            lost: 0,
            held_up: Duration::ZERO,
            guide,
        });
        Ok(id)
    }

    /// Drops a request, waiting or running, and its memory. No event follows.
    pub fn cancel(&mut self, id: u64) -> bool {
        if let Some(i) = self.waiting.iter().position(|w| w.id == id) {
            self.waiting.remove(i);
            return true;
        }
        let Some(i) = self.running.iter().position(|r| r.id == id) else {
            return false;
        };
        let r = self.running.remove(i);
        self.runner.close(r.id, r.session);
        self.no_longer_ahead(id);
        true
    }

    /// Advances every request. An error ends only the request it belongs to.
    pub fn step(&mut self) -> Vec<Event> {
        let mut events = Vec::new();
        // Those that draw in this step. One whose guide fails does not. Each that has work to do may
        // take its share of it and what those before it left of theirs.
        self.work = WORK;
        let works = |r: &Running<'_, _>| r.guide.as_ref().is_some_and(|guide| guide.works());
        let mut behind = (self.running.iter())
            .filter(|r| r.drawn > 0 && works(r))
            .count();
        let share = WORK / behind.max(1);
        for i in (0..self.running.len()).rev() {
            let r = &self.running[i];
            if r.drawn == 0 || r.guide.is_none() {
                continue;
            }
            behind -= usize::from(works(r));
            if let Err(e) = self.guide(i, share * behind) {
                self.end(i, Err(e), &mut events);
            }
        }
        let mut ids = Vec::new();
        // A prompt that is read now is likely read in the next step too.
        let beside = std::mem::take(&mut self.read_time);
        let mut batch: Vec<_> = self
            .running
            .iter_mut()
            .filter(|r| r.drawn > 0)
            .map(|r| {
                ids.push(r.id);
                Next {
                    session: &mut r.session,
                    token: r.last,
                    most: (r.job.max_tokens - r.drawn).min(r.room),
                    end: &r.job.end,
                    text: &mut r.text,
                    sampling: &r.job.sampling,
                    random: &mut r.random,
                }
            })
            .collect();
        let mut drawn = Vec::new();
        for part in batch.chunks_mut(MAX_ROWS) {
            drawn.extend(self.runner.next(part, beside));
        }
        debug_assert_eq!(drawn.len(), ids.len());
        for (id, drawn) in ids.into_iter().zip(drawn) {
            let found = self.running.iter().position(|r| r.id == id);
            let i = found.expect("only this loop ends requests");
            match drawn.and_then(|slice| take(&mut self.running[i], &slice)) {
                Ok(None) => {}
                ended => self.end(i, ended, &mut events),
            }
        }
        match self.running.iter().position(|r| r.drawn == 0) {
            Some(i) => self.read(i, &mut events),
            None => self.start(&mut events),
        }
        events
    }

    /// Asks the guide of request `i`, if it has one, what its next draw has to heed. `kept`: the
    /// work of this step that is for others.
    fn guide(&mut self, i: usize, kept: usize) -> Result<()> {
        let r = &mut self.running[i];
        let Some(guide) = &mut r.guide else {
            return Ok(());
        };
        let kept = kept.min(self.work);
        let mut work = self.work - kept;
        let steer = guide.steer(&mut work);
        self.work = kept + work;
        let steer = steer?;
        r.room = guide.room().max(1);
        self.runner.steer(&mut r.session, steer)
    }

    /// Reads the next piece of the prompt of request `i`.
    fn read(&mut self, i: usize, events: &mut Vec<Event>) {
        let r = &mut self.running[i];
        let rest = &r.job.prompt[r.read..];
        let started = Instant::now();
        let read = self
            .runner
            .read(&mut r.session, rest, &r.job.sampling, &mut r.random);
        self.read_time += started.elapsed();
        let (id, over) = (r.id, !matches!(read, Ok(Progress::Read(_))));
        let ended = match read {
            Ok(Progress::Read(n)) => {
                r.read += n;
                Ok(None)
            }
            Ok(Progress::Drawn(token)) => take(r, &[token]),
            Err(e) => Err(e),
        };
        match ended {
            Ok(None) => {}
            ended => self.end(i, ended, events),
        }
        if over {
            self.no_longer_ahead(id);
        }
    }

    /// The prompt of `id` is read, or never will be: those that it passed wait for it no more.
    fn no_longer_ahead(&mut self, id: u64) {
        let Some((_, since)) = self.ahead.take_if(|ahead| ahead.0 == id) else {
            return;
        };
        let took = since.elapsed();
        for w in self.waiting.iter_mut().take_while(|w| w.id < id) {
            w.held_up += took;
            self.passes.longest = self.passes.longest.max(w.held_up);
        }
    }

    /// The place in the queue of the request that is read next, and what its reading costs. Not the
    /// first only if all up to it have room together, so that it takes none from them.
    fn next_waiting(&mut self) -> (usize, usize) {
        if self.order == ReadOrder::Arrival || self.waiting.len() < 2 {
            return (0, 0);
        }
        let positions: Vec<usize> = self.waiting.iter().map(|w| w.job.positions()).collect();
        let fit = self.runner.fit(&positions);
        if fit < 2 {
            return (0, 0);
        }
        let costs: Vec<(usize, usize)> = (self.waiting.iter().take(fit))
            .map(|w| {
                let known = self.runner.known(&w.job.prompt, &w.flags);
                (order::cost(w.job.prompt.len(), known), w.lost)
            })
            .collect();
        let i = order::next(&costs);
        let prompts: Vec<Prompt<'_>> = (self.waiting.iter().take(i + 1))
            .map(|w| (&w.job.prompt[..], &w.flags))
            .collect();
        match i == 0 || self.runner.pass(prompts[i], &prompts[..i]) {
            true => (i, costs[i].0),
            false => (0, 0),
        }
    }

    fn start(&mut self, events: &mut Vec<Event>) {
        if self.hold {
            return;
        }
        if self.waiting.is_empty() {
            return;
        }
        let (at, cost) = self.next_waiting();
        let positions = self.waiting[at].job.positions();
        let room = self.runner.room(positions);
        // With nothing running, nobody here will ever give the room back.
        if room == Err(Refusal::NotNow) && !self.running.is_empty() {
            return;
        }
        let since = Instant::now();
        let next = self.waiting.remove(at).expect("one of the queue");
        let Waiting {
            id,
            job,
            flags,
            guide,
            ..
        } = next;
        if let Err(why) = room {
            let what =
                format!("no memory for {positions} tokens ({why:?}) and nothing to wait for");
            let error = RuntimeError::Invalid(what);
            events.push(Event::Failed { id, error });
            return;
        }
        let opened = self
            .runner
            .open_request(id, &flags, &job.prompt, job.shared, positions);
        let opened = match opened {
            Ok(opened) => opened,
            Err(error) => {
                events.push(Event::Failed { id, error });
                return;
            }
        };
        if at > 0 {
            self.waiting
                .iter_mut()
                .take(at)
                .for_each(|w| w.lost += cost);
            self.passes.ahead += 1;
            self.ahead = Some((id, since));
        }
        let cached = opened.cached;
        events.push(Event::Started { id, cached });
        let random = Random::new(job.seed);
        self.running.push(Running {
            id,
            job,
            session: opened.session,
            random,
            last: 0,
            read: 0,
            drawn: 0,
            text: Text::default(),
            guide,
            room: usize::MAX,
        });
        let i = self.running.len() - 1;
        // Before the first read, which may draw already.
        match self.guide(i, 0) {
            Ok(()) => self.read(i, events),
            Err(e) => {
                self.end(i, Err(e), events);
                self.no_longer_ahead(id);
            }
        }
    }

    fn end(&mut self, i: usize, ended: Result<Option<Finish>>, events: &mut Vec<Event>) {
        // Keeps the others in the order they started.
        let r = self.running.remove(i);
        self.runner.close(r.id, r.session);
        events.push(match ended {
            Ok(finish) => Event::Done {
                id: r.id,
                finish: finish.expect("only ended requests get here"),
            },
            Err(error) => Event::Failed { id: r.id, error },
        });
    }
}

fn take<S>(r: &mut Running<'_, S>, slice: &[u32]) -> Result<Option<Finish>> {
    if slice.len() > r.room {
        // The tokens after those were drawn without what the guide would have said of them.
        let what = format!("{} tokens drawn where {} may come", slice.len(), r.room);
        return Err(RuntimeError::Invalid(what));
    }
    if let Some(cut) = r.guide.as_ref().and_then(|guide| guide.cut())
        && slice.iter().rev().skip(1).any(|&id| id == cut)
    {
        let what = format!("a step went on after token {cut}");
        return Err(RuntimeError::Invalid(what));
    }
    let slice = &slice[..slice.len().min(r.job.max_tokens - r.drawn)];
    let Some(&last) = slice.last() else {
        return Err(RuntimeError::Invalid("the model drew no token".into()));
    };
    let Taken { used, finish } = (r.job.on_token)(slice)?;
    if used > slice.len() || (finish.is_none() && used < slice.len()) {
        let what = format!("{used} of {} drawn tokens used", slice.len());
        return Err(RuntimeError::Invalid(what));
    }
    r.last = last;
    r.drawn += used;
    let finish = finish.or((r.drawn == r.job.max_tokens).then_some(Finish::Length));
    if let (Some(guide), None) = (&mut r.guide, finish) {
        slice.iter().try_for_each(|&id| guide.drawn(id))?;
    }
    Ok(finish)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fake::Fake;
    use crate::steer::ThinkingLimit;
    use std::{cell::RefCell, rc::Rc};

    fn engine<'a>(slots: usize, pages: u32, queue: usize) -> Engine<'a, Fake> {
        Engine::new(Fake::new(slots, pages), queue)
    }

    type Log = Rc<RefCell<Vec<u32>>>;
    fn job(prompt: &[u32], max_tokens: usize) -> (Job<'static>, Log) {
        let log = Log::default();
        let to = log.clone();
        let job = Job {
            prompt: prompt.to_vec(),
            shared: None,
            max_tokens,
            end: Vec::new(),
            sampling: Sampling::default(),
            seed: 0,
            on_token: Box::new(move |slice| {
                let end = slice.iter().position(|token| token % 100 == 99);
                let used = end.map_or(slice.len(), |at| at + 1);
                to.borrow_mut().extend(&slice[..used]);
                let finish = end.map(|_| Finish::Stop);
                Ok(Taken { used, finish })
            }),
        };
        (job, log)
    }
    fn run(e: &mut Engine<'_, Fake>) -> Vec<(u64, std::result::Result<Finish, String>)> {
        let mut out = Vec::new();
        while !e.idle() {
            out.extend(e.step().into_iter().filter_map(|event| match event {
                Event::Started { .. } => None,
                Event::Done { id, finish } => Some((id, Ok(finish))),
                Event::Failed { id, error } => Some((id, Err(error.to_string()))),
            }));
        }
        out
    }

    #[test]
    fn requests_interleave_and_wait_in_order() {
        // Eight pages: the first two fit together, the third needs the first to end.
        let mut e = engine(4, 8, 8);
        let (a, log_a) = job(&[10], 4);
        let (b, log_b) = job(&[50], 2);
        let (c, log_c) = job(&[20, 10], 5);
        // Fits beside the second, but must not overtake the third.
        let (d, log_d) = job(&[96], 9);
        let ids = [a, b, c].map(|j| e.submit(j).unwrap());
        assert!(e.submit(d).is_err(), "nine tokens never fit eight pages");
        let (d, log_d2) = job(&[96], 8);
        let last = e.submit(d).unwrap();
        e.step();
        e.step();
        assert_eq!((e.running(), e.waiting()), (2, 2));
        assert_eq!(*log_a.borrow(), [11, 12]);
        let done = run(&mut e);
        let order = [
            (ids[1], Ok(Finish::Length)),
            (ids[0], Ok(Finish::Length)),
            (ids[2], Ok(Finish::Length)),
            (last, Ok(Finish::Stop)),
        ];
        assert_eq!(done, order);
        assert_eq!(*log_a.borrow(), [11, 12, 13, 14]);
        assert_eq!(*log_b.borrow(), [51, 52]);
        assert_eq!(*log_c.borrow(), [31, 32, 33, 34, 35]);
        assert_eq!(
            (log_d.borrow().len(), &*log_d2.borrow()),
            (0, &vec![97, 98, 99])
        );
        let pool = &e.runner().pool;
        assert_eq!((pool.mapped_pages(), pool.reserved_pages()), (0, 0));
    }

    /// Allows the tokens in a list, in turn, and fails after them.
    struct Script {
        left: std::vec::IntoIter<Vec<u32>>,
        seen: Log,
    }
    impl Guide for Script {
        fn steer(&mut self, _: &mut usize) -> Result<Steer> {
            let next = self.left.next();
            let next = next.ok_or_else(|| RuntimeError::Invalid("the script ends".into()))?;
            let mut mask = rllm_text::mask::TokenMask::none(1000);
            next.into_iter().for_each(|id| mask.allow(id));
            let allowed = std::sync::Arc::new(mask);
            Ok(Steer::allowing(allowed))
        }
        fn drawn(&mut self, id: u32) -> Result<()> {
            self.seen.borrow_mut().push(id);
            match id {
                500 => Err(RuntimeError::Invalid("not 500".into())),
                _ => Ok(()),
            }
        }
    }
    fn guide(script: &[&[u32]]) -> (Option<Box<dyn Guide>>, Log) {
        let seen = Log::default();
        let script: Vec<Vec<u32>> = script.iter().map(|ids| ids.to_vec()).collect();
        let guide = Script {
            left: script.into_iter(),
            seen: seen.clone(),
        };
        (Some(Box::new(guide)), seen)
    }
    fn alone() -> RequestFlags {
        RequestFlags {
            no_drafts: true,
            ..RequestFlags::default()
        }
    }

    #[test]
    fn a_guide_is_asked_before_every_draw_and_told_of_all_but_the_last() {
        let mut e = engine(3, 64, 4);
        e.runner_mut().steers = true;
        e.runner_mut().slice = 3;
        // Beside one without, which goes on as if it were alone.
        let (a, log_a) = job(&[10], 6);
        let (b, log_b) = job(&[20], 9);
        let (guide_b, seen_b) = guide(&[&[7], &[30, 40], &[41, 45], &[99]]);
        let a = e.submit(a).unwrap();
        let b = e.submit_guided(b, alone(), guide_b).unwrap();
        let mut done = run(&mut e);
        done.sort_by_key(|d| d.0);
        assert_eq!(done, [(a, Ok(Finish::Length)), (b, Ok(Finish::Stop))]);
        assert_eq!(*log_a.borrow(), [11, 12, 13, 14, 15, 16]);
        // The first draw comes from the read of the prompt. 99 ends the answer.
        assert_eq!(*log_b.borrow(), [7, 30, 41, 99]);
        assert_eq!(*seen_b.borrow(), [7, 30, 41]);
    }

    /// Takes up to `most` of the work it is given, and writes down what it could have.
    struct Eager {
        most: usize,
        given: Rc<RefCell<Vec<usize>>>,
    }
    impl Guide for Eager {
        fn steer(&mut self, work: &mut usize) -> Result<Steer> {
            self.given.borrow_mut().push(*work);
            *work -= self.most.min(*work);
            let all = rllm_text::mask::TokenMask::before(1000, 1000);
            let allowed = std::sync::Arc::new(all);
            Ok(Steer::allowing(allowed))
        }
        fn drawn(&mut self, _: u32) -> Result<()> {
            Ok(())
        }
    }

    #[test]
    fn the_guides_of_a_step_share_its_work() {
        // Three that take all they get: a third each. One of them that takes little: the others
        // may have what it leaves, if they come after it.
        for (most, wanted) in [
            ([WORK; 3], [WORK / 3; 3]),
            ([WORK, WORK, 10], [WORK / 3, WORK / 3 * 2 - 10, WORK / 3]),
        ] {
            let mut e = engine(3, 64, 4);
            e.runner_mut().steers = true;
            let given = most.map(|most| {
                let given = Rc::default();
                let guide = Eager {
                    most,
                    given: Rc::clone(&given),
                };
                let guide = Some(Box::new(guide) as Box<dyn Guide>);
                e.submit_guided(job(&[10], 8).0, alone(), guide).unwrap();
                given
            });
            run(&mut e);
            let steps = given.map(|g| g.borrow().clone());
            // When all three drew. A little is lost where the work does not divide.
            let full: Vec<_> = (0..3).map(|i| steps[i][3 - i]).collect();
            for (got, wanted) in full.iter().zip(wanted) {
                assert!(got.abs_diff(wanted) < 3, "{most:?}: {full:?}, not {wanted}");
            }
        }
    }

    /// Nothing but a limit of the reasoning, as the server has it.
    struct Limited(ThinkingLimit);
    impl Guide for Limited {
        fn steer(&mut self, _: &mut usize) -> Result<Steer> {
            Ok(Steer {
                force: self.0.forced(),
                ..Steer::default()
            })
        }
        fn room(&self) -> usize {
            self.0.room()
        }
        fn keeps_drafts(&self) -> bool {
            true
        }
        fn cut(&self) -> Option<u32> {
            Some(self.0.cut())
        }
        fn works(&self) -> bool {
            false
        }
        fn drawn(&mut self, id: u32) -> Result<()> {
            self.0.drawn(id);
            Ok(())
        }
    }

    /// Rounds of up to four tokens stop at the limit as at `max_tokens`, and go on after the
    /// forced token. Beside it an answer without one is told what it was told before.
    #[test]
    fn a_limit_of_the_reasoning_holds_within_rounds_that_draft() {
        const MARKS: (u32, u32) = (900, 901);
        for most in 0..12 {
            for max_tokens in [1, 5, 6, 7, 30] {
                let mut e = engine(2, 128, 4);
                e.runner_mut().steers = true;
                e.runner_mut().right = Some(vec![3, 0, 2, 3, 1]);
                let (a, log_a) = job(&[10], max_tokens);
                let (b, log_b) = job(&[10], 30);
                let guide = Limited(ThinkingLimit::new(most, MARKS, &[MARKS.0]));
                // Not refused, although it has drafts.
                let flags = RequestFlags::default();
                let a = e.submit_guided(a, flags, Some(Box::new(guide))).unwrap();
                let b = e.submit(b).unwrap();
                let mut done = run(&mut e);
                done.sort_by_key(|d| d.0);
                assert_eq!(done, [(a, Ok(Finish::Length)), (b, Ok(Finish::Length))]);
                // The fake counts up from the last token, so after the mark it goes on from there.
                let free = (11..).take(most);
                let wanted: Vec<u32> = free.chain(901..).take(max_tokens).collect();
                assert_eq!(*log_a.borrow(), wanted, "{most} {max_tokens}");
                assert_eq!(*log_b.borrow(), (11..41).collect::<Vec<_>>());
            }
        }
    }

    /// Once the reasoning is over, or where there is none, a limit costs no step however small it
    /// is: rounds are as deep as without one. Only up to it they may be cut.
    #[test]
    fn a_limit_leaves_the_drafts_after_the_reasoning() {
        const MARKS: (u32, u32) = (900, 901);
        let steps = |limit: Option<usize>, prompt: &[u32]| {
            let mut e = engine(1, 128, 4);
            e.runner_mut().steers = true;
            e.runner_mut().right = Some(vec![3]);
            let (job, log) = job(prompt, 60);
            let limit = limit.map(|most| Limited(ThinkingLimit::new(most, MARKS, prompt)));
            let guide = limit.map(|limit| Box::new(limit) as Box<dyn Guide>);
            e.submit_guided(job, RequestFlags::default(), guide)
                .unwrap();
            assert_eq!(run(&mut e)[0].1, Ok(Finish::Length));
            assert_eq!(log.borrow().len(), 60);
            e.runner().batches.len()
        };
        for prompt in [&[900, 901][..], &[900]] {
            let free = steps(None, prompt);
            for most in [0, 1, 2, 3, 8, 1000] {
                let got = steps(Some(most), prompt);
                let more = if prompt.len() == 2 { 0 } else { 2 };
                assert!(got <= free + more, "{prompt:?} {most}: {got}, not {free}");
            }
        }
    }

    /// A `<think>` in the middle of an answer ends its slice, right or not as a draft, and the
    /// limit holds from there.
    #[test]
    fn a_limit_holds_after_a_later_think() {
        // The fake counts up from the last token, and 48 stands for `<think>`.
        for most in 0..9 {
            for rights in [vec![3], vec![0, 2, 1], vec![1, 3, 2, 0]] {
                for first in 40..48 {
                    let mut e = engine(2, 128, 4);
                    e.runner_mut().steers = true;
                    e.runner_mut().right = Some(rights.clone());
                    let (a, log_a) = job(&[first], 30);
                    let (b, log_b) = job(&[first], 30);
                    // The other mark is one that the fake never counts to.
                    let limit = Limited(ThinkingLimit::new(most, (48, 5), &[first]));
                    let guide = Some(Box::new(limit) as Box<dyn Guide>);
                    e.submit_guided(a, RequestFlags::default(), guide).unwrap();
                    e.submit(b).unwrap();
                    run(&mut e);
                    let free = (first + 1..=48 + most as u32).chain(6..);
                    let mut wanted: Vec<u32> = free.take(30).collect();
                    let forced = (48 - first) as usize + most;
                    wanted.insert(forced, 5);
                    wanted.truncate(30);
                    assert_eq!(*log_a.borrow(), wanted, "{most} {rights:?} {first}");
                    assert_eq!(*log_b.borrow(), (first + 1..).take(30).collect::<Vec<_>>());
                }
            }
        }
    }

    /// A model that goes on after the mark did not heed it, and that request fails.
    #[test]
    fn a_step_beyond_a_think_fails_that_request() {
        let mut e = engine(1, 64, 4);
        e.runner_mut().steers = true;
        e.runner_mut().slice = 3;
        let guide = Limited(ThinkingLimit::new(9, (13, 901), &[10]));
        let (job, log) = job(&[10], 20);
        e.submit_guided(job, RequestFlags::default(), Some(Box::new(guide)))
            .unwrap();
        let why = run(&mut e).remove(0).1.unwrap_err();
        assert!(why.contains("went on after token 13"), "{why}");
        assert_eq!(*log.borrow(), [11]);
    }

    /// Requests that look for no mask leave the work to one that does.
    #[test]
    fn a_form_has_all_the_work_beside_limits() {
        for (others, first) in [(0, false), (3, false), (3, true)] {
            let mut e = engine(4, 128, 8);
            e.runner_mut().steers = true;
            let given = Rc::default();
            let form = Eager {
                most: WORK,
                given: Rc::clone(&given),
            };
            let mut form = Some(Box::new(form) as Box<dyn Guide>);
            if first {
                e.submit_guided(job(&[10], 12).0, alone(), form.take())
                    .unwrap();
            }
            for _ in 0..others {
                let guide = Limited(ThinkingLimit::new(1000, (900, 901), &[900]));
                let guide = Some(Box::new(guide) as Box<dyn Guide>);
                e.submit_guided(job(&[10], 20).0, RequestFlags::default(), guide)
                    .unwrap();
            }
            if form.is_some() {
                e.submit_guided(job(&[10], 12).0, alone(), form).unwrap();
            }
            run(&mut e);
            let given = given.borrow();
            assert!(
                given.iter().all(|&work| work == WORK),
                "{others}: {given:?}"
            );
            assert_eq!(given.len(), 12);
        }
    }

    /// Several answers of one prompt whose client leaves while the first of them is read ahead of
    /// a long one, also where the store keeps little or nothing: the bound holds and nothing is
    /// left of them.
    #[test]
    fn several_answers_leave_nothing_when_they_are_cancelled() {
        let prompt = |name: u32, chunks: usize| vec![name; chunks * CHUNK + 1];
        for cap in [usize::MAX, 40 * BLOCK_BYTES, 3 * BLOCK_BYTES, 0] {
            for cancel_at in 0..14 {
                let runner = Keeping {
                    store: crate::prefix::PrefixStore::with_cap("f", "m", cap),
                    opened: Vec::new(),
                };
                let mut e = Engine::new(runner, 64);
                e.set_read_order(ReadOrder::Short);
                let all = [(1, 98), (2, 8), (2, 8), (2, 8), (2, 8), (3, 0)];
                let ids =
                    all.map(|(name, chunks)| e.submit(job(&prompt(name, chunks), 3).0).unwrap());
                let bound = order::bound(order::cost(98 * CHUNK + 1, 0));
                for step in 0.. {
                    if e.idle() {
                        break;
                    }
                    if step == cancel_at {
                        // Those that ended are not there any more.
                        for &id in &ids[1..5] {
                            e.cancel(id);
                        }
                    }
                    e.step();
                    let long = e.waiting.iter().filter(|w| w.job.prompt[0] == 1);
                    assert!(long.into_iter().all(|w| w.lost <= bound) && step < 2000);
                }
                assert!(e.ahead.is_none(), "{cap} {cancel_at}");
                for name in [1, 3] {
                    assert!(e.runner().opened.iter().any(|opened| opened.0 == name));
                }
            }
        }
    }

    /// Guides that fail in the middle, cancels and errors of the card beside answers with limits:
    /// every page comes back.
    #[test]
    fn failures_beside_limits_leave_nothing() {
        for case in 0..60u32 {
            let mut e = engine(3, 64, 16);
            e.runner_mut().steers = true;
            e.runner_mut().right = Some(vec![3, 1, 0, 2]);
            e.runner_mut().fail_on = (case % 3 == 0).then_some(14 + case % 7);
            let mut ids = Vec::new();
            for i in 0..8u32 {
                let (flags, guide) = match (i + case) % 4 {
                    0 => (alone(), guide(&[&[7], &[500]]).0),
                    1 => {
                        let limit = ThinkingLimit::new((case % 6) as usize, (900, 901), &[900]);
                        let limit = Box::new(Limited(limit)) as Box<dyn Guide>;
                        (RequestFlags::default(), Some(limit))
                    }
                    2 => (alone(), guide(&[&[7], &[8], &[9]]).0),
                    _ => (RequestFlags::default(), None),
                };
                let id = e.submit_guided(job(&[10 + i], 12).0, flags, guide);
                ids.push(id.unwrap());
            }
            for step in 0..500 {
                if step == case % 9 {
                    e.cancel(ids[(case % 8) as usize]);
                }
                e.step();
            }
            assert!(e.idle(), "{case}");
            let pool = &e.runner().pool;
            assert_eq!((pool.mapped_pages(), pool.reserved_pages()), (0, 0));
        }
    }

    /// More tokens than the guide has room for were drawn without it.
    #[test]
    fn a_step_beyond_the_room_of_a_guide_fails_that_request() {
        let mut e = engine(1, 64, 4);
        e.runner_mut().steers = true;
        e.runner_mut().slice = 3;
        let guide = Limited(ThinkingLimit::new(3, (900, 901), &[900]));
        let (job, log) = job(&[10], 20);
        e.submit_guided(job, RequestFlags::default(), Some(Box::new(guide)))
            .unwrap();
        let why = run(&mut e).remove(0).1.unwrap_err();
        assert!(why.contains("3 tokens drawn where 2 may come"), "{why}");
        assert_eq!(*log.borrow(), [11]);
    }

    #[test]
    fn a_guide_that_fails_ends_its_own_request_only() {
        let mut e = engine(4, 64, 8);
        e.runner_mut().steers = true;
        let (a, log_a) = job(&[10], 8);
        let a = e.submit(a).unwrap();
        let mut ids = Vec::new();
        // At its first token, between two, and for a token that was drawn.
        let scripts: [&[&[u32]]; 3] = [&[], &[&[5]], &[&[5], &[500], &[6]]];
        for script in scripts {
            let (job, _) = job(&[20], 9);
            ids.push(e.submit_guided(job, alone(), guide(script).0).unwrap());
        }
        let mut done = run(&mut e);
        done.sort_by_key(|d| d.0);
        assert_eq!(done[0], (a, Ok(Finish::Length)));
        for (i, why) in ["the script ends", "the script ends", "not 500"]
            .iter()
            .enumerate()
        {
            assert_eq!(done[i + 1].0, ids[i]);
            assert!(
                done[i + 1].1.as_ref().unwrap_err().contains(why),
                "{done:?}"
            );
        }
        assert_eq!(log_a.borrow().len(), 8);
        // All of them closed, and nothing is held.
        assert_eq!(e.runner().closed.len(), 4);
        assert_eq!(e.runner().pool.mapped_pages(), 0);
    }

    #[test]
    fn a_guide_is_refused_beside_drafts_and_by_a_runner_that_heeds_none() {
        let mut e = engine(2, 64, 4);
        let (first, _) = job(&[10], 4);
        let refused = e.submit_guided(first, RequestFlags::default(), guide(&[&[5]]).0);
        assert!(matches!(refused, Err(Rejected::Invalid(_))));
        let (second, log) = job(&[10], 4);
        e.submit_guided(second, alone(), guide(&[&[5]]).0).unwrap();
        assert!(run(&mut e)[0].1.is_err());
        assert!(
            log.borrow().is_empty(),
            "nothing is drawn as if it were heeded"
        );
    }

    /// A read that reads nothing (a front that ran into its deadline) is no failure and ends
    /// nothing: the others step, and the next read goes on where it was.
    #[test]
    fn a_read_of_nothing_lets_the_others_step_and_goes_on() {
        let mut e = engine(2, 32, 4);
        e.runner_mut().chunk = 1;
        let (a, log_a) = job(&[10], 6);
        let a = e.submit(a).unwrap();
        e.step();
        assert_eq!(*log_a.borrow(), [11]);
        e.runner_mut().stalls = 2;
        let (b, log_b) = job(&[20, 30, 40], 2);
        let b = e.submit(b).unwrap();
        // The read of b starts and reads nothing twice; a draws in each of those steps.
        for drawn in 2..=4 {
            assert!(e.step().iter().all(|e| matches!(e, Event::Started { .. })));
            assert_eq!(log_a.borrow().len(), drawn);
        }
        assert!(log_b.borrow().is_empty());
        let mut done = run(&mut e);
        done.sort_by_key(|d| d.0);
        assert_eq!(done, [(a, Ok(Finish::Length)), (b, Ok(Finish::Length))]);
        assert_eq!(*log_b.borrow(), [91, 92]);
        assert_eq!(e.runner().stalls, 0);
    }

    #[test]
    fn slices_end_at_the_stop_token_and_at_max_tokens() {
        for slice in 1..=4 {
            let mut e = engine(2, 32, 4);
            e.runner_mut().slice = slice;
            let (a, log_a) = job(&[10], 8);
            let (b, log_b) = job(&[95], 9);
            let ids = [a, b].map(|j| e.submit(j).unwrap());
            let mut done = run(&mut e);
            done.sort_by_key(|d| d.0);
            assert_eq!(
                done,
                [(ids[0], Ok(Finish::Length)), (ids[1], Ok(Finish::Stop))]
            );
            assert_eq!(*log_a.borrow(), (11..=18).collect::<Vec<_>>());
            assert_eq!(*log_b.borrow(), [96, 97, 98, 99]);
            assert_eq!(e.runner().pool.mapped_pages(), 0);
        }
    }

    /// A job whose answer ends at a token of `end`, which the runner hears of, or at a token that
    /// ends in 50, as a stop string would: the runner knows nothing of that one.
    fn job_ending(prompt: &[u32], max_tokens: usize, end: &[u32]) -> (Job<'static>, Log) {
        let (mut job, log) = job(prompt, max_tokens);
        let to = log.clone();
        let ends = end.to_vec();
        job.end = end.to_vec();
        job.on_token = Box::new(move |slice| {
            let at = slice
                .iter()
                .position(|token| ends.contains(token) || token % 100 == 50);
            let used = at.map_or(slice.len(), |at| at + 1);
            to.borrow_mut().extend(&slice[..used]);
            Ok(Taken {
                used,
                finish: at.map(|_| Finish::Stop),
            })
        });
        (job, log)
    }

    /// The answers of a model that drafts, and the tokens that it was told.
    type Drafted = (
        Vec<(u64, std::result::Result<Finish, String>)>,
        Vec<Vec<u32>>,
    );

    fn drafted(right: Option<Vec<usize>>, cancel: bool) -> Drafted {
        let mut e = engine(4, 128, 8);
        e.runner_mut().right = right;
        e.runner_mut().fail_on = Some(61);
        let jobs = [
            // To its length, in the middle of a slice.
            job_ending(&[10], 8, &[]),
            // To an end token, which no slice goes past.
            job_ending(&[95], 9, &[99]),
            // To a stop string in the middle of a slice.
            job_ending(&[44], 20, &[99]),
            // An error of its own, in its first round.
            job_ending(&[60], 6, &[]),
            job_ending(&[5], 12, &[]),
        ];
        let mut logs = Vec::new();
        let mut ids = Vec::new();
        for (job, log) in jobs {
            ids.push(e.submit(job).unwrap());
            logs.push(log);
        }
        // One starts in each step, the last one in the fifth.
        let mut done = run_steps(&mut e, 7);
        if cancel {
            // Between two rounds, with tokens drawn and the answer not complete.
            let drawn = logs[4].borrow().len();
            assert!(drawn > 1 && drawn < 12, "{drawn}");
            assert!(e.cancel(ids[4]));
        }
        done.extend(run_steps(&mut e, usize::MAX));
        done.sort_by_key(|d| d.0);
        assert_eq!(e.runner().pool.mapped_pages(), 0);
        let mut logs: Vec<Vec<u32>> = logs.iter().map(|log| log.borrow().clone()).collect();
        if cancel {
            // As far as it came, the answer of one token a step.
            let cut = logs.pop().expect("five");
            assert_eq!(cut, (6..6 + cut.len() as u32).collect::<Vec<_>>());
        }
        (done, logs)
    }

    fn run_steps(
        e: &mut Engine<'_, Fake>,
        steps: usize,
    ) -> Vec<(u64, std::result::Result<Finish, String>)> {
        let mut out = Vec::new();
        for _ in 0..steps {
            if e.idle() {
                break;
            }
            out.extend(e.step().into_iter().filter_map(|event| match event {
                Event::Started { .. } => None,
                Event::Done { id, finish } => Some((id, Ok(finish))),
                Event::Failed { id, error } => Some((id, Err(error.to_string()))),
            }));
        }
        out
    }

    /// Slices of one to four tokens give the text, the reason for the end and the number of tokens
    /// of one token a step, also when `max_tokens`, an end token or a stop string falls in the
    /// middle of a slice, when a request fails in its first round, and when another is cancelled
    /// between rounds.
    #[test]
    fn drafted_slices_give_the_answers_of_one_token_a_step() {
        for cancel in [false, true] {
            let plain = drafted(None, cancel);
            assert_eq!(plain.1[0], (11..=18).collect::<Vec<_>>());
            assert_eq!(plain.1[2], (45..=50).collect::<Vec<_>>());
            assert!(matches!(&plain.0[3].1, Err(why) if why == "no more"));
            for right in [
                vec![0],
                vec![3],
                vec![1, 3, 0, 2],
                vec![2, 1],
                vec![3, 3, 0],
            ] {
                let what = format!("{right:?}, cancelled {cancel}");
                assert_eq!(drafted(Some(right), cancel), plain, "{what}");
            }
        }
    }

    /// What the drafts of a request showed is its own: one that comes after a request whose drafts
    /// were all wrong begins with a text that can be anything, as the first one did. The times that
    /// the governor of the model learns are all that requests share.
    #[test]
    fn a_new_request_believes_nothing_of_the_one_before() {
        let mut e = engine(1, 64, 4);
        e.runner_mut().doubt = true;
        e.submit(job(&[10], 8).0).unwrap();
        run(&mut e);
        let first = e.runner().texts.clone();
        assert!(first.len() > 2 && first[0] == Text::default());
        assert_ne!(first.last(), Some(&Text::default()), "nothing was learned");
        e.submit(job(&[20], 3).0).unwrap();
        run(&mut e);
        assert_eq!(e.runner().texts[first.len()], Text::default());
    }

    /// The runner hears what the answer may still take and what ends it, so that it drafts no more.
    #[test]
    fn a_runner_that_drafts_hears_what_is_left_and_what_ends_the_answer() {
        let mut e = engine(2, 64, 4);
        e.runner_mut().right = Some(vec![3]);
        e.submit(job_ending(&[10], 8, &[]).0).unwrap();
        run(&mut e);
        // 11 from the prompt, 12 to 15, then 16 to 18.
        assert_eq!(e.runner().told, [(7, vec![]), (3, vec![])]);
        let (job, log) = job_ending(&[95], 9, &[98, 99]);
        e.runner_mut().told.clear();
        e.submit(job).unwrap();
        run(&mut e);
        assert_eq!(*log.borrow(), [96, 97, 98]);
        assert_eq!(e.runner().told, [(8, vec![98, 99])]);
    }

    #[test]
    fn a_slice_is_used_whole_or_ends_the_request() {
        // Tokens used of three, whether the answer ends there, and whether that is valid.
        for (used, ends, valid) in [
            (3, false, true),
            (2, false, false),
            (0, false, false),
            (4, true, false),
            (2, true, true),
            (0, true, true),
        ] {
            let mut e = engine(1, 32, 1);
            e.runner_mut().slice = 3;
            let mut request = job(&[10], 4).0;
            request.on_token = Box::new(move |slice| {
                let first = slice.len() == 1;
                Ok(Taken {
                    used: if first { 1 } else { used },
                    finish: (ends && !first).then_some(Finish::Stop),
                })
            });
            e.submit(request).unwrap();
            let done = run(&mut e);
            assert_eq!(done[0].1.is_ok(), valid, "used {used}, ends {ends}");
        }
        // A model that draws nothing must not keep the engine busy for ever.
        let mut e = engine(1, 32, 1);
        e.runner_mut().slice = 0;
        e.submit(job(&[10], 4).0).unwrap();
        assert!(run(&mut e)[0].1.is_err());
    }

    #[test]
    fn a_request_starts_once_with_its_cached_tokens() {
        let mut e = engine(1, 32, 2);
        e.runner_mut().chunk = 2;
        e.runner_mut().cached = 3;
        let (mut a, log) = job(&[1; 5], 1);
        a.shared = Some(4);
        let a = e.submit(a).unwrap();
        assert!(matches!(e.step()[..], [Event::Started { id, cached: 3 }] if id == a));
        // Cached tokens still go through `read`, here in pieces of two.
        assert!(e.step().is_empty());
        assert!(matches!(e.step()[..], [Event::Done { id, .. }] if id == a));
        assert_eq!(*log.borrow(), [6]);
        assert_eq!(e.runner().opened, [(vec![1; 5], Some(4))]);
        let (mut bad, _) = job(&[1; 5], 1);
        bad.shared = Some(6);
        assert!(matches!(e.submit(bad), Err(Rejected::Invalid(_))));
        // One step may start and end a request, in this order.
        let b = e.submit(job(&[1; 2], 1).0).unwrap();
        assert!(matches!(
            e.step()[..],
            [Event::Started { id, .. }, Event::Done { id: end, .. }] if id == b && end == b
        ));
    }

    #[test]
    fn a_long_prompt_holds_the_others_up_by_one_piece_per_token() {
        let mut e = engine(3, 64, 4);
        e.runner_mut().chunk = 2;
        let (a, log_a) = job(&[1, 1], 12);
        let (b, log_b) = job(&[10; 7], 3);
        let (c, log_c) = job(&[20], 2);
        e.submit(a).unwrap();
        e.step();
        let ids = [b, c].map(|j| e.submit(j).unwrap());
        for pieces in 1..=4 {
            e.step();
            assert_eq!(log_a.borrow().len(), 1 + pieces);
            // The fourth piece is the last. The third request waits for it.
            assert_eq!(log_b.borrow().len(), usize::from(pieces == 4));
            assert_eq!((e.running(), e.waiting()), (2, 1));
        }
        assert!(log_c.borrow().is_empty());
        run(&mut e);
        assert_eq!(*log_b.borrow(), [71, 72, 73]);
        assert_eq!(*log_c.borrow(), [21, 22]);
        let batches = e.runner().batches.clone();
        assert_eq!(batches[..7], [1, 1, 1, 1, 2, 3, 1]);
        // Cancelled in the middle of its prompt, it leaves nothing behind.
        let id = e.submit(job(&[1; 9], 2).0).unwrap();
        e.step();
        assert!(id > ids[1] && e.cancel(id) && e.idle());
        assert_eq!(e.runner().pool.mapped_pages(), 0);
    }

    #[test]
    fn overload_is_refused_cleanly_and_running_requests_finish() {
        let mut e = engine(1, 8, 1);
        let (a, log) = job(&[1], 5);
        let first = e.submit(a).unwrap();
        e.step();
        e.submit(job(&[2], 2).0).unwrap();
        assert_eq!(e.submit(job(&[3], 2).0), Err(Rejected::QueueFull));
        assert_eq!(e.submit(job(&[3], 9).0), Err(Rejected::TooLong));
        assert!(matches!(e.submit(job(&[], 1).0), Err(Rejected::Invalid(_))));
        assert!(matches!(
            e.submit(job(&[1], 0).0),
            Err(Rejected::Invalid(_))
        ));
        assert_eq!(run(&mut e)[0], (first, Ok(Finish::Length)));
        assert_eq!(*log.borrow(), [2, 3, 4, 5, 6]);
    }

    #[test]
    fn an_error_ends_only_its_own_request() {
        let mut e = engine(2, 16, 2);
        let (a, log) = job(&[10], 6);
        let ids = [a, job(&[40], 6).0].map(|j| e.submit(j).unwrap());
        e.runner_mut().fail_on = Some(42);
        let done = run(&mut e);
        assert_eq!(done[0], (ids[1], Err("no more".into())));
        assert_eq!(done[1], (ids[0], Ok(Finish::Length)));
        assert_eq!(log.borrow().len(), 6);
        assert_eq!(e.runner().pool.mapped_pages(), 0);
    }

    #[test]
    fn a_request_fails_when_its_room_is_lost_for_good() {
        let mut e = engine(1, 8, 2);
        // A slot that never comes back, as after a failed wait for the device.
        e.runner_mut().pool.open(1).unwrap();
        let id = e.submit(job(&[1], 2).0).unwrap();
        let events = e.step();
        assert!(matches!(events[..], [Event::Failed { id: i, .. }] if i == id));
        assert!(e.idle());
        assert_eq!(
            e.submit(job(&[1], usize::MAX).0),
            Err(Rejected::TooLong),
            "must not overflow"
        );
    }

    /// A runner that notes which request opened and how, and is otherwise [`Fake`].
    struct Noting {
        fake: Fake,
        opened: Vec<(u64, RequestFlags)>,
    }

    impl Runner for Noting {
        type Session = <Fake as Runner>::Session;
        fn room(&self, tokens: usize) -> std::result::Result<(), Refusal> {
            self.fake.room(tokens)
        }
        fn open(&mut self, _: &[u32], _: Option<usize>, _: usize) -> Result<Opened<Self::Session>> {
            unreachable!("the engine opens through open_request")
        }
        fn open_request(
            &mut self,
            id: u64,
            flags: &RequestFlags,
            prompt: &[u32],
            shared: Option<usize>,
            tokens: usize,
        ) -> Result<Opened<Self::Session>> {
            self.opened.push((id, flags.clone()));
            self.fake.open(prompt, shared, tokens)
        }
        fn read(
            &mut self,
            session: &mut Self::Session,
            rest: &[u32],
            sampling: &Sampling,
            random: &mut Random,
        ) -> Result<Progress> {
            self.fake.read(session, rest, sampling, random)
        }
        fn next(
            &mut self,
            batch: &mut [Next<'_, Self::Session>],
            beside: Duration,
        ) -> Vec<Result<Vec<u32>>> {
            self.fake.next(batch, beside)
        }
        fn close(&mut self, id: u64, session: Self::Session) {
            self.fake.close(id, session);
        }
    }

    fn image(start: usize, rows: u32, cols: u32, id: u8) -> crate::prompt_image::PromptImage {
        use crate::prompt_image::PromptImage;
        let values = rows as usize * cols as usize * crate::prompt_image::IMAGE_VECTOR_WIDTH;
        PromptImage {
            start,
            rows,
            cols,
            id: [id; 32],
            vectors: vec![0u16; values].into(),
        }
    }

    /// The engine refuses images that do not fit their prompt before the request waits, and
    /// changes nothing: the next one gets the id the refused one would have had.
    #[test]
    fn images_that_do_not_fit_the_prompt_are_refused_at_the_door() {
        let mut e = engine(2, 64, 4);
        let prompt: Vec<u32> = (1..=12).collect();
        let mut short = image(0, 1, 1, 9);
        short.vectors = vec![0u16; 5].into();
        let refused = [
            vec![image(10, 2, 2, 1)],
            vec![image(0, 0, 3, 1)],
            vec![image(4, 2, 2, 1), image(6, 1, 1, 2)],
            vec![image(6, 1, 1, 2), image(0, 1, 1, 1)],
            vec![short],
        ];
        let with = |images| RequestFlags {
            images,
            ..RequestFlags::default()
        };
        for images in refused {
            let got = e.submit_with(job(&prompt, 2).0, with(images));
            assert!(matches!(got, Err(Rejected::Invalid(_))), "{got:?}");
        }
        assert_eq!(e.waiting(), 0);
        let fine = vec![image(1, 2, 2, 1), image(6, 1, 3, 2)];
        let id = e.submit_with(job(&prompt, 2).0, with(fine));
        assert_eq!(id, Ok(0));
        assert_eq!(e.submit(job(&prompt, 2).0), Ok(1));
        assert_eq!(run(&mut e).len(), 2);
        // The images reach the runner with their request, and none go with the other.
        assert_eq!(e.runner().images, [vec![[1; 32], [2; 32]], vec![]]);
    }

    /// A runner that knows only [`Runner::open`]: it opens through the default `open_request`.
    struct Textual(Fake);

    impl Runner for Textual {
        type Session = <Fake as Runner>::Session;
        fn room(&self, tokens: usize) -> std::result::Result<(), Refusal> {
            self.0.room(tokens)
        }
        fn open(
            &mut self,
            prompt: &[u32],
            shared: Option<usize>,
            tokens: usize,
        ) -> Result<Opened<Self::Session>> {
            self.0.open(prompt, shared, tokens)
        }
        fn read(
            &mut self,
            session: &mut Self::Session,
            rest: &[u32],
            sampling: &Sampling,
            random: &mut Random,
        ) -> Result<Progress> {
            self.0.read(session, rest, sampling, random)
        }
        fn next(
            &mut self,
            batch: &mut [Next<'_, Self::Session>],
            beside: Duration,
        ) -> Vec<Result<Vec<u32>>> {
            self.0.next(batch, beside)
        }
        fn close(&mut self, id: u64, session: Self::Session) {
            self.0.close(id, session);
        }
    }

    /// A runner that knows nothing of images fails the request that has some, and only that one:
    /// it never reads their tokens as text.
    #[test]
    fn a_runner_without_images_fails_the_request_that_has_some() {
        let mut e = Engine::new(Textual(Fake::new(2, 32)), 4);
        let flags = RequestFlags {
            images: vec![image(0, 1, 1, 1)],
            ..RequestFlags::default()
        };
        let a = e.submit_with(job(&[10, 20], 2).0, flags);
        let b = e.submit(job(&[30], 2).0).unwrap();
        let mut events = Vec::new();
        while !e.idle() {
            events.extend(e.step());
        }
        let failed = |event: &Event| match event {
            Event::Failed { id, error } => Some((*id, error.to_string())),
            _ => None,
        };
        let failed: Vec<_> = events.iter().filter_map(failed).collect();
        let message = "this engine reads no images".to_string();
        assert_eq!(failed, [(a.unwrap(), message)]);
        let done = |event: &Event| matches!(event, Event::Done { id, .. } if *id == b);
        assert!(events.iter().any(done));
        assert_eq!(e.runner().0.opened.len(), 1);
    }

    fn noting() -> Engine<'static, Noting> {
        let runner = Noting {
            fake: Fake::new(2, 32),
            opened: Vec::new(),
        };
        Engine::new(runner, 4)
    }

    #[test]
    fn a_request_that_asks_for_one_card_opens_with_its_id_and_that_wish() {
        let mut e = noting();
        let one = RequestFlags {
            one_card: true,
            ..RequestFlags::default()
        };
        let a = e.submit(job(&[10], 2).0).unwrap();
        let b = e.submit_with(job(&[20], 2).0, one.clone()).unwrap();
        let c = e
            .submit_with(job(&[30], 2).0, RequestFlags::default())
            .unwrap();
        // A request cancelled while it waits never opens.
        let d = e.submit_with(job(&[40], 2).0, one.clone()).unwrap();
        assert!(e.cancel(d));
        while !e.idle() {
            e.step();
        }
        let none = RequestFlags::default();
        assert_eq!(e.runner().opened, [(a, none.clone()), (b, one), (c, none)]);
    }

    /// Every flag of a request reaches the runner as it was given, and a request without flags
    /// opens as [`Engine::submit`] opens it.
    #[test]
    fn the_flags_of_a_request_reach_its_runner_whole() {
        let mut e = noting();
        let flags = [
            RequestFlags::default(),
            RequestFlags {
                no_prefix: true,
                ..RequestFlags::default()
            },
            RequestFlags {
                one_card: true,
                no_prefix: true,
                ..RequestFlags::default()
            },
            RequestFlags {
                poke: Some(RequestPoke::Hang(Duration::from_millis(5))),
                ..RequestFlags::default()
            },
        ];
        let ids: Vec<u64> = flags
            .iter()
            .map(|f| e.submit_with(job(&[10], 1).0, f.clone()).unwrap())
            .collect();
        while !e.idle() {
            e.step();
        }
        let opened: Vec<(u64, RequestFlags)> = ids.into_iter().zip(flags).collect();
        assert_eq!(e.runner().opened, opened);
    }

    /// While the engine holds, no request leaves the queue; those that started read their prompts
    /// and draw on, and new ones are still queued.
    #[test]
    fn while_the_engine_holds_no_request_starts_and_the_others_go_on() {
        let mut e = engine(3, 64, 4);
        e.runner_mut().chunk = 1;
        let (a, log_a) = job(&[10, 11, 12], 6);
        let a = e.submit(a).unwrap();
        // `a` opens and reads its first token of three.
        assert!(matches!(e.step()[..], [Event::Started { id, .. }] if id == a));
        e.set_hold(true);
        let (b, log_b) = job(&[20], 2);
        let b = e.submit(b).unwrap();
        for _ in 0..6 {
            assert!(
                e.step()
                    .iter()
                    .all(|ev| !matches!(ev, Event::Started { .. })),
                "a request started while held"
            );
            assert_eq!(e.waiting(), 1);
        }
        // `a` read the rest of its prompt and drew on.
        assert!(log_a.borrow().len() >= 3, "{:?}", log_a.borrow());
        assert!(log_b.borrow().is_empty());
        e.set_hold(false);
        let mut done = run(&mut e);
        done.sort_by_key(|d| d.0);
        assert_eq!(done, [(a, Ok(Finish::Length)), (b, Ok(Finish::Length))]);
        assert_eq!(*log_b.borrow(), [21, 22]);
        // Held with nothing running, it does nothing at all.
        e.set_hold(true);
        e.submit(job(&[30], 1).0).unwrap();
        assert!(e.step().is_empty() && e.waiting() == 1 && e.running() == 0);
        e.set_hold(false);
        assert_eq!(run(&mut e).len(), 1);
    }

    /// Every session that opened is closed once, whichever way its request ended: an answer to
    /// its length or to its stop token, a failure while it draws, a cancel while its prompt reads
    /// or while it draws. One cancelled while it waits never opened. A model keeps a prompt on its
    /// way until its session closes (`Model::close`), and a front comes back only between prompts:
    /// one that never closed would hold a front back for ever.
    #[test]
    fn every_session_that_opened_is_closed_once_however_its_request_ended() {
        let mut e = engine(4, 64, 8);
        e.runner_mut().chunk = 1;
        e.runner_mut().fail_on = Some(42);
        // To its length; to its stop token (96 draws 97, 98, 99); a failure while it draws.
        let length = e.submit(job(&[10], 3).0).unwrap();
        let stop = e.submit(job(&[95], 9).0).unwrap();
        let failed = e.submit(job(&[40], 6).0).unwrap();
        // Waits behind the others, and is cancelled there.
        let waits = e.submit(job(&[1; 4], 2).0).unwrap();
        let mut started = Vec::new();
        let step = |e: &mut Engine<'_, Fake>, started: &mut Vec<u64>| {
            started.extend(e.step().iter().filter_map(|ev| match ev {
                Event::Started { id, .. } => Some(*id),
                _ => None,
            }));
        };
        assert!(e.cancel(waits));
        while !e.idle() {
            step(&mut e, &mut started);
        }
        // Cancelled while its prompt reads: three tokens read one at a time.
        let reading = e.submit(job(&[1, 2, 3], 4).0).unwrap();
        step(&mut e, &mut started);
        assert_eq!(e.running(), 1);
        assert!(e.cancel(reading));
        // Cancelled while it draws.
        let drawing = e.submit(job(&[20], 8).0).unwrap();
        step(&mut e, &mut started);
        step(&mut e, &mut started);
        assert!(e.cancel(drawing));
        assert!(e.idle());
        let mut closed = e.runner().closed.clone();
        closed.sort_unstable();
        let mut opened = started.clone();
        opened.sort_unstable();
        assert_eq!(opened, [length, stop, failed, reading, drawing]);
        assert_eq!(
            closed, opened,
            "a session that opened did not close, or closed twice"
        );
    }

    const CHUNK: usize = 2048;

    /// An engine for prompts as long as real ones.
    fn long_engine<'a>(slots: usize, pages: u32, order: ReadOrder) -> Engine<'a, Fake> {
        let mut e = Engine::new(Fake::long(slots, pages), 64);
        e.set_read_order(order);
        e
    }

    /// A prompt of `len` tokens that begins with `name`, and an answer of `answer` tokens.
    fn named(name: u32, len: usize, answer: usize) -> (Job<'static>, Log) {
        let mut prompt = vec![0; len];
        prompt[0] = name;
        job(&prompt, answer)
    }

    /// Runs until nothing is left. The names of the prompts in the order they opened.
    fn opened(e: &mut Engine<'_, Fake>) -> Vec<u32> {
        run(e);
        e.runner()
            .opened
            .iter()
            .map(|(prompt, _)| prompt[0])
            .collect()
    }

    /// While a prompt is read, a long and a short one come. The one that is read goes on to its
    /// end; then the short one is read. The answers are those of the order of arrival, and with one
    /// that waits there is nothing to choose.
    #[test]
    fn a_short_prompt_that_waits_is_read_before_a_long_one() {
        let mut answers = Vec::new();
        for (order, want) in [
            (ReadOrder::Arrival, [100, 200, 300]),
            (ReadOrder::Short, [100, 300, 200]),
        ] {
            let mut e = long_engine(4, 1000, order);
            let jobs = [
                named(100, 5 * CHUNK, 4),
                named(200, 86_354, 4),
                named(300, 3000, 4),
            ];
            let mut logs = Vec::new();
            for (i, (job, log)) in jobs.into_iter().enumerate() {
                e.submit(job).unwrap();
                logs.push(log);
                if i == 0 {
                    e.step();
                }
            }
            // Four more chunks of the first, and nobody else has started.
            for _ in 0..4 {
                assert_eq!((e.running(), e.waiting()), (1, 2));
                assert!(logs[0].borrow().is_empty());
                assert!(e.step().is_empty());
            }
            assert_eq!(logs[0].borrow().len(), 1);
            assert_eq!(opened(&mut e), want, "{order:?}");
            answers.push(logs.iter().map(|l| l.borrow().clone()).collect::<Vec<_>>());
            let ahead = u64::from(order == ReadOrder::Short);
            assert_eq!(e.passes().ahead, ahead);
            assert_eq!(e.passes().longest > Duration::ZERO, ahead == 1);
        }
        assert_eq!(answers[0], answers[1]);
        assert!(answers[0].iter().all(|answer| answer.len() == 4));
        let mut e = long_engine(4, 1000, ReadOrder::Short);
        for name in [1, 2, 3] {
            e.submit(named(name, 3000, 1).0).unwrap();
            assert_eq!(e.waiting(), 1);
            run(&mut e);
        }
        assert_eq!(e.passes(), Passes::default());
    }

    /// Short prompts without end: the long one is held up by a quarter of its own reading, and by 16
    /// chunks however long it is.
    #[test]
    fn a_long_prompt_is_read_in_time_however_many_short_ones_come() {
        for (long, short, most) in [
            (86_354, 3000, 10),
            (86_354, 10, 10),
            (86_354, 5 * CHUNK, 10),
            (260_000, 3000, 16),
            (260_000, 10, 16),
            (16_000, 3000, 2),
            (4 * CHUNK, 10, 1),
            (3 * CHUNK, 10, 0),
        ] {
            let mut e = long_engine(4, 1000, ReadOrder::Short);
            e.submit(named(1, 2 * CHUNK, 1).0).unwrap();
            e.step();
            let id = e.submit(named(2, long, 1).0).unwrap();
            let mut waited = 0;
            // One more chunk of the first prompt, then those that go ahead.
            loop {
                while e.waiting() < 6 {
                    e.submit(named(3, short, 1).0).unwrap();
                }
                let events = e.step();
                let started =
                    |event: &Event| matches!(event, Event::Started { id: i, .. } if *i == id);
                if events.iter().any(started) {
                    break;
                }
                waited += 1;
                assert!(waited < 100, "{long} beside {short}: never read");
            }
            let chunks = short.div_ceil(CHUNK);
            assert_eq!(waited - 1, most / chunks * chunks, "{long} beside {short}");
            assert_eq!(e.passes().ahead as usize, most / chunks);
        }
    }

    /// Who is passed keeps the room it would have had: while the model has none for both, they
    /// open in the order they came.
    #[test]
    fn nobody_is_passed_by_one_that_takes_its_room() {
        // Slots, pages, and whether the short one may go ahead. The first holds 6 pages, the long
        // one needs 43 and the short one 2.
        for (slots, pages, ahead) in [(3, 51, true), (3, 50, false), (2, 1000, false)] {
            let mut e = long_engine(slots, pages, ReadOrder::Short);
            for (name, len) in [(1, 5 * CHUNK), (2, 86_354), (3, 3000)] {
                e.submit(named(name, len, 90).0).unwrap();
            }
            let want = if ahead { [1, 3, 2] } else { [1, 2, 3] };
            assert_eq!(opened(&mut e), want, "{slots} slots, {pages} pages");
        }
        // The long one has no room yet. The short one has, and does not take it.
        let mut e = long_engine(3, 47, ReadOrder::Short);
        for (name, len) in [(1, 5 * CHUNK), (2, 86_354), (3, 3000)] {
            e.submit(named(name, len, 90).0).unwrap();
        }
        for _ in 0..20 {
            e.step();
        }
        assert_eq!((e.running(), e.waiting()), (1, 2));
        // Once there is room for both it goes ahead.
        assert_eq!(opened(&mut e), [1, 3, 2]);
    }

    #[test]
    fn cancels_leave_the_order_right() {
        let start = || {
            let mut e = long_engine(4, 1000, ReadOrder::Short);
            let ids = [(1, 2 * CHUNK), (2, 86_354), (3, 3000), (4, 4000)]
                .map(|(name, len)| e.submit(named(name, len, 2).0).unwrap());
            e.step();
            (e, ids)
        };
        let (mut e, _) = start();
        assert_eq!(opened(&mut e), [1, 3, 4, 2]);
        assert_eq!(e.passes().ahead, 2);
        // The long one that waits: nobody is passed.
        let (mut e, ids) = start();
        assert!(e.cancel(ids[1]));
        assert_eq!(opened(&mut e), [1, 3, 4]);
        assert_eq!(e.passes(), Passes::default());
        // A short one that waits.
        let (mut e, ids) = start();
        assert!(e.cancel(ids[2]));
        assert_eq!(opened(&mut e), [1, 4, 2]);
        // The long one after it was passed.
        let (mut e, ids) = start();
        e.step();
        e.step();
        assert_eq!((e.running(), e.passes().ahead), (1, 1));
        assert!(e.cancel(ids[1]));
        assert_eq!(opened(&mut e), [1, 3, 4]);
        // The one that went ahead, in the middle of its prompt: the time until then counts.
        let (mut e, ids) = start();
        e.step();
        e.step();
        std::thread::sleep(Duration::from_millis(3));
        assert!(e.cancel(ids[2]));
        assert!(e.passes().longest >= Duration::from_millis(3));
        assert!(e.ahead.is_none());
        assert_eq!(opened(&mut e), [1, 3, 4, 2]);
        assert_eq!(e.runner().pool.reserved_pages(), 0);
    }

    /// A long prompt whose start is kept is short when little is left of it, unless it asked for a
    /// reading from the start.
    #[test]
    fn a_restored_prompt_counts_what_is_left_of_it() {
        let known = 98 * CHUNK;
        for (no_prefix, want) in [(false, [1, 3, 2]), (true, [1, 2, 3])] {
            let mut e = long_engine(4, 1000, ReadOrder::Short);
            e.runner_mut().restores = vec![(3, known)];
            e.submit(named(1, 2 * CHUNK, 1).0).unwrap();
            e.submit(named(2, 86_354, 1).0).unwrap();
            let flags = RequestFlags {
                no_prefix,
                ..RequestFlags::default()
            };
            e.submit_with(named(3, known + 3000, 1).0, flags).unwrap();
            assert_eq!(opened(&mut e), want);
        }
    }

    /// A short prompt with a guide goes ahead with its own guide. One whose guide fails before its
    /// first read leaves nothing behind for those that it passed.
    #[test]
    fn a_prompt_with_a_guide_goes_ahead_and_may_fail_there() {
        for (script, ended) in [(&[&[7][..], &[8]][..], true), (&[], false)] {
            let mut e = long_engine(4, 1000, ReadOrder::Short);
            e.runner_mut().steers = true;
            e.submit(named(1, 2 * CHUNK, 1).0).unwrap();
            let long = e.submit(named(2, 86_354, 1).0).unwrap();
            let (short, log) = named(3, 3000, 2);
            let short = e.submit_guided(short, alone(), guide(script).0).unwrap();
            let mut done = run(&mut e);
            done.sort_by_key(|d| d.0);
            assert_eq!(done[1], (long, Ok(Finish::Length)));
            assert_eq!((done[2].0, done[2].1.is_ok()), (short, ended));
            assert_eq!(*log.borrow(), if ended { vec![7, 8] } else { vec![] });
            let order: Vec<u32> = e.runner().opened.iter().map(|(p, _)| p[0]).collect();
            assert_eq!(order, [1, 3, 2]);
            assert_eq!(e.passes().ahead, 1);
            assert!(e.ahead.is_none(), "a request that is gone is still ahead");
            assert_eq!(e.runner().pool.mapped_pages(), 0);
        }
    }

    /// A prompt with an image goes ahead as any other, with its own image, and is passed as any
    /// other.
    #[test]
    fn prompts_with_images_pass_and_are_passed() {
        let with = |id| RequestFlags {
            images: vec![image(1, 2, 2, id)],
            ..RequestFlags::default()
        };
        let mut e = long_engine(4, 1000, ReadOrder::Short);
        e.submit(named(1, 2 * CHUNK, 1).0).unwrap();
        e.submit_with(named(2, 86_354, 1).0, with(2)).unwrap();
        e.submit_with(named(3, 3522, 1).0, with(3)).unwrap();
        e.submit(named(4, 3000, 1).0).unwrap();
        assert_eq!(opened(&mut e), [1, 3, 4, 2]);
        assert_eq!(
            e.runner().images,
            [vec![], vec![[3; 32]], vec![], vec![[2; 32]]]
        );
    }

    /// What a runner cannot say, the engine does not guess: one that knows only [`Runner::room`]
    /// reads in the order of arrival.
    #[test]
    fn a_runner_that_knows_only_its_room_reads_as_they_came() {
        let mut e = Engine::new(Textual(Fake::long(4, 1000)), 8);
        e.set_read_order(ReadOrder::Short);
        for (name, len) in [(1, 2 * CHUNK), (2, 86_354), (3, 3000)] {
            e.submit(named(name, len, 1).0).unwrap();
        }
        while !e.idle() {
            e.step();
        }
        let names = e.runner().0.opened.iter().map(|(prompt, _)| prompt[0]);
        assert_eq!(names.collect::<Vec<_>>(), [1, 2, 3]);
    }

    /// A runner over a store of kept prefixes alone: it reads chunks, and saves what it read.
    struct Keeping {
        store: crate::prefix::PrefixStore,
        /// The name of every prompt that opened, and the blocks that were kept of it.
        opened: Vec<(u32, usize)>,
    }

    const BLOCK_BYTES: usize = 64;

    impl Keeping {
        fn save(&mut self, prompt: &[u32]) {
            use crate::prefix::Block;
            let mut p = self.store.begin(prompt);
            let blocks = (prompt.len() - 1) / CHUNK;
            for i in self.store.missing(&mut p)..blocks {
                let block = std::sync::Arc::new(Block::new(vec![vec![0; BLOCK_BYTES]]));
                self.store.put_block(&mut p, i, block);
            }
            self.store
                .put_snapshot(&mut p, blocks * CHUNK, vec![0; BLOCK_BYTES]);
            self.store.end(p);
        }
    }

    impl Runner for Keeping {
        /// The prompt, what was kept of it, and the tokens read.
        type Session = (Vec<u32>, usize, usize);
        fn room(&self, _: usize) -> std::result::Result<(), Refusal> {
            Ok(())
        }
        fn fit(&self, tokens: &[usize]) -> usize {
            tokens.len().min(4)
        }
        fn known(&mut self, prompt: &[u32], _: &RequestFlags) -> usize {
            self.store.known(prompt, false, &[])
        }
        fn pass(&mut self, next: Prompt<'_>, passed: &[Prompt<'_>]) -> bool {
            let passed: Vec<_> = passed.iter().map(|p| (p.0, false, &[][..])).collect();
            let next = (next.0, false, &[][..]);
            self.store.hold(&next, &passed, BLOCK_BYTES, BLOCK_BYTES)
        }
        fn open(
            &mut self,
            prompt: &[u32],
            _: Option<usize>,
            _: usize,
        ) -> Result<Opened<Self::Session>> {
            let mut p = self.store.begin(prompt);
            let cached = self.store.find(&mut p).map_or(0, |hit| hit.tokens);
            self.store.end(p);
            self.opened.push((prompt[0], cached / CHUNK));
            let session = (prompt.to_vec(), cached, 0);
            Ok(Opened { session, cached })
        }
        fn read(
            &mut self,
            (prompt, cached, read): &mut Self::Session,
            rest: &[u32],
            _: &Sampling,
            _: &mut Random,
        ) -> Result<Progress> {
            let n = match read < cached {
                true => *cached,
                false => rest.len().min(CHUNK),
            };
            *read += n;
            if *read < prompt.len() {
                return Ok(Progress::Read(n));
            }
            self.save(prompt);
            Ok(Progress::Drawn(1))
        }
        fn next(
            &mut self,
            batch: &mut [Next<'_, Self::Session>],
            _: Duration,
        ) -> Vec<Result<Vec<u32>>> {
            batch.iter().map(|_| Ok(vec![1])).collect()
        }
    }

    /// A store that is full, as after a day, and an agent whose long prompt was used longest ago of
    /// all in it. Short prompts go ahead of it, and what is kept of it stays (once it went, and
    /// 200K were read from the start). Where it cannot stay, nobody goes ahead.
    #[test]
    fn a_prompt_that_is_passed_keeps_what_is_kept_of_it() {
        let named = |name: u32, chunks: usize, more: usize| {
            let mut prompt = vec![name; chunks * CHUNK + more];
            prompt[1] = 7;
            prompt
        };
        // What the store has room for beside what fills it, and what fills it: the agent, another
        // prompt of 40 blocks or none, and a later turn that branched off the agent's.
        for (other, branch, want) in [
            (true, false, vec![(1, 0), (3, 0), (4, 0), (2, 98)]),
            (false, false, vec![(1, 0), (2, 98), (3, 0), (4, 0)]),
            (true, true, vec![(1, 0), (3, 0), (4, 0), (2, 98)]),
        ] {
            let agent = named(2, 98, 1);
            let mut runner = Keeping {
                store: crate::prefix::PrefixStore::with_cap("f", "m", usize::MAX),
                opened: Vec::new(),
            };
            runner.save(&agent);
            if branch {
                let mut turn = agent.clone();
                turn.extend(vec![8; 2 * CHUNK]);
                runner.save(&turn);
            }
            if other {
                runner.save(&named(9, 40, 1));
            }
            // Every block and snapshot is used after those of the agent.
            runner
                .store
                .set_cap(runner.store.stats().bytes + 2 * BLOCK_BYTES);
            let mut e = Engine::new(runner, 64);
            e.set_read_order(ReadOrder::Short);
            let mut waiter = agent.clone();
            // Another turn than the branch, of 8 chunks and more.
            waiter.extend(vec![5; 16 * CHUNK]);
            let prompts = [
                named(1, 0, 1000),
                waiter,
                named(3, 1, 900),
                named(4, 1, 900),
            ];
            for prompt in prompts {
                e.submit(job(&prompt, 1).0).unwrap();
            }
            while !e.idle() {
                e.step();
            }
            assert_eq!(e.runner().opened, want, "other {other}, branch {branch}");
        }
    }

    /// Several answers of one prompt (`n` of the server) are as many requests that wait. The first
    /// is charged to whom it passes by its whole length and the others by what is left to read,
    /// all of them within the one bound, and each of the others finds what the first one kept.
    #[test]
    fn several_answers_of_a_prompt_wait_as_any_others() {
        let prompt = |name: u32, chunks: usize| vec![name; chunks * CHUNK + 1];
        // The long one came first, then three answers of 2, then a short one.
        for (order, long, want) in [
            // It can lose 16 chunks: 9 for the first answer, 1.5 for each other, 1 for the short.
            (
                ReadOrder::Short,
                98,
                [(2, 0), (2, 8), (2, 8), (3, 0), (1, 0)],
            ),
            // It can lose 10.25, so the second answer does not pass it any more. Nor does the
            // short one pass answers that have little left to read.
            (
                ReadOrder::Short,
                40,
                [(2, 0), (1, 0), (2, 8), (2, 8), (3, 0)],
            ),
            // Too short to be passed by them at all. The short one is one of the first four now, and
            // an answer that has all to read can lose a chunk to it as any prompt of its length.
            (
                ReadOrder::Short,
                20,
                [(1, 0), (3, 0), (2, 0), (2, 8), (2, 8)],
            ),
            (
                ReadOrder::Arrival,
                98,
                [(1, 0), (2, 0), (2, 8), (2, 8), (3, 0)],
            ),
        ] {
            let runner = Keeping {
                store: crate::prefix::PrefixStore::with_cap("f", "m", usize::MAX),
                opened: Vec::new(),
            };
            let mut e = Engine::new(runner, 64);
            e.set_read_order(order);
            for (name, chunks) in [(1, long), (2, 8), (2, 8), (2, 8), (3, 0)] {
                e.submit(job(&prompt(name, chunks), 3).0).unwrap();
            }
            let bound = order::bound(order::cost(long * CHUNK + 1, 0));
            while !e.idle() {
                e.step();
                for w in e.waiting.iter().filter(|w| w.job.prompt[0] == 1) {
                    assert!(w.lost <= bound, "{} of {bound}", w.lost);
                }
            }
            assert_eq!(e.runner().opened, want, "{order:?} {long}");
        }
    }

    #[test]
    fn a_thousand_requests_leave_no_page_behind() {
        let mut e = engine(3, 20, 4);
        let mut rejected = 0;
        let mut accepted = Vec::new();
        for i in 0..1000u32 {
            loop {
                match e.submit(job(&vec![1; 1 + i as usize % 5], 1 + i as usize % 7).0) {
                    Ok(id) => {
                        accepted.push(id);
                        break;
                    }
                    Err(Rejected::QueueFull) => rejected += 1,
                    Err(other) => panic!("{other:?}"),
                }
                e.step();
            }
            if i % 7 == 3 {
                // One waiting, or one running that already holds pages.
                let id = accepted[accepted.len() - 1 - i as usize % 5];
                e.cancel(id);
            }
        }
        run(&mut e);
        let pool = &e.runner().pool;
        assert!(rejected > 0 && pool.peak_mapped_pages() > 10);
        assert_eq!((pool.mapped_pages(), pool.reserved_pages()), (0, 0));
        assert_eq!(pool.open_sessions(), 0);
        let mut closed = e.runner().closed.clone();
        closed.sort_unstable();
        assert!(closed.windows(2).all(|w| w[0] < w[1]), "closed twice");
        assert!(!e.cancel(accepted[0]));
    }
}
