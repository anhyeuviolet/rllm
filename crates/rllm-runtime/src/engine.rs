//! Several requests over one model: a bounded queue, admission, and cancelling.
//!
//! Requests wait in the order they came. While the model has no room for the first of them, nobody
//! starts: a later, shorter request never takes room that an earlier one waits for. Each
//! [`Engine::step`] draws the next slice of every request that is past its prompt, all in one step
//! of the model, then reads one chunk of one prompt. So a long prompt holds the others up by one
//! chunk per slice, but for the further rounds below.
//!
//! A request starts when its reading does, and only then has a slot and KV. Of those at the front of
//! the queue that have room all together, a short prompt may be read ahead of longer ones, which
//! are held up so by a bounded time ([`order`]).
//!
//! One prompt is read at a time, and it is read to its end, but for this: with
//! [`ReadOrder::Between`] and a model that can do it, a short prompt may start between two chunks
//! of a long one, within the same bound. It is read until it draws, and then the long one goes on.
//! There is never more than one such prompt, so at most two are on their way.
//!
//! With one slice per chunk of the long prompt the answer to the short one would be slow. So for its
//! first tokens it may draw further rounds before the next chunk of the long one
//! ([`Engine::set_between_answer_tokens`]). The others that draw wait for these rounds, and so does
//! the long prompt, by a bounded time. None comes while another short prompt is read between, which
//! would wait for its first token. Each is a call of [`Engine::step`] of its own.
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
use order::Place;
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
    /// The prompt is read between two chunks of another. Not for a client to ask: the engine sets
    /// it when the request opens, whatever it was before. Such a prompt reads on the main card alone,
    /// as the second one is still at work for the other.
    pub between: bool,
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

/// Which round of draws a call of [`Runner::next`] is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Round {
    /// Of every request that is past its prompt. So long took the chunk of a prompt that was read
    /// since the last such round, or zero. The card may still be at work on that chunk.
    First(Duration),
    /// A further one before the next chunk ([`Engine::set_between_answer_tokens`]). Nothing was read
    /// since the round before it, so it has the card to itself.
    Further,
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
    /// `flags`. The order of reading goes by it, and what a prompt that goes ahead is charged to
    /// those it passes: a guess that is too high lets one go ahead that holds them up for longer than
    /// they should be. For a prompt between two chunks of another, [`Opened::cached`] then corrects
    /// what is charged, not that it went.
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
    /// Whether this runner can read a whole prompt between two chunks of another one that is on its
    /// way ([`ReadOrder::Between`]). If not, no prompt opens while another is being read. Asked
    /// before every chunk that somebody waits behind, so a runner may change its answer: a prompt
    /// that is already between goes on in any case.
    fn between(&self) -> bool {
        false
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
    /// least one token and fits into the room its session opened with. `round` says how long the
    /// chunk of a prompt took that was read before it: a model that drafts weighs its rounds
    /// against it.
    fn next(
        &mut self,
        batch: &mut [Next<'_, Self::Session>],
        round: Round,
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
    fn between(&self) -> bool {
        Model::reads_between(self)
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
    /// `off`. So does `between`, which counts for `between` unless `one_card` is there too.
    ///
    /// `no_prefix` opens a session without a plan of the kept prefixes, as the warm-up of the server
    /// does: it restores nothing, saves nothing, and the kept prefixes do not count it. `no_drafts`
    /// opens it without the MTP layer behind it, if one is attached. The fault of a test is the
    /// server's to set before this, but for one of the MTP layer, which needs the session.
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
        } else if flags.between {
            opened.session.set_between();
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
    fn next(&mut self, batch: &mut [Next<'_, Session>], round: Round) -> Vec<Result<Vec<u32>>> {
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
        Model::step_governed(self, &mut feeds, round)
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
    /// Its prompt was read between two chunks of another.
    between: bool,
    job: Job<'a>,
    session: S,
    random: Random,
    last: u32,
    /// Tokens of the prompt read so far.
    read: usize,
    /// As [`Opened::cached`].
    cached: usize,
    /// What its prompt cost when it opened, as [`order::cost`] counts.
    cost: usize,
    /// As in [`Waiting`]: what it lost there, and since then to prompts read between its chunks.
    lost: usize,
    /// What the further rounds before its chunks cost it, which is not in `lost`: who may go between
    /// does not depend on it ([`order::further`]).
    further: usize,
    held_up: Duration,
    /// None before the whole prompt is read.
    drawn: usize,
    /// What its drafts showed so far.
    text: Text,
    /// Says before every draw what it has to heed.
    guide: Option<Box<dyn Guide + 'a>>,
    /// How many tokens it may draw until its guide is asked again. All of them without one.
    room: usize,
}

impl<S> Running<'_, S> {
    /// Whether it draws in a further round, if the first `tokens` tokens of an answer may.
    fn goes_ahead(&self, tokens: usize) -> bool {
        self.between && (1..tokens).contains(&self.drawn)
    }
}

/// What the next call of [`Engine::step`] begins with.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
enum Due {
    /// The round of all that draw.
    #[default]
    First,
    /// A further round, if one may still come. After it more may follow only if it took less than
    /// this, which is what the first round took less the further ones since.
    Further(Duration),
    /// The chunk that waited for those rounds.
    Chunk,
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
    /// The request whose prompt is read ahead of some that came before it and wait.
    ahead: Option<u64>,
    /// The request whose prompt is read between two chunks of another, until it draws. The other
    /// may be `ahead` meanwhile. Stays until then if the other is cancelled.
    between: Option<u64>,
    /// The last look for a prompt that may go between found none, and nothing happened since that
    /// can change that ([`Engine::next_between`]).
    nobody: bool,
    /// Up to when the time that prompts are held up is counted ([`Engine::count_held_up`]).
    counted: Instant,
    passes: Passes,
    /// As [`Engine::set_between_answer_tokens`].
    between_answer: usize,
    due: Due,
    /// What the guides may still take in this call of [`Engine::step`].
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
            between: None,
            nobody: false,
            counted: Instant::now(),
            passes: Passes::default(),
            between_answer: 0,
            due: Due::First,
            work: 0,
        }
    }

    /// In which order the prompts that wait are read from now on. At first in that of arrival.
    pub fn set_read_order(&mut self, order: ReadOrder) {
        self.order = order;
        self.nobody = false;
    }

    /// A request whose prompt was read between two chunks of another draws further rounds before the
    /// next chunk, until its answer has so many tokens: one in any case, and more while they take
    /// less than the round of all before them did. None before a chunk of a prompt that is itself
    /// read between. What they may cost the prompt that waits for them is bounded ([`order`]). At
    /// first 0: one round a chunk for everyone.
    pub fn set_between_answer_tokens(&mut self, tokens: usize) {
        self.between_answer = tokens;
    }

    /// What prompts that went ahead of others did so far.
    pub fn passes(&self) -> Passes {
        self.passes
    }

    /// While `hold`, no request leaves the queue: those that started read and draw on, and new
    /// ones are still taken into the queue. For a front that comes back, which may only attach and
    /// warm up once no prompt is on its way.
    pub fn set_hold(&mut self, hold: bool) {
        self.nobody &= self.hold == hold;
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
        let flags = RequestFlags {
            between: false,
            ..flags
        };
        self.nobody = false;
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
            self.nobody = false;
            return true;
        }
        let Some(i) = self.running.iter().position(|r| r.id == id) else {
            return false;
        };
        // While it is still there: if it was held up itself, that counts too.
        if self.running[i].drawn == 0 {
            self.no_longer_ahead(id);
        }
        let r = self.running.remove(i);
        self.runner.close(r.id, r.session);
        self.nobody = false;
        true
    }

    /// Advances every request: draws a round of all that are past their prompt, then reads a chunk.
    /// Where further rounds come before that chunk ([`Engine::set_between_answer_tokens`]), this
    /// call ends after the round of all, each of the next ones is one further round, and the one
    /// after those reads the chunk. So the caller has its turn after every round. An error ends only
    /// the request it belongs to.
    pub fn step(&mut self) -> Vec<Event> {
        let mut events = Vec::new();
        // Also where this call only reads: a prompt that opens in it asks its guide.
        self.work = WORK;
        match std::mem::take(&mut self.due) {
            Due::First => {
                // A prompt that is read now is likely read in the next step too.
                let beside = std::mem::take(&mut self.read_time);
                let took = self.draw(Round::First(beside), &mut events);
                if self.further().is_some() {
                    self.due = Due::Further(took);
                    return events;
                }
            }
            Due::Further(left) => {
                if let Some((i, cost)) = self.further() {
                    self.running[i].further = cost;
                    self.passes.further += 1;
                    let took = self.draw(Round::Further, &mut events);
                    self.due = match took < left {
                        true => Due::Further(left - took),
                        false => Due::Chunk,
                    };
                    return events;
                }
            }
            Due::Chunk => {}
        }
        // One chunk of one prompt. The one between is read until it draws, then the other goes on.
        match (self.unread(true), self.unread(false)) {
            (Some(i), _) => self.read(i, &mut events),
            (None, Some(i)) => {
                // One that ends before its first read has not used the step.
                let next = self.next_between(i);
                if !next.is_some_and(|(at, cost)| self.open(at, cost, Some(i), &mut events)) {
                    self.read(i, &mut events);
                }
            }
            (None, None) => self.start(&mut events),
        }
        events
    }

    /// The request whose prompt is on its way: the one that is read `between` two chunks of another,
    /// or the other.
    fn unread(&self, between: bool) -> Option<usize> {
        let mut running = self.running.iter();
        running.position(|r| r.drawn == 0 && (Some(r.id) == self.between) == between)
    }

    /// Whether a further round may come now: the request whose prompt waits for it, and what such
    /// rounds cost that prompt with this one. None if there is no such prompt, nobody to draw, or if
    /// it can lose no more. Nor while another prompt is read between: that one would wait for its
    /// first token, and nobody is charged for that.
    fn further(&self) -> Option<(usize, usize)> {
        let mut running = self.running.iter();
        if !running.any(|r| r.goes_ahead(self.between_answer)) || self.unread(true).is_some() {
            return None;
        }
        let i = self.unread(false)?;
        let r = &self.running[i];
        Some((i, order::further(r.cost, r.further)?))
    }

    /// Draws a round, and says how long that took.
    fn draw(&mut self, round: Round, events: &mut Vec<Event>) -> Duration {
        let started = Instant::now();
        let tokens = self.between_answer;
        let draws = |r: &Running<'_, R::Session>| match round {
            Round::First(_) => r.drawn > 0,
            Round::Further => r.goes_ahead(tokens),
        };
        // One whose guide fails does not draw. Each that has work to do may take its share of it and
        // what those before it left of theirs.
        let works = |r: &Running<'_, _>| r.guide.as_ref().is_some_and(|guide| guide.works());
        let mut behind = (self.running.iter())
            .filter(|r| draws(r) && works(r))
            .count();
        let share = WORK / behind.max(1);
        for i in (0..self.running.len()).rev() {
            let r = &self.running[i];
            if !draws(r) || r.guide.is_none() {
                continue;
            }
            behind -= usize::from(works(r));
            if let Err(e) = self.guide(i, share * behind) {
                self.end(i, Err(e), events);
            }
        }
        let mut ids = Vec::new();
        let mut batch: Vec<_> = self
            .running
            .iter_mut()
            .filter(|r| draws(r))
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
            drawn.extend(self.runner.next(part, round));
        }
        debug_assert_eq!(drawn.len(), ids.len());
        for (id, drawn) in ids.into_iter().zip(drawn) {
            let found = self.running.iter().position(|r| r.id == id);
            let i = found.expect("only this loop ends requests");
            match drawn.and_then(|slice| take(&mut self.running[i], &slice)) {
                Ok(None) => {}
                ended => self.end(i, ended, events),
            }
        }
        started.elapsed()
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
        self.count_held_up(Instant::now());
        self.ahead.take_if(|ahead| *ahead == id);
        self.between.take_if(|between| *between == id);
    }

    /// Adds the time from the last call until `now` to everyone who was held up in it. Called
    /// before `ahead` or `between` changes, so each stretch of time counts once for each of them,
    /// also where a prompt is read between the chunks of one that is itself ahead of others.
    fn count_held_up(&mut self, now: Instant) {
        let took = now.saturating_duration_since(self.counted);
        self.counted = now;
        // Those that wait and came before one of the two. The queue is in the order of the ids.
        let last = self.ahead.max(self.between);
        let waiting = (self.waiting.iter_mut())
            .take_while(|w| last.is_some_and(|last| w.id < last))
            .map(|w| &mut w.held_up);
        // The one that stands still while another is read between its chunks.
        let still = (self.running.iter_mut())
            .find(|r| r.drawn == 0 && self.between.is_some_and(|between| r.id != between))
            .map(|r| &mut r.held_up);
        for held_up in waiting.chain(still) {
            *held_up += took;
            self.passes.longest = self.passes.longest.max(*held_up);
        }
    }

    /// How many of the first that wait have room now all together. Only among these another than the
    /// first may be read, so that it takes no room from those before it.
    fn fit(&self) -> usize {
        let positions: Vec<usize> = self.waiting.iter().map(|w| w.job.positions()).collect();
        self.runner.fit(&positions)
    }

    /// The first `fit` that wait, for [`order::next`].
    fn places(&mut self, fit: usize) -> Vec<Place> {
        (self.waiting.iter().take(fit))
            .map(|w| {
                let known = self.runner.known(&w.job.prompt, &w.flags);
                Place::waiting(order::cost(w.job.prompt.len(), known), w.lost)
            })
            .collect()
    }

    /// Whether request `at` of the queue may go ahead of those before it, by [`Runner::pass`].
    fn pass(&mut self, at: usize) -> bool {
        let prompts: Vec<Prompt<'_>> = (self.waiting.iter().take(at + 1))
            .map(|w| (&w.job.prompt[..], &w.flags))
            .collect();
        at == 0 || self.runner.pass(prompts[at], &prompts[..at])
    }

    /// The place in the queue of the request that is read next, and what its reading costs.
    fn next_waiting(&mut self) -> (usize, usize) {
        if self.order == ReadOrder::Arrival || self.waiting.len() < 2 {
            return (0, 0);
        }
        let fit = self.fit();
        if fit < 2 {
            return (0, 0);
        }
        let row = self.places(fit);
        let at = order::next(&row);
        match self.pass(at) {
            true => (at, row[at].cost),
            false => (0, 0),
        }
    }

    /// The place in the queue of a request that is read now, before the next chunk of request `i`,
    /// and what its reading costs. None if request `i` goes on.
    ///
    /// To look is not free: the runner may have to wait for the card to say what it knows. So once
    /// nobody was found it looks again only after a request came, opened, ended or was cancelled, or
    /// the hold changed. Without that nobody gets in: what is left of request `i` only shrinks, and
    /// what it and the others can lose does not grow. Only the store may keep more of one that waits
    /// than before, by what request `i` itself saves. That is left out: such a prompt goes between
    /// after the next of those events, or is read once request `i` is.
    fn next_between(&mut self, i: usize) -> Option<(usize, usize)> {
        let may = self.order == ReadOrder::Between && !self.hold && !self.waiting.is_empty();
        if !may || self.nobody || !self.runner.between() {
            return None;
        }
        let r = &self.running[i];
        let left = r.job.prompt.len() - r.read;
        let left = order::cost(left, r.cached.saturating_sub(r.read));
        let reading = Place::reading(r.cost, left, r.lost);
        // Then there is no need to look at those that wait.
        if !reading.yields() {
            return None;
        }
        let mut row = vec![reading];
        let fit = self.fit();
        row.extend(self.places(fit));
        // If the best one may not pass those before it, the first may still go, which passes nobody
        // that waits. Those that request `i` passed itself take four times as long as it, so none
        // of them goes between. They stay before whoever does and are on its list too, so what is
        // kept for them stays.
        let mut tries = vec![order::next(&row), order::next(&row[..row.len().min(2)])];
        tries.dedup();
        for place in tries {
            let Some(at) = place.checked_sub(1) else {
                break;
            };
            let positions = self.waiting[at].job.positions();
            if self.runner.room(positions).is_ok() && self.pass(at) {
                return Some((at, row[place].cost));
            }
        }
        self.nobody = true;
        None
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
        if let Err(why) = room {
            let id = self.waiting.remove(at).expect("one of the queue").id;
            let what =
                format!("no memory for {positions} tokens ({why:?}) and nothing to wait for");
            let error = RuntimeError::Invalid(what);
            events.push(Event::Failed { id, error });
            return;
        }
        self.open(at, cost, None, events);
    }

    /// Opens request `at` of the queue, whose reading costs `cost`, and reads its first chunk. With
    /// `reading` it goes between two chunks of that running request. False if it read nothing: it
    /// failed before that.
    fn open(
        &mut self,
        at: usize,
        cost: usize,
        reading: Option<usize>,
        events: &mut Vec<Event>,
    ) -> bool {
        let since = Instant::now();
        self.nobody = false;
        let next = self.waiting.remove(at).expect("one of the queue");
        let Waiting {
            id,
            job,
            mut flags,
            lost,
            held_up,
            guide,
        } = next;
        flags.between = reading.is_some();
        let positions = job.positions();
        let opened = self
            .runner
            .open_request(id, &flags, &job.prompt, job.shared, positions);
        let opened = match opened {
            Ok(opened) => opened,
            Err(error) => {
                events.push(Event::Failed { id, error });
                return false;
            }
        };
        self.count_held_up(since);
        let cached = opened.cached;
        let own = order::cost(job.prompt.len(), cached);
        // Less may have come back than was said. Then those that stand still for it are charged what
        // it reads, or prompt after prompt could go far past what they can take.
        let cost = match reading {
            Some(_) => cost.max(own),
            None => cost,
        };
        if at > 0 {
            self.waiting
                .iter_mut()
                .take(at)
                .for_each(|w| w.lost += cost);
            self.passes.ahead += 1;
        }
        if let Some(i) = reading {
            self.running[i].lost += cost;
            self.passes.between += 1;
            self.between = Some(id);
        } else if at > 0 {
            self.ahead = Some(id);
        }
        events.push(Event::Started { id, cached });
        let random = Random::new(job.seed);
        self.running.push(Running {
            id,
            between: reading.is_some(),
            job,
            session: opened.session,
            random,
            last: 0,
            read: 0,
            cached,
            cost: own,
            lost,
            further: 0,
            held_up,
            drawn: 0,
            text: Text::default(),
            guide,
            room: usize::MAX,
        });
        let i = self.running.len() - 1;
        // Before the first read, which may draw already.
        match self.guide(i, 0) {
            Ok(()) => {
                self.read(i, events);
                true
            }
            Err(e) => {
                self.end(i, Err(e), events);
                self.no_longer_ahead(id);
                false
            }
        }
    }

    fn end(&mut self, i: usize, ended: Result<Option<Finish>>, events: &mut Vec<Event>) {
        // Keeps the others in the order they started.
        self.nobody = false;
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
    use crate::fake::{Call, Fake};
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
            round: Round,
        ) -> Vec<Result<Vec<u32>>> {
            self.fake.next(batch, round)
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
            round: Round,
        ) -> Vec<Result<Vec<u32>>> {
            self.0.next(batch, round)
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
        fn between(&self) -> bool {
            true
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
            _: Round,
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

    /// An engine that reads short prompts between the chunks of a long one.
    fn between_engine<'a>(slots: usize, pages: u32) -> Engine<'a, Fake> {
        let mut e = long_engine(slots, pages, ReadOrder::Between);
        e.runner_mut().between = true;
        e
    }

    /// Steps until the request with this answer draws its first token. How many that took.
    fn steps_until(e: &mut Engine<'_, Fake>, log: &Log) -> usize {
        let mut steps = 0;
        while log.borrow().is_empty() {
            e.step();
            steps += 1;
            assert!(steps < 1000, "it never draws");
        }
        steps
    }

    /// The first token of every prompt that opened so far.
    fn names(e: &Engine<'_, Fake>) -> Vec<u32> {
        let opened = e.runner().opened.iter();
        opened.map(|(prompt, _)| prompt[0]).collect()
    }

    fn asked_to_pass(e: &Engine<'_, Fake>) -> Vec<Call> {
        let calls = e.runner().calls.borrow();
        let asked = calls.iter().filter(|call| matches!(call, Call::Pass(..)));
        asked.cloned().collect()
    }

    /// How often the runner was asked what it knows of a prompt.
    fn asked_what_is_known(e: &Engine<'_, Fake>) -> usize {
        let calls = e.runner().calls.borrow();
        let asked = calls.iter().filter(|call| matches!(call, Call::Known(_)));
        asked.count()
    }

    fn left_nothing(e: &Engine<'_, Fake>) {
        let pool = &e.runner().pool;
        assert_eq!((pool.mapped_pages(), pool.reserved_pages()), (0, 0));
        assert_eq!(pool.open_sessions(), 0);
        assert!(e.ahead.is_none() && e.between.is_none());
    }

    /// The short one draws after its own two chunks. The long one ends two steps later than alone.
    #[test]
    fn a_short_prompt_is_read_between_two_chunks_of_a_long_one() {
        let mut e = between_engine(4, 1000);
        let (long, log_long) = named(100, 10 * CHUNK, 3);
        let (short, log_short) = named(200, 3000, 3);
        e.submit(long).unwrap();
        for _ in 0..3 {
            e.step();
        }
        let short = e.submit(short).unwrap();
        assert!(matches!(e.step()[..], [Event::Started { id, .. }] if id == short));
        assert_eq!((e.running(), e.between), (2, Some(short)));
        assert!(log_short.borrow().is_empty());
        assert!(e.step().is_empty());
        assert_eq!((&log_short.borrow()[..], e.between), (&[201][..], None));
        assert!(log_long.borrow().is_empty());
        // Three chunks were read, seven are left. The short one draws on beside them.
        assert_eq!(steps_until(&mut e, &log_long), 7);
        run(&mut e);
        assert_eq!(*log_long.borrow(), [101, 102, 103]);
        assert_eq!(*log_short.borrow(), [201, 202, 203]);
        assert_eq!((e.passes().ahead, e.passes().between), (0, 1));
        assert!(e.passes().longest > Duration::ZERO);
        left_nothing(&e);
    }

    /// Only a prompt of a quarter of the long one, and of less than what is left of it.
    #[test]
    fn prompts_of_like_length_do_not_go_between() {
        // Chunks of the long one, chunks read of it, chunks of the other, and whether that goes.
        for (long, read, other, goes) in [
            (43, 1, 10, true),
            (43, 1, 11, false),
            (43, 1, 43, false),
            (43, 1, 100, false),
            (8, 1, 2, true),
            (7, 1, 2, false),
            (43, 35, 7, true),
            (43, 36, 7, false),
            (43, 42, 1, false),
        ] {
            let what = format!("{other} chunks after {read} of {long}");
            let mut e = between_engine(4, 1000);
            e.submit(named(1, long * CHUNK, 1).0).unwrap();
            for _ in 0..read {
                e.step();
            }
            e.submit(named(2, other * CHUNK, 1).0).unwrap();
            e.step();
            assert_eq!(e.running() == 2, goes, "{what}");
            assert_eq!(run(&mut e).len(), 2 - usize::from(read == long - 1));
            assert_eq!(e.passes().between, u64::from(goes), "{what}");
        }
    }

    /// Short prompts without end, as in `a_long_prompt_is_read_in_time_however_many_short_ones_come`,
    /// which come once the long one is being read: it is held up by as much as there.
    #[test]
    fn a_long_prompt_is_read_to_its_end_however_many_go_between() {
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
            let mut e = between_engine(4, 1000);
            let (job, log) = named(2, long, 1);
            e.submit(job).unwrap();
            e.step();
            let mut steps = 1;
            let mut shorts = Vec::new();
            while log.borrow().is_empty() {
                while e.waiting() < 6 {
                    let (job, log) = named(3, short, 1);
                    e.submit(job).unwrap();
                    shorts.push(log);
                }
                e.step();
                steps += 1;
                assert!(steps < 200, "{long} beside {short}: never read");
            }
            let chunks = short.div_ceil(CHUNK);
            let held_up = most / chunks * chunks;
            assert_eq!(
                steps,
                long.div_ceil(CHUNK) + held_up,
                "{long} beside {short}"
            );
            let passes = e.passes();
            assert_eq!((passes.ahead, passes.between as usize), (0, most / chunks));
            run(&mut e);
            assert!(shorts.iter().all(|log| *log.borrow() == [4]));
            left_nothing(&e);
        }
    }

    /// What a long prompt lost while it waited counts on: it is held up by ten chunks in all, here
    /// four before its reading begins and six after.
    #[test]
    fn what_a_prompt_lost_in_the_queue_counts_while_it_is_read() {
        let mut e = between_engine(4, 1000);
        e.submit(named(1, 2 * CHUNK, 1).0).unwrap();
        e.step();
        let (job, log) = named(2, 86_354, 1);
        let id = e.submit(job).unwrap();
        for _ in 0..2 {
            e.submit(named(3, 3000, 1).0).unwrap();
        }
        while !e.running.iter().any(|r| r.id == id) {
            e.step();
        }
        assert_eq!(e.running[0].lost, order::cost(4 * CHUNK, 0));
        assert_eq!((e.passes().ahead, e.passes().between), (2, 0));
        let mut steps = 1;
        while log.borrow().is_empty() {
            e.submit(named(3, 3000, 1).0).unwrap();
            e.step();
            steps += 1;
        }
        assert_eq!(steps, 43 + 6);
        assert_eq!((e.passes().ahead, e.passes().between), (2, 3));
    }

    /// One that is shorter still waits until the one between draws, and goes between later chunks.
    #[test]
    fn only_one_prompt_goes_between_at_a_time() {
        let mut e = between_engine(8, 1000);
        let (long, log) = named(1, 86_354, 1);
        e.submit(long).unwrap();
        e.step();
        e.submit(named(2, 3000, 9).0).unwrap();
        e.step();
        e.submit(named(3, 10, 9).0).unwrap();
        // The second chunk of the second prompt, then the third prompt.
        assert!(e.step().is_empty());
        assert_eq!((names(&e), e.between), (vec![1, 2], None));
        assert!(matches!(e.step()[..], [Event::Started { .. }]));
        assert_eq!((names(&e), e.between), (vec![1, 2, 3], None));
        for name in 4..8 {
            e.submit(named(name, 3000, 9).0).unwrap();
        }
        while log.borrow().is_empty() {
            e.step();
            assert!(e.running.iter().filter(|r| r.drawn == 0).count() <= 2);
        }
        // Three chunks are gone of the ten it can lose, so three more prompts of two may come.
        assert_eq!(names(&e), [1, 2, 3, 4, 5, 6]);
        assert_eq!((e.passes().ahead, e.passes().between), (0, 5));
        run(&mut e);
        left_nothing(&e);
    }

    /// As `nobody_is_passed_by_one_that_takes_its_room`, while the first prompt is read. It holds 43
    /// pages, the second needs as many and the short one 2.
    #[test]
    fn nobody_goes_between_who_takes_the_room_of_one_before_it() {
        for (slots, pages, between) in [(3, 88, true), (3, 87, false), (2, 1000, false)] {
            let mut e = between_engine(slots, pages);
            for (name, len) in [(1, 86_354), (2, 86_354), (3, 3000)] {
                e.submit(named(name, len, 90).0).unwrap();
                if name == 1 {
                    e.step();
                }
            }
            let want = if between { [1, 3, 2] } else { [1, 2, 3] };
            assert_eq!(opened(&mut e), want, "{slots} slots, {pages} pages");
            let went = u64::from(between);
            assert_eq!((e.passes().ahead, e.passes().between), (went, went));
        }
        // The second has no room yet. The short one has, and waits behind it.
        let mut e = between_engine(3, 47);
        for (name, len) in [(1, 86_354), (2, 86_354), (3, 3000)] {
            e.submit(named(name, len, 90).0).unwrap();
        }
        for _ in 0..60 {
            e.step();
            assert_eq!((e.running(), e.waiting()), (1, 2));
        }
        assert_eq!(opened(&mut e), [1, 3, 2]);
        assert_eq!((e.passes().ahead, e.passes().between), (1, 0));
    }

    /// The events and answers of the other orders are the same whatever the runner could do, and
    /// those of `Between` with a runner that cannot are those of `Short`.
    #[test]
    fn without_a_runner_that_can_or_the_order_nobody_goes_between() {
        let trace = |order, can| {
            let mut e = long_engine(4, 200, order);
            e.runner_mut().between = can;
            let mut come = vec![
                (0, 1, 5 * CHUNK),
                (0, 2, 86_354),
                (0, 3, 3000),
                (8, 4, 10),
                (8, 5, 20 * CHUNK),
                (30, 6, 3000),
                (31, 7, CHUNK),
                (60, 8, 9000),
            ]
            .into_iter()
            .peekable();
            let (mut events, mut logs) = (Vec::new(), Vec::new());
            for step in 0.. {
                while let Some((_, name, len)) = come.next_if(|c| c.0 <= step) {
                    let (job, log) = named(name, len, 12);
                    e.submit(job).unwrap();
                    logs.push(log);
                }
                events.extend(e.step().iter().map(|event| format!("{step} {event:?}")));
                if e.idle() && come.peek().is_none() {
                    break;
                }
            }
            let logs: Vec<_> = logs.iter().map(|log| log.borrow().clone()).collect();
            (events, logs, e.passes().ahead, e.passes().between)
        };
        let short = trace(ReadOrder::Short, false);
        assert_eq!(trace(ReadOrder::Between, false), short);
        assert_eq!(trace(ReadOrder::Short, true), short);
        let arrival = trace(ReadOrder::Arrival, false);
        assert_eq!(trace(ReadOrder::Arrival, true), arrival);
        let between = trace(ReadOrder::Between, true);
        assert_eq!((short.3, arrival.3), (0, 0));
        assert!(short.2 > 0 && between.3 > 0 && between.0 != short.0);
        assert!(between.1 == short.1 && arrival.1 == short.1);
    }

    #[test]
    fn cancels_leave_the_other_prompt_as_it_was() {
        // The second has read two of its five chunks, and the third waits.
        let start = || {
            let mut e = between_engine(4, 1000);
            let (a, log_a) = named(1, 86_354, 2);
            let (b, log_b) = named(2, 5 * CHUNK, 2);
            let (c, log_c) = named(3, 3000, 2);
            let a = e.submit(a).unwrap();
            e.step();
            let b = e.submit(b).unwrap();
            e.step();
            e.step();
            let c = e.submit(c).unwrap();
            assert_eq!((e.running(), e.between), (2, Some(b)));
            std::thread::sleep(Duration::from_millis(3));
            (e, [a, b, c], [log_a, log_b, log_c])
        };
        let ends = |e: &mut Engine<'_, Fake>, mut want: Vec<u64>| {
            run(e);
            left_nothing(e);
            assert!(e.passes().longest >= Duration::from_millis(3));
            let mut closed = e.runner().closed.clone();
            closed.sort_unstable();
            want.sort_unstable();
            assert_eq!(closed, want);
        };
        // The long one: the second reads its three chunks, and only then the third begins.
        let (mut e, ids, logs) = start();
        assert!(e.cancel(ids[0]));
        assert_eq!((e.running(), e.between), (1, Some(ids[1])));
        assert_eq!(steps_until(&mut e, &logs[1]), 3);
        assert_eq!(names(&e), [1, 2]);
        ends(&mut e, ids.to_vec());
        assert_eq!(e.passes().between, 1);
        assert_eq!((logs[1].borrow().len(), logs[2].borrow().len()), (2, 2));
        assert!(logs[0].borrow().is_empty());
        // The one between: the third goes between now, and the long one goes on after it.
        let (mut e, ids, logs) = start();
        assert!(e.cancel(ids[1]));
        assert_eq!((e.running(), e.between), (1, None));
        assert_eq!(steps_until(&mut e, &logs[2]), 2);
        assert_eq!(steps_until(&mut e, &logs[0]), 42);
        ends(&mut e, ids.to_vec());
        // It and the one that waits: the long one goes on in the next step.
        let (mut e, ids, logs) = start();
        assert!(e.cancel(ids[1]) && e.cancel(ids[2]));
        assert_eq!(steps_until(&mut e, &logs[0]), 42);
        ends(&mut e, ids[..2].to_vec());
        // Both that are read.
        let (mut e, ids, logs) = start();
        assert!(e.cancel(ids[0]) && e.cancel(ids[1]));
        assert_eq!(steps_until(&mut e, &logs[2]), 2);
        ends(&mut e, ids.to_vec());
        assert_eq!(e.passes().between, 1);
    }

    /// The one between fails when it opens, in its first read, in its second, or by its guide. The
    /// long one loses the steps that read something, or tried to, and none else.
    #[test]
    fn a_prompt_that_fails_between_lets_the_long_one_go_on() {
        #[derive(Debug, Clone, Copy, PartialEq)]
        enum At {
            Open,
            Read(u64),
            Guide,
        }
        for (at, lost) in [
            (At::Open, 0),
            (At::Read(0), 1),
            (At::Read(CHUNK as u64), 2),
            (At::Guide, 0),
        ] {
            let mut e = between_engine(4, 1000);
            e.runner_mut().steers = true;
            match at {
                At::Open => e.runner_mut().fail_open = Some(2),
                At::Read(after) => e.runner_mut().fail_read = Some((2, after)),
                At::Guide => {}
            }
            let (a, log) = named(1, 86_354, 2);
            let a = e.submit(a).unwrap();
            e.step();
            let b = named(2, 5 * CHUNK, 2).0;
            let b = match at {
                At::Guide => e.submit_guided(b, alone(), guide(&[]).0).unwrap(),
                _ => e.submit(b).unwrap(),
            };
            let (mut steps, mut failed) = (0, Vec::new());
            while log.borrow().is_empty() {
                for event in e.step() {
                    if let Event::Failed { id, .. } = event {
                        failed.push((id, steps));
                    }
                }
                steps += 1;
            }
            assert_eq!(failed, [(b, lost.max(1) - 1)], "{at:?}");
            assert_eq!(steps, 42 + lost, "{at:?}");
            assert_eq!(run(&mut e), [(a, Ok(Finish::Length))]);
            assert_eq!(e.passes().between, u64::from(at != At::Open));
            let closed = if at == At::Open { vec![a] } else { vec![b, a] };
            assert_eq!(e.runner().closed, closed, "{at:?}");
            left_nothing(&e);
        }
    }

    /// The long one fails in the first read after another was read between.
    #[test]
    fn a_long_prompt_that_fails_leaves_the_one_that_went_between() {
        let mut e = between_engine(4, 1000);
        e.runner_mut().fail_read = Some((1, CHUNK as u64));
        let a = e.submit(named(1, 86_354, 2).0).unwrap();
        e.step();
        let (b, log) = named(2, 3000, 4);
        let b = e.submit(b).unwrap();
        assert_eq!(steps_until(&mut e, &log), 2);
        assert!(matches!(e.step()[..], [Event::Failed { id, .. }] if id == a));
        let c = e.submit(named(3, 3000, 2).0).unwrap();
        let done = [(b, Ok(Finish::Length)), (c, Ok(Finish::Length))];
        assert_eq!(run(&mut e), done);
        assert_eq!(e.runner().closed, [a, b, c]);
        left_nothing(&e);
    }

    /// While the engine holds nobody goes between. One that is between already goes on.
    #[test]
    fn while_the_engine_holds_nobody_goes_between() {
        let mut e = between_engine(4, 1000);
        let (a, log_a) = named(1, 86_354, 2);
        e.submit(a).unwrap();
        e.step();
        e.set_hold(true);
        let (b, log_b) = named(2, 3000, 2);
        e.submit(b).unwrap();
        for _ in 0..3 {
            assert!(e.step().is_empty());
        }
        assert_eq!((e.running(), e.waiting()), (1, 1));
        assert_eq!(e.running[0].read, 4 * CHUNK);
        e.set_hold(false);
        e.step();
        e.set_hold(true);
        assert_eq!(steps_until(&mut e, &log_b), 1);
        assert_eq!(steps_until(&mut e, &log_a), 39);
        assert_eq!(run(&mut e).len(), 1);
        assert_eq!((log_a.borrow().len(), log_b.borrow().len()), (2, 2));
        left_nothing(&e);
    }

    #[test]
    fn a_prompt_with_a_guide_goes_between() {
        let mut e = between_engine(4, 1000);
        e.runner_mut().steers = true;
        let (a, log_a) = named(1, 86_354, 2);
        e.submit(a).unwrap();
        e.step();
        let (b, log_b) = named(2, 3000, 3);
        let (script, seen) = guide(&[&[7], &[8], &[9]]);
        e.submit_guided(b, alone(), script).unwrap();
        run(&mut e);
        assert_eq!((names(&e), e.passes().between), (vec![1, 2], 1));
        assert_eq!(
            (&log_a.borrow()[..], &log_b.borrow()[..]),
            (&[2, 3][..], &[7, 8, 9][..])
        );
        assert_eq!(*seen.borrow(), [7, 8]);
        left_nothing(&e);
    }

    /// What is left to read counts for the one that goes between, and all that had to be read for
    /// the one it goes between.
    #[test]
    fn a_restored_prompt_goes_between_by_what_is_left_of_it() {
        let known = 98 * CHUNK;
        for (no_prefix, goes) in [(false, true), (true, false)] {
            let mut e = between_engine(4, 1000);
            e.runner_mut().restores = vec![(2, known)];
            e.submit(named(1, 260_000, 1).0).unwrap();
            e.step();
            let flags = RequestFlags {
                no_prefix,
                ..RequestFlags::default()
            };
            e.submit_with(named(2, known + 3000, 1).0, flags).unwrap();
            e.step();
            assert_eq!(e.running() == 2, goes);
        }
        // Of 128 chunks 120 are kept, which cost as much as 7.5 more: it can lose three.
        for (other, goes) in [(3, true), (4, false)] {
            let mut e = between_engine(4, 1000);
            e.runner_mut().restores = vec![(1, 120 * CHUNK)];
            e.submit(named(1, 128 * CHUNK, 1).0).unwrap();
            e.step();
            e.submit(named(2, other * CHUNK, 1).0).unwrap();
            e.step();
            assert_eq!(e.running() == 2, goes, "{other} chunks");
        }
    }

    /// The runner says that 99 of 100 chunks are kept, and gives none back. Each such prompt reads all
    /// of them. The first goes between, as nobody knew; then the long one can lose no more. In the
    /// queue the estimate alone is charged.
    #[test]
    fn a_prompt_that_gets_less_back_than_was_said_is_charged_what_it_reads() {
        let start = |others: &[u32]| {
            let mut e = between_engine(4, 1000);
            e.runner_mut().restores = vec![(2, 99 * CHUNK)];
            e.runner_mut().opens_with = Some((2, 0));
            let (long, log) = named(1, 128 * CHUNK, 1);
            e.submit(long).unwrap();
            for &name in others {
                e.submit(named(name, 100 * CHUNK, 1).0).unwrap();
            }
            (e, log)
        };
        let (mut e, log) = start(&[]);
        e.step();
        for _ in 0..3 {
            e.submit(named(2, 100 * CHUNK, 1).0).unwrap();
        }
        assert_eq!(steps_until(&mut e, &log), 127 + 100);
        assert_eq!(e.passes().between, 1);
        // One that waits and is passed is charged as much as the one that is read.
        let (mut e, _) = start(&[]);
        e.step();
        e.submit(named(3, 120 * CHUNK, 1).0).unwrap();
        e.submit(named(2, 100 * CHUNK, 1).0).unwrap();
        e.step();
        let all = order::cost(100 * CHUNK, 0);
        assert_eq!((e.running[0].lost, e.waiting[0].lost), (all, all));
        // One that gets more back than was said is charged what was said.
        let (mut e, _) = start(&[]);
        e.runner_mut().restores = vec![(2, 90 * CHUNK)];
        e.runner_mut().opens_with = Some((2, 99 * CHUNK));
        e.step();
        e.submit(named(2, 100 * CHUNK, 1).0).unwrap();
        e.step();
        let said = order::cost(100 * CHUNK, 90 * CHUNK);
        assert_eq!(e.running[0].lost, said);
        // The same prompt ahead in the queue, nobody being read.
        let (mut e, _) = start(&[2]);
        e.step();
        assert_eq!(names(&e), [2]);
        assert_eq!(e.waiting[0].lost, order::cost(100 * CHUNK, 99 * CHUNK));
    }

    /// A prompt that cannot go between is looked at once, not before every chunk. A short one that
    /// comes later still goes between at the next chunk.
    #[test]
    fn the_runner_is_asked_again_only_when_something_changed() {
        let mut e = between_engine(4, 1000);
        let (long, log) = named(1, 260_000, 1);
        e.submit(long).unwrap();
        e.step();
        e.submit(named(2, 260_000, 1).0).unwrap();
        for _ in 0..20 {
            e.step();
        }
        assert_eq!(asked_what_is_known(&e), 1);
        // The server says at every step whether it holds.
        e.set_hold(false);
        let short = e.submit(named(3, 3000, 1).0).unwrap();
        assert!(matches!(e.step()[..], [Event::Started { id, .. }] if id == short));
        assert_eq!(asked_what_is_known(&e), 3);
        // Once more after the short one, and then no more.
        assert_eq!(steps_until(&mut e, &log), 1 + 127 - 21);
        assert_eq!(asked_what_is_known(&e), 4);
        assert_eq!(e.passes().between, 1);
    }

    /// What lets a prompt in that waits for it: the end of a request that had the last slot, the
    /// cancel of one that waits before it and can lose nothing, and the hold let go.
    #[test]
    fn a_prompt_goes_between_once_what_kept_it_back_is_gone() {
        let start = |slots| {
            let mut e = between_engine(slots, 1000);
            e.submit(named(1, 10, 6).0).unwrap();
            e.step();
            e.submit(named(2, 86_354, 1).0).unwrap();
            e.step();
            e
        };
        // The first draws its third token of six.
        let mut e = start(2);
        e.submit(named(3, 10, 1).0).unwrap();
        for _ in 0..3 {
            e.step();
            assert_eq!(names(&e), [1, 2]);
        }
        e.step();
        assert_eq!((names(&e), e.passes().between), (vec![1, 2, 3], 1));
        // One that waits and is cancelled.
        let mut e = start(4);
        let before = e.submit(named(3, 11 * CHUNK, 1).0).unwrap();
        e.step();
        let alike = e.submit(named(4, 3 * CHUNK, 1).0).unwrap();
        e.step();
        assert_eq!(
            (e.running(), e.between),
            (2, None),
            "11 chunks can lose no 3"
        );
        assert!(e.cancel(before));
        e.step();
        assert_eq!(e.between, Some(alike));
    }

    /// Who fits by [`Runner::fit`] but has no room by [`Runner::room`] waits, and the long one is read
    /// on. It goes between when there is room, here after a request that drew has ended.
    #[test]
    fn who_has_no_room_now_does_not_go_between() {
        let mut e = between_engine(4, 1000);
        e.submit(named(1, 10, 5).0).unwrap();
        e.step();
        let (long, log) = named(2, 86_354, 1);
        e.submit(long).unwrap();
        e.step();
        e.runner_mut().tight = true;
        e.submit(named(3, 3000, 1).0).unwrap();
        for _ in 0..2 {
            e.step();
            assert_eq!((e.running(), e.waiting()), (2, 1));
        }
        assert_eq!(e.running[1].read, 3 * CHUNK);
        // The first draws its last token in this step and gives its room back.
        e.runner_mut().tight = false;
        e.step();
        assert_eq!((names(&e), e.passes().between), (vec![1, 2, 3], 1));
        assert_eq!(steps_until(&mut e, &log), 1 + 40);
        run(&mut e);
        left_nothing(&e);
    }

    /// A read may give nothing, as when a runner waited for its second card in vain. The prompt
    /// between stays the one that is read.
    #[test]
    fn a_read_of_nothing_keeps_the_place_of_the_one_between() {
        let mut e = between_engine(4, 1000);
        e.submit(named(1, 86_354, 1).0).unwrap();
        e.step();
        let (short, log) = named(2, 3000, 1);
        let short = e.submit(short).unwrap();
        e.runner_mut().stalls = 1;
        e.step();
        assert_eq!((e.between, e.running[1].read), (Some(short), 0));
        e.step();
        e.runner_mut().stalls = 2;
        for _ in 0..2 {
            e.step();
            assert_eq!((e.between, e.running[1].read), (Some(short), CHUNK));
        }
        assert_eq!(e.running[0].read, CHUNK);
        assert_eq!(steps_until(&mut e, &log), 1);
        assert_eq!((e.between, e.running[0].read), (None, CHUNK));
        e.step();
        assert_eq!(e.running[0].read, 2 * CHUNK);
    }

    /// What a runner is asked, call by call, where nobody can go between: the calls that the engine
    /// made before there was [`ReadOrder::Between`], which wait for a card or move what is kept.
    #[test]
    fn a_runner_is_asked_no_more_than_the_order_needs() {
        use Call::{Fit, Known, Open, Pass, Room};
        let trace = |order, can| {
            let mut e = long_engine(4, 1000, order);
            e.runner_mut().between = can;
            e.submit(named(1, 2 * CHUNK, 1).0).unwrap();
            e.step();
            // While the first prompt is read.
            for (name, len) in [(2, 86_354), (3, 3000), (4, 10)] {
                e.submit(named(name, len, 1).0).unwrap();
            }
            while !names(&e).contains(&2) {
                e.step();
            }
            // While the long one is read.
            for (name, len) in [(5, 5000), (6, 20)] {
                e.submit(named(name, len, 1).0).unwrap();
            }
            run(&mut e);
            e.runner().calls.take()
        };
        let come = [Room(4096), Room(4096), Open(1)];
        let come = [&come[..], &[Room(86_354), Room(3000), Room(10)]].concat();
        let short = [
            Fit(vec![86_354, 3000, 10]),
            Known(2),
            Known(3),
            Known(4),
            Pass(3, vec![2]),
            Room(3000),
            Open(3),
            Fit(vec![86_354, 10]),
            Known(2),
            Known(4),
            Pass(4, vec![2]),
            Room(10),
            Open(4),
            // Alone in the queue, so there is nothing to choose.
            Room(86_354),
            Open(2),
            // These two come, and wait for the long one.
            Room(5000),
            Room(20),
            // Of three chunks a prompt can lose none.
            Fit(vec![5000, 20]),
            Known(5),
            Known(6),
            Room(5000),
            Open(5),
            Room(20),
            Open(6),
        ];
        let short = [&come[..], &short].concat();
        for (order, can) in [
            (ReadOrder::Short, false),
            (ReadOrder::Short, true),
            (ReadOrder::Between, false),
        ] {
            assert_eq!(trace(order, can), short, "{order:?} {can}");
        }
        let arrival = [
            Room(86_354),
            Open(2),
            Room(5000),
            Room(20),
            Room(3000),
            Open(3),
            Room(10),
            Open(4),
            Room(5000),
            Open(5),
            Room(20),
            Open(6),
        ];
        let arrival = [&come[..], &arrival].concat();
        for can in [false, true] {
            assert_eq!(trace(ReadOrder::Arrival, can), arrival, "{can}");
        }
        // One slot, which the first still draws in: the next has no room yet, and is asked for again
        // when the first has ended.
        let mut e = long_engine(1, 1000, ReadOrder::Short);
        e.submit(named(1, 10, 3).0).unwrap();
        e.step();
        e.submit(named(2, 86_354, 1).0).unwrap();
        e.submit(named(3, 10, 1).0).unwrap();
        run(&mut e);
        let want = [
            Room(12),
            Room(12),
            Open(1),
            Room(86_354),
            Room(10),
            Fit(vec![86_354, 10]),
            Room(86_354),
            Fit(vec![86_354, 10]),
            Room(86_354),
            Open(2),
            Room(10),
            Open(3),
        ];
        assert_eq!(e.runner().calls.take(), want);
    }

    /// Who may not pass those that wait does not. Then the first of them may still go between, which
    /// passes nobody. Those that the long one passed itself are told to whoever goes between.
    #[test]
    fn who_goes_between_asks_to_pass_those_that_wait() {
        for (stays, want, ahead) in [(None, [1, 3, 2], 1), (Some(3), [1, 2, 3], 0)] {
            let mut e = between_engine(4, 1000);
            e.runner_mut().stays = stays;
            e.submit(named(1, 260_000, 1).0).unwrap();
            e.step();
            e.submit(named(2, 8 * CHUNK, 1).0).unwrap();
            e.submit(named(3, 10, 1).0).unwrap();
            assert_eq!(opened(&mut e), want);
            assert_eq!(asked_to_pass(&e), [Call::Pass(3, vec![2])]);
            assert_eq!((e.passes().ahead, e.passes().between), (ahead, 2));
        }
        let mut e = between_engine(4, 1000);
        e.submit(named(1, 260_000, 1).0).unwrap();
        e.submit(named(2, 8 * CHUNK, 1).0).unwrap();
        e.set_read_order(ReadOrder::Between);
        // The second goes ahead of the first, and the third between its chunks.
        e.step();
        e.submit(named(3, 10, 1).0).unwrap();
        assert_eq!(opened(&mut e), [2, 3, 1]);
        let asked = [Call::Pass(2, vec![1]), Call::Pass(3, vec![1])];
        assert_eq!(asked_to_pass(&e), asked);
        assert_eq!((e.passes().ahead, e.passes().between), (2, 1));
    }

    /// One prompt waits, a second is read ahead of it, and a third between the chunks of the second:
    /// the time of the third is part of that of the second for the first one. Also if the second is
    /// cancelled meanwhile.
    #[test]
    fn the_time_that_a_prompt_is_held_up_counts_once() {
        let ms = Duration::from_millis;
        for cancel in [false, true] {
            let mut e = between_engine(4, 1000);
            let first = e.submit(named(1, 260_000, 1).0).unwrap();
            let (second, log) = named(2, 8 * CHUNK, 1);
            let second = e.submit(second).unwrap();
            let started = Instant::now();
            e.step();
            assert_eq!(e.ahead, Some(second));
            let (third, log_third) = named(3, 2 * CHUNK, 1);
            let third = e.submit(third).unwrap();
            e.step();
            assert_eq!((e.ahead, e.between), (Some(second), Some(third)));
            std::thread::sleep(ms(30));
            if cancel {
                assert!(e.cancel(second));
                assert_eq!((e.ahead, e.between), (None, Some(third)));
                std::thread::sleep(ms(10));
            }
            assert_eq!(steps_until(&mut e, &log_third), 1);
            if !cancel {
                let second = e.running.iter().find(|r| r.id == second).unwrap();
                assert!(second.held_up >= ms(30) && second.held_up <= started.elapsed());
                assert_eq!(steps_until(&mut e, &log), 7);
            }
            let all = started.elapsed();
            assert_eq!((e.ahead, e.between), (None, None));
            let w = &e.waiting[0];
            assert_eq!(w.id, first);
            let least = if cancel { ms(40) } else { ms(30) };
            assert!(w.held_up >= least && w.held_up <= all, "{:?}", w.held_up);
            assert!(e.passes().longest >= w.held_up && e.passes().longest <= all);
            // The chunks of both are charged to it, once each.
            assert_eq!(w.lost, order::cost(10 * CHUNK, 0));
        }
    }

    /// The engine says which prompt goes between, and nobody else can.
    #[test]
    fn a_prompt_opens_as_one_that_goes_between_only_if_it_does() {
        let runner = Able(Noting {
            fake: Fake::long(4, 1000),
            opened: Vec::new(),
        });
        let mut e = Engine::new(runner, 4);
        e.set_read_order(ReadOrder::Between);
        let asked = RequestFlags {
            between: true,
            no_drafts: true,
            ..RequestFlags::default()
        };
        let long = named(1, 86_354, 1).0;
        let a = e.submit_with(long, asked.clone()).unwrap();
        e.step();
        let b = e.submit(named(2, 3000, 1).0).unwrap();
        while !e.idle() {
            e.step();
        }
        let want_a = RequestFlags {
            between: false,
            ..asked
        };
        let want_b = RequestFlags {
            between: true,
            ..RequestFlags::default()
        };
        assert_eq!(e.runner().0.opened, [(a, want_a), (b, want_b)]);
    }

    /// [`Noting`] for a runner that reads a prompt between two chunks of another.
    struct Able(Noting);

    impl Runner for Able {
        type Session = <Fake as Runner>::Session;
        fn room(&self, tokens: usize) -> std::result::Result<(), Refusal> {
            self.0.room(tokens)
        }
        fn between(&self) -> bool {
            true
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
            self.0.open_request(id, flags, prompt, shared, tokens)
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
            round: Round,
        ) -> Vec<Result<Vec<u32>>> {
            self.0.next(batch, round)
        }
        fn close(&mut self, id: u64, session: Self::Session) {
            self.0.close(id, session);
        }
    }

    /// A step of an engine with further rounds. If some may follow, the clock lets them go on for
    /// `left` from now, whatever it said: with zero one more comes, and with `MAX` it ends none.
    fn step_for(e: &mut Engine<'_, Fake>, left: Duration) -> Vec<Event> {
        let events = e.step();
        if let Due::Further(most) = &mut e.due {
            *most = left;
        }
        events
    }

    /// The rounds since the last call: whether each was a further one, and who drew in it.
    fn drew(e: &mut Engine<'_, Fake>) -> Vec<(bool, Vec<u32>)> {
        let drew = std::mem::take(&mut e.runner_mut().drew);
        let drew = drew.into_iter();
        drew.map(|(round, who)| (round == Round::Further, who))
            .collect()
    }

    /// Tokens that are read of the prompt of request `id`.
    fn read_of(e: &Engine<'_, Fake>, id: u64) -> usize {
        e.running.iter().find(|r| r.id == id).unwrap().read
    }

    /// Three requests, of which the first `tokens` tokens of an answer may go ahead: 9 drew three
    /// tokens, of the 43 chunks of 1 one is read, and 2 was read between and drew one token.
    /// The answer of 2 takes `answer` tokens.
    fn one_went_between(
        tokens: usize,
        answer: usize,
    ) -> (Engine<'static, Fake>, [u64; 3], [Log; 3]) {
        let mut e = between_engine(4, 1000);
        e.set_between_answer_tokens(tokens);
        let mut logs = Vec::new();
        let ids = [(9, 10, 80), (1, 43 * CHUNK, 2), (2, 10, answer)].map(|(name, len, answer)| {
            let (job, log) = named(name, len, answer);
            logs.push(log);
            let id = e.submit(job).unwrap();
            assert!(matches!(e.step()[..], [Event::Started { .. }]));
            id
        });
        assert_eq!(drew(&mut e), [(false, vec![9]), (false, vec![9])]);
        assert_eq!((read_of(&e, ids[1]), e.passes().between), (CHUNK, 1));
        let logs: [Log; 3] = logs.try_into().unwrap();
        assert_eq!(logs.each_ref().map(|log| log.borrow().len()), [3, 0, 1]);
        (e, ids, logs)
    }

    /// Each call is one thing: the round of all, which has the time of the chunk before it, a further
    /// round, or the chunk. Who was not read between draws one token a chunk, as ever.
    #[test]
    fn only_an_answer_whose_prompt_went_between_draws_further_rounds() {
        let (mut e, ids, logs) = one_went_between(100, 20);
        for chunks in 1..6 {
            let beside = Duration::from_millis(7);
            e.read_time = beside;
            assert!(step_for(&mut e, Duration::ZERO).is_empty());
            assert_eq!(e.runner().drew, [(Round::First(beside), vec![9, 2])]);
            assert!(step_for(&mut e, Duration::ZERO).is_empty());
            assert_eq!(drew(&mut e), [(false, vec![9, 2]), (true, vec![2])]);
            assert_eq!(read_of(&e, ids[1]), chunks * CHUNK);
            assert!(step_for(&mut e, Duration::ZERO).is_empty());
            assert!(drew(&mut e).is_empty());
            assert_eq!(read_of(&e, ids[1]), (chunks + 1) * CHUNK);
            assert!(e.read_time > Duration::ZERO);
        }
        assert_eq!(logs.each_ref().map(|log| log.borrow().len()), [8, 0, 11]);
        assert_eq!(e.passes().further, 5);
        run(&mut e);
        assert_eq!(*logs[1].borrow(), [2, 3]);
        assert_eq!(*logs[2].borrow(), (3..23).collect::<Vec<u32>>());
        left_nothing(&e);
    }

    #[test]
    fn without_the_setting_or_a_prompt_that_waits_no_further_round_comes() {
        // The first token is drawn by the read, so one token is none.
        for tokens in [0, 1] {
            let (mut e, _, logs) = one_went_between(tokens, 90);
            for _ in 0..42 {
                assert!(logs[1].borrow().is_empty());
                assert!(step_for(&mut e, Duration::MAX).is_empty());
                assert_eq!(drew(&mut e), [(false, vec![9, 2])]);
            }
            assert_eq!(*logs[1].borrow(), [2]);
            assert_eq!(e.passes().further, 0);
        }
        // Nobody waits for a chunk, as the long one left.
        let (mut e, ids, logs) = one_went_between(100, 20);
        assert!(e.cancel(ids[1]));
        for _ in 0..5 {
            assert!(step_for(&mut e, Duration::MAX).is_empty());
            assert_eq!(drew(&mut e), [(false, vec![9, 2])]);
        }
        assert_eq!((logs[2].borrow().len(), e.passes().further), (6, 0));
    }

    /// Until the answer has as many tokens as may go ahead. A slice of several may go past that.
    #[test]
    fn further_rounds_end_with_the_first_tokens_of_an_answer() {
        for (slice, tokens, further) in [(1, 8, 6), (3, 8, 2), (3, 7, 1), (1, 2, 0)] {
            let (mut e, ids, logs) = one_went_between(tokens, 90);
            e.runner_mut().slice = slice;
            let mut calls = 0;
            while read_of(&e, ids[1]) == CHUNK {
                step_for(&mut e, Duration::MAX);
                calls += 1;
            }
            // The chunk has a call of its own only after further rounds.
            assert_eq!(calls, 1 + further + usize::from(further > 0));
            assert_eq!(logs[2].borrow().len(), 1 + slice * (1 + further));
            drew(&mut e);
            for chunks in 3..6 {
                step_for(&mut e, Duration::MAX);
                assert_eq!(drew(&mut e), [(false, vec![9, 2])]);
                assert_eq!(read_of(&e, ids[1]), chunks * CHUNK);
            }
            assert_eq!(e.passes().further as usize, further, "{slice} {tokens}");
        }
    }

    /// A prompt of 16 chunks can wait for 32 further rounds, whoever draws them, and for the reading
    /// of four chunks as before. The next long prompt has an account of its own.
    #[test]
    fn a_long_prompt_waits_for_so_many_further_rounds_however_many_go_between() {
        let mut e = between_engine(6, 1000);
        e.set_between_answer_tokens(1000);
        let long = e.submit(named(1, 16 * CHUNK, 1).0).unwrap();
        e.step();
        let (first, log_first) = named(100, 10, 98);
        e.submit(first).unwrap();
        assert!(matches!(e.step()[..], [Event::Started { .. }]));
        let mut calls = 0;
        while read_of(&e, long) == CHUNK {
            assert!(step_for(&mut e, Duration::MAX).is_empty());
            calls += 1;
        }
        assert_eq!((calls, e.passes().further), (1 + 32 + 1, 32));
        assert_eq!(log_first.borrow().len(), 1 + 1 + 32);
        let account = |e: &Engine<'_, Fake>, id| {
            let r = e.running.iter().find(|r| r.id == id).unwrap();
            (r.further, r.lost)
        };
        assert_eq!(account(&e, long), (64, order::cost(1, 0)));
        // Another goes between, which the further rounds do not keep from it, and draws none.
        e.submit(named(200, 10, 98).0).unwrap();
        assert!(matches!(
            step_for(&mut e, Duration::MAX)[..],
            [Event::Started { .. }]
        ));
        assert_eq!(account(&e, long), (64, 2 * order::cost(1, 0)));
        drew(&mut e);
        for chunks in 3..16 {
            step_for(&mut e, Duration::MAX);
            assert_eq!(drew(&mut e), [(false, vec![100, 200])]);
            assert_eq!(read_of(&e, long), chunks * CHUNK);
        }
        let next = e.submit(named(1, 16 * CHUNK, 1).0).unwrap();
        // The last chunk of the long one, which draws its only token, then the first of the next.
        let done = step_for(&mut e, Duration::MAX);
        assert!(matches!(done[..], [Event::Done { id, .. }] if id == long));
        step_for(&mut e, Duration::MAX);
        assert_eq!((read_of(&e, next), e.passes().further), (CHUNK, 32));
        while read_of(&e, next) == CHUNK {
            step_for(&mut e, Duration::MAX);
        }
        assert_eq!((account(&e, next), e.passes().further), ((64, 0), 64));
        run(&mut e);
        left_nothing(&e);
    }

    /// The guide of who draws in a further round is asked before it and has all the work of a round.
    /// No other is asked. One that fails there ends its own request, and the long one is read on.
    #[test]
    fn a_guide_is_asked_in_a_further_round_too() {
        let start = |one: Box<dyn Guide>, two: Box<dyn Guide>| {
            let mut e = between_engine(4, 1000);
            e.runner_mut().steers = true;
            e.set_between_answer_tokens(100);
            let (a, log_a) = named(9, 10, 50);
            e.submit_guided(a, alone(), Some(one)).unwrap();
            e.step();
            let long = e.submit(named(1, 43 * CHUNK, 2).0).unwrap();
            e.step();
            let (b, log_b) = named(2, 10, 50);
            let b = e.submit_guided(b, alone(), Some(two)).unwrap();
            e.step();
            drew(&mut e);
            (e, long, b, [log_a, log_b])
        };
        let (one, seen_one) = guide(&[&[20], &[21], &[22], &[23], &[24]]);
        let (two, seen_two) = guide(&[&[7], &[8], &[9]]);
        let (mut e, long, b, logs) = start(one.unwrap(), two.unwrap());
        assert!(step_for(&mut e, Duration::MAX).is_empty());
        assert!(step_for(&mut e, Duration::MAX).is_empty());
        assert_eq!(drew(&mut e), [(false, vec![9, 2]), (true, vec![2])]);
        assert_eq!(*logs[1].borrow(), [7, 8, 9]);
        assert_eq!(*seen_two.borrow(), [7, 8, 9]);
        // Its script ends.
        let failed = step_for(&mut e, Duration::MAX);
        assert!(matches!(failed[..], [Event::Failed { id, .. }] if id == b));
        assert_eq!((drew(&mut e), read_of(&e, long)), (vec![], CHUNK));
        assert!(step_for(&mut e, Duration::MAX).is_empty());
        assert_eq!((drew(&mut e), read_of(&e, long)), (vec![], 2 * CHUNK));
        assert_eq!(*logs[0].borrow(), [20, 21, 22, 23]);
        assert_eq!(*seen_one.borrow(), [20, 21, 22, 23]);

        let given: [Rc<RefCell<Vec<usize>>>; 2] = Default::default();
        let [one, two] = given.each_ref().map(|given| {
            let given = Rc::clone(given);
            Box::new(Eager { most: WORK, given }) as Box<dyn Guide>
        });
        let (mut e, ..) = start(one, two);
        for _ in 0..3 {
            step_for(&mut e, Duration::MAX);
        }
        let given = given.map(|given| given.borrow().clone());
        // In the read of its prompt and two rounds alone, and in one with the other.
        assert_eq!(given[0].len(), 4);
        assert!(given[1][1].abs_diff(WORK / 2) < 2, "{given:?}");
        assert_eq!(given[1][2..], [WORK, WORK]);
    }

    /// A call that only reads the chunk after further rounds gives the guide of a prompt that opens in
    /// it all the work of a step, whatever the guides of those rounds took.
    #[test]
    fn a_prompt_that_opens_after_further_rounds_has_all_the_work() {
        let mut e = between_engine(4, 1000);
        e.runner_mut().steers = true;
        e.set_between_answer_tokens(100);
        e.submit(named(1, 43 * CHUNK, 2).0).unwrap();
        e.step();
        let submit = |e: &mut Engine<'static, Fake>, name| {
            let given = Rc::<RefCell<Vec<usize>>>::default();
            let guide = Box::new(Eager {
                most: WORK,
                given: Rc::clone(&given),
            });
            e.submit_guided(named(name, 10, 50).0, alone(), Some(guide))
                .unwrap();
            given
        };
        let first = submit(&mut e, 2);
        e.step();
        step_for(&mut e, Duration::ZERO);
        step_for(&mut e, Duration::ZERO);
        // The further round took all there was.
        assert_eq!((first.borrow()[2], e.work, e.due), (WORK, 0, Due::Chunk));
        let second = submit(&mut e, 3);
        let events = step_for(&mut e, Duration::ZERO);
        assert!(matches!(events[..], [Event::Started { .. }]));
        assert_eq!(*second.borrow(), [WORK]);
    }

    /// Another prompt is read between while an answer may still go ahead: its chunks wait for no
    /// further round. Once it draws, both go ahead. Here the long prompt passed nobody, and then the
    /// longest time that one was held up has nothing of the further rounds.
    #[test]
    fn no_further_round_comes_while_another_prompt_is_read_between() {
        let (mut e, ids, logs) = one_went_between(100, 60);
        e.runner_mut().draw_time = Duration::from_millis(2);
        let before = e.passes().longest;
        for _ in 0..2 {
            assert!(step_for(&mut e, Duration::ZERO).is_empty());
        }
        assert_eq!(e.passes().further, 1);
        let (other, log) = named(3, 3 * CHUNK, 60);
        let other = e.submit(other).unwrap();
        let events = step_for(&mut e, Duration::MAX);
        assert!(matches!(events[..], [Event::Started { id, .. }] if id == other));
        assert_eq!((e.between, e.passes().longest), (Some(other), before));
        drew(&mut e);
        for _ in 0..2 {
            assert!(log.borrow().is_empty());
            assert!(step_for(&mut e, Duration::MAX).is_empty());
            assert_eq!(drew(&mut e), [(false, vec![9, 2])]);
        }
        assert_eq!((&log.borrow()[..], e.between), (&[4][..], None));
        assert_eq!(e.passes().further, 1);
        assert!(logs[2].borrow().len() < 100);
        let longest = e.passes().longest;
        assert!(longest > before);
        for _ in 0..5 {
            assert!(step_for(&mut e, Duration::MAX).is_empty());
        }
        let mut want = vec![(false, vec![9, 2, 3])];
        want.extend(vec![(true, vec![2, 3]); 4]);
        assert_eq!(drew(&mut e), want);
        assert_eq!(read_of(&e, ids[1]), CHUNK);
        e.count_held_up(Instant::now());
        assert_eq!(e.passes().longest, longest);
        run(&mut e);
        left_nothing(&e);
    }

    /// Between two rounds the engine is told to hold, which keeps nobody who started from going on,
    /// or that no answer goes ahead any more, so the next call reads the chunk. Every token is drawn
    /// once.
    #[test]
    fn a_hold_or_a_new_setting_between_two_rounds_loses_nothing() {
        let ends = |mut e: Engine<'static, Fake>, logs: [Log; 3]| {
            run(&mut e);
            assert_eq!(*logs[0].borrow(), (10..90).collect::<Vec<u32>>());
            assert_eq!(*logs[1].borrow(), [2, 3]);
            assert_eq!(*logs[2].borrow(), (3..23).collect::<Vec<u32>>());
            left_nothing(&e);
        };
        let (mut e, ids, logs) = one_went_between(100, 20);
        step_for(&mut e, Duration::ZERO);
        assert_eq!(e.due, Due::Further(Duration::ZERO));
        drew(&mut e);
        e.submit(named(3, 10, 1).0).unwrap();
        e.set_hold(true);
        assert!(step_for(&mut e, Duration::ZERO).is_empty());
        assert_eq!(drew(&mut e), [(true, vec![2])]);
        assert_eq!(read_of(&e, ids[1]), CHUNK);
        assert!(step_for(&mut e, Duration::ZERO).is_empty());
        assert!(drew(&mut e).is_empty());
        assert_eq!((read_of(&e, ids[1]), e.waiting()), (2 * CHUNK, 1));
        e.set_hold(false);
        ends(e, logs);

        for calls in [1, 3] {
            let (mut e, ids, logs) = one_went_between(100, 20);
            for _ in 0..calls {
                step_for(&mut e, Duration::MAX);
            }
            assert!(matches!(e.due, Due::Further(_)));
            drew(&mut e);
            e.set_between_answer_tokens(0);
            assert!(step_for(&mut e, Duration::MAX).is_empty());
            assert!(drew(&mut e).is_empty());
            assert_eq!(read_of(&e, ids[1]), 2 * CHUNK);
            assert!(step_for(&mut e, Duration::MAX).is_empty());
            assert_eq!(drew(&mut e), [(false, vec![9, 2])]);
            assert_eq!(read_of(&e, ids[1]), 3 * CHUNK);
            assert_eq!(e.passes().further, calls - 1);
            ends(e, logs);
        }
    }

    /// Either of the two leaves after the round of all, or after a further one.
    #[test]
    fn a_cancel_between_two_rounds_is_heeded_at_once() {
        for calls in [1, 2, 5] {
            let start = || {
                let (mut e, ids, logs) = one_went_between(100, 20);
                for _ in 0..calls {
                    assert!(step_for(&mut e, Duration::MAX).is_empty());
                }
                assert!(matches!(e.due, Due::Further(_)));
                assert_eq!(logs[2].borrow().len(), 1 + calls);
                drew(&mut e);
                (e, ids, logs)
            };
            let ends = |mut e: Engine<'static, Fake>, closed: usize| {
                run(&mut e);
                left_nothing(&e);
                assert_eq!(e.runner().closed.len(), closed);
                assert_eq!(e.passes().further as usize, calls - 1);
            };
            // The one that draws them: the next call reads the chunk that waited.
            let (mut e, ids, logs) = start();
            assert!(e.cancel(ids[2]));
            assert!(step_for(&mut e, Duration::MAX).is_empty());
            assert_eq!((drew(&mut e), read_of(&e, ids[1])), (vec![], 2 * CHUNK));
            assert!(step_for(&mut e, Duration::MAX).is_empty());
            assert_eq!(drew(&mut e), [(false, vec![9])]);
            assert_eq!(read_of(&e, ids[1]), 3 * CHUNK);
            assert_eq!(logs[2].borrow().len(), 1 + calls);
            ends(e, 3);
            // The one that waits for them: the next call starts who waits in the queue, if anyone.
            for waits in [false, true] {
                let (mut e, ids, logs) = start();
                assert!(e.cancel(ids[1]));
                if waits {
                    e.submit(named(3, 10, 1).0).unwrap();
                }
                let events = step_for(&mut e, Duration::MAX);
                assert_eq!(events.len(), 2 * usize::from(waits), "{events:?}");
                assert!(drew(&mut e).is_empty());
                assert!(step_for(&mut e, Duration::MAX).is_empty());
                assert_eq!(drew(&mut e), [(false, vec![9, 2])]);
                assert!(logs[1].borrow().is_empty());
                ends(e, 3 + usize::from(waits));
            }
        }
    }

    /// The answer ends, or fails, in a further round: that call says so and nothing else.
    #[test]
    fn a_request_that_ends_in_a_further_round_ends_them() {
        for fails in [false, true] {
            let (mut e, ids, logs) = one_went_between(100, 3);
            e.runner_mut().fail_on = fails.then_some(4);
            assert!(step_for(&mut e, Duration::MAX).is_empty());
            let events = step_for(&mut e, Duration::MAX);
            match events[..] {
                [Event::Done { id, finish }] => {
                    assert_eq!((id, finish, fails), (ids[2], Finish::Length, false));
                }
                [Event::Failed { id, .. }] => assert_eq!((id, fails), (ids[2], true)),
                _ => panic!("{events:?}"),
            }
            assert_eq!(logs[2].borrow()[..], [3, 4, 5][..3 - usize::from(fails)]);
            assert_eq!(read_of(&e, ids[1]), CHUNK);
            drew(&mut e);
            for (chunks, rounds) in [(2, 0), (3, 1), (4, 1)] {
                assert!(step_for(&mut e, Duration::MAX).is_empty());
                assert_eq!(drew(&mut e), vec![(false, vec![9]); rounds]);
                assert_eq!(read_of(&e, ids[1]), chunks * CHUNK);
            }
            assert_eq!(e.passes().further, 1);
            run(&mut e);
            left_nothing(&e);
        }
    }

    /// Further rounds go on for as long as the round of all took. Only bounds that hold however slow
    /// the machine is: a round takes as long as the runner sleeps at least, and a call as long as
    /// the clock outside says at most.
    #[test]
    fn further_rounds_take_no_longer_than_the_round_before_them() {
        let ms = Duration::from_millis;
        let (mut e, ..) = one_went_between(100, 90);
        e.runner_mut().draw_time = ms(20);
        let started = Instant::now();
        e.step();
        let took = started.elapsed();
        let Due::Further(left) = e.due else {
            panic!("{:?}", e.due);
        };
        assert!(left >= ms(20) && left <= took, "{left:?} of {took:?}");
        // What one takes is taken from it.
        e.runner_mut().draw_time = ms(1);
        e.step();
        match e.due {
            Due::Further(now) => assert!(now <= left - ms(1), "{now:?} of {left:?}"),
            due => assert_eq!(due, Due::Chunk, "the machine stood still"),
        }
        // One that takes longer is the last, and the first is not asked how long it may take.
        for (left, more) in [
            (Duration::MAX, true),
            (Duration::ZERO, false),
            (ms(1), false),
        ] {
            e.runner_mut().draw_time = ms(1);
            e.due = Due::Further(left);
            let before = e.passes().further;
            e.step();
            assert_eq!(e.passes().further, before + 1);
            assert_eq!(matches!(e.due, Due::Further(_)), more, "{left:?}");
            assert_eq!(e.due == Due::Chunk, !more, "{left:?}");
        }
    }

    /// The answers are those of the same requests read one after the other, with drafts and without,
    /// and with further rounds.
    #[test]
    fn answers_do_not_change_when_prompts_go_between() {
        for right in [None, Some(vec![2, 0, 1])] {
            let answers = |order, tokens| {
                let mut e = between_engine(6, 1000);
                e.set_read_order(order);
                e.set_between_answer_tokens(tokens);
                e.runner_mut().right = right.clone();
                let mut logs = Vec::new();
                for i in 0..24u32 {
                    let len = [90_000, 3000, 10, 6000, 30_000, 2048][i as usize % 6] + i as usize;
                    let prompt: Vec<u32> = (0..len as u32).map(|t| t % 91 * 7 + i).collect();
                    let (job, log) = job(&prompt, 1 + i as usize % 9);
                    e.submit(job).unwrap();
                    logs.push(log);
                    for _ in 0..12 {
                        step_for(&mut e, Duration::MAX);
                    }
                }
                run(&mut e);
                left_nothing(&e);
                let logs: Vec<_> = logs.iter().map(|log| log.borrow().clone()).collect();
                (logs, e.passes())
            };
            let (as_they_came, none) = answers(ReadOrder::Arrival, 0);
            let (between, some) = answers(ReadOrder::Between, 0);
            let (ahead, further) = answers(ReadOrder::Between, 6);
            assert_eq!(as_they_came, between);
            assert_eq!(as_they_came, ahead);
            assert!(none.between == 0 && some.between > 3, "{some:?}");
            assert!(some.further == 0 && further.further > 3, "{further:?}");
        }
    }

    /// Several answers of one prompt go between one by one, each of the later ones by what the
    /// first has kept, all of them within the one bound. The rest is read after the long one.
    #[test]
    fn several_answers_of_a_prompt_go_between_one_by_one() {
        let prompt = |name: u32, chunks: usize| vec![name; chunks * CHUNK + 1];
        // The short one passes the answers too, as they have nine chunks to read at first.
        let shorter_first = [(1, 0), (3, 0), (2, 0), (2, 8), (2, 8)];
        let as_they_came = [(1, 0), (2, 0), (2, 8), (2, 8), (3, 0)];
        for (order, long, want, between) in [
            // It can lose 16 chunks: 1 for the short one, 9 for an answer, 1.5 for each other.
            (ReadOrder::Between, 98, shorter_first, 4),
            // It can lose 10.25.
            (ReadOrder::Between, 40, shorter_first, 2),
            (ReadOrder::Short, 98, shorter_first, 0),
            (ReadOrder::Arrival, 98, as_they_came, 0),
        ] {
            let runner = Keeping {
                store: crate::prefix::PrefixStore::with_cap("f", "m", usize::MAX),
                opened: Vec::new(),
            };
            let mut e = Engine::new(runner, 64);
            e.set_read_order(order);
            e.submit(job(&prompt(1, long), 3).0).unwrap();
            e.step();
            for (name, chunks) in [(2, 8), (2, 8), (2, 8), (3, 0)] {
                e.submit(job(&prompt(name, chunks), 3).0).unwrap();
            }
            let bound = order::bound(order::cost(long * CHUNK + 1, 0));
            while !e.idle() {
                e.step();
                for r in e.running.iter().filter(|r| r.job.prompt[0] == 1) {
                    assert!(r.lost <= bound, "{} of {bound}", r.lost);
                }
            }
            assert_eq!(e.runner().opened, want, "{order:?} {long}");
            assert_eq!(e.passes().between, between, "{order:?} {long}");
        }
    }

    /// Requests of all lengths that fail, are cancelled and go between each other: each ends once,
    /// and nothing is left. With further rounds too.
    #[test]
    fn a_thousand_requests_that_go_between_leave_no_page_behind() {
        assert_eq!(a_thousand_go_between(0).further, 0);
        let passes = a_thousand_go_between(4);
        assert!(passes.further > 30, "{passes:?}");
    }

    fn a_thousand_go_between(tokens: usize) -> Passes {
        let mut e = Engine::new(Fake::long(4, 60), 5);
        e.set_read_order(ReadOrder::Between);
        e.set_between_answer_tokens(tokens);
        e.runner_mut().between = true;
        e.runner_mut().fail_open = Some(6);
        e.runner_mut().fail_read = Some((7, CHUNK as u64));
        e.runner_mut().steers = true;
        let mut seed = 1u32;
        let mut random = |below: usize| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as usize % below
        };
        let (mut started, mut ended, mut accepted) = (Vec::new(), Vec::new(), Vec::new());
        // Cancels of a long one while another is between, and of the one between.
        let (mut long, mut between) = (0, 0);
        let (mut held, mut seen) = (0, 0);
        let step = |e: &mut Engine<'_, Fake>, started: &mut Vec<u64>, ended: &mut Vec<u64>| {
            let (between, further) = (e.between, e.passes().further);
            for event in step_for(e, Duration::MAX) {
                match event {
                    Event::Started { id, .. } => started.push(id),
                    Event::Done { id, .. } | Event::Failed { id, .. } => ended.push(id),
                }
            }
            let unread = e.running.iter().filter(|r| r.drawn == 0).count();
            assert!(unread <= 1 + usize::from(e.between.is_some()), "{unread}");
            let mut running = e.running.iter();
            assert!(running.all(|r| r.further <= order::bound(r.cost)));
            assert!(between.is_none() || e.passes().further == further);
        };
        for _ in 0..1000 {
            let chunks = [1, 2, 3, 3, 4, 14, 18, 20][random(8)];
            let (name, answer) = (1 + random(40) as u32, 1 + random(7));
            // One in four has a guide, which may end before the answer does and so fail it.
            let script: Vec<&[u32]> = vec![&[7, 8][..]; random(8)];
            let guided = random(4) == 0;
            loop {
                let job = named(name, chunks * CHUNK - 10, answer).0;
                let sent = match guided {
                    true => e.submit_guided(job, alone(), guide(&script).0),
                    false => e.submit(job),
                };
                match sent {
                    Ok(id) => break accepted.push(id),
                    Err(Rejected::QueueFull) => {
                        e.set_hold(false);
                        step(&mut e, &mut started, &mut ended);
                    }
                    Err(other) => panic!("{other:?}"),
                }
            }
            // The one that came last may not go ahead, or anyone may. Now and then all are held,
            // more often while one is between.
            e.runner_mut().stays = (random(3) == 0).then_some(name);
            e.set_hold(random(if e.between.is_some() { 2 } else { 8 }) == 0);
            held += usize::from(e.hold && e.between.is_some());
            for _ in 0..random(4) {
                step(&mut e, &mut started, &mut ended);
            }
            // Of the times that one is between, it is cancelled in one of three, and the long one in
            // another.
            seen += usize::from(e.between.is_some());
            let id = match (seen % 3, e.between) {
                (0, Some(id)) => {
                    between += 1;
                    id
                }
                (1, Some(id)) => {
                    let other = e.running.iter().find(|r| r.drawn == 0 && r.id != id);
                    let Some(other) = other else { continue };
                    long += 1;
                    other.id
                }
                _ if random(9) == 0 => accepted[accepted.len() - 1 - random(accepted.len().min(6))],
                _ => continue,
            };
            if e.cancel(id) {
                ended.push(id);
            }
        }
        let mut steps = 0;
        e.set_hold(false);
        while !e.idle() {
            step(&mut e, &mut started, &mut ended);
            steps += 1;
            assert!(steps < 1000, "a request never ends");
        }
        left_nothing(&e);
        assert!(long > 3 && between > 3, "{long} and {between} cancels");
        assert!(held > 3, "{held} times held while one was between");
        let passes = e.passes();
        assert!(passes.between > 30 && passes.ahead > 30, "{passes:?}");
        ended.sort_unstable();
        assert_eq!(ended, accepted);
        let mut closed = e.runner().closed.clone();
        closed.sort_unstable();
        started.sort_unstable();
        assert_eq!(closed, started);
        passes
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
