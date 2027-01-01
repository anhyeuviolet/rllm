//! A model that always says the same, to try the server without a GPU.
use crate::front::Pipe;
use rllm_pool::Refusal;
#[cfg(feature = "testing")]
use rllm_runtime::model::Poke;
use rllm_runtime::{
    Result, RuntimeError,
    engine::{Next, Opened, RequestFlags, Round, Runner},
    model::{FrontCounters, FrontState, FrontTurn, PassedBy, PrefixStats, Progress},
    prompt_image::PromptImage,
    steer::Steer,
};
use rllm_text::{
    mask::TokenMask,
    sampler::{Random, Sampling},
    tokenizer::Tokenizer,
};
use std::{
    collections::VecDeque,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed},
    },
    time::{Duration, Instant},
};

pub const DEFAULT: &str = "The user wants to see that the server works.</think>\
                           Xin chào! Đây là câu trả lời soạn sẵn, không có model nào chạy.";

pub struct Scripted {
    /// One for each request in the order they start. The last one is said again and again.
    scripts: Vec<Vec<u32>>,
    /// The bytes of every token, for answers that have to have a form.
    vocabulary: Vec<Vec<u8>>,
    started: usize,
    think: Option<u32>,
    think_end: Option<u32>,
    /// Drawn for ever after the script.
    pub end: u32,
    /// Sessions that may be open at once, and tokens they may reserve together.
    pub sessions: usize,
    pub tokens: usize,
    /// Tokens of a prompt read at once.
    pub chunk: usize,
    /// The most tokens drawn at once after the first one.
    pub slice: usize,
    /// Reported as cached for every prompt that is longer.
    pub cached: usize,
    /// How long one step of each kind takes.
    pub read_time: Duration,
    pub draw_time: Duration,
    /// From when this is set, reading takes no time: for a test that has caught the moment for
    /// which it had to be slow.
    pub quick: Arc<AtomicBool>,
    /// Requests that fail to open, counted from 0 in the order they start.
    pub fail_open: Vec<usize>,
    /// Fails the session that draws this token of the answer.
    pub fail_at: Option<usize>,
    /// Fails all sessions of this decode step, counted from 1.
    pub fail_step: usize,
    steps: usize,
    /// The state of the random numbers of every prompt at its first read, as text. A test shares
    /// it to see which seed arrived.
    pub seeds: Arc<Mutex<Vec<String>>>,
    /// Sessions open now and tokens they reserve.
    pub open: usize,
    pub reserved: usize,
    /// Tokens the open sessions hold now and held at most. One KV page holds one token.
    held: usize,
    peak: usize,
    /// Sessions whose prompt is read in part.
    reading: usize,
    /// Reported, with the prompts counted in. None as without kept prefixes.
    pub prefixes: Option<PrefixStats>,
    /// How often the model had nothing left to do.
    pub rests: Arc<AtomicUsize>,
    /// Requests that asked for no drafts (`x-rllm-mtp: off`), which it has none of anyway.
    pub without_drafts: Arc<AtomicUsize>,
    /// A second card that it pretends to have.
    pub front: Option<FakeFront>,
    /// The gaps of the logits of each answer that the self-check measures, in turn. Without, all
    /// are large.
    pub gaps: VecDeque<Vec<f32>>,
    /// Those of the answer that is measured now, and the next one of them.
    pub(crate) gapping: (Vec<f32>, usize),
    /// The prompt and the images of every request with images that opened, in order: what the
    /// engine gave the model.
    pub with_images: Arc<Mutex<Vec<WithImages>>>,
}

/// A prompt, and the images the engine gave with it.
pub type WithImages = (Vec<u32>, Vec<PromptImage>);

/// A front that the scripted model pretends to have, for tests and `--fake`. It decides and counts
/// as the front of the runtime does: a new prompt of more than two chunks goes through it while it
/// is alive and on; a restored one when what is left has [`rllm_runtime::model::SEED_MIN_CHUNKS`]
/// chunks or more. A fault never fails the prompt.
#[derive(Debug, Clone, Default)]
pub struct FakeFront {
    pub layers: usize,
    pub on: bool,
    pub dead: bool,
    /// Prompts that it refuses from now on, as a band without room would. It lives on.
    pub refusals: usize,
    /// Prompts through it that fail mid-way from now on: each is read on to its end on one card.
    pub faults: usize,
    /// Whether it dies of such a fault, as the front of the runtime does.
    pub dies: bool,
    /// What it did, as the runtime counts it.
    pub counters: FrontCounters,
    /// Whether each prompt that started went through it, in order.
    pub log: Vec<bool>,
    /// Prompts through it that closed before they were read.
    pub let_go: Arc<AtomicUsize>,
    /// What it says it is doing. None: `dead`, `off` or `live`, as `dead` and `on` say.
    pub state: Option<FrontState>,
    /// What [`Pipe::tend_front`] answers, in turn, and then `idle`; a test may add to it while
    /// the server runs. How often it was asked.
    pub turns: Arc<Mutex<VecDeque<FrontTurn>>>,
    pub tends: Arc<AtomicUsize>,
    pub warming: bool,
    /// How each warm-up after [`FrontTurn::WarmUp`] went, as the server told it.
    pub warmed: Arc<Mutex<Vec<std::result::Result<(), String>>>>,
    /// The faults that the server set, as `Debug` writes them; None where it took one back.
    pub pokes: Arc<Mutex<Vec<Option<String>>>>,
    /// Whether the next prompt through it meets a fault that the server set.
    pub poked: bool,
    /// How often the server asked the next band that comes back to fail.
    pub load_fails: Arc<AtomicUsize>,
}

impl FakeFront {
    pub fn new(layers: usize) -> Self {
        Self {
            layers,
            on: true,
            dies: true,
            ..Self::default()
        }
    }

    /// What it says it is doing.
    pub fn front_state(&self) -> FrontState {
        if self.warming {
            return FrontState::Reviving;
        }
        self.state.unwrap_or(if self.dead {
            FrontState::Dead
        } else if !self.on {
            FrontState::Off
        } else {
            FrontState::Live
        })
    }

    /// Decides at the first read whether the prompt goes through the front, and counts it.
    fn open(&mut self, session: &Session, rest: usize, chunk: usize) -> bool {
        let c = &mut self.counters;
        let cached = session.cached;
        let why = if self.warming && session.client {
            Some(PassedBy::Reviving)
        } else if self.dead {
            Some(PassedBy::Dead)
        } else if !self.on && !self.warming {
            Some(PassedBy::Off)
        } else if session.no_pipe.is_some() {
            session.no_pipe
        } else if cached > 0 && rest.div_ceil(chunk) < rllm_runtime::model::SEED_MIN_CHUNKS {
            Some(PassedBy::RestoredShort)
        } else if cached == 0 && rest <= 2 * chunk {
            Some(PassedBy::Short)
        } else if self.refusals > 0 {
            self.refusals -= 1;
            Some(PassedBy::Refused)
        } else {
            None
        };
        if let Some(why) = why {
            c.passed_by[why as usize] += 1;
            c.passed_by_tokens[why as usize] += rest as u64;
            return false;
        }
        c.prompts += 1;
        c.seeded_tokens += cached as u64;
        // A fault that the server set kills it, as `Poke::FailAt` kills the front of the runtime.
        let poked = std::mem::take(&mut self.poked);
        if self.faults > 0 || poked {
            self.faults = self.faults.saturating_sub(usize::from(!poked));
            c.fell_back += 1;
            self.dead |= self.dies || poked;
        } else {
            c.tokens += rest as u64;
        }
        true
    }
}

pub struct Session {
    script: usize,
    capacity: usize,
    used: usize,
    cached: usize,
    client: bool,
    /// Why it may not go through the front, if so; whether it went, and its chunks read through it.
    no_pipe: Option<PassedBy>,
    piped: bool,
    chunks: usize,
    /// Whether its prompt is read.
    read: bool,
    /// Where in the script the next token is.
    at: usize,
    drawn: usize,
    /// What its next token has to heed.
    steer: Steer,
    /// The random numbers of its request.
    random: Random,
    /// Once the script did not fit: what draws in its place.
    wander: Option<Wander>,
}

/// Draws an answer at random from the tokens that may come, more and more often one that closes
/// something, so that it ends.
struct Wander {
    random: Random,
    /// The bytes drawn so far.
    text: Vec<u8>,
    drawn: usize,
}

impl Wander {
    /// Tokens until every draw closes something, if it can.
    const LONG: f64 = 80.;

    fn draw(&mut self, allowed: &TokenMask, tokens: &[Vec<u8>], end: u32) -> Result<u32> {
        let none = || RuntimeError::Invalid("no token may come".into());
        if allowed.is_empty() {
            return Err(none());
        }
        self.drawn += 1;
        let closes = self.random.unit() < self.drawn as f64 / Self::LONG;
        let id = closes.then(|| self.closing(allowed, tokens, end)).flatten();
        let id = match id {
            Some(id) => id,
            None => {
                let nth = (self.random.unit() * allowed.count() as f64) as usize;
                allowed.ids().nth(nth).ok_or_else(none)?
            }
        };
        self.text.extend_from_slice(&tokens[id as usize]);
        Ok(id)
    }

    /// The end of the answer, the next byte of the mark that ends a parameter, or a bracket or a
    /// quote: the first that may come.
    fn closing(&self, allowed: &TokenMask, tokens: &[Vec<u8>], end: u32) -> Option<u32> {
        if allowed.allows(end) {
            return Some(end);
        }
        const MARK: &[u8] = b"\n</parameter>";
        let begun = (1..MARK.len())
            .rev()
            .find(|&n| self.text.ends_with(&MARK[..n]));
        let text = String::from_utf8_lossy(&self.text);
        let quotes = text.replace("\\\\", "").replace("\\\"", "");
        let order = match quotes.matches('"').count() % 2 {
            1 => b"\"}]",
            _ => b"}]\"",
        };
        let mut bytes = std::iter::once(MARK[begun.unwrap_or(0)]).chain(*order);
        bytes.find_map(|byte| {
            let id = tokens.iter().position(|token| token[..] == [byte])? as u32;
            allowed.allows(id).then_some(id)
        })
    }
}

impl Scripted {
    /// In `answer`, the part up to `</think>` is only said when the prompt asks for thinking.
    pub fn new(tokenizer: &Tokenizer, answer: &str, sessions: usize, tokens: usize) -> Self {
        Self {
            scripts: vec![tokenizer.encode(answer, true).unwrap_or_default()],
            vocabulary: (0..tokenizer.vocab_size() as u32)
                .map(|id| tokenizer.token_bytes(id).unwrap_or_default().to_vec())
                .collect(),
            started: 0,
            think: tokenizer.special("<think>"),
            think_end: tokenizer.special("</think>"),
            end: tokenizer.special("<|im_end|>").unwrap_or_default(),
            sessions,
            tokens,
            chunk: 2048,
            slice: 1,
            cached: 0,
            read_time: Duration::ZERO,
            draw_time: Duration::ZERO,
            quick: Arc::default(),
            fail_open: Vec::new(),
            fail_at: None,
            fail_step: 0,
            steps: 0,
            seeds: Arc::default(),
            open: 0,
            reserved: 0,
            held: 0,
            peak: 0,
            reading: 0,
            prefixes: None,
            rests: Arc::default(),
            without_drafts: Arc::default(),
            front: None,
            gaps: VecDeque::new(),
            gapping: (Vec::new(), 0),
            with_images: Arc::default(),
        }
    }

    fn session(&mut self, tokens: usize) -> Session {
        self.open += 1;
        self.reserved += tokens;
        Session {
            script: self.started.min(self.scripts.len() - 1),
            capacity: tokens,
            used: 0,
            cached: 0,
            client: false,
            no_pipe: None,
            piped: false,
            chunks: 0,
            read: false,
            at: 0,
            drawn: 0,
            steer: Steer::default(),
            random: Random::new(0),
            wander: None,
        }
    }

    fn hold(&mut self, s: &mut Session, more: usize) {
        s.used += more;
        self.held += more;
        self.peak = self.peak.max(self.held);
    }

    /// Another answer, for the next request.
    pub fn then(&mut self, tokenizer: &Tokenizer, answer: &str) {
        let script = tokenizer.encode(answer, true).unwrap_or_default();
        self.scripts.push(script);
    }

    fn draw(&self, s: &mut Session) -> Result<u32> {
        let step = self.steps > 0 && self.steps == self.fail_step;
        if step || self.fail_at == Some(s.drawn) {
            return Err(RuntimeError::Invalid("the script ends in an error".into()));
        }
        s.drawn += 1;
        s.at += 1;
        let script = &self.scripts[s.script];
        let id = script.get(s.at - 1).copied().unwrap_or(self.end);
        let steer = &s.steer;
        if steer.penalties.is_none() && steer.force.is_none() && steer.scores.is_none() {
            let id = self.masked(s, id)?;
            return Ok(s.steer.taken(id));
        }
        // Through the code of the runtime, over logits that say the script.
        let row = self.logits(id);
        let id = match s.steer.token(&row, &Sampling::GREEDY, &mut s.random)? {
            Some(id) => id,
            None => self.masked(s, id)?,
        };
        if s.steer.force == Some(id) && self.think_end == Some(id) {
            // Goes on with what the script says after its reasoning.
            let end = script.iter().position(|&t| t == id);
            s.at = end.map_or(s.at, |at| at + 1);
        }
        s.steer.score(&row, id)?;
        Ok(s.steer.taken(id))
    }

    /// Logits for which `id` is the likeliest token, the one after it is close behind, and all
    /// others are far off and alike.
    fn logits(&self, id: u32) -> Vec<u16> {
        // 8, 7.5 and 0 as bf16.
        let mut row = vec![0; self.vocabulary.len()];
        let next = (id as usize + 1) % row.len();
        row[next] = 0x40f0;
        row[id as usize] = 0x4100;
        row
    }

    /// `id` if it may come. If not, that and all after it are drawn at random.
    fn masked(&self, s: &mut Session, id: u32) -> Result<u32> {
        let Some(allowed) = &s.steer.allowed else {
            return Ok(id);
        };
        if s.wander.is_none() {
            if allowed.allows(id) {
                return Ok(id);
            }
            s.wander = Some(Wander {
                random: s.random.clone(),
                text: Vec::new(),
                drawn: 0,
            });
        }
        let wander = s.wander.as_mut().expect("set above");
        wander.draw(allowed, &self.vocabulary, self.end)
    }
}

impl Runner for &mut Scripted {
    type Session = Session;

    fn room(&self, tokens: usize) -> std::result::Result<(), Refusal> {
        if tokens > self.tokens {
            Err(Refusal::Never)
        } else if self.open == self.sessions || tokens > self.tokens - self.reserved {
            Err(Refusal::NotNow)
        } else {
            Ok(())
        }
    }

    fn fit(&self, tokens: &[usize]) -> usize {
        let mut free = self.tokens - self.reserved;
        let fits = |&&n: &&usize| {
            let fits = n <= free;
            free -= if fits { n } else { 0 };
            fits
        };
        let slots = tokens.iter().take(self.sessions - self.open);
        slots.take_while(fits).count()
    }

    fn known(&mut self, prompt: &[u32], flags: &RequestFlags) -> usize {
        match flags.no_prefix {
            true => 0,
            false => self.cached.min(prompt.len() - 1),
        }
    }

    /// As the runtime: beside one prompt that is read in part, and not while the front warms up.
    fn between(&self) -> bool {
        let warming = self.front.as_ref().is_some_and(|front| front.warming);
        self.reading <= 1 && !warming
    }

    fn open(
        &mut self,
        prompt: &[u32],
        shared: Option<usize>,
        tokens: usize,
    ) -> Result<Opened<Session>> {
        self.open_request(u64::MAX, &RequestFlags::default(), prompt, shared, tokens)
    }

    fn read(
        &mut self,
        s: &mut Session,
        rest: &[u32],
        _: &Sampling,
        random: &mut Random,
    ) -> Result<Progress> {
        if s.used == 0 {
            self.seeds.lock().unwrap().push(format!("{random:?}"));
            s.random = random.clone();
            self.reading += 1;
            let (chunk, cached) = (self.chunk, s.cached);
            if let Some(front) = &mut self.front {
                // As the runtime: a restored prompt counts the tokens after the hit.
                let after = rest.len().saturating_sub(cached);
                s.piped = front.open(s, after, chunk);
                front.log.push(s.piped);
            }
        }
        if !self.quick.load(Relaxed) {
            std::thread::sleep(self.read_time);
        }
        let n = rest.len().min(self.chunk);
        self.hold(s, n);
        s.chunks += usize::from(s.piped);
        if let Some(f) = &mut self.front
            && f.warming
            && s.piped
        {
            let c = &mut f.counters;
            let wait = Duration::from_millis(if s.chunks == 1 { 500 } else { 100 });
            c.waits += 1;
            c.wait += wait;
            c.wait_longest = c.wait_longest.max(wait);
            if s.chunks == 1 {
                c.waits_first += 1;
                c.wait_first += wait;
            }
        }
        if n < rest.len() {
            return Ok(Progress::Read(n));
        }
        s.read = true;
        self.reading -= 1;
        self.draw(s).map(Progress::Drawn)
    }

    fn next(&mut self, batch: &mut [Next<'_, Session>], _: Round) -> Vec<Result<Vec<u32>>> {
        std::thread::sleep(self.draw_time);
        self.steps += 1;
        let slices = batch.iter_mut().map(|n| {
            let s = &mut *n.session;
            let most = if s.steer.is_none() { self.slice } else { 1 };
            let drawn = most.min(n.most).min(s.capacity - s.used);
            self.hold(s, drawn);
            let mut slice = Vec::with_capacity(drawn);
            while slice.len() < drawn && slice.last().is_none_or(|id| !n.end.contains(id)) {
                slice.push(self.draw(s)?);
            }
            Ok(slice)
        });
        slices.collect()
    }

    /// The script goes on while it fits. From the first token on that may not come, the rest is
    /// drawn at random from those that may.
    fn steer(&mut self, s: &mut Session, steer: Steer) -> Result<()> {
        s.steer = steer;
        Ok(())
    }

    /// `one_card` keeps it off the front, and so does `between`; `no_prefix` restores nothing and
    /// counts nowhere in the kept prefixes, as the session of the runtime without a plan.
    fn open_request(
        &mut self,
        _: u64,
        flags: &RequestFlags,
        prompt: &[u32],
        _: Option<usize>,
        tokens: usize,
    ) -> Result<Opened<Session>> {
        if self.fail_open.contains(&self.started) {
            self.started += 1;
            return Err(RuntimeError::Invalid("the script does not open it".into()));
        }
        if !flags.images.is_empty() {
            let seen = (prompt.to_vec(), flags.images.clone());
            self.with_images.lock().unwrap().push(seen);
        }
        let mut session = self.session(tokens);
        let answer = self.scripts[session.script]
            .iter()
            .position(|&id| Some(id) == self.think_end);
        let thinking = prompt.last().copied() == self.think;
        let cached = match flags.no_prefix {
            true => 0,
            false => self.cached.min(prompt.len() - 1),
        };
        session.client = true;
        session.cached = cached;
        session.no_pipe = if flags.one_card {
            Some(PassedBy::Off)
        } else {
            flags.between.then_some(PassedBy::Between)
        };
        if flags.no_drafts {
            self.without_drafts.fetch_add(1, Relaxed);
        }
        if !thinking {
            session.at = answer.map_or(0, |at| at + 1);
        }
        self.started += 1;
        if let Some(p) = &mut self.prefixes
            && !flags.no_prefix
        {
            p.prompts += 1;
            p.hits += u64::from(cached > 0);
            p.hit_tokens += cached as u64;
        }
        Ok(Opened { session, cached })
    }

    fn close(&mut self, _: u64, s: Session) {
        // As `Model::close`, which lets the front go of a prompt on its way through it.
        if let Some(front) = &self.front
            && s.piped
            && !s.read
        {
            front.let_go.fetch_add(1, Relaxed);
        }
        if s.used > 0 && !s.read {
            self.reading -= 1;
        }
        self.open -= 1;
        self.reserved -= s.capacity;
        self.held -= s.used;
    }

    fn rest(&mut self) {
        self.rests.fetch_add(1, Relaxed);
    }

    fn kv_pages(&self) -> [usize; 4] {
        [self.held, self.reserved, self.peak, self.tokens]
    }

    fn prefix_stats(&self) -> Option<PrefixStats> {
        self.prefixes
    }
}

/// The front it pretends to have, with numbers of its own.
impl Pipe for &mut Scripted {
    fn open_warm_up(&mut self, tokens: usize) -> Result<Session> {
        Ok(self.session(tokens))
    }
    fn front_totals(&self) -> Option<FrontCounters> {
        self.front.as_ref().map(|f| FrontCounters {
            up: f.on && !f.dead && !f.warming,
            layers: f.layers,
            ..f.counters.clone()
        })
    }
    fn front_state(&self) -> Option<FrontState> {
        self.front.as_ref().map(FakeFront::front_state)
    }
    fn tend_front(&mut self, _: Instant) -> FrontTurn {
        let Some(front) = &mut self.front else {
            return FrontTurn::Idle;
        };
        front.tends.fetch_add(1, Relaxed);
        if front.warming {
            return FrontTurn::WarmUp;
        }
        let turn = front
            .turns
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or(FrontTurn::Idle);
        front.warming = turn == FrontTurn::WarmUp;
        if front.warming {
            front.dead = false;
        }
        turn
    }
    /// As the runtime: a warm-up that went well counts a front that came back.
    fn front_warmed(&mut self, _: Instant, warmed: std::result::Result<(), String>) {
        if let Some(front) = &mut self.front {
            front.warming = false;
            front.dead = warmed.is_err();
            front.counters.revives += u64::from(warmed.is_ok());
            front.warmed.lock().unwrap().push(warmed);
        }
    }
    fn between_prompts(&self) -> bool {
        self.reading == 0
    }
    fn set_front_wait_longest(&mut self, longest: Duration) {
        if let Some(front) = &mut self.front {
            front.counters.wait_longest = longest;
        }
    }
    fn check_front(&self) -> std::result::Result<(), String> {
        match &self.front {
            Some(f) if !f.dead => Ok(()),
            _ => Err("the front is dead".into()),
        }
    }
    fn check_chunk(&self, session: &Session, expected: usize) -> std::result::Result<(), String> {
        self.check_front()?;
        if session.chunks != expected {
            return Err("wrong number of piped chunks".into());
        }
        Ok(())
    }
    fn sync_front(&mut self) -> std::result::Result<(), String> {
        Ok(())
    }
    #[cfg(feature = "testing")]
    fn poke(&mut self, poke: Option<Poke>) {
        if let Some(front) = &mut self.front {
            front.poked = matches!(poke, Some(Poke::FailAt(_) | Poke::NeverAnswer(_)));
            front
                .pokes
                .lock()
                .unwrap()
                .push(poke.map(|p| format!("{p:?}")));
        }
    }
    #[cfg(feature = "testing")]
    fn front_timeout(&self) -> Duration {
        crate::front::TIMEOUT
    }
    #[cfg(feature = "testing")]
    fn fail_next_front_load(&mut self) {
        if let Some(front) = &self.front {
            front.load_fails.fetch_add(1, Relaxed);
        }
    }
    #[cfg(feature = "testing")]
    fn piped(&self, session: &Session) -> usize {
        session.chunks
    }
}
