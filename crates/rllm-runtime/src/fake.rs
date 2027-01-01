//! A [`Runner`] without a model or a GPU, for tests of the engine and of what is built on it.
use crate::{
    Result, RuntimeError,
    engine::{Next, Opened, Prompt, RequestFlags, Round, Runner},
    governor::Text,
    model::Progress,
    steer::Steer,
};
use rllm_pool::{KvArray, KvLayout, KvPool, PageMapper, PoolError, Refusal};
use rllm_text::sampler::{Random, Sampling};
use std::{cell::RefCell, time::Duration};

/// Pages that exist only as numbers.
pub struct Nothing;
impl PageMapper for Nothing {
    type Page = u32;
    fn map(&mut self, _: usize, _: u64, _: &u32) -> std::result::Result<(), PoolError> {
        Ok(())
    }
    fn unmap(&mut self, _: usize, _: u64, _: u64) -> std::result::Result<(), PoolError> {
        Ok(())
    }
}

/// Draws 1, 2, 3... after the sum of the prompt. One page holds one token.
pub struct Fake {
    pub pool: KvPool<Nothing>,
    /// IDs of the sessions that closed, in that order.
    pub closed: Vec<u64>,
    /// Fails the session that reads this token while it decodes.
    pub fail_on: Option<u32>,
    /// Tokens of a prompt read at once.
    pub chunk: usize,
    /// Tokens drawn at once after the first one, even past the room of the session: the engine
    /// has to cut them.
    pub slice: usize,
    /// Reported as cached for every prompt that is longer.
    pub cached: usize,
    /// The same for the prompts that begin with this token alone, in place of `cached`.
    pub restores: Vec<(u32, usize)>,
    /// The prompt and the shared length of every session that opened.
    pub opened: Vec<(Vec<u32>, Option<usize>)>,
    /// Sessions in every decode step so far.
    pub batches: Vec<usize>,
    /// Which round every decode step was, and the sessions in it, by the first tokens of their
    /// prompts.
    pub drew: Vec<(Round, Vec<u32>)>,
    /// How long every decode step takes at least.
    pub draw_time: Duration,
    /// Calls of `read` that read nothing first, as one does that waited for a front until its
    /// deadline (`Progress::Read(0)`).
    pub stalls: usize,
    /// Drafts as a model with an MTP layer has them: in each step every session gets the next of
    /// these many right ones, in turn, and one token more. As such a model it never draws past
    /// what the answer takes, nor on after a token that ends it. Takes the place of `slice`.
    pub right: Option<Vec<usize>>,
    /// Steps that drafted so far, for `right`.
    pub rounds: usize,
    /// What every session of every step was told: the tokens that the answer takes at most, and
    /// those that end it.
    pub told: Vec<(usize, Vec<u32>)>,
    /// What the drafts of every session of every step had shown, as it came.
    pub texts: Vec<Text>,
    /// Whether every step shows each session three drafts that were all wrong.
    pub doubt: bool,
    /// The ids of the images of every session that opened, in that order. It reads them as text.
    pub images: Vec<Vec<[u8; 32]>>,
    /// Whether it heeds the guide of a request: then it draws the next allowed token after the one
    /// it would draw, and one a step. Else it refuses one, as a runner does that cannot.
    pub steers: bool,
    /// Whether it reads a prompt between two chunks of another.
    pub between: bool,
    /// The prompts that begin with this token fail when they open.
    pub fail_open: Option<u32>,
    /// The prompts that begin with this token fail in the read after so many tokens.
    pub fail_read: Option<(u32, u64)>,
    /// The prompts that begin with this token may not go ahead of others that wait.
    pub stays: Option<u32>,
    /// The prompts that begin with this token open with so many tokens cached, whatever
    /// [`Runner::known`] says of them.
    pub opens_with: Option<(u32, usize)>,
    /// Whether it says that it has no room now, whatever [`Runner::fit`] says.
    pub tight: bool,
    /// What the engine asked before it opened a prompt, and every opening, in order.
    pub calls: RefCell<Vec<Call>>,
}

/// A call of the engine. A prompt is named by its first token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Call {
    Room(usize),
    Fit(Vec<usize>),
    Known(u32),
    /// Who asked to go ahead, and whom it would pass.
    Pass(u32, Vec<u32>),
    Open(u32),
}

pub struct Open {
    slot: usize,
    /// The first token of its prompt.
    name: u32,
    tokens: u64,
    capacity: u64,
    sum: u32,
    steer: Steer,
}

impl Open {
    /// `token`, or the next one that may come.
    fn heed(&self, token: u32) -> u32 {
        if let Some(id) = self.steer.force {
            return self.steer.taken(id);
        }
        let Some(allowed) = &self.steer.allowed else {
            return self.steer.taken(token);
        };
        let next = allowed.ids().find(|&id| id >= token);
        let next = next.or(allowed.ids().next()).expect("a mask of none");
        self.steer.taken(next)
    }
}

impl Fake {
    pub fn new(slots: usize, pages: u32) -> Self {
        Self::of_pages(slots, pages, 1, 64)
    }

    /// As [`Fake::new`], for prompts as long as real ones: a page holds 2,048 tokens, a session up to
    /// 262,144, and prompts are read in chunks of 2,048.
    pub fn long(slots: usize, pages: u32) -> Self {
        Self {
            chunk: 2048,
            ..Self::of_pages(slots, pages, 2048, 1 << 18)
        }
    }

    fn of_pages(slots: usize, pages: u32, unit_tokens: u64, most: u64) -> Self {
        let token = KvArray {
            unit_tokens,
            unit_bytes: 16,
        };
        let layout = KvLayout::new(vec![token], most, 16).expect("a valid layout");
        Self {
            pool: KvPool::new(layout, slots, (0..pages).collect(), Nothing),
            closed: Vec::new(),
            fail_on: None,
            chunk: usize::MAX,
            slice: 1,
            cached: 0,
            restores: Vec::new(),
            opened: Vec::new(),
            batches: Vec::new(),
            drew: Vec::new(),
            draw_time: Duration::ZERO,
            stalls: 0,
            right: None,
            rounds: 0,
            told: Vec::new(),
            texts: Vec::new(),
            doubt: false,
            images: Vec::new(),
            steers: false,
            between: false,
            fail_open: None,
            fail_read: None,
            stays: None,
            opens_with: None,
            tight: false,
            calls: RefCell::default(),
        }
    }

    /// What it knows of a prompt with these flags.
    fn kept(&self, prompt: &[u32], flags: &RequestFlags) -> usize {
        let own = self.restores.iter().find(|r| r.0 == prompt[0]);
        match flags.no_prefix {
            true => 0,
            false => own.map_or(self.cached, |r| r.1).min(prompt.len() - 1),
        }
    }

    /// The slice of `n` in this step: `slice` tokens, or with `right` as a round with drafts.
    fn slice(&mut self, n: &Next<'_, Open>, at: usize) -> Vec<u32> {
        if !n.session.steer.is_none() {
            return vec![n.session.heed(n.token.wrapping_add(1))];
        }
        let Some(right) = &self.right else {
            return (1..=self.slice as u32)
                .map(|i| n.token.wrapping_add(i))
                .collect();
        };
        let len = (1 + right[(self.rounds + at) % right.len()]).min(n.most);
        let mut slice = Vec::with_capacity(len);
        for i in 1..=len as u32 {
            let token = n.token.wrapping_add(i);
            slice.push(token);
            if n.end.contains(&token) {
                break;
            }
        }
        slice
    }
}

impl Runner for Fake {
    type Session = Open;
    fn room(&self, tokens: usize) -> std::result::Result<(), Refusal> {
        self.calls.borrow_mut().push(Call::Room(tokens));
        match self.tight {
            true => Err(Refusal::NotNow),
            false => self.pool.check(tokens as u64),
        }
    }
    fn fit(&self, tokens: &[usize]) -> usize {
        self.calls.borrow_mut().push(Call::Fit(tokens.to_vec()));
        let tokens: Vec<u64> = tokens.iter().map(|&n| n as u64).collect();
        self.pool.fit(&tokens)
    }
    fn known(&mut self, prompt: &[u32], flags: &RequestFlags) -> usize {
        self.calls.get_mut().push(Call::Known(prompt[0]));
        self.kept(prompt, flags)
    }
    fn pass(&mut self, next: Prompt<'_>, passed: &[Prompt<'_>]) -> bool {
        let names = passed.iter().map(|p| p.0[0]).collect();
        self.calls.get_mut().push(Call::Pass(next.0[0], names));
        self.stays != Some(next.0[0])
    }
    fn between(&self) -> bool {
        self.between
    }
    fn open(
        &mut self,
        prompt: &[u32],
        shared: Option<usize>,
        tokens: usize,
    ) -> Result<Opened<Open>> {
        self.calls.get_mut().push(Call::Open(prompt[0]));
        if self.fail_open == Some(prompt[0]) {
            return Err(RuntimeError::Invalid("not opened".into()));
        }
        let session = Open {
            name: prompt[0],
            slot: self.pool.open(tokens as u64)?,
            tokens: 0,
            capacity: tokens as u64,
            sum: 0,
            steer: Steer::default(),
        };
        self.opened.push((prompt.to_vec(), shared));
        self.images.push(Vec::new());
        let own = self.opens_with.filter(|o| o.0 == prompt[0]);
        let cached = own.map_or_else(|| self.kept(prompt, &RequestFlags::default()), |o| o.1);
        Ok(Opened { session, cached })
    }
    fn open_request(
        &mut self,
        _: u64,
        flags: &RequestFlags,
        prompt: &[u32],
        shared: Option<usize>,
        tokens: usize,
    ) -> Result<Opened<Open>> {
        let opened = self.open(prompt, shared, tokens)?;
        let ids = flags.images.iter().map(|image| image.id).collect();
        *self.images.last_mut().expect("opened above") = ids;
        Ok(opened)
    }
    fn read(
        &mut self,
        s: &mut Open,
        rest: &[u32],
        _: &Sampling,
        _: &mut Random,
    ) -> Result<Progress> {
        if self.stalls > 0 {
            self.stalls -= 1;
            return Ok(Progress::Read(0));
        }
        if self.fail_read == Some((s.name, s.tokens)) {
            return Err(RuntimeError::Invalid("not read".into()));
        }
        let n = rest.len().min(self.chunk);
        s.tokens += n as u64;
        s.sum = rest[..n].iter().fold(s.sum, |sum, &t| sum.wrapping_add(t));
        self.pool.grow(s.slot, s.tokens, |_, _| Ok(()))?;
        Ok(if n == rest.len() {
            Progress::Drawn(s.heed(s.sum.wrapping_add(1)))
        } else {
            Progress::Read(n)
        })
    }
    fn next(&mut self, batch: &mut [Next<'_, Open>], round: Round) -> Vec<Result<Vec<u32>>> {
        std::thread::sleep(self.draw_time);
        self.batches.push(batch.len());
        let names = batch.iter().map(|n| n.session.name).collect();
        self.drew.push((round, names));
        let drawn = batch
            .iter_mut()
            .enumerate()
            .map(|(at, n)| {
                self.told.push((n.most, n.end.to_vec()));
                self.texts.push(n.text.clone());
                if self.doubt {
                    n.text.learn(3, 0);
                }
                let slice = self.slice(n, at);
                let s = &mut *n.session;
                s.tokens = s.capacity.min(s.tokens + slice.len() as u64);
                self.pool.grow(s.slot, s.tokens, |_, _| Ok(()))?;
                if self.fail_on == Some(n.token) {
                    return Err(RuntimeError::Invalid("no more".into()));
                }
                Ok(slice)
            })
            .collect();
        self.rounds += 1;
        drawn
    }
    fn steer(&mut self, s: &mut Open, steer: Steer) -> Result<()> {
        if !self.steers {
            return Err(RuntimeError::Invalid("this fake heeds nothing".into()));
        }
        s.steer = steer;
        Ok(())
    }
    fn close(&mut self, id: u64, s: Open) {
        self.pool.close(s.slot).expect("an open slot");
        self.closed.push(id);
    }
}
