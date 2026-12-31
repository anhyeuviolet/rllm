//! Prompts that start like an earlier one: their KV and state come back from host memory instead
//! of being read again, bit for bit as if they had been read.
//!
//! Saving. After a chunk of a prompt, its block of KV goes down on a stream of its own, and at
//! the marks of [`snapshot_marks`] the state goes down on the stream of the model. Both go to
//! page-locked buffers ([`Slot`]). A thread waits for each copy, moves the bytes into memory of
//! the store's own and gives them back to the thread of the model, which puts them in. Only
//! tokens read as a prompt are saved: a drawn token runs other kernels, whose bits may differ.
//!
//! When every buffer is taken, the thread of the model waits for one. That costs the card nothing
//! as long as a chunk after the one that is being copied is in its queue.
//!
//! Restoring. The blocks go up on the stream of the model, a few per call of [`Model::read`].
//!
//! Order on the card:
//! - KV down, after the kernels that write it: an event of the main stream. The second stream
//!   has joined the main one by then. Nothing writes these bytes again while the session lives.
//! - KV down, before its pages go: `SessionPages` waits for the whole context. This only works
//!   because the thread of the model queues every copy. The other thread queues nothing.
//! - State down, after the chunk and before the next one writes over it: the same stream.
//! - KV and state up, after the pattern of a fresh page and before the kernels that read them:
//!   the same stream.
//! - Page-locked buffers: [`Slot::copied`].
//!
//! Failing. No room in the store or in memory ends the saving of that prompt and nothing else.
//! If the other thread dies, all is forgotten and nothing is kept any more. An error of the card
//! shows in the call that meets it, as without all this.
use super::front::Piece;
use super::*;
use crate::{
    engine::Opened,
    prefix::{
        Asked, BLOCK, Block, DEFAULT_CAP, Hit, Pending, PrefixStore, Put, Stats, snapshot_marks,
    },
};
use cudarc::driver::result as driver;
use std::{
    collections::VecDeque,
    ops::Range,
    rc::Weak,
    sync::mpsc::{Receiver, Sender, TryRecvError, channel},
    thread::JoinHandle,
};

const _: () = assert!(BLOCK == PREFILL_CHUNK);
// Only a server that asked for a longer context keeps states on the way of a read.
const _: () = assert!(crate::prefix::LONG_READ == DEFAULT_POSITIONS);
/// Page-locked memory that KV goes through: as many blocks as fit, at least two.
const RING_BYTES: usize = 128 << 20;
/// Blocks that one call of [`Model::read`] restores at most. Other sessions wait for a call.
const RESTORE_BLOCKS: usize = 8;

/// Names the bytes that the MTP layer keeps beside those of the model. A change needs another name.
const MTP_PART: &str = "mtp-v1";

/// The two kinds of slots.
const KV: usize = 0;
const STATE: usize = 1;

/// A page-locked buffer for one copy at a time.
struct Slot {
    kind: usize,
    host: PinnedHostBuf,
    /// Recorded after the last copy from or to the buffer. Wait for it before touching the bytes.
    copied: CuEvent,
}

impl Slot {
    fn new(ctx: &Arc<CudaContext>, kind: usize, bytes: usize) -> Result<Self> {
        Ok(Self {
            kind,
            host: PinnedHostBuf::new(ctx, bytes)?,
            copied: CuEvent::blocking(ctx)?,
        })
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        // The other thread drops the buffers it was sent if it dies.
        let _ = self.copied.synchronize();
    }
}

/// Where the bytes in a slot belong.
enum Part {
    /// A block of the prompt, the bytes of each array, and those of each extra behind them.
    Block(usize, Arc<[usize]>, Vec<usize>),
    /// The state after so many tokens: what the host adds in front, the bytes of the card, and
    /// those of the extra behind them, 0 without one.
    State(usize, Vec<u8>, [usize; 2]),
    #[cfg(test)]
    Panic,
}

struct Job {
    writer: u64,
    slot: Slot,
    part: Part,
}

enum Bytes {
    Block(usize, Arc<Block>),
    State(usize, Vec<u8>, Option<Vec<u8>>),
}

struct Done {
    writer: u64,
    slot: Slot,
    /// None without memory for them, or after an error of the card.
    bytes: Option<Bytes>,
}

/// Appends to a vector that may not abort the process when memory runs out.
fn append(to: &mut Vec<u8>, part: &[u8]) -> Option<()> {
    to.try_reserve_exact(part.len()).ok()?;
    to.extend_from_slice(part);
    Some(())
}

impl Part {
    fn take(self, mut from: &[u8]) -> Option<Bytes> {
        Some(match self {
            Self::Block(index, sizes, beside) => {
                let mut arrays = |sizes: &[usize]| -> Option<Vec<Vec<u8>>> {
                    let one = |&bytes: &usize| {
                        let mut array = Vec::new();
                        append(&mut array, from.split_off(..bytes)?)?;
                        Some(array)
                    };
                    sizes.iter().map(one).collect()
                };
                let (own, beside) = (arrays(&sizes)?, arrays(&beside)?);
                Bytes::Block(index, Arc::new(Block::with_extras(own, beside)))
            }
            Self::State(at, mut head, [bytes, beside]) => {
                append(&mut head, from.split_off(..bytes)?)?;
                let mut extra = Vec::new();
                append(&mut extra, from.split_off(..beside)?)?;
                Bytes::State(at, head, (beside > 0).then_some(extra))
            }
            #[cfg(test)]
            Self::Panic => panic!("the test asked for it"),
        })
    }
}

/// The thread that moves bytes out of the page-locked buffers. It must never queue work on the
/// card, see the module notes.
fn move_out(jobs: Receiver<Job>, done: Sender<Done>) {
    for Job { writer, slot, part } in jobs {
        // The streams of the model meet an error of the card themselves and report it.
        let copied = slot.copied.synchronize().ok();
        let bytes = copied.and_then(|()| part.take(slot.host.as_slice()));
        let back = Done {
            writer,
            slot,
            bytes,
        };
        if done.send(back).is_err() {
            return;
        }
    }
}

/// A prompt that is being saved.
pub(super) struct Writer {
    /// The serial of its session.
    id: u64,
    pending: Pending,
    /// Gone once the session has nothing more to save, or is gone itself.
    session: Weak<()>,
    /// Copies that have not come back.
    in_flight: usize,
}

/// What [`Model::open_prompt`] found out about a prompt. The session keeps it while it reads.
pub(super) struct Plan {
    prompt: Vec<u32>,
    /// Until all of it is on the card. It keeps the bytes whatever the store drops.
    pub(super) hit: Option<Hit>,
    /// Blocks that the store did not have.
    blocks: Range<usize>,
    /// Where to save the state, ascending.
    marks: Vec<usize>,
    /// Present while there is more to save.
    pub(super) writing: Option<Rc<()>>,
}

impl Plan {
    /// Whether `rest` is the prompt from `past` on.
    pub(super) fn follows(&self, past: usize, rest: &[u32]) -> bool {
        self.prompt.get(past..) == Some(rest)
    }
}

/// What the kept prefixes hold and what they were good for.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefixStats {
    pub store: Stats,
    /// Prompts opened, those of them that started like a kept one, and the tokens that these did
    /// not have to read.
    pub prompts: u64,
    pub hits: u64,
    pub hit_tokens: u64,
    /// Prompts whose saving ended early, for want of memory or room.
    pub cut_short: u64,
    /// The thread that saves has died. Nothing is kept any more, and every prompt is read from
    /// the start.
    pub failed: bool,
}

/// The kept prefixes and all it takes to bring them down and up again.
pub(super) struct Reuse {
    pub(super) store: PrefixStore,
    /// Bytes of a block in every KV array.
    sizes: Arc<[usize]>,
    pub(super) state_bytes: usize,
    /// Bytes that an attached MTP layer adds to a block at most, and to the state. 0 without.
    beside: [usize; 2],
    main: Arc<CudaStream>,
    /// Takes KV down beside the main stream.
    pub(super) down: Arc<CudaStream>,
    kv_written: CuEvent,
    slots: [VecDeque<Slot>; 2],
    jobs: Option<Sender<Job>>,
    done: Receiver<Done>,
    thread: Option<JoinHandle<()>>,
    /// Jobs that have not come back, of writers that have ended too.
    in_flight: usize,
    pub(super) writers: Vec<Writer>,
    prompts: u64,
    hits: u64,
    hit_tokens: u64,
    cut_short: u64,
    failed: bool,
}

impl Drop for Reuse {
    fn drop(&mut self) {
        // No copy may use a buffer when it goes.
        let _ = self.main.synchronize();
        let _ = self.down.synchronize();
        drop(self.jobs.take());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl Reuse {
    fn new(
        main: &Arc<CudaStream>,
        store: PrefixStore,
        sizes: Vec<usize>,
        state_bytes: usize,
        beside: [usize; 2],
    ) -> Result<Self> {
        let ctx = main.context();
        let block = sizes.iter().sum::<usize>() + beside[KV];
        let slots = |kind, count: usize, bytes| -> Result<VecDeque<Slot>> {
            (0..count).map(|_| Slot::new(ctx, kind, bytes)).collect()
        };
        let slots = [
            slots(KV, (RING_BYTES / block).max(2), block)?,
            slots(STATE, 1, state_bytes + beside[STATE])?,
        ];
        let (jobs, todo) = channel();
        let (back, done) = channel();
        let card = ctx.clone();
        let thread = std::thread::Builder::new()
            .name("rllm-prefix".into())
            .spawn(move || {
                // `bind_to_thread` would take an error that the thread of the model has to see.
                rllm_cuda::context::claim(&card);
                // SAFETY: `card` keeps the context for as long as the thread runs.
                let _ = unsafe { driver::ctx::set_current(card.cu_ctx()) };
                move_out(todo, back);
            })?;
        Ok(Self {
            store,
            sizes: sizes.into(),
            state_bytes,
            beside,
            main: main.clone(),
            down: ctx.new_stream()?,
            kv_written: CuEvent::new(ctx)?,
            slots,
            jobs: Some(jobs),
            done,
            thread: Some(thread),
            in_flight: 0,
            writers: Vec::new(),
            prompts: 0,
            hits: 0,
            hit_tokens: 0,
            cut_short: 0,
            failed: false,
        })
    }

    /// Puts what came back into the store, in the order it was saved.
    fn put(&mut self, done: Done) {
        self.in_flight -= 1;
        self.slots[done.slot.kind].push_back(done.slot);
        let Some(i) = self.writers.iter().position(|w| w.id == done.writer) else {
            return;
        };
        let writer = &mut self.writers[i];
        writer.in_flight -= 1;
        let pending = &mut writer.pending;
        let put = match done.bytes {
            Some(Bytes::Block(index, block)) => Some(self.store.put_block(pending, index, block)),
            Some(Bytes::State(at, state, extra)) => {
                Some(self.store.put_snapshot_with(pending, at, state, extra))
            }
            None => None,
        };
        if !matches!(put, Some(Put::Added | Put::Present)) {
            self.cut_short += 1;
            self.end(i);
        }
    }

    fn end(&mut self, i: usize) {
        let writer = self.writers.swap_remove(i);
        self.store.end(writer.pending);
    }

    /// The other thread is dead, and the buffers it had are gone. Ends all saving and empties the
    /// store.
    fn give_up(&mut self) {
        if std::mem::replace(&mut self.failed, true) {
            return;
        }
        eprintln!("the thread that keeps prefixes died: every prompt is read from the start");
        while let Ok(done) = self.done.try_recv() {
            self.put(done);
        }
        self.in_flight = 0;
        self.cut_short += self.writers.len() as u64;
        while !self.writers.is_empty() {
            self.end(0);
        }
        self.store.clear();
    }

    /// Waits for one copy to come back.
    fn wait(&mut self) {
        match self.done.recv() {
            Ok(done) => self.put(done),
            Err(_) => self.give_up(),
        }
    }

    /// Takes in what came back by now, and ends the writers that wait for nothing more.
    pub(super) fn collect(&mut self) {
        loop {
            match self.done.try_recv() {
                Ok(done) => self.put(done),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => return self.give_up(),
            }
        }
        let over = |w: &Writer| w.in_flight == 0 && w.session.strong_count() == 0;
        while let Some(i) = self.writers.iter().position(over) {
            self.end(i);
        }
    }

    /// As `collect`, after waiting for every copy on its way.
    pub(super) fn settle(&mut self) {
        while self.in_flight > 0 {
            self.wait();
        }
        self.collect();
    }

    /// A free buffer that no copy uses any more.
    fn slot(&mut self, kind: usize) -> Result<Slot> {
        while self.slots[kind].is_empty() && self.in_flight > 0 {
            self.wait();
        }
        let Some(slot) = self.slots[kind].pop_front() else {
            // They went with the other thread. A session may still have a prefix to restore.
            let bytes = [self.sizes.iter().sum(), self.state_bytes][kind];
            return Slot::new(self.main.context(), kind, bytes + self.beside[kind]);
        };
        slot.copied.synchronize()?;
        Ok(slot)
    }

    /// Gives the buffer of a copy that could not be queued back, once no part of it is on its way.
    fn abandon(&mut self, slot: Slot) {
        let _ = self.main.synchronize();
        let _ = self.down.synchronize();
        self.slots[slot.kind].push_back(slot);
    }

    /// Looks for the start of `prompt` and decides what to save of the rest. One that `drafts` has
    /// the MTP layer behind it, and takes only what was kept with it: with less it could not draft.
    /// The blocks that touch one of `images` have keys that hold the image too.
    fn plan(
        &mut self,
        id: u64,
        prompt: &[u32],
        shared: Option<usize>,
        drafts: bool,
        images: &[PromptImage],
    ) -> Plan {
        // What the prompt before this one saved last may still be on its way, and the next turn
        // of a conversation needs just that. The card is done with it, so this is a few copies
        // in host memory.
        self.settle();
        self.prompts += 1;
        if self.failed {
            return Plan {
                prompt: prompt.to_vec(),
                hit: None,
                blocks: 0..0,
                marks: Vec::new(),
                writing: None,
            };
        }
        let mut pending = self.store.begin_with_images(prompt, drafts, images);
        let hit = self.store.find(&mut pending);
        let from = hit.as_ref().map_or(0, |h| h.tokens);
        self.hits += u64::from(hit.is_some());
        self.hit_tokens += from as u64;
        let beside = if drafts { self.beside } else { [0; 2] };
        let block = self.sizes.iter().sum::<usize>() + beside[KV];
        let state = self.state_bytes + beside[STATE];
        let mut marks = snapshot_marks(prompt.len(), from, pending.common(), shared);
        marks.retain(|at| self.store.fits(at / BLOCK, block, state));
        let end = marks.last().map_or(0, |at| at / BLOCK);
        let blocks = self.store.missing(&mut pending)..end;
        let writing = (!marks.is_empty()).then(|| Rc::new(()));
        match &writing {
            Some(session) => self.writers.push(Writer {
                id,
                pending,
                session: Rc::downgrade(session),
                in_flight: 0,
            }),
            None => self.store.end(pending),
        }
        Plan {
            prompt: prompt.to_vec(),
            hit,
            blocks,
            marks,
            writing,
        }
    }

    /// Queues a copy of `from` into a buffer, on the stream of the model or beside it.
    fn bring_down(&mut self, kind: usize, from: &[(u64, usize)]) -> Result<Slot> {
        let mut slot = self.slot(kind)?;
        let queue = |slot: &mut Slot| -> Result<()> {
            let stream = match kind {
                KV => {
                    self.kv_written.record(&self.main)?;
                    self.kv_written.wait_on(&self.down)?;
                    &self.down
                }
                // The next chunk writes over the state in place, and only this being its stream
                // keeps that behind the copy. Do not count on a test to notice another stream: the
                // driver of one card (an RTX 4060 Ti) runs the copies of all streams in one queue.
                _ => &self.main,
            };
            let mut at = 0;
            for &(address, bytes) in from {
                assert!(at + bytes <= slot.host.len());
                let to = slot.host.as_mut_ptr().wrapping_byte_add(at);
                memcpy_dtoh_async(to, address, bytes, stream)?;
                at += bytes;
            }
            slot.copied.record(stream)
        };
        match queue(&mut slot) {
            Ok(()) => Ok(slot),
            Err(e) => {
                self.abandon(slot);
                Err(e)
            }
        }
    }

    /// Starts to save one part of a prompt. False when its saving has ended.
    fn save(&mut self, writer: u64, from: &[(u64, usize)], part: Part) -> Result<bool> {
        let kind = match part {
            Part::State(..) => STATE,
            _ => KV,
        };
        if !self.writers.iter().any(|w| w.id == writer) {
            return Ok(false);
        }
        let slot = self.bring_down(kind, from)?;
        let jobs = self.jobs.as_ref().expect("present until the drop");
        if let Err(job) = jobs.send(Job { writer, slot, part }) {
            self.abandon(job.0.slot);
            self.give_up();
            return Ok(false);
        }
        self.in_flight += 1;
        // Waiting for the buffer may have ended it.
        let writer = self.writers.iter_mut().find(|w| w.id == writer);
        Ok(writer.map(|w| w.in_flight += 1).is_some())
    }

    /// Has the other thread panic, at its turn.
    #[cfg(test)]
    pub(super) fn break_thread(&mut self) -> Result<()> {
        let (writer, slot, part) = (u64::MAX, self.slot(KV)?, Part::Panic);
        let jobs = self.jobs.as_ref().expect("present until the drop");
        if jobs.send(Job { writer, slot, part }).is_ok() {
            self.in_flight += 1;
        }
        Ok(())
    }

    /// Queues copies of host bytes to the card, on the stream of the model.
    fn bring_up<'b>(
        &mut self,
        kind: usize,
        parts: impl Iterator<Item = ((u64, usize), &'b [u8])>,
    ) -> Result<()> {
        let mut slot = self.slot(kind)?;
        let queue = |slot: &mut Slot| -> Result<()> {
            let mut at = 0;
            for ((address, bytes), part) in parts {
                let to = slot.host.as_mut_slice().get_mut(at..at + bytes);
                let to = to.filter(|_| part.len() == bytes);
                let to = to.ok_or_else(|| invalid("a kept prefix has another shape"))?;
                to.copy_from_slice(part);
                memcpy_htod_async(address, to.as_ptr().cast(), bytes, &self.main)?;
                at += bytes;
            }
            slot.copied.record(&self.main)
        };
        match queue(&mut slot) {
            Ok(()) => {
                self.slots[kind].push_back(slot);
                Ok(())
            }
            Err(e) => {
                self.abandon(slot);
                Err(e)
            }
        }
    }
}

fn invalid(what: &str) -> RuntimeError {
    RuntimeError::Invalid(what.into())
}

impl Session {
    /// Address and size of every array that each chunk writes over. The KV is not among them:
    /// a chunk only adds to it. A new field fails to compile here until it is sorted in.
    fn recurrent(&self, stream: &CudaStream) -> Vec<(u64, usize)> {
        let parts = self.recurrent_parts(stream).into_iter();
        parts.map(|(_, array)| array).collect()
    }

    /// As `recurrent`, each array with what it is: the order is that of `recurrent`, two arrays
    /// for every DeltaNet layer, one for every QSA layer, the PLE history last. A band of layers
    /// picks its own by layer from here.
    pub(super) fn recurrent_parts(&self, stream: &CudaStream) -> Vec<(Piece, (u64, usize))> {
        fn whole<T>(array: &Scratch<T>, stream: &CudaStream) -> (u64, usize) {
            (array.device_ptr(stream).0, array.len() * size_of::<T>())
        }
        let mut out = Vec::new();
        for (i, state) in self.layers.iter().enumerate() {
            match state {
                State::Delta(DeltaCache { conv, state }) => {
                    out.extend([
                        (Piece::Conv(i), whole(conv, stream)),
                        (Piece::State(i), whole(state, stream)),
                    ]);
                }
                State::Qsa(cache) => {
                    let QsaCache {
                        format: _,
                        keys: _,
                        values: _,
                        beside: _,
                        compressed: _,
                        tail,
                        past: _,
                        capacity: _,
                    } = &**cache;
                    out.push((Piece::Tail(i), whole(tail, stream)));
                }
            }
        }
        let PleCache { history } = &self.ple;
        out.push((Piece::PleHistory, whole(history, stream)));
        out
    }
}

/// The n-gram history in front of a snapshot: the number of tokens, then each.
fn context_bytes(history: &NgramHistory) -> Result<Vec<u8>> {
    let context = history.context(0);
    let context = context.ok_or_else(|| invalid("a session without an n-gram history"))?;
    let mut out = (context.len() as u64).to_le_bytes().to_vec();
    out.extend(context.iter().flat_map(|id| id.to_le_bytes()));
    Ok(out)
}

/// Splits a snapshot into what `context_bytes` gave and the bytes of the card.
pub(super) fn split_context(snapshot: &[u8]) -> Option<(Vec<i64>, &[u8])> {
    let (count, rest) = snapshot.split_first_chunk::<8>()?;
    let bytes = usize::try_from(u64::from_le_bytes(*count)).ok()?;
    let (context, rest) = rest.split_at_checked(bytes.checked_mul(8)?)?;
    let words = context.as_chunks::<8>().0.iter();
    Some((words.map(|&w| i64::from_le_bytes(w)).collect(), rest))
}

impl Model<'_> {
    /// Keeps the start of every prompt that comes through [`Model::open_prompt`] in host memory,
    /// up to `cap` bytes or [`DEFAULT_CAP`], for later prompts that start alike. Off until this
    /// is called. Takes about 200 MiB of page-locked memory besides, and needs a free session.
    ///
    /// Call it once in a process. The memory of a store that goes stays with the process: glibc
    /// takes blocks of this size from the arena of the thread that asks, and gives an arena back
    /// from its end only, and each further call brings a thread with another arena. A store that
    /// lives on gives back the pages of the blocks it drops ([`crate::prefix::empty_bin`]).
    pub fn keep_prefixes(&mut self, cap: Option<usize>) -> Result<()> {
        let (Some(kv), Some(_)) = (&self.kv, &self.accel) else {
            return Err(invalid(
                "only a resident model with paged KV can keep prefixes, and not a `profile` build",
            ));
        };
        let sizes = kv.block_bytes(BLOCK as u64);
        let sizes = sizes.ok_or_else(|| invalid("a block of KV does not end a group"))?;
        let manifest = &self.pool.loaded().placement.manifest_sha256;
        let cap = cap.unwrap_or(DEFAULT_CAP);
        // What is kept beside an MTP layer has keys of its own, though its blocks are the same.
        let format = match &self.mtp {
            Some(_) => format!("{}+{MTP_PART}", kv.format().name),
            None => kv.format().name.into(),
        };
        let mut store = PrefixStore::with_cap(&format, manifest, cap);
        let (bin, dropped) = channel();
        store.drop_into(bin);
        // Ends with the store.
        std::thread::Builder::new()
            .name("rllm-prefix-bin".into())
            .spawn(move || crate::prefix::empty_bin(dropped))?;
        let state = self.bare_session(1)?.recurrent(&self.stream);
        let state = state.iter().map(|(_, bytes)| bytes).sum();
        let mut beside = [0; 2];
        if let Some(mtp) = &self.mtp {
            let block = mtp.kv.block_bytes(BLOCK as u64);
            let block = block.ok_or_else(|| invalid("a block of KV does not end a group"))?;
            beside[KV] = block.iter().sum();
            beside[STATE] = mtp.snapshot_bytes();
        }
        self.reuse = Some(Reuse::new(&self.stream, store, sizes, state, beside)?);
        Ok(())
    }

    /// What the kept prefixes hold, as of the last prompt that was opened, read or closed. None
    /// while [`Model::keep_prefixes`] is off.
    pub fn prefix_stats(&self) -> Option<PrefixStats> {
        self.reuse.as_ref().map(|r| PrefixStats {
            store: r.store.stats(),
            prompts: r.prompts,
            hits: r.hits,
            hit_tokens: r.hit_tokens,
            cut_short: r.cut_short,
            failed: r.failed,
        })
    }

    /// The bytes that a prompt of `tokens` tokens takes in the store, with what the MTP layer keeps
    /// beside it. With a smaller cap its end is never kept, and the next turn of the same
    /// conversation reads it all again. None while [`Model::keep_prefixes`] is off.
    pub fn kept_need(&self, tokens: usize) -> Option<usize> {
        let reuse = self.reuse.as_ref()?;
        let blocks = snapshot_marks(tokens, 0, 0, None).last().copied()? / BLOCK;
        let block = reuse.sizes.iter().sum::<usize>() + reuse.beside[KV];
        let state = reuse.state_bytes + reuse.beside[STATE];
        Some(PrefixStore::need(blocks, block, state))
    }

    /// Bytes that an attached MTP layer adds to a kept block and to a kept state. None while
    /// [`Model::keep_prefixes`] is off.
    pub fn kept_beside(&self) -> Option<[usize; 2]> {
        self.reuse.as_ref().map(|r| r.beside)
    }

    /// Bytes of each KV array of a kept block. None while [`Model::keep_prefixes`] is off.
    pub(super) fn kept_block_sizes(&self) -> Option<Vec<usize>> {
        self.reuse.as_ref().map(|r| r.sizes.to_vec())
    }

    /// Waits until everything saved so far is in the store. Nobody has to call this.
    pub fn settle_prefixes(&mut self) {
        if let Some(reuse) = &mut self.reuse {
            reuse.settle();
        }
    }

    /// The tokens at the start of `prompt` that would come from host memory if it opened now, with
    /// `images` and with the MTP layer behind it if `drafts` says so. Changes nothing of what is
    /// kept, nor what goes first when room is needed. A prompt that starts like no other costs the hash
    /// of one block.
    pub fn known(&mut self, prompt: &[u32], drafts: bool, images: &[PromptImage]) -> usize {
        let drafts = drafts && self.mtp.is_some();
        let Some(reuse) = self.reuse.as_mut().filter(|reuse| !reuse.failed) else {
            return 0;
        };
        // What the last prompt saved may still be on its way, as in `Reuse::plan`.
        reuse.settle();
        reuse.store.known(prompt, drafts, images)
    }

    /// As [`PrefixStore::hold`], for prompts whose flag says whether they open with drafts: whether
    /// `next` can be read before the prompts `passed` without costing one of them what is kept for it.
    /// Counts as no hit.
    pub fn hold(&mut self, next: Asked<'_>, passed: &[Asked<'_>]) -> bool {
        let layer = self.mtp.is_some();
        let Some(reuse) = self.reuse.as_mut().filter(|reuse| !reuse.failed) else {
            return true;
        };
        reuse.settle();
        let passed: Vec<Asked<'_>> = (passed.iter())
            .map(|&(prompt, drafts, images)| (prompt, drafts && layer, images))
            .collect();
        let block = reuse.sizes.iter().sum::<usize>() + reuse.beside[KV];
        // The host adds the n-gram history, a few words.
        let state = reuse.state_bytes + reuse.beside[STATE] + (64 << 10);
        reuse.store.hold(&next, &passed, block, state)
    }

    /// Opens a session of up to `capacity` tokens for `prompt`, which has to go through
    /// [`Model::read`]. The tokens that `cached` counts come from host memory there, and what
    /// other prompts may use is kept. `shared` is as in [`crate::engine::Job::shared`].
    pub fn open_prompt(
        &mut self,
        prompt: &[u32],
        shared: Option<usize>,
        capacity: usize,
    ) -> Result<Opened<Session>> {
        self.open_prompt_for(prompt, shared, capacity, true)
    }

    /// As [`Model::open_prompt`], for a prompt whose answer is not drafted if `drafts` is false. Then
    /// it is read, saved and restored as without an MTP layer: what it saves is good for others
    /// like it, and a later prompt with drafts reads it again and fills in what is missing.
    pub fn open_prompt_for(
        &mut self,
        prompt: &[u32],
        shared: Option<usize>,
        capacity: usize,
        drafts: bool,
    ) -> Result<Opened<Session>> {
        self.open_prompt_images(prompt, shared, capacity, drafts, Vec::new())
    }

    /// As [`Model::open_prompt_for`], for a prompt with `images` ([`Session::set_images`]). What is
    /// kept of it and what it finds there holds the images too.
    pub fn open_prompt_images(
        &mut self,
        prompt: &[u32],
        shared: Option<usize>,
        capacity: usize,
        drafts: bool,
        images: Vec<PromptImage>,
    ) -> Result<Opened<Session>> {
        check_images(&images, prompt.len()).map_err(|e| invalid(&e))?;
        let mut session = self.session_for(capacity, drafts)?;
        session.client = true;
        session.set_images(images)?;
        let mut cached = 0;
        if let Some(reuse) = &mut self.reuse {
            let (serial, drafts) = (session.serial, session.drafts());
            // Every test that opens a prompt holds `Model::known` to what the prompt then finds.
            #[cfg(test)]
            let known = {
                reuse.settle();
                reuse.store.known(prompt, drafts, &session.images)
            };
            let plan = reuse.plan(serial, prompt, shared, drafts, &session.images);
            cached = plan.hit.as_ref().map_or(0, |h| h.tokens);
            #[cfg(test)]
            assert_eq!(known, cached);
            session.plan = Some(Box::new(plan));
        }
        Ok(Opened { session, cached })
    }

    /// As [`Model::open_prompt`], for a prompt that goes through a front only if `pipe` says so
    /// ([`Session::set_pipe`]): off, it is counted as passed by for `off`.
    pub fn open_prompt_with(
        &mut self,
        prompt: &[u32],
        shared: Option<usize>,
        capacity: usize,
        pipe: bool,
    ) -> Result<Opened<Session>> {
        let mut opened = self.open_prompt(prompt, shared, capacity)?;
        opened.session.set_pipe(pipe);
        Ok(opened)
    }

    /// Drops a session. Better than a plain drop, after which the blocks that it saved for
    /// nothing stay until the next prompt. A prompt of it on its way through the front is let go
    /// there. A chunk of it staged for the next read goes with it: no prompt of it is on its way
    /// any more. Another prompt that is on its way goes on as if this one had never been.
    pub fn close(&mut self, session: Session) {
        if let Some(front) = &mut self.front {
            front.cancel(session.serial);
        }
        if let Some(accel) = &mut self.accel {
            accel.staged.take(session.serial);
        }
        self.on_the_way.remove(session.serial);
        drop(session);
        if let Some(reuse) = &mut self.reuse {
            reuse.collect();
        }
    }

    /// Starts to save what the last chunk of `session` completed, and what the MTP layer read of
    /// it. Must come before the next one is staged: that moves the n-gram history on.
    pub(super) fn save(
        &mut self,
        session: &mut Session,
        mut follower: Option<&mut Follower<'_>>,
    ) -> Result<()> {
        let at = session.len();
        let (Some(reuse), Some(pages), Some(mut plan)) =
            (&mut self.reuse, &session.pages, session.plan.take())
        else {
            return Ok(());
        };
        reuse.collect();
        if plan.writing.is_some() && at.is_multiple_of(BLOCK) {
            let (id, index) = (session.serial, at / BLOCK - 1);
            let mut more = true;
            if plan.blocks.contains(&index) {
                let mut from = pages.block(index, &reuse.sizes);
                let beside = follower
                    .as_deref_mut()
                    .map_or(Vec::new(), |f| f.block(index));
                let extras = beside.iter().map(|(_, bytes)| *bytes).collect();
                from.extend(beside);
                more = reuse.save(id, &from, Part::Block(index, reuse.sizes.clone(), extras))?;
            }
            if more && plan.marks.first() == Some(&at) {
                plan.marks.remove(0);
                let head = context_bytes(&session.history)?;
                let mut from = session.recurrent(&self.stream);
                let beside = follower.map_or(Vec::new(), |f| f.state(&self.stream, at));
                let extra = beside.iter().map(|(_, bytes)| bytes).sum();
                from.extend(beside);
                more = reuse.save(id, &from, Part::State(at, head, [reuse.state_bytes, extra]))?;
                more &= !plan.marks.is_empty();
            }
            if !more {
                // The writer ends when the last copy is back.
                plan.writing = None;
            }
        }
        session.plan = Some(plan);
        Ok(())
    }

    /// Brings the next blocks of the prefix that `session` opened with to the card, and with the
    /// last one the state. So for the MTP layer, whose part goes along if it is whole.
    pub(super) fn restore(
        &mut self,
        session: &mut Session,
        mut follower: Option<&mut Follower<'_>>,
    ) -> Result<Progress> {
        let first = session.len() / BLOCK;
        let (Some(reuse), Some(plan)) = (&mut self.reuse, &mut session.plan) else {
            return Err(invalid("nothing to restore"));
        };
        let hit = plan
            .hit
            .take()
            .ok_or_else(|| invalid("nothing to restore"))?;
        let last = hit.blocks.len().min(first + RESTORE_BLOCKS);
        let tokens = (last - first) * BLOCK;
        session.broken = true;
        session.grow(tokens)?;
        let pages = session.pages.as_ref();
        let pages = pages.ok_or_else(|| invalid("the KV of the session is not paged"))?;
        let beside = follower.as_deref_mut();
        let beside = beside.map_or(Vec::new(), |f| f.blocks_up(&hit, first..last));
        let mut beside = beside.into_iter();
        for (index, block) in (first..).zip(&hit.blocks[first..last]) {
            let to = pages.block(index, &reuse.sizes).into_iter();
            let own = to.zip(block.arrays().iter().map(|a| &**a));
            reuse.bring_up(KV, own.chain(beside.next().unwrap_or_default()))?;
        }
        if last == hit.blocks.len() {
            let split = split_context(&hit.snapshot);
            let (context, mut rest) = split.ok_or_else(|| invalid("a snapshot is cut short"))?;
            session.history.resume_slot(0, &context)?;
            let to = session.recurrent(&self.stream);
            if to.iter().map(|(_, bytes)| bytes).sum::<usize>() != rest.len() {
                return Err(invalid("a snapshot has another shape"));
            }
            let parts = to.into_iter().map(|(address, bytes)| {
                let (part, after) = rest.split_at(bytes);
                rest = after;
                ((address, bytes), part)
            });
            let beside = follower.map_or(Vec::new(), |f| f.state_up(&self.stream, &hit));
            reuse.bring_up(STATE, parts.chain(beside))?;
            session.restored = true;
        } else if let Some(plan) = &mut session.plan {
            plan.hit = Some(hit);
        }
        session.advance(tokens);
        session.broken = false;
        Ok(Progress::Read(tokens))
    }
}
