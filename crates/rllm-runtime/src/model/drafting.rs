//! The MTP layer inside the model. [`Model`] holds the layer once it is attached, and every session
//! its part of it, so nobody outside has to keep the two together:
//! - [`Model::session`], [`Model::open_prompt`] and the like open both parts, and closing or
//!   dropping the session gives the pages of both back;
//! - [`Model::room`] asks the pool of the model alone. The pool of the layer never refuses a request
//!   or makes it wait: a session that it has no room for opens without drafts, counted. One that it
//!   has room for gets all its pages at once, so it never runs out of them later;
//! - [`Model::read`] reads for both, whether the start of the prompt is restored from host memory
//!   and whether its chunks go through a second card;
//! - [`Model::step_drafting`] is the round. [`Model::step`] and [`Model::step_window`] do not know
//!   of the layer: a session that they step falls behind, and drafts no more.
//!
//! Without an attached layer, and for a session that opened without drafts, nothing is launched or
//! allocated that was not before.
//!
//! Kept prefixes. At position `p` the layer reads token `p + 1`. So up to the end of block `b` it
//! can only have read the positions before `(b + 1) * BLOCK - 1`, whatever comes next, and that is
//! what is kept with the block: its rows one back, and the groups of the index that are full by
//! then, which are one back too. Beside the state of the model it keeps the open group of the
//! index, its tokens and what they give so far, and the hidden row of the last position, which
//! waits for the next token. See [`Mtp::read_behind`] for why a prompt read from the start has the
//! same bits.
//!
//! Plain steps. A round in which nobody drafts is a plain step whose graph also writes the hidden row
//! of every session with drafts where that row waits for the layer ([`Kept`]).
//!
//! Failing. If anything of the layer fails for a session, [`Session::drafts`] is false from then on
//! and its answer is what it would be. The others keep theirs. [`Model::draft_stats`] counts it.
//! What a round cannot have for the layer, the buffers or a graph of a step that keeps its rows or
//! the buffers of a window, makes it a plain step: it costs the drafters of that round, never an
//! answer.
use super::{
    mtp::{DraftHead, MTP_DEPTH, Mtp, MtpSession},
    round::{Drawn, Follower, Turn},
    *,
};
use crate::{
    engine::Round,
    governor::{Governor, Scales, Seat, Stall, Text, Took},
    prefix::{BLOCK, Hit},
};
use cudarc::driver::{CudaFunction, CudaSlice, LaunchConfig, PushKernelArg};
use std::{collections::BTreeMap, ops::Range};

const WIDTH: usize = 8192;

/// Address and size of an array on the card.
type Place = (u64, usize);

/// Where the MTP layer failed a session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    /// Its part of the session did not open.
    Open,
    /// Behind a chunk of the prompt.
    Read,
    /// When its part of a kept prefix was to go down.
    Save,
    /// When its part of a kept prefix was to come up.
    Restore,
    /// In a round: a draft, or the reading of rows that waited.
    Round,
}

impl Stage {
    pub const ALL: [Self; 5] = [
        Self::Open,
        Self::Read,
        Self::Save,
        Self::Restore,
        Self::Round,
    ];
    pub fn name(self) -> &'static str {
        ["open", "read", "save", "restore", "round"][self as usize]
    }
}

/// What became of the drafts of all sessions so far.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DraftStats {
    /// Sessions that opened with the MTP layer behind them.
    pub sessions: u64,
    /// Sessions that opened without it while it was attached: those that asked for no drafts, and
    /// the warm-ups of a front.
    pub without: u64,
    /// Sessions that asked for drafts and opened without them, because the pool of the layer had
    /// no room for them. They count among the faults of [`Stage::Open`] too.
    pub no_room: u64,
    /// Sessions that went on without it, in the order of [`Stage::ALL`]. Each counts once.
    pub faults: [u64; 5],
    /// Why the last of them did.
    pub last_fault: Option<String>,
    /// Rounds of [`Model::step_governed`], and of those the plain steps.
    pub steps: u64,
    pub plain: u64,
    /// Rounds of a session in which the model checked drafts, those drafts, and the right ones.
    pub rounds: u64,
    pub drafted: u64,
    pub accepted: u64,
    /// The right drafts by their place: right after the token that was settled, then the next.
    pub accepted_at: [u64; MTP_DEPTH],
    /// The depths that ran, of every session in every round: what the governor chose, less what
    /// an end token or the rows of the window cut off. Sessions that failed in it are not counted.
    pub depths: [u64; MTP_DEPTH + 1],
    /// Rows of the model that the layer read without drafting from them.
    pub caught_up: u64,
    /// Time of the rounds: the reading of rows that waited without a draft, the drafts with the
    /// rows they read, and all of it.
    pub catch_up_time: Duration,
    pub guess_time: Duration,
    pub round_time: Duration,
    /// Rounds that recorded nothing, by what ran in them: the times that the tables of the
    /// governor stand for. Not those beside the reading of a prompt, which are in `read_mixes`.
    pub mixes: BTreeMap<Mix, MixTimes>,
    /// Rounds of [`Model::step_governed`] beside the reading of a prompt, which teach the governor
    /// no time, what they waited at their start for the card to end the chunk that was read before
    /// them, and those that recorded nothing by what ran in them, as `mixes`. A [`Round::Further`]
    /// is none of them.
    pub reading: u64,
    pub read_wait: Duration,
    pub read_mixes: BTreeMap<Mix, MixTimes>,
    /// Rounds in which the governor left at depth 0 a session that could draft, and of those the
    /// rounds in which it left every such session there. The plain step that comes every so many
    /// rounds to keep its time known counts in neither. Those beside a read count, where the share
    /// of the read may be what held them.
    pub held: u64,
    pub held_all: u64,
    /// Rounds in which a session drafted one token to look, after rounds in which nobody drafted
    /// who could ([`crate::governor::HOLD`]).
    pub looks: u64,
}

/// Sessions of a round, those of them that drafted, the steps of its drafts (the deepest depth)
/// and its drafts in all. Plain steps have no steps.
pub type Mix = [usize; 4];

/// What rounds of one [`Mix`] took together.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MixTimes {
    pub rounds: u64,
    /// The drafts with the reading of waiting rows, and all else.
    pub draft: Duration,
    pub rest: Duration,
}

/// What the recorded graphs of one kind are.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Graphs {
    /// Held now.
    pub held: usize,
    /// The free memory of the card that went while each graph held now was recorded. The card
    /// counts it in units of some MiB, so one graph can say 0 or a whole unit. A graph that goes
    /// gives the driver nothing back, but the next ones take that memory again: one recorded after
    /// another went says about 0, so this falls while the card holds as much.
    pub bytes: usize,
    /// The most that `bytes` was so far: what the card holds for these graphs at least.
    pub most_bytes: usize,
    /// Recorded so far, and of those the ones that went, for others or all at once (another draft
    /// head, the shapes of before, in tests): `held` is `recorded - evicted`.
    pub recorded: u64,
    pub evicted: u64,
    /// Time spent recording them.
    pub recording: Duration,
    /// Launches of a shape that came for the first time, which ran without a graph. Only drafts.
    pub unrecorded: u64,
}

/// The recorded graphs of the model and of the MTP layer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GraphCounts {
    /// Plain steps, and plain steps that keep their rows for the layer.
    pub plain: Graphs,
    pub kept: Graphs,
    pub windows: Graphs,
    /// Commits of windows, by rows. None goes.
    pub commits: Graphs,
    pub drafts: Graphs,
}

/// What `/metrics` shows of the drafts.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DraftReport {
    pub stats: DraftStats,
    pub graphs: GraphCounts,
    /// As [`Model::mtp_pages`].
    pub pages: [usize; 4],
    /// What the governor goes by now, as [`Governor::scales`].
    pub scales: Scales,
    /// Runs of rounds in which a session could draft and nobody did.
    pub stall: Stall,
}

/// What the MTP layer of the checkpoint will take of the card beside the model, before it loads.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MtpBytes {
    /// Its tensors as the checkpoint has them.
    pub weights: usize,
    /// The copy of the `lm_head` that drafts read.
    pub head: usize,
    /// Pages of its keys and values for as many tokens as the pages of the model hold, and the
    /// bytes of one. Its sessions take the pages of one attention layer of the model, so with these
    /// it never refuses a session that the model takes.
    pub pages: usize,
    pub page_bytes: usize,
    /// Attention layers of the model, whose pages these are a share of.
    pub layers: usize,
    /// Buffers of drafts, of the rows that plain steps keep for it and of windows.
    pub buffers: usize,
}

impl MtpBytes {
    /// All of it but graphs.
    pub fn total(&self) -> usize {
        self.weights + self.head + self.pages * self.page_bytes + self.buffers
    }

    /// Pages of the layer beside `pages` pages of a model of `layers` attention layers: those of
    /// one of them.
    pub fn pages_for(pages: usize, layers: usize) -> usize {
        pages.div_ceil(layers.max(1))
    }
}

/// One session's part of [`Model::step_governed`].
pub struct Governed<'a> {
    pub session: &'a mut Session,
    /// The token that was drawn last, which the session has not read.
    pub token: u32,
    /// The answer takes no more tokens than these, at least one.
    pub most: usize,
    /// Tokens that end the answer: no draft after one of them is fed.
    pub end: &'a [u32],
    /// What the drafts of the session showed so far.
    pub text: &'a mut Text,
    pub sampling: &'a Sampling,
    pub random: &'a mut Random,
}

/// Drafts that are the tokens that came after the same tokens before ([`Model::recall_drafts`]).
/// The drafts of a made-up layer are never right; with these the rounds of an answer that was
/// given once before settle several tokens, as those of a real layer do.
#[cfg(any(test, feature = "testing"))]
#[derive(Default)]
pub(crate) struct Recall {
    /// The token after the tokens of a digest.
    next: HashMap<u64, u32>,
    /// The digest of all tokens of a session so far, the last drawn one too, by its serial.
    of: HashMap<u64, u64>,
}

#[cfg(any(test, feature = "testing"))]
impl Recall {
    fn mix(digest: u64, token: u32) -> u64 {
        // splitmix64 of the digest and the token.
        let mut z = (digest
            ^ u64::from(token)
                .wrapping_add(1)
                .wrapping_mul(0x9e37_79b9_7f4a_7c15))
        .wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Tokens that came after those of `serial`.
    fn follow(&mut self, serial: u64, tokens: &[u32]) {
        let digest = self.of.entry(serial).or_insert(0x5eed);
        for &token in tokens {
            self.next.insert(*digest, token);
            *digest = Self::mix(*digest, token);
        }
    }

    /// What came after the tokens of `serial` before, as far as it is known, at most `depth`.
    fn ahead(&self, serial: u64, depth: usize) -> Vec<u32> {
        let mut ahead = Vec::new();
        let Some(&(mut digest)) = self.of.get(&serial) else {
            return ahead;
        };
        while let Some(&token) = self.next.get(&digest).filter(|_| ahead.len() < depth) {
            ahead.push(token);
            digest = Self::mix(digest, token);
        }
        ahead
    }
}

/// One session's part of [`Model::step_drafting`].
pub struct DraftFeed<'a> {
    pub session: &'a mut Session,
    /// The token that was drawn last, which the session has not read.
    pub token: u32,
    /// Tokens to draft, at most [`mtp::MTP_DEPTH`]. As 0 if [`Session::drafts`] says no.
    pub depth: usize,
    /// The answer takes no more tokens than these, at least one.
    pub most: usize,
    /// Tokens that end the answer.
    pub end: &'a [u32],
    pub sampling: &'a Sampling,
    pub random: &'a mut Random,
}

/// Recorded steps that leave their rows for the MTP layer, kept at once beside those that do not.
/// Beyond this the one that was not used for the longest time goes, as in [`Held`]. A recorded step
/// took about 9 MB of an RTX 4060 Ti (`gpu_time_plain_steps_with_the_layer_behind`), and the
/// reference machine has some 150 MiB to spare: a round that nobody drafts in is rare, and its keys
/// few.
pub const KEPT_GRAPHS: usize = 8;

/// What lets a plain step leave its hidden rows for the MTP layer. Its graph writes each row to where
/// it waits, for a launch of its own after the graph costs much more than that. Outside the
/// workspace, as the buffers of windows are. Made by the first plain step of a session with drafts.
pub(super) struct Kept {
    /// As the graphs of [`Held`], with the memory of the card that went while each was recorded.
    /// First, so they go before what they were recorded on.
    pub(super) graphs: HashMap<(usize, Regime), (CuGraphExec, u64, usize)>,
    /// Graphs recorded so far, and those that had to go for others or were let go.
    pub(super) recorded: u64,
    pub(super) evicted: u64,
    /// The most memory that its graphs held at once, as [`Graphs::most_bytes`].
    pub(super) most: usize,
    /// The address for every row of the step, 0 for a row that nobody waits for.
    places: CudaSlice<u64>,
    h_places: PinnedHostBuf,
    keep_rows: CudaFunction,
}

/// What steps that keep their rows hold on the card beside the plain ones, for the memory plan.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KeptBytes {
    /// Of the buffers, made once.
    pub buffers: usize,
    /// Graphs held now, at most [`KEPT_GRAPHS`].
    pub graphs: usize,
    /// The memory of the card that went while they were recorded, and the most that one took. The
    /// driver gives it in units of some MiB, so a graph can count 0 or a whole unit.
    pub graph_bytes: usize,
    pub largest: usize,
}

const PLACES_BYTES: usize = MAX_ROWS * size_of::<u64>();

/// The memory of the card that went while the graphs of a cache were recorded, of those held now.
pub(super) fn held_bytes<K, G>(graphs: &HashMap<K, (G, u64, usize)>) -> usize {
    graphs.values().map(|(_, _, bytes)| bytes).sum()
}

impl Kept {
    pub(super) fn new(stream: &Arc<CudaStream>) -> Result<Self> {
        let ctx = stream.context();
        let info = rllm_cuda::GpuDeviceInfo::probe(ctx, ctx.ordinal())?;
        let source = include_str!("drafting.cu");
        let ptx = rllm_cuda::compile_cuda_source(source, info.compute_capability)?;
        Ok(Self {
            places: stream.alloc_zeros(MAX_ROWS)?,
            h_places: PinnedHostBuf::new(ctx, PLACES_BYTES)?,
            keep_rows: ctx.load_module(ptx)?.load_function("keep_rows")?,
            graphs: HashMap::new(),
            recorded: 0,
            evicted: 0,
            most: 0,
        })
    }

    fn bytes(&self) -> KeptBytes {
        let graphs = self.graphs.values().map(|(_, _, bytes)| *bytes);
        KeptBytes {
            buffers: PLACES_BYTES,
            graphs: self.graphs.len(),
            graph_bytes: graphs.clone().sum(),
            largest: graphs.max().unwrap_or(0),
        }
    }

    /// Makes room for one more graph.
    pub(super) fn evict(&mut self) {
        if self.graphs.len() < KEPT_GRAPHS {
            return;
        }
        let oldest = self.graphs.iter().min_by_key(|(_, (_, used, _))| *used);
        let oldest = *oldest.expect("the cache is full").0;
        self.graphs.remove(&oldest);
        self.evicted += 1;
    }

    /// Sets where the rows of the next step go. The last one must be over.
    pub(super) fn fill(&mut self, places: &[u64]) {
        let words = self.h_places.as_mut_slice().as_chunks_mut::<8>().0;
        for (row, word) in words.iter_mut().enumerate() {
            *word = places.get(row).copied().unwrap_or(0).to_ne_bytes();
        }
    }

    /// Writes the rows `x` to their places.
    pub(super) fn record(&mut self, stream: &Arc<CudaStream>, x: &CudaSlice<u16>) -> Result<()> {
        let places = self.places.device_ptr(stream).0;
        memcpy_htod_async(places, self.h_places.as_ptr(), PLACES_BYTES, stream)?;
        let mut launch = stream.launch_builder(&self.keep_rows);
        launch.arg(x).arg(&self.places);
        // SAFETY: a block reads its row of `x`, and writes `WIDTH` values at its address, which
        // `Mtp::place` gave for one row that no other block has.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: ((x.len() / WIDTH) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        Ok(())
    }
}

/// What the test asked to fail next in a step that keeps its rows, or in a round.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum KeptPoke {
    /// The buffers of steps that keep their rows cannot be made.
    Make,
    /// The next graph of such a step cannot be recorded.
    Record,
    /// The buffers of windows cannot be made.
    Window,
}

impl MtpSession {
    /// Tokens of a group of the index.
    fn group(&self) -> usize {
        self.pages.unit(kv::INDEX).0
    }

    /// Address and size of what kept block `index` holds of the cache, by array.
    fn block(&self, index: usize) -> Vec<Place> {
        let (from, to) = ((index * BLOCK).saturating_sub(1), (index + 1) * BLOCK - 1);
        let group = self.group();
        let arrays = 0..self.pages.arrays_per_layer();
        let rows = arrays.map(|array| {
            let (from, to) = match array {
                // The groups that are full before `to`, but for those before `from`.
                kv::INDEX => (from / group * group, to / group * group),
                _ => (from, to),
            };
            self.pages.rows(array, from, to - from)
        });
        rows.collect()
    }

    /// Address and size of what a snapshot holds: the tokens of the open group of the index, its
    /// place there, and the row that waits. The next read writes over that place unread. It is
    /// kept so that equal sessions have equal bytes at any time.
    pub(super) fn recurrent(&self, mtp: &Mtp, stream: &CudaStream) -> Result<[Place; 3]> {
        let tail = &self.cache.tail;
        let tail = (tail.device_ptr(stream).0, tail.len() * size_of::<u16>());
        let group = self.group();
        let group = self
            .pages
            .rows(kv::INDEX, self.cache.past / group * group, group);
        Ok([tail, group, mtp.waiting_row(stream, self)?])
    }

    /// Whether it stands where a prompt leaves it at the end of a block.
    fn check_end(&self, tokens: usize) -> Result<()> {
        let (read, waiting) = (self.cache.past, self.waiting.rows);
        if (read + 1, waiting) != (tokens, 1) {
            return Err(RuntimeError::Invalid(format!(
                "the MTP session has read {read} positions and {waiting} wait after {tokens} tokens"
            )));
        }
        Ok(())
    }
}

impl Mtp {
    /// Bytes of what a snapshot holds of a session, as `MtpSession::recurrent` gives them, without
    /// a session: none may be free.
    pub(super) fn snapshot_bytes(&self) -> usize {
        let group = self.kv.unit(kv::INDEX).1;
        (crate::attention::TAIL_WORDS + WIDTH) * size_of::<u16>() + group
    }

    /// Fails once where a test asked for it.
    pub(super) fn poked(&mut self, _at: Stage, _session: &MtpSession) -> Result<()> {
        #[cfg(any(test, feature = "testing"))]
        {
            let here = (_at, _session.pages.slot());
            if self.poke.take_if(|poke| *poke == here).is_some() {
                return Err(RuntimeError::Invalid(format!("poked at {_at:?}")));
            }
        }
        Ok(())
    }
}

/// Kept prefixes for the layer behind a prompt.
impl Follower<'_> {
    /// What of the cache goes down with block `index`, which the last chunk completed. Nothing if
    /// the layer has failed: then the block is kept without it.
    pub(super) fn block(&mut self, index: usize) -> Vec<Place> {
        let found = self.run(Stage::Save, |mtp, session| {
            mtp.poked(Stage::Save, session)?;
            session.check_end((index + 1) * BLOCK)?;
            Ok(session.block(index))
        });
        found.unwrap_or_default()
    }

    /// What goes down with the state after `tokens` tokens.
    pub(super) fn state(&mut self, stream: &CudaStream, tokens: usize) -> Vec<Place> {
        let found = self.run(Stage::Save, |mtp, session| {
            session.check_end(tokens)?;
            session.recurrent(mtp, stream)
        });
        found.map_or_else(Vec::new, |places| places.to_vec())
    }

    /// Where the parts of the blocks `range` of `hit` go, block by block. The pages are there.
    /// Nothing if the layer has failed or does so now: the model does not need any of it.
    pub(super) fn blocks_up<'h>(
        &mut self,
        hit: &'h Hit,
        range: Range<usize>,
    ) -> Vec<Vec<(Place, &'h [u8])>> {
        let found = self.run(Stage::Restore, |mtp, session| {
            mtp.poked(Stage::Restore, session)?;
            let read = (range.start * BLOCK).saturating_sub(1);
            if (session.cache.past, session.waiting.rows) != (read, 0) {
                return Err(RuntimeError::Invalid(format!(
                    "the MTP session has read {} positions, and {read} are restored",
                    session.settled()
                )));
            }
            session.pages.grow(range.end * BLOCK)?;
            let mut all = Vec::new();
            for index in range.clone() {
                let (to, from) = (session.block(index), hit.blocks[index].extras());
                all.push(pairs(to, from.iter().map(|array| &**array))?);
            }
            session.cache.past = range.end * BLOCK - 1;
            Ok(all)
        });
        found.unwrap_or_default()
    }

    /// Where the parts of the snapshot of `hit` go. The session stands behind it from now on.
    pub(super) fn state_up<'h>(
        &mut self,
        stream: &CudaStream,
        hit: &'h Hit,
    ) -> Vec<(Place, &'h [u8])> {
        let found = self.run(Stage::Restore, |mtp, session| {
            let to = session.recurrent(mtp, stream)?;
            let mut rest = hit.extra.as_ref().map_or(&[][..], |extra| &extra[..]);
            let mut from = Vec::new();
            for (_, bytes) in to {
                let (part, after) = rest.split_at(bytes.min(rest.len()));
                from.push(part);
                rest = after;
            }
            if !rest.is_empty() {
                return Err(shape());
            }
            let parts = pairs(to.to_vec(), from.into_iter())?;
            session.restored(hit.tokens);
            Ok(parts)
        });
        found.unwrap_or_default()
    }
}

fn shape() -> RuntimeError {
    RuntimeError::Invalid("the MTP part of a kept prefix is missing or has another shape".into())
}

/// The bytes of each array with the place that they go to, if all of them fit.
fn pairs<'h>(
    to: Vec<Place>,
    from: impl ExactSizeIterator<Item = &'h [u8]>,
) -> Result<Vec<(Place, &'h [u8])>> {
    if to.len() != from.len() {
        return Err(shape());
    }
    let pairs: Vec<_> = to.into_iter().zip(from).collect();
    if pairs.iter().any(|((_, bytes), part)| part.len() != *bytes) {
        return Err(shape());
    }
    Ok(pairs)
}

impl Session {
    /// Whether the MTP layer is behind it and has not failed. Else its rounds are plain steps.
    pub fn drafts(&self) -> bool {
        self.drafter.as_ref().is_some_and(|d| !d.is_broken())
    }
    /// Settled positions that the MTP layer has not read yet. They cost it time later.
    pub fn waiting(&self) -> usize {
        self.drafter.as_ref().map_or(0, |d| d.waiting.rows)
    }
    /// Tokens that it can still read.
    pub fn room(&self) -> usize {
        self.remaining
    }
}

/// How long the reading took that `round` is beside, or None if it is beside none. `on_the_way`:
/// whether a prompt is read in part. A further round comes after one that waited for the card, with
/// nothing read in between: no reading is beside it, and its times are those of any round.
fn read_beside(round: Round, on_the_way: bool) -> Option<Duration> {
    match round {
        Round::First(beside) => (on_the_way || !beside.is_zero()).then_some(beside),
        Round::Further => None,
    }
}

impl Model<'_> {
    /// Puts the MTP layer behind every session that opens from now on, unless it asks for no
    /// drafts. Before [`Model::keep_prefixes`], whose store has to know of it.
    pub fn attach_mtp(&mut self, mut mtp: Mtp) -> Result<()> {
        let refuse = |what: &str| Err(RuntimeError::Invalid(what.into()));
        let Some(kv) = self.kv.as_ref().filter(|_| self.accel.is_some()) else {
            return refuse("the MTP layer needs a resident model");
        };
        if self.mtp.is_some() {
            return refuse("an MTP layer is attached already");
        }
        if self.reuse.is_some() {
            return refuse("the kept prefixes are on: attach the MTP layer before them");
        }
        // The kernels of the model know both.
        if mtp.kv.format() != kv.format() || mtp.kv.beside()? != kv.beside()? {
            return refuse("the KV of the MTP layer is not laid out as that of the model");
        }
        mtp.prepare(self)?;
        // Its governor starts with the share that was set, not with the default of a new one.
        mtp.governor.set_read_share(self.read_share);
        self.mtp = Some(mtp);
        Ok(())
    }

    /// [`Mtp::let_drafts_see_images`] for the attached layer: for measurements only, never a flag
    /// of the service. Refused with the kept prefixes on, whose part of the MTP layer would have
    /// been read with the other choice.
    #[doc(hidden)]
    pub fn let_drafts_see_images(&mut self, on: bool) -> Result<()> {
        let refuse = |what: &str| Err(RuntimeError::Invalid(what.into()));
        if self.reuse.is_some() {
            return refuse("the kept prefixes are on: what the MTP layer kept would not match");
        }
        let Some(mtp) = self.mtp.as_mut() else {
            return refuse("no MTP layer is attached");
        };
        mtp.let_drafts_see_images(on);
        Ok(())
    }

    /// The attached MTP layer, for its memory and its pages.
    pub fn mtp(&self) -> Option<&Mtp> {
        self.mtp.as_ref()
    }

    /// As [`Model::kv_pages`], for the pages of the MTP layer.
    pub fn mtp_pages(&self) -> [usize; 4] {
        self.mtp.as_ref().map_or([0; 4], |mtp| mtp.kv.pages())
    }

    /// What became of the drafts so far. None without an MTP layer.
    pub fn draft_stats(&self) -> Option<DraftStats> {
        self.mtp.as_ref().map(|mtp| DraftStats {
            caught_up: mtp.caught_up,
            ..self.draft_stats.borrow().clone()
        })
    }

    fn count_fault(&self, at: Stage, why: &RuntimeError) {
        let mut stats = self.draft_stats.borrow_mut();
        stats.faults[at as usize] += 1;
        stats.last_fault = Some(format!("{}: {why}", at.name()));
    }

    /// As [`Model::room`], for a session that opens without drafts if `drafts` is false. The answer
    /// is the same either way: the pool of the MTP layer never refuses a request or makes it wait.
    /// If it has no slot or no pages for one, the session opens without drafts, and
    /// [`DraftStats`] counts it among the faults of `open`.
    pub fn room_for(&self, capacity: usize, drafts: bool) -> std::result::Result<(), Refusal> {
        let _ = drafts;
        self.kv.as_ref().map_or(Ok(()), |kv| kv.check(capacity))
    }

    /// As [`Model::session`], without the MTP layer behind it if `drafts` is false. It also opens
    /// without the layer if the layer has no room for it, see [`Model::room_for`].
    pub fn session_for(&self, capacity: usize, drafts: bool) -> Result<Session> {
        let mut session = self.bare_session(capacity)?;
        match self.mtp.as_ref() {
            Some(mtp) if drafts => {
                let opened = mtp.kv.check(capacity).map_err(|refusal| {
                    self.draft_stats.borrow_mut().no_room += 1;
                    RuntimeError::Invalid(format!(
                        "the pool of the MTP layer has no room for {capacity} positions now ({refusal:?})"
                    ))
                });
                match opened.and_then(|()| mtp.session(self, capacity)) {
                    Ok(drafter) => {
                        session.drafter = Some(drafter);
                        self.draft_stats.borrow_mut().sessions += 1;
                    }
                    Err(e) => self.count_fault(Stage::Open, &e),
                }
            }
            Some(_) => self.draft_stats.borrow_mut().without += 1,
            None => {}
        }
        Ok(session)
    }

    /// As [`Model::session_for`], for a prompt of a client that keeps no prefix.
    pub(crate) fn client_session_for(&self, capacity: usize, drafts: bool) -> Result<Session> {
        let mut session = self.session_for(capacity, drafts)?;
        session.client = true;
        Ok(session)
    }

    /// What the MTP layer of the checkpoint would take beside this model, for `sessions` sessions
    /// whose drafts read `head`. From the headers of the checkpoint and the pages of the model.
    /// Without `weights`, those are left at 0, for a layer that does not come from the checkpoint.
    pub fn mtp_bytes(&self, sessions: usize, head: DraftHead, weights: bool) -> Result<MtpBytes> {
        let weights = match weights {
            true => self.manifest.mtp()?.iter().map(|e| e.bytes as usize).sum(),
            false => 0,
        };
        let layers = (self.manifest.config.text_config.layer_types.iter())
            .filter(|&&kind| kind == LayerType::FullAttention)
            .count();
        let lm_head = &Head::of(&self.head)?.lm_head;
        let streams = 4 * PREFILL_CHUNK * size_of::<u32>();
        let kept = PLACES_BYTES;
        let window = window::WindowHeld::bytes_for(&self.resident);
        Ok(MtpBytes {
            weights,
            head: head.card_bytes(lm_head.len() / 2048),
            pages: MtpBytes::pages_for(self.kv_pages()[3], layers),
            page_bytes: kv::PAGE as usize,
            layers,
            buffers: mtp::draft::Drafts::bytes_for(sessions) + streams + kept + window,
        })
    }

    /// Bytes of the weights that the placement in `manifest_dir` puts on the card, and of the
    /// tensors of the MTP layer, which it leaves out, if the checkpoint has them: from the files
    /// alone, before anything loads. The card holds at least so much.
    pub fn weights_with_mtp(manifest_dir: &Path) -> Result<u64> {
        let (manifest, placement) = crate::loader::read_manifest_and_placement(manifest_dir)?;
        let placed: u64 = placement.copies.iter().map(|c| c.bytes).sum();
        let mtp = manifest
            .mtp()
            .map_or(0, |e| e.iter().map(|e| e.bytes).sum());
        Ok(placed + mtp)
    }

    /// Lets the governor draft at most `most` tokens a round from now on, 0 for never. It starts
    /// over, with the share of [`Model::set_read_share`] that was set.
    pub fn set_draft_depth(&mut self, most: usize) {
        if let Some(mtp) = &mut self.mtp {
            let share = mtp.governor.read_share();
            mtp.governor = Governor::new(most);
            mtp.governor.set_read_share(share);
        }
    }

    /// As [`Governor::set_read_share`]: how much slower the reading of a prompt may become for the
    /// drafts of the sessions that decode beside it. Set before the layer is attached, it holds for
    /// the layer too.
    pub fn set_read_share(&mut self, share: f32) {
        self.read_share = share;
        if let Some(mtp) = &mut self.mtp {
            mtp.governor.set_read_share(share);
        }
    }

    /// Keeps at most so many recorded graphs of windows and of drafts from now on, and lets those
    /// over it go at once. Each holds memory of the card. Those of plain steps keep their own cap.
    pub fn cap_graphs(&mut self, windows: usize, drafts: usize) -> Result<()> {
        let Some(mut mtp) = self.mtp.take() else {
            return Ok(());
        };
        // No graph that goes may still run. If that fails, the cap stays what it was.
        if let Err(e) = self.synchronize() {
            self.mtp = Some(mtp);
            return Err(e);
        }
        mtp.window_cap = windows.max(1);
        if let Some(window) = self.accel.as_mut().and_then(|a| a.window.as_mut()) {
            window.cap = mtp.window_cap;
            window.keep_at_most(window.cap);
        }
        let capped = mtp.cap_graphs(self, drafts);
        self.mtp = Some(mtp);
        capped
    }

    /// What the recorded graphs are now.
    pub fn graph_counts(&self) -> GraphCounts {
        let accel = self.accel.as_ref();
        let held = accel.and_then(|a| a.held.as_ref());
        let plain = held.map_or_else(Graphs::default, |h| Graphs {
            held: h.graphs.len(),
            bytes: held_bytes(&h.graphs),
            most_bytes: h.most,
            recorded: h.recorded,
            evicted: h.evicted,
            recording: h.recording.saturating_sub(h.kept_recording),
            unrecorded: 0,
        });
        let kept = accel.and_then(|a| a.kept.as_ref()).map(|k| Graphs {
            held: k.graphs.len(),
            bytes: k.bytes().graph_bytes,
            most_bytes: k.most,
            recorded: k.recorded,
            evicted: k.evicted,
            recording: held.map_or(Duration::ZERO, |h| h.kept_recording),
            unrecorded: 0,
        });
        let window = accel.and_then(|a| a.window.as_ref());
        let windows = window.map(|w| w.graphs());
        GraphCounts {
            plain,
            kept: kept.unwrap_or_default(),
            windows: windows.unwrap_or_default(),
            commits: window.map(|w| w.commit_graphs()).unwrap_or_default(),
            drafts: self
                .mtp
                .as_ref()
                .map(|m| m.draft_graphs())
                .unwrap_or_default(),
        }
    }

    /// Lets every recorded graph of steps, windows and drafts go, to see what that gives back.
    #[cfg(test)]
    pub(crate) fn drop_graphs(&mut self) {
        if let Some(accel) = self.accel.as_mut() {
            if let Some(held) = accel.held.as_mut() {
                held.evicted += held.graphs.len() as u64;
                held.graphs.clear();
            }
            if let Some(kept) = accel.kept.as_mut() {
                kept.evicted += kept.graphs.len() as u64;
                kept.graphs.clear();
            }
            // They count as gone: bytes come from what is held, the most of them stays.
            if let Some(window) = accel.window.as_mut() {
                window.clear_graphs();
            }
        }
        if let Some(mtp) = self.mtp.as_mut() {
            mtp.clear_graphs();
        }
    }

    /// What `/metrics` shows of the drafts. None without an MTP layer.
    pub fn draft_report(&self) -> Option<DraftReport> {
        Some(DraftReport {
            stats: self.draft_stats()?,
            graphs: self.graph_counts(),
            pages: self.mtp_pages(),
            scales: self.mtp.as_ref()?.governor.scales(),
            stall: self.mtp.as_ref()?.stall,
        })
    }

    /// The next tokens of every session, at most [`MAX_ROWS`] of them. With an MTP layer attached
    /// it is a round of [`Model::step_drafting`], whose depths its governor chooses, and from which
    /// it learns. [`Round::First`] has the time that passes between two rounds whatever they do, such
    /// as the chunk of a prompt that is read after each. A [`Round::Further`] is planned and learned
    /// from as one beside no reading, though a prompt is on its way. Without a layer it is one plain
    /// step, [`Model::step`], exactly as before.
    pub fn step_governed(
        &mut self,
        feeds: &mut [Governed<'_>],
        round: Round,
    ) -> Vec<Result<Vec<u32>>> {
        if self.mtp.is_none() {
            let mut plain: Vec<Feed<'_>> = feeds
                .iter_mut()
                .map(|f| Feed {
                    session: &mut *f.session,
                    tokens: std::slice::from_ref(&f.token),
                    sampling: f.sampling,
                    random: &mut *f.random,
                })
                .collect();
            return self.step(&mut plain);
        }
        if feeds.is_empty() {
            return Vec::new();
        }
        if feeds.len() > MAX_ROWS {
            let what = format!("{} sessions in one round", feeds.len());
            return feeds
                .iter()
                .map(|_| Err(RuntimeError::Invalid(what.clone())))
                .collect();
        }
        let (mut seats, mut turns) = (Vec::new(), Vec::new());
        for f in feeds.iter_mut() {
            let Governed {
                session,
                token,
                most,
                end,
                text,
                sampling,
                random,
            } = f;
            seats.push(Seat {
                text,
                room: (*most).min(session.room()).max(1),
                drafts: session.drafts(),
                waiting: session.waiting(),
            });
            turns.push(DraftFeed {
                session,
                token: *token,
                depth: 0,
                most: *most,
                end,
                sampling,
                random,
            });
        }
        // Beside the reading of a prompt the card may still read the chunk before, which this round
        // would otherwise wait for in its first draft or step and take for its own. The wait is the
        // reading's: it goes with `beside`, and the round's times are its own.
        let beside = read_beside(round, !self.on_the_way.is_empty());
        let reading = beside.is_some();
        let mut waited = Duration::ZERO;
        if reading {
            let started = Instant::now();
            // A card that failed fails the round as well, which says so for every session.
            let _ = self.synchronize();
            waited = started.elapsed();
        }
        let free = std::mem::take(&mut self.band_wait);
        let mtp = self.mtp.as_mut().expect("attached");
        let plan = match beside {
            Some(beside) => mtp.governor.plan_reading(&seats, beside + waited, free),
            None => mtp.governor.plan(&seats, Duration::ZERO),
        };
        for (turn, &depth) in turns.iter_mut().zip(&plan.depths) {
            turn.depth = depth;
        }
        #[cfg(any(test, feature = "testing"))]
        let recalled = self.recall_ahead(&turns);
        let drawn = self.step_drafting(&mut turns);
        let mtp = self.mtp.as_mut().expect("attached");
        #[cfg(any(test, feature = "testing"))]
        if recalled {
            mtp.swap = None;
        }
        let report = self.round_report;
        let right: Vec<Option<(usize, usize)>> = drawn
            .iter()
            .map(|d| {
                let d = d.as_ref().ok()?;
                Some((d.drafted, (d.tokens.len() - 1).min(d.drafted)))
            })
            .collect();
        let took = Took {
            draft: report.catch_up + report.draft,
            all: report.all,
            recorded: report.recorded,
            plain: report.plain,
            drafted: report.guessed,
            rows: report.rows,
            reading,
        };
        mtp.governor.learn(&plan, &mut seats, &right, took);
        // Only watches: what it sees changes no plan.
        let drafted = right.iter().flatten().any(|&(drafted, _)| drafted > 0);
        mtp.stall.round(&plan, reading, drafted, &mtp.governor);
        let mut stats = self.draft_stats.borrow_mut();
        stats.steps += 1;
        stats.plain += u64::from(report.plain);
        let [held, capable] = plan.held();
        stats.held += u64::from(held > 0);
        stats.held_all += u64::from(held > 0 && held == capable);
        stats.looks += u64::from(plan.looks());
        if reading {
            stats.reading += 1;
            stats.read_wait += waited;
        }
        stats.catch_up_time += report.catch_up;
        stats.guess_time += report.draft;
        stats.round_time += report.all;
        for &(drafted, right) in right.iter().flatten() {
            stats.depths[drafted.min(MTP_DEPTH)] += 1;
            if drafted > 0 {
                stats.rounds += 1;
                stats.drafted += drafted as u64;
                stats.accepted += right as u64;
                stats.accepted_at[..right].iter_mut().for_each(|n| *n += 1);
            }
        }
        if !report.recorded {
            let ran = right.iter().flatten().map(|&(drafted, _)| drafted);
            let mix = [
                right.len(),
                ran.clone().filter(|&d| d > 0).count(),
                ran.clone().max().unwrap_or(0),
                ran.sum(),
            ];
            let mixes = match reading {
                true => &mut stats.read_mixes,
                false => &mut stats.mixes,
            };
            let times = mixes.entry(mix).or_default();
            times.rounds += 1;
            times.draft += took.draft;
            times.rest += took.all.saturating_sub(took.draft);
        }
        drop(stats);
        #[cfg(any(test, feature = "testing"))]
        for (turn, drawn) in turns.iter().zip(&drawn) {
            if let Ok(drawn) = drawn {
                self.recall(&*turn.session, &drawn.tokens);
            }
        }
        drawn.into_iter().map(|d| d.map(|d| d.tokens)).collect()
    }

    /// From now on, drafts are what earlier answers drew after the same tokens, where that is
    /// known. Only for tests: answers are the same either way, but a made-up layer drafts nothing
    /// right, and so never makes a round settle more than one token.
    #[cfg(any(test, feature = "testing"))]
    pub fn recall_drafts(&mut self, on: bool) {
        if let Some(mtp) = &mut self.mtp {
            mtp.recall = on.then(Recall::default);
        }
    }

    /// `tokens` came after what `session` had so far, for [`Model::recall_drafts`].
    #[cfg(any(test, feature = "testing"))]
    pub(crate) fn recall(&mut self, session: &Session, tokens: &[u32]) {
        if let Some(recall) = self.mtp.as_mut().and_then(|m| m.recall.as_mut()) {
            recall.follow(session.serial, tokens);
        }
    }

    /// Forgets a session that closes.
    #[cfg(any(test, feature = "testing"))]
    pub(crate) fn forget(&mut self, session: &Session) {
        if let Some(recall) = self.mtp.as_mut().and_then(|m| m.recall.as_mut()) {
            recall.of.remove(&session.serial);
        }
    }

    /// Puts what was drawn before in the place of the drafts of the next round. Whether it did.
    #[cfg(any(test, feature = "testing"))]
    fn recall_ahead(&mut self, turns: &[DraftFeed<'_>]) -> bool {
        let Some(mtp) = self.mtp.as_mut() else {
            return false;
        };
        let Some(recall) = &mtp.recall else {
            return false;
        };
        let ahead: Vec<Vec<u32>> = turns
            .iter()
            .map(|t| recall.ahead(t.session.serial, t.depth))
            .collect();
        mtp.swap = Some(Box::new(move |turn, drafts| {
            for (draft, &known) in drafts.iter_mut().zip(&ahead[turn]) {
                *draft = known;
            }
        }));
        true
    }

    /// The MTP layer fails `session` once it reaches `at`. For tests of what is built on it.
    #[cfg(any(test, feature = "testing"))]
    pub fn poke_drafts(&mut self, at: Stage, session: &Session) {
        if let (Some(mtp), Some(drafter)) = (self.mtp.as_mut(), session.drafter.as_ref()) {
            mtp.poke = Some((at, drafter.pages.slot()));
        }
    }

    /// Runs `read` with the MTP layer behind the prompt of `session`, if it is there.
    pub(super) fn with_follower<T>(
        &mut self,
        session: &mut Session,
        read: impl FnOnce(&mut Self, &mut Session, Option<&mut Follower<'_>>) -> T,
    ) -> T {
        let Some(mut mtp) = self.mtp.take_if(|_| session.drafts()) else {
            return read(self, session, None);
        };
        let mut drafter = session.drafter.take().expect("it drafts");
        let mut follower = Follower::new(&mut mtp, &mut drafter);
        let out = read(self, session, Some(&mut follower));
        let fault = follower.fault.take();
        session.drafter = Some(drafter);
        self.mtp = Some(mtp);
        if let Some((at, why)) = fault {
            self.count_fault(at, &why);
        }
        out
    }

    /// Draws the next tokens of every session. Those with a depth draft first, and then get up to
    /// `depth + 1` tokens. Tokens, random numbers and sessions are as after as many plain steps
    /// ([`Model::step`]), bit for bit, and if nobody drafts it is one.
    ///
    /// An error ends only the feed it belongs to, unless the card itself failed. A failure of the
    /// MTP layer is no error: see [`Drawn::fault`]. [`Model::last_round`] says what it took.
    pub fn step_drafting(&mut self, feeds: &mut [DraftFeed<'_>]) -> Vec<Result<Drawn>> {
        let mut mtp = self.mtp.take();
        if let (Some(mtp), Some(window)) =
            (&mtp, self.accel.as_mut().and_then(|a| a.window.as_mut()))
        {
            window.cap = mtp.window_cap;
        }
        let mut faults: Vec<Option<RuntimeError>> = feeds.iter().map(|_| None).collect();
        let mut drafters = Vec::with_capacity(feeds.len());
        for (feed, fault) in feeds.iter_mut().zip(&mut faults) {
            let mut drafter = feed.session.drafter.take();
            // A session in the middle of its prompt is refused below, and its drafter is fine.
            let ready = feed.session.check().is_ok();
            if let Some(d) = drafter.as_mut().filter(|d| ready && !d.is_broken()) {
                let behind = match mtp.as_mut() {
                    Some(mtp) => d
                        .check_behind(feed.session.len())
                        .and_then(|()| mtp.poked(Stage::Round, d)),
                    None => Err(RuntimeError::Invalid("the MTP layer is gone".into())),
                };
                if let Err(e) = behind {
                    d.fail();
                    *fault = Some(e);
                }
            }
            drafters.push(drafter);
        }
        let turns = feeds.iter_mut().zip(&mut drafters);
        let mut turns: Vec<Turn<'_>> = turns
            .map(|(feed, drafter)| Turn {
                session: &mut *feed.session,
                drafter: drafter.as_mut(),
                token: feed.token,
                depth: feed.depth,
                most: feed.most,
                end: feed.end,
                sampling: feed.sampling,
                random: &mut *feed.random,
            })
            .collect();
        let mut out = self.round_with(mtp.as_mut(), &mut turns);
        drop(turns);
        self.mtp = mtp;
        for (feed, drafter) in feeds.iter_mut().zip(drafters) {
            feed.session.drafter = drafter;
        }
        for (drawn, fault) in out.iter_mut().zip(faults) {
            if let Some(fault) = fault {
                self.count_fault(Stage::Round, &fault);
                if let Ok(drawn) = drawn {
                    drawn.fault = Some(fault);
                }
            } else if let Ok(Drawn { fault: Some(e), .. }) = drawn {
                self.count_fault(Stage::Round, e);
            }
        }
        out
    }

    /// What steps that keep their rows for the MTP layer hold on the card: the buffers, made by the
    /// first such step, and the graphs, of which there are [`KEPT_GRAPHS`] at most. Plan for
    /// `KEPT_GRAPHS` times the largest that one took, beside the graphs of plain steps.
    pub fn kept_bytes(&self) -> KeptBytes {
        let kept = self.accel.as_ref().and_then(|a| a.kept.as_ref());
        kept.map_or(KeptBytes::default(), Kept::bytes)
    }

    /// The buffers of steps that keep their rows, made if there are none.
    pub(super) fn kept_buffers(&self, accel: &mut ResidentAccel) -> Result<Kept> {
        #[cfg(test)]
        if accel.kept.is_none() && accel.kept_poke.take_if(|p| *p == KeptPoke::Make).is_some() {
            return Err(RuntimeError::Invalid(
                "the test took the buffers of a kept step".into(),
            ));
        }
        match accel.kept.take() {
            Some(kept) => Ok(kept),
            None => Kept::new(&self.stream),
        }
    }

    /// Why the last step could not keep its rows for the MTP layer, once. It was a plain step then.
    pub(super) fn take_kept_fault(&mut self) -> Option<RuntimeError> {
        self.accel.as_mut().and_then(|a| a.kept_fault.take())
    }

    /// Has the buffers of windows ready, for a round that checks drafts. If they cannot be made, the
    /// round is a plain step.
    pub(super) fn window_ready(&mut self) -> Result<()> {
        let Some(mut accel) = self.accel.take() else {
            return Ok(());
        };
        #[cfg(test)]
        let poked = accel.window.is_none()
            && accel
                .kept_poke
                .take_if(|p| *p == KeptPoke::Window)
                .is_some();
        #[cfg(not(test))]
        let poked = false;
        let made = match poked {
            true => Err(RuntimeError::Invalid(
                "the test took the buffers of a window".into(),
            )),
            false => self.window_held(&mut accel),
        };
        let made = made.map(|window| accel.window = Some(window));
        self.accel = Some(accel);
        made
    }

    /// As [`Model::step`] for feeds of one token, whose hidden rows go to `places`: an address for
    /// each feed, or 0.
    pub(super) fn step_kept(
        &mut self,
        feeds: &mut [Feed<'_>],
        places: &[u64],
    ) -> Vec<Result<Vec<u32>>> {
        let Some(mut accel) = self.accel.take() else {
            return feeds.iter_mut().map(|f| self.step_alone(f)).collect();
        };
        let drawn = self.step_rows(&mut accel, feeds, Some(places));
        self.accel = Some(accel);
        drawn
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The first round of a step is beside a read if one took time since the last, or while a prompt
    /// is on its way. A further one never is, though a prompt is always on its way then.
    #[test]
    fn a_further_round_is_beside_no_read() {
        let ms = Duration::from_millis;
        for on_the_way in [false, true] {
            assert_eq!(read_beside(Round::Further, on_the_way), None);
            let first = read_beside(Round::First(ms(110)), on_the_way);
            assert_eq!(first, Some(ms(110)));
        }
        assert_eq!(read_beside(Round::First(ms(0)), true), Some(ms(0)));
        assert_eq!(read_beside(Round::First(ms(0)), false), None);
    }
}
